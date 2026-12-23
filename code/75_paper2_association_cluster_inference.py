#!/usr/bin/env python3
"""Target-cluster bootstrap inference for Paper 2 Anthropic Fc-fusion associations.

Computes raw Spearman correlations, rank-residualized partial Spearman
correlations (adjusting for binder sequence length plus combined
target x design_model x campaign cell indicators), sensitivity models
(+generator/+sequence_design_method, +binder_final), leave-one-target-out
ranges, within-target raw and partial sign counts, and 5,000-draw
target-cluster bootstrap 95% confidence intervals (re-ranking and re-fitting
the residualization inside every bootstrap resample; SEED = 20261215).

Pure NumPy/SciPy implementation (no external statsmodels dependency).

Usage:
    python 75_paper2_association_cluster_inference.py \
        --data-dir ../core \
        --out-dir ../core \
        --tables-dir ../../03_表格
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata, spearmanr, t as tdist

SEED = 20261215
N_BOOT = 5000


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR adjustment (pure NumPy)."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranks = np.arange(1, n + 1, dtype=float)
    q = np.empty(n, dtype=float)
    q_sorted = p[order] * n / ranks
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q[order] = q_sorted
    return q


def load_anthropic(data_dir: Path) -> pd.DataFrame:
    anth = pd.read_parquet(data_dir / "anthropic_design_summary.parquet")
    sm = pd.read_csv(
        data_dir / "sequence_metrics.csv.gz",
        usecols=["sequence", "pI", "aromatic_frac"],
        low_memory=False,
    )
    sm_neg = pd.read_csv(
        data_dir / "sequence_metrics_ai_negatives.csv.gz",
        usecols=["binder_sequence", "pI", "aromatic_frac"],
        low_memory=False,
    )
    seq_map = pd.concat(
        [
            sm.rename(columns={"sequence": "seq"}),
            sm_neg.rename(columns={"binder_sequence": "seq"}),
        ],
        ignore_index=True,
    ).drop_duplicates("seq")
    m = anth.merge(seq_map, left_on="sequence", right_on="seq", how="left")
    # Fill any unlabeled sequences (e.g. Mature GDF-8) cleanly if missing from seq_map
    if m["pI"].isna().any():
        from Bio.SeqUtils.IsoelectricPoint import IsoelectricPoint

        miss = m["pI"].isna()
        m.loc[miss, "pI"] = m.loc[miss, "sequence"].map(lambda s: float(IsoelectricPoint(s).pi()))
        m.loc[miss, "aromatic_frac"] = m.loc[miss, "sequence"].map(
            lambda s: sum(s.count(a) for a in "FWY") / len(s)
        )
    m["fwy_pct"] = m["aromatic_frac"] * 100.0
    m["binder_length"] = m["sequence"].str.len()
    return m


def rank_matrix(values: np.ndarray) -> np.ndarray:
    """Column-wise average-tie ranks."""
    return np.column_stack([rankdata(values[:, j], method="average") for j in range(values.shape[1])])


def partial_rank_corr(
    subset: pd.DataFrame,
    x: str,
    y: str,
    add_methods: bool = False,
    add_binder: bool = False,
) -> tuple[float, int]:
    z = rank_matrix(subset[[x, y, "binder_length"]].to_numpy(dtype=float))
    cells = subset[["target", "design_model", "campaign"]].agg("|".join, axis=1)
    h = pd.get_dummies(cells, dtype=float)
    if add_methods:
        h = pd.concat(
            [h, pd.get_dummies(subset[["generator", "sequence_design_method"]].fillna("?"), dtype=float)],
            axis=1,
        )
    if add_binder:
        h = pd.concat(
            [h, pd.Series(subset["binder_final"].astype(float).to_numpy(), index=h.index, name="binder_final")],
            axis=1,
        )
    mat = np.column_stack([h.to_numpy(dtype=float), z[:, 2]])
    coef = np.linalg.lstsq(mat, z[:, :2], rcond=None)[0]
    res = z[:, :2] - mat @ coef
    r = float(np.corrcoef(res[:, 0], res[:, 1])[0, 1])
    df = int(len(subset) - np.linalg.matrix_rank(mat))
    return r, df


def partial_p(r: float, df: int) -> float:
    if not np.isfinite(r) or df <= 0 or abs(r) >= 1.0:
        return float("nan")
    t_val = r * math.sqrt(df / (1.0 - r * r))
    return float(2.0 * tdist.sf(abs(t_val), df))


def cluster_bootstrap_interval(
    data: pd.DataFrame,
    x: str,
    y: str,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> tuple[float, float, float, int]:
    """Target-cluster bootstrap with re-ranking and residualization in each draw."""
    raw = data[[x, y, "binder_length"]].to_numpy(dtype=float)
    cells = data[["target", "design_model", "campaign"]].agg("|".join, axis=1)
    cell_mat = pd.get_dummies(cells, dtype=float).to_numpy()

    def residualized_corr(idx: np.ndarray) -> float:
        z = rank_matrix(raw[idx, :])
        design = np.column_stack([cell_mat[idx, :], z[:, 2]])
        coef = np.linalg.lstsq(design, z[:, :2], rcond=None)[0]
        r = z[:, :2] - design @ coef
        return float(np.corrcoef(r[:, 0], r[:, 1])[0, 1])

    all_idx = np.arange(len(data))
    point = residualized_corr(all_idx)
    targets = data["target"].to_numpy()
    keys = np.unique(targets)
    group_idx = {t: all_idx[targets == t] for t in keys}

    values = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sampled = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([group_idx[t] for t in sampled])
        values[b] = residualized_corr(idx)

    lo, hi = np.percentile(values, [2.5, 97.5])
    return point, float(lo), float(hi), len(keys)


def main() -> None:
    base_core = Path(__file__).resolve().parent.parent / "core"
    base_tables = Path(__file__).resolve().parent.parent.parent / "03_表格"

    parser = argparse.ArgumentParser(description="Paper 2 Fc-fusion association and target-cluster bootstrap inference.")
    parser.add_argument("--data-dir", type=Path, default=base_core)
    parser.add_argument("--out-dir", type=Path, default=base_core)
    parser.add_argument("--tables-dir", type=Path, default=base_tables)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)

    m = load_anthropic(args.data_dir)
    # All 1,254 expression and 1,170 SEC rows have non-missing binder_final
    rng = np.random.default_rng(args.seed)

    rows = []
    for endpoint in ["twist_expression_mg_per_mL", "twist_sec_pct_main_peak"]:
        d = m.dropna(subset=[endpoint]).copy()
        for feature, label in [("pI", "pI"), ("fwy_pct", "FWY")]:
            rho, p_sp = spearmanr(d[feature], d[endpoint])
            pr, df = partial_rank_corr(d, feature, endpoint)
            prm, dfm = partial_rank_corr(d, feature, endpoint, add_methods=True)
            prb, dfb = partial_rank_corr(d, feature, endpoint, add_binder=True)
            omit = [partial_rank_corr(d[d["target"] != t], feature, endpoint)[0] for t in sorted(d["target"].unique())]
            per_partial = [
                partial_rank_corr(g, feature, endpoint)[0]
                for _, g in d.groupby("target")
                if len(g) >= 5
            ]
            per_raw = [
                float(spearmanr(g[feature], g[endpoint])[0])
                for _, g in d.groupby("target")
                if len(g) >= 5
            ]
            point_b, lo, hi, n_t = cluster_bootstrap_interval(d, feature, endpoint, rng, n_boot=args.n_boot)
            assert abs(point_b - pr) < 1e-12, f"Point mismatch: {point_b} vs {pr}"

            z_lo = np.tanh(np.arctanh(rho) - 1.96 / math.sqrt(len(d) - 3))
            z_hi = np.tanh(np.arctanh(rho) + 1.96 / math.sqrt(len(d) - 3))
            rows.append(
                {
                    "endpoint": endpoint,
                    "feature": label,
                    "n": int(len(d)),
                    "n_targets": int(n_t),
                    "spearman": float(rho),
                    "p_spearman": float(p_sp),
                    "partial": float(pr),
                    "partial_r2": float(pr * pr),
                    "p_partial": partial_p(pr, df),
                    "partial_methods": float(prm),
                    "p_partial_methods": partial_p(prm, dfm),
                    "partial_plus_binder": float(prb),
                    "p_partial_plus_binder": partial_p(prb, dfb),
                    "min_omit_one": float(min(omit)),
                    "max_omit_one": float(max(omit)),
                    "n_targets_raw_negative": int(sum(v < 0 for v in per_raw)),
                    "n_targets_raw_positive": int(sum(v > 0 for v in per_raw)),
                    "n_targets_partial_negative": int(sum(v < 0 for v in per_partial)),
                    "median_target_partial": float(np.median(per_partial)),
                    "n_targets_used_for_partial": int(len(per_partial)),
                    "ci95_spearman_low": float(z_lo),
                    "ci95_spearman_high": float(z_hi),
                    "ci95_target_low": float(lo),
                    "ci95_target_high": float(hi),
                    "n_boot": int(args.n_boot),
                    "seed": int(args.seed),
                }
            )

    assoc = pd.DataFrame(rows)
    assoc["q_spearman"] = bh_fdr(assoc["p_spearman"].to_numpy())
    assoc["q_partial"] = bh_fdr(assoc["p_partial"].to_numpy())
    assoc_path = args.out_dir / "paper2_expression_associations.csv"
    assoc.to_csv(assoc_path, index=False)

    # Also compute expression vs pI raw Spearman stratified by binding status
    expr = m.dropna(subset=["twist_expression_mg_per_mL"]).copy()
    status_rows = []
    for state, slbl in [(True, "binding_positive"), (False, "binding_negative")]:
        sub = expr[expr["binder_final"] == state]
        r_p, p_p = spearmanr(sub["pI"], sub["twist_expression_mg_per_mL"])
        r_f, p_f = spearmanr(sub["fwy_pct"], sub["twist_expression_mg_per_mL"])
        status_rows.append(
            {
                "binding_status": slbl,
                "n": int(len(sub)),
                "spearman_expr_pI": float(r_p),
                "p_expr_pI": float(p_p),
                "spearman_expr_FWY": float(r_f),
                "p_expr_FWY": float(p_f),
            }
        )
    pd.DataFrame(status_rows).to_csv(args.out_dir / "paper2_expression_by_status.csv", index=False)

    # SEC missingness summary
    expr["has_sec"] = expr["twist_sec_pct_main_peak"].notna()
    miss = (
        expr.groupby("has_sec")
        .agg(
            n=("twist_expression_mg_per_mL", "size"),
            expr_median=("twist_expression_mg_per_mL", "median"),
            expr_min=("twist_expression_mg_per_mL", "min"),
            expr_max=("twist_expression_mg_per_mL", "max"),
            n_negative_expr=("twist_expression_mg_per_mL", lambda s: int((s < 0).sum())),
            pI_median=("pI", "median"),
            FWY_median=("fwy_pct", "median"),
        )
        .reset_index()
    )
    u_stat, p_mwu = mannwhitneyu(
        expr.loc[expr["has_sec"], "twist_expression_mg_per_mL"],
        expr.loc[~expr["has_sec"], "twist_expression_mg_per_mL"],
        alternative="two-sided",
    )
    miss["mwu_p_expr"] = float(p_mwu)
    miss.to_csv(args.out_dir / "paper2_sec_missingness.csv", index=False)

    # Per-target Table S5 (14 targets)
    sec = m.dropna(subset=["twist_sec_pct_main_peak"]).copy()
    target_order = [
        "15-PGDH", "BBF-14", "BHRF1", "Cas9", "EGFR", "IL-7Ra", "MBP",
        "Nipah-G", "PD-L1", "RBX1", "TNFa", "TREM2", "TrkA", "VEGF-A",
    ]
    pretty = {"TNFa": "TNFα"}
    s5_rows = []
    for t in target_order:
        ge = expr[expr["target"] == t]
        gs = sec[sec["target"] == t]
        s5_rows.append(
            {
                "target": pretty.get(t, t),
                "n_expression": int(len(ge)),
                "n_sec": int(len(gs)),
                "raw_rho_expr_pI": float(spearmanr(ge["pI"], ge["twist_expression_mg_per_mL"])[0]),
                "raw_rho_sec_pI": float(spearmanr(gs["pI"], gs["twist_sec_pct_main_peak"])[0]),
                "raw_rho_expr_FWY": float(spearmanr(ge["fwy_pct"], ge["twist_expression_mg_per_mL"])[0]),
                "raw_rho_sec_FWY": float(spearmanr(gs["fwy_pct"], gs["twist_sec_pct_main_peak"])[0]),
            }
        )
    s5_df = pd.DataFrame(s5_rows)
    s5_df.to_csv(args.tables_dir / "TableS5_per_target_spearman.csv", index=False)

    print("=== paper2_expression_associations.csv ===")
    print(
        assoc[
            [
                "endpoint", "feature", "n", "spearman", "partial", "partial_r2",
                "ci95_target_low", "ci95_target_high", "min_omit_one", "max_omit_one",
                "partial_methods", "partial_plus_binder",
                "n_targets_raw_negative", "n_targets_raw_positive", "n_targets_partial_negative",
            ]
        ].to_string(index=False)
    )
    print("\n=== paper2_sec_missingness.csv ===")
    print(miss.to_string(index=False))
    print(f"\nWrote {assoc_path}")
    print(f"Wrote {args.tables_dir / 'TableS5_per_target_spearman.csv'}")


if __name__ == "__main__":
    main()
