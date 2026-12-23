#!/usr/bin/env python3
"""Reproduce ALL Paper 2 core statistical summaries and Main/Supplementary Tables.

Uses the de-contaminated primary binary-label set (`minibinder_gate2_binary.csv`,
7,143 rows; de-contaminated v1.1.0), de-contaminated
sequence metrics (1,435 unique positive / 5,036 unique negative >=30 aa),
Anthropic 1,440 Fc-fusion table, SCOPe 2.08 natural controls (1,251 class a /
4,344 classes a-d), and archived IEDB NetMHCIIpan-4.2 predictions.

Fixes implemented cleanly:
  - Frozen RNG seed (`SEED = 20261215`) across all bootstrap routines.
  - Strict `n_neg = 961` tested Anthropic negatives in composition & bootstrap tables
    (excluding the 5 untested Latent GDF-8 final-label negatives).
  - Transparent two-sided AND positive-only SynthIDBio sensitivity tables +
    dedicated `paper2_synthidbio_allpos_sensitivity.csv` for Figure 2d.
  - Clinical-stage VH 6-metric joint-coverage intervals using `charge_density`
    (explicitly matching Table S7 and SI Note 2).
  - Corrected MHC-II audit flags (`included_in_S8 = True` for `strong_pct_predrows`,
    `False` for collinear `strong_per_window`; explicit `q_bh_split` vs `q_bh_18`),
    plus transparent `n = 190` de-contaminated sensitivity excluding 10 reclassified
    legacy-sampled non-minibinder sequences.
  - Exports all Main & Supplementary CSV tables to `--tables-dir`.

Usage:
    python reproduce_paper2_tables.py \
        --data-dir ../core \
        --natural-dir ../natural_controls \
        --tables-dir ../../03_表格
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

SEED = 20261215
N_BOOT_CLUSTER = 5000
N_BOOT_MEDIAN = 2000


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


def bootstrap_median_ci(vals: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT_MEDIAN) -> tuple[float, float, float]:
    v = np.asarray(vals, dtype=float)
    med = float(np.median(v))
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    boots = np.median(v[idx], axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return med, float(lo), float(hi)


def cliff_and_boot_diff(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT_MEDIAN) -> tuple[float, float, float, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    u_res = mannwhitneyu(x, y, alternative="two-sided")
    delta = float(2.0 * u_res.statistic / (len(x) * len(y)) - 1.0)
    ix = rng.integers(0, len(x), size=(n_boot, len(x)))
    iy = rng.integers(0, len(y), size=(n_boot, len(y)))
    diffs = np.median(x[ix], axis=1) - np.median(y[iy], axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return delta, float(u_res.pvalue), float(lo), float(hi)


def target_cluster_bootstrap_diff(
    pos_df: pd.DataFrame,
    neg_df: pd.DataFrame,
    col: str,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_CLUSTER,
) -> tuple[float, float, float, int]:
    """Resample target clusters with replacement and compute positive - negative median diff."""
    p_vals = pos_df[col].to_numpy(dtype=float)
    n_vals = neg_df[col].to_numpy(dtype=float)
    point = float(np.median(p_vals) - np.median(n_vals))

    targets = sorted(set(pos_df["target"].dropna()).union(set(neg_df["target"].dropna())))
    p_by_t = {t: pos_df.loc[pos_df["target"] == t, col].to_numpy(dtype=float) for t in targets}
    n_by_t = {t: neg_df.loc[neg_df["target"] == t, col].to_numpy(dtype=float) for t in targets}

    diffs = []
    for _ in range(n_boot):
        sampled = rng.choice(targets, size=len(targets), replace=True)
        ps = np.concatenate([p_by_t[t] for t in sampled if len(p_by_t[t]) > 0])
        ns = np.concatenate([n_by_t[t] for t in sampled if len(n_by_t[t]) > 0])
        if len(ps) > 0 and len(ns) > 0:
            diffs.append(float(np.median(ps) - np.median(ns)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, float(lo), float(hi), len(targets)


def get_design_method(extra_val) -> str:
    if isinstance(extra_val, str) and extra_val.strip().startswith("{"):
        try:
            return str(json.loads(extra_val).get("designMethod", ""))
        except Exception:
            return ""
    return ""


def build_table1_and_s1ab(g2: pd.DataFrame, pos30: pd.DataFrame, neg30: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sources = [
        ("ProteinBase", "ProteinBase"),
        ("Overath2025-meta-analysis", "Overath 2025 meta-analysis"),
        ("Anthropic-Claude-binder-design", "Anthropic Claude binder design"),
        ("Anthropic-ScorpionToxin-Binders", "Anthropic scorpion-toxin"),
        ("BoltzGen-Adaptyv", "BoltzGen-Adaptyv"),
        ("Adaptyv-EGFR-R2", "Adaptyv EGFR R2"),
        ("Adaptyv-EGFR-R1", "Adaptyv EGFR R1"),
    ]

    # Compute exact dedup-first accounting for both positives and negatives
    pos_raw = g2[g2["binding_label"] == 1].copy()
    pos_raw["kd_sort"] = pos_raw["kd_nM"].fillna(np.inf)
    pos_dedup = pos_raw.sort_values(["binder_sequence", "kd_sort"], kind="mergesort").drop_duplicates("binder_sequence")
    pos_kept_map = pos_dedup.set_index("binder_sequence")["source"].to_dict()

    neg_raw = g2[g2["binding_label"] == 0].copy()
    neg_dedup = neg_raw.drop_duplicates("binder_sequence")
    neg_kept_map = neg_dedup.set_index("binder_sequence")["source"].to_dict()

    t1_rows, s1a_rows, s1b_rows = [], [], []
    for raw_src, disp_src in sources:
        # Positives
        pr = pos_raw[pos_raw["source"] == raw_src]
        pr_uniq = pr.drop_duplicates("binder_sequence")
        within_pos = int(len(pr) - len(pr_uniq))
        cross_pos = int(sum(pos_kept_map[s] != raw_src for s in pr_uniq["binder_sequence"]))
        kept_pos_all = pos_dedup[pos_dedup["source"] == raw_src]
        short_pos = int((kept_pos_all["binder_sequence"].str.len() < 30).sum())
        comp_pos = int((pos30["source"] == raw_src).sum())
        assert len(pr) - short_pos - within_pos - cross_pos == comp_pos, f"Pos mismatch for {raw_src}"

        # Negatives (dedup-first accounting; note filter-first short rows in SI footnote)
        nr = neg_raw[neg_raw["source"] == raw_src]
        nr_uniq = nr.drop_duplicates("binder_sequence")
        within_neg = int(len(nr) - len(nr_uniq))
        cross_neg = int(sum(neg_kept_map[s] != raw_src for s in nr_uniq["binder_sequence"]))
        kept_neg_all = neg_dedup[neg_dedup["source"] == raw_src]
        short_neg = int((kept_neg_all["binder_sequence"].str.len() < 30).sum())
        short_neg_rows = int((nr["binder_sequence"].str.len() < 30).sum())
        comp_neg = int((neg30["source"] == raw_src).sum())
        assert len(nr) - short_neg - within_neg - cross_neg == comp_neg, f"Neg mismatch for {raw_src}"

        t1_rows.append(
            {
                "source": disp_src,
                "primary_set_positive": int(len(pr)),
                "composition_positive": comp_pos,
                "primary_set_negative": int(len(nr)),
                "composition_negative": comp_neg,
            }
        )
        s1a_rows.append(
            {
                "source": disp_src,
                "primary_set_positive": int(len(pr)),
                "short_lt30": short_pos,
                "within_source_duplicates": within_pos,
                "cross_source_reassignment": cross_pos,
                "composition_positive": comp_pos,
            }
        )
        s1b_rows.append(
            {
                "source": disp_src,
                "primary_set_negative": int(len(nr)),
                "short_lt30_unique": short_neg,
                "short_lt30_rows": short_neg_rows,
                "within_source_duplicates_dedup_first": within_neg,
                "cross_source_reassignment": cross_neg,
                "composition_negative": comp_neg,
            }
        )

    # Append totals
    t1_df = pd.DataFrame(t1_rows)
    t1_df.loc[len(t1_df)] = [
        "Total",
        int(t1_df["primary_set_positive"].sum()),
        int(t1_df["composition_positive"].sum()),
        int(t1_df["primary_set_negative"].sum()),
        int(t1_df["composition_negative"].sum()),
    ]
    s1a_df = pd.DataFrame(s1a_rows)
    s1a_df.loc[len(s1a_df)] = ["Total"] + [int(s1a_df[c].sum()) for c in s1a_df.columns[1:]]
    s1b_df = pd.DataFrame(s1b_rows)
    s1b_df.loc[len(s1b_df)] = ["Total"] + [int(s1b_df[c].sum()) for c in s1b_df.columns[1:]]
    return t1_df, s1a_df, s1b_df


def build_mhcii_audits(mhc: pd.DataFrame, clean_pos_seqs: set[str], sm_pos: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute exact MHC-II audit tables, fixing M2 column/flag corruption, plus de-contaminated n=190 sensitivity."""
    m = mhc.copy()
    m["strong_per_window"] = 100.0 * m["strong_cores_2"] / m["n_peptides"]
    m["strong_pct_predrows"] = 100.0 * m["strong_cores_2"] / m["n_pred_rows"]
    m["weak_per_window"] = 100.0 * m["weak_cores_5"] / m["n_peptides"]

    comparisons = [
        ("AI_vs_natural_vhh", "Binding-positive vs SAbDab2 VHH", "natural_vhh", None),
        ("AI_vs_clinical_vh", "Binding-positive vs clinical VH", "clinical_vh", None),
        ("AI_vs_clinical_vl", "Binding-positive vs clinical VL", "clinical_vl", None),
        ("AI_vs_natural_vh", "Binding-positive vs SAbDab2 VH", "natural_vh", None),
        ("AI_vs_natural_vhh_length111_130", "Binding-positive vs SAbDab2 VHH, 111-130 aa", "natural_vhh", (111, 130)),
        ("AI_vs_clinical_vh_length111_130", "Binding-positive vs clinical VH, 111-130 aa", "clinical_vh", (111, 130)),
    ]
    metrics = [
        ("strong_core_density_2_per100", "Strong cores per 100 residues", True),
        ("strong_per_window", "Strong cores per 100 windows (collinear 8x, excluded)", False),
        ("strong_pct_predrows", "Strong per predicted row (%)", True),
        ("weak_per_window", "Weak cores per 100 windows", True),
    ]

    def run_audit(df_in: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        rows = []
        for comp_id, comp_lbl, ref_grp, len_rng in comparisons:
            ai = df_in[df_in["group"] == "ai_positive"]
            rf = df_in[df_in["group"] == ref_grp]
            if len_rng is not None:
                ai = ai[(ai["length"] >= len_rng[0]) & (ai["length"] <= len_rng[1])]
                rf = rf[(rf["length"] >= len_rng[0]) & (rf["length"] <= len_rng[1])]
            for mcol, mlbl, inc_s8 in metrics:
                a_v = ai[mcol].dropna().to_numpy(dtype=float)
                r_v = rf[mcol].dropna().to_numpy(dtype=float)
                p = float(mannwhitneyu(a_v, r_v, alternative="two-sided").pvalue)
                rows.append(
                    {
                        "comparison": comp_id,
                        "comparison_label": comp_lbl,
                        "metric": mcol,
                        "metric_label": mlbl,
                        "n_ai": int(len(a_v)),
                        "n_ref": int(len(r_v)),
                        "median_ai": float(np.median(a_v)),
                        "median_ref": float(np.median(r_v)),
                        "p": p,
                        "included_in_S8": bool(inc_s8),
                        "is_length_restricted": len_rng is not None,
                    }
                )
        aud = pd.DataFrame(rows)
        # Split BH (16 full + 8 length-restricted) for audit provenance
        aud["q_bh_split"] = np.nan
        for is_lr in [False, True]:
            mask = aud["is_length_restricted"] == is_lr
            aud.loc[mask, "q_bh_split"] = bh_fdr(aud.loc[mask, "p"].to_numpy())
        # Global 18-test BH on the included_in_S8 metrics (6 comparisons x 3 non-collinear metrics)
        aud["q_bh_18"] = np.nan
        s8_mask = aud["included_in_S8"]
        aud.loc[s8_mask, "q_bh_18"] = bh_fdr(aud.loc[s8_mask, "p"].to_numpy())
        aud = aud.drop(columns=["is_length_restricted"])

        s8 = aud[aud["included_in_S8"]].copy().reset_index(drop=True)
        s8 = s8[
            [
                "comparison_label", "metric_label", "n_ai", "n_ref",
                "median_ai", "median_ref", "p", "q_bh_18", "comparison", "metric",
            ]
        ].rename(columns={"q_bh_18": "q_bh"})
        return aud, s8

    aud_200, s8_200 = run_audit(m)

    # De-contaminated 190 sensitivity (excluding 10 legacy-sampled non-minibinder sequences removed in v1.1.0)
    # Match via seq_id against clean sm_pos
    clean_ids = set(sm_pos["seq_id"])
    m_clean = m[(m["group"] != "ai_positive") | (m["seq_id"].isin(clean_ids))].copy()
    _, s8_190 = run_audit(m_clean)
    return aud_200, s8_200, s8_190


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    base_core = base_dir / "core"
    base_nat = base_dir / "natural_controls"
    base_tables = base_dir.parent / "03_表格"

    parser = argparse.ArgumentParser(description="Reproduce all Paper 2 derived tables and manuscript/SI tables.")
    parser.add_argument("--data-dir", type=Path, default=base_core)
    parser.add_argument("--natural-dir", type=Path, default=base_nat)
    parser.add_argument("--tables-dir", type=Path, default=base_tables)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # Load primary de-contaminated tables
    g2 = pd.read_csv(args.data_dir / "minibinder_gate2_binary.csv", low_memory=False)
    sm = pd.read_csv(args.data_dir / "sequence_metrics.csv.gz", low_memory=False)
    sn = pd.read_csv(args.data_dir / "sequence_metrics_ai_negatives.csv.gz", low_memory=False)
    anth = pd.read_parquet(args.data_dir / "anthropic_design_summary.parquet")
    scope_all = pd.read_csv(args.natural_dir / "natural_controls_scope2.08.csv.gz", low_memory=False)
    scope_alpha = pd.read_csv(args.natural_dir / "scope2.08_alpha_1251.csv", low_memory=False)
    mhc = pd.read_csv(args.data_dir / "iedb_mhcii_metrics.csv", low_memory=False)

    sm["fwy_pct"] = sm["aromatic_frac"] * 100.0
    sn["fwy_pct"] = sn["aromatic_frac"] * 100.0
    scope_all["fwy_pct"] = scope_all["aromatic_frac"] * 100.0
    scope_alpha["fwy_pct"] = scope_alpha["aromatic_frac"] * 100.0

    pos30 = sm[(sm["group"] == "ai_positive") & (sm["length"] >= 30)].copy()
    neg30 = sn[sn["length"] >= 30].copy()
    assert len(pos30) == 1435, len(pos30)
    assert len(neg30) == 5036, len(neg30)

    # ------------------------------------------------------------------
    # 1. Table 1, Table S1a, Table S1b
    # ------------------------------------------------------------------
    t1, s1a, s1b = build_table1_and_s1ab(g2, pos30, neg30)
    t1.to_csv(args.tables_dir / "Table1_primary_and_composition_counts.csv", index=False)
    s1a.to_csv(args.tables_dir / "TableS1a_positive_composition_by_source.csv", index=False)
    s1b.to_csv(args.tables_dir / "TableS1b_negative_composition_by_source.csv", index=False)
    t1.to_csv(args.data_dir / "paper2_source_counts_corrected.csv", index=False)

    # ------------------------------------------------------------------
    # 2. Within-source composition groups, effects, and 5,000-draw target-cluster bootstrap
    #    STRICTLY n_neg = 961 tested Anthropic negatives!
    # ------------------------------------------------------------------
    anth_pos = pos30[pos30["source"] == "Anthropic-Claude-binder-design"].copy()
    anth_neg = neg30[neg30["source"] == "Anthropic-Claude-binder-design"].copy()
    over_pos = pos30[pos30["source"] == "Overath2025-meta-analysis"].copy()
    over_neg = neg30[neg30["source"] == "Overath2025-meta-analysis"].copy()
    assert len(anth_pos) == 354 and len(anth_neg) == 961
    assert len(over_pos) == 345 and len(over_neg) == 2979

    comp_rows, eff_rows, boot_rows = [], [], []
    for cohort, p_df, n_df in [
        ("Anthropic", anth_pos, anth_neg),
        ("Overath outside ProteinBase", over_pos, over_neg),
    ]:
        for state, sub in [(True, p_df), (False, n_df)]:
            comp_rows.append(
                {
                    "cohort": cohort,
                    "binding": state,
                    "n": int(len(sub)),
                    "median_pI": float(sub["pI"].median()),
                    "median_FWY": float(sub["fwy_pct"].median()),
                    "median_length": float(sub["length"].median()),
                }
            )
        for col, mlabel in [("pI", "pI"), ("fwy_pct", "FWY")]:
            delta, pval, lo_s, hi_s = cliff_and_boot_diff(p_df[col].to_numpy(), n_df[col].to_numpy(), rng)
            eff_rows.append(
                {
                    "cohort": cohort,
                    "metric": mlabel,
                    "n_pos": int(len(p_df)),
                    "n_neg": int(len(n_df)),
                    "median_pos": float(p_df[col].median()),
                    "median_neg": float(n_df[col].median()),
                    "median_diff": float(p_df[col].median() - n_df[col].median()),
                    "cliffs_delta": delta,
                    "p": pval,
                    "design_ci_low": lo_s,
                    "design_ci_high": hi_s,
                }
            )
            pt_c, lo_c, hi_c, n_t = target_cluster_bootstrap_diff(p_df, n_df, col, rng, n_boot=N_BOOT_CLUSTER)
            boot_rows.append(
                {
                    "cohort": cohort,
                    "metric": mlabel,
                    "n_pos": int(len(p_df)),
                    "n_neg": int(len(n_df)),
                    "median_diff": pt_c,
                    "cluster_ci_low": lo_c,
                    "cluster_ci_high": hi_c,
                    "n_targets": int(n_t),
                    "n_boot": int(N_BOOT_CLUSTER),
                    "seed": int(args.seed),
                }
            )

    pd.DataFrame(comp_rows).to_csv(args.data_dir / "paper2_composition_groups.csv", index=False)
    pd.DataFrame(eff_rows).to_csv(args.data_dir / "paper2_positive_negative_effects.csv", index=False)
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(args.data_dir / "paper2_positive_negative_cluster_bootstrap.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Source-resolved composition across ALL sources (de-contaminated)
    # ------------------------------------------------------------------
    src_list = [
        ("ProteinBase", "ProteinBase"),
        ("Anthropic-Claude-binder-design", "Anthropic Claude"),
        ("Overath2025-meta-analysis", "Overath outside ProteinBase"),
        ("BoltzGen-Adaptyv", "BoltzGen-Adaptyv"),
        ("Anthropic-ScorpionToxin-Binders", "Anthropic scorpion-toxin"),
        ("Adaptyv-EGFR-R2", "Adaptyv EGFR R2"),
        ("Adaptyv-EGFR-R1", "Adaptyv EGFR R1"),
    ]
    src_rows, pos_src_rows = [], []
    for raw_s, disp_s in src_list:
        ps = pos30[pos30["source"] == raw_s]
        ns = neg30[neg30["source"] == raw_s]
        row = {
            "source": disp_s,
            "source_raw": raw_s,
            "n_pos": int(len(ps)),
            "n_neg": int(len(ns)),
            "len_pos": float(ps["length"].median()) if len(ps) else np.nan,
            "len_neg": float(ns["length"].median()) if len(ns) else np.nan,
            "pI_pos": float(ps["pI"].median()) if len(ps) else np.nan,
            "pI_neg": float(ns["pI"].median()) if len(ns) else np.nan,
            "d_pI": float(ps["pI"].median() - ns["pI"].median()) if (len(ps) and len(ns)) else np.nan,
            "FWY_pos": float(ps["fwy_pct"].median()) if len(ps) else np.nan,
            "FWY_neg": float(ns["fwy_pct"].median()) if len(ns) else np.nan,
            "d_FWY": float(ps["fwy_pct"].median() - ns["fwy_pct"].median()) if (len(ps) and len(ns)) else np.nan,
            "p_MWU_pI": float(mannwhitneyu(ps["pI"], ns["pI"]).pvalue) if (len(ps) >= 2 and len(ns) >= 2) else np.nan,
            "p_MWU_FWY": float(mannwhitneyu(ps["fwy_pct"], ns["fwy_pct"]).pvalue) if (len(ps) >= 2 and len(ns) >= 2) else np.nan,
        }
        src_rows.append(row)
        if len(ps):
            p_med, p_lo, p_hi = bootstrap_median_ci(ps["pI"].to_numpy(), rng)
            f_med, f_lo, f_hi = bootstrap_median_ci(ps["fwy_pct"].to_numpy(), rng)
            pos_src_rows.append(
                {
                    "source": disp_s,
                    "source_raw": raw_s,
                    "n": int(len(ps)),
                    "median_length": float(ps["length"].median()),
                    "median_pI": p_med,
                    "pI_ci_low": p_lo,
                    "pI_ci_high": p_hi,
                    "median_FWY_pct": f_med,
                    "FWY_ci_low": f_lo,
                    "FWY_ci_high": f_hi,
                }
            )
    src_df = pd.DataFrame(src_rows)
    src_df.to_csv(args.data_dir / "paper2_source_resolved_composition.csv", index=False)
    pd.DataFrame(pos_src_rows).to_csv(args.data_dir / "paper2_ai_positive_composition_by_source.csv", index=False)

    # ------------------------------------------------------------------
    # 4. SynthIDBio sensitivity (two-sided + positive-only + dedicated Fig 2d 2-row CSV)
    # ------------------------------------------------------------------
    pos30["designMethod"] = pos30["extra"].map(get_design_method)
    is_syn_pos = pos30["designMethod"].str.startswith("synthidbio", na=False)
    # In neg30, check design_method column from minibinder_gate2_binary.csv
    is_syn_neg = neg30["design_method"].astype(str).str.lower().str.startswith("synthidbio")
    # Also check sn (all lengths) for PB
    sn["is_syn"] = sn["design_method"].astype(str).str.lower().str.startswith("synthidbio")

    assert int(is_syn_pos.sum()) == 539, int(is_syn_pos.sum())
    assert int(is_syn_neg.sum()) == 226, int(is_syn_neg.sum())

    # Dedicated 2-row summary for Figure 2d (all de-contaminated positives vs excluding SynthIDBio positives)
    pos_no_syn = pos30[~is_syn_pos]
    allpos_syn = pd.DataFrame(
        [
            {
                "subset": "All binding-positive designs (de-contaminated)",
                "n": int(len(pos30)),
                "median_pI": float(pos30["pI"].median()),
                "median_aromatic": float(pos30["aromatic_frac"].median()),
                "median_FWY_pct": float(pos30["fwy_pct"].median()),
            },
            {
                "subset": "Excluding SynthIDBio positives (positive-only)",
                "n": int(len(pos_no_syn)),
                "median_pI": float(pos_no_syn["pI"].median()),
                "median_aromatic": float(pos_no_syn["aromatic_frac"].median()),
                "median_FWY_pct": float(pos_no_syn["fwy_pct"].median()),
            },
        ]
    )
    allpos_syn.to_csv(args.data_dir / "paper2_synthidbio_allpos_sensitivity.csv", index=False)

    pb_pos = pos30[pos30["source"] == "ProteinBase"]
    pb_neg30 = neg30[neg30["source"] == "ProteinBase"]
    pb_neg_all = sn[sn["source"] == "ProteinBase"]
    pb_pos_syn = pb_pos[pb_pos["designMethod"].str.startswith("synthidbio", na=False)]
    pb_pos_non = pb_pos[~pb_pos["designMethod"].str.startswith("synthidbio", na=False)]
    pb_neg30_syn = pb_neg30[pb_neg30["design_method"].astype(str).str.lower().str.startswith("synthidbio")]
    pb_neg30_non = pb_neg30[~pb_neg30["design_method"].astype(str).str.lower().str.startswith("synthidbio")]
    pb_neg_all_non = pb_neg_all[~pb_neg_all["is_syn"]]

    syn_specs = [
        ("Pooled all (de-contaminated >=30 aa)", pos30, neg30),
        ("Pooled excl SynthIDBio BOTH (two-sided)", pos_no_syn, neg30[~is_syn_neg]),
        ("Pooled excl SynthIDBio POS only", pos_no_syn, neg30),
        ("ProteinBase all (composition neg n=1,075)", pb_pos, pb_neg30),
        ("ProteinBase all (all neg incl short n=1,103)", pb_pos, pb_neg_all),
        ("ProteinBase excl SynthIDBio BOTH (composition neg)", pb_pos_non, pb_neg30_non),
        ("ProteinBase excl SynthIDBio BOTH (all neg incl short)", pb_pos_non, pb_neg_all_non),
        ("ProteinBase excl SynthIDBio POS only (composition neg)", pb_pos_non, pb_neg30),
        ("ProteinBase SynthIDBio only", pb_pos_syn, pb_neg30_syn),
        ("Anthropic (context)", anth_pos, anth_neg),
        ("Overath outside ProteinBase (context)", over_pos, over_neg),
    ]
    syn_rows = []
    for lbl, p_df, n_df in syn_specs:
        syn_rows.append(
            {
                "subset": lbl,
                "n_pos": int(len(p_df)),
                "n_neg": int(len(n_df)),
                "pI_pos": float(p_df["pI"].median()),
                "pI_neg": float(n_df["pI"].median()),
                "d_pI": float(p_df["pI"].median() - n_df["pI"].median()),
                "FWY_pos": float(p_df["fwy_pct"].median()),
                "FWY_neg": float(n_df["fwy_pct"].median()),
                "d_FWY": float(p_df["fwy_pct"].median() - n_df["fwy_pct"].median()),
                "len_pos": float(p_df["length"].median()),
                "len_neg": float(n_df["length"].median()),
                "p_MWU_FWY": float(mannwhitneyu(p_df["fwy_pct"], n_df["fwy_pct"]).pvalue),
            }
        )
    syn_df = pd.DataFrame(syn_rows)
    syn_df.to_csv(args.data_dir / "paper2_synthidbio_sensitivity.csv", index=False)

    # ------------------------------------------------------------------
    # 5. Table S2: Anthropic subset intersections (1,440 designs)
    # ------------------------------------------------------------------
    has_lbl = anth["binder_final"].notna()
    has_exp = anth["twist_expression_mg_per_mL"].notna()
    has_sec = anth["twist_sec_pct_main_peak"].notna()
    s2_rows = []
    for l_flag in [True, False]:
        for e_flag in [True, False]:
            for s_flag in [True, False]:
                cnt = int(((has_lbl == l_flag) & (has_exp == e_flag) & (has_sec == s_flag)).sum())
                s2_rows.append(
                    {
                        "final_binding_label": "Yes" if l_flag else "No",
                        "expression": "Yes" if e_flag else "No",
                        "sec": "Yes" if s_flag else "No",
                        "n": cnt,
                    }
                )
    s2_df = pd.DataFrame(s2_rows)
    s2_df.loc[len(s2_df)] = ["Total", "", "", int(s2_df["n"].sum())]
    s2_df.to_csv(args.tables_dir / "TableS2_anthropic_subset_intersections.csv", index=False)

    # ------------------------------------------------------------------
    # 6. Table S7: Six clinical-stage VH reference intervals (using charge_density!)
    # ------------------------------------------------------------------
    env_metrics = ["pI", "charge_density", "aromatic_frac", "camsol", "aggrescan_max5", "hydrophobic_frac"]
    clin_vh = sm[sm["group"] == "clinical_vh"].copy()
    bounds = {mcol: (float(np.percentile(clin_vh[mcol].dropna(), 5)), float(np.percentile(clin_vh[mcol].dropna(), 95))) for mcol in env_metrics}

    metric_rates = []
    for mcol in env_metrics:
        lo, hi = bounds[mcol]
        ai_in = (pos30[mcol] >= lo) & (pos30[mcol] <= hi)
        cvh_in = (clin_vh[mcol] >= lo) & (clin_vh[mcol] <= hi)
        metric_rates.append(
            {
                "metric": mcol,
                "clinical_vh_q05": lo,
                "clinical_vh_q95": hi,
                "ai_outside_fraction": float(1.0 - ai_in.mean()),
                "clinical_vh_inside_fraction": float(cvh_in.mean()),
            }
        )
    pd.DataFrame(metric_rates).to_csv(args.data_dir / "paper2_envelope_metric_rates.csv", index=False)

    env_groups = [
        ("ai_positive", "Binding-positive designs", pos30),
        ("ai_negative", "Binding-negative designs", neg30),
        ("natural_vhh", "SAbDab2-derived VHH", sm[sm["group"] == "natural_vhh"]),
        ("clinical_vh", "Clinical-stage VH (self-reference)", clin_vh),
        ("clinical_vl", "Clinical-stage VL", sm[sm["group"] == "clinical_vl"]),
        ("natural_vh", "SAbDab2-derived VH", sm[sm["group"] == "natural_vh"]),
    ]
    env_rows = []
    for gkey, glbl, gdf in env_groups:
        inside = np.ones(len(gdf), dtype=bool)
        for mcol in env_metrics:
            lo, hi = bounds[mcol]
            inside &= (gdf[mcol].to_numpy() >= lo) & (gdf[mcol].to_numpy() <= hi)
        n_in = int(inside.sum())
        n_tot = int(len(gdf))
        env_rows.append(
            {
                "group": gkey,
                "group_label": glbl,
                "n": n_tot,
                "n_inside_all": n_in,
                "percent_inside": float(100.0 * n_in / n_tot),
                "fraction_inside": float(n_in / n_tot),
                "n_outside_all": int(n_tot - n_in),
                "fraction_outside": float((n_tot - n_in) / n_tot),
            }
        )
    env_df = pd.DataFrame(env_rows)
    env_df.to_csv(args.data_dir / "paper2_envelope_joint_groups.csv", index=False)
    env_df[["group_label", "n", "n_inside_all", "percent_inside", "n_outside_all"]].rename(
        columns={
            "group_label": "Group",
            "n_inside_all": "Inside_all_six",
            "percent_inside": "Percent",
            "n_outside_all": "Outside_at_least_one",
        }
    ).to_csv(args.tables_dir / "TableS7_clinical_vh_joint_coverage.csv", index=False)

    # ------------------------------------------------------------------
    # 7. Table S8: MHC-II audits (fixing M2 + transparent n=190 clean sensitivity)
    # ------------------------------------------------------------------
    aud_200, s8_200, s8_190 = build_mhcii_audits(mhc, set(pos30["sequence"]), pos30)
    aud_200.to_csv(args.data_dir / "paper2_mhcii_window_audit.csv", index=False)
    s8_200.to_csv(args.data_dir / "paper2_mhcii_window_audit_S8.csv", index=False)
    s8_190.to_csv(args.data_dir / "paper2_mhcii_window_audit_S8_decontaminated190.csv", index=False)
    s8_200.to_csv(args.tables_dir / "TableS8_mhcii_comparisons.csv", index=False)
    s8_190.to_csv(args.tables_dir / "TableS8_sensitivity_decontaminated190.csv", index=False)

    # ------------------------------------------------------------------
    # 8. Table S9: SCOPe 2.08 natural small-domain controls vs de-contaminated designs
    # ------------------------------------------------------------------
    s9_specs = [
        ("Natural small alpha-helical", scope_alpha, "SCOPe 2.08 class a"),
        ("Natural small classes a-d", scope_all, "SCOPe 2.08 classes a-d"),
        ("Binding-positive designs", pos30, "This study (de-contaminated)"),
        ("Binding-negative designs", neg30, "This study (de-contaminated)"),
    ]
    s9_rows = []
    alpha_pi = scope_alpha["pI"].to_numpy()
    alpha_fwy = scope_alpha["fwy_pct"].to_numpy()
    for lbl, gdf, src_txt in s9_specs:
        pi_m, pi_lo, pi_hi = bootstrap_median_ci(gdf["pI"].to_numpy(), rng)
        fw_m, fw_lo, fw_hi = bootstrap_median_ci(gdf["fwy_pct"].to_numpy(), rng)
        is_design = src_txt.startswith("This study")
        p_pi = float(mannwhitneyu(gdf["pI"], alpha_pi, alternative="two-sided").pvalue) if is_design else np.nan
        p_fw = float(mannwhitneyu(gdf["fwy_pct"], alpha_fwy, alternative="two-sided").pvalue) if is_design else np.nan
        s9_rows.append(
            {
                "group": lbl,
                "n": int(len(gdf)),
                "median_length_aa": float(gdf["length"].median()),
                "median_pI": pi_m,
                "pI_ci95_low": pi_lo,
                "pI_ci95_high": pi_hi,
                "median_FWY_pct": fw_m,
                "FWY_ci95_low": fw_lo,
                "FWY_ci95_high": fw_hi,
                "delta_pI_vs_alpha": float(pi_m - float(np.median(alpha_pi))) if is_design else 0.0,
                "delta_FWY_vs_alpha": float(fw_m - float(np.median(alpha_fwy))) if is_design else 0.0,
                "mwu_p_pI_vs_alpha": p_pi,
                "mwu_p_FWY_vs_alpha": p_fw,
                "source": src_txt,
            }
        )
    s9_df = pd.DataFrame(s9_rows)
    s9_df.to_csv(args.tables_dir / "TableS9_natural_small_domain_benchmarks.csv", index=False)

    # ------------------------------------------------------------------
    # 9. Table S3 (Sequence-metric definitions — now includes Net charge density!),
    #    Table S4 (Source versions), Table S6 (Analysis workflow)
    # ------------------------------------------------------------------
    s3_rows = [
        ("Length", "Number of residues in the designed binder sequence", "residues", "Sequence string", "Sequence length"),
        ("Isoelectric point", "pI from Biopython IsoelectricPoint", "pH units", "Biopython 1.88", "Isoelectric point"),
        ("F/W/Y content", "(nPhe + nTyr + nTrp) / length x 100", "percent of residues", "Biopython/custom sequence function", "F/W/Y percentage"),
        ("Net charge", "Sum of Asp/Glu (-1), Lys/Arg (+1) and His (+0.1) side chains at pH 7.4; no terminal charges", "elementary charge per sequence", "Custom sequence function", "Net charge"),
        ("Net charge density", "Net charge at pH 7.4 divided by sequence length (net_charge / length)", "elementary charge per residue", "Custom sequence function (used in Table S7 six-metric intervals)", "Net charge density"),
        ("Hydrophobic fraction", "Proportion of Ala, Val, Ile, Leu, Met, Phe, Trp, Tyr and Cys", "fraction of residues", "Custom sequence function", "Hydrophobic fraction"),
        ("CamSol-like score", "Custom implementation of four published CamSol residue-parameter sets with seven-residue smoothing; not a call to the original software", "unitless", "Sormanni et al., 2015 parameters; custom implementation", "CamSol-like score"),
        ("AGGRESCAN-like maximum five-residue score", "Maximum mean A3V score over all five-residue windows; not a call to the original software", "unitless", "A3V scale; Conchillo-Sole et al., 2007", "AGGRESCAN-like score"),
    ]
    pd.DataFrame(s3_rows, columns=["Metric", "Definition", "Unit", "Parameter_or_implementation", "Reported_as"]).to_csv(
        args.tables_dir / "TableS3_sequence_metric_definitions.csv", index=False
    )

    s4_rows = [
        ("Anthropic Claude binder design", "v1.0", "2026-12-15", "https://huggingface.co/datasets/Anthropic/claude-protein-binder-design"),
        ("Anthropic scorpion-toxin", "2026 release", "2026-12-15", "https://huggingface.co/datasets/Anthropic/scorpion-toxin-binder-design"),
        ("Overath meta-analysis", "Zenodo record 15722219; bioRxiv 2025.08.14.670059", "2026-12-15", "https://doi.org/10.5281/zenodo.15722219"),
        ("ProteinBase", "v2026-12-01", "2026-12-15", "https://huggingface.co/datasets/adaptyvbio/proteinbase"),
        ("Adaptyv EGFR R1", "Competition release", "2026-12-15", "https://github.com/adaptyvbio/egfr_competition_1"),
        ("Adaptyv EGFR R2", "Competition release", "2026-12-15", "https://github.com/adaptyvbio/egfr_competition_2"),
        ("BoltzGen-Adaptyv", "Dataset release", "2026-12-15", "https://huggingface.co/datasets/boltzgen/adaptyv_data1"),
        ("Twist Bits to Binders", "Zenodo record 20451404", "2026-12-15", "https://doi.org/10.5281/zenodo.20451404"),
        ("SAbDab2", "Zenodo record 23343734", "2026-12-15", "https://doi.org/10.5281/zenodo.23343734"),
        ("TheraSAbDab", "Database snapshot", "2026-12-15", "https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/therasabdab/search/"),
        ("SCOPe 2.08 ASTRAL-40", "2.08 (40% non-redundant)", "2026-12-18", "https://scop.berkeley.edu/downloads/scopeseq-2.08/astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa"),
        ("IEDB MHC-II API", "NetMHCIIpan-4.2 predictions", "2026-12-15", "https://tools.iedb.org/main/tools-api/"),
    ]
    pd.DataFrame(s4_rows, columns=["Source", "Version_or_release", "Access_date", "Identifier"]).to_csv(
        args.tables_dir / "TableS4_source_versions.csv", index=False
    )

    s6_rows = [
        ("Primary dataset curation", "Assemble the de-contaminated 22,690-record master and 7,143-record primary binary-label table (version 1.1.0)", "Curated record master; primary binary-label table"),
        ("Natural small-domain controls", "Parse SCOPe 2.08 ASTRAL-40 FASTA (classes a–d, 50–120 aa, standard 20 AA) and compute pI, F/W/Y and AA fractions", "Natural-control construction step of the released analysis workflow → natural-control sequence table; all-α natural-domain table"),
        ("Sequence-metric calculation", "Compute Biopython pI, F/W/Y, charge density, hydrophobic fraction, CamSol-like, AGGRESCAN-like and 20 AA fractions", "Sequence-metric implementation of the released analysis workflow → design-level sequence-metric table; tested-negative sequence-metric table"),
        ("Composition sensitivity audit", "Evaluate ≥30-aa primary sets vs reinstating 28 short negatives vs dropping 70 shared sequences", "Composition-sensitivity analysis of the released analysis workflow → composition-sensitivity table (Supplementary Table S1c)"),
        ("Fc-fusion association & cluster inference", "Compute raw/partial Spearman correlations, LOTO, sensitivity models, SEC missingness and 5,000-draw target-cluster bootstrap CIs", "Association and cluster-inference step of the released analysis workflow → expression-association table; SEC-missingness table; per-target correlation table (Supplementary Table S5)"),
        ("Source, SynthIDBio, clinical & MHC-II summaries", "Compute within-source cluster bootstraps (961 tested Anthropic negatives), two-sided/one-sided SynthIDBio sensitivity, net charge density for Table S7, and Tables S8 and S9", "Source summary; SynthIDBio sensitivity summary; clinical-reference summary (Supplementary Table S7); MHC-II summary (Supplementary Table S8); natural-control summary (Supplementary Table S9)"),
        ("Figure generation", "Render publication-grade Figures 1–4 (PNG and SVG) directly from curated data and tables", "Figure-generation step of the released analysis workflow → publication figures in PNG and SVG formats"),
    ]
    pd.DataFrame(s6_rows, columns=["Stage", "Purpose", "Principal_input_and_output"]).to_csv(
        args.tables_dir / "TableS6_analysis_workflow.csv", index=False
    )

    # ------------------------------------------------------------------
    # 10. Decontamination Before/After Audit Table (C1 forensic record)
    # ------------------------------------------------------------------
    p_len = float(pos30["length"].median())
    n_len = float(neg30["length"].median())
    p_pi = float(pos30["pI"].median())
    n_pi = float(neg30["pI"].median())
    p_fw = float(pos30["fwy_pct"].median())
    n_fw = float(neg30["fwy_pct"].median())
    bg_pos = pos30[pos30["source"] == "BoltzGen-Adaptyv"]
    ad_pos = pos30[pos30["source"].isin(["Adaptyv-EGFR-R1", "Adaptyv-EGFR-R2"])]
    sc_pos = pos30[pos30["source"] == "Anthropic-ScorpionToxin-Binders"]
    env_p = env_df[env_df["group"] == "ai_positive"].iloc[0]
    env_n = env_df[env_df["group"] == "ai_negative"].iloc[0]
    s9_p = s9_df[s9_df["group"] == "Binding-positive designs"].iloc[0]
    s9_n = s9_df[s9_df["group"] == "Binding-negative designs"].iloc[0]

    audit_rows = [
        ("Primary binary-label records (total)", "7,461 (1,528 pos / 5,933 neg)", "7,143 (1,459 pos / 5,684 neg)", "Removed 318 non-minibinder rows (269 PB VHH/scFv + 22 BoltzGen VHH + 27 PB Other/Peptide)"),
        ("Composition positive sequences (>=30 aa)", "1,504", "1,435", "-69 non-minibinder unique sequences"),
        ("Composition negative sequences (>=30 aa)", "5,282", "5,036", "-246 non-minibinder unique sequences"),
        ("Shared target-discordant sequences (>=30 aa)", "73", "70", "-3 shared non-minibinder sequences"),
        ("Distinct composition sequences (>=30 aa)", "6,713", "6,401", "-312 non-minibinder distinct sequences"),
        ("Pooled positive median length (aa)", "88.0", f"{p_len:.1f}", "Removal of longer VHH/scFv chains"),
        ("Pooled negative median length (aa)", "65.0", f"{n_len:.1f}", "Unchanged (Overath dominates negatives)"),
        ("Pooled positive median pI", "4.8617", f"{p_pi:.4f}", "Slightly more acidic after removing basic VHH/scFv"),
        ("Pooled negative median pI", "5.0662", f"{n_pi:.4f}", "Slightly more acidic after removing basic VHH/scFv"),
        ("Pooled delta pI (pos - neg)", "-0.2044", f"{p_pi - n_pi:+.4f}", "Virtually unchanged"),
        ("Pooled positive median F/W/Y (%)", "4.0595", f"{p_fw:.4f}", "Decreased 0.21 pp after removing aromatic VHH/scFv"),
        ("Pooled negative median F/W/Y (%)", "4.2796", f"{n_fw:.4f}", "Decreased 0.34 pp after removing aromatic VHH/scFv"),
        ("Pooled delta F/W/Y (pos - neg, pp)", "-0.2201", f"{p_fw - n_fw:+.4f}", "Collapsed by 59% from -0.220 pp to -0.091 pp"),
        ("Positive vs SCOPe class a delta pI / delta F/W/Y", "-1.471 / -3.187 pp", f"{s9_p['delta_pI_vs_alpha']:+.3f} / {s9_p['delta_FWY_vs_alpha']:+.3f} pp", "Gap widens slightly after removing VHH/scFv"),
        ("Negative vs SCOPe class a delta pI / delta F/W/Y", "-1.267 / -2.967 pp", f"{s9_n['delta_pI_vs_alpha']:+.3f} / {s9_n['delta_FWY_vs_alpha']:+.3f} pp", "Gap widens slightly after removing VHH/scFv"),
        ("BoltzGen-Adaptyv positives (n, len, pI, F/W/Y)", "n=51, len=115.0, pI=6.99, FWY=8.93%", f"n={len(bg_pos)}, len={bg_pos['length'].median():.1f}, pI={bg_pos['pI'].median():.2f}, FWY={bg_pos['fwy_pct'].median():.2f}%", "Legacy VHH-like centroid was 100% nanobody contamination"),
        ("BoltzGen-Adaptyv negatives (>=30 aa)", "n=151", "n=0", "151/152 primary negs reclassified as VHH/other; 1 remaining neg reassigned to ProteinBase"),
        ("Adaptyv EGFR R1+R2 positives (n, len, pI, F/W/Y)", "n=25 (4 R1 + 21 R2), len=186.0", f"n={len(ad_pos)} (0 R1 + 2 R2), len={ad_pos['length'].median():.1f}, pI={ad_pos['pI'].median():.2f}, FWY={ad_pos['fwy_pct'].median():.2f}%", "Legacy 186-aa length was scFv/VHH contamination (incl. Cetuximab_scFv)"),
        ("Adaptyv EGFR R1+R2 negatives (>=30 aa)", "n=86 (33 R1 + 53 R2)", "n=0", "100% reclassified as VHH/scFv/other/peptide"),
        ("Anthropic scorpion-toxin (pos / neg >=30 aa)", "13 / 30", f"{len(sc_pos)} / {int((neg30['source']=='Anthropic-ScorpionToxin-Binders').sum())}", "19 PB Other/Peptide conflict rows reclassified"),
        ("SynthIDBio exclusion all-positive n / pI / F/W/Y", "965 / pI 4.90 / FWY 4.76%", f"{len(pos_no_syn)} / pI {pos_no_syn['pI'].median():.2f} / FWY {pos_no_syn['fwy_pct'].median():.2f}%", "539 SynthIDBio positives unchanged; remaining positives are 896 true miniproteins"),
        ("Table S7 joint coverage (pos / neg, charge_density)", "25/1,504 (1.66%) / 82/5,282 (1.55%)", f"{int(env_p['n_inside_all'])}/{int(env_p['n'])} ({env_p['percent_inside']:.2f}%) / {int(env_n['n_inside_all'])}/{int(env_n['n'])} ({env_n['percent_inside']:.2f}%)", "Most previously covered designs were contaminating VHH/scFvs!"),
        ("Anthropic cohort (354 pos / 961 neg; 1,254 expr; 1,170 SEC)", "Unchanged sequences; CSVs used n_neg=966", "Strictly n_neg=961 tested negatives; frozen SEED=20261215", "0 Anthropic rows contaminated; fixed M3 CSV/text CI alignment"),
        ("Overath outside ProteinBase (345 pos / 2,979 neg)", "Unchanged sequences", "Unchanged sequences; frozen SEED=20261215", "0 Overath rows contaminated; fixed M3 CSV/text CI alignment"),
        ("ProteinBase (716 pos / 1,075 neg >=30 aa)", "Unchanged sequences", "Unchanged sequences", "ProteinBase already excluded VHH/scFv during upstream curation"),
    ]
    pd.DataFrame(audit_rows, columns=["Metric", "Legacy_v1_0_0", "Audited_v1_1_0", "Explanation"]).to_csv(
        args.tables_dir / "T_audit_decontamination_before_after.csv", index=False
    )

    print("=== TABLE 1 (DE-CONTAMINATED) ===")
    print(t1.to_string(index=False))
    print("\n=== CLUSTER BOOTSTRAP (n_neg=961 Anthropic, SEED=20261215) ===")
    print(boot_df.to_string(index=False))
    print("\n=== SOURCE-RESOLVED COMPOSITION ===")
    print(src_df[["source", "n_pos", "n_neg", "len_pos", "pI_pos", "pI_neg", "d_pI", "FWY_pos", "FWY_neg", "d_FWY"]].to_string(index=False))
    print("\n=== SYNTHIDBIO ALL-POS (FIG 2D) ===")
    print(allpos_syn.to_string(index=False))
    print("\n=== SYNTHIDBIO FULL TABLE ===")
    print(syn_df[["subset", "n_pos", "n_neg", "pI_pos", "pI_neg", "d_pI", "FWY_pos", "FWY_neg", "d_FWY", "p_MWU_FWY"]].to_string(index=False))
    print("\n=== TABLE S7 (charge_density, DE-CONTAMINATED) ===")
    print(env_df[["group_label", "n", "n_inside_all", "percent_inside", "n_outside_all"]].to_string(index=False))
    print("\n=== TABLE S9 (SCOPE vs DE-CONTAMINATED) ===")
    print(s9_df[["group", "n", "median_length_aa", "median_pI", "pI_ci95_low", "pI_ci95_high", "median_FWY_pct", "FWY_ci95_low", "FWY_ci95_high", "delta_pI_vs_alpha", "delta_FWY_vs_alpha", "mwu_p_pI_vs_alpha", "mwu_p_FWY_vs_alpha"]].to_string(index=False))
    print("\n=== TABLE S8 (200 archived, M2 FIXED) ===")
    print(s8_200[["comparison_label", "metric", "n_ai", "n_ref", "median_ai", "median_ref", "p", "q_bh"]].to_string(index=False))
    print("\n=== TABLE S8 SENSITIVITY (190 DE-CONTAMINATED) ===")
    print(s8_190[["comparison_label", "metric", "n_ai", "n_ref", "median_ai", "median_ref", "p", "q_bh"]].to_string(index=False))


if __name__ == "__main__":
    main()
