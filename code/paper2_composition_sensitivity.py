#!/usr/bin/env python3
"""Reproduce Paper 2 Supplementary Table S1c composition sensitivity analyses.

Evaluates three label-specific sequence-set definitions from the de-contaminated
composition tables (de-contaminated v1.1.0):
  1. Current (common >=30-aa filter): 1,435 positive vs. 5,036 negative (70 shared, 6,401 distinct)
  2. Reinstate 28 short negatives (<30 aa): 1,435 positive vs. 5,064 negative (70 shared, 6,429 distinct)
  3. Drop 70 target-discordant shared sequences: 1,365 positive vs. 4,966 negative (0 shared, 6,331 distinct)

Usage:
    python paper2_composition_sensitivity.py \
        --data-dir ../core \
        --out-csv ../core/paper2_table_S1c_sensitivity.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def compute_table_s1c(data_dir: Path) -> pd.DataFrame:
    pos_all = pd.read_csv(data_dir / "sequence_metrics.csv.gz", low_memory=False)
    neg_all = pd.read_csv(data_dir / "sequence_metrics_ai_negatives.csv.gz", low_memory=False)

    pos = pos_all[pos_all["group"] == "ai_positive"].copy()
    pos30 = pos[pos["length"] >= 30].copy()
    neg30 = neg_all[neg_all["length"] >= 30].copy()

    n_short_neg = int((neg_all["length"] < 30).sum())
    shared_seqs = set(pos30["sequence"]).intersection(set(neg30["sequence"]))
    n_shared = len(shared_seqs)

    definitions = [
        ("Current (common >=30-aa filter)", pos30, neg30),
        (f"Reinstate {n_short_neg} short negatives", pos30, neg_all),
        (
            f"Drop {n_shared} shared",
            pos30[~pos30["sequence"].isin(shared_seqs)],
            neg30[~neg30["sequence"].isin(shared_seqs)],
        ),
    ]

    rows = []
    for label, p_df, n_df in definitions:
        p_set = set(p_df["sequence"])
        n_set = set(n_df["sequence"])
        rows.append(
            {
                "definition": label,
                "n_positive": int(len(p_df)),
                "n_negative": int(len(n_df)),
                "n_shared": int(len(p_set.intersection(n_set))),
                "n_distinct": int(len(p_set.union(n_set))),
                "median_pI_pos": float(p_df["pI"].median()),
                "median_pI_neg": float(n_df["pI"].median()),
                "median_pI_diff": float(p_df["pI"].median() - n_df["pI"].median()),
                "median_FWY_pct_pos": float(p_df["aromatic_frac"].median() * 100.0),
                "median_FWY_pct_neg": float(n_df["aromatic_frac"].median() * 100.0),
                "median_FWY_pct_diff": float(
                    (p_df["aromatic_frac"].median() - n_df["aromatic_frac"].median()) * 100.0
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    base_core = Path(__file__).resolve().parent.parent / "core"
    parser = argparse.ArgumentParser(description="Reproduce Paper 2 SI Table S1c.")
    parser.add_argument("--data-dir", type=Path, default=base_core, help="Directory containing sequence_metrics*.csv.gz")
    parser.add_argument("--out-csv", type=Path, default=base_core / "paper2_table_S1c_sensitivity.csv", help="Output CSV path")
    parser.add_argument("--tables-csv", type=Path, default=None, help="Optional secondary copy path in 03_表格/")
    args = parser.parse_args()

    df = compute_table_s1c(args.data_dir)
    print(
        df[
            [
                "definition", "n_positive", "n_negative", "n_shared", "n_distinct",
                "median_pI_pos", "median_pI_neg", "median_pI_diff",
                "median_FWY_pct_pos", "median_FWY_pct_neg", "median_FWY_pct_diff",
            ]
        ].to_string(index=False)
    )
    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_csv, index=False)
    if args.tables_csv is not None:
        args.tables_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.tables_csv, index=False)


if __name__ == "__main__":
    main()
