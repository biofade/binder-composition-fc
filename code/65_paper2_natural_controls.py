#!/usr/bin/env python3
"""Build Paper 2 SCOPe 2.08 ASTRAL-40 natural small-domain control tables.

Parses the official SCOPe 2.08 ASTRAL-40 non-redundant domain FASTA
(`astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa`), retains soluble domain
classes a-d (excluding membrane proteins [class f] and other non-soluble
classes), restricts sequences to 50-120 residues composed strictly of the
20 standard amino acids, deduplicates exact sequences if any occur, and
computes pI (Biopython IsoelectricPoint), F/W/Y aromatic fraction/percentage,
hydrophobic fraction/percentage, net charge at pH 7.4, charge density, and
all 20 per-residue amino-acid fractions.

Outputs written to `--out-dir`:
  - `natural_controls_scope2.08.csv.gz` (4,344 domains, classes a-d)
  - `scope2.08_alpha_1251.csv` (1,251 domains, class a all-alpha)

Usage:
    python 65_paper2_natural_controls.py \
        --fasta /path/to/astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa \
        --out-dir ../natural_controls
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import pandas as pd
from Bio.SeqUtils.IsoelectricPoint import IsoelectricPoint

STD_AA = "ACDEFGHIKLMNPQRSTVWY"
STD_SET = set(STD_AA)
SOLUBLE_CLASSES = {"a", "b", "c", "d"}
AROM_SET = set("FWY")
HYDRO_SET = set("AVILMFWYC")
CHARGE_PH74 = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}


def parse_astral_fasta(fasta_path: Path) -> Iterator[Tuple[str, str, str]]:
    """Yield (sid, scope_class, sequence) from an ASTRAL SCOPe FASTA file."""
    sid: str | None = None
    scope_class: str | None = None
    chunks: list[str] = []

    with fasta_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if sid is not None and scope_class is not None:
                    yield sid, scope_class, "".join(chunks).upper()
                header = line[1:].strip().split()
                sid = header[0] if header else ""
                # Second token in ASTRAL headers is sunid/sccs like "a.1.1.1"
                sccs = header[1] if len(header) > 1 else ""
                scope_class = sccs.split(".")[0].lower() if sccs else ""
                chunks = []
            else:
                chunks.append(line)
        if sid is not None and scope_class is not None:
            yield sid, scope_class, "".join(chunks).upper()


def compute_domain_metrics(sid: str, scope_class: str, seq: str) -> dict:
    length = len(seq)
    counts = {aa: seq.count(aa) for aa in STD_AA}
    aromatic_frac = sum(counts[a] for a in AROM_SET) / length
    hydrophobic_frac = sum(counts[a] for a in HYDRO_SET) / length
    net_charge = sum(CHARGE_PH74.get(a, 0.0) for a in seq)
    pI = float(IsoelectricPoint(seq).pi())

    row = {
        "sid": sid,
        "scope_class": scope_class,
        "is_alpha": scope_class == "a",
        "sequence": seq,
        "length": length,
        "pI": pI,
        "aromatic_frac": aromatic_frac,
        "aromatic_pct": aromatic_frac * 100.0,
        "hydrophobic_frac": hydrophobic_frac,
        "hydrophobic_pct": hydrophobic_frac * 100.0,
        "net_charge": net_charge,
        "charge_density": net_charge / length,
    }
    for aa in STD_AA:
        row[f"aa_{aa}_frac"] = counts[aa] / length
    return row


def build_natural_controls(
    fasta_path: Path,
    min_len: int = 50,
    max_len: int = 120,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    seen_seqs: set[str] = set()
    for sid, scope_class, seq in parse_astral_fasta(fasta_path):
        if scope_class not in SOLUBLE_CLASSES:
            continue
        if not (min_len <= len(seq) <= max_len):
            continue
        if set(seq) - STD_SET:
            continue
        if seq in seen_seqs:
            continue
        seen_seqs.add(seq)
        rows.append(compute_domain_metrics(sid, scope_class, seq))

    df_all = pd.DataFrame(rows)
    df_alpha = df_all[df_all["is_alpha"]].drop(columns=["is_alpha"]).copy()
    df_alpha["group"] = "natural_small_alpha"
    return df_all, df_alpha


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build SCOPe 2.08 ASTRAL-40 natural small-domain control tables for Paper 2."
    )
    parser.add_argument(
        "--fasta",
        type=Path,
        required=True,
        help="Path to astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "natural_controls",
        help="Output directory for natural_controls_scope2.08.csv.gz and scope2.08_alpha_1251.csv",
    )
    parser.add_argument("--min-len", type=int, default=50)
    parser.add_argument("--max-len", type=int, default=120)
    args = parser.parse_args()

    if not args.fasta.exists():
        raise FileNotFoundError(f"SCOPe ASTRAL FASTA not found: {args.fasta}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_all, df_alpha = build_natural_controls(args.fasta, args.min_len, args.max_len)

    out_all = args.out_dir / "natural_controls_scope2.08.csv.gz"
    out_alpha = args.out_dir / "scope2.08_alpha_1251.csv"
    df_all.to_csv(out_all, index=False, compression="gzip")
    df_alpha.to_csv(out_alpha, index=False)

    print(
        f"SCOPe 2.08 classes a-d: n={len(df_all):,}, med_len={df_all['length'].median():.1f}, "
        f"med_pI={df_all['pI'].median():.4f}, med_FWY={df_all['aromatic_pct'].median():.4f}%"
    )
    print(
        f"SCOPe 2.08 class a:     n={len(df_alpha):,}, med_len={df_alpha['length'].median():.1f}, "
        f"med_pI={df_alpha['pI'].median():.4f}, med_FWY={df_alpha['aromatic_pct'].median():.4f}%"
    )
    print(f"Wrote {out_all}")
    print(f"Wrote {out_alpha}")


if __name__ == "__main__":
    main()
