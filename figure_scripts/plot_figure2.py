"""Paper 2 Figure 2 — Exact-Canvas Hybrid Composite (1:1 Reference + Real Data)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import (
    PAL, CMAP_DIV, init_ref_canvas, mount_ax, mask_rect, style_ax, save_figure, patch_text
)

REF_PATH = os.path.join(BASE, "assets", "ref", "paper2 figure2.jpeg")
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR  = os.environ.get("PAPER2_FIGURE_OUTDIR", os.path.join(BASE, "figures"))
SOURCE_OUT_DIR = os.environ.get("PAPER2_FIGURE_SOURCEDIR", DATA_DIR)

AAS = list("DEKRHNQSTAILMVFWYCGP")

def aa_profile(seqs):
    """Mean 20-AA fraction per sequence, with every sequence weighted equally."""
    rows = []
    for s in seqs.dropna().astype(str):
        if not s:
            continue
        rows.append([s.count(a) / len(s) for a in AAS])
    if not rows:
        raise ValueError("No sequences available for amino-acid composition profile")
    return np.mean(np.asarray(rows, dtype=float), axis=0)

def main():
    fig, ax_bg = init_ref_canvas(REF_PATH, fig_w=10.5)

    sm = pd.read_csv(os.path.join(DATA_DIR, "sequence_metrics.csv.gz"))
    neg = pd.read_csv(os.path.join(DATA_DIR, "sequence_metrics_ai_negatives.csv.gz"))
    sc = pd.read_csv(os.path.join(DATA_DIR, "scope2.08_alpha_1251.csv"))
    sc_all = pd.read_csv(os.path.join(DATA_DIR, "natural_controls_scope2.08.csv.gz"))
    by_src = pd.read_csv(os.path.join(DATA_DIR, "paper2_ai_positive_composition_by_source.csv"))
    syn = pd.read_csv(os.path.join(DATA_DIR, "paper2_synthidbio_allpos_sensitivity.csv"))

    ai  = sm[sm["group"] == "ai_positive"]
    vhh = sm[sm["group"] == "natural_vhh"]
    cvh = sm[sm["group"] == "clinical_vh"]

    # Strict >=30-residue composition sets (the negative file also contains short
    # sequences that are excluded by the audited 30-residue rule).
    pos_df = ai[ai["length"] >= 30].copy()
    neg_df = neg[neg["length"] >= 30].copy()
    assert len(pos_df) == 1435, f"expected 1,435 binding-positive >=30-aa sequences, got {len(pos_df)}"
    assert len(neg_df) == 5036, f"expected 5,036 binding-negative >=30-aa sequences, got {len(neg_df)}"
    assert int(pos_df["length"].min()) >= 30 and int(neg_df["length"].min()) >= 30

    # ── Panel a: 20-AA frequency z-scores vs SAbDab2 VHH baseline ──
    ax_a = mount_ax(fig, ax_bg, 0.232, 0.728, 0.882, 0.878,
                    mask_box=(0.015, 0.715, 0.985, 0.916))
    # Compute per-sequence AA fractions for VHH baseline mean/std
    vhh_mat = np.array([[s.count(a)/max(len(s),1) for a in AAS] for s in vhh["sequence"].dropna().astype(str)])
    mu_b = vhh_mat.mean(0)
    sd_b = vhh_mat.std(0)
    assert np.all(sd_b > 0), "VHH baseline has zero standard deviation for at least one amino acid"
    assert np.allclose(aa_profile(vhh["sequence"]), mu_b, atol=1e-12), \
        "aa_profile must equal the sequence-equal-weight VHH mean"

    cohorts_a = [
        ("Binding-positive designs", pos_df["sequence"]),
        ("Binding-negative designs", neg_df["sequence"]),
        ("SCOPe 2.08 class a", sc["sequence"]),
        ("SCOPe classes a–d",  sc_all["sequence"]),
        ("SAbDab2 VHH",              vhh["sequence"]),
        ("Clinical VH",              cvh["sequence"]),
    ]
    raw_z = np.vstack([(aa_profile(seqs) - mu_b) / sd_b for _, seqs in cohorts_a])
    vhh_row = [i for i, (label, _) in enumerate(cohorts_a) if label == "SAbDab2 VHH"][0]
    vhh_zscore = raw_z[vhh_row]
    assert np.max(np.abs(vhh_zscore)) < 1e-12, \
        f"VHH reference row must be exactly zero relative to itself, max |z| = {np.max(np.abs(vhh_zscore))}"
    Z_mat = np.clip(raw_z, -3.5, 3.5)
    is_clipped = np.abs(raw_z) > 3.5

    # Export every heatmap cell (raw z, displayed clipping, clipping flag) to source CSV.
    os.makedirs(SOURCE_OUT_DIR, exist_ok=True)
    z_rows = []
    for ci, (label, seqs) in enumerate(cohorts_a):
        n_seq = int(seqs.dropna().shape[0])
        for ai_idx, aa in enumerate(AAS):
            z_rows.append({
                "cohort": label,
                "n_sequences": n_seq,
                "amino_acid": aa,
                "amino_acid_index": ai_idx,
                "raw_z": float(raw_z[ci, ai_idx]),
                "display_z": float(Z_mat[ci, ai_idx]),
                "is_clipped": bool(is_clipped[ci, ai_idx]),
                "vhh_baseline_mean": float(mu_b[ai_idx]),
                "vhh_baseline_sd": float(sd_b[ai_idx]),
            })
    pd.DataFrame(z_rows).to_csv(
        os.path.join(SOURCE_OUT_DIR, "Figure2a_amino_acid_zscore_source_data.csv"), index=False
    )
    im = ax_a.imshow(Z_mat, cmap=CMAP_DIV, vmin=-3.5, vmax=3.5, aspect="auto")
    ax_a.set_xticks(range(len(AAS)))
    ax_a.set_xticklabels(AAS, fontsize=10.5, fontweight="bold")
    ax_a.xaxis.tick_top()
    ax_a.set_yticks(range(len(cohorts_a)))
    ax_a.set_yticklabels([c[0] for c in cohorts_a], fontsize=10.2, fontweight="bold")
    for xsep in [1.5, 4.5, 8.5, 13.5, 16.5]:
        ax_a.axvline(xsep, color=PAL["charcoal"], lw=1.1)
    for k in range(len(cohorts_a) + 1):
        ax_a.axhline(k - 0.5, color="white", lw=1.0)
    for gtxt, gx in [("Acidic", 0.5), ("Basic", 3.0), ("Polar", 6.5), ("Hydrophobic", 11.0), ("Aromatic", 15.0), ("Special", 18.0)]:
        ax_a.text(gx, -1.25, gtxt, ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=PAL["charcoal"])
    cax = fig.add_axes([0.900, 0.728, 0.018, 0.150], zorder=5)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("z-score", fontsize=10.2, fontweight="bold")

    # ── Panel b: Relative abundance ratio (D+E)/(F+W+Y) ──
    ax_b = mount_ax(fig, ax_bg, 0.085, 0.522, 0.482, 0.652,
                    mask_box=(0.015, 0.485, 0.495, 0.662))
    def de_fwy(seqs):
        vals = []
        for s in seqs.dropna().astype(str):
            if not s: continue
            de = s.count("D") + s.count("E")
            fwy = s.count("F") + s.count("W") + s.count("Y")
            if fwy > 0:
                vals.append(de / fwy)
        return np.array(vals)
    r_pos = de_fwy(pos_df["sequence"])
    r_neg = de_fwy(neg_df["sequence"])
    r_sc = de_fwy(sc["sequence"])
    r_vhh = de_fwy(vhh["sequence"])
    assert len(r_sc) == 1241, f"expected 1,241 SCOPe ratios, got {len(r_sc)}"
    # Assert the audited sequence counts behind the displayed distributions.
    assert int((pos_df["aromatic_frac"] == 0).sum()) == 46, "expected 46 zero-F/W/Y positives"
    assert int((neg_df["aromatic_frac"] == 0).sum()) == 329, "expected 329 zero-F/W/Y negatives"
    assert len(r_pos) == 1389, f"expected 1,389 positive ratios, got {len(r_pos)}"
    assert len(r_neg) == 4707, f"expected 4,707 negative ratios, got {len(r_neg)}"
    n_pos_above = int(np.sum(r_pos > 8.0))
    n_neg_above = int(np.sum(r_neg > 8.0))
    assert n_pos_above == 348, f"expected 348 positive ratios >8, got {n_pos_above}"
    assert n_neg_above == 1167, f"expected 1,167 negative ratios >8, got {n_neg_above}"
    r_list = [r_pos, r_neg, r_sc, r_vhh]
    bp = ax_b.boxplot(r_list, positions=[0, 1, 2, 3], widths=0.56, patch_artist=True, showfliers=False,
                      medianprops=dict(color=PAL["charcoal"], lw=1.6),
                      whiskerprops=dict(color=PAL["charcoal"], lw=1.0),
                      capprops=dict(color=PAL["charcoal"], lw=1.0))
    for box, col in zip(bp["boxes"], [PAL["navy"], PAL["burgundy"], PAL["sage"], PAL["plum"]]):
        box.set_facecolor(col); box.set_alpha(0.78)
    ax_b.set_xticks([0, 1, 2, 3])
    ax_b.set_xticklabels(["Binding-\npositive", "Binding-\nnegative", "SCOPe\nclass a\n(n = 1,241)", "VHH\n(n = 1,543)"], fontsize=9.2, fontweight="bold")
    ax_b.set_ylabel("(D+E) / (F+W+Y) ratio", fontsize=10.8, fontweight="bold")
    # Box statistics use the untruncated ratios; only the display axis is capped at 8.
    ax_b.set_ylim(0, 8)
    ax_b.text(0.985, 0.98,
              f"Ratio > 8\npositive {n_pos_above:,}/{len(r_pos):,}\nnegative {n_neg_above:,}/{len(r_neg):,}",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=7.8, fontweight="bold",
              color=PAL["charcoal"], bbox=dict(fc="white", ec="none", alpha=0.80, pad=0.6), zorder=6)
    style_ax(ax_b, grid="y")

    # ── Panel c: Source composition centroids across major design cohorts ──
    ax_c = mount_ax(fig, ax_bg, 0.568, 0.522, 0.790, 0.652,
                    mask_box=(0.505, 0.485, 0.988, 0.662))
    src_cols = [PAL["navy"], PAL["ochre"], PAL["plum"], PAL["burgundy"], PAL["sage"], PAL["teal"]]
    for i, r in by_src.head(5).iterrows():
        col = src_cols[i % len(src_cols)]
        px, py = float(r["median_pI"]), float(r["median_FWY_pct"])
        ex_lo = px - float(r["pI_ci_low"])
        ex_hi = float(r["pI_ci_high"]) - px
        ey_lo = py - float(r["FWY_ci_low"])
        ey_hi = float(r["FWY_ci_high"]) - py
        assert ex_lo >= 0 and ex_hi >= 0 and ey_lo >= 0 and ey_hi >= 0, \
            f"bootstrap CI does not bracket median for {r['source']}"
        ax_c.errorbar([px], [py], xerr=[[ex_lo], [ex_hi]], yerr=[[ey_lo], [ey_hi]],
                      fmt="o", color=col, ms=7.5, lw=1.4, capsize=2.5,
                      label=str(r["source"]), zorder=4)
    proteinbase = by_src.loc[by_src["source"] == "ProteinBase"]
    assert len(proteinbase) == 1, "ProteinBase source centroid row is required"
    pb = proteinbase.iloc[0]
    assert np.isclose(float(pb["pI_ci_low"]), 4.7843, atol=1e-4), \
        f"ProteinBase pI CI low changed: {pb['pI_ci_low']}"
    assert np.isclose(float(pb["pI_ci_high"]), 4.8491, atol=1e-4), \
        f"ProteinBase pI CI high changed: {pb['pI_ci_high']}"
    # Add SCOPe natural reference point
    ax_c.scatter([sc["pI"].median()], [sc["aromatic_pct"].median()], s=75, color=PAL["charcoal"], marker="D",
                 label=f"SCOPe class a (n = {len(sc):,})", zorder=5)
    ax_c.set_xlabel("Median pI", fontsize=11.0, fontweight="bold")
    ax_c.set_ylabel("Median F/W/Y %", fontsize=11.0, fontweight="bold")
    style_ax(ax_c, grid="xy")
    # Keep the six-entry source key outside the data field.
    ax_c.legend(loc="upper left", bbox_to_anchor=(1.03, 1.00), borderaxespad=0.0,
                fontsize=7.6, frameon=False, labelspacing=0.42,
                handlelength=1.1, handletextpad=0.35)

    # ── Panel d: SynthIDBio family exclusion sensitivity ──
    mask_rect(ax_bg, 0.012, 0.258, 0.988, 0.438, color="white", zorder=2)
    ax_d1 = fig.add_axes([0.085, 0.302, 0.395, 0.128], zorder=4)
    ax_d2 = fig.add_axes([0.568, 0.302, 0.395, 0.128], zorder=4)

    sub_lbls = []
    for _, r in syn.iterrows():
        label = str(r["subset"])
        if label.startswith("All binding-positive"):
            label = "All binding-positive"
        elif label.startswith("Excluding SynthIDBio"):
            label = "Excluding SynthIDBio"
        sub_lbls.append(f"{label}\n(n = {int(r['n']):,})")
    x_d = np.arange(len(syn))
    d_cols = [PAL["navy"], PAL["burgundy"], PAL["sage"], PAL["ochre"]]
    for i, r in syn.iterrows():
        c = d_cols[i % len(d_cols)]
        ax_d1.plot([i], [r["median_pI"]], marker="o", color=c, ms=8.5, lw=0, zorder=4)
        ax_d1.text(i + 0.08, r["median_pI"], f"{r['median_pI']:.2f}", fontsize=10.2, fontweight="bold", va="center")
        ax_d2.plot([i], [r["median_FWY_pct"]], marker="o", color=c, ms=8.5, lw=0, zorder=4)
        ax_d2.text(i + 0.08, r["median_FWY_pct"], f"{r['median_FWY_pct']:.2f}%", fontsize=10.2, fontweight="bold", va="center")
    for ax_di, yl, ylims in [(ax_d1, "Median pI", (4.0, 5.6)), (ax_d2, "Median F/W/Y %", (3.0, 5.8))]:
        ax_di.set_xticks(x_d)
        ax_di.set_xticklabels(sub_lbls, fontsize=9.2, fontweight="bold")
        ax_di.set_ylabel(yl, fontsize=10.8, fontweight="bold")
        ax_di.set_xlim(-0.4, len(syn) - 0.3)
        ax_di.set_ylim(*ylims)
        style_ax(ax_di, grid="y")

    # ── Panel e: Hierarchical clustering of design cohorts by AA composition ──
    mask_rect(ax_bg, 0.015, 0.012, 0.495, 0.200, color="white", zorder=2)
    top_srcs = ai["source"].value_counts().head(8).index.tolist()
    M_src = np.vstack([(aa_profile(ai.loc[ai["source"] == s, "sequence"]) - mu_b) / sd_b for s in top_srcs])
    Z_row = linkage(M_src, method="ward")
    Z_col = linkage(M_src.T, method="ward")
    r_ord = leaves_list(Z_row); c_ord = leaves_list(Z_col)

    ax_ed_top = fig.add_axes([0.115, 0.145, 0.255, 0.045], zorder=4)
    dendrogram(Z_col, ax=ax_ed_top, color_threshold=0, above_threshold_color=PAL["slate"], no_labels=True)
    ax_ed_top.axis("off")

    ax_ed_left = fig.add_axes([0.042, 0.052, 0.068, 0.090], zorder=4)
    dendrogram(Z_row, ax=ax_ed_left, orientation="left", color_threshold=0, above_threshold_color=PAL["slate"], no_labels=True)
    ax_ed_left.axis("off")

    ax_eh = fig.add_axes([0.115, 0.052, 0.255, 0.090], zorder=4)
    im_e = ax_eh.imshow(np.clip(M_src[np.ix_(r_ord, c_ord)], -3, 3),
                        cmap=CMAP_DIV, vmin=-3, vmax=3, aspect="auto")
    source_short = {
        "ProteinBase": "ProteinBase",
        "Anthropic-Claude-binder-design": "Anthropic",
        "Overath2025-meta-analysis": "Overath",
        "BoltzGen-Adaptyv": "BoltzGen",
        "Anthropic-ScorpionToxin-Binders": "Scorpion",
        "Adaptyv-EGFR-R2": "Adaptyv R2",
    }
    source_counts = ai["source"].value_counts().to_dict()
    ax_eh.set_xticks(range(len(c_ord)))
    ax_eh.set_xticklabels([AAS[i] for i in c_ord], fontsize=7.5,
                          rotation=90, ha="center", va="top")
    ax_eh.set_yticks(range(len(r_ord)))
    ax_eh.set_yticklabels([
        f"{source_short.get(top_srcs[i], top_srcs[i])} ({int(source_counts[top_srcs[i]])})"
        for i in r_ord
    ], fontsize=7.5)
    ax_eh.yaxis.tick_right()
    ax_eh.tick_params(axis="y", length=0, pad=1.2)
    ax_eh.tick_params(axis="x", length=1.5, pad=0.8)
    ax_eh.set_xlabel("")
    cax_e = fig.add_axes([0.490, 0.052, 0.0075, 0.090], zorder=6)
    cb_e = fig.colorbar(im_e, cax=cax_e, ticks=[-3, 0, 3])
    cb_e.ax.tick_params(labelsize=7.5, length=1.5, pad=0.6, width=0.4)
    cb_e.outline.set_linewidth(0.4)
    cb_e.ax.set_title("z-score\n(clipped)", fontsize=7.5, fontweight="bold", pad=1.0)
    # ── Panel f: Real N-terminal 20-position amino acid frequency logo ──
    ax_f = mount_ax(fig, ax_bg, 0.568, 0.054, 0.962, 0.194,
                    mask_box=(0.505, 0.012, 0.988, 0.200))
    seqs_pos = [s for s in ai["sequence"].dropna().astype(str) if len(s) >= 20]
    L_logo = 20
    aa_col = {a: PAL["burgundy"] if a in "DE" else (PAL["navy"] if a in "KRH" else (PAL["sage"] if a in "AILMV" else (PAL["ochre"] if a in "FWY" else PAL["slate"]))) for a in AAS}
    for pos_i in range(L_logo):
        chars = [s[pos_i] for s in seqs_pos]
        tot = max(1, len(chars))
        freqs = sorted([(a, chars.count(a) / tot) for a in AAS], key=lambda t: t[1])
        # Stack the four most frequent residues plus an explicit "Other" residual so
        # each bar represents the full positional composition (100%).
        y_base = 0.0
        for a, fr in freqs[-4:]:
            ax_f.bar(pos_i + 1, fr, bottom=y_base, width=0.78, color=aa_col[a], alpha=0.82, edgecolor="white", lw=0.4)
            ax_f.text(pos_i + 1, y_base + fr * 0.5, a, ha="center", va="center",
                      fontsize=8.2 if fr >= 0.08 else 7.0, fontweight="bold", color="white")
            y_base += fr
        other = max(0.0, 1.0 - y_base)
        if other > 0:
            ax_f.bar(pos_i + 1, other, bottom=y_base, width=0.78, color=PAL["lightgray"],
                     alpha=0.92, edgecolor="white", lw=0.4)
    ax_f.set_xticks(range(1, L_logo + 1, 2))
    ax_f.set_xlabel("N-terminal residue position", fontsize=10.8, fontweight="bold")
    ax_f.set_ylabel("Residue frequency", fontsize=10.8, fontweight="bold")
    ax_f.set_xlim(0.3, L_logo + 0.7); ax_f.set_ylim(0, 1.0)
    style_ax(ax_f, grid="y")

    # Correct reference-art panel heading (Arial Narrow matches the retained reference headings)
    patch_text(ax_bg, 0.5383, 0.2190, 0.922, 0.2390,
               "N-terminal positional residue frequencies.",
               fontsize=15.0, weight="bold", ha="left", va="center",
               fontfamily="Arial Narrow")

    # Panel e clusters data sources, not ligand families. State that explicitly.
    mask_rect(ax_bg, 0.000, 0.196, 0.495, 0.256, color="white", zorder=4)
    ax_bg.text(0.012, 0.252, "e", fontsize=18.5, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="top", zorder=5)
    ax_bg.text(0.040, 0.252,
               "Hierarchical clustering of design sources by\namino acid composition.",
               fontsize=12.2, fontweight="bold", color=PAL["charcoal"],
               ha="left", va="top", linespacing=1.1, zorder=5)

    save_figure(fig, OUT_DIR, "Figure2", dpi=300, tight=False)

if __name__ == "__main__":
    main()
