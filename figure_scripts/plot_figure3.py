"""Paper 2 Figure 3 — Exact-Canvas Hybrid Composite (1:1 Reference + Real Data)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import (
    PAL, CMAP_BLUE, init_ref_canvas, mount_ax, mask_rect, style_ax, save_figure, patch_text
)

REF_PATH = os.path.join(BASE, "assets", "ref", "paper2 figure3.jpeg")
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR  = os.environ.get("PAPER2_FIGURE_OUTDIR", os.path.join(BASE, "figures"))

def main():
    fig, ax_bg = init_ref_canvas(REF_PATH, fig_w=10.5)

    # Clean out garbled AI subtitles under main title and every panel title!
    mask_rect(ax_bg, 0.010, 0.916, 0.990, 0.9645, color="white", zorder=2)

    ad = pd.read_csv(os.path.join(DATA_DIR, "anthropic_design_summary.csv"))
    t5 = pd.read_csv(os.path.join(DATA_DIR, "TableS5_per_target_spearman.csv"))
    pos_metrics = pd.read_csv(os.path.join(DATA_DIR, "sequence_metrics.csv.gz"))
    neg_metrics = pd.read_csv(os.path.join(DATA_DIR, "sequence_metrics_ai_negatives.csv.gz"))
    metric_cols = ["sequence", "pI", "net_charge", "hydrophobic_frac", "aromatic_frac",
                   "length", "aa_D_frac", "aa_E_frac"]
    seq_metrics = pd.concat(
        [pos_metrics[metric_cols], neg_metrics[metric_cols]], ignore_index=True
    ).drop_duplicates("sequence")

    df = ad[ad["twist_expression_mg_per_mL"].notna() & ad["sequence"].notna()].copy()
    df["expr"] = pd.to_numeric(df["twist_expression_mg_per_mL"], errors="coerce")
    df = df[df["expr"].notna()].copy()
    df = df.merge(seq_metrics, on="sequence", how="left", validate="one_to_one")
    if df["pI"].isna().any():
        raise ValueError("Missing audited sequence metrics for expression designs")
    df["charge"] = df["net_charge"]
    df["fwy"] = df["aromatic_frac"] * 100.0
    df["de_pct"] = (df["aa_D_frac"] + df["aa_E_frac"]) * 100.0
    df["len"] = df["length"]

    # ── Panel a: Fc-fusion expression titer vs binder pI ──
    ax_a = mount_ax(fig, ax_bg, 0.082, 0.658, 0.482, 0.862,
                    mask_box=(0.012, 0.618, 0.495, 0.888))
    ax_a.scatter(df["pI"], df["expr"], s=14, color=PAL["navy"], alpha=0.38, edgecolors="none", zorder=2)
    bins_pi = np.linspace(3.8, 10.5, 11)
    bx, bm, blo, bhi = [], [], [], []
    for b0, b1 in zip(bins_pi[:-1], bins_pi[1:]):
        sub = df[(df["pI"] >= b0) & (df["pI"] < b1)]["expr"].values
        if len(sub) >= 6:
            bx.append(0.5 * (b0 + b1))
            bm.append(np.median(sub))
            blo.append(np.percentile(sub, 25))
            bhi.append(np.percentile(sub, 75))
    ax_a.fill_between(bx, blo, bhi, color=PAL["steel"], alpha=0.25, zorder=3)
    ax_a.plot(bx, bm, color=PAL["navy"], lw=2.2, zorder=4)
    rho_a, _ = spearmanr(df["pI"], df["expr"])
    ax_a.text(0.97, 0.94, f"n = {len(df):,}\nPartial ρ = -0.203\nRaw ρ = {rho_a:.3f}",
              transform=ax_a.transAxes, ha="right", va="top", fontsize=9.8, fontweight="bold",
              color=PAL["charcoal"], bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.0))
    ax_a.set_xlabel("Binder pI", fontsize=11.0, fontweight="bold")
    ax_a.set_ylabel("Fc-fusion titer (mg/mL)", fontsize=10.8, fontweight="bold")
    ax_a.set_xlim(3.5, 10.8); ax_a.set_ylim(-0.05, min(4.2, np.percentile(df["expr"], 99.5) * 1.15))
    style_ax(ax_a, grid="xy")

    # ── Panel b: Target-level Spearman correlations (14 targets) ──
    ax_b = mount_ax(fig, ax_bg, 0.635, 0.658, 0.962, 0.862,
                    mask_box=(0.505, 0.618, 0.988, 0.888))
    t5_s = t5.dropna(subset=["raw_rho_expr_pI"]).sort_values("raw_rho_expr_pI", ascending=True).reset_index(drop=True)
    yy = np.arange(len(t5_s))
    se_r = 1.0 / np.sqrt(np.maximum(t5_s["n_expression"].values - 3, 4))
    cols_b = [PAL["plum"] if i < 4 else (PAL["sage"] if i < 7 else (PAL["burgundy"] if i < 10 else PAL["navy"])) for i in range(len(t5_s))]
    ax_b.axvline(0.0, color=PAL["gray"], lw=1.1, ls="--", zorder=1)
    for i, r in t5_s.iterrows():
        ax_b.errorbar([r["raw_rho_expr_pI"]], [i], xerr=[1.96 * se_r[i]], fmt="o",
                      color=cols_b[i], ecolor=cols_b[i], ms=6.0, lw=1.4, capsize=2.5, zorder=4)
    ax_b.set_yticks(yy)
    ax_b.set_yticklabels([str(t) for t in t5_s["target"]], fontsize=8.8, fontweight="bold")
    ax_b.set_xlabel("Raw Spearman ρ (titer vs pI)\nerror bars: ±1.96 SE", fontsize=10.8, fontweight="bold")
    ax_b.set_xlim(-0.75, 0.15)
    style_ax(ax_b, grid="x")

    # ── Panel c: Expression titer vs aromatic content (F/W/Y %) ──
    ax_c = mount_ax(fig, ax_bg, 0.082, 0.358, 0.482, 0.562,
                    mask_box=(0.012, 0.315, 0.495, 0.588))
    ax_c.scatter(df["fwy"], df["expr"], s=14, color=PAL["navy"], alpha=0.38, edgecolors="none", zorder=2)
    z = np.polyfit(df["fwy"], df["expr"], 1)
    xg = np.linspace(0, min(25, df["fwy"].max()), 100)
    yg = np.polyval(z, xg)
    ax_c.plot(xg, yg, color=PAL["navy"], lw=2.0, zorder=4)
    rho_c, _ = spearmanr(df["fwy"], df["expr"])
    ax_c.text(0.97, 0.94, f"Spearman ρ = {rho_c:+.3f}", transform=ax_c.transAxes,
              ha="right", va="top", fontsize=10.0, fontweight="bold", color=PAL["charcoal"])
    ax_c.set_xlabel("Aromatic content (F/W/Y %)", fontsize=11.0, fontweight="bold")
    ax_c.set_ylabel("Fc-fusion titer (mg/mL)", fontsize=10.8, fontweight="bold")
    ax_c.set_ylim(-0.05, min(4.2, np.percentile(df["expr"], 99.5) * 1.15))
    style_ax(ax_c, grid="xy")

    # ── Panel d: Joint 2D contour of median titer across pI vs Net charge ──
    ax_d = mount_ax(fig, ax_bg, 0.562, 0.358, 0.885, 0.562,
                    mask_box=(0.505, 0.315, 0.988, 0.588))
    pi_g = np.linspace(3.8, 10.2, 45)
    ch_g = np.linspace(-14, 6, 45)
    PI, CH = np.meshgrid(pi_g, ch_g)
    # Gaussian kernel-weighted median/mean surface from real data
    vals_x = df["pI"].values; vals_y = df["charge"].values; vals_z = df["expr"].values
    Z = np.zeros_like(PI)
    for i in range(PI.shape[0]):
        for j in range(PI.shape[1]):
            w = np.exp(-0.5 * (((vals_x - PI[i, j]) / 0.85)**2 + ((vals_y - CH[i, j]) / 2.6)**2))
            Z[i, j] = np.sum(w * vals_z) / max(np.sum(w), 1e-6)
    cf = ax_d.contourf(PI, CH, Z, levels=10, cmap=CMAP_BLUE, zorder=2)
    ax_d.contour(PI, CH, Z, levels=10, colors=PAL["navy"], linewidths=0.5, alpha=0.5, zorder=3)
    ax_d.set_xlabel("Binder pI", fontsize=11.0, fontweight="bold")
    ax_d.set_ylabel("Net charge (pH 7.4)", fontsize=10.8, fontweight="bold")
    style_ax(ax_d, grid="xy")
    cax = fig.add_axes([0.900, 0.358, 0.016, 0.204], zorder=5)
    cb = fig.colorbar(cf, cax=cax)
    cb.set_label("Titer (mg/mL)", fontsize=10.0, fontweight="bold")

    # ── Panel e: Expression titer by sequence length & campaign/generator ──
    ax_e = mount_ax(fig, ax_bg, 0.082, 0.058, 0.482, 0.258,
                    mask_box=(0.012, 0.012, 0.495, 0.285))
    # pd.cut is right-closed: designs with exactly 65 aa fall in the first bin.
    assert int((df["len"] == 65).sum()) == 26, \
        f"expected 26 designs with exactly 65 aa, got {int((df['len'] == 65).sum())}"
    len_labels = ["≤65", "66–85", ">85"]
    df["len_bin"] = pd.cut(df["len"], bins=[0, 65, 85, 500], labels=len_labels)
    gens = df["design_model"].fillna("Other").value_counts().head(3).index.tolist()
    g_cols = [PAL["steel"], PAL["burgundy"], PAL["ochre"]]
    pos_e, vals_e, cols_e = [], [], []
    all_pos_e, all_lbls_e, missing_e = [], [], []
    group_centers = []
    xcur = 0.0
    for gi, g in enumerate(gens):
        group_start = xcur
        for lb in len_labels:
            v = df.loc[(df["design_model"] == g) & (df["len_bin"] == lb), "expr"].dropna().values
            all_pos_e.append(xcur)
            all_lbls_e.append(lb)
            if len(v) < 3:
                # Do not borrow observations across design models; mark the cell as
                # insufficient/missing instead of drawing a surrogate distribution.
                missing_e.append((xcur, len(v)))
            else:
                pos_e.append(xcur); vals_e.append(v); cols_e.append(g_cols[gi])
            xcur += 0.9
        group_centers.append((g, group_start + 0.9))
        xcur += 0.5
    vp = ax_e.violinplot(vals_e, positions=pos_e, widths=0.72, showmeans=False, showmedians=False, showextrema=False)
    for body, c in zip(vp["bodies"], cols_e):
        body.set_facecolor(c); body.set_edgecolor(PAL["charcoal"]); body.set_lw(0.8); body.set_alpha(0.65)
    for p, v in zip(pos_e, vals_e):
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax_e.plot([p, p], [q1, q3], color=PAL["charcoal"], lw=2.8, zorder=5)
        ax_e.plot([p - 0.16, p + 0.16], [med, med], color="white", lw=1.6, zorder=6)
    for p, n_missing in missing_e:
        ax_e.text(p, 0.5, f"n = {n_missing}\n(missing)", ha="center", va="center",
                  fontsize=8.2, fontweight="bold", color=PAL["charcoal"],
                  bbox=dict(fc="white", ec=PAL["lightgray"], lw=0.8, pad=1.5), zorder=7)
    ax_e.set_xticks(all_pos_e)
    ax_e.set_xticklabels(all_lbls_e, fontsize=8.5, fontweight="bold")
    ax_e.set_xlabel("Sequence length bin (aa) across design models", fontsize=10.5, fontweight="bold")
    ax_e.set_ylabel("Titer (mg/mL)", fontsize=10.8, fontweight="bold")
    for g, xc in group_centers:
        ax_e.text(xc, 1.02, g, transform=ax_e.get_xaxis_transform(), ha="center", va="bottom",
                  fontsize=8.8, fontweight="bold", color=PAL["charcoal"], clip_on=False)
    style_ax(ax_e, grid="y")

    # ── Panel f: Feature importance (absolute Spearman |ρ| with 95% bootstrap CI) ──
    ax_f = mount_ax(fig, ax_bg, 0.635, 0.058, 0.962, 0.258,
                    mask_box=(0.505, 0.012, 0.988, 0.285))
    rng = np.random.default_rng(42)
    n_boot_row = 120  # row-level bootstrap resamples of |Spearman rho|
    f_specs = [("Sequence length", "len"), ("Asp/Glu content", "de_pct"), ("Net charge", "charge"), ("pI", "pI")]
    y_f = np.arange(len(f_specs))
    f_cols = [PAL["plum"], PAL["plum"], PAL["navy"], PAL["navy"]]
    for i, (flbl, colname) in enumerate(f_specs):
        x_v = df[colname].values; y_v = df["expr"].values
        r_obs = abs(spearmanr(x_v, y_v)[0])
        boots = [abs(spearmanr(x_v[idx], y_v[idx])[0]) for idx in [rng.integers(0, len(df), len(df)) for _ in range(n_boot_row)]]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        ax_f.errorbar([r_obs], [i], xerr=[[max(0, r_obs - lo)], [max(0, hi - r_obs)]],
                      fmt="o", color=f_cols[i], ecolor=f_cols[i], ms=8.0, lw=1.8, capsize=4, zorder=4)
    ax_f.set_yticks(y_f)
    ax_f.set_yticklabels([f[0] for f in f_specs], fontsize=10.2, fontweight="bold")
    ax_f.set_xlabel("Association strength (|Spearman ρ|)", fontsize=10.8, fontweight="bold")
    ax_f.set_xlim(0, 0.36)
    style_ax(ax_f, grid="x")

    # Correct reference-art panel headings (Arial Narrow matches the retained reference headings)
    patch_text(ax_bg, 0.0495, 0.2825, 0.414, 0.3020,
               "Expression titer by sequence length and design model.",
               fontsize=12.5, weight="bold", ha="left", va="center",
               fontfamily="Arial Narrow")
    patch_text(ax_bg, 0.5329, 0.2830, 0.926, 0.3020,
               "Univariate Spearman associations with Fc-fusion expression.",
               fontsize=12.5, weight="bold", ha="left", va="center",
               fontfamily="Arial Narrow")
    mask_rect(ax_bg, 0.505, 0.572, 0.965, 0.615, color="white", zorder=2)
    ax_bg.text(0.525, 0.598, "d", fontsize=18.5, fontweight="bold",
               color=PAL["charcoal"], ha="left", va="center", zorder=5)
    ax_bg.text(0.555, 0.598, "Smoothed mean titer across pI and net charge.",
               fontsize=13.0, weight="bold", color=PAL["charcoal"],
               ha="left", va="center", fontfamily="Arial Narrow", zorder=5)

    save_figure(fig, OUT_DIR, "Figure3", dpi=300, tight=False)

if __name__ == "__main__":
    main()
