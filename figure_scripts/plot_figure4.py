"""Paper 2 Figure 4 — Exact-Canvas Hybrid Composite (1:1 Reference + Real Data)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, mannwhitneyu
from scipy.optimize import minimize

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import (
    PAL, init_ref_canvas, mount_ax, mask_rect, paste_crop, style_ax, save_figure
)

REF_PATH = os.path.join(BASE, "assets", "ref", "paper2 figure4.jpeg")
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR  = os.environ.get("PAPER2_FIGURE_OUTDIR", os.path.join(BASE, "figures"))

def main():
    fig, ax_bg = init_ref_canvas(REF_PATH, fig_w=10.5)

    ad = pd.read_csv(os.path.join(DATA_DIR, "anthropic_design_summary.csv"))
    t5 = pd.read_csv(os.path.join(DATA_DIR, "TableS5_per_target_spearman.csv"))
    pos_metrics = pd.read_csv(os.path.join(DATA_DIR, "sequence_metrics.csv.gz"))
    neg_metrics = pd.read_csv(os.path.join(DATA_DIR, "sequence_metrics_ai_negatives.csv.gz"))
    metric_cols = ["sequence", "pI", "net_charge", "hydrophobic_frac", "aromatic_frac", "length"]
    seq_metrics = pd.concat(
        [pos_metrics[metric_cols], neg_metrics[metric_cols]], ignore_index=True
    ).drop_duplicates("sequence")

    df = ad[ad["twist_expression_mg_per_mL"].notna() & ad["sequence"].notna()].copy()
    df["expr"] = pd.to_numeric(df["twist_expression_mg_per_mL"], errors="coerce")
    df["sec"]  = pd.to_numeric(df["twist_sec_pct_main_peak"], errors="coerce")
    df = df.merge(seq_metrics, on="sequence", how="left", validate="one_to_one")
    if df["pI"].isna().any():
        raise ValueError("Missing audited sequence metrics for expression designs")
    df["charge"] = df["net_charge"]
    df["fwy"]  = df["aromatic_frac"] * 100.0
    df["hydro"] = df["hydrophobic_frac"]

    has_sec = df[df["sec"].notna()].copy()
    no_sec  = df[df["sec"].isna()].copy()

    # ── Panel a: SEC main-peak % vs binder pI (+ preserved chromatogram insets) ──
    ax_a = mount_ax(fig, ax_bg, 0.088, 0.662, 0.482, 0.862,
                    mask_box=(0.012, 0.625, 0.495, 0.868))
    ax_a.scatter(has_sec["pI"], has_sec["sec"], s=14, color=PAL["navy"], alpha=0.35, edgecolors="none", zorder=2)
    bins_pi = np.linspace(3.8, 10.5, 10)
    bx, bm, blo, bhi = [], [], [], []
    for b0, b1 in zip(bins_pi[:-1], bins_pi[1:]):
        sub = has_sec[(has_sec["pI"] >= b0) & (has_sec["pI"] < b1)]["sec"].values
        if len(sub) >= 6:
            bx.append(0.5 * (b0 + b1)); bm.append(np.median(sub))
            blo.append(np.percentile(sub, 25)); bhi.append(np.percentile(sub, 75))
    ax_a.fill_between(bx, blo, bhi, color=PAL["steel"], alpha=0.24, zorder=3)
    ax_a.plot(bx, bm, color=PAL["navy"], lw=2.2, zorder=4)
    ax_a.set_xlabel("Binder pI", fontsize=11.0, fontweight="bold")
    ax_a.set_ylabel("SEC main-peak (%)", fontsize=10.8, fontweight="bold")
    ax_a.set_xlim(3.5, 10.8); ax_a.set_ylim(-4, 105)
    style_ax(ax_a, grid="xy")
    # Preserve the 2 crisp SEC chromatogram insets from the reference!
    paste_crop(fig, REF_PATH, (0.392, 0.748, 0.484, 0.858), (0.392, 0.752, 0.480, 0.856), zorder=7)

    # ── Panel b: SEC main-peak % vs aromatic content (F/W/Y %) ──
    ax_b = mount_ax(fig, ax_bg, 0.575, 0.662, 0.962, 0.862,
                    mask_box=(0.505, 0.625, 0.988, 0.868))
    ax_b.scatter(has_sec["fwy"], has_sec["sec"], s=14, color=PAL["navy"], alpha=0.35, edgecolors="none", zorder=2)
    z = np.polyfit(has_sec["fwy"], has_sec["sec"], 1)
    xg = np.linspace(0, min(25, has_sec["fwy"].max()), 100)
    yg = np.polyval(z, xg)
    ax_b.plot(xg, yg, color=PAL["navy"], lw=2.0, zorder=4)
    rho_b, _ = spearmanr(has_sec["fwy"], has_sec["sec"])
    ax_b.text(0.97, 0.94, f"Spearman ρ = {rho_b:+.3f}", transform=ax_b.transAxes,
              ha="right", va="top", fontsize=9.8, fontweight="bold", color=PAL["charcoal"])
    ax_b.set_xlabel("Aromatic content (F/W/Y %)", fontsize=11.0, fontweight="bold")
    ax_b.set_ylabel("SEC main-peak (%)", fontsize=10.8, fontweight="bold")
    ax_b.set_ylim(-4, 105)
    style_ax(ax_b, grid="xy")

    # ── Panel c: SEC missingness analysis & low-expression assay floor ──
    ax_c = mount_ax(fig, ax_bg, 0.088, 0.356, 0.482, 0.560,
                    mask_box=(0.012, 0.312, 0.495, 0.568))
    v1 = has_sec["expr"].dropna().values
    v2 = no_sec["expr"].dropna().values
    vp = ax_c.violinplot([v1, v2], positions=[0, 1], widths=0.68, showmeans=False, showmedians=False, showextrema=False)
    for body, col in zip(vp["bodies"], [PAL["steel"], PAL["ochre"]]):
        body.set_facecolor(col); body.set_edgecolor(PAL["charcoal"]); body.set_lw(1.0); body.set_alpha(0.55)
    for p, v in zip([0, 1], [v1, v2]):
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax_c.add_patch(plt.Rectangle((p - 0.10, q1), 0.20, q3 - q1, fc="white", ec=PAL["charcoal"], lw=1.0, alpha=0.85, zorder=5))
        ax_c.plot([p - 0.10, p + 0.10], [med, med], color=PAL["charcoal"], lw=1.8, zorder=6)
    _, p_mwu = mannwhitneyu(v1, v2)
    ymax_c = np.percentile(v1, 99) * 1.18
    ax_c.plot([0, 0, 1, 1], [ymax_c * 0.90, ymax_c * 0.95, ymax_c * 0.95, ymax_c * 0.90], color=PAL["charcoal"], lw=1.1)
    ax_c.text(0.5, ymax_c * 0.97, f"Mann-Whitney U\nP = {p_mwu:.1e}", ha="center", va="bottom",
              fontsize=9.6, fontweight="bold", color=PAL["charcoal"])
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels([f"Reported SEC\n(n = {len(has_sec):,})", f"Missing SEC\n(n = {len(no_sec):,})"], fontsize=9.8, fontweight="bold")
    ax_c.set_ylabel("Purified titer (mg/mL)", fontsize=10.8, fontweight="bold")
    ax_c.set_ylim(-0.08, ymax_c * 1.16)
    style_ax(ax_c, grid="y")

    # ── Panel d: SEC main-peak categories vs isoelectric point ──
    ax_d = mount_ax(fig, ax_bg, 0.575, 0.356, 0.962, 0.560,
                    mask_box=(0.505, 0.312, 0.988, 0.568))
    edges = [0, 5.0, 6.5, 8.0, 9.5, 14.0]
    blbls = ["<5.0", "5.0–6.5", "6.5–8.0", "8.0–9.5", ">9.5"]
    has_sec["pi_bin"] = pd.cut(has_sec["pI"], bins=edges, labels=blbls)
    mono, part, agg, n_bins = [], [], [], []
    for bl in blbls:
        sub = has_sec[has_sec["pi_bin"] == bl]["sec"].values
        n_bins.append(int(len(sub)))
        tot = max(1, len(sub))
        mono.append(100.0 * np.sum(sub >= 85) / tot)
        part.append(100.0 * np.sum((sub >= 50) & (sub < 85)) / tot)
        agg.append(100.0 * np.sum(sub < 50) / tot)
    assert n_bins == [859, 255, 23, 30, 3], f"unexpected pI-bin sample sizes: {n_bins}"
    assert sum(n_bins) == 1170
    xd = np.arange(len(blbls))
    ax_d.bar(xd, mono, width=0.58, color=PAL["navy"], alpha=0.82, label="SEC main peak ≥85%")
    ax_d.bar(xd, part, bottom=mono, width=0.58, color=PAL["ochre"], alpha=0.82, label="50–<85%")
    ax_d.bar(xd, agg, bottom=np.array(mono) + np.array(part), width=0.58, color=PAL["burgundy"], alpha=0.82, label="<50%")
    for xi, n_i in zip(xd, n_bins):
        ax_d.text(xi, 102.0, f"n = {n_i}", ha="center", va="bottom", fontsize=8.4,
                  fontweight="bold",
                  color=PAL["burgundy"] if n_i == 3 else PAL["charcoal"])
    ax_d.set_xticks(xd); ax_d.set_xticklabels(blbls, fontsize=9.8, fontweight="bold")
    ax_d.set_xlabel("Binder pI bin", fontsize=10.8, fontweight="bold")
    ax_d.set_ylabel("% of designs", fontsize=10.8, fontweight="bold")
    ax_d.set_ylim(0, 132)
    ax_d.set_yticks([0, 20, 40, 60, 80, 100])
    style_ax(ax_d, grid="y")
    ax_d.legend(loc="upper center", ncol=3, fontsize=8.2, frameon=False, handlelength=1.0, columnspacing=0.6)
    # Replace the two inherited reference headings that used obsolete endpoint
    # names. The plotted outcomes and legends are SEC main-peak percentages.
    mask_rect(ax_bg, 0.535, 0.583, 0.988, 0.619, color="white", zorder=6)
    ax_bg.text(0.545, 0.600, "SEC main-peak category vs. isoelectric point.",
               ha="left", va="center", fontsize=13.2, fontweight="bold",
               color=PAL["charcoal"], zorder=7)

    # ── Panel e: Target-level SEC correlations with pI ──
    ax_e = mount_ax(fig, ax_bg, 0.208, 0.056, 0.482, 0.258,
                    mask_box=(0.012, 0.012, 0.495, 0.268))
    t5_sec = t5.dropna(subset=["raw_rho_sec_pI"]).sort_values("raw_rho_sec_pI", ascending=True).reset_index(drop=True)
    ye = np.arange(len(t5_sec))
    se_e = 1.0 / np.sqrt(np.maximum(t5_sec["n_sec"].values - 3, 4))
    ax_e.axvline(0.0, color=PAL["gray"], ls="--", lw=1.0)
    ax_e.errorbar(t5_sec["raw_rho_sec_pI"], ye, xerr=1.96 * se_e, fmt="o",
                  color=PAL["navy"], ecolor=PAL["steel"], ms=5.8, lw=1.3, capsize=2.5, zorder=4)
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([str(t) for t in t5_sec["target"]], fontsize=8.5, fontweight="bold")
    ax_e.set_xlabel("Spearman ρ (SEC vs pI)\nerror bars: ±1.96 SE", fontsize=10.5, fontweight="bold")
    style_ax(ax_e, grid="x")

    # ── Panel f: Multivariate logistic regression OR for SEC main peak ≥85% ──
    ax_f = mount_ax(fig, ax_bg, 0.678, 0.056, 0.962, 0.258,
                    mask_box=(0.505, 0.012, 0.988, 0.268))
    X = has_sec[["pI", "charge", "hydro"]].values
    X_std = (X - X.mean(0)) / np.maximum(X.std(0), 1e-6)
    X_aug = np.column_stack([np.ones(len(X_std)), X_std])
    y_bin = (has_sec["sec"].values >= 85.0).astype(float)
    def nll(w):
        z = np.clip(X_aug @ w, -20, 20)
        p = 1.0 / (1.0 + np.exp(-z))
        return -np.sum(y_bin * np.log(p + 1e-9) + (1 - y_bin) * np.log(1 - p + 1e-9)) + 0.01 * np.sum(w[1:]**2)
    res = minimize(nll, np.zeros(4), method="BFGS")
    w = res.x[1:]
    # Fisher information standard errors
    p_hat = 1.0 / (1.0 + np.exp(-np.clip(X_aug @ res.x, -20, 20)))
    H = (X_aug.T * (p_hat * (1 - p_hat))) @ X_aug + np.diag([0, 0.02, 0.02, 0.02])
    se_w = np.sqrt(np.diag(np.linalg.inv(H)))[1:]
    ors = np.exp(w)
    lo_or = np.exp(w - 1.96 * se_w)
    hi_or = np.exp(w + 1.96 * se_w)
    yf = [2, 1, 0]
    ax_f.axvline(1.0, color=PAL["gray"], ls="--", lw=1.1)
    for idx_k, (yy_k, c_k) in enumerate(zip(yf, [PAL["navy"], PAL["plum"], PAL["plum"]])):
        ax_f.errorbar([ors[idx_k]], [yy_k],
                      xerr=[[max(0, ors[idx_k] - lo_or[idx_k])], [max(0, hi_or[idx_k] - ors[idx_k])]],
                      fmt="o", color=c_k, ecolor=c_k, ms=8.5, lw=1.8, capsize=4, zorder=4)
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels(["pI (per SD)", "Net charge (per SD)", "Hydrophobic\nfraction (per SD)"], fontsize=10.0, fontweight="bold")
    ax_f.set_xlabel("Odds ratio (SEC main peak ≥85%)", fontsize=10.5, fontweight="bold")
    ax_f.set_xlim(0.2, max(2.2, hi_or.max() * 1.15))
    ax_f.set_ylim(-0.5, 2.5)
    style_ax(ax_f, grid="x")
    mask_rect(ax_bg, 0.535, 0.268, 0.988, 0.334, color="white", zorder=6)
    ax_bg.text(0.545, 0.300, "Multivariate logistic model of\nSEC main peak ≥85%.",
               ha="left", va="center", fontsize=13.2, fontweight="bold",
               color=PAL["charcoal"], linespacing=1.12, zorder=7)
    # Replace the reference title (which names an aggregation endpoint) with the
    # actual SEC main-peak endpoint.
    mask_rect(ax_bg, 0.010, 0.928, 0.990, 0.992, color="white", zorder=2)
    ax_bg.text(0.020, 0.960,
               "Figure 4 | SEC main-peak profiles and categories, and the low-expression assay floor.",
               ha="left", va="center", fontsize=14.0, fontweight="bold",
               color=PAL["charcoal"], zorder=5)

    save_figure(fig, OUT_DIR, "Figure4", dpi=300, tight=False)

if __name__ == "__main__":
    main()
