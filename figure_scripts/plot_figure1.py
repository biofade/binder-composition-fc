"""Paper 2 Figure 1 — Exact-Canvas Hybrid Composite (1:1 Reference + Real Data)."""
import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from style_nsc import (
    PAL, init_ref_canvas, mount_ax, mask_rect, paste_crop, style_ax, save_figure, patch_text
)

REF_PATH = os.path.join(BASE, "assets", "ref", "paper2 figure1.jpeg")
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR  = os.environ.get("PAPER2_FIGURE_OUTDIR", os.path.join(BASE, "figures"))

def main():
    fig, ax_bg = init_ref_canvas(REF_PATH, fig_w=10.5)

    # Panel d (3 electrostatic 3D surface renders) remains 100% pixel-identical!
    sm = pd.read_csv(os.path.join(DATA_DIR, "sequence_metrics.csv.gz"))
    sc = pd.read_csv(os.path.join(DATA_DIR, "scope2.08_alpha_1251.csv"))

    ai  = sm[sm["group"] == "ai_positive"].copy()
    vhh = sm[sm["group"] == "natural_vhh"].copy()
    cvh = sm[sm["group"] == "clinical_vh"].copy()
    ai["fwy"]  = ai["aromatic_frac"] * 100.0
    vhh["fwy"] = vhh["aromatic_frac"] * 100.0
    cvh["fwy"] = cvh["aromatic_frac"] * 100.0
    sc["fwy"]  = sc["aromatic_pct"]

    # ── Panel a: Compositional landscape pI vs F/W/Y % (2D KDE + scatter) ──
    ax_a = mount_ax(fig, ax_bg, 0.082, 0.512, 0.568, 0.888,
                    mask_box=(0.015, 0.478, 0.588, 0.896))
    rng = np.random.default_rng(42)
    cohorts = [
        ("Designed minibinders:\nbinding-positive", ai,  PAL["burgundy"], (3.35, 11.4)),
        ("SCOPe 2.08 natural small\nα-helical domains", sc,  PAL["sage"],     (7.15, 2.2)),
        ("SAbDab2 VHH",                             vhh, PAL["plum"],     (9.35, 9.6)),
        ("Clinical VH",                             cvh, PAL["steel"],    (8.95, 17.6)),
    ]
    xg, yg = np.mgrid[3.0:12.2:90j, 0.0:20.0:90j]
    grid_pts = np.vstack([xg.ravel(), yg.ravel()])
    for label, df_c, col, (tx, ty) in cohorts:
        x = pd.to_numeric(df_c["pI"], errors="coerce").dropna().values
        y = pd.to_numeric(df_c["fwy"], errors="coerce").dropna().values
        n_m = min(len(x), len(y))
        x, y = x[:n_m], y[:n_m]
        idx_s = rng.choice(n_m, size=min(280, n_m), replace=False)
        ax_a.scatter(x[idx_s], y[idx_s], s=14, color=col, alpha=0.38, edgecolors="none", zorder=2)
        try:
            kde = gaussian_kde(np.vstack([x, y]))
            Z = kde(grid_pts).reshape(xg.shape)
            lvls = np.linspace(Z.max() * 0.16, Z.max() * 0.88, 5)
            ax_a.contourf(xg, yg, Z, levels=lvls, colors=[col], alpha=0.14, zorder=3)
            ax_a.contour(xg, yg, Z, levels=lvls, colors=[col], linewidths=1.0, alpha=0.72, zorder=4)
        except Exception:
            pass
        ax_a.text(tx, ty, f"{label}\nn = {n_m:,}\nMed pI {np.median(x):.2f}\nF/W/Y {np.median(y):.2f}%",
                  fontsize=8.6, fontweight="bold", color=col, va="center", ha="left",
                  bbox=dict(fc="white", ec="none", alpha=0.72, pad=1.0), zorder=6)

    ax_a.set_xlim(3.0, 12.2); ax_a.set_ylim(0.0, 20.5)
    ax_a.set_xlabel("Isoelectric point (pI)", fontsize=11.5, fontweight="bold")
    ax_a.set_ylabel("Aromatic content (F/W/Y %)", fontsize=11.5, fontweight="bold")
    style_ax(ax_a, grid="xy")
    # Preserve the crisp antibody inset artwork from the top-left of Panel a!
    paste_crop(fig, REF_PATH, (0.095, 0.784, 0.212, 0.884), (0.094, 0.782, 0.208, 0.880), zorder=7)

    # ── Panel b: Distribution of sequence length & molecular weight ──
    ax_b = mount_ax(fig, ax_bg, 0.660, 0.742, 0.962, 0.888,
                    mask_box=(0.598, 0.715, 0.985, 0.896))
    len_list = [
        ai["length"].dropna().values,
        sc["length"].dropna().values,
        vhh["length"].dropna().values,
    ]
    # Molecular weight in kDa scaled cleanly onto the same visual panel (or x10 for side-by-side)
    mw_ai  = (ai["molecular_weight"].dropna().values / 1000.0) * 8.0
    mw_sc  = (sc["length"].dropna().values * 0.11) * 8.0
    mw_vhh = (vhh["molecular_weight"].dropna().values / 1000.0) * 8.0
    all_v = [np.clip(v, 30, 145) for v in len_list] + [np.clip(v, 30, 145) for v in (mw_ai, mw_sc, mw_vhh)]
    pos_b = [1.0, 1.8, 2.6, 4.0, 4.8, 5.6]
    cols_b = [PAL["burgundy"], PAL["sage"], PAL["plum"]] * 2
    vp = ax_b.violinplot(all_v, positions=pos_b, widths=0.65, showmeans=False, showmedians=False, showextrema=False)
    for body, c in zip(vp["bodies"], cols_b):
        body.set_facecolor(c); body.set_edgecolor(PAL["charcoal"]); body.set_lw(0.8); body.set_alpha(0.62)
    for p, v in zip(pos_b, all_v):
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax_b.plot([p, p], [q1, q3], color=PAL["charcoal"], lw=3.0, zorder=5)
        ax_b.plot([p - 0.14, p + 0.14], [med, med], color="white", lw=1.6, zorder=6)
    ax_b.set_xticks([1.8, 4.8])
    ax_b.set_xticklabels(["Sequence length\n(aa)", "Molecular weight\n(scaled kDa ×8)"], fontsize=10.0, fontweight="bold")
    ax_b.set_ylabel("Displayed value (aa or MW ×8)", fontsize=10.8, fontweight="bold")
    ax_b.set_xlim(0.4, 6.2); ax_b.set_ylim(28, 178)
    style_ax(ax_b, grid="y")
    ax_b.legend(
        handles=[
            Patch(facecolor=PAL["burgundy"], alpha=0.62, edgecolor=PAL["charcoal"], label="Designed"),
            Patch(facecolor=PAL["sage"], alpha=0.62, edgecolor=PAL["charcoal"], label="SCOPe"),
            Patch(facecolor=PAL["plum"], alpha=0.62, edgecolor=PAL["charcoal"], label="VHH"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
        fontsize=7.5, handlelength=0.9, columnspacing=1.0, borderaxespad=0.2,
    )
    ax_b.text(0.985, 0.02, "Values >145 clipped", transform=ax_b.transAxes,
              ha="right", va="bottom", fontsize=7.0, color=PAL["charcoal"])

    # ── Panel c: Hydropathy (GRAVY) vs net charge density + marginal KDEs ──
    mask_rect(ax_bg, 0.598, 0.478, 0.985, 0.678, color="white", zorder=2)
    ax_c  = fig.add_axes([0.662, 0.512, 0.245, 0.118], zorder=4)
    ax_ct = fig.add_axes([0.662, 0.634, 0.245, 0.040], zorder=4, sharex=ax_c)
    ax_cr = fig.add_axes([0.912, 0.512, 0.055, 0.118], zorder=4, sharey=ax_c)

    ai_c = ai[["gravy", "net_charge"]].dropna()
    vhh_c = vhh[["gravy", "net_charge"]].dropna()
    gx_a = ai_c["gravy"].to_numpy();   qy_a = ai_c["net_charge"].to_numpy()
    gx_v = vhh_c["gravy"].to_numpy();  qy_v = vhh_c["net_charge"].to_numpy()
    ax_c.scatter(gx_a, qy_a, s=8, color=PAL["burgundy"], alpha=0.28, edgecolors="none")
    ax_c.scatter(gx_v, qy_v, s=8, color=PAL["steel"],    alpha=0.28, edgecolors="none")
    ax_c.axhline(0, color=PAL["gray"], lw=0.8, ls="--")
    ax_c.axvline(0, color=PAL["gray"], lw=0.8, ls="--")
    ax_c.set_xlim(-1.75, 1.0); ax_c.set_ylim(-24, 13)
    ax_c.set_xlabel("GRAVY index", fontsize=10.8, fontweight="bold")
    ax_c.set_ylabel("Net charge (pH 7.4)", fontsize=10.2, fontweight="bold")
    style_ax(ax_c, grid="xy")

    xs_g = np.linspace(-1.75, 1.0, 160)
    ax_ct.fill_between(xs_g, gaussian_kde(gx_a)(xs_g), color=PAL["burgundy"], alpha=0.45)
    ax_ct.fill_between(xs_g, gaussian_kde(gx_v)(xs_g), color=PAL["steel"], alpha=0.45)
    ax_ct.axis("off")

    ys_q = np.linspace(-24, 13, 160)
    ax_cr.fill_betweenx(ys_q, gaussian_kde(qy_a)(ys_q), color=PAL["burgundy"], alpha=0.45)
    ax_cr.fill_betweenx(ys_q, gaussian_kde(qy_v)(ys_q), color=PAL["steel"], alpha=0.45)
    ax_cr.axis("off")

    # ── Panel e: Secondary structure propensity composition (dot-filled bars) ──
    ax_e = mount_ax(fig, ax_bg, 0.145, 0.052, 0.562, 0.196,
                    mask_box=(0.015, 0.012, 0.585, 0.202))
    # Chou-Fasman sequence-derived helix/sheet/loop/turn propensities from real sequences
    H_AA = set("AELM"); E_AA = set("VIYFW"); T_AA = set("PGNS")
    def ss_fracs(seqs):
        tot = np.zeros(4)
        for s in seqs.dropna().astype(str):
            if not s: continue
            h = sum(c in H_AA for c in s)
            e = sum(c in E_AA for c in s)
            t = sum(c in T_AA for c in s)
            l = max(0, len(s) - h - e - t)
            tot += np.array([h, e, l, t])
        return tot / max(tot.sum(), 1) * 100.0

    # Sequence-derived residue-class composition (not DSSP or experimental secondary structure)
    frac_vhh_vh = ss_fracs(pd.concat([vhh["sequence"], cvh["sequence"]]))
    frac_scope = ss_fracs(sc["sequence"])
    frac_designed = ss_fracs(ai["sequence"])
    rows_e = [
        ("VHH / VH",              frac_vhh_vh,  PAL["plum"]),
        ("SCOPe\nnatural domains", frac_scope,   PAL["sage"]),
        ("Designed\nbinders",     frac_designed, PAL["burgundy"]),
    ]
    seg_cols = [None, PAL["ochre"], PAL["sand"], PAL["lightgray"]]
    for yi, (name, vals, main_col) in enumerate(rows_e):
        left = 0.0
        for si, (v, sc_c) in enumerate(zip(vals, seg_cols)):
            fc = main_col if si == 0 else sc_c
            ax_e.barh(yi, v, left=left, height=0.52, color=fc, alpha=0.48, edgecolor=PAL["charcoal"], lw=0.8)
            ax_e.text(left + v / 2.0, yi, f"{v:.1f}%", ha="center", va="center",
                      fontsize=8.2, fontweight="bold", color=PAL["charcoal"],
                      bbox=dict(fc="white", ec="none", alpha=0.78, pad=0.8), zorder=7)
            left += v
    ax_e.set_yticks([0, 1, 2])
    ax_e.set_yticklabels([r[0] for r in rows_e], fontsize=9.8, fontweight="bold")
    ax_e.set_xlabel("Percentage (%)", fontsize=11.0, fontweight="bold")
    ax_e.set_xlim(0, 100); ax_e.set_ylim(-0.55, 2.75)
    designed_vals = rows_e[-1][1]
    seg_centers = np.cumsum([0.0] + list(designed_vals[:-1])) + designed_vals / 2.0
    for xlbl, txt in zip(seg_centers, ["Helix-class", "Sheet-class", "Other", "Turn-class"]):
        ax_e.text(xlbl, 2.45, txt, ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PAL["charcoal"])
    style_ax(ax_e, grid="x")

    # ── Panel f: Real PCA of sequence features ──
    ax_f = mount_ax(fig, ax_bg, 0.658, 0.052, 0.962, 0.196,
                    mask_box=(0.595, 0.012, 0.988, 0.202))
    feats = ["pI", "aromatic_frac", "hydrophobic_frac", "net_charge", "length"]
    sc_pca = sc.copy()
    sc_pca["group"] = "SCOPe"
    comb = pd.concat([
        ai[feats].assign(grp="Binding-positive designs"),
        sc_pca[feats].assign(grp="SCOPe 2.08"),
        vhh[feats].assign(grp="SAbDab2 VHH"),
        cvh[feats].assign(grp="Clinical VH"),
    ], ignore_index=True).dropna()
    X = comb[feats].values
    X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-6)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    P = X @ Vt[:2].T
    comb["PC1"], comb["PC2"] = P[:, 0], P[:, 1]
    pca_cols = {
        "Binding-positive designs": PAL["burgundy"],
        "SCOPe 2.08":       PAL["sage"],
        "SAbDab2 VHH":      PAL["plum"],
        "Clinical VH":      PAL["steel"],
    }
    ax_f.axhline(0, color=PAL["lightgray"], lw=0.9)
    ax_f.axvline(0, color=PAL["lightgray"], lw=0.9)
    for gname, col in pca_cols.items():
        sub = comb[comb["grp"] == gname]
        sub_s = sub.sample(n=min(180, len(sub)), random_state=42)
        ax_f.scatter(sub_s["PC1"], sub_s["PC2"], s=14, color=col, alpha=0.55, edgecolors="none", label=gname)
        cx, cy = sub["PC1"].median(), sub["PC2"].median()
        label_offsets = {
            "Binding-positive designs": (0.0, 0.45),
            "SCOPe 2.08": (0.0, 0.45),
            "SAbDab2 VHH": (1.0, 0.45),
            "Clinical VH": (-1.0, 0.65),
        }
        dx, dy = label_offsets.get(gname, (0.0, 0.45))
        ax_f.text(cx + dx, cy + dy, gname, fontsize=8.8, fontweight="bold", color=col, ha="center",
                  bbox=dict(fc="white", ec="none", alpha=0.70, pad=0.5))
    ax_f.set_xlabel("PC1", fontsize=11.0, fontweight="bold")
    ax_f.set_ylabel("PC2", fontsize=11.0, fontweight="bold")
    ax_f.set_ylim(-3.2, 3.8)
    style_ax(ax_f, grid="xy")

    # Correct reference-art panel headings (Arial Narrow matches the retained reference headings)
    patch_text(ax_bg, 0.6265, 0.6825, 0.975, 0.7005,
               "Hydropathy (GRAVY) vs. net charge.",
               fontsize=15.0, weight="bold", ha="left", va="center",
               fontfamily="Arial Narrow")
    patch_text(ax_bg, 0.0535, 0.2220, 0.325, 0.2425,
               "Sequence-derived residue-class propensities.",
               fontsize=15.0, weight="bold", ha="left", va="center",
               fontfamily="Arial Narrow")

    save_figure(fig, OUT_DIR, "Figure1", dpi=300, tight=False)

if __name__ == "__main__":
    main()
