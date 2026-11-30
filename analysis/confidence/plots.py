#!/usr/bin/env python3
"""
Appendix-style figures for structural-confidence vs experimental ΔG.
Matches the dark-theme convention of boltz2_results.pdf Appendix A:
 - scatter (metric vs ΔG) with trendline, Linear=lavender / Cyclic=pink, r/rho/n annotations
 - horizontal r-bars for stratified breakdowns (overall, linear/cyclic, length bins, bond type, quartile)
 - confidence-threshold sweep: Pearson r + Spearman rho vs cutoff, retained-n shaded
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

BASE = Path("/home/nilsbeham/Desktop/ppikb_structural_confidence_vs_affinity")
OUT = BASE / "analysis"

BG = "#0e1a2b"; PANEL = "#13263b"; FG = "#dfe7f0"; GRID = "#24384f"
LAV = "#9aa7ff"; PINK = "#ff8fb0"; TEAL = "#3fd9c9"; ORANGE = "#f2a65a"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
    "axes.edgecolor": GRID, "grid.color": GRID, "axes.titlecolor": FG,
    "font.size": 8, "axes.titlesize": 9,
})

m = pd.read_csv(OUT / "joined_data.csv")
m = m[m["experimental_dg"].notna()].copy()
res = pd.read_csv(OUT / "correlations_confidence_vs_dg.csv")
sweep = pd.read_csv(OUT / "threshold_sweep.csv")
dg = "experimental_dg"
CONF = ["confidence", "ptm", "iptm", "plddt", "complex_iplddt",
        "receptor_ptm", "peptide_ptm", "receptor_plddt", "peptide_plddt"]


def scatter(ax, metric):
    for grp, col in [("Linear", LAV), ("Cyclic", PINK)]:
        s = m[m["linear_cyclic"] == grp]
        ax.scatter(s[dg], s[metric], s=7, c=col, alpha=0.45, linewidths=0, label=f"{grp} (n={len(s)})")
    d = m[[dg, metric]].dropna()
    a, b = np.polyfit(d[dg], d[metric], 1)
    xs = np.array([d[dg].min(), d[dg].max()])
    ax.plot(xs, a * xs + b, color=TEAL, lw=1.5)
    r, pr = stats.pearsonr(d[dg], d[metric]); rho, _ = stats.spearmanr(d[dg], d[metric])
    ax.set_title(metric)
    ax.set_xlabel("experimental ΔG (kcal/mol)")
    ax.set_ylabel(metric)
    ax.text(0.03, 0.03, f"r={r:+.3f} (p={pr:.1e})\nρ={rho:+.3f}  n={len(d)}",
            transform=ax.transAxes, fontsize=7, va="bottom",
            bbox=dict(boxstyle="round", fc=BG, ec=GRID, alpha=0.8))
    ax.grid(True, alpha=0.3)


def hbar(ax, labels, rvals, rhovals, ns, title, xlabel="correlation vs ΔG"):
    y = np.arange(len(labels))
    ax.barh(y + 0.18, rvals, height=0.34, color=LAV, label="Pearson r")
    ax.barh(y - 0.18, rhovals, height=0.34, color=ORANGE, label="Spearman ρ")
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.axvline(0, color=FG, lw=0.6)
    for yi, n in zip(y, ns):
        ax.text(0.98, yi, f"n={n}", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=6.5, color=FG, alpha=0.8)
    ax.set_title(title); ax.set_xlabel(xlabel)
    ax.grid(True, axis="x", alpha=0.3)


# ── Figure 1: overview (scatter grid + overall r-by-metric + linear/cyclic) ────
fig1 = plt.figure(figsize=(13, 11))
gs = GridSpec(3, 3, figure=fig1, hspace=0.42, wspace=0.32,
              height_ratios=[1.1, 1.1, 1.2])
fig1.suptitle("PPIKB Stage-1 · Structural confidence vs experimental ΔG · Page 1: "
              "scatter & overall breakdown (n=1,524)", fontsize=11, y=0.98)
for i, met in enumerate(["confidence", "ptm", "receptor_ptm", "iptm", "peptide_plddt", "complex_iplddt"]):
    scatter(fig1.add_subplot(gs[i // 3, i % 3]), met)
# bottom row: overall forest (span all 3 cols via one wide axis)
axf = fig1.add_subplot(gs[2, :])
o = res[res.stratification == "overall"].set_index("metric").loc[CONF]
order = o["pearson_r"].abs().sort_values().index
o = o.loc[order]
hbar(axf, list(o.index), o["pearson_r"].values, o["spearman_rho"].values,
     o["n"].astype(int).values, "Overall: each confidence metric vs ΔG (r and ρ)")
axf.legend(loc="lower right", fontsize=7, facecolor=PANEL, edgecolor=GRID)
fig1.savefig(OUT / "fig1_overview.png", dpi=130, bbox_inches="tight")
print("wrote fig1_overview.png")


# ── Figure 2: stratified breakdowns ───────────────────────────────────────────
fig2 = plt.figure(figsize=(13, 11))
gs2 = GridSpec(2, 2, figure=fig2, hspace=0.34, wspace=0.30)
fig2.suptitle("PPIKB Stage-1 · Structural confidence vs experimental ΔG · Page 2: "
              "stratified breakdowns", fontsize=11, y=0.98)

# (a) linear vs cyclic, per metric: grouped bars of Pearson r
axa = fig2.add_subplot(gs2[0, 0])
lc = res[res.stratification == "linear_cyclic"].pivot(index="metric", columns="stratum", values="pearson_r").loc[CONF]
y = np.arange(len(CONF))
axa.barh(y + 0.2, lc["Linear"].values, height=0.38, color=LAV, label="Linear (n=1440)")
axa.barh(y - 0.2, lc["Cyclic"].values, height=0.38, color=PINK, label="Cyclic (n=84)")
axa.set_yticks(y); axa.set_yticklabels(CONF); axa.axvline(0, color=FG, lw=0.6)
axa.set_title("Pearson r vs ΔG: Linear vs Cyclic"); axa.set_xlabel("Pearson r")
axa.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID); axa.grid(True, axis="x", alpha=0.3)

# (b) peptide-length bins: headline metric receptor_ptm
axb = fig2.add_subplot(gs2[0, 1])
PL = ["<=5", "6-8", "9-10", "11-15", "16-20", "21-30", ">30"]
pl = res[(res.stratification == "peptide_len_bin") & (res.metric == "receptor_ptm")].set_index("stratum").reindex(PL)
hbar(axb, PL, pl["pearson_r"].values, pl["spearman_rho"].values, pl["n"].fillna(0).astype(int).values,
     "receptor_ptm vs ΔG, by peptide length bin")

# (c) receptor-length bins: receptor_ptm
axc = fig2.add_subplot(gs2[1, 0])
RL = ["<=200", "201-400", "401-600", "601-1000", ">1000"]
rl = res[(res.stratification == "receptor_len_bin") & (res.metric == "receptor_ptm")].set_index("stratum").reindex(RL)
hbar(axc, RL, rl["pearson_r"].values, rl["spearman_rho"].values, rl["n"].fillna(0).astype(int).values,
     "receptor_ptm vs ΔG, by receptor length bin")

# (d) bond type (cyclic subset): receptor_ptm, small-n flagged
axd = fig2.add_subplot(gs2[1, 1])
BT = ["SS", "SCSC", "HT", "SCCT", "SCNT"]
bt = res[(res.stratification == "bond_type_cyclic") & (res.metric == "receptor_ptm")].set_index("stratum").reindex(BT)
hbar(axd, BT, bt["pearson_r"].values, bt["spearman_rho"].values, bt["n"].fillna(0).astype(int).values,
     "receptor_ptm vs ΔG, by cyclization bond type (cyclic only)")
axd.text(0.02, 0.02, "small n: not significant (all p>0.15)", transform=axd.transAxes,
         fontsize=7, color=PINK, va="bottom")
fig2.savefig(OUT / "fig2_stratified.png", dpi=130, bbox_inches="tight")
print("wrote fig2_stratified.png")


# ── Figure 3: confidence-threshold sweep + confidence quartile ────────────────
fig3 = plt.figure(figsize=(13, 6.5))
gs3 = GridSpec(1, 2, figure=fig3, wspace=0.28)
fig3.suptitle("PPIKB Stage-1 · Structural confidence vs experimental ΔG · Page 3: "
              "confidence-threshold sweep & quartile", fontsize=11, y=1.0)

axs = fig3.add_subplot(gs3[0, 0])
axn = axs.twinx()
for met, col in [("confidence", TEAL), ("receptor_ptm", LAV), ("iptm", ORANGE)]:
    s = sweep[sweep.metric == met].sort_values("threshold")
    axs.plot(s["frac_retained"], s["pearson_r"], color=col, lw=1.6, label=f"{met} r")
    axs.plot(s["frac_retained"], s["spearman_rho"], color=col, lw=1.0, ls="--", alpha=0.8)
    axn.plot(s["frac_retained"], s["threshold"], color=col, lw=0.6, alpha=0.0)  # keep axes aligned
axs.axhline(0, color=FG, lw=0.6)
axs.set_xlabel("fraction of entries retained (raising the min-confidence cutoff →)")
axs.set_ylabel("correlation vs ΔG  (solid r, dashed ρ)")
axs.invert_xaxis()
axs.set_title("Correlation vs confidence threshold\n(filter metric ≥ cutoff, recompute)")
axs.legend(fontsize=7, facecolor=PANEL, edgecolor=GRID, loc="lower left")
axs.grid(True, alpha=0.3); axn.set_yticks([])

axq = fig3.add_subplot(gs3[0, 1])
Q = ["Q1_low", "Q2", "Q3", "Q4_high"]
q = res[(res.stratification == "confidence_quartile") & (res.metric == "confidence")].set_index("stratum").reindex(Q)
hbar(axq, Q, q["pearson_r"].values, q["spearman_rho"].values, q["n"].fillna(0).astype(int).values,
     "confidence vs ΔG, within confidence quartiles")
fig3.savefig(OUT / "fig3_threshold_quartile.png", dpi=130, bbox_inches="tight")
print("wrote fig3_threshold_quartile.png")
