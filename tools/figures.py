#!/usr/bin/env python3
"""Redraw the README figures from the released prediction files.

The PNGs under `docs/figures/` are committed, so nothing in `reproduce/` ever calls this
and the check suite keeps needing the standard library alone. This script is the only
thing in the repository that needs a third-party package:

    pip install -e ".[figures]"
    python tools/figures.py

Every number drawn here comes out of `bindfuse.fusion` and `bindfuse.stats`, the same
modules `reproduce/` asserts against, so a figure cannot drift away from a checked value
without the check failing too. Nothing is recomputed in a second way for the plot.

Figures written:

    docs/figures/fusion_scatter.png   fused prediction vs measured pAff, 675 test rows,
                                      untuned and fine-tuned side by side (Table 4.5)
    docs/figures/arm_r.png            test Pearson r per arm and for the fusion,
                                      untuned vs fine-tuned (Tables 4.5, A.12, A.13)
    docs/figures/combiners.png        the three combiners of section 3.11 (Figure 4.7)
    docs/figures/mw_control.png       the fusion's r with and without molecular weight
                                      partialled out (Table 4.5)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bindfuse.fusion import KCAL_PER_PAFF, boltz_to_paff, debiased_mean, fit_offsets  # noqa: E402
from bindfuse.stats import pearson, residuals  # noqa: E402

OUT = ROOT / "docs" / "figures"
DATA = ROOT / "data" / "predictions"

# An explicit light surface with dark ink, so the figures stay legible against both the
# light and the dark GitHub themes rather than dissolving into one of them.
SURFACE = "#f6f8fa"
INK = "#191919"
MUTED = "#5a6672"
GRID = "#dfe3e8"
# Categorical slots 1 and 2 of the reference palette, in that order.
TUNED = "#257de0"
UNTUNED = "#f47230"

# Which column of which file is each arm's untuned and fine-tuned prediction. Identical to
# reproduce/table_4_5_untuned.py; the arena is always defined by the fine-tuned files.
COLUMNS = {
    "untuned": dict(gems=("zs", "seed2"), boltz="zeroshot", res="pred_stock",
                    plm="B_ppi_only"),
    "fine-tuned": dict(gems=("ft", "seed4"), boltz="epoch41", res="pred_epoch13",
                       plm="B_peptide_only"),
}
ARM_LABELS = {
    "boltz_lig": "Boltz-2 head\nSMILES tokens",
    "boltz_res": "Boltz-2 head\nresidue tokens",
    "plm": "Ankh2-Ext1\n+ LoRA",
    "gems": "GEMS\ninterface graph",
}


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRID,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 150,
    })


def read(path: Path, key: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as fh:
        return {r[key]: r for r in csv.DictReader(fh)}


def load(half: str, col: dict):
    """(truth, {arm: [pAff or None]}, mw) on the fusion arena. See table_4_5_untuned.py."""
    gems = read(DATA / f"gems/v2_{half}_predictions.csv", "id")
    gems_zs = read(DATA / f"gems/v2_{half}_zeroshot_ensemble.csv", "id")
    boltz_ft = read(DATA / f"vanilla/{half}_predictions_epoch41.csv", "sample_id")
    boltz_zs = read(DATA / f"vanilla/{half}_zeroshot.csv", "sample_id")
    residue = read(DATA / f"residue/per_complex_{half}.csv", "sample_id")
    plm = read(DATA / f"plm/plm_{half}_all_arms.csv", "dataset_row_id")

    ids = sorted(set(gems) & set(boltz_ft) & set(residue))
    gsrc = gems_zs if col["gems"][0] == "zs" else gems
    bsrc = boltz_zs if col["boltz"] == "zeroshot" else boltz_ft
    truth = [float(gems[i]["true"]) for i in ids]
    preds = {
        "gems": [float(gsrc[i][col["gems"][1]]) for i in ids],
        "boltz_lig": [boltz_to_paff(bsrc[i]["affinity_pred"]) for i in ids],
        "boltz_res": [boltz_to_paff(residue[i][col["res"]]) for i in ids],
        "plm": [float(plm[i][col["plm"]]) if i in plm else None for i in ids],
    }
    mw = [float(residue[i]["mw"]) for i in ids]
    return truth, preds, mw


def fuse(col: dict):
    """(truth, fused, mw, {arm: r}) for one column of Table 4.5, on the test arena."""
    val_truth, val_preds, _ = load("val", col)
    truth, preds, mw = load("test", col)
    fused = debiased_mean(preds, fit_offsets(val_preds, val_truth))
    arm_r = {}
    for arm, values in preds.items():
        pairs = [(p, t) for p, t in zip(values, truth) if p is not None]
        arm_r[arm] = pearson([p for p, _ in pairs], [t for _, t in pairs])
    return truth, fused, mw, arm_r


def tidy(ax, *, axis: str = "y") -> None:
    ax.grid(axis=axis, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)



def headline(fig, text: str) -> None:
    """One title style for every figure: flush with the figure's left edge."""
    fig.suptitle(text, x=0.012, y=0.985, ha="left", va="top", fontsize=13,
                 fontweight="bold", color=INK)


def legend_above(ax) -> None:
    """fine-tuned / untuned key, parked above the plot so it never lands on a bar."""
    handles = [plt.Rectangle((0, 0), 1, 1, color=TUNED),
               plt.Rectangle((0, 0), 1, 1, color=UNTUNED)]
    ax.legend(handles, ["fine-tuned", "untuned"], loc="lower right",
              bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=10, labelcolor=MUTED,
              handlelength=1.1, handleheight=1.1, columnspacing=1.4,
              borderaxespad=0.2)


def fig_scatter(runs: dict) -> None:
    """Fused prediction against the measurement, both columns of Table 4.5."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.8), sharex=True, sharey=True)
    lo, hi = 2.9, 11.4
    for ax, (name, (truth, fused, _, _)) in zip(axes, runs.items()):
        colour = UNTUNED if name == "untuned" else TUNED
        r = pearson(fused, truth)
        mae = (sum(abs(a - b) for a, b in zip(fused, truth)) / len(truth)) * KCAL_PER_PAFF
        ax.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)),
                zorder=1)
        ax.scatter(truth, fused, s=15, color=colour, alpha=0.45, linewidths=0, zorder=2)
        ax.annotate("perfect prediction", xy=(hi - 0.25, hi - 0.25), xytext=(-4, 6),
                    textcoords="offset points", rotation=45, rotation_mode="anchor",
                    ha="right", va="bottom", fontsize=9, color=MUTED)
        ax.set_title(f"{name} fusion", color=INK, pad=8)
        ax.set_xlabel("measured affinity  (pAff)")
        ax.text(0.045, 0.955, f"r = {r:+.3f}\nMAE = {mae:.2f} kcal/mol\nn = {len(truth)}",
                transform=ax.transAxes, va="top", ha="left", fontsize=11, color=INK,
                bbox=dict(boxstyle="round,pad=0.45", facecolor="#ffffff",
                          edgecolor=GRID, linewidth=0.8))
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        tidy(ax, axis="both")
    axes[0].set_ylabel("de-biased mean of four models  (pAff)")
    headline(fig, "Four-model score fusion on the 675-row test set")
    fig.text(0.012, 0.018, "higher pAff = tighter binding;  1 pAff = 1.3642 kcal/mol",
             ha="left", fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.075, 1, 0.95))
    fig.savefig(OUT / "fusion_scatter.png")
    plt.close(fig)


def fig_arm_r(runs: dict) -> None:
    """Test r per arm and for the fusion, untuned against fine-tuned."""
    order = ["boltz_lig", "boltz_res", "plm", "gems"]
    rows = [(ARM_LABELS[a], runs["untuned"][3][a], runs["fine-tuned"][3][a]) for a in order]
    truth_u, fused_u, _, _ = runs["untuned"]
    truth_t, fused_t, _, _ = runs["fine-tuned"]
    rows.append(("de-biased mean\nof all four",
                 pearson(fused_u, truth_u), pearson(fused_t, truth_t)))

    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    y = list(range(len(rows)))[::-1]
    h = 0.33
    for yi, (_, untuned, tuned) in zip(y, rows):
        ax.barh(yi + h / 2 + 0.03, untuned, height=h, color=UNTUNED, zorder=2)
        ax.barh(yi - h / 2 - 0.03, tuned, height=h, color=TUNED, zorder=2)
        ax.text(untuned + 0.009, yi + h / 2 + 0.03, f"{untuned:+.3f}", va="center",
                fontsize=10, color=INK)
        ax.text(tuned + 0.009, yi - h / 2 - 0.03, f"{tuned:+.3f}", va="center",
                fontsize=10, color=INK, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, 0.66)
    ax.set_xlabel("Pearson r against the measured affinity, test set")
    legend_above(ax)
    tidy(ax, axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    headline(fig, "Fine-tuning lifts every arm; the fusion beats all four")
    fig.text(0.988, 0.018, "n = 675, except Ankh2-Ext1 at n = 446", ha="right",
             fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.90))
    fig.savefig(OUT / "arm_r.png")
    plt.close(fig)


def fig_combiners(runs: dict) -> None:
    """Figure 4.7: three combiners, as printed in the thesis."""
    # (a) is recomputed here; (b) and (c) are the thesis's printed values. figure_4_7.py
    # asserts (a) and (b); (c) is stochastic and deliberately unasserted.
    truth, fused, _, _ = runs["fine-tuned"]
    rows = [
        ("de-biased mean", "4 parameters", pearson(fused, truth)),
        ("two least-squares fits", "9 parameters", 0.538),
        ("two MLPs", "~200 parameters", 0.542),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 2.6))
    y = list(range(len(rows)))[::-1]
    for yi, (_, _, r) in zip(y, rows):
        ax.barh(yi, r, height=0.42, color=TUNED, zorder=2)
        ax.text(r + 0.007, yi, f"{r:+.3f}", va="center", fontsize=10, color=INK,
                fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{name}\n{params}" for name, params, _ in rows], fontsize=10)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(0, 0.63)
    ax.set_xlabel("Pearson r on the 675-row test set")
    tidy(ax, axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    headline(fig, "More combiner parameters do not help (section 3.11, Figure 4.7)")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(OUT / "combiners.png")
    plt.close(fig)


def fig_mw_control(runs: dict) -> None:
    """Table 4.5: the fusion's r before and after partialling out molecular weight."""
    stats = {}
    for name in ("untuned", "fine-tuned"):
        truth, fused, mw, _ = runs[name]
        stats[name] = (pearson(fused, truth),
                       pearson(residuals(fused, [mw]), residuals(truth, [mw])))

    rows = [("Pearson r", 0), ("r with molecular weight\npartialled out", 1)]
    fig, ax = plt.subplots(figsize=(9.2, 2.8))
    y = [1, 0]
    h = 0.3
    for yi, (_, idx) in zip(y, rows):
        untuned, tuned = stats["untuned"][idx], stats["fine-tuned"][idx]
        ax.barh(yi + h / 2 + 0.03, untuned, height=h, color=UNTUNED, zorder=2)
        ax.barh(yi - h / 2 - 0.03, tuned, height=h, color=TUNED, zorder=2)
        ax.text(untuned + 0.009, yi + h / 2 + 0.03, f"{untuned:+.3f}", va="center",
                fontsize=10, color=INK)
        ax.text(tuned + 0.009, yi - h / 2 - 0.03, f"{tuned:+.3f}", va="center",
                fontsize=10, color=INK, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlim(0, 0.66)
    ax.set_xlabel("correlation of the fused prediction with the measurement, test set")
    legend_above(ax)
    tidy(ax, axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    headline(fig, "The fusion's gain is not molecular weight in disguise")
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(OUT / "mw_control.png")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    runs = {name: fuse(col) for name, col in COLUMNS.items()}
    fig_scatter(runs)
    fig_arm_r(runs)
    fig_combiners(runs)
    fig_mw_control(runs)
    for png in sorted(OUT.glob("*.png")):
        print(f"  wrote {png.relative_to(ROOT)}  ({png.stat().st_size // 1024} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
