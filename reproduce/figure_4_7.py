#!/usr/bin/env python3
"""Figure 4.7, panels (a) and (b): the de-biased mean and the least-squares combiners.

Figure 4.7 compares the three combiners of Section 3.11 on the 675-row test set:

    (a) de-biased mean, 4 free parameters   r = 0.573   rho = 0.567
    (b) two least-squares fits, 9 params    r = 0.538   rho = 0.537
    (c) two MLPs, ~200 params               r = 0.542   rho = 0.539

Panel (a)'s Pearson r is already asserted by `table_4_5.py`. This script adds its Spearman
rho and both of panel (b)'s statistics.

Panel (b) is the grouped least-squares combiner: test rows are grouped by which models
cover them, each group is fitted on the validation rows of that same group, and the two
sets of predictions are pooled. Here that is two groups, because only the PLM arm has
gaps: canonical peptides, where all four models predict, and non-canonical ones, where
the PLM does not. `fusion/peptide_ensemble.py` is the implementation the thesis ran; it
solves with numpy's SVD least squares. This script repeats the same fit through
`bindfuse.stats.ols_beta`, which solves the normal equations with Gaussian elimination,
so that `check_thesis.py` keeps needing nothing but the standard library. The design is
small and well conditioned, and the two solvers agree far inside this script's tolerance.

**Panel (c) is not asserted.** The MLP combiner trains with Adam and selects width and
learning rate by cross-validation; its result depends on initialisation and on library
versions, so a fixed expected value would assert the environment rather than the method.
`fusion/mlp_combiner.py` reproduces it, and `docs/COVERAGE.md` records why no number is
checked here.

Panels (d) to (f) repeat all three on the filtered subset (n = 605, receptor clusters shared
between validation and test removed). The filtered membership is not in a released file, so
those panels stay unasserted; the thesis reports their MAEs as 1.467, 1.514 and (c).

Usage:
    python reproduce/figure_4_7.py
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bindfuse.fusion import boltz_to_paff, debiased_mean, fit_offsets  # noqa: E402
from bindfuse.stats import ols_apply, ols_beta, pearson, spearman  # noqa: E402

ARMS = ("gems", "boltz_lig", "boltz_res", "plm")

EXPECTED = {
    "debiased_mean": {"r": 0.573, "rho": 0.567},
    "grouped_ols": {"r": 0.538, "rho": 0.537},
}
TOLERANCE = 0.001

# Below this many validation rows sharing a group's exact availability pattern, the group
# is fitted instead on every validation row that carries the columns it needs. Matches
# `grouped_ols(min_rows=40)` in fusion/peptide_ensemble.py.
MIN_ROWS = 40


def read(path, key):
    with open(path, encoding="utf-8") as fh:
        return {r[key]: r for r in csv.DictReader(fh)}


def load(root, half):
    """Return (ids, truth, {arm: [prediction or None]}) on the rows all three arms share."""
    gems = read(root / f"gems/v2_{half}_predictions.csv", "id")
    boltz = read(root / f"vanilla/{half}_predictions_epoch41.csv", "sample_id")
    residue = read(root / f"residue/per_complex_{half}.csv", "sample_id")
    plm = read(root / f"plm/plm_{half}_all_arms.csv", "dataset_row_id")

    ids = sorted(set(gems) & set(boltz) & set(residue))
    truth = [float(gems[i]["true"]) for i in ids]
    preds = {
        "gems": [float(gems[i]["seed4"]) for i in ids],
        "boltz_lig": [boltz_to_paff(float(boltz[i]["affinity_pred"])) for i in ids],
        "boltz_res": [boltz_to_paff(float(residue[i]["pred_epoch13"])) for i in ids],
        "plm": [float(plm[i]["B_peptide_only"]) if i in plm else None for i in ids],
    }
    return ids, truth, preds


def pattern(preds, i):
    """Which arms cover row i, as a tuple of bools in ARMS order."""
    return tuple(preds[a][i] is not None for a in ARMS)


def grouped_ols(val_preds, val_truth, test_preds):
    """Combiner 2. One least-squares fit per model-availability group.

    Each group predicts raw pAff and carries its own intercept, so the pooled predictions
    share one absolute scale.
    """
    n_test = len(test_preds[ARMS[0]])
    n_val = len(val_truth)
    out = [None] * n_test

    val_patterns = [pattern(val_preds, i) for i in range(n_val)]
    test_patterns = [pattern(test_preds, i) for i in range(n_test)]

    for pat in sorted(set(test_patterns), reverse=True):
        cols = [a for a, present in zip(ARMS, pat) if present]
        if not cols:
            raise SystemExit("a test row is covered by no model at all")

        test_rows = [i for i, p in enumerate(test_patterns) if p == pat]
        fit_rows = [i for i, p in enumerate(val_patterns) if p == pat]
        if len(fit_rows) < MIN_ROWS:
            # Borrow: any validation row carrying these columns, whatever else it has.
            fit_rows = [i for i in range(n_val)
                        if all(val_preds[a][i] is not None for a in cols)]

        beta = ols_beta([val_truth[i] for i in fit_rows],
                        [[val_preds[a][i] for i in fit_rows] for a in cols])
        for i in test_rows:
            out[i] = ols_apply(beta, [test_preds[a][i] for a in cols])

        print(f"  group {''.join('1' if p else '0' for p in pat)}  "
              f"fitted on {len(fit_rows):4d} val rows  applied to {len(test_rows):4d} test rows")

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/predictions"))
    args = ap.parse_args()

    _, yv, pv = load(args.data, "val")
    _, yt, pt = load(args.data, "test")
    plm_cover = sum(p is not None for p in pt["plm"])
    print(f"validation n = {len(yv)}   test n = {len(yt)}   "
          f"PLM covers {plm_cover} test rows\n")

    combiners = {
        "debiased_mean": debiased_mean(pt, fit_offsets(pv, yv)),
        "grouped_ols": grouped_ols(pv, yv, pt),
    }
    print()

    failures = []
    for name, pred in combiners.items():
        missing = [i for i, v in enumerate(pred) if v is None]
        if missing:
            raise SystemExit(f"{name} left {len(missing)} test rows unpredicted")
        got = {"r": pearson(pred, yt), "rho": spearman(pred, yt)}
        for stat, want in EXPECTED[name].items():
            delta = abs(got[stat] - want)
            flag = "ok" if delta <= TOLERANCE else "MISMATCH"
            print(f"{name:15s} {stat:4s} = {got[stat]:+.4f}   thesis {want:+.3f}   "
                  f"delta {delta:.4f}   {flag}")
            if delta > TOLERANCE:
                failures.append((name, stat, got[stat], want))

    print("\nPanel (c), the MLP combiner, is not asserted: it is stochastic. "
          "See the module docstring.")

    if failures:
        for name, stat, got, want in failures:
            print(f"FAIL {name} {stat}: {got:+.4f} vs thesis {want:+.3f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
