#!/usr/bin/env python3
"""Figure 4.7, panels (a) and (b): the de-biased mean and the least-squares combiners.

Figure 4.7 compares the three combiners of Section 3.11 on the 675-row test set:

    (a) de-biased mean, 4 free parameters   r = 0.573   rho = 0.567
    (b) two least-squares fits, 9 params    r = 0.538   rho = 0.537
    (c) two MLPs, ~200 params               r = 0.542   rho = 0.539

Panel (a)'s Pearson r is already asserted by `table_4_5.py`. This script adds its Spearman
rho and both of panel (b)'s statistics, using the combiner implementations in
`fusion/peptide_ensemble.py` rather than reimplementing them.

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
sys.path.insert(0, str(ROOT / "fusion"))

import numpy as np  # noqa: E402

from peptide_ensemble import debiased_mean, grouped_ols  # noqa: E402
from bindfuse.stats import pearson, spearman  # noqa: E402

EXPECTED = {
    "debiased_mean": {"r": 0.573, "rho": 0.567},
    "grouped_ols": {"r": 0.538, "rho": 0.537},
}
TOLERANCE = 0.001


def boltz_to_paff(x):
    return 6.0 - float(x)


def read(path, key):
    with open(path, encoding="utf-8") as fh:
        return {r[key]: r for r in csv.DictReader(fh)}


def load(root, half):
    gems = read(root / f"gems/v2_{half}_predictions.csv", "id")
    boltz = read(root / f"vanilla/{half}_predictions_epoch41.csv", "sample_id")
    residue = read(root / f"residue/per_complex_{half}.csv", "sample_id")
    plm = read(root / f"plm/plm_{half}_all_arms.csv", "dataset_row_id")

    ids = sorted(set(gems) & set(boltz) & set(residue))
    y = np.array([float(gems[i]["true"]) for i in ids])
    X = np.array([
        [
            float(gems[i]["seed4"]),
            boltz_to_paff(boltz[i]["affinity_pred"]),
            boltz_to_paff(residue[i]["pred_epoch13"]),
            float(plm[i]["B_peptide_only"]) if i in plm else np.nan,
        ]
        for i in ids
    ])
    return ids, y, X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/predictions"))
    args = ap.parse_args()

    _, yv, Xv = load(args.data, "val")
    ids_t, yt, Xt = load(args.data, "test")

    print(f"validation n = {len(yv)}   test n = {len(yt)}   "
          f"PLM covers {int(np.isfinite(Xt[:, 3]).sum())} test rows\n")

    combiners = {
        "debiased_mean": debiased_mean(Xv, yv, Xt),
        "grouped_ols": grouped_ols(Xv, yv, Xt),
    }

    failures = []
    for name, pred in combiners.items():
        pred = np.asarray(pred, dtype=float)
        ok_rows = np.isfinite(pred)
        if not ok_rows.all():
            raise SystemExit(f"{name} returned {int((~ok_rows).sum())} non-finite predictions")
        got = {"r": pearson(pred.tolist(), yt.tolist()),
               "rho": spearman(pred.tolist(), yt.tolist())}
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
