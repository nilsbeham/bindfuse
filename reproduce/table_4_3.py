"""Table 4.3 (thesis §4.5): residue-encoding Boltz-2 arm on the test set.

Four models x four metrics, all from one file and no GPU:
  Overall r     Pearson r over all 683 test rows
  Filtered r    the 613 rows with no >=90% receptor overlap with validation
  Size-ctrl r   Pearson r after residualising prediction and label on molecular weight
  MAE           mean absolute error, log10 units

Run:  python reproduce/table_4_3.py
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bindfuse.stats import pearson, size_controlled  # noqa: E402

# model -> (overall r, filtered r, size-controlled r, MAE)
EXPECTED = {
    "stock":      ("Untuned Boltz-2",             +0.059, +0.064, +0.065, 1.376),
    "shrinkinit": ("Shrink-perturb init (no FT)", +0.099, +0.106, -0.069, 1.343),
    "epoch13":    ("Epoch 13 (selected)",         +0.431, +0.430, +0.393, 1.240),
    "epoch50":    ("Epoch 50 (final)",            +0.359, +0.363, +0.321, 1.264),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path,
                    default=Path("data/predictions/residue/per_complex_test.csv"))
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    filtered = [r for r in rows if r["val_cluster_shared"] in ("0", "0.0", "False", "")]

    failures = []
    if len(rows) != 683:
        failures.append(f"test set is {len(rows)} rows, thesis says 683")
    if len(filtered) != 613:
        failures.append(f"filtered set is {len(filtered)} rows, thesis says 613")

    target = [float(r["target"]) for r in rows]
    mw = [float(r["mw"]) for r in rows]

    print(f"{'Model':30s}{'Overall r':>11}{'Filtered r':>12}"
          f"{'Size-ctrl r':>13}{'MAE':>8}")
    for key, (label, w_o, w_f, w_s, w_m) in EXPECTED.items():
        pred = [float(r[f"pred_{key}"]) for r in rows]
        got = (
            pearson(pred, target),
            pearson([float(r[f"pred_{key}"]) for r in filtered],
                    [float(r["target"]) for r in filtered]),
            size_controlled(pred, target, mw),
            sum(abs(float(r[f"err_{key}"])) for r in rows) / len(rows),
        )
        print(f"{label:30s}{got[0]:>+11.3f}{got[1]:>+12.3f}{got[2]:>+13.3f}{got[3]:>8.3f}")
        for name, g, w in zip(("overall r", "filtered r", "size-ctrl r", "MAE"),
                              got, (w_o, w_f, w_s, w_m)):
            if abs(g - w) > 0.0006:
                failures.append(f"{label} {name}: {g:+.3f} != {w:+.3f}")

    if failures:
        print("\nFAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("\nOK: all 16 values of Table 4.3 match, on 683 test / 613 filtered rows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
