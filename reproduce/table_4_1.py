"""Table 4.1 (thesis §4.1): CPSet structure prediction quality.

Centroid distance (pocket placement) and shape RMSD (backbone conformation after
centroid alignment, on CA atoms) for the folding conditions reported in the thesis.

Scope: this asserts columns 2 and 3 -- "Pose A + pocket hint" (s2_*) and
"Stage 1 (Pose B)" (s1_*). Column 1, plain Pose A, is not reproducible from any
released file: it needs `np_*` columns, and that condition's results table was not
retained.

The pocket hint of column 2 is the pocket of the deposited structure. That is the
run's definition, chosen because roughly a third of Stage 1 pockets sit more than
20 A from the true site.

The `in_scope` flag is the filter: 130 rows are scored, 86 are in scope.

Run:  python reproduce/table_4_1.py
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

# column -> (n, median centroid, median shape, n < 2 A centroid, n < 4 A shape)
EXPECTED = {
    "s2": ("Pose A + pocket hint", 86, 2.68, 2.46, 27, 70),
    "s1": ("Stage 1 (Pose B)",     85, 0.74, 0.51, 71, 85),
}


def present(rows: list[dict], tag: str, field: str) -> list[int]:
    """Indices of rows that carry a value; blank or nan means the condition has no result."""
    return [i for i, r in enumerate(rows)
            if r.get(f"{tag}_{field}", "").strip().lower() not in ("", "nan")]


def column(rows: list[dict], tag: str, field: str) -> list[float]:
    return [float(rows[i][f"{tag}_{field}"]) for i in present(rows, tag, field)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path("data/cpset/rmsd_results.csv"))
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh)
                if r["in_scope"].strip().lower() in ("true", "1", "yes")]

    print(f"{'Condition':24s}{'n':>5}{'med centroid':>14}{'med shape':>11}"
          f"{'<2A':>7}{'<4A':>7}")
    failures = []
    for tag, (label, n, mc, ms, u2, u4) in EXPECTED.items():
        c = column(rows, tag, "centroid_distance")
        s = column(rows, tag, "rmsd_peptide_shape")
        if present(rows, tag, "centroid_distance") != present(rows, tag, "rmsd_peptide_shape"):
            raise ValueError(f"{tag}: centroid and shape values cover different rows, so the "
                             "two medians and the reported n would not describe one subset")
        got = (len(c), round(statistics.median(c), 2), round(statistics.median(s), 2),
               sum(1 for x in c if x < 2), sum(1 for x in s if x < 4))
        print(f"{label:24s}{got[0]:>5}{got[1]:>14.2f}{got[2]:>11.2f}{got[3]:>7}{got[4]:>7}")
        for name, g, w in zip(("n", "median centroid", "median shape", "<2A", "<4A"),
                              got, (n, mc, ms, u2, u4)):
            if g != w:
                failures.append(f"{label} {name}: {g} != {w}")

    if failures:
        print("\nFAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("\nOK: both reproducible columns of Table 4.1 match "
          "(8 values; column 1 unavailable, see the module docstring).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
