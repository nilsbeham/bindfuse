"""Check the split sizes the thesis states, from data/splits/dataset.csv.

Section 3.6 states 3,314 training / 1,003 validation / 726 test. This script
covers the two evaluation halves; the training half ships no per-row
predictions and so cannot be checked from released files.

Each arm's own n, quoted throughout Chapter 4, is a subset of those halves.
The fusion arena of Section 4.8 is the three-way intersection GEMS n vanilla
n residue; the PLM enters where it exists (Section 3.9).

Exits 1 on any mismatch.
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (label, expected, thesis location)
EXPECTED = [
    ("validation split", 1003, "Section 3.6"),
    ("test split", 726, "Section 3.6"),
    ("vanilla test", 726, "Section 4.5, Figure 4.5"),
    ("residue test", 683, "Section 4.5, Table 4.3"),
    ("gems test", 718, "Section 4.7"),
    ("plm test", 446, "Section 3.9, Table 4.4"),
    ("plm validation", 617, "Section 3.9"),
    ("fusion test", 675, "Section 4.8, Table 4.5"),
    ("fusion validation", 995, "Section 4.8"),
]


def main():
    path = os.path.join(ROOT, "data/splits/dataset.csv")
    if not os.path.exists(path):
        sys.exit(f"missing {path} -- run tools/build_dataset_table.py first")
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))

    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]

    def arm(rs, a):
        return sum(int(r["in_" + a]) for r in rs)

    def fused(rs):
        return sum(1 for r in rs
                   if int(r["in_gems"]) and int(r["in_vanilla"]) and int(r["in_residue"]))

    got = {
        "validation split": len(val), "test split": len(test),
        "vanilla test": arm(test, "vanilla"), "residue test": arm(test, "residue"),
        "gems test": arm(test, "gems"), "plm test": arm(test, "plm"),
        "plm validation": arm(val, "plm"),
        "fusion test": fused(test), "fusion validation": fused(val),
    }

    bad = 0
    for label, want, where in EXPECTED:
        have = got[label]
        ok = have == want
        bad += not ok
        print(f"  {'ok ' if ok else 'FAIL'}  {label:20s} {have:5d}  expected {want:5d}"
              f"   ({where})")
    if bad:
        sys.exit(f"{bad} split count(s) disagree with the thesis")
    print(f"  all {len(EXPECTED)} split counts match")


if __name__ == "__main__":
    main()
