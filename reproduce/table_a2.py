"""Table A.2 (thesis A.2.1): PPIKB Pose C stratified by peptide length and topology.

Pearson r and Spearman rho between each head's predicted dG and experimental dG,
across four length bins and the cyclic/linear split.

Run:  python reproduce/table_a2.py
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bindfuse.stats import pearson, spearman  # noqa: E402

# thesis Table A.2: bin -> (n, model2_r, model2_rho, model1_r, ensemble_r)
EXPECTED = {
    "<= 5 res":   (90,  +0.255, +0.299, +0.224, +0.276),
    "6-10 res":   (246, +0.044, +0.003, +0.042, +0.047),
    "11-15 res":  (174, -0.087, -0.102, +0.027, -0.015),
    ">= 16 res":  (67,  +0.126, +0.094, +0.209, +0.217),
    "Cyclic":     (52,  +0.115, None,   -0.021, +0.053),
    "Linear":     (525, +0.075, None,   +0.115, +0.101),
}


def paired(rows: list[dict], col: str) -> tuple[list[float], list[float]]:
    """Every row must carry both values: a dropped row would make the asserted n a lie."""
    return [float(r[col]) for r in rows], [float(r["experimental_dg"]) for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path,
                    default=Path("data/predictions/poses/ppikb_posec_2026-08-04.csv"))
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(args.csv, encoding="utf-8")) if r["status"] == "OK"]
    if len(rows) != 577:
        raise SystemExit(f"FAIL: expected 577 OK rows, got {len(rows)}")

    def length_bin(r: dict) -> str:
        n = int(float(r["peptide_length"]))
        if n <= 5:
            return "<= 5 res"
        if n <= 10:
            return "6-10 res"
        if n <= 15:
            return "11-15 res"
        return ">= 16 res"

    strata: dict[str, list[dict]] = {k: [] for k in EXPECTED}
    for r in rows:
        strata[length_bin(r)].append(r)
        topology = r["linear_cyclic"].strip().capitalize()
        if topology not in ("Cyclic", "Linear"):
            raise ValueError(f"unknown linear_cyclic value {r['linear_cyclic']!r}")
        strata[topology].append(r)

    print(f"{'Bin':12s}{'n':>5}{'M2 r':>9}{'M2 rho':>9}{'M1 r':>9}{'Ens r':>9}")
    failures = []
    for name, want in EXPECTED.items():
        rs = strata[name]
        wn, w2r, w2rho, w1r, wer = want
        got = [
            len(rs),
            pearson(*paired(rs, "model2_dg")),
            spearman(*paired(rs, "model2_dg")) if w2rho is not None else None,
            pearson(*paired(rs, "model1_dg")),
            pearson(*paired(rs, "ensemble_dg")),
        ]
        fmt = lambda v: "     --- " if v is None else f"{v:+9.3f}"
        print(f"{name:12s}{got[0]:>5}" + "".join(fmt(v) for v in got[1:]))
        if got[0] != wn:
            failures.append(f"{name}: n {got[0]} != {wn}")
        for label, g, w in zip(("M2 r", "M2 rho", "M1 r", "Ens r"), got[1:], want[1:]):
            if w is not None and abs(g - w) > 0.0006:
                failures.append(f"{name} {label}: {g:+.3f} != {w:+.3f}")

    if failures:
        print("\nFAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("\nOK: all 6 bins and all 22 values match thesis Table A.2.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
