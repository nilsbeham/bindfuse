"""Table 4.2 (thesis §4.4): structural confidence vs. experimental affinity.

Spearman rho between five Boltz-2 confidence metrics and experimental dG, across
seven data-quality strata. Reproduces all 35 values and all seven stratum sizes.

The stratification depends on a detail worth stating: pocket_check_v2.csv carries
two centroid distances. `centroid_distance_A` is the raw receptor-frame centroid;
`centroid_distance_paired_A` is computed over paired CA atoms. Table 4.2 uses the
paired column. Filtering on the raw one instead gives 427 rows at the 5 A cut, not
466 -- see docs/table_4_2.md.

Run:  python reproduce/table_4_2.py [--data DIR]
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bindfuse.stats import average_ranks  # noqa: E402

METRICS = ["peptide_plddt", "iptm", "peptide_ptm", "confidence", "ptm"]
THRESHOLDS = [5.0, 2.5, 1.5, 0.5]

# thesis Table 4.2, for the assertion at the end
EXPECTED = {
    1524: ["-0.083*", "-0.072*", "-0.038 ", "-0.081*", "-0.106*"],
    1119: ["-0.078*", "-0.060*", "-0.054 ", "-0.067*", "-0.092*"],
    595:  ["-0.143*", "-0.131*", "-0.119*", "-0.064 ", "-0.073 "],
    466:  ["-0.097*", "-0.094*", "-0.129*", "-0.005 ", "-0.033 "],
    425:  ["-0.129*", "-0.127*", "-0.169*", "-0.033 ", "-0.057 "],
    343:  ["-0.113*", "-0.126*", "-0.177*", "-0.054 ", "-0.059 "],
    115:  ["-0.072 ", "-0.159 ", "-0.204*", "+0.077 ", "+0.078 "],
}


def spearman(x: list[float], y: list[float]) -> tuple[float, float]:
    """Spearman rho and a two-sided p-value (normal approximation to the t test)."""
    rx, ry = average_ranks(x), average_ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    rho = num / den if den else float("nan")
    if n > 2 and abs(rho) < 1:
        t = rho * math.sqrt((n - 2) / (1 - rho * rho))
        p = 2 * (1 - 0.5 * (1 + math.erf(abs(t) / math.sqrt(2))))
    else:
        p = float("nan")
    return rho, p


def cell(rows: list[dict], metric: str) -> str:
    # every row must carry both values, so the printed n is the n the statistic used
    xs = [float(r[metric]) for r in rows]
    ys = [float(r["experimental_dg"]) for r in rows]
    rho, p = spearman(xs, ys)
    return f"{rho:+.3f}{'*' if p < 0.05 else ' '}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/confidence"))
    args = ap.parse_args()

    full = list(csv.DictReader(open(args.data / "joined_data.csv", encoding="utf-8")))
    reduced = list(csv.DictReader(open(args.data / "joined_data_reduced.csv", encoding="utf-8")))
    pocket = {r["pdb_id"]: r for r in csv.DictReader(open(args.data / "pocket_check_v2.csv", encoding="utf-8"))}

    def placed(rows: list[dict], threshold: float | None = None) -> list[dict]:
        out = []
        for r in rows:
            p = pocket.get(r["PDB"])
            if not p or p["status"] != "OK":
                continue
            if threshold is not None:
                d = p["centroid_distance_paired_A"]
                if not d or float(d) >= threshold:
                    continue
            out.append(r)
        return out

    strata = [("Pre-cleaning", full), ("After identity audit", reduced),
              ("Evaluable for placement", placed(reduced))]
    strata += [(f"Pocket-verified < {t} A", placed(reduced, t)) for t in THRESHOLDS]

    print(f"{'Stratum':26s}{'n':>6}  " + "".join(f"{m[:9]:>10s}" for m in METRICS))
    failures = []
    for name, rows in strata:
        cells = [cell(rows, m) for m in METRICS]
        print(f"{name:26s}{len(rows):>6}  " + "".join(f"{c:>10s}" for c in cells))
        expected = EXPECTED.get(len(rows))
        if expected is None:
            failures.append(f"{name}: n={len(rows)} is not a Table 4.2 stratum size")
        elif [c.strip() for c in cells] != [e.strip() for e in expected]:
            failures.append(f"{name}: {cells} != {expected}")

    if failures:
        print("\nFAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("\nOK: all 7 strata and all 35 values match thesis Table 4.2.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
