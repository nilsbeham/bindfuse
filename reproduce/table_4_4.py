"""Table 4.4 (thesis §4.6): protein language model arm.

Validation and test Pearson r by architecture and PPI-pretraining strategy, plus a
size-controlled test r. Canonical peptides only: 617 validation, 446 test.

Two details the released files settle:
  * Where seeds exist the published value is the metric of the AVERAGED PREDICTION --
    average pred_s0..s2 per row, then correlate. Averaging the three seeds' correlations
    instead is wrong by ~0.018. All three ConvBERT rows have seeds, and so do two of the
    three Ankh2 rows including the selected one; only ankh_ppi_only is single-seed.
  * "Size-controlled" here residualises on **log10(mw)**. Table 4.3 uses raw mw.

Run:  python reproduce/table_4_4.py
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bindfuse.stats import pearson, size_controlled_log  # noqa: E402

# (architecture, strategy file stem, label, val r, test r, size-controlled test r)
EXPECTED = [
    ("convbert", "ppi_only",     "ConvBERT-PAD   PPI-only baseline",   +0.329, +0.182, +0.138),
    ("convbert", "ppi_ft",       "ConvBERT-PAD   PPI -> fine-tune",    +0.414, +0.358, +0.329),
    ("convbert", "peptide_only", "ConvBERT-PAD   Peptide-only",        +0.389, +0.320, +0.284),
    ("ankh",     "ppi_only",     "Ankh2-Ext1-HP  PPI-only baseline",   +0.296, +0.187, +0.123),
    ("ankh",     "ppi_ft",       "Ankh2-Ext1-HP  PPI -> fine-tune",    +0.420, +0.277, +0.234),
    ("ankh",     "pep_only",     "Ankh2-Ext1-HP  Peptide-only (sel.)", +0.437, +0.341, +0.309),
]


def predictions(rows: list[dict]) -> list[float]:
    """Average the per-seed prediction columns where they exist, else the single column.

    Detects pred_*_s{0,1,2} rather than branching on architecture: two of the three
    Ankh2 configurations are three-seed too, including the selected one.
    """
    seeds = [c for c in rows[0] if c.startswith("pred_") and c.endswith(("_s0", "_s1", "_s2"))]
    extra = [c for c in rows[0] if re.fullmatch(r"pred_(.*_)?s\d+", c) and c not in seeds]
    if extra:
        raise ValueError(f"seed columns beyond s0-s2 would be silently ignored: {extra}")
    if seeds:
        return [sum(float(r[c]) for c in seeds) / len(seeds) for r in rows]
    col = next(c for c in rows[0] if c.startswith("pred_"))
    return [float(r[col]) for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/predictions/plm"))
    args = ap.parse_args()

    def load(name: str) -> list[dict]:
        with open(args.data / name, encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    print(f"{'Architecture / strategy':38s}{'Val r':>9}{'Test r':>9}{'Size-ctrl':>11}")
    failures = []
    for arch, strat, label, w_v, w_t, w_s in EXPECTED:
        val = load(f"preds_val_{arch}_{strat}.csv")
        test = load(f"preds_test_{arch}_{strat}.csv")
        if len(val) != 617:
            failures.append(f"{label}: validation is {len(val)} rows, thesis says 617")
        if len(test) != 446:
            failures.append(f"{label}: test is {len(test)} rows, thesis says 446")

        got = (
            pearson(predictions(val), [float(r["pAff"]) for r in val]),
            pearson(predictions(test), [float(r["pAff"]) for r in test]),
            size_controlled_log(predictions(test), [float(r["pAff"]) for r in test],
                                [float(r["mw"]) for r in test]),
        )
        print(f"{label:38s}{got[0]:>+9.3f}{got[1]:>+9.3f}{got[2]:>+11.3f}")
        for name, g, w in zip(("val r", "test r", "size-ctrl"), got, (w_v, w_t, w_s)):
            if abs(g - w) > 0.0006:
                failures.append(f"{label} {name}: {g:+.3f} != {w:+.3f}")

    if failures:
        print("\nFAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("\nOK: all 18 values of Table 4.4 match, on 617 validation / 446 test rows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
