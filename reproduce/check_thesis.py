"""Assert every number this repository can verify against the submitted thesis.

Exits non-zero if any published value fails to reproduce. Run in CI.

    python reproduce/check_thesis.py

Covers Tables 4.1-4.5, A.2, A.10, A.11 and A.13, the section 3.6 split sizes, the row
counts quoted in sections 3.1-3.5, checkpoint selection, and the integrity of the
provenance snapshots and of MANIFEST.tsv. What is not asserted, and why, is listed in
docs/COVERAGE.md.
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(script: str) -> bool:
    print(f"\n{'=' * 72}\n{script}\n{'=' * 72}")
    return subprocess.run([sys.executable, str(ROOT / "reproduce" / script)],
                          cwd=ROOT).returncode == 0


def check_counts() -> bool:
    """Row counts the thesis quotes directly."""
    print(f"\n{'=' * 72}\nrow counts\n{'=' * 72}")
    cases = [
        ("data/cpset/CPSet_dataset.csv", 493,
         "sec 3.1 - CPSet benchmark, 493 protein-cyclic peptide complexes"),
        ("data/cpset/smiles_results.csv", 168,
         "sec 3.2 - CPSet entries attempted after SMILES generation"),
        ("data/confidence/joined_data.csv", 1524,
         "Table 4.2 row 1 - pre-cleaning"),
        ("data/confidence/joined_data_reduced.csv", 1119,
         "Table 4.2 row 2 - after identity audit"),
        ("data/confidence/pocket_check_v2.csv", 1119,
         "Table 4.2 - placement check over the reduced set"),
        ("data/predictions/poses/ppikb_posec_2026-08-04.csv", 1692,
         "sec 3.5 - PPIKB branch Pose C run, all rows"),
    ]
    ok = True
    for rel, want, why in cases:
        n = sum(1 for _ in csv.DictReader(open(ROOT / rel, encoding="utf-8")))
        mark = "ok  " if n == want else "FAIL"
        if n != want:
            ok = False
        print(f"  [{mark}] {n:>5} == {want:<5}  {why}")

    # Table A.1: 147 rows, 11 failures, 136 scored
    rows = list(csv.DictReader(open(ROOT / "data/cpset/smiles_results.csv", encoding="utf-8")))
    n_ok = sum(1 for r in rows if r.get("status") == "OK")
    mark = "ok  " if n_ok == 147 else "FAIL"
    if n_ok != 147:
        ok = False
    print(f"  [{mark}] {n_ok:>5} == 147    sec 3.2 - CPSet entries with a usable SMILES")
    return ok


def main() -> int:
    results = {
        "row counts": check_counts(),
        "Table 4.2": run("table_4_2.py"),
        "Table 4.3": run("table_4_3.py"),
        "Table 4.4": run("table_4_4.py"),
        "Table 4.5 / headline": run("table_4_5.py"),
        "Table 4.5 / untuned column": run("table_4_5_untuned.py"),
        "Table 4.5 / interface-controlled row": run("table_4_5_interface.py"),
        "Figure 4.7 / combiners a and b": run("figure_4_7.py"),
        "Table 4.1": run("table_4_1.py"),
        "Table A.2": run("table_a2.py"),
        "Table A.10": run("table_a10.py"),
        "Table A.11": run("table_a11.py"),
        "Table A.13": run("table_a13.py"),
        "split sizes": run("check_splits.py"),
        "provenance": run("check_provenance.py"),
        "src/ imports": run("check_imports.py"),
        "manifest": run("check_manifest.py"),
        "selection": run("check_selection.py"),
    }
    print(f"\n{'=' * 72}")
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if all(results.values()):
        print("\nAll checked thesis values reproduce.")
        return 0
    print("\nSome thesis values did not reproduce.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
