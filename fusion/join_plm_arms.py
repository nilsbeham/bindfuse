#!/usr/bin/env python3
"""join_plm_arms.py -- one row per complex, one column per PLM arm.

Every prediction file in this bundle already carries `dataset_row_id`, so the
join is exact and needs no id mapping. The column taken from each file is its
LAST one -- the seed ensemble -- which is the figure quoted in
RESULTS_2026-08-31.md. Per-seed columns stay in the source files.

    label convention:  pAff, higher = stronger binding.
    the Boltz arms use 6 - pAff; verified equal to 1.8e-07 on the shared rows.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

R = Path(__file__).resolve().parent
KEY = ["dataset_row_id", "assay_id", "pAff", "mw", "pep_len"]

# (column name, path template). {h} is the half: val | test.
ARMS = [
    ("A_ppi_only",       "results/preds_{h}_v2d_ppi_only.csv"),
    ("A_ppi_ft",         "results/preds_{h}_v2d_ppi_ft.csv"),
    ("A_peptide_only",   "results/preds_{h}_v2d_peptide_only.csv"),
    ("B_ppi_only",       "ankh2_hp/results/preds_{h}_ankh_ppi_only.csv"),
    ("B_ppi_ft",         "ankh2_hp/results/preds_{h}_ankh_ppi_ft.csv"),
    ("B_peptide_only",   "ankh2_hp/results/preds_{h}_ankh_pep_only.csv"),
    ("A_ft_lr3e-5",      "results/preds_{h}_v2d_sens_ft_lr3e-5.csv"),
    ("A_ft_lr1e-4",      "results/preds_{h}_v2d_sens_ft_lr1e-4.csv"),
    ("A_ft_lr2e-4",      "results/preds_{h}_v2d_sens_ft_lr2e-4.csv"),
    ("A_ft_lr5e-4",      "results/preds_{h}_v2d_sens_ft_lr5e-4.csv"),
    ("A_pep_lr3e-5",     "results/preds_{h}_v2d_sens_pep_lr3e-5.csv"),
    ("A_pep_lr1e-4",     "results/preds_{h}_v2d_sens_pep_lr1e-4.csv"),
    ("A_pep_lr2e-4",     "results/preds_{h}_v2d_sens_pep_lr2e-4.csv"),
]


def main(half: str, out: str) -> None:
    base, cols = {}, []
    for name, tpl in ARMS:
        p = R / tpl.format(h=half)
        if not p.exists():
            print(f"  skip {name}: {p.name} not present", file=sys.stderr)
            continue
        rd = csv.DictReader(open(p))
        ens = rd.fieldnames[-1]
        cols.append(name)
        for row in rd:
            rec = base.setdefault(row["dataset_row_id"], {})
            for k in KEY:
                if k in row and k not in rec:
                    rec[k] = row[k]
            # Every file must agree on the label. Tolerance is 1e-3, not 0:
            # the architecture-B files write pAff to 4 dp while the A files
            # write full precision, so they differ by up to 5e-5 on 354 of 617
            # val rows. Same label, different formatting -- checked 2026-08-31.
            assert abs(float(rec["pAff"]) - float(row["pAff"])) < 1e-3, \
                f"{name}: label disagreement on {row['dataset_row_id']}"
            rec[name] = row[ens]

    ids = sorted(base)
    incomplete = [i for i in ids if any(c not in base[i] for c in cols)]
    assert not incomplete, f"{len(incomplete)} rows missing an arm: {incomplete[:5]}"

    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(KEY + cols)
        for i in ids:
            w.writerow([base[i].get(k, "") for k in KEY]
                       + [base[i][c] for c in cols])
    print(f"{out}: {len(ids)} rows, {len(cols)} arms")


main(sys.argv[1], sys.argv[2])
