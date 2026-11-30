"""Table A.11: pairwise prediction correlations between the four fused models.

Canonical test rows only (n = 446 -- the rows all four arms cover). The point of
the table is that the arms are only weakly correlated with each other, which is
the premise of the averaging in Section 4.8.

Correlations are computed on the raw predictions after the scale conversion of
Section 3.11 (the two Boltz-2 arms report 6 - pAff), so all four are on the pAff
axis and a positive r means "agrees".

Run:  python reproduce/table_a11.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bindfuse.fusion import boltz_to_paff  # noqa: E402
from bindfuse.stats import pearson  # noqa: E402

EXPECTED = {
    ("gems", "boltz_lig"): +0.5535,
    ("gems", "boltz_res"): +0.4253,
    ("gems", "plm"): +0.4244,
    ("boltz_lig", "boltz_res"): +0.4179,
    ("boltz_lig", "plm"): +0.3886,
    ("boltz_res", "plm"): +0.3217,
}
LABEL = {"gems": "GEMS", "boltz_lig": "Boltz-2 (ligand)",
         "boltz_res": "Boltz-2 (residue)", "plm": "PLM"}
EXPECTED_N = 446
TOL = 5e-4


def read(path: Path, key: str):
    with open(path, encoding="utf-8") as fh:
        return {r[key]: r for r in csv.DictReader(fh)}


def main() -> int:
    root = Path(__file__).resolve().parent.parent / "data/predictions"
    gems = read(root / "gems/v2_test_predictions.csv", "id")
    boltz = read(root / "vanilla/test_predictions_epoch41.csv", "sample_id")
    residue = read(root / "residue/per_complex_test.csv", "sample_id")
    plm = read(root / "plm/plm_test_all_arms.csv", "dataset_row_id")

    ids = sorted(set(gems) & set(boltz) & set(residue) & set(plm))
    if len(ids) != EXPECTED_N:
        print(f"  FAIL: canonical test rows n={len(ids)}, expected {EXPECTED_N}")
        return 1
    print(f"  canonical test rows n={len(ids)}")

    preds = {
        "gems": [float(gems[i]["seed4"]) for i in ids],
        "boltz_lig": [boltz_to_paff(boltz[i]["affinity_pred"]) for i in ids],
        "boltz_res": [boltz_to_paff(residue[i]["pred_epoch13"]) for i in ids],
        "plm": [float(plm[i]["B_peptide_only"]) for i in ids],
    }

    bad = 0
    for (a, b), want in EXPECTED.items():
        got = pearson(preds[a], preds[b])
        ok = abs(got - want) <= TOL
        bad += not ok
        print(f"  {'ok ' if ok else 'FAIL'}  {LABEL[a]} - {LABEL[b]:20s} "
              f"{got:+.4f}  expected {want:+.4f}")
    if bad:
        print(f"  {bad} pair(s) disagree with Table A.11")
        return 1
    print("  Table A.11 reproduces")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
