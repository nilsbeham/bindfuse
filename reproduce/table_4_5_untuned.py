"""Table 4.5 in full: untuned vs fine-tuned four-model fusion (thesis §4.8).

Both columns use the same combiner as reproduce/table_4_5.py: de-biased mean, one
offset per model fitted on the 995-row validation arena, applied to the 675-row test
arena. Test labels are never used to fit.

The untuned column swaps in each arm's pre-fine-tuning predictions (the same four
checkpoints Table A.13 scores individually):

    gems       gems/v2_{half}_zeroshot_ensemble.csv   column seed2 (pretrain fold 2)
    boltz_lig  vanilla/{half}_zeroshot.csv            pristine boltz2_aff.ckpt
    boltz_res  residue/per_complex_{half}.csv         column pred_stock (untrained head)
    plm        plm/plm_{half}_all_arms.csv            column B_ppi_only

The arena is still defined by the FINE-TUNED structure-arm files, exactly as in
table_4_5.py, so both columns are scored on identical rows.

MW-ctrl r residualises prediction and label on residue/per_complex_{half}.csv `mw`
(an intercept plus mw, OLS) and correlates the residuals.

Not asserted: the "Ligand count + interface-ctrl. r" row (+0.147 / +0.375). The
interface-residue count is not in any released file (docs/COVERAGE.md).

Run:  python reproduce/table_4_5_untuned.py
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bindfuse.fusion import KCAL_PER_PAFF, boltz_to_paff, debiased_mean, fit_offsets  # noqa: E402
from bindfuse.stats import pearson, residuals  # noqa: E402

# column -> (test r, MAE kcal/mol, R2, spread ratio, MW-ctrl r), as printed in Table 4.5
EXPECTED = {
    "untuned":   (+0.435, 1.630, 0.183, 0.360, +0.400),
    "fine-tuned": (+0.573, 1.460, 0.323, 0.500, +0.551),
}
TOL = 5e-4  # half a unit in the third printed decimal
EXPECTED_N = {"val": 995, "test": 675}

COLUMNS = {
    "untuned": dict(gems=("zs", "seed2"), boltz="zeroshot", res="pred_stock", plm="B_ppi_only"),
    "fine-tuned": dict(gems=("ft", "seed4"), boltz="epoch41", res="pred_epoch13", plm="B_peptide_only"),
}


def read(path: Path, key: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as fh:
        return {r[key]: r for r in csv.DictReader(fh)}


def load(root: Path, half: str, col: dict):
    gems = read(root / f"gems/v2_{half}_predictions.csv", "id")
    gems_zs = read(root / f"gems/v2_{half}_zeroshot_ensemble.csv", "id")
    boltz_ft = read(root / f"vanilla/{half}_predictions_epoch41.csv", "sample_id")
    boltz_zs = read(root / f"vanilla/{half}_zeroshot.csv", "sample_id")
    residue = read(root / f"residue/per_complex_{half}.csv", "sample_id")
    plm = read(root / f"plm/plm_{half}_all_arms.csv", "dataset_row_id")

    # the arena: rows GEMS and both FINE-TUNED Boltz-2 arms could predict (section 3.11)
    ids = sorted(set(gems) & set(boltz_ft) & set(residue))
    gsrc = gems_zs if col["gems"][0] == "zs" else gems
    bsrc = boltz_zs if col["boltz"] == "zeroshot" else boltz_ft
    missing = [i for i in ids if i not in gsrc or i not in bsrc]
    if missing:
        raise SystemExit(f"{half}: {len(missing)} arena rows lack a prediction, e.g. {missing[:3]}")
    truth = [float(gems[i]["true"]) for i in ids]
    preds = {
        "gems":      [float(gsrc[i][col["gems"][1]]) for i in ids],
        "boltz_lig": [boltz_to_paff(bsrc[i]["affinity_pred"]) for i in ids],
        "boltz_res": [boltz_to_paff(residue[i][col["res"]]) for i in ids],
        "plm":       [float(plm[i][col["plm"]]) if i in plm else None for i in ids],
    }
    mw = [float(residue[i]["mw"]) for i in ids]
    return truth, preds, mw


def sd(x: list[float]) -> float:
    m = sum(x) / len(x)
    return math.sqrt(sum((a - m) ** 2 for a in x) / len(x))


def main() -> int:
    root = Path(__file__).resolve().parent.parent / "data/predictions"
    failures = []
    print(f"  {'':12s}{'n':>5}{'test r':>9}{'MAE':>8}{'R2':>8}{'spread':>8}{'MW-ctrl':>9}")
    for name, col in COLUMNS.items():
        val_truth, val_preds, _ = load(root, "val", col)
        truth, preds, mw = load(root, "test", col)
        for half, n in (("val", len(val_truth)), ("test", len(truth))):
            if n != EXPECTED_N[half]:
                failures.append(f"{name}: {half} arena is {n} rows, thesis says {EXPECTED_N[half]}")

        fused = debiased_mean(preds, fit_offsets(val_preds, val_truth))
        mt = sum(truth) / len(truth)
        r = pearson(fused, truth)
        mae = sum(abs(a - b) for a, b in zip(fused, truth)) / len(truth) * KCAL_PER_PAFF
        r2 = 1 - (sum((a - b) ** 2 for a, b in zip(fused, truth))
                  / sum((b - mt) ** 2 for b in truth))
        spread = sd(fused) / sd(truth)
        mw_r = pearson(residuals(fused, [mw]), residuals(truth, [mw]))
        got = (r, mae, r2, spread, mw_r)
        print(f"  {name:12s}{len(truth):>5}{r:>+9.3f}{mae:>8.3f}{r2:>8.3f}{spread:>8.3f}{mw_r:>+9.3f}")
        for label, g, w in zip(("test r", "MAE", "R2", "spread ratio", "MW-ctrl r"), got, EXPECTED[name]):
            if abs(g - w) > TOL:
                failures.append(f"{name} {label}: {g:.4f} != {w}")

    if failures:
        print("\nFAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("\nOK: Table 4.5 reproduces in both columns "
          "(the ligand-count + interface-controlled row is not asserted).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
