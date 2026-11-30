"""The headline result (thesis abstract, §4.8, Table 4.5): four-model score fusion.

Combines the four independently trained arms by de-biased mean and reproduces
r = +0.573 and MAE 1.46 kcal/mol on the 675-row fusion test set, plus each arm's
individual test r.

Offsets are fitted on the 995-row validation set. Test labels are never used to fit.

Run:  python reproduce/table_4_5.py
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bindfuse.fusion import KCAL_PER_PAFF, boltz_to_paff, debiased_mean, fit_offsets  # noqa: E402
from bindfuse.stats import pearson  # noqa: E402

EXPECTED_FUSED_R = +0.573      # abstract, section 4.8
EXPECTED_FUSED_MAE = 1.46      # kcal/mol
# Table A.12, "Nothing" row, to three decimals. Section 4.8's prose quotes the same
# three structure arms but gives the PLM as +0.341 (0.3405 here; README).
EXPECTED_ARM_R = {
    "gems": +0.440, "boltz_lig": +0.443, "boltz_res": +0.435, "plm": +0.340,
}
EXPECTED_N = {"val": 995, "test": 675}


def read(path: Path, key: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as fh:
        return {r[key]: r for r in csv.DictReader(fh)}


def load(root: Path, half: str):
    gems = read(root / f"gems/v2_{half}_predictions.csv", "id")
    boltz = read(root / f"vanilla/{half}_predictions_epoch41.csv", "sample_id")
    residue = read(root / f"residue/per_complex_{half}.csv", "sample_id")
    plm = read(root / f"plm/plm_{half}_all_arms.csv", "dataset_row_id")

    # section 3.11: the fusion set is the rows GEMS and both Boltz-2 arms could predict
    ids = sorted(set(gems) & set(boltz) & set(residue))
    truth = [float(gems[i]["true"]) for i in ids]
    preds = {
        "gems":      [float(gems[i]["seed4"]) for i in ids],
        "boltz_lig": [boltz_to_paff(boltz[i]["affinity_pred"]) for i in ids],
        "boltz_res": [boltz_to_paff(residue[i]["pred_epoch13"]) for i in ids],
        "plm":       [float(plm[i]["B_peptide_only"]) if i in plm else None for i in ids],
    }
    return ids, truth, preds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/predictions"))
    args = ap.parse_args()

    _, val_truth, val_preds = load(args.data, "val")
    ids, truth, preds = load(args.data, "test")

    failures = []
    for half, n in (("val", len(val_truth)), ("test", len(truth))):
        if n != EXPECTED_N[half]:
            failures.append(f"{half} set is {n} rows, thesis says {EXPECTED_N[half]}")

    offsets = fit_offsets(val_preds, val_truth)
    fused = debiased_mean(preds, offsets)

    r = pearson(fused, truth)
    mae_paff = sum(abs(a - b) for a, b in zip(fused, truth)) / len(truth)
    mae_kcal = mae_paff * KCAL_PER_PAFF

    print(f"fusion set: {len(val_truth)} validation / {len(truth)} test\n")
    print(f"{'arm':12s}{'n':>6}{'test r':>10}")
    for model, want in EXPECTED_ARM_R.items():
        pairs = [(p, t) for p, t in zip(preds[model], truth) if p is not None]
        got = pearson([p for p, _ in pairs], [t for _, t in pairs])
        print(f"{model:12s}{len(pairs):>6}{got:>+10.3f}")
        if abs(got - want) > 0.0006:
            failures.append(f"{model} test r: {got:+.3f} != {want:+.3f}")

    print(f"\n{'de-biased mean':12s}{len(truth):>6}{r:>+10.3f}   "
          f"MAE {mae_kcal:.2f} kcal/mol")
    if abs(r - EXPECTED_FUSED_R) > 0.0006:
        failures.append(f"fused r: {r:+.3f} != {EXPECTED_FUSED_R:+.3f}")
    if abs(mae_kcal - EXPECTED_FUSED_MAE) > 0.005:
        failures.append(f"fused MAE: {mae_kcal:.2f} != {EXPECTED_FUSED_MAE}")

    if failures:
        print("\nFAIL")
        for f in failures:
            print("  " + f)
        return 1
    print("\nOK: r = +0.573 and MAE 1.46 kcal/mol reproduce, "
          "with all four individual arm correlations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
