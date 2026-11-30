"""Table A.10: per-seed breakdown of the pretrained-GEMS fine-tune.

All five seeds fine-tune from the same pretrain-fold-2 checkpoint, varying only
the fine-tuning random seed. The table's own claim is that validation and test
rank agree (Pearson +0.656 / Spearman +0.700) and that seed 4 is the arg-max on
both -- which is what makes seed 4 a validation-selected, not a test-selected,
choice.

Run:  python reproduce/table_a10.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bindfuse.stats import pearson, spearman  # noqa: E402

EXPECTED_VAL = [0.3664, 0.3759, 0.3362, 0.3561, 0.3824]
EXPECTED_TEST = [0.3981, 0.3618, 0.3564, 0.3788, 0.4309]
EXPECTED_TEST_RHO = [0.4093, 0.3710, 0.3515, 0.3700, 0.4430]
EXPECTED_ENSEMBLE = (0.3921, 0.4132, 0.4209)   # val r, test r, test rho
EXPECTED_RANK_AGREEMENT = (0.656, 0.700)        # Pearson, Spearman across the 5 seeds
TOL = 5e-4


def load(path: Path):
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    truth = [float(r["true"]) for r in rows]
    seeds = [[float(r[f"seed{k}"]) for r in rows] for k in range(5)]
    ens = [float(r["ensemble"]) for r in rows]
    return truth, seeds, ens


def main() -> int:
    root = Path(__file__).resolve().parent.parent / "data/predictions/gems"
    v_truth, v_seeds, v_ens = load(root / "v2_val_predictions.csv")
    t_truth, t_seeds, t_ens = load(root / "v2_test_predictions.csv")

    val_r = [pearson(s, v_truth) for s in v_seeds]
    test_r = [pearson(s, t_truth) for s in t_seeds]
    test_rho = [spearman(s, t_truth) for s in t_seeds]

    bad = 0
    print(f"  {'seed':6s} {'val r':>9s} {'test r':>9s} {'test rho':>9s}")
    for k in range(5):
        got = (val_r[k], test_r[k], test_rho[k])
        want = (EXPECTED_VAL[k], EXPECTED_TEST[k], EXPECTED_TEST_RHO[k])
        ok = all(abs(g - w) <= TOL for g, w in zip(got, want))
        bad += not ok
        mark = "" if ok else "   <-- MISMATCH " + str(want)
        print(f"  {k:<6d} {got[0]:+9.4f} {got[1]:+9.4f} {got[2]:+9.4f}{mark}")

    ens = (pearson(v_ens, v_truth), pearson(t_ens, t_truth), spearman(t_ens, t_truth))
    ok = all(abs(g - w) <= TOL for g, w in zip(ens, EXPECTED_ENSEMBLE))
    bad += not ok
    print(f"  {'ens':6s} {ens[0]:+9.4f} {ens[1]:+9.4f} {ens[2]:+9.4f}"
          f"{'' if ok else '   <-- MISMATCH ' + str(EXPECTED_ENSEMBLE)}")

    # the caption's own claim: validation rank predicts test rank across the 5 seeds
    agree = (pearson(val_r, test_r), spearman(val_r, test_r))
    ok = all(abs(g - w) <= 5e-3 for g, w in zip(agree, EXPECTED_RANK_AGREEMENT))
    bad += not ok
    print(f"  val-vs-test agreement over the 5 seeds: "
          f"Pearson {agree[0]:+.3f}  Spearman {agree[1]:+.3f}"
          f"{'' if ok else '   <-- MISMATCH ' + str(EXPECTED_RANK_AGREEMENT)}")

    if val_r.index(max(val_r)) != 4:
        print("  FAIL: seed 4 is not the validation arg-max")
        bad += 1
    else:
        print("  seed 4 is the validation arg-max -- selection did not touch test")

    if bad:
        print(f"  {bad} row(s) disagree with Table A.10")
        return 1
    print("  Table A.10 reproduces")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
