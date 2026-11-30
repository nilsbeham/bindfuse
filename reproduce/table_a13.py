"""Table A.13: untuned single-model baselines on the fusion arena.

Each arm's pre-fine-tuning predictions, scored on the same n = 675 arena as
Section 4.8 (PLM rows n = 446, canonical only). GEMS pretrain fold 2 is the
checkpoint that actually enters the untuned four-model combination in Table 4.5;
the other four folds show how much this varies by initialisation alone.

This is the table behind the negative finding the README leads with: the
residue-encoded head starts at r = 0.063 and the vanilla head at r = 0.260.

Run:  python reproduce/table_a13.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bindfuse.fusion import boltz_to_paff  # noqa: E402
from bindfuse.stats import pearson, spearman  # noqa: E402

# label -> (n, r, rho); the thesis quotes three decimals
EXPECTED = [
    ("GEMS pretrain fold 2 (used in the combiner)", 675, 0.374, 0.357),
    ("GEMS pretrain fold 0", 675, 0.222, 0.216),
    ("GEMS pretrain fold 1", 675, 0.347, 0.351),
    ("GEMS pretrain fold 3", 675, 0.423, 0.410),
    ("GEMS pretrain fold 4", 675, 0.353, 0.363),
    ("Boltz-2 vanilla, untuned", 675, 0.260, 0.272),
    ("Boltz-2 residue, untrained head", 675, 0.063, 0.055),
    ("PLM B_ppi_only", 446, 0.187, 0.170),
    ("PLM A_ppi_only", 446, 0.182, 0.159),
]
TOL = 5e-4


def read(path: Path, key: str):
    with open(path, encoding="utf-8") as fh:
        return {r[key]: r for r in csv.DictReader(fh)}


def main() -> int:
    root = Path(__file__).resolve().parent.parent / "data/predictions"
    gems = read(root / "gems/v2_test_predictions.csv", "id")
    gems_zs = read(root / "gems/v2_test_zeroshot_ensemble.csv", "id")
    boltz = read(root / "vanilla/test_predictions_epoch41.csv", "sample_id")
    boltz_zs = read(root / "vanilla/test_zeroshot.csv", "sample_id")
    residue = read(root / "residue/per_complex_test.csv", "sample_id")
    plm = read(root / "plm/plm_test_all_arms.csv", "dataset_row_id")

    # the arena is defined by the three structure arms, exactly as in Table 4.5
    ids = sorted(set(gems) & set(boltz) & set(residue))
    ids_plm = [i for i in ids if i in plm]
    truth = [float(gems[i]["true"]) for i in ids]
    truth_plm = [float(gems[i]["true"]) for i in ids_plm]

    got = []
    # GEMS zero-shot columns seed0..seed4 are the five de-leaked pretrain folds
    for fold in (2, 0, 1, 3, 4):
        got.append((ids, truth, [float(gems_zs[i][f"seed{fold}"]) for i in ids]))
    got.append((ids, truth, [boltz_to_paff(boltz_zs[i]["affinity_pred"]) for i in ids]))
    got.append((ids, truth, [boltz_to_paff(residue[i]["pred_stock"]) for i in ids]))
    got.append((ids_plm, truth_plm, [float(plm[i]["B_ppi_only"]) for i in ids_plm]))
    got.append((ids_plm, truth_plm, [float(plm[i]["A_ppi_only"]) for i in ids_plm]))

    bad = 0
    print(f"  {'untuned model':44s} {'n':>4s} {'r':>7s} {'rho':>7s}")
    for (label, want_n, want_r, want_rho), (rid, t, p) in zip(EXPECTED, got):
        r, rho = pearson(p, t), spearman(p, t)
        ok = (len(rid) == want_n and abs(r - want_r) <= TOL
              and abs(rho - want_rho) <= TOL)
        bad += not ok
        mark = "" if ok else f"   <-- expected n={want_n} r={want_r} rho={want_rho}"
        print(f"  {label:44s} {len(rid):4d} {r:+7.3f} {rho:+7.3f}{mark}")

    if bad:
        print(f"  {bad} row(s) disagree with Table A.13")
        return 1
    print("  Table A.13 reproduces")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
