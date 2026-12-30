#!/usr/bin/env python3
"""Table 4.5, last row: fusion correlation controlled for ligand size and interface size.

The thesis reports the four-model fusion's test correlation after partialling out both the
ligand-atom count and the interface-residue count: +0.147 untuned, +0.375 fine-tuned
(Table 4.5, Appendix A.2.5).

Neither covariate survived in any released file, which is why `docs/COVERAGE.md` lists this
row as unasserted. Both are recomputed here from the predicted evaluation structures:

    data/structure/interface_counts_test.csv

built by `tools/interface_counts.py` from the 675 Pose B evaluation structures. Those
structures are not part of the public data release (only the 3,314 training structures are),
so this script depends on a file regenerated from the author's own machines rather than on
the public mirror. The counting rule is stated in `tools/interface_counts.py`.

**This is a reconstruction.** The thesis's own definition of "interface-residue count" was not
recorded: cutoff, atom selection and whether hydrogens counted are all unknown. Agreement to
the third decimal is therefore not expected, and three cutoffs are available so the
sensitivity is visible. The claim this script can support is that the fine-tuned fusion keeps
a clear positive correlation once both size covariates are removed, and that the untuned
fusion largely does not.

At the 5 A cutoff the reconstruction lands within 0.011 of both published values, which is
closer than the method guarantees. Treat that as encouraging, not as proof that the original
covariate is recovered.

Usage:
    python reproduce/table_4_5_interface.py
    python reproduce/table_4_5_interface.py --cutoff 4A
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bindfuse.stats import pearson, residuals  # noqa: E402

THESIS = {"untuned": +0.147, "finetuned": +0.375}
# A reconstruction, not a recovery, so this is a tolerance rather than an equality. At the
# 5 A cutoff both rows land within 0.011 of the thesis, which is close enough to suggest the
# original definition was similar; 0.025 leaves room for that without accepting a different
# answer. Widen it only with a reason, and record the reason here.
TOLERANCE = 0.025


def boltz_to_paff(x):
    return 6.0 - float(x)


def read(path, key):
    with open(path, encoding="utf-8") as fh:
        return {r[key]: r for r in csv.DictReader(fh)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/predictions"))
    ap.add_argument("--structure", type=Path,
                    default=Path("data/structure/interface_counts_test.csv"))
    ap.add_argument("--cutoff", default="5A", choices=["4A", "5A", "8A"])
    args = ap.parse_args()

    # column choices follow reproduce/table_4_5_untuned.py exactly
    gems_ft = read(args.data / "gems/v2_test_predictions.csv", "id")
    gems_zs = read(args.data / "gems/v2_test_zeroshot_ensemble.csv", "id")
    boltz_ft = read(args.data / "vanilla/test_predictions_epoch41.csv", "sample_id")
    boltz_zs = read(args.data / "vanilla/test_zeroshot.csv", "sample_id")
    residue = read(args.data / "residue/per_complex_test.csv", "sample_id")
    plm = read(args.data / "plm/plm_test_all_arms.csv", "dataset_row_id")
    struct = read(args.structure, "dataset_row_id")

    ids = sorted(set(gems_ft) & set(boltz_ft) & set(residue))
    missing = [i for i in ids if i not in struct]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(ids)} arena rows have no interface count "
            f"(first: {missing[0]}). Regenerate with tools/interface_counts.py."
        )

    truth = [float(gems_ft[i]["true"]) for i in ids]
    col = f"n_interface_residues_{args.cutoff.replace('A', 'A')}"
    covariates = [
        [float(struct[i]["n_peptide_atoms"]) for i in ids],
        [float(struct[i][col]) for i in ids],
    ]

    arms = {
        "untuned": {
            "gems": [float(gems_zs[i]["seed2"]) for i in ids],
            "boltz_lig": [boltz_to_paff(boltz_zs[i]["affinity_pred"]) for i in ids],
            "boltz_res": [boltz_to_paff(residue[i]["pred_stock"]) for i in ids],
            "plm": [float(plm[i]["B_ppi_only"]) if i in plm else None for i in ids],
        },
        "finetuned": {
            "gems": [float(gems_ft[i]["seed4"]) for i in ids],
            "boltz_lig": [boltz_to_paff(boltz_ft[i]["affinity_pred"]) for i in ids],
            "boltz_res": [boltz_to_paff(residue[i]["pred_epoch13"]) for i in ids],
            "plm": [float(plm[i]["B_peptide_only"]) if i in plm else None for i in ids],
        },
    }

    print(f"n = {len(ids)}   interface cutoff = {args.cutoff}   "
          f"covariates = peptide heavy atoms, interface residues\n")

    failures = []
    for condition, preds in arms.items():
        series = list(preds.values())
        fused = []
        for row in zip(*series):
            vals = [v for v in row if v is not None]
            fused.append(sum(vals) / len(vals))

        raw = pearson(fused, truth)
        ctrl = pearson(residuals(fused, covariates), residuals(truth, covariates))
        want = THESIS[condition]
        ok = abs(ctrl - want) <= TOLERANCE
        print(f"{condition:10s}  r = {raw:+.4f}   interface+size controlled r = {ctrl:+.4f}"
              f"   thesis {want:+.3f}   {'ok' if ok else 'OUTSIDE TOLERANCE'}")
        if not ok:
            failures.append((condition, ctrl, want))

    print(f"\nTolerance is {TOLERANCE:+.2f}: the covariate definition is reconstructed, "
          f"not recovered. See the module docstring.")

    if failures:
        for condition, got, want in failures:
            print(f"FAIL {condition}: {got:+.4f} vs thesis {want:+.3f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
