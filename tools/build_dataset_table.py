"""Build data/splits/dataset.csv -- one row per evaluated complex, with the
membership of each fine-tuning arm.

Every column is derived from files already in this repository; nothing is
fetched and nothing is hand-entered. Run from the repository root:

    python3 tools/build_dataset_table.py

Scope is the evaluation universe: the union, over the four arms, of the
complexes each arm scored on validation and on test. Training rows are not
included -- no arm ships per-row training predictions, so their membership
could not be stated honestly here.

An arm can be missing a complex for arm-specific reasons: the vanilla and
residue arms drop complexes their cropper could not fit, GEMS drops complexes
whose graph could not be built, and the PLM arm evaluates only the smaller
canonical sequence-only subset (Section 3.9). This is why the thesis reports
a different n per arm -- vanilla 726, residue 683, GEMS 718, fusion 675 --
and those counts are reproduced by reproduce/check_splits.py from this file.

Metadata comes from the residue arm's per_complex_{val,test}.csv where the
complex appears there (it is the only source with sequences), and otherwise
from the GEMS pool.csv. Rows carry which source was used.

Label convention (see fusion.py): per_complex `target` and the vanilla and
residue `affinity_target` are 6 - pAff; GEMS `pAff`/`true` and the PLM `pAff`
are pAff directly. The `paff` column below is always pAff.
"""
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ARMS = {
    "vanilla": ("data/predictions/vanilla/{split}_predictions_epoch41.csv", "sample_id"),
    "residue": ("data/predictions/residue/{residue_file}", "sample_id"),
    "gems": ("data/predictions/gems/v2_{split}_predictions.csv", "id"),
    "plm": ("data/predictions/plm/plm_{split}_all_arms.csv", "dataset_row_id"),
}
RESIDUE_FILE = {"val": "val_predictions_epoch13.csv", "test": "preds_test_epoch13.csv"}


def read(path):
    with open(os.path.join(ROOT, path), newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    pool = {r["id"]: r for r in read("data/predictions/gems/pool.csv")}
    rows = []
    for split in ("val", "test"):
        meta = {r["sample_id"]: r
                for r in read(f"data/predictions/residue/per_complex_{split}.csv")}
        member = {}
        for arm, (tpl, key) in ARMS.items():
            path = tpl.format(split=split, residue_file=RESIDUE_FILE[split])
            member[arm] = {r[key] for r in read(path)}

        for sid in sorted(set().union(*member.values())):
            if sid in meta:
                m = meta[sid]
                rows.append({
                    "id": sid, "split": split,
                    "paff": f"{6.0 - float(m['target']):.6f}",
                    "mw": m["mw"], "assay_id": m["assay_id"],
                    "measurement_type": m["measurement_type"],
                    "receptor_res": m["receptor_res"], "binder_res": m["binder_res"],
                    "meta_source": "per_complex",
                })
            elif sid in pool:
                m = pool[sid]
                rows.append({
                    "id": sid, "split": split, "paff": f"{float(m['pAff']):.6f}",
                    "mw": m["mw"], "assay_id": m["assay_id"],
                    "measurement_type": m["measurement_type"],
                    "receptor_res": "", "binder_res": "",
                    "meta_source": "gems_pool",
                })
            else:
                raise KeyError(f"{sid} ({split}) has no metadata in either source")
            rows[-1].update({f"in_{a}": int(sid in member[a]) for a in ARMS})

    out = os.path.join(ROOT, "data/splits/dataset.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}: {len(rows)} rows")
    for split in ("val", "test"):
        s = [r for r in rows if r["split"] == split]
        print(f"  {split:4s} union={len(s):4d}  " + "  ".join(
            f"{a}={sum(int(r['in_' + a]) for r in s)}" for a in ARMS))


if __name__ == "__main__":
    main()
