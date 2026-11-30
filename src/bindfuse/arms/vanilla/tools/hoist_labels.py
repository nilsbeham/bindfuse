#!/usr/bin/env python3
"""
hoist_labels.py -- move affinity labels out of consolidated/yamls/ into manifest.json.

Why this is not optional
------------------------
`trainingv3.load_input` runs, for EVERY __getitem__:

    yaml_path = target_dir / "yamls" / f"{record.id}.yaml"
    if yaml_path.exists():
        ccd = load_canonicals(mol_dir)
        yaml_target = parse_yaml(yaml_path, ccd=ccd, mol_dir=mol_dir, boltz2=True)

`parse_yaml` re-parses the SMILES ligand and regenerates an RDKit conformer from
scratch. Measured on this project's Pose-A peptides: **median 9.1 s per row, worst
observed 300.7 s**. With `num_workers: 0` (which the affinity config sets, and
which the assay-grouped sampler requires) that cost is serial and not overlapped
with the GPU, so a 3,312-sample epoch spends roughly **8 hours re-parsing YAML**
against ~30 minutes of actual training.

The YAML is only consulted for two things, and both are already available without
it:

  * `record.affinity`  -> belongs in manifest.json, which is where the data module
                          reads it when yamls/ is absent
  * `extra_mols`       -> already on disk as mols/<id>.pkl, written by boltz itself

So this hoists the affinity block into the manifest once, using a plain YAML load
(milliseconds -- no RDKit, no conformers), takes `mw` from the pickled ligand
exactly as `schema.py` computes it (`Descriptors.MolWt` on the same `mol_no_h`
object boltz pickled), then renames yamls/ out of the way.

Fully reversible: rename `yamls_disabled/` back to `yamls/`.
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import yaml
from rdkit.Chem import Descriptors

NONPOLYMER = 3


def affinity_from_yaml(path: Path) -> dict | None:
    """The affinity block, read as plain YAML -- no RDKit, no conformer work."""
    doc = yaml.safe_load(path.read_text())
    for prop in doc.get("properties") or []:
        if "affinity" in prop:
            return prop["affinity"]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="dir containing consolidated/")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-yamls", action="store_true",
                    help="hoist the labels but leave yamls/ in place (the per-item "
                         "reparse then still happens -- only use to inspect)")
    args = ap.parse_args()

    C = args.data / "consolidated"
    yamls = C / "yamls"
    man_p = C / "manifest.json"
    if not yamls.is_dir():
        print(f"no {yamls} -- nothing to hoist (labels must already be in the manifest)")
        return 0

    manifest = json.loads(man_p.read_text())
    records = manifest["records"]
    by_id = {r["id"]: r for r in records}
    print(f"{len(records)} records, {len(list(yamls.glob('*.yaml')))} yamls")

    done, missing, changed, conflicts = 0, [], 0, []
    for rid, rec in by_id.items():
        yp = yamls / f"{rid}.yaml"
        if not yp.exists():
            missing.append(rid)
            continue
        aff = affinity_from_yaml(yp)
        if aff is None:
            missing.append(rid)
            continue

        binder = aff.get("binder")
        # map the YAML's chain LETTER to the manifest's numeric chain_id
        chain_id = None
        for ch in rec["chains"]:
            if ch["chain_name"] == binder:
                chain_id = ch["chain_id"]
                break
        if chain_id is None:
            lig = [c for c in rec["chains"] if c["mol_type"] == NONPOLYMER]
            if len(lig) != 1:
                conflicts.append(f"{rid}: binder {binder!r} not found and "
                                 f"{len(lig)} non-polymer chains")
                continue
            chain_id = lig[0]["chain_id"]

        mp = C / "mols" / f"{rid}.pkl"
        mw = None
        if mp.exists():
            with mp.open("rb") as f:
                mols = pickle.load(f)  # noqa: S301
            lg = [k for k in mols if k.startswith("LIG")]
            if len(lg) == 1:
                mw = float(Descriptors.MolWt(mols[lg[0]]))
        if mw is None and isinstance(rec.get("affinity"), dict):
            mw = rec["affinity"].get("mw")
        if mw is None:
            conflicts.append(f"{rid}: cannot determine ligand MW")
            continue

        conf = aff.get("confidence", 1.0)
        if not isinstance(conf, (int, float)):
            conflicts.append(f"{rid}: confidence is {conf!r}, not numeric -- it is "
                             f"used as a loss sample_weight")
            continue

        new = {
            "chain_id": int(chain_id),
            "mw": mw,
            "value": None if aff.get("value") is None else float(aff["value"]),
            # NOT `aff.get("is_binder", True)`. When the YAML omits is_binder that
            # is deliberate: featurizerv2 sets binary_target_mask=0 for None, which
            # masks the binary focal loss OFF. Defaulting to True instead switches
            # it ON with an all-positive, degenerate label set (every row a binder),
            # and the shipped config gives that term weight 1.0.
            "is_binder": aff.get("is_binder", None),
            "assay_id": None if aff.get("assay_id") is None else str(aff["assay_id"]),
            "measurement_type": aff.get("measurement_type"),
            "confidence": float(conf),
        }
        if rec.get("affinity") != new:
            changed += 1
        rec["affinity"] = new
        done += 1

    print(f"hoisted {done} affinity blocks ({changed} differed from the manifest)")
    if missing:
        print(f"  {len(missing)} record(s) had no affinity in yamls/, e.g. {missing[:5]}")
    if conflicts:
        print(f"  {len(conflicts)} CONFLICT(S):")
        for c in conflicts[:10]:
            print(f"    {c}")
        print("\nrefusing to write -- resolve these first")
        return 1

    vals = [r["affinity"]["value"] for r in records
            if isinstance(r.get("affinity"), dict) and r["affinity"]["value"] is not None]
    if vals:
        print(f"label range: {min(vals):+.2f} .. {max(vals):+.2f}  "
              f"(Boltz-2 scale is log10(IC50 uM): negative = strong)")
        if min(vals) > 0:
            print("  WARNING: no negative labels at all. If these came from pAff, "
                  "check you stored 6-pAff and not pAff-6.")

    if args.dry_run:
        print("\n--dry-run: nothing written")
        return 0

    backup = man_p.with_suffix(".json.pre_hoist")
    if not backup.exists():
        shutil.copy2(man_p, backup)
        print(f"backed up manifest -> {backup.name}")
    man_p.write_text(json.dumps(manifest, indent=1))

    if not args.keep_yamls:
        dest = C / "yamls_disabled"
        if dest.exists():
            print(f"{dest} already exists; leaving yamls/ alone")
        else:
            yamls.rename(dest)
            print(f"renamed yamls/ -> yamls_disabled/  "
                  f"(load_input no longer re-parses per item; rename back to undo)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
