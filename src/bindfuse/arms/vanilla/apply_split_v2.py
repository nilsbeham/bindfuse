#!/usr/bin/env python3
"""
Apply the v2 evaluation split to a machine that already has the run_003 dataset.

Ships only the two id lists. Manifests and path configs are rebuilt LOCALLY from
your own manifest.json / manifest_test.json, so nothing machine-specific travels.

  python3 apply_split_v2.py --consolidated /path/to/data/vanilla/consolidated \
                            [--paths-dir /path/to/config_aff/paths] [--write]

Without --write it only verifies and reports. Nothing is deleted; v1 files stay.
"""
import argparse, json, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--consolidated", required=True, type=Path)
ap.add_argument("--paths-dir", type=Path, default=None,
                help="config_aff/paths dir; if given, the four v2 yamls are written there")
ap.add_argument("--base-dir", type=Path, default=None,
                help="value for paths.base_dir (default: parent of --consolidated)")
ap.add_argument("--mol-dir", type=Path, default=Path.home()/".boltz/mols")
ap.add_argument("--pretrained", type=Path, default=Path.home()/".boltz/boltz2_aff.ckpt")
ap.add_argument("--output-dir", type=Path, default=None)
ap.add_argument("--write", action="store_true")
a = ap.parse_args()

C = a.consolidated
HERE = Path(__file__).resolve().parent
val2  = [x for x in (HERE/"val_split_v2.txt").read_text().split()]
test2 = [x for x in (HERE/"test_split_v2.txt").read_text().split()]
print(f"v2 lists: {len(val2)} val, {len(test2)} test")

man  = json.loads((C/"manifest.json").read_text())["records"]
mant = json.loads((C/"manifest_test.json").read_text())["records"]
byid = {r["id"]: r for r in man + mant}
oldval = set((C/"val_split.txt").read_text().split())
train  = [r["id"] for r in man if r["id"] not in oldval]

fail = []
miss = [i for i in val2 + test2 if i not in byid]
if miss: fail.append(f"{len(miss)} v2 ids not present locally, e.g. {miss[:3]}")
if set(val2) & set(test2):      fail.append("val2 and test2 overlap")
if set(train) & set(val2):      fail.append("train overlaps new val")
if set(train) & set(test2):     fail.append("train overlaps new test")
pool_local = oldval | {r["id"] for r in mant}
if set(val2) | set(test2) != pool_local:
    d1 = len(pool_local - (set(val2)|set(test2))); d2 = len((set(val2)|set(test2)) - pool_local)
    fail.append(f"v2 pool != local val+test pool (local-only {d1}, v2-only {d2}) "
                f"-- your dataset build differs from the source machine")
print(f"local: {len(train)} train, {len(oldval)} old val, {len(mant)} old test")
if fail:
    print("\nFAILED:"); [print("  -", f) for f in fail]; sys.exit(1)
print("verification OK -- train is unchanged, no leakage, pools match")

if not a.write:
    print("\n(dry run; pass --write to create the manifests and configs)"); sys.exit(0)

for name, ids in (("manifest_v2.json", train + val2),
                  ("manifest_val_v2.json", val2),
                  ("manifest_test_v2.json", test2)):
    (C/name).write_text(json.dumps({"records": [byid[i] for i in ids]}))
    print(f"wrote {C/name}  ({len(ids)} records)")
for name, ids in (("val_split_v2.txt", val2), ("test_split_v2.txt", test2)):
    (C/name).write_text("".join(f"{i}\n" for i in sorted(ids)))
    print(f"wrote {C/name}")

if a.paths_dir:
    base = a.base_dir or C.parent
    out  = a.output_dir or (base.parent/"ckpt_final")
    cfg = ("# v2 evaluation split. TRAIN IS UNCHANGED from v1; only the val/test\n"
           "# boundary moved. See SPLITS.md for why.\n"
           f"pretrained: {a.pretrained}\nbase_dir: {base}\nmol_dir: {a.mol_dir}\n")
    specs = [("vanilla_v2",          "val_split_v2.txt",  "manifest_v2.json",      len(train), out),
             ("vanilla_val_v2",      "val_split_v2.txt",  "manifest_val_v2.json",  16, base.parent/"ckpt_val_v2"),
             ("vanilla_test_v2",     "test_split_v2.txt", "manifest_test_v2.json", 16, base.parent/"ckpt_test_v2"),
             ("vanilla_trainasval_v2","trainasval_split.txt","manifest_v2.json",   16, base.parent/"ckpt_trainasval_v2")]
    for nm, sp, mf, spe, od in specs:
        (a.paths_dir/f"{nm}.yaml").write_text(
            cfg + f"output_dir: {od}\nsplit_file: {C/sp}\n"
                  f"samples_per_epoch: {spe}\nmanifest_path: {C/mf}\n")
        print(f"wrote {a.paths_dir/nm}.yaml")
print("\ndone. Point your training launcher at paths=vanilla_v2 and recompute the\n"
      "vanilla baseline on the new val half before quoting any improvement.")
