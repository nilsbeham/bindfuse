#!/usr/bin/env python3
"""Filter a precomputed GEMS PDBbind dataset (.pt) down to the de-leaked code list.

GEMS's PDBbind_Dataset stores graphs in `self.input_data`, a dict keyed by
CONSECUTIVE integers, and `get(idx)` indexes that dict directly while `len()`
returns len(input_data).  So after dropping entries the keys MUST be renumbered
0..n-1 -- otherwise DataLoader requests idx that no longer exist (KeyError) or
silently never sees the tail of the data.

Graph ids in PDBbind datasets may carry an embedding suffix
(e.g. '1abc_ChemBERTa_77M_MLM_L00001'); the 4-character PDB code is the prefix
before the first underscore.
"""
import argparse, json, sys, collections
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gems_src"))
import gems_compat  # noqa: F401  (restores torch.load(weights_only=False))
from Dataset import PDBbind_Dataset  # noqa: F401  (needed to unpickle the object)


def base_code(gid):
    return str(gid).split("_")[0].lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_pt", required=True)
    ap.add_argument("--keep", required=True, help="deleaked_split_v6.json (key 'train') -- the de-leaked keep list")
    ap.add_argument("--out_pt", required=True)
    a = ap.parse_args()

    keep = {c.lower() for c in json.load(open(a.keep))["train"]}
    print(f"keep list: {len(keep)} PDB codes")

    ds = torch.load(a.in_pt, weights_only=False)
    n0 = len(ds.input_data)
    print(f"loaded {a.in_pt}: {n0} graphs")

    ids = [str(g.id) for g in ds.input_data.values()]
    codes = {base_code(i) for i in ids}
    print(f"  distinct graph ids: {len(set(ids))}   distinct PDB codes: {len(codes)}")
    print(f"  example ids: {ids[:3]}")

    dupes = [c for c, n in collections.Counter(base_code(i) for i in ids).items() if n > 1]
    if dupes:
        print(f"  NOTE: {len(dupes)} codes appear in >1 graph, e.g. {dupes[:5]}")

    missing = keep - codes
    print(f"  keep-codes absent from this dataset: {len(missing)}")

    kept = {}
    dropped_codes = set()
    for g in ds.input_data.values():
        c = base_code(g.id)
        if c in keep:
            kept[len(kept)] = g          # RENUMBER 0..n-1
        else:
            dropped_codes.add(c)
    ds.input_data = kept
    if hasattr(ds, "filepaths"):
        ds.filepaths = [p for p in getattr(ds, "filepaths", []) if base_code(Path(p).name) in keep]

    print(f"\nkept {len(kept)} / {n0} graphs   ({100*len(kept)/n0:.1f}%)")
    print(f"dropped {n0-len(kept)} graphs spanning {len(dropped_codes)} codes")

    # integrity assertions
    assert list(ds.input_data.keys()) == list(range(len(kept))), "keys not consecutive"
    assert len(ds) == len(kept), f"len(ds)={len(ds)} != {len(kept)}"
    probe = ds[len(kept) - 1]
    assert base_code(probe.id) in keep, "last graph is not in the keep list"
    assert all(base_code(g.id) in keep for g in ds.input_data.values()), "a dropped code survived"
    print("integrity: keys consecutive, len() correct, last index loads, no stray codes")

    torch.save(ds, a.out_pt)
    print(f"wrote {a.out_pt}")


if __name__ == "__main__":
    main()
