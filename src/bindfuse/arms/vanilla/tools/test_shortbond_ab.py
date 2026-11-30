#!/usr/bin/env python3
"""test_shortbond_ab.py -- does a compressed covalent bond change what the
affinity head predicts?

The transplant kept rows whose worst bond is 0.5-0.9 A, arguing the head only
ever sees a distogram. build_vanilla.py originally threw those 205 rows away.
This settles it by building two identical mini-datasets that differ ONLY in
geometry -- one as delivered, one with every sub-0.9 A bond pushed out to 1.5 A
along its own bond vector -- so a validation pass over each can be diffed.

Rationale for the repair distance: the affinity module bins pair distances with
`torch.linspace(2, 22, 63)`, so bin 0 is everything <= 2 A. 1.5 A is a normal
covalent bond and lands in the same bin as 0.5 A, which is precisely the claim
under test: if the head is blind to the difference, the two runs must agree.
"""
from __future__ import annotations
import argparse, json, pickle
from pathlib import Path
import numpy as np, pandas as pd

MIN_BOND, TARGET = 0.9, 1.5


def repair(src: Path, dst: Path) -> int:
    d = dict(np.load(src, allow_pickle=True))
    atoms = d["atoms"].copy()
    xyz = np.stack([np.asarray(a["coords"], np.float32) for a in atoms])
    b = d["bonds"]
    if not b.size:
        return 0
    i1, i2 = b["atom_1"], b["atom_2"]
    short = np.linalg.norm(xyz[i1] - xyz[i2], axis=1) < MIN_BOND
    if not short.any():
        return 0
    for a1, a2 in zip(i1[short], i2[short]):
        v = xyz[a2] - xyz[a1]
        n = float(np.linalg.norm(v))
        v = v / n if n > 1e-6 else np.array([1.0, 0.0, 0.0], np.float32)
        xyz[a2] = xyz[a1] + TARGET * v
    atoms["coords"] = xyz
    d["atoms"] = atoms
    d["coords"] = np.array([(tuple(c),) for c in xyz], dtype=d["coords"].dtype)
    np.savez_compressed(dst, **d)
    return int(short.sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True, type=Path)
    ap.add_argument("--vanilla", required=True, type=Path, help="built dataset to source rows from")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()

    a = pd.read_csv(args.audit)
    C = args.vanilla / "consolidated"
    recs = {r["id"]: r for r in json.loads((C / "manifest.json").read_text())["records"]}
    recs.update({r["id"]: r for r in json.loads((C / "manifest_test.json").read_text())["records"]})

    # Rows with a short bond that also have a label available here. They are
    # excluded from the built dataset, so their structures come from source.
    TD = Path("/home/nilsbeham/boltz2_project/posea_pocket_2026-08-16/consolidated")
    EV = Path("/home/nilsbeham/boltz2_project/residue_trainset_2026-08-12/runs")
    tman = {r["id"]: r for r in json.loads((TD / "manifest.json").read_text())["records"]}

    cand = a[(a.n_short_bonds > 0) & (a.crop_err.isna()) & (a.id.isin(tman))].head(args.n)
    print(f"{len(cand)} train rows with a bond < {MIN_BOND} A")

    for tag in ("orig", "repaired"):
        for d in ("structures", "embeddings", "mols", "msa"):
            (args.out / tag / "consolidated" / d).mkdir(parents=True, exist_ok=True)

    kept, nfix = [], 0
    for rid in cand.id:
        rec = tman[rid]
        s = TD / "structures_poseB_coords" / f"pre_affinity_{rid}.npz"
        for tag in ("orig", "repaired"):
            O = args.out / tag / "consolidated"
            dst = O / "structures" / f"pre_affinity_{rid}.npz"
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            if tag == "orig":
                dst.symlink_to(s.resolve())
            else:
                nfix += repair(s, dst)
            for sub, fn in (("embeddings", f"embeddings_{rid}.npz"), ("mols", f"{rid}.pkl")):
                p = O / sub / fn
                if not p.exists() and not p.is_symlink():
                    p.symlink_to((TD / sub / fn).resolve())
            for ch in rec["chains"]:
                mid = ch.get("msa_id")
                if mid not in (-1, "", None):
                    p = O / "msa" / f"{mid}.npz"
                    if not p.exists() and not p.is_symlink():
                        p.symlink_to((TD / "msa" / f"{mid}.npz").resolve())
        kept.append(rec)

    for tag in ("orig", "repaired"):
        O = args.out / tag / "consolidated"
        # every row on the val side: validation_only scores exactly this set
        (O / "manifest.json").write_text(json.dumps({"records": kept}, indent=1))
        (O / "val_split.txt").write_text("".join(f"{r['id']}\n" for r in kept))
    print(f"built {len(kept)} rows x2 ; repaired {nfix} bonds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
