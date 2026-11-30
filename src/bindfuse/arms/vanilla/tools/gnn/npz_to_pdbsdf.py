#!/usr/bin/env python3
"""
Convert consolidated Boltz npz complexes into the ID.pdb + ID.sdf pairs that
GEMS_dataprep_workflow.py expects.

    tools/gnn/npz_to_pdbsdf.py <split_file> <out_dir> [--limit N]

WHY THE COORDINATES COME FROM THE NPZ, NOT THE MOL PICKLE
---------------------------------------------------------
mols/<id>.pkl holds an RDKit Mol whose conformer is an idealised reference
conformer centred on the origin -- NOT the bound pose (verified: ligand centroid
~[0,0,0] while the npz ligand centroid is 10-30 A away, sitting 2.1-2.7 A from
the protein).  The pose lives in structures/pre_affinity_<id>.npz.

So we take chemistry (elements, bonds, charges) from the pickle and OVERWRITE the
conformer with the npz coordinates.  Atom order corresponds 1:1 -- verified over
60 random test complexes: 0 element mismatches, mean bond length 1.422 A after
transplant (a wrong ordering would give ~random interatomic distances).

Protein: chain with mol_type == 0, heavy atoms only, absent atoms skipped.
Ligand:  the non-protein chain, always a single residue named LIG1.
"""
import argparse, pickle, sys
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/vanilla/consolidated"

PDB_ATOM = ("ATOM  {serial:>5d} {name:<4s}{alt:1s}{resname:>3s} {chain:1s}"
            "{resseq:>4d}{icode:1s}   {x:8.3f}{y:8.3f}{z:8.3f}"
            "{occ:6.2f}{bfac:6.2f}          {elem:>2s}\n")


def fmt_atom_name(name):
    """PDB puts 1-char-element names at column 14, so they read ' CA ' not 'CA  '."""
    return name.ljust(4) if len(name) >= 4 else (" " + name).ljust(4)


def write_pdb(sid, st, path):
    atoms, chains, residues = st["atoms"], st["chains"], st["residues"]
    n = 0
    with open(path, "w") as fh:
        fh.write(f"HEADER    {sid.upper()}_PROTEIN\n")
        for c in chains:
            if int(c["mol_type"]) != 0:
                continue
            cname = str(c["name"])[:1] or "A"
            r0, rn = int(c["res_idx"]), int(c["res_num"])
            for ri in range(r0, r0 + rn):
                res = residues[ri]
                a0, an = int(res["atom_idx"]), int(res["atom_num"])
                for ai in range(a0, a0 + an):
                    a = atoms[ai]
                    if not bool(a["is_present"]):
                        continue
                    nm = str(a["name"]).strip()
                    if not nm or nm[0] == "H":          # heavy atoms only
                        continue
                    x, y, z = (float(v) for v in a["coords"])
                    n += 1
                    fh.write(PDB_ATOM.format(
                        serial=n, name=fmt_atom_name(nm), alt=" ",
                        resname=str(res["name"]).strip()[:3], chain=cname,
                        resseq=int(res["res_idx"]) + 1, icode=" ",
                        x=x, y=y, z=z, occ=1.0, bfac=0.0, elem=nm[0]))
            fh.write("TER\n")
        fh.write("END\n")
    return n


def write_sdf(sid, st, path):
    atoms, chains = st["atoms"], st["chains"]
    lig = [c for c in chains if int(c["mol_type"]) != 0]
    if len(lig) != 1:
        raise ValueError(f"{sid}: expected exactly 1 ligand chain, got {len(lig)}")
    i0, na = int(lig[0]["atom_idx"]), int(lig[0]["atom_num"])
    xyz = atoms["coords"][i0:i0 + na]

    mol = Chem.Mol(pickle.load(open(BASE / "mols" / f"{sid}.pkl", "rb"))["LIG1"])
    if mol.GetNumAtoms() != na:
        raise ValueError(f"{sid}: mol has {mol.GetNumAtoms()} atoms, npz ligand has {na}")

    conf = mol.GetConformer()
    for i in range(na):
        conf.SetAtomPosition(i, Point3D(*(float(v) for v in xyz[i])))
    mol.SetProp("_Name", sid)

    try:
        Chem.SanitizeMol(mol)
    except Exception:                                   # stored mols are unsanitised
        Chem.GetSymmSSSR(mol)
    w = Chem.SDWriter(str(path)); w.write(mol); w.close()
    return na


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split_file")
    ap.add_argument("out_dir")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ids = [l.strip() for l in open(args.split_file) if l.strip()]
    if args.limit:
        ids = ids[:args.limit]
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    ok, failed = 0, []
    for k, sid in enumerate(ids, 1):
        try:
            st = np.load(BASE / "structures" / f"pre_affinity_{sid}.npz", allow_pickle=True)
            npro = write_pdb(sid, st, out / f"{sid}.pdb")
            nlig = write_sdf(sid, st, out / f"{sid}.sdf")
            if npro < 10 or nlig < 5:                   # GEMS skips ligands < 5 heavy atoms
                raise ValueError(f"too small: {npro} protein / {nlig} ligand atoms")
            ok += 1
        except Exception as e:
            failed.append((sid, str(e)))
            for suf in (".pdb", ".sdf"):
                (out / f"{sid}{suf}").unlink(missing_ok=True)
        if k % 200 == 0:
            print(f"  {k}/{len(ids)}  ok={ok} failed={len(failed)}", flush=True)

    print(f"\nwrote {ok}/{len(ids)} complexes to {out}")
    if failed:
        print(f"FAILED {len(failed)}:")
        for sid, e in failed[:15]:
            print(f"   {sid}: {e}")
    return 1 if ok == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
