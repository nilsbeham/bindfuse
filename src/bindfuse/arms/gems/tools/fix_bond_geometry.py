#!/usr/bin/env python3
"""Repair physically impossible ligand bond geometry, preserving the bound pose.

WHY. Boltz does not enforce intra-chain bond constraints, so disulfides and
macrocycle amides never close: 914 bonds across 760 of our 4,885 complexes fall
outside 0.9-2.2 A (range 0.188-7.13 A), 62% of them ring closures. Upstream
deliberately had no bond-length gate because Boltz bins every distance <=2 A
into one bin. GEMS does NOT bin -- graph_construction writes the raw length into
edge_attr[3:7] as a continuous feature -- so the pathology is fed straight to the
model, and it is 3.7x more common in train (22.7%) than in test (6.2%).

HOW. Restrained MMFF94 minimisation: harmonic position restraints hold every
atom near its predicted coordinate while the force field repairs local geometry.
Tiers are tried from least to most perturbing; the first candidate that is
fully acceptable wins:
    0.15 A/fc 100 -> 0.3/50 -> 0.5/10 -> 1.0/5
ACCEPTANCE requires ALL THREE:
    (a) no bond outside 0.9-2.2 A
    (b) no protein clash that the original did not already have
    (c) STEREOCHEMISTRY UNCHANGED
(c) is not optional: minimisation moved atoms enough to invert 442 chiral
centres in a first pass, and for peptides an inverted centre is a D<->L swap,
i.e. a different molecule. Stereo is re-perceived from 3D exactly as a
downstream reader would (AssignStereochemistryFrom3D) and compared tag by tag.
Anything with no acceptable tier is EXCLUDED and listed, not shipped.

The protein is not in the force field, so every candidate is scored against the
real protein coordinates and rejected if it creates a clash it did not have.
Atom order, bonding and stereo are untouched -- only coordinates move.
"""
import argparse, shutil, sys
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')

LO, HI, CLASH = 0.9, 2.2, 1.8

# (freeze_radius, maxDispl, forceConstant). freeze_radius=None means every atom
# is position-restrained; an integer r hard-FREEZES every atom more than r bonds
# from a broken bond, so distant stereocentres physically cannot move. Ordered
# least- to most-perturbing; the first fully acceptable candidate wins.
TIERS = [(1, 0.5, 10.0), (2, 0.5, 10.0), (4, 0.5, 10.0),
         (None, 0.15, 100.0), (None, 0.3, 50.0), (None, 0.5, 10.0)]


def stereo_tags(mol):
    """Chirality as a downstream reader would perceive it from the 3D coords."""
    m = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(m)
    return ([a.GetChiralTag() for a in m.GetAtoms()],
            [b.GetStereo() for b in m.GetBonds()])


def bad_bonds(mol):
    c = mol.GetConformer().GetPositions()
    return [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(),
             float(np.linalg.norm(c[b.GetBeginAtomIdx()] - c[b.GetEndAtomIdx()])))
            for b in mol.GetBonds()
            if not LO <= np.linalg.norm(c[b.GetBeginAtomIdx()] - c[b.GetEndAtomIdx()]) <= HI]


def protein_coords(pdb):
    return np.array([(float(l[30:38]), float(l[38:46]), float(l[46:54]))
                     for l in open(pdb) if l.startswith(("ATOM", "HETATM"))])


def _shell(mol, seeds, r):
    cur, seen = set(seeds), set(seeds)
    for _ in range(r):
        nxt = {nb.GetIdx() for i in cur for nb in mol.GetAtomWithIdx(i).GetNeighbors()} - seen
        seen |= nxt
        cur = nxt
    return seen


def minimise(path, freeze_radius, maxDispl, fc):
    m = Chem.MolFromMolFile(str(path), sanitize=True, removeHs=False)
    if m is None:
        return None
    mp = AllChem.MMFFGetMoleculeProperties(m)
    ff = AllChem.MMFFGetMoleculeForceField(m, mp) if mp else AllChem.UFFGetMoleculeForceField(m)
    if ff is None:
        return None
    addc = ff.MMFFAddPositionConstraint if mp else ff.UFFAddPositionConstraint
    if freeze_radius is None:
        for i in range(m.GetNumAtoms()):
            addc(i, maxDispl, fc)
    else:
        mobile = _shell(m, {i for b in bad_bonds(m) for i in b[:2]}, freeze_radius)
        for i in range(m.GetNumAtoms()):
            addc(i, maxDispl, fc) if i in mobile else ff.AddFixedPoint(i)
    ff.Minimize(maxIts=5000)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)

    clean = fixed = excluded = 0
    excl_ids, moves = [], []
    for sdf in sorted(src.glob("*.sdf")):
        sid = sdf.stem
        pdb = sdf.with_suffix(".pdb")
        m0 = Chem.MolFromMolFile(str(sdf), sanitize=True, removeHs=False)
        if m0 is None:
            excl_ids.append((sid, "unparseable")); excluded += 1; continue
        if not bad_bonds(m0):
            shutil.copy(sdf, dst / sdf.name); shutil.copy(pdb, dst / pdb.name)
            clean += 1; continue

        P = protein_coords(pdb)
        c0 = m0.GetConformer().GetPositions().copy()
        mn0 = float(np.linalg.norm(P[:, None] - c0[None], axis=-1).min())
        st0 = stereo_tags(m0)
        best, why = None, "no tier converged"
        for fr, md, fc in TIERS:
            m = minimise(sdf, fr, md, fc)
            if m is None:
                continue
            c = m.GetConformer().GetPositions()
            mn = float(np.linalg.norm(P[:, None] - c[None], axis=-1).min())
            nb = len(bad_bonds(m))
            made_clash = mn < CLASH and mn < mn0 - 0.1
            stereo_ok = stereo_tags(m) == st0
            if nb:
                why = "bonds still bad at every tier"; continue
            if not stereo_ok:
                why = "stereochemistry inverted at every tier"; continue
            if made_clash:
                why = "creates a protein clash at every tier"; continue
            best = (m, c, mn); break
        if best is None:
            excl_ids.append((sid, why)); excluded += 1; continue
        m, c, mn = best
        m.SetProp("_Name", sid)
        w = Chem.SDWriter(str(dst / sdf.name)); w.write(m); w.close()
        shutil.copy(pdb, dst / pdb.name)
        moves.append(float(np.sqrt(((c - c0) ** 2).sum(1).mean())))
        fixed += 1

    print(f"{src.name}: unchanged {clean} | repaired {fixed} | EXCLUDED {excluded}")
    if moves:
        mv = np.array(moves)
        print(f"   pose RMSD of repaired: median {np.median(mv):.3f} A, 95th {np.percentile(mv,95):.3f}, max {mv.max():.3f}")
    if excl_ids:
        print(f"   excluded ids: {excl_ids[:10]}")
        (dst / "EXCLUDED.txt").write_text("\n".join(f"{i}\t{r}" for i, r in excl_ids) + "\n")
    return excluded


if __name__ == "__main__":
    sys.exit(0 if main() >= 0 else 1)
