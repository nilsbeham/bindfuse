#!/usr/bin/env python3
"""Rewrite pre_affinity_<id>.npz coordinates with the Stage-1 (Pose B) pose.

Design (verified against boltz source before writing this):

  * The affinity head consumes coordinates ONLY as a distogram added to z
    (model/modules/affinity.py:95-110: x_pred -> cdist -> dist_bin_pairwise_embed).
    So the global frame is irrelevant, but receptor and ligand MUST share one -
    the two folds sit ~35 A apart, so the whole complex is transplanted together,
    never just the peptide.
  * Tokenization stays Pose A's (peptide as mol_type 3 NONPOLYMER) because the
    precomputed z the fine-tune loads is indexed by those tokens. Only the
    coordinate arrays change; atoms/bonds/residues/chains are untouched.
  * mols/<id>.pkl is NOT touched. It carries an independent ETKDG reference
    conformer that feeds ref_pos/s_inputs; overwriting it with the bound pose
    inflates predicted affinity (~2.5 kcal/mol - see affinity_stage1_driver.py
    reference_conformer_mol).

Atom correspondence:
  receptor  1:1 by order, asserted name-for-name (measured 3115/3115) - no mapping.
  ligand    graph match against the SAME CCD templates boltz used to parse the CIF,
            with bond orders and aromaticity flattened. Bond orders are irrelevant
            for moving coordinates and are precisely what disagrees between a
            CCD-assembled peptide and a SMILES-derived ligand. Reassembling the
            peptide via smiles_gen instead scores 7/40; this scores 40/40.

Unassigned ligand atoms (usually the C-terminal OXT, which the Stage-1 CIF does
not carry) are placed from their bonded neighbours and the result is bond-length
checked. Rows failing the geometry gate are skipped and listed, never shipped.
"""
from __future__ import annotations
import argparse, pickle, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, AllChem, rdFMCS  # noqa: F401
RDLogger.DisableLog("rdApp.*")
from boltz.data.parse.mmcif import parse_mmcif
from boltz.data.mol import load_molecules

MOLDIR = "/home/nilsbeham/.boltz/mols"


def flatten(m):
    """Element + connectivity only."""
    y = Chem.RWMol(m)
    for b in y.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE); b.SetIsAromatic(False)
    for a in y.GetAtoms():
        a.SetIsAromatic(False); a.SetNoImplicit(True); a.SetFormalCharge(0)
    return y.GetMol()


def peptide_graph(bs, pep):
    """RWMol for chain `pep`, built from CCD templates + inter-residue C->N bonds.
    Returns (mol, coords) with coords[i] the CIF coordinate of graph atom i."""
    r0, rn = int(pep["res_idx"]), int(pep["res_num"])
    res = bs.residues[r0:r0 + rn]
    tmpl = load_molecules(MOLDIR, sorted({str(r["name"]) for r in res}))
    rw = Chem.RWMol(); coords = []; prev_C = None
    for r in res:
        nm = str(r["name"]); t = tmpl[nm]
        tname = {a.GetProp("name"): a for a in t.GetAtoms() if a.HasProp("name")}
        rs, rna = int(r["atom_idx"]), int(r["atom_num"])
        local = {}
        for at in bs.atoms[rs:rs + rna]:
            an = str(at["name"]); ta = tname.get(an)
            if ta is None:
                return None, None
            local[an] = rw.AddAtom(Chem.Atom(ta.GetAtomicNum()))
            coords.append(np.asarray(at["coords"], dtype=np.float32))
        for b in t.GetBonds():
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.HasProp("name") and a2.HasProp("name"):
                n1, n2 = a1.GetProp("name"), a2.GetProp("name")
                if n1 in local and n2 in local:
                    rw.AddBond(local[n1], local[n2], b.GetBondType())
        if prev_C is not None and "N" in local:
            rw.AddBond(prev_C, local["N"], Chem.BondType.SINGLE)
        if "C" in local:
            prev_C = local["C"]
    return rw.GetMol(), np.stack(coords)


def ligand_map(lig, pep_mol):
    """m[i] = peptide graph atom for ligand atom i (None if unassigned)."""
    fl, fp = flatten(lig), flatten(pep_mol)
    m = fp.GetSubstructMatch(fl, useChirality=False)
    if len(m) == lig.GetNumAtoms():
        return list(m), "direct"
    r = fl.GetSubstructMatch(fp, useChirality=False)
    if len(r) == pep_mol.GetNumAtoms():
        out = [None] * lig.GetNumAtoms()
        for pep_i, lig_i in enumerate(r):
            out[lig_i] = pep_i
        return out, "reverse"
    try:                                            # best-effort partial
        res = rdFMCS.FindMCS([fl, fp], timeout=20, matchValences=False,
                             ringMatchesRingOnly=False, completeRingsOnly=False)
        if res and res.numAtoms >= 0.7 * lig.GetNumAtoms():
            q = Chem.MolFromSmarts(res.smartsString)
            ml, mp = fl.GetSubstructMatch(q), fp.GetSubstructMatch(q)
            if ml and mp and len(ml) == len(mp):
                out = [None] * lig.GetNumAtoms()
                for a, b in zip(ml, mp):
                    out[a] = b
                return out, "mcs"
    except Exception:
        pass
    return None, "none"


def place_missing(lig, xyz, missing):
    """Position unassigned ligand atoms (usually the C-terminal OXT the Stage-1
    CIF omits) from their bonded neighbours.

    The direction is chosen by scoring candidates on a Fibonacci sphere and
    keeping the one that maximises clearance from every already-placed atom.
    A fixed heuristic direction collides ~6% of the time, which was by far the
    largest single cause of rejected rows.
    """
    k = 64
    i_ = np.arange(k) + 0.5
    phi = np.arccos(1 - 2 * i_ / k)
    theta = np.pi * (1 + 5 ** 0.5) * i_
    sphere = np.stack([np.cos(theta) * np.sin(phi),
                       np.sin(theta) * np.sin(phi),
                       np.cos(phi)], axis=1).astype(np.float32)
    for _ in range(4):
        if not missing:
            break
        progressed = []
        for i in list(missing):
            nb = [n.GetIdx() for n in lig.GetAtomWithIdx(i).GetNeighbors()
                  if n.GetIdx() not in missing]
            if not nb:
                continue
            base = xyz[nb[0]]
            known = [t for t in range(len(xyz)) if t not in missing and t != i]
            cands = base + 1.30 * sphere
            if known:
                ref = xyz[known]
                clearance = np.linalg.norm(cands[:, None, :] - ref[None, :, :], axis=2).min(axis=1)
                # prefer pointing away from the neighbour's other substituents
                far = [n.GetIdx() for n in lig.GetAtomWithIdx(nb[0]).GetNeighbors()
                       if n.GetIdx() != i and n.GetIdx() not in missing]
                if far:
                    away = base - xyz[far].mean(axis=0)
                    nrm = np.linalg.norm(away)
                    if nrm > 1e-6:
                        clearance = clearance + 0.5 * (cands - base) @ (away / nrm)
                xyz[i] = cands[int(np.argmax(clearance))]
            else:
                xyz[i] = cands[0]
            missing.discard(i)      # visible to the next atom in THIS pass;
            progressed.append(i)    # otherwise two atoms sharing a neighbour
        if not progressed:          # both pick the same direction and coincide
            break
    return missing


def transplant(rid, src_dir, cif_dir, out_dir, mols_dir):
    a = dict(np.load(src_dir / f"pre_affinity_{rid}.npz", allow_pickle=True))
    chains, atoms = a["chains"], a["atoms"].copy()
    lch = [c for c in chains if c["mol_type"] == 3]
    if not lch:
        return "no ligand chain", None
    ls, ln = int(lch[0]["atom_idx"]), int(lch[0]["atom_num"])

    cif = cif_dir / rid / f"{rid}.cif"
    if not cif.exists():
        return "no PoseB cif", None
    bs = parse_mmcif(str(cif), moldir=MOLDIR, use_assembly=False,
                     compute_interfaces=False).data
    poly = [c for c in bs.chains if int(c["mol_type"]) == 0]
    if len(poly) < 2:
        return "PoseB has no separate peptide chain", None
    pep = min(poly, key=lambda c: int(c["atom_num"]))
    rec = max(poly, key=lambda c: int(c["atom_num"]))

    # ---- receptor: strict 1:1 by order -------------------------------------
    rs, rn_ = int(rec["atom_idx"]), int(rec["atom_num"])
    a_rec = atoms[0:ls]
    if len(a_rec) != rn_:
        return f"receptor atom count {len(a_rec)} vs {rn_}", None
    b_rec = bs.atoms[rs:rs + rn_]
    if any(str(x["name"]) != str(y["name"]) for x, y in zip(a_rec, b_rec)):
        return "receptor atom names differ", None

    # ---- ligand: graph match ------------------------------------------------
    pep_mol, pep_xyz = peptide_graph(bs, pep)
    if pep_mol is None:
        return "peptide graph build failed", None
    lig = pickle.load(open(mols_dir / f"{rid}.pkl", "rb")).get("LIG1")
    if lig is None or lig.GetNumAtoms() != ln:
        return "LIG1 missing or atom-count mismatch", None
    m, how = ligand_map(lig, pep_mol)
    if m is None:
        return "no ligand map", None

    new = np.stack([np.asarray(x["coords"], np.float32) for x in atoms])
    new[0:ls] = np.stack([np.asarray(y["coords"], np.float32) for y in b_rec])
    lig_xyz = np.zeros((ln, 3), np.float32)
    missing = set()
    for i in range(ln):
        if m[i] is None:
            missing.add(i)
        else:
            lig_xyz[i] = pep_xyz[m[i]]
    n_missing = len(missing)
    if n_missing > 0.15 * ln:
        return f"too many unassigned ligand atoms ({n_missing}/{ln})", None
    still = place_missing(lig, lig_xyz, set(missing))
    if still:
        return f"could not place {len(still)} ligand atoms", None
    new[ls:ls + ln] = lig_xyz

    # ---- geometry gate ------------------------------------------------------
    if not np.isfinite(new).all():
        return "non-finite coordinates", None
    d = np.linalg.norm(new[0:ls][:, None, :] - lig_xyz[None, :, :], axis=2)
    dmin = float(d.min())
    if dmin < 1.0:
        return f"ligand clashes with receptor (min {dmin:.2f} A)", None
    if dmin > 10.0:
        return f"ligand detached from receptor (min {dmin:.2f} A)", None
    # Bond-length gate. Its job is to catch a SCRAMBLED MAP, not to reject real
    # geometry: a wrong map randomises every bond, so the MEDIAN is the signal.
    # Individual long bonds are expected and real - Pose B leaves 44 macrocycles
    # fully open and 104 near-closed, so a ring-closure bond genuinely spans
    # 2-4 A in those structures. Rejecting those would throw away exactly the
    # cyclic peptides this dataset is about.
    bl = [float(np.linalg.norm(lig_xyz[b.GetBeginAtomIdx()] - lig_xyz[b.GetEndAtomIdx()]))
          for b in lig.GetBonds()]
    if bl:
        med = float(np.median(bl))
        if not (1.2 <= med <= 1.7):
            return f"scrambled map: median bond {med:.2f} A", None
        frac_long = sum(1 for x in bl if x > 2.5) / len(bl)
        if frac_long > 0.05:
            return f"scrambled map: {frac_long:.0%} of bonds > 2.5 A", None
        # 0.5 A, not 0.9. The median check above already catches a scrambled map,
        # so this only needs to reject genuinely broken geometry. Pose B leaves a
        # tail of structures with mildly compressed bonds (0.5-0.9 A); those are
        # real predicted poses and the head only ever sees a distogram, so
        # discarding ~190 of them bought nothing.
        worst = min(range(len(bl)), key=lambda k: bl[k])
        if bl[worst] < 0.5:
            b = lig.GetBondWithIdx(worst)
            synth = {i for i in range(ln) if m[i] is None}
            if b.GetBeginAtomIdx() in synth or b.GetEndAtomIdx() in synth:
                # OUR placement bug -- still reject.
                return f"atom placement collision (min bond {bl[worst]:.2f} A)", None
            # RELAXED (run_003): the original rejected these 16 rows outright.
            # The affinity head bins pair distances with linspace(2, 22, 63), so
            # bin 0 is every distance <= 2 A and a 0.4 A bond is indistinguishable
            # from a 1.5 A one. Measured: repairing every such bond moved val MAE
            # by 0.0017 over 40 rows (tools/test_shortbond_ab.py). The median-bond
            # and frac-long checks above still catch a genuinely scrambled map.
        n_open = sum(1 for x in bl if x > 2.5)

    atoms["coords"] = new
    a["atoms"] = atoms
    a["coords"] = np.array([(tuple(c),) for c in new], dtype=a["coords"].dtype)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"pre_affinity_{rid}.npz", **a)
    return None, dict(how=how, missing=n_missing, dmin=round(dmin, 2),
                  open_bonds=int(sum(1 for x in bl if x > 2.5)) if bl else 0,
                  tight=int(sum(1 for x in bl if x < 0.9)) if bl else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--cif", required=True)
    ap.add_argument("--mols", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    g = ap.parse_args()
    src, out = Path(g.src), Path(g.out)
    ids = sorted(p.name[len("pre_affinity_"):-4] for p in src.glob("pre_affinity_*.npz"))
    if g.limit: ids = ids[:g.limit]
    if g.nshards > 1: ids = [x for i, x in enumerate(ids) if i % g.nshards == g.shard]
    ok = 0; fails = {}; hows = {}; miss = 0; dmins = []; opens = 0; tights = 0
    for rid in ids:
        try: err, info = transplant(rid, src, Path(g.cif), out, Path(g.mols))
        except Exception as e: err, info = f"{type(e).__name__}: {str(e)[:50]}", None
        if err: fails[err.split("(")[0].strip()] = fails.get(err.split("(")[0].strip(), 0) + 1
        else:
            ok += 1; hows[info["how"]] = hows.get(info["how"], 0) + 1
            miss += info["missing"]; dmins.append(info["dmin"])
            opens += 1 if info.get('open_bonds') else 0
            tights += 1 if info.get('tight') else 0
    print(f"transplanted {ok}/{len(ids)}   synthesized atoms: {miss}   rows with an open ring bond: {opens}   rows with a compressed bond: {tights}")
    if hows: print("  map route:", hows)
    if dmins:
        dm = sorted(dmins)
        print(f"  ligand-receptor min dist: median {dm[len(dm)//2]:.2f} A  "
              f"range {dm[0]:.2f}-{dm[-1]:.2f} A")
    for k, v in sorted(fails.items(), key=lambda x: -x[1])[:8]:
        print(f"  SKIP {v:4}  {k}")


if __name__ == "__main__":
    raise SystemExit(main())
