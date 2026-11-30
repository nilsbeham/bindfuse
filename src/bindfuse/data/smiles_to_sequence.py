#!/usr/bin/env python3
"""SMILES -> residue-sequence reconstruction, PROTOTYPE for feasibility assessment.

This is deliberately not a production tool. Its job is to answer "can this be done at a
confidence this project should trust", and in particular to expose where it CANNOT tell
that it is wrong.

Approach
  1. Enumerate candidate backbone units  N-CA-C(=O)  via SMARTS.
  2. Prune units whose "N" is really a side-chain amide N (Asn/Gln/Arg) -- these create
     spurious units and are the first source of segmentation ambiguity.
  3. Build a residue graph: unit_i -> unit_j when unit_i's carbonyl C is bonded to
     unit_j's backbone N.
  4. Classify topology from that graph (linear / head-to-tail macrocycle / branched /
     multi-fragment) and read residues off in N->C order.
  5. Identify each residue by side-chain fragment against the 20 standard residues plus
     this project's existing NCAA registry (ncaa_cache.json, 96 RCSB CCD entries),
     extracted with the SAME routine used in peptide_ncaa_flag.py.
  6. Emit an explicit ambiguity/confidence record alongside the sequence.

Everything the caller needs to distinguish "confident" from "guessed" is in the returned
`flags`; nothing is silently resolved.
"""
import json
import sys
from collections import defaultdict

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/home/nilsbeham/boltz2_project")
from peptide_ncaa_flag import _sidechain_smiles, STANDARD_AA_SMILES  # noqa: E402

BACKBONE = Chem.MolFromSmarts("[NX3][CX4][CX3](=[OX1])")
NCAA_CACHE = "/home/nilsbeham/boltz2_project/ncaa_cache.json"

# three-letter CCD -> one letter, for the standard residues that appear in the registry
CCD_1 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
         "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
         "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
         "TYR": "Y", "VAL": "V"}


def _build_reference():
    """side-chain SMILES -> (label, is_standard). Standard 20 first so they win ties."""
    ref = {}
    for aa, smi in STANDARD_AA_SMILES.items():
        if aa == "P":
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        for n, ca, c, _o in m.GetSubstructMatches(BACKBONE):
            ref.setdefault(_sidechain_smiles(m, ca, n, c), (aa.split("_")[0], True))
    ncaa = {}
    try:
        with open(NCAA_CACHE) as fh:
            ncaa = json.load(fh)
    except Exception:
        pass
    n_ncaa = 0
    for ccd, rec in ncaa.items():
        smi = rec.get("smiles")
        if not smi:
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        for n, ca, c, _o in m.GetSubstructMatches(BACKBONE):
            sc = _sidechain_smiles(m, ca, n, c)
            if sc not in ref:                      # never override a standard residue
                ref[sc] = (ccd, False)
                n_ncaa += 1
    return ref, n_ncaa


REFERENCE, N_NCAA_REF = _build_reference()


def _sidechain_atoms(mol, ca_idx, n_idx, c_idx):
    """Heavy-atom indices of the side chain hanging off C-alpha (for atom coverage)."""
    ca = mol.GetAtomWithIdx(ca_idx)
    branch = [nb.GetIdx() for nb in ca.GetNeighbors()
              if nb.GetIdx() not in (n_idx, c_idx) and nb.GetAtomicNum() > 1]
    seen, stack = set(), list(branch)
    while stack:
        a = stack.pop()
        if a in seen or a == ca_idx:
            continue
        seen.add(a)
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            if nb.GetIdx() not in seen and nb.GetIdx() != ca_idx and nb.GetAtomicNum() > 1:
                stack.append(nb.GetIdx())
    return seen


def _ca_stereo(mol, ca_idx):
    """'R' / 'S' / None for the C-alpha. Needed because side-chain identity alone cannot
    tell D from L -- both enantiomers share a side chain."""
    a = mol.GetAtomWithIdx(ca_idx)
    tag = a.GetPropsAsDict().get("_CIPCode")
    return tag if tag in ("R", "S") else None


def reconstruct(smiles):
    """-> dict with sequence, topology, per-residue detail and ambiguity flags."""
    out = {"ok": False, "sequence": None, "n_residues": 0, "topology": None,
           "flags": [], "residues": [], "outcome": "failure",
           "n_backbone_units": 0, "n_pruned": 0}
    if not smiles or not isinstance(smiles, str):
        out["flags"].append("no_smiles")
        return out
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        out["flags"].append("unparseable")
        return out
    try:
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    except Exception:
        pass

    units = list(mol.GetSubstructMatches(BACKBONE))
    out["n_backbone_units"] = len(units)
    if not units:
        out["flags"].append("no_backbone")
        return out

    # ---- prune side-chain amide nitrogens masquerading as backbone N -----------------
    # a genuine backbone N is bonded to at most one carbonyl carbon that is NOT its own
    # unit's C; an Asn/Gln side-chain amide N has degree 1 to carbon.
    kept = []
    for n, ca, c, o in units:
        n_at = mol.GetAtomWithIdx(n)
        heavy = [x for x in n_at.GetNeighbors() if x.GetAtomicNum() > 1]
        # terminal amide -NH2 hanging off a carbonyl: not a backbone nitrogen
        if len(heavy) == 1 and heavy[0].GetIdx() != ca:
            continue
        kept.append((n, ca, c, o))
    out["n_pruned"] = len(units) - len(kept)
    if not kept:
        out["flags"].append("all_units_pruned")
        return out

    # a CA claimed by two different units => ambiguous segmentation
    by_ca = defaultdict(list)
    for u in kept:
        by_ca[u[1]].append(u)
    dup_ca = [k for k, v in by_ca.items() if len(v) > 1]
    if dup_ca:
        out["flags"].append(f"ambiguous_segmentation_{len(dup_ca)}_shared_CA")
    units = [v[0] for v in by_ca.values()]

    # ---- residue graph ---------------------------------------------------------------
    n_of = {u[0]: i for i, u in enumerate(units)}
    succ, pred = {}, {}
    multi_succ = multi_pred = 0
    for i, (n, ca, c, o) in enumerate(units):
        for nb in mol.GetAtomWithIdx(c).GetNeighbors():
            j = n_of.get(nb.GetIdx())
            if j is not None and j != i:
                if i in succ:
                    multi_succ += 1
                succ[i] = j
                if j in pred:
                    multi_pred += 1
                pred[j] = i
    if multi_succ or multi_pred:
        out["flags"].append(f"branched_backbone_succ{multi_succ}_pred{multi_pred}")

    # ---- topology --------------------------------------------------------------------
    starts = [i for i in range(len(units)) if i not in pred]
    ends = [i for i in range(len(units)) if i not in succ]
    if len(units) == 1:
        order, topo = [0], "single_residue"
    elif not starts and not ends:
        # every residue has a predecessor and a successor -> head-to-tail macrocycle.
        # There is NO chemically privileged first residue and NO privileged direction.
        topo = "head_to_tail_macrocycle"
        order = [0]
        seen = {0}
        cur = 0
        while succ.get(cur) is not None and succ[cur] not in seen:
            cur = succ[cur]
            order.append(cur)
            seen.add(cur)
        out["flags"].append("cyclic_no_defined_start")
        out["flags"].append("cyclic_direction_unverifiable")
    elif len(starts) == 1 and len(ends) == 1:
        topo = "linear"
        order = []
        cur = starts[0]
        seen = set()
        while cur is not None and cur not in seen:
            order.append(cur)
            seen.add(cur)
            cur = succ.get(cur)
    else:
        topo = f"multi_fragment_{len(starts)}starts_{len(ends)}ends"
        out["flags"].append("multiple_chain_fragments")
        order = []
        seen = set()
        for s in starts:
            cur = s
            while cur is not None and cur not in seen:
                order.append(cur)
                seen.add(cur)
                cur = succ.get(cur)
    out["topology"] = topo

    if len(order) < len(units):
        out["flags"].append(f"unwalked_residues_{len(units)-len(order)}")

    # ---- residue identity -------------------------------------------------------------
    letters, res = [], []
    n_unknown = 0
    covered = set()
    for i in order:
        n, ca, c, o = units[i]
        ri = mol.GetRingInfo()
        is_pro = any(n in r and ca in r and len(r) == 5 for r in ri.AtomRings())
        covered.update((n, ca, c, o))
        covered.update(_sidechain_atoms(mol, ca, n, c))
        if is_pro:
            lab, std = "P", True
            sc = "<proline_ring>"
        else:
            sc = _sidechain_smiles(mol, ca, n, c)
            lab, std = REFERENCE.get(sc, (None, False))
        stereo = _ca_stereo(mol, ca)
        if lab is None:
            letters.append("X")
            n_unknown += 1
        elif std:
            letters.append(lab)
        else:
            letters.append(CCD_1.get(lab, "X"))
        res.append({"idx": i, "label": lab, "standard": std, "sidechain": sc,
                    "ca_stereo": stereo})
    out["residues"] = res
    out["sequence"] = "".join(letters)
    out["n_residues"] = len(order)
    out["n_unknown"] = n_unknown
    if n_unknown:
        out["flags"].append(f"unidentified_residues_{n_unknown}")
    if any(r["ca_stereo"] is None and r["label"] != "G" for r in res):
        out["flags"].append("missing_CA_stereo")

    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    out["n_heavy"] = len(heavy)
    out["atom_coverage"] = (len(covered & set(heavy)) / len(heavy)) if heavy else 0.0
    if out["atom_coverage"] < 0.85:
        out["flags"].append(f"low_atom_coverage_{out['atom_coverage']:.2f}")

    out["ok"] = True
    if n_unknown == 0 and topo == "linear" and not any(
            f.startswith(("ambiguous", "branched", "multiple", "unwalked")) for f in out["flags"]):
        out["outcome"] = "full_success"
    elif n_unknown == 0 and topo == "head_to_tail_macrocycle" and not any(
            f.startswith(("ambiguous", "branched", "multiple", "unwalked")) for f in out["flags"]):
        out["outcome"] = "full_residues_ambiguous_register"
    elif len(order) >= 2:
        out["outcome"] = "partial_success"
    else:
        out["outcome"] = "failure"
    return out


if __name__ == "__main__":
    print(f"reference side chains: {len(REFERENCE)} "
          f"({N_NCAA_REF} contributed by the NCAA registry)")
    for name, smi in [
        ("FLA linear", "N[C@@H](Cc1ccccc1)C(=O)N[C@@H](CC(C)C)C(=O)N[C@@H](C)C(=O)O"),
        ("cyclic (c-AAAAA)", "O=C1N[C@@H](C)C(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)N[C@@H](C)C(=O)N[C@@H]1C"),
        ("with Asn (amide trap)", "N[C@@H](CC(N)=O)C(=O)N[C@@H](C)C(=O)O"),
    ]:
        r = reconstruct(smi)
        print(f"\n{name}: {r['outcome']} seq={r['sequence']} topo={r['topology']} "
              f"flags={r['flags']}")
