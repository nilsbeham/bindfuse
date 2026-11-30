#!/usr/bin/env python3
"""NCAA (non-canonical amino acid) flagging -- shared by the ChEMBL and BindingDB cleaners.

FLAG, NEVER EXCLUDE. Per the fusion architecture: the structural branches consume SMILES
and handle non-canonical residues fine; only the sequence-based PLM branch cannot, because
standard protein-language-model tokenizers have no token for them. This column exists to
gate PLM-branch dataset construction later -- it is not a quality filter and rows carrying
it stay in the cleaned files.

Two evidence paths, because the two databases carry different representations:

  "sequence" -- a one-letter sequence exists (ChEMBL HELM / biotherapeutic sequence).
                Reuses this project's existing convention verbatim:
                peptide_chain_select.ALPHABET = "ACDEFGHIKLMNPQRSTVWYX" and
                normalise_sequence(), which maps anything outside the 20 standard
                residues to 'X'. Any 'X' == a non-canonical residue.

  "structure" -- no sequence representation (all of BindingDB, and the structurally
                selected ChEMBL molecules that carry no HELM). Falls back to RDKit on the
                backbone: N-substituted backbone nitrogen (N-methylation), quaternary
                C-alpha (Aib and friends), or a C-alpha side chain that does not match any
                of the 20 standard side chains.

`ncaa_flag` values: canonical | contains_ncaa | unknown
`plm_usable`: True only for canonical AND a sequence actually present -- the PLM branch
needs a tokenizable sequence, so "structurally canonical but no sequence" is not usable
there even though it is perfectly usable structurally.
"""
import re

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

# --- project convention, copied from peptide_chain_select.py (ALPHABET / normalise_sequence)
ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"


def normalise_sequence(seq: str) -> str:
    """Uppercase, drop non-letters, map anything outside the 20 + X to X."""
    seq = re.sub(r"[^A-Za-z]", "", seq or "").upper()
    return "".join(c if c in ALPHABET else "X" for c in seq)


# --- structural fallback -------------------------------------------------------------
BACKBONE = Chem.MolFromSmarts("[NX3][CX4][CX3](=[OX1])")

# The 20 standard residues as free amino acids. The canonical side-chain fragment set is
# derived from these with the SAME extraction routine used on the query molecule, so the
# two sides can never disagree on how RDKit chooses to write a fragment.
STANDARD_AA_SMILES = {
    "G": "NCC(=O)O",
    "A": "C[C@@H](N)C(=O)O",
    "V": "CC(C)[C@@H](N)C(=O)O",
    "L": "CC(C)C[C@@H](N)C(=O)O",
    "I": "CC[C@H](C)[C@@H](N)C(=O)O",
    "P": "OC(=O)[C@@H]1CCCN1",
    "F": "N[C@@H](Cc1ccccc1)C(=O)O",
    "W": "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O",
    "M": "CSCC[C@H](N)C(=O)O",
    "S": "OC[C@H](N)C(=O)O",
    "T": "C[C@@H](O)[C@H](N)C(=O)O",
    "C": "SC[C@H](N)C(=O)O",
    "Y": "N[C@@H](Cc1ccc(O)cc1)C(=O)O",
    "N": "NC(=O)C[C@H](N)C(=O)O",
    "Q": "NC(=O)CC[C@H](N)C(=O)O",
    "D": "OC(=O)C[C@H](N)C(=O)O",
    "E": "OC(=O)CC[C@H](N)C(=O)O",
    "K": "NCCCC[C@H](N)C(=O)O",
    "R": "NC(=N)NCCC[C@H](N)C(=O)O",
    "H": "N[C@@H](Cc1c[nH]cn1)C(=O)O",
    # histidine's two imidazole tautomers canonicalise to different SMILES and both occur
    # in deposited structures; without the second, every tele-tautomer His reads as NCAA
    "H_tau": "N[C@@H](Cc1cnc[nH]1)C(=O)O",
}
STANDARD_SIDECHAINS = {""}          # Gly contributes the empty side chain
_SIDECHAIN_TO_AA = {"": "G"}


def _sidechain_smiles(mol, ca_idx, n_idx, c_idx):
    """Canonical SMILES of the side chain hanging off C-alpha (empty string for Gly)."""
    ca = mol.GetAtomWithIdx(ca_idx)
    branch = [nb.GetIdx() for nb in ca.GetNeighbors()
              if nb.GetIdx() not in (n_idx, c_idx) and nb.GetAtomicNum() > 1]
    if not branch:
        return ""
    seen, stack = set(), [branch[0]]
    while stack:
        a = stack.pop()
        if a in seen or a == ca_idx:
            continue
        seen.add(a)
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            if nb.GetIdx() not in seen and nb.GetIdx() != ca_idx and nb.GetAtomicNum() > 1:
                stack.append(nb.GetIdx())
    if not seen:
        return ""
    try:
        # isomericSmiles=False drops stereo (D-/L- is a separate question from "is this
        # residue one of the 20"); no regex post-processing -- it corrupts aromatic [nH].
        return Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(seen),
                                        canonical=True, isomericSmiles=False)
    except Exception:
        return "?"


def _build_standard_sidechains():
    """Populate STANDARD_SIDECHAINS from the 20 reference amino acids using the same
    fragment extraction applied to query molecules."""
    for aa, smi in STANDARD_AA_SMILES.items():
        if aa == "P":                      # proline is handled by the ring test, not here
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        for n_idx, ca_idx, c_idx, _o in m.GetSubstructMatches(BACKBONE):
            sc = _sidechain_smiles(m, ca_idx, n_idx, c_idx)
            STANDARD_SIDECHAINS.add(sc)
            _SIDECHAIN_TO_AA.setdefault(sc, aa)


def ncaa_from_structure(smiles):
    """-> (flag, n_ncaa_sites, reason). flag in {canonical, contains_ncaa, unknown}."""
    if not smiles or not isinstance(smiles, str):
        return "unknown", 0, "no_smiles"
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return "unknown", 0, "unparseable"
    matches = m.GetSubstructMatches(BACKBONE)
    if not matches:
        return "unknown", 0, "no_backbone"
    n_bad = 0
    reasons = set()
    ri = m.GetRingInfo()
    for n_idx, ca_idx, c_idx, _o in matches:
        n_at = m.GetAtomWithIdx(n_idx)
        ca = m.GetAtomWithIdx(ca_idx)
        # Proline: backbone N and C-alpha share a 5-ring. Canonical, and its side chain
        # closes back onto N so the generic side-chain fragment test cannot recognise it.
        if any(n_idx in r and ca_idx in r and len(r) == 5 for r in ri.AtomRings()):
            continue
        heavy_n = [x for x in n_at.GetNeighbors() if x.GetAtomicNum() > 1]
        # backbone N carrying a third heavy substituent = N-alkylated
        if len(heavy_n) > 2:
            n_bad += 1
            reasons.add("N_substituted")
            continue
        heavy_ca = [x for x in ca.GetNeighbors() if x.GetAtomicNum() > 1]
        if len(heavy_ca) > 3:
            n_bad += 1
            reasons.add("quaternary_CA")
            continue
        sc = _sidechain_smiles(m, ca_idx, n_idx, c_idx)
        if sc not in STANDARD_SIDECHAINS:
            n_bad += 1
            reasons.add("nonstandard_sidechain")
    flag = "contains_ncaa" if n_bad else "canonical"
    return flag, n_bad, ",".join(sorted(reasons)) or "all_standard"


def ncaa_from_sequence(seq):
    """-> (flag, n_X, reason) using the project's X convention."""
    if not seq or not isinstance(seq, str):
        return "unknown", 0, "no_sequence"
    norm = normalise_sequence(seq.replace("/", ""))
    if not norm:
        return "unknown", 0, "no_sequence"
    n_x = norm.count("X")
    return ("contains_ncaa" if n_x else "canonical"), n_x, "helm_X_convention"


def annotate(seq, smiles):
    """Sequence evidence when a sequence exists, structural fallback otherwise."""
    flag, n, reason = ncaa_from_sequence(seq)
    if flag != "unknown":
        return flag, n, "sequence", reason, True
    flag, n, reason = ncaa_from_structure(smiles)
    return flag, n, "structure", reason, False


_build_standard_sidechains()
