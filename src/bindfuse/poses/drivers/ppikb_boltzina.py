#!/usr/bin/env python3
"""
ppikb_boltzina_pipeline.py

Predict binding affinity with boltzina for the PPIKB dataset
(Affinity_Dataset_branch_.xlsx, sheet 'ppi_research') by scoring the EXPERIMENTAL
deposited pose, with NO structure prediction.

This is a PPIKB-input variant of affinity_experimental_driver.py: it feeds the
deposited receptor+peptide coordinates straight into the Boltz-2 affinity head via
boltzina's predict_affinity(skip_run_structure=True).  All the heavy lifting
(structure cleaning, peptide-mol assembly, conformer injection, complex-CIF
writing, affinity scoring) is reused verbatim from that driver.

Two PPIKB-specific differences from the CPSet driver:
  * there is no Stage-2 work_dir to borrow a manifest from, so the manifest record
    is built on the fly with boltz's parse_yaml (receptor sequences + the peptide
    registered as a CCD ligand 'LIG'; MSA empty);
  * the peptide residue tokens + ring bonds come from the deposited structure
    (detect_cyclization + smiles_gen) instead of the modifications CSV, and
    multi-copy crystal asymmetric units are reduced to the one receptor the chosen
    peptide actually contacts.

Per unique PDB id:
  1. Fetch the deposited mmCIF from RCSB; clean it (drop waters/ions/cofactors,
     keep amino-acid residues incl. NCAA HETATM; model 1; no alt-confs/H).
  2. Identify the peptide chain (Cα count) and the contacting receptor chain(s).
  3. Assemble the peptide RDKit mol (smiles_gen tokens + ring bonds) and inject the
     experimental coordinates as its conformer (graph-matched, name-independent).
  4. Write a complex mmCIF: receptor Polymer chains + peptide as one NonPolymer LIG.
  5. parse_mmcif -> pose npz; manifest via parse_yaml (CCD ligand, MSA empty).
  6. predict_affinity(skip_run_structure=True, use_kernels=False) -> affinity json.

Seconds per entry (affinity head only).  Pass --no-kernels on GPUs whose triton
kernels are unsupported (RTX 5090 sm_120; RTX 2080).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import re
import sys
import traceback
from pathlib import Path

import requests
import openpyxl                                                   # before torch stack

sys.setrecursionlimit(10000)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import gemmi                                                      # noqa: E402
from rdkit import Chem                                            # noqa: E402
from rdkit.Chem import AllChem, Descriptors                      # noqa: E402
if not hasattr(AllChem, "Descriptors"):     # boltz schema.py references AllChem.Descriptors
    AllChem.Descriptors = Descriptors

import smiles_gen                                                 # noqa: E402 (injects NCAAs)
import detect_cyclization as dc                                   # noqa: E402
import peptide_chain_select as pcs                                # noqa: E402
import peptide_completion as pcomp                                # noqa: E402
import peptide_caps                                               # noqa: E402
from ...core import msa_align                                                  # noqa: E402

# Reuse the experimental-pose driver wholesale (cleaning, mol assembly, conformer
# injection, complex CIF, boltzina scoring helpers).
import affinity_experimental_driver as ed                        # noqa: E402
from affinity_experimental_driver import (                       # noqa: E402
    identify_chains,
    build_mol,
    _canonical_atom_order,
    _BOND_MIN,
    _BOND_MAX,
    inject_conformer,
    reference_conformer_mol,
    _assign_vanilla_atom_names,
    write_complex_cif,
    order_receptors,
    load_ccd,
    write_empty_constraints,
    assert_parsed_ligand,
    _is_amino_acid_residue,
    LIG_NAME,
)

from boltz.data.parse.yaml import parse_yaml                     # noqa: E402
from boltz.data.types import Manifest                            # noqa: E402
from boltz.main import get_cache_path                            # noqa: E402
from boltzina.data.parse.mmcif import parse_mmcif                # noqa: E402
from boltzina.affinity.predict_affinity import (                 # noqa: E402
    load_boltz2_model,
    predict_affinity,
)
from Boltz2_predictor import boltz_to_delta_g                    # noqa: E402

DEFAULT_XLSX = SCRIPT_DIR / "Affinity_Dataset_branch_.xlsx"
DEFAULT_OUT_DIR = SCRIPT_DIR / "ppikb_boltzina_run"
SHEET_NAME = "ppi_research"
RCSB_CIF_URL = "https://files.rcsb.org/download/{pdb}.cif"

MOL_DIR = Path(get_cache_path()) / "mols"

CSV_COLUMNS = [
    "pdb_id",
    "peptide_length",
    "linear_cyclic",
    "experimental_affinity_raw",
    "experimental_dg",
    "ensemble_dg",
    "ensemble_confidence",
    "model1_dg",
    "model1_confidence",
    "model2_dg",
    "model2_confidence",
    "status",
    "build_method",   # 'assembled' (validated) vs 'from_structure'[+bondorders] (lower-fidelity fallback)
    # ── chain-selection provenance (added 2026-07-29) ────────────────────────
    "peptide_chain",        # auth chain id whose coordinates were actually scored
    "peptide_sequence",     # the reported sequence those coordinates were matched to
    "chain_identity",       # local-alignment identity, normalised by the shorter seq
    "chain_coverage",       # fraction of the reported peptide the crystal models
    "sheet_row_id",         # workbook 'ID' of the row this ΔG came from (traceable)
    "sheet_row_used",       # its index within this PDB's row group
    "n_sheet_rows",         # how many rows the workbook has for this PDB
    "duplicate_measurement",  # several rows report this peptide with different affinities
    # Coverage of the anchor-swap check. 0 on a scored row means the check ran and
    # judged nothing (pose UNVERIFIED against the deposit); blank means the row never
    # reached it. KEPT IN SYNC with the two CPSet drivers.
    "backbone_atoms_checked",
    "match_reason",         # why a non-OK status was assigned
    # ── full-length completion provenance (added 2026-07-29) ─────────────────
    "residues_generated",   # reported residues the crystal did not resolve
    "generated_fraction",   # fraction of the scored ligand's atoms that are generated
    "receptor_contact_a",   # min heavy-atom distance peptide<->receptor (A)
    "generated_receptor_a",  # min distance GENERATED atoms<->receptor (blank if none generated)
    "covalent_link",        # peptide is covalently bonded to the receptor
    "msa_source",           # "real"/"fallback"/"mixed": never leave this unexamined
    "msa_detail",           # per-chain verdict + reason, same wording as CPSet B/C
    "receptor_identity",    # deposited receptor vs the workbook Protein_Sequence
]

CHAIN_SOURCE_CONFLICT = "CHAIN_SOURCE_CONFLICT"
#: A deposited terminal cap that does not model all of its own atoms. Neither
#: attachable (it would build a different functional group) nor droppable (that
#: restores the charged terminus the cap fix exists to prevent).
INCOMPLETE_CAP = "INCOMPLETE_CAP"
#: The cap itself is complete, but the residue it bonds to was GENERATED rather
#: than deposited, so its anchor has no experimental position. Distinct from
#: INCOMPLETE_CAP, which describes a defect in the cap; here the cap is fine and
#: the molecule under it is the invented part.
CAP_ANCHOR_GENERATED = "CAP_ANCHOR_GENERATED"
#: Registry chirality disagrees with the injected coordinates. A data condition
#: (often an NMR model-1 artefact), not a failure: the pose would be the
#: opposite diastereomer from the one ref_pos is embedded for.
STEREO_MISMATCH = "STEREO_MISMATCH"
#: Peptide and selected receptor are not a physically coherent complex (no
#: contact, or interpenetrating). select_receptor_chains has two silent
#: fallbacks that can return a non-contacting chain; this catches them.
NO_RECEPTOR_CONTACT = "NO_RECEPTOR_CONTACT"
#: receptor_identity is RECORDED, not gated. A 0.80 bar would reject 177 entries
#: of which 174 are in genuine contact with the peptide, because the workbook's
#: Protein_Sequence is often the peptide's parent protein (or the peptide) rather
#: than the binding partner. Stratify downstream instead.


#: FAILED_CHEMISTRY and the completion gates: FULL-DATASET census, 1,692/1,692
#: entries, replicated with zero bucket disagreements. Supersedes earlier
#: sample-based figures, which do not match this census.
#:
#: Of 1,692 PDB IDs: 4 have no cleaned CIF, 153 get no reconcile_rows winner,
#: 37 NO_PEPTIDE_MATCH, 81 CHAIN_SOURCE_CONFLICT -> 1,417 reach plan_completion.
#: Of those: 688 COMPLETE, 389 TOO_MUCH_MISSING, 260 COMPLETED (completion
#: attempted), 49 CYCLIC_COMPLETION_DEFERRED, 31 UNIDENTIFIED_RESIDUE.
#:
#: Of the 260 completion attempts, by gate in execution order:
#:    12 build_mol raised | 79 unmatched-atom fraction | 13 realised-generated
#:    fraction (TOO_MUCH_MISSING) | 66 embed failed | 9 bond window
#:    (FAILED_CHEMISTRY) | 81 PASS
#:
#: So FAILED_CHEMISTRY fires 9 times and the realised-fraction gate 13; neither
#: gate is inactive. Moving that gate ahead of EmbedMolecule accounts for
#: 6 of the 13 (1T2V, 4NW2, 5V1D, 6EZI, 7KQ1, 7OD7), which the old ordering
#: mislabelled COMPLETION_FAILED.


class CompletionExcluded(Exception):
    """The peptide could not be represented at its full reported length.

    Carries the `peptide_completion` status verbatim so the CSV records WHY:
    too much missing, an unidentified residue, a deferred cyclic peptide, or a
    completion whose geometry came out implausible. All are data conditions, not
    failures, and none makes the batch exit non-zero.
    """

    def __init__(self, status: str, reason: str):
        super().__init__(reason)
        self.status = status
        self.reason = reason


class ChainSourceConflict(Exception):
    """The two structure sources disagree about which chain is the peptide.

    detect_cyclization selects against RCSB SEQRES; the scoring path selects
    against the modelled residues of the cleaned CIF. On tagged or fusion
    constructs the two can legitimately name different chains, and continuing
    would index ring bonds against a chain other than the one being scored.
    A data condition, not a failure; maps to CHAIN_SOURCE_CONFLICT, so it does
    not make the batch exit non-zero.
    """


class SkipNoSmiles(Exception):
    """Raised to skip an entry we cannot build a chemically trustworthy ligand for.

    Distinct from a generic error: it maps to status NO_SMILES (a deliberate skip),
    not ERROR (a failure).  Used for bi-/multicyclic and stapled peptides whose only
    available construction is the proximity-perceived experimental-atom fallback, a mol
    whose topology (multi-ring closures, or a staple linker with unreliable perceived
    bond orders) we cannot validate against the detected cross-links, so scoring it would
    emit a misleading affinity.
    """


# ─── dataset loading + dedup ─────────────────────────────────────────────────

def load_entries(xlsx_path: Path) -> list[dict]:
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb[SHEET_NAME]
    rows = ws.iter_rows(values_only=True)
    header = [str(h).strip() if h is not None else "" for h in next(rows)]
    entries: list[dict] = []
    for raw in rows:
        if raw is None:
            continue
        row = {h: ("" if v is None else (v.strip() if isinstance(v, str) else v))
               for h, v in zip(header, raw)}
        if any(str(v).strip() for v in row.values()):
            entries.append(row)
    wb.close()
    return entries


def group_by_pdb(entries: list[dict]) -> dict[str, list[dict]]:
    """{PDB id: every workbook row for it}, in sheet order.

    Replaces the old `dedup_by_pdb`, which kept only the FIRST row per PDB and
    so discarded 1,488 of 3,180 rows (46.8%).  445 PDB IDs carry more than one
    row; 210 of those report more than one distinct peptide, and sheet order
    says nothing about which peptide the deposited structure actually holds.
    All rows are kept here so `peptide_chain_select.reconcile_rows` can pick the
    one whose sequence the structure matches.
    """
    groups: dict[str, list[dict]] = {}
    skipped = 0
    for e in entries:
        pdb = str(e.get("PDB_ID", "")).strip().upper()
        if not pdb:
            skipped += 1
            continue
        groups.setdefault(pdb, []).append(e)
    if skipped:
        print(f"WARNING: skipped {skipped} rows with no PDB_ID")
    return groups


# ─── experimental affinity -> ΔG ─────────────────────────────────────────────

# Conversion factor from each concentration unit to MOLAR (M).
_UNIT_TO_M = {
    "pm": 1e-12,  # 1 pM = 1e-12 M
    "nm": 1e-9,   # 1 nM = 1e-9  M
    "um": 1e-6,   # 1 μM = 1e-6  M
    "μm": 1e-6,
    "µm": 1e-6,
    "mm": 1e-3,   # 1 mM = 1e-3  M
    "m":  1.0,    # 1 M  = 1     M
}
_RT_LN10_KCAL = 1.364   # RT·ln(10) at 298 K, kcal/mol  (ΔG = RT·ln(10)·log10 K)

# A dissociation constant (IC50/EC50/Kd/Ki) given as a concentration + unit.
_CONC_RE = re.compile(
    r"(IC50|EC50|Kd|Ki)\s*[=<>~≈]*\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*"
    r"(pM|nM|uM|μM|µM|mM|M)\b", re.IGNORECASE,
)
# A p-value: pKd / pKi / pIC50 / pEC50 / pKa  =  -log10(K_dissoc in molar).
_PK_RE = re.compile(
    r"p(Kd|Ki|IC50|EC50|Ka)\s*[=:]?\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)",
    re.IGNORECASE,
)
# An association constant Ka given as value per concentration, e.g. "1.6E+05 1/M".
_KA_RE = re.compile(
    r"Ka\s*[=:]?\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*1\s*/\s*"
    r"(M|mM|uM|μM|µM|nM|pM)\b",
    re.IGNORECASE,
)


def _dg_from_kd_molar(kd_molar: float) -> str:
    """ΔG (kcal/mol) = RT·ln(Kd) = 1.364·log10(Kd_molar) at 298 K."""
    return repr(_RT_LN10_KCAL * math.log10(kd_molar))


def parse_experimental_affinity(raw: str) -> str:
    """ΔG (kcal/mol) from an Affinity cell, '' if unparseable.

    Handles every form found in Affinity_Dataset_branch_.xlsx, each made explicit
    about units before converting to a molar dissociation constant Kd:

      * IC50/EC50/Kd/Ki + unit (pM/nM/μM/mM/M), a dissociation concentration:
          Kd_molar = value · (unit→M)           # 198 nM -> 198·1e-9 = 1.98e-7 M
      * pKd/pKi/pIC50/pEC50/pKa = -log10(Kd_molar):
          Kd_molar = 10**(-pvalue)              # pKd 6.8 -> 1.58e-7 M
      * Ka + "1/<unit>", an association constant (reciprocal of Kd):
          Ka_per_M = value / (unit→M);  Kd_molar = 1 / Ka_per_M
                                                # 24 1/mM -> 24/1e-3 = 2.4e4 /M -> 4.17e-5 M

    Then ΔG = RT·ln(Kd) = 1.364·log10(Kd_molar) at 298 K.  Negative = favourable,
    matching boltz's convention.  IC50/Ki are treated as Kd-equivalent (standard
    approximation).  The original string stays verbatim in experimental_affinity_raw.
    """
    if not raw:
        return ""
    raw = raw.strip()

    m = _PK_RE.search(raw)                                  # p-scale (log) value
    if m:
        pvalue = float(m.group(2))
        kd_molar = 10.0 ** (-pvalue)
        return _dg_from_kd_molar(kd_molar)

    m = _KA_RE.search(raw)                                  # association constant
    if m:
        ka = float(m.group(1))
        unit_in_M = _UNIT_TO_M.get(m.group(2).lower())
        if unit_in_M is None or ka <= 0:
            return ""
        ka_per_M = ka / unit_in_M                           # value per M
        return _dg_from_kd_molar(1.0 / ka_per_M)

    m = _CONC_RE.search(raw)                                # dissociation conc.
    if m:
        value = float(m.group(2))
        unit_in_M = _UNIT_TO_M.get(m.group(3).lower())
        if unit_in_M is None or value <= 0:
            return ""
        kd_molar = value * unit_in_M
        return _dg_from_kd_molar(kd_molar)

    return ""


# ─── structure: fetch + clean ────────────────────────────────────────────────

def download_cif(pdb_id: str, cif_dir: Path) -> Path | None:
    cif_dir.mkdir(parents=True, exist_ok=True)
    dest = cif_dir / f"{pdb_id}.cif"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    try:
        resp = requests.get(RCSB_CIF_URL.format(pdb=pdb_id), timeout=60)
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"  [{pdb_id}] CIF download failed: {exc}")
        return None
    dest.write_text(resp.text)
    return dest


def clean_structure(src_cif: Path, pdb_id: str, out_path: Path) -> Path:
    """Cleaned model-1 mmCIF: amino-acid residues only (NCAA HETATM kept), no
    waters/ions/cofactors, no alt-confs/H.  Same recipe as the experimental driver.
    """
    st = gemmi.read_structure(str(src_cif))
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    while len(st) > 1:
        del st[len(st) - 1]
    src_model = st[0]

    clean = gemmi.Structure()
    clean.name = pdb_id.upper()
    nm = gemmi.Model("1")
    for chain in src_model:
        nc = gemmi.Chain(chain.name)
        for res in chain:
            # Terminal caps (ACE/NH2) have no CA and so fail the amino-acid keep
            # predicate, which was written to drop waters and metal ions. They are
            # real chemistry that the assay measured (an acetyl turns a charged
            # free amine into a neutral amide at the exact end that sits in the
            # pocket), so they are kept here and attached to the ligand later.
            if _is_amino_acid_residue(res) or pcs.is_cap_residue(res.name):
                nc.add_residue(res)
        if len(nc) > 0:
            nm.add_chain(nc)
    if len(nm) == 0:
        raise ValueError(f"{pdb_id}: no amino-acid chains after cleaning")
    clean.add_model(nm)
    clean.setup_entities()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean.make_mmcif_document().write_file(str(out_path))
    return out_path


def chain_sequences(cif_path: Path) -> dict[str, str]:
    """One-letter sequence per chain (modeled residues), keyed by auth chain id."""
    st = gemmi.read_structure(str(cif_path))
    st.setup_entities()
    seqs: dict[str, str] = {}
    for ch in st[0]:
        poly = ch.get_polymer()
        if len(poly) == 0:
            continue
        # Caps are kept in the cleaned CIF for the ligand's sake, and gemmi puts
        # them in the polymer, so they would otherwise appear as extra UNK tokens
        # in a RECEPTOR sequence handed to the manifest (2R3C / 2R5B / 2R5D each
        # have a cap on a 45-residue receptor chain). The ligand gets its caps
        # from `peptide_caps`, never from here.
        #
        # This also switched from gemmi's whole-polymer one_letter_code to the
        # per-residue lookup, which maps NCAAs/D-residues onto their L-parent
        # letter instead of 'X'. That changes the manifest string for 219 chains
        # over 400 structures (e.g. 1AQC chain A: 9 'X' -> 0, as MSE now reads
        # 'M'). The one-letter rewrite itself is inert: parse_mmcif reads the
        # complex CIF and build_complex_cif's full_sequence, never this string.
        # The cap change is inert for the manifest string ONLY, not for the
        # tokenised receptor. Caps leaking into the receptor POLYMER did change
        # what the model saw (2R5B: 45 -> 47 residues against a manifest of 45,
        # also 2R3C / 2R5D / 3MGN). That leak is filtered in build_complex_cif.
        names = [r.name for r in poly if not pcs.is_cap_residue(r.name)]
        seq = "".join(pcs.residue_one_letter(n) for n in names)
        if seq:
            seqs[ch.name] = seq
    return seqs


def build_complex_cif(clean_cif: Path, receptor_order: list[str], mol,
                      out_path: Path) -> None:
    """Complex mmCIF: receptor POLYMER residues + one NonPolymer LIG.

    Copies only each receptor chain's polymer residues (a deposited chain can keep
    a trailing modified/HETATM residue that survives amino-acid cleaning but which
    gemmi/parse_mmcif treat as a separate NonPolymer chain, which would break the
    'exactly one NonPolymer ligand' invariant).  This also makes the receptor
    residue count match the sequence used to build the manifest record.
    """
    src = gemmi.read_structure(str(clean_cif))
    src.setup_entities()
    src_by_name = {ch.name: ch for ch in src[0]}

    st = gemmi.Structure()
    st.name = "complex"
    nm = gemmi.Model("1")
    for cid in receptor_order:
        poly = src_by_name[cid].get_polymer()
        ch = gemmi.Chain(cid)
        for res in poly:
            # clean_structure now keeps caps for the LIGAND's sake, and gemmi puts
            # them in the polymer, so without this filter a cap on a receptor-sized
            # chain is copied into the receptor and parse_mmcif tokenises it as two
            # extra UNK residues, while the manifest (built from the cap-filtered
            # chain_sequences) still says the original count. Measured on 2R5B:
            # receptor went 45 -> 47 residues against a manifest of 45. Affects
            # 2R3C / 2R5B / 2R5D / 3MGN. Caps belong to the ligand, never here.
            if pcs.is_cap_residue(res.name):
                continue
            ch.add_residue(res)
        # Unique subchain per chain so setup_entities never merges two distinct
        # receptor chains into one entity (which would give one the other's
        # full_sequence and break parse_mmcif's alignment).
        for r in ch:
            r.subchain = f"{cid}p"
        nm.add_chain(ch)

    conf = mol.GetConformer()
    lig_chain = gemmi.Chain("L")
    lig_res = gemmi.Residue()
    lig_res.name = LIG_NAME
    lig_res.seqid = gemmi.SeqId("1")
    lig_res.het_flag = "H"
    for atom in mol.GetAtoms():
        a = gemmi.Atom()
        a.name = atom.GetProp("name")
        a.element = gemmi.Element(atom.GetSymbol())
        p = conf.GetAtomPosition(atom.GetIdx())
        a.pos = gemmi.Position(p.x, p.y, p.z)
        a.occ = 1.0
        a.b_iso = 0.0
        lig_res.add_atom(a)
    lig_chain.add_residue(lig_res)
    nm.add_chain(lig_chain)

    st.add_model(nm)
    st.setup_entities()
    # Populate each polymer entity's full_sequence so parse_mmcif can align.
    # gemmi may merge near-identical receptor chains (e.g. homodimer copies modeled
    # to different lengths) into one entity; that entity needs a single sequence
    # that every member chain aligns to, so use the LONGEST member's residues.
    from collections import defaultdict
    groups: dict = defaultdict(list)
    for ch in st[0]:
        poly = ch.get_polymer()
        if len(poly) == 0:
            continue
        ent = st.get_entity_of(poly)
        if ent is not None:
            groups[id(ent)].append((ent, [r.name for r in poly]))
    for members in groups.values():
        ent = members[0][0]
        ent.full_sequence = max((names for _, names in members), key=len)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(out_path))


def select_receptor_chains(cif_path: Path, pep_id: str, pep_len: int,
                           ca: dict[str, int]) -> list[str]:
    """Receptor chains the chosen peptide actually contacts.

    Crystal asymmetric units often hold several receptor + peptide copies; keep
    only chains (a) clearly larger than the peptide (excludes sibling peptide
    copies) and (b) with a Cα within 8 Å of a peptide Cα.
    """
    import numpy as np
    big_thresh = max(pep_len * 2, pep_len + 15)
    candidates = [c for c in ca if c != pep_id and ca[c] >= big_thresh]
    if not candidates:
        others = [c for c in ca if c != pep_id and ca[c] > 0]
        return [max(others, key=lambda c: ca[c])] if others else []

    st = gemmi.read_structure(str(cif_path))
    st.setup_entities()
    model = st[0]

    def ca_coords(name: str):
        ch = next((c for c in model if c.name == name), None)
        pts = []
        if ch is not None:
            for res in ch:
                a = res.find_atom("CA", "*")
                if a is not None:
                    pts.append([a.pos.x, a.pos.y, a.pos.z])
        return np.array(pts) if pts else np.zeros((0, 3))

    pep = ca_coords(pep_id)
    contacts = []
    for c in candidates:
        rec = ca_coords(c)
        if len(rec) and len(pep) and \
                np.linalg.norm(rec[:, None, :] - pep[None, :, :], axis=2).min() <= 8.0:
            contacts.append(c)
    return contacts or [max(candidates, key=lambda c: ca[c])]


# ─── peptide mol (smiles_gen tokens + experimental conformer) ─────────────────

def _transfer_bond_orders(coord_mol, template_mol):
    """Copy bond orders + formal charges from a correct-chemistry template onto the
    experimental-coordinate mol via a bond-agnostic MCS match.

    MolFromPDBBlock leaves HETATM peptides (D-/NCAA/cyclic) with all-single bonds
    (no residue templates apply), so backbone carbonyls become C–OH and aromatics
    saturate.  A clean template built from the residue tokens carries the right
    bond orders; matching it (ignoring current bond orders) onto the coordinate mol
    and copying matched bonds restores the chemistry while keeping the experimental
    coordinates and any proximity-perceived ring closure (e.g. the disulfide).
    Atoms the crystal omits simply stay unmatched (left single) instead of failing.
    """
    from rdkit.Chem import rdFMCS
    res = rdFMCS.FindMCS(
        [template_mol, coord_mol],
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareAny,
        ringMatchesRingOnly=False, completeRingsOnly=False,
        matchValences=False, timeout=30,
    )
    if not res.smartsString:
        return coord_mol
    patt = Chem.MolFromSmarts(res.smartsString)
    if patt is None:
        return coord_mol
    tmatch = template_mol.GetSubstructMatch(patt)
    cmatch = coord_mol.GetSubstructMatch(patt)
    if not tmatch or not cmatch:
        return coord_mol
    t2c = dict(zip(tmatch, cmatch))
    rw = Chem.RWMol(coord_mol)
    for b in template_mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in t2c and j in t2c:
            cb = rw.GetBondBetweenAtoms(t2c[i], t2c[j])
            if cb is not None:
                cb.SetBondType(b.GetBondType())
                cb.SetIsAromatic(b.GetIsAromatic())
    for ti, ci in t2c.items():
        ta = template_mol.GetAtomWithIdx(ti)
        ca = rw.GetAtomWithIdx(ci)
        ca.SetFormalCharge(ta.GetFormalCharge())
        ca.SetIsAromatic(ta.GetIsAromatic())
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        out.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(out)
    return out


def _mol_from_experimental_chain(clean_cif: Path, pep_id: str):
    """Ligand mol built directly from the deposited peptide-chain atoms.

    Uses exactly the atoms modeled in the crystal (so it is robust to the
    disordered side chains / termini that crystal structures routinely omit) with
    its experimental coordinates as the conformer.  RDKit perceives standard
    peptide connectivity from the residue names.
    """
    st = gemmi.read_structure(str(clean_cif))
    st.setup_entities()
    src = next((c for c in st[0] if c.name == pep_id), None)
    if src is None:
        raise ValueError(f"peptide chain {pep_id!r} not found")
    sub = gemmi.Structure()
    m = gemmi.Model("1")
    m.add_chain(src.clone())
    sub.add_model(m)
    pdb_block = sub.make_pdb_string()
    mol = Chem.MolFromPDBBlock(pdb_block, removeHs=True, sanitize=True)
    if mol is None:
        mol = Chem.MolFromPDBBlock(pdb_block, removeHs=True, sanitize=False,
                                   proximityBonding=True)
        if mol is None:
            raise ValueError(f"RDKit could not parse peptide chain {pep_id}")
        mol.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(mol)
    if mol.GetNumConformers() == 0:
        raise ValueError(f"no conformer for peptide chain {pep_id}")
    _assign_vanilla_atom_names(mol)        # vanilla-convention names (ref_atom_name_chars feature)
    return mol


def _validate_peptide_mol(mol, n_residues: int, pdb_id: str) -> int:
    """Final chemistry gate before the mol is registered as the ligand and scored.

    The affinity head featurizes the ligand from this mol's atoms AND bonds, so a mol
    that cannot be sanitized (broken valences) or that silently kept all-single bonds
    (backbone carbonyls as C–OH, saturated aromatics) would feed degraded chemistry to
    boltz and yield a meaningless affinity.  This is the gate the pipeline previously
    lacked: nothing downstream (parse_mmcif / assert_parsed_ligand) checks bond orders;
    assert_parsed_ligand only checks the atom COUNT.

      * unsanitizable mol            -> raise (clean ERROR, not an opaque crash later)
      * 0 double bonds, n_res >= 2   -> raise (every peptide bond is a C=O; zero means
                                        total bond-order loss -> reject)
      * 0 < ndb < ~one C=O / 2 res   -> loud WARNING, scoring still proceeds (the pose
                                        and atoms are real; orders are only partially off)

    Returns the double-bond count.
    """
    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:                                   # noqa: BLE001
        raise ValueError(f"peptide ligand failed RDKit sanitization: {exc}") from exc
    ndb = sum(1 for b in mol.GetBonds()
              if b.GetBondType() == Chem.BondType.DOUBLE)
    if ndb == 0 and n_residues >= 2:
        raise ValueError(
            f"peptide ligand has 0 double bonds for {n_residues} residues "
            f"(all-single-bond chemistry, backbone carbonyls lost); rejecting rather "
            f"than scoring a meaningless pose")
    expected = max(1, n_residues // 2)
    if ndb < expected:
        print(f"  [{pdb_id}] WARNING: peptide ligand has only {ndb} double bond(s) for "
              f"{n_residues} residues (expected >= {expected}); ligand chemistry is "
              f"partially degraded; treat this affinity value with caution")
    return ndb


def _canonicalize_experimental_mol(mol, pdb_id: str):
    """Apply the canonical atom-ordering fix to a mol that ALREADY carries its conformer.

    The `assembled` path gets canonical atom order for free: build_mol ends in
    _canonical_atom_order. The `from_structure` fallback never went through that step, so
    its ligands were handed to boltzina in RDKit's PDB-parse order: on 7HVP, 56 of 58
    atoms out of canonical order; on 1DPJ, 190 of 223.

    What that actually changes for the model is the atom ORDERING: boltz's atom-attention
    windows are not permutation-invariant, so the same pose in a different atom order is a
    different input. It is NOT a chirality-feature fix and NOT a naming fix: `ref_chirality`
    is computed but never consumed by the model, and `_assign_vanilla_atom_names` ranks via
    CanonicalRankAtoms, which is invariant under renumbering, so each chemical atom keeps
    the same name either way. The tags merely come along for the ride.

    _canonical_atom_order is reused verbatim (single validated implementation), but it
    round-trips through a canonical SMILES and therefore returns a COORDINATE-FREE mol.
    The experimental conformer is already attached here, so it has to be replayed onto the
    new atom indices afterwards, hence the identity atom_map, whose only purpose is to
    recover the old->new index permutation the helper computed internally. Atom names are
    reassigned because the reparsed mol carries none, and `ref_atom_name_chars` is a
    consumed feature (see _assign_vanilla_atom_names).

    Coordinates are permuted, never altered: the pose is unchanged atom-for-atom.
    """
    if mol.GetNumConformers() != 1:
        raise ValueError(
            f"expected exactly one (experimental) conformer before canonicalization, "
            f"got {mol.GetNumConformers()}")
    n = mol.GetNumAtoms()
    identity = {0: {str(i): i for i in range(n)}}
    new, mapped = _canonical_atom_order(mol, identity)
    old2new = [mapped[0][str(i)] for i in range(n)]
    # The identity atom_map above relies on _canonical_atom_order remapping values through
    # its internal old->new permutation. Verify what came back really is a permutation
    # rather than trusting that internal detail (see the note on the helper itself).
    if sorted(old2new) != list(range(n)):
        raise ValueError(
            "canonical round-trip did not return a bijective atom permutation; "
            "_canonical_atom_order's atom_map remap semantics have changed")

    src = mol.GetConformer()
    conf = Chem.Conformer(new.GetNumAtoms())
    for old_idx, new_idx in enumerate(old2new):
        conf.SetAtomPosition(new_idx, src.GetAtomPosition(old_idx))
    new.RemoveAllConformers()
    new.AddConformer(conf, assignId=True)

    # Same protection inject_conformer gives its (harder) coordinate transfer: a wrong
    # permutation yields a chemically absurd pose that would otherwise still parse, still
    # write a complex CIF and still return a number.
    pos = new.GetConformer()
    for b in new.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        d = (pos.GetAtomPosition(i) - pos.GetAtomPosition(j)).Length()
        if not (_BOND_MIN <= d <= _BOND_MAX):
            raise ValueError(
                f"canonicalized pose has an implausible bond length {d:.2f} A between "
                f"atoms {i}-{j} (window {_BOND_MIN}-{_BOND_MAX} A): the coordinate "
                f"replay mispaired atoms")

    _assign_vanilla_atom_names(new)
    n_moved = sum(1 for i, j in enumerate(old2new) if i != j)
    if n_moved:
        print(f"  [{pdb_id}] canonical atom order applied "
              f"({n_moved}/{n} atoms reordered)")
    return new


def _attach_caps(mol, atom_map: dict, n_residues: int, residues: list, pdb_id: str,
                 generated: set | None = None):
    """Put any deposited terminal cap into the ligand itself.

    `generated` holds the 0-based reported indices that were ETKDG-generated
    rather than deposited (empty on the assembled path, `plan.missing` on the
    completed one).  A cap carries real deposited coordinates, so bonding it to
    a residue the crystal never resolved pairs a measured atom with an invented
    anchor whose position ETKDG chose without any knowledge of the cap.  That is
    a different condition from a cap that failed to attach, and it is not caught
    reliably downstream: the only thing standing behind it is the 0.7-2.2 A
    parse-sanity window, which is far looser than the 1.15-2.15 A window
    `peptide_completion` judges the same molecule by.  4OFB is the live case:
    its deposited ACE lands 7.66 A from the generated residue-1 N, caught only
    because the miss happened to be large.

    The cap must reach the model's ligand composition, not merely exist in the
    coordinate set, so its atoms are added to the mol, which is what the complex
    mmCIF LIG residue (and therefore parse_mmcif's ligand tokens) is built from.
    A cap the assembler cannot attach is a chemistry error, not a skip: it would
    silently score a differently-charged molecule, so it raises.
    """
    try:
        n_cap, c_cap = peptide_caps.find_terminal_caps(residues)
    except peptide_caps.IncompleteCap as exc:
        raise CompletionExcluded(INCOMPLETE_CAP, str(exc)) from exc
    if n_cap is None and c_cap is None:
        return mol
    gen = generated or set()
    ungrounded = []
    if n_cap is not None and 0 in gen:
        ungrounded.append(f"N-terminal {n_cap.name} onto generated residue 1")
    if c_cap is not None and (n_residues - 1) in gen:
        ungrounded.append(f"C-terminal {c_cap.name} onto generated residue {n_residues}")
    if ungrounded:
        raise CompletionExcluded(
            CAP_ANCHOR_GENERATED,
            "; ".join(ungrounded) + ": the cap's deposited coordinates would be "
            "bonded to an anchor the crystal never resolved, so the bond length "
            "carries no experimental meaning")
    try:
        capped, added = peptide_caps.attach_caps(mol, atom_map, n_residues,
                                                 n_cap=n_cap, c_cap=c_cap)
    except peptide_caps.IncompleteCap as exc:
        raise CompletionExcluded(INCOMPLETE_CAP, str(exc)) from exc

    # Every other coordinate path in this project ends in a bond-length assertion;
    # this one must too. The anchor atom comes from inject_conformer's graph match,
    # which can pair a terminal Ser's carboxyl C with its CB (the two are graph-
    # isomorphic once OXT is absent), a ~1.5 A local error before capping, but
    # bonding the cap onto the mis-placed carbon produces a 2.5-4.1 A "bond" and a
    # grossly wrong ligand that nothing downstream would catch.
    bad = peptide_caps.check_geometry(capped, _BOND_MIN, _BOND_MAX)
    if bad:
        i, j, d = bad[0]
        raise CompletionExcluded(
            INCOMPLETE_CAP,
            f"cap attachment produced a non-physical bond of {d:.2f} A between "
            f"atoms {i}-{j} (window {_BOND_MIN}-{_BOND_MAX} A); the deposited "
            f"cap anchor does not sit where the assembled molecule expects it")

    names = [r.name for r in (n_cap, c_cap) if r is not None]
    print(f"  [{pdb_id}] terminal cap(s) {'+'.join(names)} attached to the ligand "
          f"({added} atoms, deposited coordinates)")
    # Capping appends atoms at the end and may leave an index hole, so the ligand
    # is no longer in canonical (MolFromSmiles) order. Atom-attention is not
    # permutation-invariant, so restore that order and replay the coordinates.
    capped = _canonicalize_experimental_mol(capped, pdb_id)
    _assign_vanilla_atom_names(capped)
    _validate_peptide_mol(capped, n_residues, pdb_id)
    return capped


def peptide_chain_residues(clean_cif: Path, pep_id: str) -> list:
    """The modelled residues of the peptide chain, in order."""
    st = gemmi.read_structure(str(clean_cif))
    for chain in st[0]:
        if chain.name == pep_id:
            return list(chain)
    raise ValueError(f"peptide chain {pep_id!r} not present in {clean_cif.name}")


def build_peptide_mol(pdb_id: str, clean_cif: Path, pep_len: int,
                      reported_seq: str | None = None,
                      is_cyclic: bool = False):
    """Assemble the peptide ligand mol and attach the experimental conformer.

    The ligand handed to the affinity head must be the molecule the experimental
    affinity was measured for: the FULL reported peptide, not whatever fragment
    the crystal happened to resolve. When residues are unresolved, the two-tier
    policy in `peptide_completion` decides: either the entry is excluded (too
    much would be generated), or the full-length molecule is built with every
    resolved atom pinned to its exact deposited coordinate and only the missing
    residues generated, then verified for physically plausible geometry.

    Primary path (the experimental driver's): assemble the mol from smiles_gen
    residue tokens + detect_cyclization ring bonds, then graph-match-inject the
    deposited coordinates; gives canonical chemistry (correct bond orders, ring
    closures) when the crystal models every atom.

    Fallback: when injection fails because the crystal omits atoms (disordered
    side chains / termini are common in deposited structures), build the mol
    straight from the modeled peptide-chain atoms so scoring still proceeds.

    Returns (mol, pep_id, ca, method).
    """
    # The chain is chosen ONCE, from the cleaned CIF (the coordinates that will
    # actually be scored), and then pinned into detect_cyclization. Letting the two
    # select independently is what allowed seq_pos and the ring bonds to be indexed
    # against a different chain from the one supplying the pose: two crystal copies
    # of one peptide differing by a single resolved terminal residue (2R3C chains
    # C/D) shift every cross-link by one residue.
    cif_pep, ca = identify_chains(clean_cif, pep_len, reported_seq)
    pep_id = cif_pep
    det = dc.process_entry({"PDB": pdb_id, "aminoacid_length": str(pep_len or 0),
                            "type": ""}, reported_seq=reported_seq,
                           chain_override=pep_id if reported_seq else None)
    cyc_label = (det.get("p2smi_label") or "").strip().upper()
    pep_from_det = det.get("peptide_chain") or ""
    if not reported_seq:
        # No reference sequence (CPSet): preserve the historical reconciliation.
        pep_id = pep_from_det if pep_from_det in ca else cif_pep
    elif pep_from_det != pep_id:
        # The pinned chain could not be honoured: its auth id is absent from RCSB's
        # SEQRES, so ring-bond detection did not run for the chain being scored and
        # a cyclic peptide would be assembled linear. A data condition (tagged or
        # fusion constructs), not a crash: the caller maps it to
        # CHAIN_SOURCE_CONFLICT so it does not fail the batch.
        raise ChainSourceConflict(
            f"cyclization detection could not use chain {pep_id!r} "
            f"(the chain whose coordinates are scored): {det.get('detail') or 'unknown'}")

    # ── two-tier completion: is the crystal's peptide the whole reported one? ──
    # Decided before any assembly, so an entry that must be excluded costs nothing.
    if reported_seq:
        residues = peptide_chain_residues(clean_cif, pep_id)
        plan = pcomp.plan_completion(residues, reported_seq, is_cyclic=is_cyclic)
        if plan.status not in (pcomp.COMPLETE, pcomp.COMPLETED):
            raise CompletionExcluded(plan.status, plan.reason)
        if plan.missing:
            # Cyclic entries never reach here (deferred above), so the completed
            # molecule is linear and carries no ring bonds to remap.
            result = pcomp.complete_peptide_mol(residues, plan, build_mol)
            if result.status != pcomp.COMPLETED:
                raise CompletionExcluded(result.status, result.reason)
            mol = result.mol
            _assign_vanilla_atom_names(mol)
            _validate_peptide_mol(mol, len(plan.tokens), pdb_id)
            print(f"  [{pdb_id}] completed to full length: "
                  f"{len(plan.missing)} residue(s) generated, "
                  f"{result.n_pinned} atoms pinned to deposited coordinates "
                  f"({result.generated_fraction:.0%} generated)")
            mol = _attach_caps(mol, result.atom_map, len(plan.tokens),
                               residues, pdb_id, generated=set(plan.missing))
            mol.SetIntProp("_residues_generated", len(plan.missing))
            mol.SetDoubleProp("_generated_fraction", result.generated_fraction)
            return mol, pep_id, ca, "completed"

    # Residue tokens (cap-filtered) shared by both paths.
    tokens_all = smiles_gen._tokens_from_cif(pdb_id, pep_id)
    # enumerate(..., 1) already yields the 1-based token position that seq_pos values
    # refer to; adding 1 again shifted every ring bond onto the preceding residue
    # (e.g. 2R3C's Cys-Cys disulfide landed on Ala/Leu, which have no SG).
    filtered = [(i, t) for i, t in enumerate(tokens_all, 1)
                if smiles_gen._token_has_backbone(t)]
    if len(filtered) < len(tokens_all):
        old2new = {old: new for new, (old, _) in enumerate(filtered, 1)}
        tokens = [t for _, t in filtered]
        seq_pos = {k: old2new.get(v, v) for k, v in det.get("seq_pos", {}).items()}
    else:
        tokens = list(tokens_all)
        seq_pos = det.get("seq_pos", {})

    try:
        ring_bonds = smiles_gen._ring_bonds_from_det(det, seq_pos, tokens)
        mol, _atom_map = build_mol(tokens, ring_bonds)
        mol = inject_conformer(mol, clean_cif, pep_id)
        # The graph match is element-only and bond-agnostic, so it can swap a
        # terminal carboxyl C with that residue's CB (isomorphic once OXT is
        # absent) and leave every bond length correct. The deposit is ground
        # truth: injected backbone atoms are copies and must land exactly.
        # Return value RECORDED, not discarded; KEPT IN SYNC with the two CPSet
        # drivers. The guard skips any residue whose token and deposited names
        # disagree, and this pipeline's register diverges most often of the three
        # (raw parse_atom_site tokens vs the cleaned cif), so a vacuous check that
        # still "passes" is the likeliest here of anywhere.
        _checked = pcomp.assert_injection_matches_deposited(
            mol, _atom_map,
            {i + 1: r for i, r in enumerate(
                r for r in peptide_chain_residues(clean_cif, pep_id)
                if not pcs.is_cap_residue(r.name))},
            tokens=tokens)
        # Chirality comes from the residue registry; nothing checked it against
        # the coordinates on this path (_assert_stereo_preserved is a no-op here,
        # the mol has no conformer when build_mol calls it). 1I8G reached the
        # model as the opposite diastereomer at one centre, undetected.
        pcomp.assert_stereo_matches_coordinates(mol)
        _validate_peptide_mol(mol, len(tokens), pdb_id)
        if reported_seq:
            mol = _attach_caps(mol, _atom_map, len(tokens),
                               peptide_chain_residues(clean_cif, pep_id), pdb_id)
        # Carried on the mol (same idiom as _residues_generated) because this function
        # returns before the CSV row exists; score_entry reads it back.
        #
        # MUST BE SET AFTER _attach_caps, NOT BEFORE. When the deposit carries an
        # ACE/NH2, _attach_caps runs _canonicalize_experimental_mol -> MolFromSmiles,
        # a fresh parse that carries NO molecule-level properties (verified: the prop
        # does not survive a canonical round-trip). Setting it earlier silently loses
        # it for every capped entry: 227 of 1,688 by the run notes' count, and exactly
        # the stratum this count exists to police, since the cap-filtered
        # token_to_residue register is what collapsed the check to 0 on 11 Pose C
        # entries. That is also why _residues_generated is set where it is.
        mol.SetIntProp("_backbone_atoms_checked", int(_checked))
        return mol, pep_id, ca, "assembled"
    except (SkipNoSmiles, CompletionExcluded):
        # CompletionExcluded must NOT fall through to the from_structure fallback:
        # an INCOMPLETE_CAP or a failed cap attachment would otherwise be rebuilt
        # from the crystal atoms and published as a clean OK, which is exactly the
        # silent substitution these statuses exist to prevent.
        raise
    except Exception as exc:
        # Bi-/multicyclic and stapled peptides can only be built correctly by the
        # assembled path (explicit, detected ring/staple closures + sanitize).  If that
        # failed we'd be left with the proximity-perceived experimental-atom mol, whose
        # topology (multi-ring closures, or a staple linker whose bond orders are not
        # in the linear template) is never validated against the detected cross-links.
        # For these we skip (NO_SMILES) rather than emit an affinity from an
        # unverifiable structure.  (Staple SMILES generation was never validated.)
        if cyc_label in ("BICYCLIC", "MULTICYCLIC", "STAPLE"):
            kind = "stapled" if cyc_label == "STAPLE" else f"{cyc_label.lower()}"
            raise SkipNoSmiles(
                f"{kind} peptide ({len(det.get('bonds', []))} cross-links): "
                f"assembled path failed ({exc}); no validated way to build a chemically "
                f"correct {kind} ligand from experimental atoms")
        print(f"  [{pdb_id}] assembled-mol path failed ({exc}); "
              f"building mol from experimental atoms")
        mol = _mol_from_experimental_chain(clean_cif, pep_id)
        # MolFromPDBBlock leaves HETATM (D-/NCAA/cyclic) peptides all-single-bond;
        # restore bond orders from a clean LINEAR template (correct carbonyls /
        # aromatics, always buildable) via MCS transfer. The coord mol keeps its
        # experimental coordinates and proximity-perceived ring closure (disulfide).
        method = "from_structure"
        ndb = sum(1 for b in mol.GetBonds()
                  if b.GetBondType() == Chem.BondType.DOUBLE)
        if ndb < max(1, len(tokens) // 2):           # suspiciously few double bonds
            try:
                template, _ = build_mol(tokens, [])   # linear assembly = correct orders
                mol2 = _transfer_bond_orders(mol, template)
                _assign_vanilla_atom_names(mol2)
                mol = mol2
                method = "from_structure+bondorders"
            except Exception as exc2:
                print(f"  [{pdb_id}] bond-order transfer skipped ({exc2})")
        # Validate BEFORE canonicalizing: an unsanitizable mol then reports its actual
        # chemistry defect, instead of surfacing as an opaque canonical-SMILES reparse
        # failure inside _canonical_atom_order.
        _validate_peptide_mol(mol, len(tokens), pdb_id)
        try:
            mol = _canonicalize_experimental_mol(mol, pdb_id)
        except Exception as exc3:                                  # noqa: BLE001
            # Keep the assembled-path failure in the chain: this entry is here only
            # because that path failed first, and the CSV records one _error string.
            raise ValueError(
                f"{exc3} (entry reached the fallback because the assembled path "
                f"failed: {exc})") from exc3
        return mol, pep_id, ca, method



#: The real MSAs already on disk from the structural-confidence run: 1,626 PDBs,
#: as msa/<PDB>_0.csv (NOT .a3m: an *.a3m glob finds nothing here). Reused rather
#: than regenerated, but every one is re-cropped onto the deposited chain by
#: msa_align.apply_policy and re-verified, never copied across as-is.
PPIKB_MSA_SOURCE = Path(
    "/home/nilsbeham/Desktop/ppikb_structural_confidence_vs_affinity")
#: Source trees apply_policy crops from; set from --msa-source-dir, defaulting to
#: [PPIKB_MSA_SOURCE]. Module-level so score_entry sees the CLI's choice.
MSA_SOURCE_DIRS: list = [PPIKB_MSA_SOURCE]

# NOTE (2026-08-04): `resolve_msa_paths`, the MSA_DIR / MSA_SOURCE_DIRS globals and
# the --msa-dir / --msa-source-dir flags were REMOVED here. They routed a
# pre-cropped a3m into parse_yaml, which is both unnecessary and weaker than the
# policy: msa_align.apply_policy runs AFTER parse_mmcif, so it crops onto the
# chain as the structure npz actually holds it, the same array boltz's
# featurizer compares against, and then re-runs boltz's own check on the result.
# An integer `msa_id` is not required: inferencev2.py only does
# `msa_dir / f"{msa_id}.npz"`, and ChainInfo.msa_id is typed Union[str, int], so
# a string stem is fine. See MSA_POLICY.md.


def build_manifest_record(receptor_seqs: list[str], mol, rec_id: str, work: Path):
    """Manifest Record for the complex via parse_yaml (ligand = registered CCD mol).

    Using ccd: LIG (our exact peptide mol) rather than a SMILES keeps the record's
    atom count identical to the pose npz and skips boltz's SMILES standardize()
    path.  Returns the boltz Record.

    MSA: this emits "empty" for every chain, which is a PLACEHOLDER, not the
    policy. `msa_align.apply_policy` runs after parse_mmcif and overwrites each
    protein chain's `msa_id` with a real cropped alignment, or with an explicit,
    logged -1 fallback. Nothing here decides MSA state; do not reintroduce an
    msa_paths argument, because a path routed through parse_yaml is cropped
    against the WORKBOOK sequence rather than the deposited chain the featurizer
    compares against, which is the exact failure the policy exists to prevent.
    """
    import yaml as _yaml
    seqs = []

    def _msa(i: int) -> str:
        return "empty"

    if len(receptor_seqs) == 1:
        seqs.append({"protein": {"id": "A", "sequence": receptor_seqs[0],
                                 "msa": _msa(0)}})
    else:
        for i, seq in enumerate(receptor_seqs):
            seqs.append({"protein": {"id": f"A{i + 1}", "sequence": seq,
                                     "msa": _msa(i)}})
    seqs.append({"ligand": {"id": "B", "ccd": LIG_NAME}})
    doc = {"version": 1, "sequences": seqs,
           "properties": [{"affinity": {"binder": "B"}}]}
    yaml_path = work / f"{rec_id}.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w") as f:
        _yaml.dump(doc, f, default_flow_style=False, sort_keys=False,
                   allow_unicode=True, width=100000)
    ccd = load_ccd()
    ccd[LIG_NAME] = mol
    target = parse_yaml(yaml_path, ccd, MOL_DIR, boltz2=True)
    return target.record       # record.id is already the YAML stem (rec_id)


# ─── per-entry scoring ───────────────────────────────────────────────────────

def _apply_row(res: dict, row: dict) -> int:
    """Copy a workbook row's experimental fields onto the result; return pep_len."""
    res.update({
        "peptide_length": row.get("Peptide_Length", ""),
        "linear_cyclic": row.get("Linear/Cyclic", ""),
        "experimental_affinity_raw": row.get("Affinity", ""),
        "experimental_dg": parse_experimental_affinity(str(row.get("Affinity", ""))),
        "peptide_sequence": pcs.normalise_sequence(str(row.get("Peptide_Sequence", ""))),
        "sheet_row_id": row.get("ID", ""),
    })
    try:
        return int(row.get("Peptide_Length") or 0)
    except (TypeError, ValueError):
        return len(str(row.get("Peptide_Sequence", "")))


def score_entry(pdb_id: str, rows: list[dict], out_dir: Path, model=None) -> dict:
    """Score one PDB entry.

    `rows` is EVERY workbook row for this PDB.  Which one supplies the affinity
    is decided by matching each row's reported peptide against the deposited
    chains, not by sheet order.
    """
    if not rows:
        raise ValueError(f"{pdb_id}: no workbook rows")
    res = {k: "" for k in CSV_COLUMNS}
    res.update({"pdb_id": pdb_id, "status": "ERROR", "n_sheet_rows": len(rows)})
    # Provisional, so a failure before reconciliation still reports something
    # traceable; overwritten with the reconciled row below.
    pep_len = _apply_row(res, rows[0])
    res["sheet_row_used"] = 0

    try:
        raw_cif = download_cif(pdb_id, out_dir / "cif")
        if raw_cif is None:
            res["status"] = "NO_STRUCT"
            return res

        out = out_dir / "boltz_outputs" / pdb_id
        pred = out / "predictions"
        proc = out / "processed"
        clean_cif = out / f"{pdb_id}_clean.cif"
        clean_structure(raw_cif, pdb_id, clean_cif)

        # ── which row, and which chain? ──────────────────────────────────────
        # NOT chain_sequences(): that goes through gemmi's whole-polymer
        # one_letter_code, which blanks D-amino acids and NCAAs to 'X' and would
        # make most of this project's peptides unverifiable. chain_sequences stays
        # as it is for the manifest, where boltz wants the polymer sequence.
        recon = pcs.reconcile_rows(
            pcs.sequences_from_gemmi(gemmi.read_structure(str(clean_cif))), rows)
        if recon.winner is None:
            res["status"] = pcs.pipeline_status(pcs.NO_MATCH)
            res["match_reason"] = recon.reason
            return res
        row = rows[recon.winner.row_index]
        pep_len = _apply_row(res, row)
        sel = recon.winner.selection
        res.update({
            "sheet_row_used": recon.winner.row_index,
            "peptide_chain": sel.chain_id or "",
            "chain_identity": f"{sel.identity:.4f}",
            "chain_coverage": f"{sel.coverage:.4f}",
            "duplicate_measurement": "Y" if recon.duplicate_measurement else "",
            "match_reason": recon.reason,
        })
        reported_seq = recon.winner.reported_seq
        if recon.status != pcs.MATCH_CONFIDENT:
            # Not fit for the primary affinity correlation. Scoring still proceeds
            # where the chain is plausibly the reported peptide, so the entry stays
            # usable as weaker-signal data; the status keeps it out of the headline
            # analysis.
            print(f"  [{pdb_id}] {pcs.pipeline_status(recon.status)}: {recon.reason}")
        if recon.status == pcs.NO_MATCH:
            # The module has already concluded this chain is NOT the reported
            # peptide. Scoring it would burn GPU time to produce a ΔG paired with
            # an affinity that provably does not belong to those coordinates:
            # a number with no valid use, not even as weak-signal data.
            res["status"] = pcs.pipeline_status(pcs.NO_MATCH)
            return res

        mol, pep_id, ca, method = build_peptide_mol(
            pdb_id, clean_cif, pep_len, reported_seq,
            is_cyclic=str(row.get("Linear/Cyclic", "")).strip().lower().startswith("cyc"))
        res["build_method"] = method
        # Only the 'assembled' path runs the anchor-swap check; the from_structure
        # fallback has no atom_map to check against, so blank there is correct and
        # means "not applicable", not "judged nothing".
        if mol.HasProp("_backbone_atoms_checked"):
            res["backbone_atoms_checked"] = mol.GetIntProp("_backbone_atoms_checked")
        if mol.HasProp("_residues_generated"):
            res["residues_generated"] = mol.GetIntProp("_residues_generated")
            res["generated_fraction"] = f"{mol.GetDoubleProp('_generated_fraction'):.4f}"
        else:
            res["residues_generated"] = 0
            res["generated_fraction"] = "0.0000"
        # build_peptide_mol re-selects from the cleaned CIF via a different sequence
        # reader (Biopython 3->1) than reconcile_rows used (gemmi one_letter_code).
        # They must agree, or chain_identity/chain_coverage would describe a
        # different chain from the one whose coordinates were scored.
        if pep_id != sel.chain_id:
            raise ValueError(
                f"chain selection disagrees between readers: reconcile_rows chose "
                f"{sel.chain_id!r}, build_peptide_mol scored {pep_id!r}")
        res["peptide_chain"] = pep_id
        print(f"  [{pdb_id}] peptide mol via '{method}' "
              f"({mol.GetNumAtoms()} atoms, chain {pep_id})")
        receptor_ids = select_receptor_chains(clean_cif, pep_id, pep_len, ca)
        if not receptor_ids:
            res["status"] = "NO_RECEPTOR"
            return res
        # select_receptor_chains falls back to "the largest other chain" when
        # nothing is big enough, and to "the largest candidate" when nothing is
        # within 8 A of the peptide. Either can hand the affinity head two halves
        # that never touch. Verify on heavy atoms before scoring.
        try:
            contact_d, n_covalent = pcomp.assert_peptide_receptor_contact(
                gemmi.read_structure(str(clean_cif)), pep_id, receptor_ids)
            res["receptor_contact_a"] = f"{contact_d:.2f}"
            res["covalent_link"] = "Y" if n_covalent else ""
        except pcomp.ReceptorMismatch as exc:
            res["status"] = NO_RECEPTOR_CONTACT
            res["match_reason"] = str(exc)
            res["_error"] = str(exc)
            print(f"  [{pdb_id}] {NO_RECEPTOR_CONTACT}: {exc}")
            return res

        # The contact check above judges the DEPOSITED chains. Completion adds
        # atoms that were never in the crystal, placed by an embedding that has
        # no idea the receptor exists, so a completed tail can be threaded
        # straight through the protein and still pass every ligand-internal
        # gate. A no-op for the assembled/from_structure paths, which generate
        # nothing.
        try:
            n_gen_atoms, gen_clear = pcomp.assert_generated_clear_of_receptor(
                mol, peptide_chain_residues(clean_cif, pep_id),
                gemmi.read_structure(str(clean_cif)), receptor_ids)
            res["generated_receptor_a"] = (
                f"{gen_clear:.2f}" if n_gen_atoms else "")
        except pcomp.ReceptorClash as exc:
            res["status"] = pcomp.RECEPTOR_CLASH
            res["match_reason"] = str(exc)
            res["_error"] = str(exc)
            print(f"  [{pdb_id}] {pcomp.RECEPTOR_CLASH}: {exc}")
            return res

        rec_id = f"{pdb_id}_exp"
        sdir = pred / rec_id
        for d in (sdir, proc / "constraints", proc / "msa", proc / "mols"):
            d.mkdir(parents=True, exist_ok=True)

        seqs_by_chain = chain_sequences(clean_cif)
        # Physical coherence is checked above; this is IDENTITY: is the deposited
        # receptor even the protein the assay used? Both its sequence and its
        # coordinates come from the same crystal, so the complex is internally
        # consistent either way; that does not make it the right protein.
        rec_id_frac = pcomp.assert_receptor_identity(
            [seqs_by_chain.get(c, "") for c in receptor_ids],
            str(row.get("Protein_Sequence", "")))
        res["receptor_identity"] = f"{rec_id_frac:.4f}"
        # receptor_ids, not receptor_order: the latter is only assigned below, and
        # reading it here raised UnboundLocalError inside the broad `except`, which
        # turned EVERY entry into status=ERROR.
        # MSA is attached AFTER the pose is parsed (see apply_policy below), not
        # here; parse_yaml only needs the record's shape at this point.
        record = build_manifest_record(
            [seqs_by_chain[c] for c in receptor_ids], mol, rec_id, proc)
        protein_nres = [c.num_residues for c in record.chains if c.mol_type == 0]
        receptor_order = order_receptors(receptor_ids, ca, protein_nres)

        complex_cif = out / f"{pdb_id}_complex.cif"
        build_complex_cif(clean_cif, receptor_order, mol, complex_cif)
        moldir = proc / "mols"
        with open(moldir / f"{LIG_NAME}.pkl", "wb") as f:
            pickle.dump(mol, f)

        ccd = load_ccd()
        parsed = parse_mmcif(path=str(complex_cif), mols=ccd, moldir=str(moldir),
                             call_compute_interfaces=False)
        assert_parsed_ligand(parsed, mol, pdb_id)
        parsed.data.dump(sdir / f"pre_affinity_{rec_id}.npz")

        # extra_mols feeds boltzina's featurizer ref_pos (-> s_inputs); it must carry an
        # independent ETKDG reference conformer, NOT the injected pose (the pose reaches the
        # affinity head via the complex-CIF coordinates). See reference_conformer_mol.
        with open(moldir / f"{rec_id}.pkl", "wb") as f:
            pickle.dump({LIG_NAME: reference_conformer_mol(mol)}, f)
        write_empty_constraints(proc / "constraints" / f"{rec_id}.npz")
        # The MSA must be cropped onto the DEPOSITED chain, not the workbook
        # sequence the alignment was built for: boltz silently swaps in a dummy
        # whenever the MSA query and the structure chain differ residue-for-
        # residue, which is how PPIKB scored 1,739 of 1,739 chains with no
        # coevolution information while looking fine. This runs after
        # parse_mmcif so it sees the chain as the structure npz holds it, and
        # BEFORE the manifest dump below, which then serialises the msa_id it set.
        res["msa_source"], msa_report = msa_align.apply_policy(
            record, parsed.data, proc / "msa", MSA_SOURCE_DIRS, pdb_id,
            work_dir=out)
        res["msa_detail"] = "; ".join(f"{c}:{k}:{why}" for c, k, why in msa_report)
        Manifest([record]).dump(proc / "manifest.json")

        if model is None:
            model = get_model(use_kernels=False)
        # predict_affinity returns quietly (writing nothing) when a record is filtered
        # out, so a leftover json from an earlier run would be read back below and
        # reported as a fresh OK. Drop it first and require it to reappear.
        aff_json = sdir / f"affinity_{rec_id}.json"
        aff_json.unlink(missing_ok=True)
        predict_affinity(
            out, model_module=model,
            output_dir=str(pred),
            msa_dir=str(proc / "msa"),
            constraints_dir=str(proc / "constraints"),
            extra_mols_dir=str(moldir),
            manifest_path=str(proc / "manifest.json"),
            num_workers=1, batch_size=1,
        )

        # Affinity head outputs an ensemble value/probability plus per-model 1/2
        # fields.  pred_value = log10(IC50 in μM) -> ΔG via boltz_to_delta_g;
        # probability_binary is the binder-confidence.
        if not aff_json.exists():
            raise ValueError(
                "predict_affinity wrote no affinity json (record filtered out or "
                "scoring silently produced nothing)")
        aff = json.load(open(aff_json))
        res.update({
            "ensemble_dg": boltz_to_delta_g(float(aff["affinity_pred_value"])),
            "ensemble_confidence": aff.get("affinity_probability_binary", ""),
            "model1_dg": boltz_to_delta_g(float(aff["affinity_pred_value1"])),
            "model1_confidence": aff.get("affinity_probability_binary1", ""),
            "model2_dg": boltz_to_delta_g(float(aff["affinity_pred_value2"])),
            "model2_confidence": aff.get("affinity_probability_binary2", ""),
            # OK only when the scored coordinates were confirmed to be the peptide
            # the affinity was measured for. Everything else keeps its ΔG on record
            # under an honest status and is excluded from the primary analysis.
            "status": pcs.pipeline_status(recon.status),
        })
    except pcomp.StereoMismatch as exc:
        res["status"] = STEREO_MISMATCH
        res["match_reason"] = str(exc)
        res["_error"] = str(exc)
        print(f"  [{pdb_id}] {STEREO_MISMATCH}: {exc}")
    except CompletionExcluded as exc:
        res["status"] = exc.status
        res["match_reason"] = exc.reason
        res["_error"] = exc.reason
        print(f"  [{pdb_id}] {exc.status}: {exc.reason}")
    except ChainSourceConflict as exc:
        res["status"] = CHAIN_SOURCE_CONFLICT
        res["match_reason"] = str(exc)
        res["_error"] = str(exc)
        print(f"  [{pdb_id}] {CHAIN_SOURCE_CONFLICT}: {exc}")
    except SkipNoSmiles as exc:
        res["status"] = "NO_SMILES"
        res["_error"] = str(exc)
        print(f"  [{pdb_id}] NO_SMILES: {exc}")
    except Exception as exc:                                       # noqa: BLE001
        res["status"] = "ERROR"
        res["_error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    return res


_MODEL = None


def get_model(use_kernels: bool):
    global _MODEL
    if _MODEL is None:
        _MODEL = load_boltz2_model(
            skip_run_structure=True, use_kernels=use_kernels,
            run_trunk_and_structure=True, affinity_mw_correction=False,
        )
    return _MODEL


# ─── results CSV ─────────────────────────────────────────────────────────────

def read_existing_csv(csv_path: Path) -> dict[str, dict]:
    if not csv_path.exists():
        return {}
    out: dict[str, dict] = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            pid = (r.get("pdb_id") or "").strip().upper()
            if pid:
                out[pid] = r
    return out


def write_csv(csv_path: Path, rows: dict[str, dict]) -> None:
    tmp = csv_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in rows.values():
            w.writerow({k: r.get(k, "") for k in CSV_COLUMNS})
    tmp.replace(csv_path)


# ─── main ────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-kernels", dest="no_kernels", action="store_true")
    ap.add_argument("--msa-source-dir", type=Path, action="append", default=None,
                    help=f"tree(s) of per-entry source alignments to CROP onto the "
                         f"scored receptor chain. Defaults to {PPIKB_MSA_SOURCE}. "
                         f"Repeatable.")
    args = ap.parse_args()

    # The old --msa-dir / --msa-source-dir refusal is gone: a real MSA now reaches
    # the model through msa_align.apply_policy, which materialises a processed npz
    # and sets msa_id itself. Real alignments are the DEFAULT here, matching CPSet
    # Pose B/C; single-sequence is now only ever an explicit, per-chain, logged
    # fallback recorded in msa_source/msa_detail, never a silent global default.
    global MSA_SOURCE_DIRS
    MSA_SOURCE_DIRS = list(args.msa_source_dir or [PPIKB_MSA_SOURCE])
    missing = [d for d in MSA_SOURCE_DIRS if not Path(d).is_dir()]
    if missing:
        raise SystemExit(
            f"MSA source tree(s) not found: {missing}. Every receptor would fall "
            "back to single sequence, which is a known confound on the PPIKB "
            "correlation; refusing to run rather than produce that silently.")
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "ppikb_affinity_predictions.csv"

    print(f"Loading {args.xlsx} ...")
    groups = group_by_pdb(load_entries(args.xlsx))
    print(f"{len(groups)} unique PDB IDs over "
          f"{sum(len(v) for v in groups.values())} workbook rows")

    pdb_ids = list(groups)[args.offset:]
    if args.limit is not None:
        pdb_ids = pdb_ids[:args.limit]
    print(f"Processing {len(pdb_ids)} entries (offset={args.offset}, limit={args.limit})")
    if not pdb_ids:
        print("no entries selected, nothing to score")
        return 1

    rows = read_existing_csv(csv_path)
    model = get_model(use_kernels=not args.no_kernels)

    counts: dict[str, int] = {}
    failed: list[str] = []
    for i, pdb_id in enumerate(pdb_ids, 1):
        existing = rows.get(pdb_id)
        # Resume must key on chain_identity, not on status alone. Rows written
        # before sequence-based selection existed carry status=OK from the old
        # length heuristic and a blank chain_identity; skipping those would let
        # the fix reach none of the rows it was written for while write_csv
        # backfills empty provenance columns, leaving verified and unverified
        # rows indistinguishable. Conversely a non-OK row that already carries
        # chain_identity has been evaluated under the new logic and its verdict
        # will not change, so re-scoring it every run would only churn ΔG values
        # through the known from_structure nondeterminism.
        if (existing and existing.get("chain_identity")
                and existing.get("generated_fraction") not in (None, "")
                and not args.overwrite):
            counts["SKIP"] = counts.get("SKIP", 0) + 1
            print(f"[{i}/{len(pdb_ids)}] {pdb_id}: already scored under "
                  f"sequence-verified selection ({existing.get('status')}), skip")
            continue
        print(f"[{i}/{len(pdb_ids)}] {pdb_id}: scoring ...", flush=True)
        res = score_entry(pdb_id, groups[pdb_id], out_dir, model=model)
        rows[pdb_id] = res
        counts[res["status"]] = counts.get(res["status"], 0) + 1
        if res["status"] == "ERROR":
            failed.append(pdb_id)
        write_csv(csv_path, rows)
        print(f"    -> {res['status']}  ens_dg={res.get('ensemble_dg','')}"
              f"  {res.get('_error','')}", flush=True)

    print("\n=== Summary ===")
    for k, v in counts.items():
        print(f"  {k:<14}: {v}")
    print(f"CSV: {csv_path}")

    # exit code must reflect real outcomes: the CSV status column stays the detailed
    # record, but a batch that produced any ERROR row must not look successful to the shell.
    # NO_STRUCT / NO_RECEPTOR / NO_SMILES are data-driven skips, not failures.
    if failed:
        print(f"  failed: {', '.join(failed)}")

    # An OK row whose anchor-swap check compared nothing is not a checked row. KEPT IN
    # SYNC with the two CPSet drivers. A blank here is NOT the same thing: on the
    # from_structure fallback there is no atom_map and the check does not apply, so
    # only an explicit 0 counts as "ran and judged nothing".
    unchecked = [pid for pid, r in rows.items()
                 if str(r.get("status", "")).strip() == "OK"
                 and str(r.get("backbone_atoms_checked", "")).strip() == "0"]
    if unchecked:
        scored = sum(1 for r in rows.values()
                     if str(r.get("status", "")).strip() == "OK")
        print(f"\n  ** {len(unchecked)} of {scored} OK rows had "
              f"backbone_atoms_checked = 0: the anchor-swap check ran but judged no "
              f"atoms, so those poses are UNVERIFIED against the deposited "
              f"coordinates: {', '.join(str(p) for p in unchecked[:40])}"
              f"{' ...' if len(unchecked) > 40 else ''}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
