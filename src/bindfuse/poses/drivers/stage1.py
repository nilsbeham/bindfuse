#!/usr/bin/env python3
"""
affinity_stage1_driver.py: score a GOOD pre-folded cyclic-peptide pose with Boltz-2's
affinity head, bypassing structure prediction.

Standard Boltz-2 affinity mode self-folds the SMILES ligand and scores THAT (bad) pose;
for our ~80-175-atom NCAA macrocycles the number is meaningless. Instead we take the
Stage-1 "modifications mode" structure (peptide modeled as a protein chain bound to its
receptor) and feed its coordinates straight into the affinity head via boltzina with
skip_run_structure=True. The Stage-2 SMILES defines the ligand's atomic tokenization;
the coordinates come from Stage-1.

Pipeline (reads existing on-disk outputs only, no new Boltz predictions):

  1. Identify the Stage-1 peptide chain by Cα-count closest to len(canonical_seq)
     (NO hardcoded chain letters); all other chains are receptor.
  2. Reconstruct the residue token list + ring bonds from
     affinity_modifications_results.csv (aligned to the Stage-1 structure) and assemble
     the cyclic peptide RDKit mol via smiles_gen.build_atom_map + _apply_ring_bonds.
     Gate: the assembled canonical SMILES must equal the validated Stage-2 SMILES.
  3. Inject the Stage-1 coordinates as a conformer, matching SMILES atoms to CIF atoms
     by name (fuzzy, via smiles_gen.find_atom_in_residue), the ~20-line bridge.
  4. Write a complex mmCIF directly with gemmi: receptor chains as Polymer, the peptide
     as ONE NonPolymer residue named LIG (never UNL) at Stage-1 coords.
  5. parse_mmcif (with LIG registered) -> structure npz; reuse the existing Stage-2
     work_dir manifest/MSA (auto-matches Stage-2 MSA), with empty residue constraints.
  6. predict_affinity(skip_run_structure=True, use_kernels=False) -> affinity json.
     ΔG = -(6 - affinity_pred_value) * 1.364.

Runs under boltzina-env (Python 3.12, boltzina 1.0.1). use_kernels=False is required on
both RTX 2080 (wildcat) and RTX 5090 (bronto, sm_120 lacks triton kernel support).

Does NOT edit Boltz2_predictor.py / smiles_gen.py / detect_cyclization.py /
calculate_rmsd.py, and does NOT use boltzina's CLI or docking machinery.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import pickle
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import gemmi
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds, rdFMCS

# Persist RDKit atom properties (notably the per-atom "name") through pickling. parse_mmcif
# loads the ligand mol from moldir/*.pkl and reads atom.GetProp("name") in parse_ccd_residue;
# RDKit's default pickle flag drops non-default props, so without this the name-join KeyErrors.
# boltzina.preparation used to set this as an import side-effect; it is now set explicitly here
# since that import was dropped (naming moved to _assign_vanilla_atom_names below).
Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
from rdkit.Geometry import Point3D

# ── Project modules (imported read-only) ──────────────────────────────────────
PROJ = Path("/home/nilsbeham/boltz2_project")
sys.path.insert(0, str(PROJ))

import smiles_gen                                        # noqa: E402  (triggers extend_p2smi NCAA injection)
from smiles_gen import (                                 # noqa: E402
    build_atom_map,
    _apply_ring_bonds,
    get_residue_name,
    RingBond,
)
# `smiles_gen.sg` is p2smi.utilities.smilesgen with NCAAs injected at import; its
# `aminodata` is exactly what build_cyclic_smiles reads.
_aminodata = smiles_gen.sg.aminodata
import detect_cyclization as dc                          # noqa: E402
import peptide_caps                                      # noqa: E402  (terminal ACE/NH2 belong to the measured molecule)
import peptide_chain_select as _pcs_caps                 # noqa: E402  (is_cap_residue for the residue register)
from ...core import msa_align                                         # noqa: E402  (the one MSA policy)
from .. import pose_inputs                                       # noqa: E402  (self-contained manifest; no Pose A dependency)
from calculate_rmsd import get_ca_residues               # noqa: E402
from Boltz2_predictor import boltz_to_delta_g            # = -(6 - y) * 1.364   # noqa: E402

# Token filter, imported unconditionally, NOT behind a try/except. There used to be
# an inline `token not in {ACE, NH2}` fallback here, which is a name-only predicate:
# on an import failure it would have silently replaced the real structural test and
# kept every non-residue, building a different molecule with no warning. That is a
# silent substitution of the exact function whose silent-omission bug this driver
# exists downstream of. smiles_gen is already a hard import above, so the fallback
# could never fire anyway: pure risk.
from smiles_gen import _token_has_backbone               # noqa: E402

from Bio.PDB import MMCIFParser                          # noqa: E402

# ── boltzina / boltz ──────────────────────────────────────────────────────────
from boltzina.data.parse.mmcif import parse_mmcif                       # noqa: E402
from boltzina.affinity.predict_affinity import (                       # noqa: E402
    load_boltz2_model,
    predict_affinity,
)
from boltz.main import get_cache_path                                   # noqa: E402
from boltz.data.parse.schema import compute_3d_conformer                # noqa: E402  (vanilla's ETKDG ref-conformer)
from boltz.data.types import (                                         # noqa: E402
    RDKitBoundsConstraint,
    ChiralAtomConstraint,
    StereoBondConstraint,
    PlanarBondConstraint,
    PlanarRing5Constraint,
    PlanarRing6Constraint,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
# RUN_ROOT is the DEFAULT Stage-1 run tree, not the only one. It holds
# stage1_modifications/ (the pose CIFs), boltz_results_<PDB>/ (Pose A's manifest +
# MSA npz) and rmsd_results.csv, and on wildcat it is where results folded on bronto
# are pulled back to. It is a per-MACHINE, per-VINTAGE location: Boltz2_predictor.py
# --mode affinity_modifications writes its CIFs to <proj>/boltz_affinity_run/
# stage1_modifications on whatever machine it runs on, so a copy of this driver on a
# machine that folded locally, or a re-run against a freshly refolded tree, must be
# pointed at that tree instead. Silently reading a stale tree is the dangerous failure:
# the entry scores, reports status=OK, and the ΔG belongs to a pre-rebuild structure.
# Override with --stage1-root; it moves the CIFs, the work dir and the MSA source pool
# together, because a mixed vintage across those three is not a meaningful run.
RUN_ROOT = Path("/home/nilsbeham/Desktop/bronto_results msa 128 new SMILES (improved @ and safty) as well as guarding for interfaces")
MODS_CSV = PROJ / "affinity_modifications_results.csv"
SMI_CSV  = PROJ / "affinity_smiles_results.csv"
CPSET    = PROJ / "CPSet_dataset.csv"
OUT_ROOT = PROJ / "boltz_affinity_stage1_run"
LIG_NAME = "LIG"        # non-UNL ligand residue name (UNL is explicitly skipped)

CACHE   = Path(get_cache_path())
CCD_PKL = CACHE / "ccd.pkl"


# ══════════════════════════════════════════════════════════════════════════════
# CSV helpers
# ══════════════════════════════════════════════════════════════════════════════
def _index_csv(path: Path, key: str = "PDB") -> dict[str, dict]:
    with open(path, newline="") as f:
        return {r[key].strip().upper(): r for r in csv.DictReader(f)}


def _mtime(path: Path) -> str:
    """UTC mtime of `path` as YYYY-MM-DDTHH:MM, or '(missing)'. Vintage provenance."""
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M")
    except OSError:
        return "(missing)"


def default_out_root(stage1_root: Path) -> Path:
    """Per-entry boltzina output root, keyed to the Stage-1 tree being scored.

    The default tree keeps the historical bare OUT_ROOT layout, so a no-flag run
    writes exactly where it always did. Any OTHER tree gets its own subdirectory,
    because the output path is otherwise a pure function of the PDB id: two
    vintages would share one `predictions/<PDB>_stage1/` and, together with a
    leftover affinity json, one vintage's ΔG could be read back and reported for
    the other. The json unlink/exists guard in score_entry is the load-bearing
    half of that fix; this keeps the artifacts themselves separable afterwards.

    Keyed by a hash of the resolved path, not the basename: `stage1_modifications`
    lives under differently-named parents whose basenames can repeat.
    """
    s1 = Path(stage1_root).resolve()
    if s1 == RUN_ROOT.resolve():
        return OUT_ROOT
    tag = hashlib.sha1(str(s1).encode()).hexdigest()[:8]
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in s1.name)[:40]
    return OUT_ROOT / f"tree_{safe}_{tag}"


def stage1_cif(pdb: str, stage1_root: Path) -> Path:
    """Prefer {pdb}_best.cif, fall back to {pdb}_model_0.cif under stage1_root/stage1_modifications."""
    d = stage1_root / "stage1_modifications"
    for n in (f"{pdb}_best.cif", f"{pdb}_model_0.cif"):
        if (d / n).exists():
            return d / n
    raise FileNotFoundError(f"No Stage-1 CIF for {pdb} in {d}")


def stage2_cif(pdb: str, stage2_root: Path) -> Path:
    """Fresh Stage-2 self-fold CIF (vanilla Boltz's OWN affinity pose).

    Coordinate source for the boltzina-vs-vanilla consistency check: instead of the
    Stage-1 predicted pose, read the pose vanilla Boltz produced in its own affinity_smiles
    (self-fold) run, so the affinity head scores the identical coordinates vanilla scored.
    Prefer {pdb}_best.cif, fall back to {pdb}_model_0.cif under stage2_root/stage2_smiles.
    """
    d = stage2_root / "stage2_smiles"
    for n in (f"{pdb}_best.cif", f"{pdb}_model_0.cif"):
        if (d / n).exists():
            return d / n
    raise FileNotFoundError(f"No Stage-2 CIF for {pdb} in {d}")


def experimental_dg(pdb: str, cpset: dict[str, dict]) -> float | None:
    row = cpset.get(pdb.upper())
    if not row:
        return None
    raw = (row.get("Binding affinity (Kcal/mol)") or "").strip()
    try:
        return float(raw)
    except ValueError:
        return None


def read_rmsd_index(stage1_root: Path) -> dict[str, dict]:
    """Index stage1_root/rmsd_results.csv by PDB (uppercased); {} if the file is absent.

    Read-only: provides s1_centroid_distance / s1_rmsd_peptide_shape / binding_mode
    for the output rows. Never re-runs calculate_rmsd. Follows --stage1-root: these
    numbers describe the very poses being scored, so reading them from a different
    tree than the CIFs would annotate one vintage's ΔG with another's geometry.
    """
    path = stage1_root / "rmsd_results.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {r["PDB"].strip().upper(): r for r in csv.DictReader(f)}


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: chain identification (no hardcoded letters)
# ══════════════════════════════════════════════════════════════════════════════
def identify_chains(cif_path: Path, pep_len: int,
                    reported_seq: str | None = None) -> tuple[str, dict[str, int]]:
    """Return (peptide_chain_id, {chain_id: ca_count}).

    When `reported_seq` is supplied the peptide chain is chosen by sequence
    identity against it (`peptide_chain_select.select_peptide_chain`): the only
    check that confirms the coordinates handed to the affinity head are the
    molecule the affinity was measured for.  The Cα-length heuristic below is
    retained only for callers with no reference sequence (the CPSet track).

    The peptide is the chain whose Cα count is closest to the known peptide length;
    all remaining chains are receptor. Mirrors calculate_rmsd.calc_stage1_rmsd's
    Cα-closest-length selection, so it is robust to R/P, A/B and R1/R2 conventions.
    """
    model = next(MMCIFParser(QUIET=True).get_structure("s1", str(cif_path)).get_models())
    chains = list(model.get_chains())
    ca = {c.id: len(get_ca_residues(c)) for c in chains}

    if reported_seq:
        import peptide_chain_select as pcs
        sel = pcs.select_peptide_chain(pcs.sequences_from_biopython_model(model),
                                       reported_seq, pep_len or None)
        if not sel.chain_id:
            raise ValueError(
                f"No chain matches the reported peptide sequence {reported_seq!r} "
                f"({sel.match_status}: {sel.reason}); Cα counts={ca}")
        return sel.chain_id, ca

    cands = [c for c in chains if 0 < ca[c.id] <= max(pep_len * 2, pep_len + 4)]
    if not cands:
        raise ValueError(f"No peptide-sized chain (pep_len={pep_len}); Cα counts={ca}")
    peptide = min(cands, key=lambda c: abs(ca[c.id] - pep_len))
    return peptide.id, ca



def _pep_residues(cif_path, pep_chain_id):
    """Ordered residues of the peptide chain, for injected-coordinate verification."""
    import gemmi
    st = gemmi.read_structure(str(cif_path))
    for ch in st[0]:
        if ch.name == pep_chain_id:
            return list(ch)
    return []

def identify_chains_stage2(cif_path: Path) -> tuple[str, dict[str, int]]:
    """Stage-2 self-fold CIF: the peptide is the single NonPolymer ligand chain.

    Unlike Stage-1 (peptide modeled as a protein chain), a self-folded ligand is written as
    one HETATM residue (e.g. LIG1) with NO polymer Cα trace, so the Cα-closest heuristic
    can't find it. Pick the peptide by hetero flag instead: the chain whose residues are
    all HETATM (and not water), and return Cα counts for the receptor chains (used only to
    order receptors). Requires exactly one such ligand chain.
    """
    model = next(MMCIFParser(QUIET=True).get_structure("s2", str(cif_path)).get_models())
    chains = list(model.get_chains())
    ca = {c.id: len(get_ca_residues(c)) for c in chains}
    pep_ids = []
    for c in chains:
        residues = list(c.get_residues())
        if residues and all(r.id[0].strip() not in ("", "W") for r in residues):
            pep_ids.append(c.id)
    if len(pep_ids) != 1:
        raise ValueError(
            f"expected exactly one NonPolymer ligand chain in Stage-2 CIF, got {pep_ids}; "
            f"Cα counts={ca}"
        )
    return pep_ids[0], ca


# ══════════════════════════════════════════════════════════════════════════════
# Step 2: tokens + ring bonds + cyclic mol  (aligned to the Stage-1 structure)
# ══════════════════════════════════════════════════════════════════════════════
def tokens_and_ring_bonds(mrow: dict) -> tuple[list[str], list, tuple]:
    """Reconstruct (tokens, ring_bonds, caps) from the modifications CSV.

    tokens:      per-residue CCD/one-letter codes, caps (ACE/NH2) filtered out, because
                 the residue assembler links through an N-CA-C(=O) backbone a cap does
                 not have. The cap is reattached after assembly by
                 `peptide_caps.cap_assembled_mol`, so the finished ligand DOES carry it.
    ring_bonds:  RingBond list in the FILTERED token space (positions remapped).
    caps:        (has_n_cap, has_c_cap) from `peptide_caps.caps_from_modifications`,
                 the single source all three pose sources share. A deposited ACE or NH2
                 is part of the molecule the affinity was measured for: stripping an
                 acetyl turns a neutral amide terminus into a charged free amine at the
                 exact end that sits in the pocket.
    """
    seq = mrow["canonical_seq"].strip()
    raw = list(seq)
    for m in json.loads(mrow["modifications_json"] or "[]"):
        raw[m["position"] - 1] = m["ccd"]          # NCAA placeholder -> CCD code

    # Resolve terminal cap placeholders: the upstream modifications pipeline sometimes
    # records an N-terminal acetyl / C-terminal amide cap as a bare 'X' in canonical_seq
    # with no modifications_json entry (Boltz then models it as UNK). Map the terminal
    # X's to their standard cap codes so the existing ACE/NH2 cap filter drops them and
    # the assembled graph matches the cap-free Stage-2 SMILES. Caps only ever sit at the
    # termini (ACE = N-terminus, NH2 = C-terminus); a correctness backstop is the
    # assert_molecule_identity gate, which rejects any wrong mapping. A non-terminal
    # 'X' is a genuinely unresolved residue and is NOT guessed; raise so it is fixed
    # upstream.
    if raw and raw[0] == "X":
        raw[0] = "ACE"
    if raw and raw[-1] == "X":
        raw[-1] = "NH2"
    stray_x = [i + 1 for i, t in enumerate(raw) if t == "X"]
    if stray_x:
        raise ValueError(
            f"unresolved non-terminal residue 'X' at position(s) {stray_x} in "
            f"canonical_seq {seq!r}; fix the upstream modifications CSV (no cap guess)"
        )

    kept = [(i + 1, t) for i, t in enumerate(raw) if _token_has_backbone(t)]
    orig_pos = [p for p, _ in kept]
    tokens   = [t for _, t in kept]
    n = len(tokens)
    old2new = {p: i + 1 for i, p in enumerate(orig_pos)}

    btype = mrow["p2smi_label"].strip()
    if btype == "HT":
        ring_bonds = [RingBond(1, "N", n, "C", "HT")]
    else:
        ring_bonds = []
        for bc in json.loads(mrow["bond_constraints_json"] or "[]"):
            p1 = old2new.get(bc["atom1_res"])
            a1 = bc["atom1_name"]
            p2 = old2new.get(bc["atom2_res"])
            a2 = bc["atom2_name"]
            if btype == "SS":
                ring_bonds.append(RingBond(p1, a1, p2, a2, "SS"))
            elif btype == "SCSC":
                ring_bonds.append(RingBond(p1, a1, p2, a2, "SCSC"))
            elif btype == "SCNT":
                ring_bonds.append(RingBond(p1, a1, 1, "N", "SCNT"))
            elif btype == "SCCT":
                ring_bonds.append(RingBond(p1, a1, n, "C", "SCCT"))
            else:
                raise ValueError(f"Unknown bond_type {btype!r}")
    # Derived from canonical_seq + modifications, NOT from the local `raw` list:
    # `raw` has already had its terminal cap placeholders resolved positionally,
    # so reading it back would re-derive the answer a second way. One source.
    caps = peptide_caps.caps_from_modifications(
        seq, json.loads(mrow["modifications_json"] or "[]"))
    return tokens, ring_bonds, caps


# ── Canonical atom-ordering fix ───────────────────────────────────────────────
# KEEP IN SYNC with the identical helper in affinity_experimental_driver.py
# (imported by ppikb_boltzina_pipeline.py via build_mol). See FINDINGS_residual_audit.md.
def _assert_stereo_preserved(mol, new, old2new):
    """Guard the chirality-BLIND substructure retry inside _canonical_atom_order.

    The retry (useChirality=False) accepts ANY valid graph isomorphism, including one that
    pairs a stereocentre with its mirror partner. On the `assembled` path that is harmless:
    no conformer exists yet, so nothing but the (already canonical) tags of `new` survives.
    But callers that canonicalize a mol which ALREADY carries a conformer (the ppikb
    fallback path, see _canonicalize_experimental_mol) replay coordinates through this
    mapping, and a chirality-blind pairing would then hand the wrong coordinates to a
    stereocentre. The bound pose itself still looks fine (bond lengths are preserved under
    any isomorphism, so the existing _BOND_MIN/_BOND_MAX sanity check cannot see it), but
    the ligand's independent ETKDG reference conformer (reference_conformer_mol -> ref_pos,
    a feature the model consumes) would be generated for the wrong diastereomer. That is a
    silent scientific error, not a crash.

    So: replay the coordinates onto `new` using this very mapping, re-derive chirality from
    that 3D geometry, and require it to agree atom-for-atom with the tags `new` carries from
    the canonical-SMILES parse. Any disagreement means the blind match mispaired a
    stereocentre -> raise rather than score a mis-stereo ligand. No-op when `mol` has no
    conformer (this driver's only caller, build_mol, is such a case), so nothing here
    changes; the helper is carried to keep the two copies identical.
    """
    if mol.GetNumConformers() == 0:
        return
    probe = Chem.Mol(new)
    probe.RemoveAllConformers()
    src = mol.GetConformer()
    conf = Chem.Conformer(probe.GetNumAtoms())
    for old_idx, new_idx in enumerate(old2new):
        conf.SetAtomPosition(new_idx, src.GetAtomPosition(old_idx))
    probe.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(probe)
    bad = [(i, str(new.GetAtomWithIdx(i).GetChiralTag()),
            str(probe.GetAtomWithIdx(i).GetChiralTag()))
           for i in range(new.GetNumAtoms())
           if new.GetAtomWithIdx(i).GetChiralTag()
           != probe.GetAtomWithIdx(i).GetChiralTag()]
    if bad:
        detail = "; ".join(f"atom {i}: canonical {a} vs 3D {b}" for i, a, b in bad[:5])
        raise ValueError(
            f"canonical round-trip: chirality-blind atom match disagrees with the "
            f"geometry at {len(bad)} stereocentre(s): the mapping would attach "
            f"coordinates to the wrong stereocentre ({detail})")


def _canonical_atom_order(mol, atom_map):
    """Reparse the mol via MolFromSmiles(canonical SMILES) so its raw RDKit chirality tags
    match vanilla Boltz's own construction convention.

    boltzina's featurizer reads the ligand's raw per-atom chiral tag (CW/CCW) directly
    (boltz featurizerv2 process_atom_features -> ref_chirality), and that tag is defined
    relative to each atom's neighbour ordering. smiles_gen.build_atom_map yields a valid but
    DIFFERENT atom ordering than vanilla's MolFromSmiles(standardize(smiles)), so the raw
    tags disagree at several stereocentres for the SAME molecule (identical isomeric SMILES),
    feeding the model flipped chirality features (see FINDINGS_residual_audit.md).
    Round-tripping through the canonical SMILES reproduces vanilla's exact MolFromSmiles
    atom ordering and tags (verified: 0 tag diffs on the test entries). Chem.RenumberAtoms is
    NOT sufficient: it preserves physical chirality but re-derives raw tags that still differ
    from a fresh parse. atom_map is remapped so it stays valid for the new atom order (the
    drivers currently discard it, but the build_mol contract stays honest).

    NOTE: ppikb_boltzina_pipeline._canonicalize_experimental_mol depends on the remap being
    literally `old2new[idx]`, passing an identity atom_map to recover that permutation and
    replay a conformer through it. If this is ever reworked (e.g. to Chem.RenumberAtoms),
    fix that caller too; it re-verifies bijectivity, but not the semantics.
    """
    smi = Chem.MolToSmiles(mol)                        # canonical isomeric SMILES
    new = Chem.MolFromSmiles(smi)
    if new is None:
        raise ValueError(f"canonical round-trip failed to reparse ligand SMILES {smi!r}")
    if new.GetNumAtoms() != mol.GetNumAtoms():
        raise ValueError("canonical round-trip changed the heavy-atom count")
    old2new = new.GetSubstructMatch(mol, useChirality=True)   # old2new[i] = new idx of old atom i
    if len(old2new) != mol.GetNumAtoms():
        old2new = new.GetSubstructMatch(mol, useChirality=False)
        if len(old2new) == mol.GetNumAtoms():
            # A chirality-blind match may pair a stereocentre with its mirror partner;
            # that is only detectable against the geometry. See _assert_stereo_preserved.
            _assert_stereo_preserved(mol, new, old2new)
    if len(old2new) != mol.GetNumAtoms():
        raise ValueError("canonical round-trip: could not remap atom indices onto the reparsed mol")
    atom_map = {pos: {nm: old2new[idx] for nm, idx in d.items()} for pos, d in atom_map.items()}
    return new, atom_map


def build_mol(tokens: list[str], ring_bonds: list):
    """Assemble the cyclic peptide mol + atom_map (mirrors build_cyclic_smiles 1005-1014).

    The assembled mol is reparsed to canonical (MolFromSmiles) atom order so its raw chirality
    tags match vanilla Boltz's convention; see _canonical_atom_order.
    """
    names = [get_residue_name(t) for t in tokens]
    smis  = [_aminodata[name]["SMILES"] for name in names]
    atom_map, rwmol = build_atom_map(names, smis)          # {pos: {atom_name: idx}}
    _apply_ring_bonds(rwmol, atom_map, ring_bonds, len(tokens))
    Chem.SanitizeMol(rwmol)
    return _canonical_atom_order(rwmol.GetMol(), atom_map)


# ── Reference-conformer fix ───────────────────────────────────────────────────
# KEEP IN SYNC with the identical helper in affinity_experimental_driver.py
# (imported by ppikb_boltzina_pipeline.py). See FINDINGS_sinputs_trace.md.
def reference_conformer_mol(mol):
    """Return a copy of `mol` carrying ONE independent ETKDG *reference* conformer.

    boltzina's featurizer reads the ligand's `ref_pos` (the unbound reference shape that
    feeds s_inputs) from the mol's conformer, and picks *randomly* among whatever
    conformers the mol has (boltz featurizerv2 process_atom_features). Our drivers attach
    only the injected binding pose, so `ref_pos` wrongly became the bound pose, telling
    the model the ligand's resting shape IS the pose (zero strain), which systematically
    inflated predicted binding favorability (~2.5 kcal/mol; see FINDINGS_sinputs_trace.md).

    The pose itself reaches the affinity head via the complex-CIF coordinates (structure
    npz), NOT via this mol's conformer, so the mol handed to boltzina as `extra_mols` must
    carry a *pose-independent* reference conformer instead. We generate it exactly the way
    vanilla Boltz does for a SMILES ligand: AddHs -> compute_3d_conformer (ETKDGv3, with
    the same random-coords fallback for hard macrocycles) -> RemoveHs, so `ref_pos` is a
    canonical unbound geometry rather than the pose. Returning a mol with EXACTLY ONE
    conformer also makes the featurizer's random conformer pick unambiguous (only the
    reference exists). Heavy-atom order, names and PDBResidueInfo are preserved, so the
    featurizer's name-based atom mapping and the structure npz stay consistent.
    """
    ref = Chem.Mol(mol)                       # copy: preserves atom order / names / bonds
    ref.RemoveAllConformers()                 # drop the injected pose
    ref_h = AllChem.AddHs(ref)                # vanilla adds Hs before embedding (schema.py:1293)
    ok = compute_3d_conformer(ref_h)          # ETKDGv3 (+ UFF), random-coords fallback inside
    ref = AllChem.RemoveHs(ref_h, sanitize=False)
    if not ok or ref.GetNumConformers() == 0:
        raise ValueError("failed to generate an ETKDG reference conformer for the ligand")
    return ref


# ── Atom-naming fix ───────────────────────────────────────────────────────────
# CANONICAL COPY. KEEP IN SYNC with the identical helper in affinity_experimental_driver.py
# (imported by ppikb_boltzina_pipeline.py). See REPORT_post_atomname_fix.md.
def _assign_vanilla_atom_names(mol):
    """Name ligand heavy atoms EXACTLY as vanilla Boltz does for a SMILES ligand.

    The affinity model CONSUMES the per-atom name one-hot `ref_atom_name_chars` directly
    (boltz encodersv2.py:319-325), so the literal atom-name strings are a real input
    feature, not bookkeeping. Vanilla names atoms `Symbol + CanonicalRankAtoms + 1` with
    the ranking computed on the H-ADDED mol (boltz schema.py:1293-1306). boltzina's
    `_assign_pdb_atom_names` uses the same formula but ranks the HEAVY-ATOM-only mol, so it
    produces different canonical indices -> different names at EVERY atom -> a systematic
    ~0.6 kcal/mol offset vs vanilla for the identical pose. (Root-caused after the
    reference-conformer and chirality fixes: an engine-faithfulness diagnostic showed
    boltzina reproduces vanilla to the noise floor on vanilla's own inputs, and a field
    ablation isolated the name feature as the sole systematic divergence: charge/element
    match, chirality is computed-but-never-consumed. See REPORT_post_atomname_fix.md.)

    Fix: add Hs on a copy, rank THAT graph, and name the heavy atoms by those ranks,
    reproducing vanilla's names 100% on the consistency set. AddHs appends Hs after the
    heavy atoms, so heavy-atom indices 0..N-1 are preserved and `order[i]` is atom i's rank.
    Sets both the RDKit `name` prop (the featurizer's name-join / `ref_atom_name_chars`
    source) and PDBResidueInfo, mirroring the replaced `_assign_pdb_atom_names`.
    """
    mh = AllChem.AddHs(mol)                          # copy; heavy-atom indices preserved
    order = list(AllChem.CanonicalRankAtoms(mh))     # rank over the H-added graph (vanilla convention)
    for i, atom in enumerate(mol.GetAtoms()):
        name = atom.GetSymbol().upper() + str(order[i] + 1)
        if len(name) > 4:
            raise ValueError(f"atom name too long (>4 chars): {name!r} (very large ligand)")
        atom.SetProp("name", name)
        info = atom.GetPDBResidueInfo() or Chem.AtomPDBResidueInfo()
        info.SetName(name.rjust(4))
        info.SetResidueName("UNL")
        info.SetResidueNumber(1)
        info.SetChainId("A")
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)
    return mol


class StaleMoleculeReference(Exception):
    """The canonical SMILES record was written by an older molecule builder.

    Not a defect in this driver: the ligand it just built disagrees with the
    record because the record is out of date, not because the reconstruction is
    wrong. Callers treat it as a data condition and keep scoring.
    """


# CANONICAL COPY. KEEP IN SYNC with the identical function in
# affinity_experimental_driver.py.
def assert_molecule_identity(mol, srow: dict) -> str:
    """Gate: the reconstructed ligand must equal the canonical SMILES record.

    WHAT THIS COMPARES, AND WHY IT IS NOT CIRCULAR
    ----------------------------------------------
    `srow` comes from affinity_smiles_results.csv, whose `source` column reads
    'smiles_gen'. That record is smiles_gen's own validated output, derived from
    the DEPOSITED STRUCTURE: detect_cyclization -> _tokens_from_cif ->
    remapped seq_pos -> _ring_bonds_from_det. The mol argument arrives by a
    different route: the tabular record, via canonical_seq + modifications_json
    + bond_constraints_json out of the modifications CSV.

    The two are independent in their INPUTS ONLY. Both sides then run the same
    build_atom_map -> _apply_ring_bonds -> cap_assembled_mol chemistry, and the
    cap flags on both sides come from the same caps_from_modifications call on
    the same tabular record, so the cap portion has zero independence, and a
    bug in the shared assembler yields agreement on both sides. This gate asks
    whether the tabular and structural records describe the same molecule. It
    does NOT validate the assembler.

    Do NOT "simplify" this by rebuilding the reference from the driver's own
    tokens/ring_bonds via smiles_gen.build_cyclic_smiles. build_mol and
    build_cyclic_smiles share build_atom_map and _apply_ring_bonds, so that
    compares a computation against itself: measured over the CPSet set, it
    agrees on 147 of 147 entries and 0 disagree. It cannot fail, and a gate that
    cannot fail is worse than no gate: it reads as protection that is not there.

    WHY THE VERSION STAMP EXISTS
    ----------------------------
    A mismatch used to have two indistinguishable causes. Either the driver's
    reconstruction is wrong (a real bug), or the canonical molecule legitimately
    changed and the CSV predates it (a stale artifact). Conflating them meant a
    molecule-level fix took both drivers down with 39 identical-looking
    "reconstruction diverged" errors that said nothing about Poses B and C. The
    stamp separates the two so this driver stops failing for reasons that are
    not about it. Note the record is Pose A's fold INPUT, not its output; the
    reference has never been Pose A's prediction, and this does not change that.

    Returns a provenance verdict for the results CSV; raises on a real mismatch.
    """
    # Only an OK record is a usable reference. `score_entry` selects on the
    # MODIFICATIONS csv and never reads this status, so without this an entry
    # smiles_gen itself rejected still reaches the comparison: 4WVU is
    # INVALID_SMILES ("MW mismatch ... Formula mismatch") yet reconstructs
    # exactly, so it would PASS; 7K2P is ERROR with an empty smiles cell, and
    # Chem.CanonSmiles("") returns "" without raising, so it would read as a
    # mere version difference. Neither is a verification.
    rec_status = (srow.get("status") or "").strip()
    if rec_status != "OK" or not (srow.get("smiles") or "").strip():
        raise ValueError(
            f"canonical SMILES record is not usable as a reference "
            f"(status={rec_status or 'missing'}, "
            f"smiles={'empty' if not (srow.get('smiles') or '').strip() else 'present'}); "
            "the molecule cannot be verified against a record the builder rejected"
        )
    gen = Chem.CanonSmiles(Chem.MolToSmiles(mol))
    ref = Chem.CanonSmiles((srow.get("smiles") or "").strip())
    rec_ver = (srow.get("builder_version") or "").strip()
    cur_ver = smiles_gen.MOLECULE_BUILDER_VERSION
    if gen == ref:
        # Agreement is authoritative regardless of vintage: an older builder that
        # happens to produce the same graph for this entry IS the same molecule.
        return "CURRENT" if rec_ver == cur_ver else "OK_OLDER_BUILDER"
    if rec_ver != cur_ver:
        raise StaleMoleculeReference(
            f"canonical SMILES record was built by {rec_ver or '(unstamped, pre-versioning)'} "
            f"but this build is {cur_ver}; the molecule changed since the record was "
            f"written, so the record (and any Pose A number folded from it) is stale.\n"
            f"    gen: {gen}\n    ref: {ref}"
        )
    raise ValueError(
        "Reconstructed SMILES != canonical SMILES record at the SAME builder version "
        f"({cur_ver}): the two derivations genuinely disagree:\n"
        f"    gen: {gen}\n    ref: {ref}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Step 3: conformer injection (naming-independent graph match)
# ══════════════════════════════════════════════════════════════════════════════
# We transfer Stage-1 coordinates by graph isomorphism, NOT by atom name: p2smi-derived
# names (atom_map / find_atom_in_residue) disagree with the CCD names Boltz writes for
# NCAAs (e.g. CG1/OG2 vs CG2/OG1, extra N-methyls), and _local_atom_names leaves some
# NCAA side-chain atoms unnamed. Building a mol from the Stage-1 peptide-chain coords +
# perceived connectivity and matching our assembled (correctly-bonded) mol onto it maps
# every atom unambiguously, and a cap-free mol matches cleanly as a subgraph of a
# cap-containing Stage-1 chain, so caps need no special handling.
_BOND_MIN, _BOND_MAX = 0.7, 2.2          # Å sanity window for a heavy–heavy bond


def _generic(m):
    """Bond-order/aromaticity-agnostic copy for pure-connectivity substructure matching."""
    m = Chem.RWMol(m)
    for b in m.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
    for a in m.GetAtoms():
        a.SetNoImplicit(True)
        a.SetFormalCharge(0)
        a.SetIsAromatic(False)
    g = m.GetMol()
    g.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(g)
    return g


def _cif_peptide_mol(cif_path: Path, pep_chain_id: str):
    """Mol of the Stage-1 peptide chain: CIF atoms (+coords) with perceived bonds."""
    atoms = dc.parse_atom_site(Path(cif_path).read_text(), pep_chain_id)   # TEXT, auth chain
    rw = Chem.RWMol()
    conf = Chem.Conformer(len(atoms))
    for i, a in enumerate(atoms):
        el = a.element.strip()
        el = el[:1].upper() + el[1:].lower()   # CIF "CL"/"BR"/"SE" -> RDKit "Cl"/"Br"/"Se"
        rw.AddAtom(Chem.Atom(el))
        conf.SetAtomPosition(i, Point3D(float(a.x), float(a.y), float(a.z)))
    cm = rw.GetMol()
    cm.AddConformer(conf)
    rdDetermineBonds.DetermineConnectivity(cm)
    return cm


def _match_atoms(qmol, tmol) -> list:
    """Partial map q-atom -> t-atom (list of len qmol.NumAtoms, None where unmatched).

    Exact bond-agnostic subgraph match when possible; otherwise the maximum common
    substructure, which covers all but the few atoms where the Stage-1 structure's
    perceived connectivity differs (the ring-closure region: disulfide / side-chain
    cross-links are often perceived onto a slightly different atom in a predicted pose).
    The remainder is finished geometrically by the caller.
    """
    q, t = _generic(qmol), _generic(tmol)
    mapping: list = [None] * qmol.GetNumAtoms()
    m = t.GetSubstructMatch(q, useChirality=False)
    if len(m) == qmol.GetNumAtoms():
        return list(m)
    res = rdFMCS.FindMCS(
        [q, t],
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareAny,
        ringMatchesRingOnly=False, completeRingsOnly=False,
        matchValences=False, timeout=30,
    )
    patt = Chem.MolFromSmarts(res.smartsString) if res.smartsString else None
    if patt is not None:
        qm = q.GetSubstructMatch(patt)
        tm = t.GetSubstructMatch(patt)
        for p_idx in range(min(len(qm), len(tm))):
            mapping[qm[p_idx]] = tm[p_idx]
    return mapping


def inject_conformer(mol, cif_path: Path, pep_chain_id: str):
    """Set a conformer on `mol` from Stage-1 coordinates.

    (a) graph-match the bulk of the molecule onto the CIF peptide chain; (b) fill any
    atoms the match left out (cross-link region) geometrically: each is bonded to
    already-placed atoms, so its partner is the unconsumed same-element CIF atom at bond
    distance from those placed neighbours.
    """
    cm = _cif_peptide_mol(cif_path, pep_chain_id)
    src = cm.GetConformer()
    mapping = _match_atoms(mol, cm)

    conf = Chem.Conformer(mol.GetNumAtoms())
    placed: dict[int, np.ndarray] = {}
    consumed: set[int] = set()
    for q_idx, t_idx in enumerate(mapping):
        if t_idx is not None:
            p = src.GetAtomPosition(t_idx)
            conf.SetAtomPosition(q_idx, p)
            placed[q_idx] = np.array([p.x, p.y, p.z])
            consumed.add(t_idx)

    cif_pool = [(cm.GetAtomWithIdx(i).GetSymbol(),
                 np.array([src.GetAtomPosition(i).x, src.GetAtomPosition(i).y,
                           src.GetAtomPosition(i).z]))
                for i in range(cm.GetNumAtoms()) if i not in consumed]
    unplaced = [i for i in range(mol.GetNumAtoms()) if i not in placed]
    progress = True
    while unplaced and progress:
        progress = False
        for u in list(unplaced):
            sym = mol.GetAtomWithIdx(u).GetSymbol()
            pnb = [placed[n.GetIdx()] for n in mol.GetAtomWithIdx(u).GetNeighbors()
                   if n.GetIdx() in placed]
            if not pnb:
                continue
            best_k, best_score = None, 1e18
            for k, (elem, coord) in enumerate(cif_pool):
                if elem.upper() != sym.upper():
                    continue
                d = [float(np.linalg.norm(coord - pc)) for pc in pnb]
                # bonded to at least one placed neighbour at normal distance (a
                # stretched cross-link bond to another neighbour may be far)
                if min(d) > _BOND_MIN and min(d) < _BOND_MAX and min(d) < best_score:
                    best_k, best_score = k, min(d)
            if best_k is not None:
                coord = cif_pool.pop(best_k)[1]
                conf.SetAtomPosition(u, Point3D(*map(float, coord)))
                placed[u] = coord
                unplaced.remove(u)
                progress = True

    # Last resort for a stranded carboxyl oxygen: Boltz omits the second O of a free
    # C-terminal (or side-chain) –C(=O)OH from its Stage-1 CIF, so that O has no source
    # atom to copy from. The carboxyl C and its other substituents are already placed,
    # so synthesize the O in the carboxylate plane (~1.36 Å from C, opposite the bisector
    # of the C's other two placed neighbours). This keeps the chemically-correct free acid
    # rather than deleting it. Only fires for a genuine carboxyl, so non-carboxyl
    # mismatches still raise below.
    _CO_BOND = 1.36
    for u in list(unplaced):
        a = mol.GetAtomWithIdx(u)
        if a.GetSymbol() != "O":
            continue
        cnb = [n for n in a.GetNeighbors()
               if n.GetIdx() in placed and n.GetSymbol() == "C"]
        if not cnb:
            continue
        c = cnb[0]
        other = [n.GetIdx() for n in c.GetNeighbors()
                 if n.GetIdx() != u and n.GetIdx() in placed]
        if len(other) < 2 or not any(
                mol.GetAtomWithIdx(i).GetSymbol() == "O" for i in other):
            continue
        cpos = placed[c.GetIdx()]
        dirs = [placed[i] - cpos for i in other]
        dirs = [d / np.linalg.norm(d) for d in dirs if np.linalg.norm(d) > 1e-6]
        bis = np.sum(dirs, axis=0)
        if np.linalg.norm(bis) < 1e-6:
            continue
        newpos = cpos - _CO_BOND * bis / np.linalg.norm(bis)
        conf.SetAtomPosition(u, Point3D(*map(float, newpos)))
        placed[u] = newpos
        unplaced.remove(u)

    if unplaced:
        q_elems = sorted(mol.GetAtomWithIdx(i).GetSymbol() for i in unplaced)
        rem_elems = sorted(e for e, _ in cif_pool)
        raise ValueError(
            f"could not place {len(unplaced)} atom(s) {q_elems} for chain {pep_chain_id} "
            f"(remaining Stage-1 atoms {rem_elems or 'none'}); likely a Stage-1 vs "
            f"Stage-2 atom-identity discrepancy at a cross-link/terminus"
        )
    mol.AddConformer(conf, assignId=True)
    c = mol.GetConformer()
    for b in mol.GetBonds():
        d = (c.GetAtomPosition(b.GetBeginAtomIdx()) - c.GetAtomPosition(b.GetEndAtomIdx())).Length()
        if not (_BOND_MIN < d < _BOND_MAX):
            raise ValueError(f"non-physical bond length {d:.2f} Å after coordinate transfer")
    _assign_vanilla_atom_names(mol)        # vanilla-convention names (ref_atom_name_chars feature)
    return mol


# ══════════════════════════════════════════════════════════════════════════════
# Step 4: complex mmCIF (gemmi direct, no maxit)
# ══════════════════════════════════════════════════════════════════════════════
def _copy_chain(src: gemmi.Chain) -> gemmi.Chain:
    ch = gemmi.Chain(src.name)
    for res in src:
        nr = gemmi.Residue()
        nr.name = res.name
        nr.seqid = res.seqid
        nr.het_flag = res.het_flag or "A"
        for at in res:
            na = gemmi.Atom()
            na.name = at.name
            na.element = at.element
            na.pos = at.pos
            na.occ = at.occ
            na.b_iso = at.b_iso
            nr.add_atom(na)
        ch.add_residue(nr)
    return ch


def order_receptors(receptor_ids: list[str], ca: dict[str, int],
                    manifest_protein_nres: list[int]) -> list[str]:
    """Order receptor chains to match the manifest record's protein-chain order."""
    remaining = list(receptor_ids)
    ordered: list[str] = []
    for nres in manifest_protein_nres:
        best = min(remaining, key=lambda c: abs(ca[c] - nres))
        ordered.append(best)
        remaining.remove(best)
    return ordered + remaining


def write_complex_cif(stage1_cif_path: Path, pep_chain_id: str,
                      receptor_order: list[str], mol, out_path: Path) -> None:
    src_model = gemmi.read_structure(str(stage1_cif_path))[0]
    src_by_name = {ch.name: ch for ch in src_model}

    st = gemmi.Structure()
    st.name = "complex"
    nm = gemmi.Model("1")
    for cid in receptor_order:
        nm.add_chain(_copy_chain(src_by_name[cid]))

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
    st.setup_entities()                 # receptor -> Polymer, LIG -> NonPolymer
    # gemmi does NOT derive entity_poly_seq from coordinates; populate it so that
    # parse_mmcif's align_sequence_to_polymer has a sequence to align against.
    # (iterate st[0], not nm; add_model copies the model.)
    for ch in st[0]:
        poly = ch.get_polymer()
        if len(poly) == 0:
            continue
        ent = st.get_entity_of(poly)
        if ent is not None and not list(ent.full_sequence):
            ent.full_sequence = [r.name for r in poly]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(out_path))


# ══════════════════════════════════════════════════════════════════════════════
# Step 5 helpers: boltzina inputs
# ══════════════════════════════════════════════════════════════════════════════
def load_ccd() -> dict:
    with open(CCD_PKL, "rb") as f:
        ccd = pickle.load(f)
    ccd.pop(LIG_NAME, None)
    return ccd


def write_empty_constraints(path: Path) -> None:
    """Empty ResidueConstraints npz (our ligand indexing differs from Stage-2's;
    under skip_run_structure the diffusion guidance that consumes constraints never runs)."""
    np.savez_compressed(
        str(path),
        rdkit_bounds_constraints=np.array([], dtype=RDKitBoundsConstraint),
        chiral_atom_constraints=np.array([], dtype=ChiralAtomConstraint),
        stereo_bond_constraints=np.array([], dtype=StereoBondConstraint),
        planar_bond_constraints=np.array([], dtype=PlanarBondConstraint),
        planar_ring_5_constraints=np.array([], dtype=PlanarRing5Constraint),
        planar_ring_6_constraints=np.array([], dtype=PlanarRing6Constraint),
    )


def assert_parsed_ligand(parsed, mol, pdb: str) -> None:
    """Verify exactly one NonPolymer LIG chain with the full atom count."""
    from boltz.data import const
    data = parsed.data
    nonpoly = [c for c in data.chains
               if c["mol_type"] == const.chain_type_ids["NONPOLYMER"]]
    assert len(nonpoly) == 1, f"{pdb}: expected 1 NonPolymer chain, got {len(nonpoly)}"
    c = nonpoly[0]
    n_atoms = int(c["atom_num"])
    assert n_atoms == mol.GetNumAtoms(), (
        f"{pdb}: ligand atoms {n_atoms} != mol atoms {mol.GetNumAtoms()}"
    )
    names = {str(c["name"]).upper() for c in data.chains}
    assert "UNL" not in names, f"{pdb}: ligand registered as UNL (would be skipped)"


# ══════════════════════════════════════════════════════════════════════════════
# Vanilla-Boltz reference (Stage-2 self-fold): the consistency-check comparison point
# ══════════════════════════════════════════════════════════════════════════════
def vanilla_ref_dgs(stage2_root: Path, pdb: str) -> dict:
    """Vanilla Boltz's own affinity ΔGs for its self-folded Stage-2 pose.

    Read from the affinity_{pdb}.json that Boltz2_predictor.py's affinity_smiles run wrote
    for this same pose, converted with the identical boltz_to_delta_g so the numbers are
    directly comparable to the boltzina skip_run_structure result. {} if the JSON is absent.
    """
    p = stage2_root / f"boltz_results_{pdb}" / "predictions" / pdb / f"affinity_{pdb}.json"
    if not p.exists():
        return {}
    a = json.load(open(p))
    return {
        "vanilla_ensemble_dg": boltz_to_delta_g(float(a["affinity_pred_value"])),
        "vanilla_model1_dg":   boltz_to_delta_g(float(a["affinity_pred_value1"])),
        "vanilla_model2_dg":   boltz_to_delta_g(float(a["affinity_pred_value2"])),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Per-entry driver
# ══════════════════════════════════════════════════════════════════════════════
def score_entry(pdb: str, mods: dict, smis: dict, model=None,
                pose_source: str = "stage1", stage2_root: "Path | None" = None,
                out_root_override: "Path | None" = None,
                stage1_root: "Path | None" = None) -> dict:
    """Score one entry. Returns a result-row dict (status='OK' or 'ERROR'/'SKIP').

    pose_source selects the coordinate source: 'stage1' (default) injects the Stage-1
    predicted pose; 'stage2' injects vanilla Boltz's OWN self-folded Stage-2 pose (from
    stage2_root/stage2_smiles), for the boltzina-vs-vanilla consistency check. In 'stage2'
    mode the vanilla_*_dg / delta_*_dg columns are filled from that run's own affinity JSON.

    stage1_root overrides the Stage-1 run tree (default RUN_ROOT): the pose CIF, the
    Pose A work dir and the MSA source pool all come from it, so they cannot drift apart.
    """
    pdb = pdb.upper()
    s1_root = stage1_root or RUN_ROOT
    res = {
        "pdb": pdb, "bond_type": "", "experimental_dg": "",
        "ensemble_dg": "", "ensemble_confidence": "",
        "model1_dg": "", "model1_confidence": "",
        "model2_dg": "", "model2_confidence": "",
        "vanilla_ensemble_dg": "", "vanilla_model1_dg": "", "vanilla_model2_dg": "",
        "delta_ensemble_dg": "", "delta_model1_dg": "", "delta_model2_dg": "",
        "s1_centroid_distance": "", "s1_rmsd_peptide_shape": "", "binding_mode": "",
        "n_atoms": "", "backbone_atoms_checked": "",
        "status": "ERROR", "error_message": "",
    }
    mrow = mods.get(pdb)
    srow = smis.get(pdb)
    if mrow is None or srow is None:
        res["error_message"] = "missing modifications/smiles CSV row"
        return res
    if mrow.get("status", "").strip() != "OK":
        res["status"] = "SKIP"
        res["error_message"] = f"modifications status={mrow.get('status')}"
        return res
    res["bond_type"] = mrow["p2smi_label"].strip()

    try:
        pep_len = len(mrow["canonical_seq"].strip())
        # coordinate source: Stage-1 predicted pose (default) vs. vanilla Boltz's own
        # self-folded Stage-2 pose (consistency check). Only the CIF + chain identification
        # + work_dir differ; mol assembly, SMILES gate, injection and scoring are shared.
        if pose_source == "stage2":
            if stage2_root is None:
                raise ValueError("pose_source='stage2' requires stage2_root")
            cif = stage2_cif(pdb, stage2_root)
            pep_id, ca = identify_chains_stage2(cif)
            receptor_ids = [c for c in ca if c != pep_id and ca[c] > 0]
            work = stage2_root / f"boltz_results_{pdb}"
            out_root = out_root_override or (stage2_root / "boltzina_rescore")
            rec_id = f"{pdb}_stage2"
        else:
            cif = stage1_cif(pdb, s1_root)
            pep_id, ca = identify_chains(cif, pep_len)
            receptor_ids = [c for c in ca if c != pep_id]
            work = s1_root / f"boltz_results_{pdb}"
            out_root = out_root_override or default_out_root(s1_root)
            rec_id = f"{pdb}_stage1"

        tokens, ring_bonds, (_n_cap, _c_cap) = tokens_and_ring_bonds(mrow)
        mol, _atom_map = build_mol(tokens, ring_bonds)
        # A deposited terminal cap is part of the measured molecule, so it must be
        # in the ligand before the Stage-2 gate compares graphs: Pose A now folds
        # a CAPPED SMILES, and an uncapped mol here would fail the gate rather
        # than silently diverge. Capping is graph-only; the coordinates arrive
        # with inject_conformer below, from the cap atoms in the pose CIF.
        # _atom_map is REBOUND: an amide C-cap deletes the carboxyl -OH and
        # shifts every index above it, and the pre-cap map is handed to
        # assert_injection_matches_deposited below.
        mol, _n_cap_atoms, _atom_map = peptide_caps.cap_assembled_mol(
            mol, _atom_map, len(tokens), ring_bonds, _n_cap, _c_cap)
        # A stale canonical record is a fact about the CSV, not about this
        # driver, so it must not abort an entry whose own reconstruction is
        # sound. It IS recorded per-row: `stage2_ref` is the only thing standing
        # between a stale run and someone tabulating Pose A (folded from the old
        # molecule) against Pose B (scoring the new one).
        #
        # Pose B carries an extra hazard Pose C does not: its POSE also comes
        # from a fold of the old molecule, so on a stale record the Stage-1 CIF
        # may physically lack atoms the ligand now has (a cap is the current
        # case). Those entries fail below in inject_conformer with a specific
        # missing-atom error, which is the correct and informative outcome.
        try:
            res["stage2_ref"] = assert_molecule_identity(mol, srow)
        except StaleMoleculeReference as exc:
            res["stage2_ref"] = "STALE"
            print(f"  [{pdb}] STALE canonical SMILES record; scoring anyway, "
                  f"Pose A is NOT comparable for this entry: {exc}")
        mol = inject_conformer(mol, cif, pep_id)
        # inject_conformer's graph match is element-only and bond-agnostic, so it
        # can swap a terminal carboxyl C with that residue's CB (isomorphic once
        # OXT is absent) while leaving every bond length correct. The pose CIF is
        # ground truth: injected backbone atoms are copies and must land exactly.
        # The pose here is a PREDICTED structure, which models every residue of
        # canonical_seq, so token position maps positionally onto its residues.
        # The return value is the number of backbone atoms actually compared, and it
        # is RECORDED, not discarded. This guard skips any residue where either side
        # fails to name a complete N/CA/C/O, so it can silently degrade to checking
        # nothing while still "passing": the run notes record 11 Pose C entries that
        # went from checking 8-28 atoms to 0 that way. Deleting a removed leaving
        # group's entry in _adjust_atom_map (2026-08-05) makes the covered set newly
        # variable, so a run where this collapses toward 0 has to be visible in the
        # artifact rather than inferable only from a log nobody kept.
        import peptide_completion as _pcomp
        res["backbone_atoms_checked"] = _pcomp.assert_injection_matches_deposited(
            # Cap-filtered for the same reason as the experimental driver: `tokens`
            # is cap-free, so a cap residue in the pose CIF would shift the register.
            mol, _atom_map,
            {i + 1: r for i, r in enumerate(
                r for r in _pep_residues(cif, pep_id)
                if not _pcs_caps.is_cap_residue(r.name))},
            tokens=tokens)
        _pcomp.assert_stereo_matches_coordinates(mol)
        res["n_atoms"] = mol.GetNumAtoms()

        # Manifest record. Pose A's is REUSED when present, so historical numbers
        # stay bit-identical, but it is no longer REQUIRED: 38 of 168 CPSet entries
        # have no Pose A run and used to be unscorable for that reason alone.
        # See pose_inputs for what is and is not a genuine dependency.
        record, receptor_order, res["record_source"] = pose_inputs.build_record(
            pdb, rec_id, receptor_ids, ca, mol, work.parent, order_receptors)

        # output layout
        out = out_root / pdb
        pred = out / "predictions"
        proc = out / "processed"
        sdir = pred / rec_id
        for d in (sdir, proc / "constraints", proc / "msa", proc / "mols"):
            d.mkdir(parents=True, exist_ok=True)

        # complex CIF + registered ligand mol
        complex_cif = out / f"{pdb}_complex.cif"
        write_complex_cif(cif, pep_id, receptor_order, mol, complex_cif)
        moldir = proc / "mols"
        with open(moldir / f"{LIG_NAME}.pkl", "wb") as f:        # for parse_mmcif load_molecules
            pickle.dump(mol, f)

        # parse the pose -> structure npz
        ccd = load_ccd()
        parsed = parse_mmcif(path=str(complex_cif), mols=ccd, moldir=str(moldir),
                             call_compute_interfaces=False)
        assert_parsed_ligand(parsed, mol, pdb)
        parsed.data.dump(sdir / f"pre_affinity_{rec_id}.npz")

        # predict-time extra_mols (dict, keyed by record id). boltzina's featurizer reads
        # ref_pos (-> s_inputs) from THIS mol's conformer, so it must carry an independent
        # ETKDG reference conformer, NOT the injected pose (the pose reaches the affinity
        # head via the complex-CIF coordinates above). See reference_conformer_mol.
        with open(moldir / f"{rec_id}.pkl", "wb") as f:
            pickle.dump({LIG_NAME: reference_conformer_mol(mol)}, f)

        # constraints (empty) + msa. Copying Pose A's npz is an OPTIMISATION now,
        # not the mechanism: apply_policy below re-derives every alignment anyway,
        # and reaches the sequence-keyed cache when this directory does not exist.
        # Missing files are skipped rather than raising; that is what stops a
        # missing Pose A run from blocking an otherwise valid entry.
        write_empty_constraints(proc / "constraints" / f"{rec_id}.npz")
        for chain in record["chains"]:
            mid = chain["msa_id"]
            if mid != -1:
                src_npz = work / "processed" / "msa" / f"{mid}.npz"
                if src_npz.exists():
                    shutil.copy(src_npz, proc / "msa" / f"{mid}.npz")
        # Pose B is a prediction of the same full sequence the Stage-2 MSA was
        # built for, so the reuse above normally already matches and apply_policy
        # keeps it untouched (measured: 120/120 chains). It runs here anyway so
        # this track cannot regress into a silent dummy the way Pose C did, and so
        # all four tracks report MSA state the same way.
        res["msa_source"], msa_report = msa_align.apply_policy(
            record, parsed.data, proc / "msa", [s1_root], pdb, work_dir=out)
        res["msa_detail"] = "; ".join(f"{c}:{k}:{why}" for c, k, why in msa_report)
        json.dump({"records": [record]}, open(proc / "manifest.json", "w"), indent=2)

        # score
        if model is None:
            model = load_boltz2_model(
                skip_run_structure=True, use_kernels=False,
                run_trunk_and_structure=True, affinity_mw_correction=False,
            )
        # predict_affinity returns quietly (writing nothing) when a record is filtered
        # out, so a leftover json from an earlier run would be read back below and
        # reported as a fresh OK. Drop it first and require it to reappear. Ported
        # verbatim from ppikb_boltzina_pipeline, where the same anti-pattern was fixed.
        # This became load-bearing with --stage1-root: before it, only one Stage-1 tree
        # was reachable, so an output collision was always same-vintage and benign;
        # scoring two vintages is now normal usage, and a cross-vintage stale read is
        # exactly the silent staleness the flag exists to prevent.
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

        # Affinity head writes an ensemble value/probability plus per-model 1/2 fields:
        #   affinity_pred_value / affinity_probability_binary       -> ensemble
        #   affinity_pred_value{1,2} / affinity_probability_binary{1,2} -> models 1,2
        # (ensemble value == mean of the two model values).
        if not aff_json.exists():
            raise ValueError(
                "predict_affinity wrote no affinity json (record filtered out or "
                "scoring silently produced nothing)")
        aff = json.load(open(aff_json))
        res["ensemble_dg"]         = boltz_to_delta_g(float(aff["affinity_pred_value"]))
        res["ensemble_confidence"] = float(aff["affinity_probability_binary"])
        res["model1_dg"]           = boltz_to_delta_g(float(aff["affinity_pred_value1"]))
        res["model1_confidence"]   = float(aff["affinity_probability_binary1"])
        res["model2_dg"]           = boltz_to_delta_g(float(aff["affinity_pred_value2"]))
        res["model2_confidence"]   = float(aff["affinity_probability_binary2"])
        # A STALE reference is non-fatal but it is NOT a clean result. While the
        # record is stale the two divergence causes are indistinguishable, and
        # measured over CPSet only 33 of the 58 disagreements are explained by
        # the caps bump; the other 25 (20 different-formula, 4 same-formula
        # different-connectivity, 1 empty) are cases where this driver really
        # does build a different molecule. Writing those as status=OK would put
        # a ΔG for the wrong molecule into every OK-filtered table. They keep
        # their numbers under a status a reader has to opt into.
        res["status"] = "STALE_REFERENCE" if res.get("stage2_ref") == "STALE" else "OK"

        # Consistency check: compare against vanilla Boltz's OWN affinity on the identical
        # self-folded pose (same ΔG conversion, so directly comparable). delta = boltzina − vanilla.
        if pose_source == "stage2":
            van = vanilla_ref_dgs(stage2_root, pdb)
            for key, van_key in (("ensemble", "vanilla_ensemble_dg"),
                                 ("model1", "vanilla_model1_dg"),
                                 ("model2", "vanilla_model2_dg")):
                if van_key in van:
                    res[van_key] = van[van_key]
                    res[f"delta_{key}_dg"] = res[f"{key}_dg"] - van[van_key]
    except Exception as exc:                                       # noqa: BLE001
        res["error_message"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()

    return res


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
RESULT_COLS = [
    "pdb", "bond_type", "experimental_dg",
    "ensemble_dg", "ensemble_confidence",
    "model1_dg", "model1_confidence",
    "model2_dg", "model2_confidence",
    "vanilla_ensemble_dg", "vanilla_model1_dg", "vanilla_model2_dg",
    "delta_ensemble_dg", "delta_model1_dg", "delta_model2_dg",
    "s1_centroid_distance", "s1_rmsd_peptide_shape", "binding_mode",
    "n_atoms", "record_source", "msa_source", "msa_detail", "stage2_ref",
    # Vintage provenance. --stage1-root makes several Stage-1 trees routinely
    # scoreable, and the project rule is that pre- and post-rebuild numbers must
    # never share a table. Two output CSVs from two trees are otherwise
    # byte-comparable and distinguishable only by filename, the same way the
    # PPIKB predictions CSV became an unattributable vintage. The CSV has to say
    # which tree and which input CSVs produced it.
    "pose_source", "pose_root", "stage1_root", "mods_csv_mtime", "smiles_csv_mtime",
    # Coverage of the anchor-swap check. 0 on a scored (OK/STALE_REFERENCE) row means
    # the check RAN and judged nothing: the pose is unverified against the deposited
    # coordinates. Blank means the row never reached the check (SKIP/ERROR). The
    # assignment precedes status="OK", so a scored row can never be blank; the two
    # cases are genuinely distinguishable in the artifact.
    "backbone_atoms_checked",
    "status", "error_message",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdb", default="1BCK",
                    help="single PDB id to score (default: 1BCK smoke test)")
    ap.add_argument("--all", action="store_true",
                    help="score every OK entry (stage1: from the modifications CSV; "
                         "stage2: every entry with a Stage-2 CIF under --stage2-root)")
    ap.add_argument("--pose-source", choices=["stage1", "stage2"], default="stage1",
                    help="coordinate source: 'stage1' predicted pose (default) or 'stage2' "
                         "vanilla Boltz's own self-folded pose (boltzina-vs-vanilla check)")
    ap.add_argument("--stage1-root", default=str(RUN_ROOT),
                    help="root of the Stage-1 run tree to score; the output location of "
                         "Boltz2_predictor.py --mode affinity_modifications, holding "
                         "stage1_modifications/ (pose CIFs), boltz_results_*/ and "
                         "rmsd_results.csv. Point this at a freshly refolded tree, or at "
                         "<proj>/boltz_affinity_run on a machine that folded locally. "
                         f"Default: {RUN_ROOT}")
    ap.add_argument("--stage2-root",
                    help="root of the fresh Stage-2 run (holds stage2_smiles/ and "
                         "boltz_results_*/); required for --pose-source stage2")
    # Default resolved AFTER parsing, from --stage1-root: a bare OUT_ROOT default would
    # let a second tree's run overwrite the first tree's results CSV in place. The rows
    # carry stage1_root so no number would be wrong, but the earlier vintage would be
    # destroyed silently, and separating the per-entry artifacts (default_out_root)
    # while leaving the headline artifact shared is the wrong half of the fix.
    ap.add_argument("--out-csv", default=None,
                    help="results CSV (default: <out-root>/affinity_stage1_results.csv, "
                         "which follows --stage1-root)")
    ap.add_argument("--out-root",
                    help="override the per-entry boltzina output root (default: OUT_ROOT, "
                         "or stage2_root/boltzina_rescore in stage2 mode). Use to keep a "
                         "re-run's outputs separate from an earlier run's.")
    args = ap.parse_args()

    pose_source = args.pose_source
    stage1_root = Path(args.stage1_root)
    stage2_root = Path(args.stage2_root) if args.stage2_root else None
    out_root_override = Path(args.out_root) if args.out_root else None
    if pose_source == "stage2" and stage2_root is None:
        ap.error("--pose-source stage2 requires --stage2-root")

    # Fail here rather than per entry: a wrong --stage1-root (or a default that does not
    # exist on this machine) otherwise surfaces as 168 identical FileNotFoundError rows,
    # and the CIF subdir is what actually has to be there.
    #
    # Validate whenever the flag is EXPLICITLY supplied, not only in stage1 mode:
    # stage1_root is consumed unconditionally further down (the apply_policy alignment
    # source pool and read_rmsd_index), so `--pose-source stage2 --stage1-root /typo`
    # would otherwise parse cleanly and silently degrade the MSA source pool.
    s1_explicit = str(stage1_root.resolve()) != str(RUN_ROOT.resolve())
    # The DEFAULT root is not validated in stage2 mode (that would make a stage2 run
    # impossible on a machine without the hardcoded Desktop tree, which is a legitimate
    # setup). But it is still consumed there (the apply_policy alignment source pool
    # and read_rmsd_index), so say so rather than letting it pass unremarked. This
    # degrades visibly (msa_source/msa_detail record an explicit fallback), which is
    # why it is a notice and not an error.
    if not s1_explicit and pose_source == "stage2" and not stage1_root.is_dir():
        print(f"  ** default Stage-1 root does not exist on this machine: {stage1_root}\n"
              f"  ** stage2 mode still reads it for the MSA source pool and rmsd index; "
              f"alignments will fall back per chain (recorded in msa_source/msa_detail) "
              f"and the s1_* geometry columns are blank by design in stage2 mode.")
    if pose_source == "stage1" or s1_explicit:
        s1_cifs = stage1_root / "stage1_modifications"
        if not s1_cifs.is_dir():
            ap.error(f"--stage1-root has no stage1_modifications/ directory: {s1_cifs}\n"
                     f"       point it at the output tree of "
                     f"Boltz2_predictor.py --mode affinity_modifications on this machine")
        print(f"Stage-1 root  : {stage1_root}")
        print(f"Stage-1 CIFs  : {s1_cifs} ({len(list(s1_cifs.glob('*.cif')))} files)")
        print(f"Output root   : {out_root_override or default_out_root(stage1_root)}")

    # The pose tree follows --stage1-root but these two CSVs do not: they supply the
    # tokens, ring bonds and the SMILES reference, and stay pinned to PROJ. Nothing
    # verifies that the tree was folded FROM this vintage of them, and a mismatch that
    # leaves the molecule graph unchanged is invisible to assert_molecule_identity.
    # Print both so the pairing is at least recorded in the log and the CSV.
    mods_mtime = _mtime(MODS_CSV)
    smis_mtime = _mtime(SMI_CSV)
    print(f"Input CSVs    : {MODS_CSV.name} ({mods_mtime}), {SMI_CSV.name} ({smis_mtime})")

    mods = _index_csv(MODS_CSV)
    smis = _index_csv(SMI_CSV)
    cpset = _index_csv(CPSET)
    rmsd = read_rmsd_index(stage1_root)
    if not rmsd and s1_explicit:
        print(f"  ** no rmsd_results.csv under {stage1_root}: s1_centroid_distance / "
              f"s1_rmsd_peptide_shape / binding_mode will be blank for every row. "
              f"Run calculate_rmsd.py against this tree if you need them.")

    if args.all and pose_source == "stage2":
        # every entry with a fresh Stage-2 CIF on disk (keeps the consistency check to the
        # entries actually folded this run, not the whole modifications CSV)
        present = {p.name.split("_")[0].upper()
                   for p in (stage2_root / "stage2_smiles").glob("*.cif")}
        pdbs = sorted(p for p, r in mods.items()
                      if r.get("status", "").strip() == "OK" and p in present)
    elif args.all:
        pdbs = [p for p, r in mods.items() if r.get("status", "").strip() == "OK"]
    else:
        pdbs = [args.pdb.upper()]

    if not pdbs:
        print("no entries selected, nothing to score")
        return 1

    # one model, reused across entries
    model = load_boltz2_model(
        skip_run_structure=True, use_kernels=False,
        run_trunk_and_structure=True, affinity_mw_correction=False,
    )

    out_root = out_root_override or ((stage2_root / "boltzina_rescore")
                                     if pose_source == "stage2"
                                     else default_out_root(stage1_root))
    out_root.mkdir(parents=True, exist_ok=True)
    out_csv = Path(args.out_csv) if args.out_csv else out_root / "affinity_stage1_results.csv"
    # Create the parent NOW, not at write time. out_root.mkdir above covers only the
    # resolved default; an explicit --out-csv with a bad parent otherwise raises after
    # the whole batch has scored, discarding a multi-hour run's table with the
    # per-entry artifacts already on disk. REBUILD_CONSOLIDATED.sh passes one.
    try:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        ap.error(f"--out-csv parent directory cannot be created: {out_csv.parent} ({exc})")
    results: list[dict] = []
    for pdb in pdbs:
        print(f"\n=== {pdb} ===", flush=True)
        row = score_entry(pdb, mods, smis, model=model,
                          pose_source=pose_source, stage2_root=stage2_root,
                          out_root_override=out_root_override,
                          stage1_root=stage1_root)
        edg = experimental_dg(pdb, cpset)
        row["experimental_dg"] = "" if edg is None else edg
        # vintage provenance; see the RESULT_COLS comment
        row["pose_source"] = pose_source
        # Two distinct roots, two columns. `pose_root` is where the scored COORDINATES
        # came from; `stage1_root` is the Stage-1 tree, which is consumed in BOTH modes
        # (the apply_policy alignment source pool and read_rmsd_index) and so must be
        # recorded even when the pose came from stage2; otherwise a
        # `--pose-source stage2 --stage1-root X` run names X nowhere.
        row["pose_root"] = str(stage1_root) if pose_source == "stage1" else str(stage2_root)
        row["stage1_root"] = str(stage1_root)
        row["mods_csv_mtime"] = mods_mtime
        row["smiles_csv_mtime"] = smis_mtime
        # The s1_* geometry describes the STAGE-1 pose. In stage2 mode the scored
        # coordinates come from stage2_root, so attaching Stage-1 geometry to that
        # row would annotate one vintage's ΔG with another's geometry, the exact
        # thing read_rmsd_index following --stage1-root exists to prevent, and the
        # row's own stage1_root column names the stage2 tree. Leave them blank.
        rr = rmsd.get(pdb.upper(), {}) if pose_source == "stage1" else {}
        row["s1_centroid_distance"] = rr.get("s1_centroid_distance", "")
        row["s1_rmsd_peptide_shape"] = rr.get("s1_rmsd_peptide_shape", "")
        row["binding_mode"] = rr.get("binding_mode", "")
        results.append(row)
        print(f"  status={row['status']} ensemble_dg={row['ensemble_dg']} "
              f"experimental_dg={row['experimental_dg']} "
              f"{row['error_message']}", flush=True)

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLS)
        w.writeheader()
        for row in results:
            w.writerow({k: row.get(k, "") for k in RESULT_COLS})
    print(f"\nWrote {len(results)} rows to {out_csv}")

    # exit code must reflect real outcomes: the CSV status column stays the detailed
    # record, but a batch that produced any ERROR row must not look successful to the shell
    failed = [r["pdb"] for r in results if r["status"] == "ERROR"]
    n_ok = sum(1 for r in results if r["status"] == "OK")
    n_skip = sum(1 for r in results if r["status"] == "SKIP")
    print(f"  {n_ok} OK, {n_skip} SKIP, {len(failed)} ERROR")
    if failed:
        print(f"  failed: {', '.join(failed)}")

    # A stale canonical record no longer stops an entry, so the batch has to say
    # so loudly; otherwise the run looks clean and its ΔG gets tabulated against
    # a Pose A that folded a different molecule.
    # An OK row whose anchor-swap check compared nothing is not a checked row. The
    # guard skips residues whose token and deposited names disagree, so it can pass
    # vacuously; that has to surface at the end of the batch, not sit in a column
    # nobody reads.
    # STALE_REFERENCE rows must be counted too: they reach the anchor check and carry a
    # published ΔG exactly like OK rows, and on the current pre-rebuild CSV vintage most
    # scored rows land there. Filtering on status=="OK" alone would leave the largest
    # group of scored entries out of the one warning that reports pose verification.
    _SCORED = ("OK", "STALE_REFERENCE")
    scored = [r for r in results if r["status"] in _SCORED]
    unchecked = [r["pdb"] for r in scored if not r.get("backbone_atoms_checked")]
    if unchecked:
        print(f"\n  ** {len(unchecked)} of {len(scored)} scored rows had "
              f"backbone_atoms_checked = 0: the anchor-swap check ran but judged no "
              f"atoms, so those poses are UNVERIFIED against the deposited "
              f"coordinates: {', '.join(unchecked)}")

    stale = [r["pdb"] for r in results if r.get("stage2_ref") == "STALE"]
    if stale:
        print(f"\n  ** {len(stale)} of {len(results)} rows scored against a STALE "
              f"canonical SMILES record (stage2_ref=STALE).")
        print(f"  ** Pose A is NOT comparable for these: do not put Pose A and "
              f"Pose B in one table until affinity_smiles_results.csv is rebuilt "
              f"and Stage 2 re-folded.")

    # smoke-test ΔG table
    if not args.all and results:
        r = results[0]
        def fmt(v):
            return f"{float(v):+.2f} kcal/mol" if v not in ("", None) else "n/a"
        if pose_source == "stage2":
            print("\n  ── boltzina vs vanilla Boltz (same self-folded pose) ──")
            print(f"  {'':10s} {'boltzina':>12s} {'vanilla':>12s} {'delta':>10s}")
            for lbl, b, v, d in (
                ("Ensemble", "ensemble_dg", "vanilla_ensemble_dg", "delta_ensemble_dg"),
                ("Model-1",  "model1_dg",   "vanilla_model1_dg",   "delta_model1_dg"),
                ("Model-2",  "model2_dg",   "vanilla_model2_dg",   "delta_model2_dg")):
                print(f"  {lbl:10s} {fmt(r[b]):>12s} {fmt(r[v]):>12s} {fmt(r[d]):>10s}")
        else:
            print("\n  ── ΔG comparison (Stage-1 pose) ───────────────")
            print(f"  Ensemble ΔG:     {fmt(r['ensemble_dg'])}  (conf {r['ensemble_confidence']})")
            print(f"  Model-1 ΔG:      {fmt(r['model1_dg'])}  (conf {r['model1_confidence']})")
            print(f"  Model-2 ΔG:      {fmt(r['model2_dg'])}  (conf {r['model2_confidence']})")
            print(f"  Experimental ΔG: {fmt(r['experimental_dg'])}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
