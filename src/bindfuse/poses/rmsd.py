"""
calculate_rmsd.py

Evaluate Boltz2 predictions for cyclic peptides.

This is the SINGLE, consolidated RMSD script for the project. Two former standalone RMSD
scripts (the two-stage affinity pose evaluator and the canonical-peptide pose evaluator)
have been deleted; their one piece of unique logic, the receptor-frame per-atom
"binding-site" RMSD, now lives here as the copy-aware copy_aware_ligand_rmsd() (exposed as
the s2_ligand_rmsd / s1_ligand_rmsd columns). Everything else those scripts did (chain
identification, SMILES backbone walk, sequence-aligned Cα pairing, best-fit shape RMSD) was
already implemented here.

PURPOSE
-------
It compares two Boltz2 prediction modes for the same peptides, side by side:

  Stage 2 (SMILES mode):        the peptide is a small-molecule SMILES ligand.
                                The predicted CIF has only an unlabelled list of
                                atoms, so a "backbone walk" parses the SMILES,
                                locates the Cα atom indices in the molecular graph,
                                and selects the matching atoms from the ligand.
  Stage 1 (modifications mode): the peptide is an ordinary protein chain with
                                named Cα atoms, so the Cα atoms are read directly
                                (no backbone walk). See calc_stage1_rmsd().

The experimental structure always stores the peptide as a standard amino-acid chain.

TWO METRICS (per stage)
-----------------------
  centroid_distance:   copy-aware pocket LOCATION. The predicted receptor is aligned
                       onto each experimental receptor copy of the SAME protein and the
                       distance to the NEAREST experimental peptide-copy centroid is
                       reported (see copy_aware_centroid_distance). A centroid is
                       insensitive to peptide flips/orientation, and the copy-awareness
                       handles homo-oligomers without ever snapping onto a different
                       chain in a hetero-complex. Replaces the former per-atom
                       rmsd_binding_site, which amplified small deviations and flips.
  rmsd_peptide_shape:  best-fit peptide superimposition, measuring conformation quality
                       (orientation-sensitive by design).
  ligand_rmsd:         copy-aware receptor-frame per-residue Cα RMSD (the stricter
                       placement metric merged from the deleted scripts). Unlike the
                       centroid distance it penalises orientation flips; reported
                       alongside it. See copy_aware_ligand_rmsd().

Each entry is also tagged with a binding_mode (single / peptide_copy / receptor_copy /
interface / hetero) and an in_scope flag. ALL entries are written to the CSV, but the
summary statistics are computed over in_scope entries only: interface and hetero
structures have multi-chain binding a one-receptor prediction cannot reproduce.

All paths resolve under RESULTS_DIR (the bronto_results folder). Only the logs
were copied across, not the raw boltz_results directories, so confidence scores
are read from the run log CSV rather than per-prediction JSON files.

READS FROM
----------
  affinity_smiles_results.csv:      pipeline output (OK rows); SMILES and p2smi_label (bond_type)
  CPSet_dataset.csv:                peptide length and binding-affinity metadata
  experimental_structures/:         downloaded from RCSB
  stage2_smiles/:                   Stage 2 (SMILES) CIFs, flat, one per PDB
  stage1_modifications/:            Stage 1 (modifications) CIFs (_best.cif or _model_0.cif)
  logs/prediction_log_stage2.csv:   per-PDB confidence scores

WRITES TO
---------
  rmsd_results.csv:    single comparison CSV: Stage 1 vs Stage 2 metrics per PDB,
                       plus binding_mode and in_scope columns
"""
import argparse
import csv
import difflib
import os
import time
import traceback

try:
    import resource  # Unix-only; used to cap process memory (Linux here)
except ImportError:
    resource = None

import numpy as np
import requests
from Bio.Align import PairwiseAligner
from Bio.SeqUtils import seq1
from Bio.PDB import MMCIFParser, PDBParser, Superimposer, PDBIO, Select
from rdkit import Chem

# ── Path constants ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Default results folder. Every other path is DERIVED from RESULTS_DIR, so a single
# --results-dir override (applied via configure_paths() before main() runs) redirects
# the whole pipeline. Kept as the original default so a no-flag invocation is unchanged.
# Was a hardcoded ~/Desktop path on the machine this ran on. Now: set
# BINDFUSE_RESULTS_DIR, or pass --results-dir. Nothing is created at import time.
DEFAULT_RESULTS_DIR = os.environ.get(
    "BINDFUSE_RESULTS_DIR", os.path.join(os.getcwd(), "rmsd_work"))


def configure_paths(results_dir, out_csv=None, create=False):
    """(Re)compute every RESULTS_DIR-derived path constant as a module global.

    Called once at import with DEFAULT_RESULTS_DIR (so a no-flag run is byte-for-byte
    unchanged), and again from __main__ when --results-dir / --out-csv are supplied,
    always BEFORE main() runs, so the helpers that read these globals at call time
    (load_pipeline, write_outputs, read_confidence, calc_stage1_rmsd, …) pick up the
    override. out_csv, when given, overrides OUT_CSV specifically; otherwise OUT_CSV is
    derived from results_dir like the rest. Creates EXP_DIR, matching the original
    module-level os.makedirs(EXP_DIR)."""
    global RESULTS_DIR, PIPELINE_CSV, CPSET_CSV, EXP_DIR, PRED_DIR, STAGE1_DIR, LOG_CSV, OUT_CSV
    RESULTS_DIR  = results_dir
    PIPELINE_CSV = os.path.join(RESULTS_DIR, "affinity_smiles_results.csv")
    CPSET_CSV    = os.path.join(RESULTS_DIR, "CPSet_dataset.csv")
    EXP_DIR      = os.path.join(RESULTS_DIR, "experimental_structures")
    PRED_DIR     = os.path.join(RESULTS_DIR, "stage2_smiles")          # Stage 2 (SMILES) CIFs
    STAGE1_DIR   = os.path.join(RESULTS_DIR, "stage1_modifications")   # Stage 1 (modifications) CIFs
    LOG_CSV      = os.path.join(RESULTS_DIR, "logs", "prediction_log_stage2.csv")
    OUT_CSV      = out_csv if out_csv else os.path.join(RESULTS_DIR, "rmsd_results.csv")
    if create:
        os.makedirs(EXP_DIR, exist_ok=True)


# Initialise the path globals with the default. __main__ calls configure_paths() again
# when --results-dir / --out-csv are supplied.
configure_paths(DEFAULT_RESULTS_DIR)  # create=False: import must not touch the filesystem

# Columns for the single comparison CSV. Defined at module scope so the incremental
# writer and the resume-loader agree on the schema. Stage 2 (SMILES) and Stage 1
# (modifications) metrics sit side by side; s1_* cells are blank when a PDB has no
# usable Stage 1 prediction.
RESULT_FIELDNAMES = [
    "PDB",
    "bond_type",
    "s2_centroid_distance",
    "s2_rmsd_peptide_shape",
    "s2_n_ca",
    "s1_centroid_distance",
    "s1_rmsd_peptide_shape",
    "s1_n_ca",
    "s1_cif_used",
    "binding_mode",
    "in_scope",
    "binding_affinity",
    "iptm",
    "confidence_score",
    # Stricter, orientation-sensitive receptor-frame placement metric (copy-aware),
    # consolidated from the two deleted standalone RMSD scripts.
    # Appended at the end so existing column positions are unchanged. Blank when no valid
    # copy-aware alignment exists. See copy_aware_ligand_rmsd().
    "s2_ligand_rmsd",
    "s1_ligand_rmsd",
]

# Optional THIRD column family: the no-pocket condition (a SMILES prediction made
# WITHOUT a pocket hint). These columns are added to the CSV only when --nopocket-dir
# is supplied (see build_fieldnames), so the output is byte-for-byte unchanged when the
# flag is absent. They mirror the s1_ block (centroid / shape / n_ca / cif_used).
NOPOCKET_FIELDNAMES = [
    "np_centroid_distance",
    "np_rmsd_peptide_shape",
    "np_n_ca",
    "np_cif_used",
]


def build_fieldnames(include_nopocket):
    """Return the CSV column order. The np_* block is inserted immediately after the
    s2_ columns ONLY when --nopocket-dir is in use; otherwise the schema (and therefore
    the output file) is identical to before this flag existed. Existing s1_/s2_ column
    positions are unchanged either way."""
    if not include_nopocket:
        return list(RESULT_FIELDNAMES)
    fields = list(RESULT_FIELDNAMES)
    insert_at = fields.index("s2_n_ca") + 1  # right after the s2_ metric block
    return fields[:insert_at] + list(NOPOCKET_FIELDNAMES) + fields[insert_at:]

# ── Safety limits ──────────────────────────────────────────────────────────────
# Hard ceiling on the process's memory use, in GiB. This is a safety net against
# a runaway allocation (see get_aligned_ca_pairs) exhausting system RAM and
# freezing/rebooting the machine. It limits SYSTEM RAM (CPU side), not the GPU;
# this script never uses the GPU. On a 31 GiB machine, 20 leaves ~11 GiB for the
# OS and other apps. Raise it if a legitimately large structure trips MemoryError.
MEM_LIMIT_GB = 20

# Upper bound on the sequence-alignment DP matrix (len(exp_seq) * len(pred_seq)).
# Above this, skip the full Needleman-Wunsch alignment and fall back to simple
# positional pairing, which protects against pathological receptors whose alignment
# would consume excessive memory/time. ~2000x2000 residues.
MAX_ALIGN_CELLS = 4_000_000

# ── Copy-aware comparison limits ──────────────────────────────────────────────
SEQ_ID_THRESHOLD   = 0.95   # min identity to treat two chains as the same protein
CONTACT_CUTOFF     = 8.0    # Å; a peptide Cα within this of a receptor Cα is a "contact"
INTERFACE_FRACTION = 0.15   # a 2nd receptor receiving >= this fraction of contacts ⇒ interface


class ChainSelect(Select):
    """BioPython PDB writer selector: keep only the specified chain IDs.

    Used to save a trimmed reference PDB (receptor + peptide chains only)
    to reference_structures/ for manual visual inspection.
    """
    def __init__(self, chain_ids):
        self.chain_ids = chain_ids

    def accept_chain(self, chain):
        return 1 if chain.id in self.chain_ids else 0


# Cap the process's address space so a runaway allocation raises a catchable
# MemoryError instead of consuming all system RAM and freezing/rebooting the box.
# The per-entry try/except in main() then turns that into a clean SKIP and the run
# continues. No-op if the platform lacks the resource module (non-Unix).
def set_memory_limit(limit_gb):
    if resource is None:
        print(f"  (memory cap unavailable on this platform; running without a {limit_gb} GiB limit)")
        return
    limit_bytes = int(limit_gb * 1024 ** 3)
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    # Never raise above an existing hard limit; keep the original hard limit intact.
    new_hard = hard if hard != resource.RLIM_INFINITY else limit_bytes
    new_soft = min(limit_bytes, new_hard) if new_hard != resource.RLIM_INFINITY else limit_bytes
    resource.setrlimit(resource.RLIMIT_AS, (new_soft, new_hard))
    print(f"  Memory cap set: process limited to {limit_gb} GiB of system RAM.")


# Write the single comparison CSV from the in-memory results list. Called after
# every processed entry so a crash (or an OOM-killed entry) never loses completed
# rows: the file on disk always reflects every entry finished so far.
def write_outputs(results, fieldnames=RESULT_FIELDNAMES):
    with open(OUT_CSV, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


# Resume support: load already-computed rows from a previous (possibly interrupted)
# run so we can skip those PDBs and not lose their work.
def load_existing_results():
    if not os.path.exists(OUT_CSV):
        return [], set()
    results, done = [], set()
    with open(OUT_CSV, newline="") as fh:
        reader = csv.DictReader(fh)
        # Schema guard: an old-schema CSV (e.g. pre-centroid columns) would otherwise
        # mark every PDB as "done" and leave the new columns blank. If the current
        # columns are absent, ignore the file and recompute everything from scratch.
        if "s2_centroid_distance" not in (reader.fieldnames or []):
            print(f"  {os.path.basename(OUT_CSV)} has an old schema; ignoring it and recomputing all entries.")
            return [], set()
        for row in reader:
            pdb = row.get("PDB", "").strip()
            if not pdb:
                continue
            # Coerce numeric strings back to float so resumed rows behave like
            # freshly-computed ones (the end-of-run stats treat these as numbers).
            # Non-numeric or blank values (PDB, bond_type, s1_cif_used) are left as-is.
            for key, val in list(row.items()):
                if key == "PDB":
                    continue
                try:
                    row[key] = float(val)
                except (TypeError, ValueError):
                    pass
            results.append(row)
            done.add(pdb)
    return results, done


# Return residues that have a CA atom. We check "CA" in r (the residue's atom dict)
# rather than is_aa() because HETATM-labelled non-standard amino acids sometimes pass
# is_aa() but lack a CA atom, and conversely, modified residues carrying a CA atom
# would be incorrectly excluded. CA presence is the true criterion for Cα-based RMSD.
def get_ca_residues(chain):
    return [r for r in chain.get_residues() if "CA" in r]


# ── Copy-aware experimental-chain analysis ────────────────────────────────────
#
# Crystal structures often contain several copies of the receptor and/or peptide in
# the asymmetric unit (homo-dimers/oligomers), and sometimes a *different* protein
# (hetero-complex). Our prediction models ONE receptor + ONE peptide. Comparing the
# predicted peptide to an arbitrarily-chosen experimental copy produces spurious large
# distances when the predicted receptor aligned to one monomer but we measured against
# the peptide bound to another. The helpers below make the comparison copy-aware:
# they align the predicted receptor only onto experimental chains that are the SAME
# protein (>= SEQ_ID_THRESHOLD identity) and report the distance to the NEAREST peptide
# copy, never snapping onto a different chain in a hetero-complex.

def _chain_seq(chain):
    """One-letter sequence over a chain's CA-bearing residues."""
    return "".join(seq1(r.get_resname()) for r in get_ca_residues(chain))


def _seq_identity(a, b):
    """Containment identity (0..1): matched residues / length of the SHORTER sequence.

    Uses the shorter length as the denominator (not the symmetric difflib ratio) so that
    a crystal chain with unresolved residues still scores ~1.0 against the same protein's
    complete predicted sequence, while genuinely different proteins score low.
    """
    if not a or not b:
        return 0.0
    # autojunk=False: the default heuristic treats residues that recur in sequences
    # >200 chars as "junk" and skips them, badly under-counting matches for full-length
    # receptors. Disable it so identity reflects actual sequence overlap.
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    matched = sum(block.size for block in sm.get_matching_blocks())
    return matched / min(len(a), len(b))


def _ca_coords(chain):
    """(N, 3) array of a chain's Cα coordinates."""
    return np.array([r["CA"].get_coord() for r in get_ca_residues(chain)])


def _receptors_and_peptides(exp_struct, target):
    """Split experimental chains into receptor-size and peptide-size by Cα count."""
    chains = list(next(exp_struct.get_models()).get_chains())
    receptors = [c for c in chains if len(get_ca_residues(c)) > target * 2]
    peptides  = [c for c in chains if 0 < len(get_ca_residues(c)) <= target * 2]
    return receptors, peptides


def _peptide_chain_contacts(pep_coords, receptors):
    """Per-receptor count of peptide Cα within CONTACT_CUTOFF of that receptor."""
    counts = []
    for rc in receptors:
        rca = _ca_coords(rc)
        if len(pep_coords) == 0 or len(rca) == 0:
            counts.append(0)
            continue
        dmin = np.min(np.linalg.norm(pep_coords[:, None, :] - rca[None, :, :], axis=2), axis=1)
        counts.append(int(np.sum(dmin < CONTACT_CUTOFF)))
    return counts


def _is_interface_peptide(pep_chain, receptors):
    """Interface binder if a 2nd receptor chain receives >= INTERFACE_FRACTION of the
    peptide's total receptor contacts (more robust than a raw contact-count cut)."""
    counts = sorted(_peptide_chain_contacts(_ca_coords(pep_chain), receptors), reverse=True)
    total = sum(counts)
    if total == 0 or len(counts) < 2:
        return False
    return counts[1] >= INTERFACE_FRACTION * total


def classify_binding_mode(exp_struct, target, pred_rec_seq):
    """Classify the experimental binding context relative to the modeled receptor.

    Returns one of: "single", "peptide_copy", "receptor_copy", "interface", "hetero".
    pred_rec_seq is the sequence of the receptor we actually modelled; it is used to
    tell a genuine identical-copy artifact (fixable) from a hetero-complex where the
    peptide binds a chain we did not model (out of scope; see 5W5U).
    """
    receptors, peptides = _receptors_and_peptides(exp_struct, target)
    R, P = len(receptors), len(peptides)
    if R == 0 or P == 0:
        return "single"  # degenerate; treated as an in-scope no-op
    # Interface takes precedence: it describes HOW the peptide binds, regardless of copies.
    if any(_is_interface_peptide(pc, receptors) for pc in peptides):
        return "interface"
    # Non-interface: each peptide binds a single receptor chain.
    if R == 1:
        return "single" if P == 1 else "peptide_copy"
    # R >= 2: are all receptor copies the same protein?
    homo = all(_seq_identity(_chain_seq(receptors[0]), _chain_seq(rc)) >= SEQ_ID_THRESHOLD
               for rc in receptors[1:])
    if homo:
        return "receptor_copy" if P == 1 else "peptide_copy"
    # R >= 2 with differing sequences (hetero-complex): does the peptide bind the chain
    # we modelled, or a different one? Only the latter is truly out of scope.
    modeled_ids = {id(rc) for rc in receptors
                   if _seq_identity(_chain_seq(rc), pred_rec_seq) >= SEQ_ID_THRESHOLD}
    binds_modeled = binds_other = False
    for pc in peptides:
        counts = _peptide_chain_contacts(_ca_coords(pc), receptors)
        bound = receptors[int(np.argmax(counts))]
        if id(bound) in modeled_ids:
            binds_modeled = True
        else:
            binds_other = True
    if binds_modeled and not binds_other:
        return "single" if P == 1 else "peptide_copy"
    return "hetero"


def copy_aware_centroid_distance(exp_struct, target, pred_receptor_chain, pred_pep_coords):
    """Minimum peptide-centroid distance over valid (receptor_copy, peptide_copy) pairs.

    Only experimental receptor chains matching the predicted receptor sequence
    (>= SEQ_ID_THRESHOLD) are valid alignment targets; this prevents snapping onto a
    different protein in a hetero-complex. For each valid receptor copy the predicted
    receptor is superimposed onto it, the predicted peptide is moved into that frame
    (via the rigid transform, without mutating any structure), and the distance to each
    experimental peptide copy's centroid is taken. The reported value is the minimum over
    all such pairs. Returns None when no valid alignment is possible.
    """
    pred_pep_coords = np.asarray(pred_pep_coords, dtype=float)
    if pred_pep_coords.size == 0:
        return None
    receptors, peptides = _receptors_and_peptides(exp_struct, target)
    pred_rec_seq = _chain_seq(pred_receptor_chain)
    valid = [rc for rc in receptors
             if _seq_identity(_chain_seq(rc), pred_rec_seq) >= SEQ_ID_THRESHOLD]
    if not valid or not peptides:
        return None
    pep_centroids = [np.mean(_ca_coords(pc), axis=0) for pc in peptides]
    best = None
    for rc in valid:
        exp_rec_CA, pred_rec_CA = get_aligned_ca_pairs(rc, pred_receptor_chain)
        if len(exp_rec_CA) < 3:
            continue
        sup = Superimposer()
        sup.set_atoms(exp_rec_CA, pred_rec_CA)
        rot, tran = sup.rotran
        pred_centroid = (np.dot(pred_pep_coords, rot) + tran).mean(axis=0)
        for cen in pep_centroids:
            d = float(np.linalg.norm(pred_centroid - cen))
            if best is None or d < best:
                best = d
    return best


def copy_aware_ligand_rmsd(exp_struct, target, pred_receptor_chain, pred_pep_coords):
    """Copy-aware, receptor-frame peptide Cα RMSD: the stricter placement metric.

    This is the consolidated home of the per-atom binding-site RMSD that the two now-deleted
    standalone RMSD scripts used to call 'rmsd_binding_site'.  Both of those did it in a NON
    copy-aware way (single nearest receptor chain, no homo-oligomer / hetero handling); this
    version reuses the exact copy-aware receptor superposition of copy_aware_centroid_distance,
    so it never snaps onto a different protein in a hetero-complex.

    Difference from the centroid distance: instead of the separation of the two Cα
    centres of mass, it returns the per-residue Cα RMSD between the transformed predicted
    peptide and the NEAREST experimental peptide copy (positional pairing over the shorter
    length, the same pairing the shape RMSD uses), minimised over valid receptor copies.
    Unlike the centroid distance this DOES penalise an orientation flip; report the two
    side by side and a low centroid distance with a high ligand RMSD flags a peptide that
    is centred in the right pocket but mis-oriented.  Returns None when no valid alignment
    is possible (same conditions as copy_aware_centroid_distance).
    """
    pred_pep_coords = np.asarray(pred_pep_coords, dtype=float)
    if pred_pep_coords.size == 0:
        return None
    receptors, peptides = _receptors_and_peptides(exp_struct, target)
    pred_rec_seq = _chain_seq(pred_receptor_chain)
    valid = [rc for rc in receptors
             if _seq_identity(_chain_seq(rc), pred_rec_seq) >= SEQ_ID_THRESHOLD]
    if not valid or not peptides:
        return None
    pep_coords = [_ca_coords(pc) for pc in peptides]
    best = None
    for rc in valid:
        exp_rec_CA, pred_rec_CA = get_aligned_ca_pairs(rc, pred_receptor_chain)
        if len(exp_rec_CA) < 3:
            continue
        sup = Superimposer()
        sup.set_atoms(exp_rec_CA, pred_rec_CA)
        rot, tran = sup.rotran
        moved = np.dot(pred_pep_coords, rot) + tran
        for exp_pc in pep_coords:
            n = min(len(moved), len(exp_pc))
            if n == 0:
                continue
            diff = moved[:n] - exp_pc[:n]
            r = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
            if best is None or r < best:
                best = r
    return best


# ── Step 1: CSV loaders ───────────────────────────────────────────────────────

# Load only rows whose pipeline run completed without errors. The "OK" status filter
# skips entries that failed during docking, minimisation, or scoring so that we never
# attempt RMSD calculations on partial or corrupt prediction outputs. The binding
# affinity is not stored in affinity_smiles_results.csv, so it is joined in by PDB
# from the "Binding affinity (Kcal/mol)" column of CPSet_dataset.csv.
def load_pipeline(path):
    """Return {PDB: row_dict} for all OK rows in affinity_smiles_results.csv.
    Joins binding_affinity from CPSet_dataset.csv."""
    cpset_affinity = {}
    with open(CPSET_CSV, newline="") as f:
        for row in csv.DictReader(f):
            cpset_affinity[row["PDB"].strip()] = row.get(
                "Binding affinity (Kcal/mol)", "").strip()
    rows = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["status"].strip() == "OK":
                pdb = row["PDB"].strip()
                row["binding_affinity"] = cpset_affinity.get(pdb, "")
                rows[pdb] = row
    return rows


# Load the peptide length per PDB from the single "Length" column of CPSet_dataset.csv.
# Two keys are still returned because downstream code consumes them for distinct purposes,
# but with this dataset both derive from the same value:
#   smiles_ca_count: expected number of Cα atoms from the SMILES backbone walk. Used to
#                    validate that find_ca_indices found the expected number of Cα atoms
#                    and that the predicted CIF contains the correct number of heavy atoms.
#   exp_ca_count:    reference length when selecting the peptide chain from the
#                    experimental structure.
# CPSet_dataset.csv provides only one length column, so unlike the original ht_peptides.csv
# (which carried separate aminoacid_length and Length_CPSet columns) the two counts are
# identical here.
def load_peptide_lengths(path):
    """Return {PDB: {smiles_ca_count, exp_ca_count}} from CPSet_dataset.csv."""
    lengths = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            pdb = row["PDB"].strip()
            length = int(row["Length"].strip())
            lengths[pdb] = {
                "smiles_ca_count": length,
                "exp_ca_count":    length,
            }
    return lengths


# ── Step 1: Download missing experimental PDB files ───────────────────────────

def download_experimental(pdbs):
    """Download .pdb files from RCSB for all PDB IDs not already in EXP_DIR."""
    for pdb in pdbs:
        dest = os.path.join(EXP_DIR, f"{pdb}.pdb")
        if os.path.exists(dest):
            continue
        url = f"https://files.rcsb.org/download/{pdb}.pdb"
        print(f"  Downloading {pdb}...", end=" ", flush=True)
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        with open(dest, "wb") as fh:
            fh.write(r.content)
        print("done")
        time.sleep(0.1)  # rate-limit RCSB requests


# ── Step 2: Chain identification ──────────────────────────────────────────────

# Identify the receptor and peptide chains from an experimental multi-chain structure.
#
# A naive "longest chain = receptor" rule breaks for homo-dimers and hexamers, where
# the receptor is composed of multiple identical subunits each similar in length to the
# peptide. Instead we use a two-step, peptide-first approach:
#   1. Peptide-first selection: find the chain whose Cα count is closest to the known
#      peptide length, restricting candidates to chains with at most twice that length
#      to prevent large receptor subunits from being misidentified as the peptide.
#   2. Nearest-receptor selection: among all remaining chains that are clearly larger
#      than the peptide, pick the one whose centroid is spatially closest to the peptide
#      centroid. This correctly handles oligomeric receptors where multiple subunits are
#      present: we want the subunit that actually contacts the bound peptide.
def identify_exp_chains(exp_struct, target_length):
    model = next(exp_struct.get_models())
    all_chains = list(model.get_chains())

    # Candidate peptide chains are those with at most twice the expected peptide Cα count,
    # which filters out large receptor chains while tolerating minor length discrepancies.
    peptide_candidates = [c for c in all_chains if len(get_ca_residues(c)) <= target_length * 2]
    peptide = min(peptide_candidates, key=lambda c: abs(len(get_ca_residues(c)) - target_length))

    # Receptor candidates are chains clearly larger than the peptide.
    receptor_candidates = [c for c in all_chains if len(get_ca_residues(c)) > target_length * 2]
    if not receptor_candidates:
        # Edge case: single-chain entry or peptide spans most of the structure.
        longest = max(all_chains, key=lambda c: (len(get_ca_residues(c)), c.id))
        return longest, None

    # Compute the peptide centroid and pick the receptor subunit closest to it,
    # selecting the subunit that forms the actual binding interface.
    peptide_ca_residues = get_ca_residues(peptide)
    peptide_centroid = np.mean([r["CA"].get_vector().get_array() for r in peptide_ca_residues], axis=0)

    def receptor_dist(c):
        ca_residues = get_ca_residues(c)
        centroid = np.mean([r["CA"].get_vector().get_array() for r in ca_residues], axis=0)
        return np.linalg.norm(centroid - peptide_centroid)

    receptor = min(receptor_candidates, key=receptor_dist)
    return receptor, peptide


# Identify the receptor (chain A) and peptide (chain B) from a Boltz-2 predicted CIF.
#
# Boltz-2 consistently labels the receptor as chain A and the peptide as chain B, so
# direct lookup by chain ID is the primary path. The atom-count fallback handles
# unusual outputs (e.g., multi-chain receptors, chain-label bugs) where A/B are absent:
# the largest chain by atom count is taken as the receptor, and the remaining chain
# whose atom count best matches the SMILES atom count is taken as the peptide,
# ensuring we select the right ligand regardless of chain labelling.
def identify_pred_chains(pred_struct, smiles_atom_count, pdb_id):
    model = next(pred_struct.get_models())
    chains = {c.id: c for c in model.get_chains()}

    def atom_count(c):
        return sum(1 for _ in c.get_atoms())

    if "A" in chains and "B" in chains:
        receptor = chains["A"]
        peptide  = chains["B"]
        # Sanity-check: warn if the predicted peptide atom count disagrees with SMILES,
        # which would invalidate the index-based Cα selection used downstream.
        actual = atom_count(peptide)
        if actual != smiles_atom_count:
            print(
                f"  WARNING {pdb_id}: chain B has {actual} atoms, "
                f"expected {smiles_atom_count} from SMILES"
            )
        return receptor, peptide

    # Fallback: A/B labels not found, so use atom-count heuristic.
    print(
        f"  WARNING {pdb_id}: chains A/B not found (have {list(chains.keys())}), "
        f"using atom-count fallback"
    )
    chain_list = list(chains.values())
    chains_sorted = sorted(chain_list, key=lambda c: -atom_count(c))
    receptor = chains_sorted[0]
    remaining = chains_sorted[1:]
    peptide = min(remaining, key=lambda c: abs(atom_count(c) - smiles_atom_count))
    return receptor, peptide


# ── Step 3: Backbone walk to find CA atom indices in SMILES ───────────────────

# The experimental structure stores the peptide as a standard amino-acid chain with
# named CA atoms. The predicted structure stores the peptide as a small molecule
# (ligand record) whose atoms have no names, only sequential indices. SMILES is the
# bridge: we parse the same SMILES string that was used to generate the prediction,
# identify Cα atom indices in the molecular graph, and use those indices to select
# the corresponding atoms from the predicted ligand residue. This gives a consistent
# set of Cα-equivalent atoms across both structures without relying on atom naming.
#
# The N-Cα-C(=O) backbone pattern that anchors the walk:
#   Each amino acid contributes a repeating backbone triplet: amide N → Cα → carbonyl C.
#   is_carbonyl_c detects the carbonyl carbon by checking for a double-bonded oxygen
#   neighbour. find_backbone_n_atoms identifies amide nitrogens by verifying the
#   N-Cα-C(=O) triplet: the nitrogen must be bonded to a non-carbonyl carbon (the Cα)
#   that is itself bonded to a carbonyl carbon. find_ca_indices then steps from each
#   confirmed backbone N to its non-carbonyl carbon neighbour: that atom is the Cα.

# Return True if the atom at idx is a carbonyl carbon (C double-bonded to O).
def is_carbonyl_c(mol, idx):
    atom = mol.GetAtomWithIdx(idx)
    if atom.GetSymbol() != "C":
        return False
    return any(
        mol.GetAtomWithIdx(n.GetIdx()).GetSymbol() == "O"
        and mol.GetBondBetweenAtoms(idx, n.GetIdx()).GetBondTypeAsDouble() == 2.0
        for n in atom.GetNeighbors()
    )


# Find all backbone amide nitrogens in the molecule by walking the N-Cα-C(=O) triplet.
# A nitrogen qualifies as a backbone N only if it is bonded to a non-carbonyl carbon
# (candidate Cα) that is in turn bonded to a carbonyl carbon, confirming the full triplet.
def find_backbone_n_atoms(mol):
    backbone_ns = []
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "N":
            continue
        n_idx = atom.GetIdx()
        for c in atom.GetNeighbors():
            if c.GetSymbol() != "C" or is_carbonyl_c(mol, c.GetIdx()):
                continue
            for c2 in mol.GetAtomWithIdx(c.GetIdx()).GetNeighbors():
                if c2.GetIdx() != n_idx and is_carbonyl_c(mol, c2.GetIdx()):
                    backbone_ns.append(n_idx)
                    break
            else:
                continue
            break
    return backbone_ns


# Parse the SMILES and return the RDKit molecule and a sorted list of Cα atom indices.
# For each backbone N, the Cα is the unique non-carbonyl carbon neighbour. When two
# such candidates exist (e.g., in proline-like rings where N is in a ring), we pick
# the more-connected one (more neighbours = more substituted = sidechain-bearing Cα);
# ties are broken by taking the higher atom index for determinism across runs.
def find_ca_indices(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, []
    backbone_ns = find_backbone_n_atoms(mol)
    ca_indices = []
    for n_idx in backbone_ns:
        n_atom = mol.GetAtomWithIdx(n_idx)
        c_neighbors = [
            n for n in n_atom.GetNeighbors()
            if n.GetSymbol() == "C" and not is_carbonyl_c(mol, n.GetIdx())
        ]
        if len(c_neighbors) == 1:
            ca_indices.append(c_neighbors[0].GetIdx())
        elif len(c_neighbors) == 2:
            # Ambiguous: pick by neighbour count, break ties by atom index.
            c_a, c_b = c_neighbors
            deg_a = len(list(c_a.GetNeighbors()))
            deg_b = len(list(c_b.GetNeighbors()))
            if deg_a > deg_b:
                ca_indices.append(c_a.GetIdx())
            elif deg_b > deg_a:
                ca_indices.append(c_b.GetIdx())
            else:
                ca_indices.append(max(c_a.GetIdx(), c_b.GetIdx()))
    return mol, sorted(set(ca_indices))


# Pair experimental and predicted Cα atoms by sequence alignment rather than by
# position. Positional pairing (residue i vs residue i) fails whenever one structure
# has a gap: a missing or extra residue shifts all subsequent pairs, inflating the
# RMSD with spurious mismatches that reflect the gap rather than structural deviation.
# Global sequence alignment (Needleman-Wunsch via Bio.Align.PairwiseAligner) inserts
# explicit gap characters so that only positions where both structures have a residue
# contribute to the comparison, giving a physically meaningful Cα RMSD.
def get_aligned_ca_pairs(exp_chain, pred_chain):
    """Return two equal-length lists of CA atoms paired by sequence alignment.

    Uses global sequence alignment so that missing residues in either structure
    do not cause a positional shift in the pairing. Only positions where both
    structures have a residue are included.
    """
    exp_residues  = [r for r in exp_chain.get_residues() if "CA" in r]
    pred_residues = [r for r in pred_chain.get_residues() if "CA" in r]

    exp_seq  = "".join(seq1(r.get_resname()) for r in exp_residues)
    pred_seq = "".join(seq1(r.get_resname()) for r in pred_residues)

    # Positional pairing: a safe fallback used whenever the full alignment is
    # skipped or fails. Pairs residue i with residue i up to the shorter length.
    def _positional(reason):
        n = min(len(exp_residues), len(pred_residues))
        print(f"  WARNING: {reason}, falling back to positional pairing (n={n})")
        return [r["CA"] for r in exp_residues[:n]], [r["CA"] for r in pred_residues[:n]]

    if not exp_seq or not pred_seq:
        return _positional("empty sequence")

    # Size guard: the alignment builds an O(len(exp)*len(pred)) matrix. Above the
    # cap, skip it to bound memory/time on pathological receptors (see MAX_ALIGN_CELLS).
    if len(exp_seq) * len(pred_seq) > MAX_ALIGN_CELLS:
        return _positional(
            f"alignment matrix too large ({len(exp_seq)}x{len(pred_seq)} cells)"
        )

    # Needleman-Wunsch: match=2, mismatch=-1, gap open=-2, gap extend=-0.5
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -2
    aligner.extend_gap_score = -0.5
    # CRITICAL: aligner.align() returns a LAZY iterator over EVERY co-optimal
    # alignment. For repetitive sequences that count is combinatorial (billions),
    # so calling list() on it exhausts all RAM and can freeze/reboot the machine.
    # Index [0] materializes only the first (representative) alignment instead.
    try:
        alignment = aligner.align(exp_seq, pred_seq)[0]
    except (MemoryError, OverflowError, IndexError, ValueError) as e:
        return _positional(f"sequence alignment failed ({type(e).__name__})")

    aligned_exp  = alignment[0]
    aligned_pred = alignment[1]

    exp_ca, pred_ca = [], []
    ei, pi = 0, 0
    for ae, ap in zip(aligned_exp, aligned_pred):
        if ae != "-" and ap != "-":
            exp_ca.append(exp_residues[ei]["CA"])
            pred_ca.append(pred_residues[pi]["CA"])
        if ae != "-":
            ei += 1
        if ap != "-":
            pi += 1
    return exp_ca, pred_ca


# ── Step 7: Confidence scores ─────────────────────────────────────────────────

# Read the Boltz-2 confidence scores for a given PDB and return a flat dict.
# The raw boltz_results directories (with their per-prediction confidence JSON files)
# were not copied into bronto_results (only the run log was), so scores are looked up
# by PDB from logs/prediction_log_stage2.csv instead. That log carries only a subset of
# the original JSON metrics (confidence, iptm, plddt), so the richer fields are filled
# with 0.0, and the available values are mapped onto the original output schema to keep
# the downstream CSV columns unchanged. Missing values (blank cells or an absent PDB row)
# also fall back to 0.0.
#
# Metric meanings (sourced from the log columns shown in parentheses):
#   confidence_score:       Boltz-2 composite confidence              (log: confidence)
#   ptm:                    predicted TM-score; log has no separate pTM, so it reuses
#                           the composite confidence                  (log: confidence)
#   iptm:                   interface TM-score                        (log: iptm)
#   complex_plddt:          mean pLDDT across all residues            (log: plddt)
#   complex_iplddt:         interface pLDDT; log has no separate value, reuses plddt
#   complex_pde:            predicted distance error  (not in log → 0.0)
#   complex_ipde:           interface distance error  (not in log → 0.0)
#   peptide_ptm:            per-peptide pTM           (not in log → 0.0)
#   receptor_peptide_iptm:  receptor–peptide ipTM; reuses the log iptm value
def read_confidence(pdb):
    """Read confidence scores from prediction_log_stage2.csv."""
    with open(LOG_CSV, newline="") as f:
        for row in csv.DictReader(f):
            if row["PDB"].strip() == pdb:
                def _f(key):
                    v = row.get(key, "").strip()
                    return float(v) if v else 0.0
                return {
                    "confidence_score":      _f("confidence"),
                    "ptm":                   _f("confidence"),
                    "iptm":                  _f("iptm"),
                    "complex_plddt":         _f("plddt"),
                    "complex_iplddt":        _f("plddt"),
                    "complex_pde":           0.0,
                    "complex_ipde":          0.0,
                    "peptide_ptm":           0.0,
                    "receptor_peptide_iptm": _f("iptm"),
                }
    return {k: 0.0 for k in [
        "confidence_score", "ptm", "iptm", "complex_plddt",
        "complex_iplddt", "complex_pde", "complex_ipde",
        "peptide_ptm", "receptor_peptide_iptm",
    ]}


# ── Stage 1 (modifications mode) RMSD ─────────────────────────────────────────

# Evaluate a Stage 1 prediction. Unlike Stage 2 (where the peptide is a SMILES
# ligand needing a backbone walk), Stage 1 CIFs store the peptide as an ordinary
# protein chain with named CA atoms, so the Cα atoms are read directly, with no SMILES
# parsing or index mapping. The two metrics mirror the Stage 2 definitions:
#   s1_centroid_distance:   copy-aware; nearest experimental peptide-copy centroid after
#                           aligning onto a matching receptor copy (pocket location,
#                           flip-insensitive). See copy_aware_centroid_distance.
#   s1_rmsd_peptide_shape:  best-fit peptide superimposition  (conformation quality)
# Returns a metrics dict, or None on any failure (missing CIF, chain ID failure, etc.).
def calc_stage1_rmsd(pdb, exp_ca_count):
    # 1. Locate the Stage 1 CIF: prefer the *_best.cif, fall back to *_model_0.cif.
    cif_path, cif_used = None, None
    for name in (f"{pdb}_best.cif", f"{pdb}_model_0.cif"):
        candidate = os.path.join(STAGE1_DIR, name)
        if os.path.exists(candidate):
            cif_path, cif_used = candidate, name
            break
    if cif_path is None:
        return None

    try:
        # 2. Parse the Stage 1 prediction.
        pred_struct = MMCIFParser(QUIET=True).get_structure(pdb + "_s1", cif_path)

        # 3. Load the experimental structure.
        exp_pdb = os.path.join(EXP_DIR, f"{pdb}.pdb")
        if not os.path.exists(exp_pdb):
            return None
        exp_struct = PDBParser(QUIET=True).get_structure(pdb + "_s1exp", exp_pdb)

        # 4. Identify one experimental peptide chain (for the shape RMSD; any identical
        #    copy has ~the same conformation). The centroid uses all copies (step 7).
        _, exp_peptide = identify_exp_chains(exp_struct, exp_ca_count)
        if exp_peptide is None:
            return None

        pred_chains = list(next(pred_struct.get_models()).get_chains())
        if not pred_chains:
            return None

        # 5. Peptide chain: CA count closest to exp_ca_count, among chains no larger
        #    than twice that count (keeps a small receptor from being mistaken for it).
        peptide_candidates = [c for c in pred_chains if len(get_ca_residues(c)) <= exp_ca_count * 2]
        if not peptide_candidates:
            return None
        pred_peptide = min(peptide_candidates,
                           key=lambda c: abs(len(get_ca_residues(c)) - exp_ca_count))

        # 6. Receptor chain: the one with the most CA atoms.
        pred_receptor = max(pred_chains, key=lambda c: len(get_ca_residues(c)))
        if pred_receptor.id == pred_peptide.id:
            return None  # need two distinct chains

        # 7. Copy-aware centroid distance: align the predicted receptor onto each matching
        #    experimental receptor copy and report the distance to the nearest experimental
        #    peptide copy. Handles homo-oligomers and never matches a different chain in a
        #    hetero-complex. See copy_aware_centroid_distance.
        pred_pep_CA = [r["CA"] for r in get_ca_residues(pred_peptide)]
        if not pred_pep_CA:
            return None
        pred_pep_coords = np.array([a.get_coord() for a in pred_pep_CA])
        s1_centroid_distance = copy_aware_centroid_distance(
            exp_struct, exp_ca_count, pred_receptor, pred_pep_coords)
        if s1_centroid_distance is None:
            return None

        # 7b. Copy-aware receptor-frame ligand RMSD (stricter, orientation-sensitive
        #     placement metric; consolidated from the deleted RMSD scripts).
        s1_ligand_rmsd = copy_aware_ligand_rmsd(
            exp_struct, exp_ca_count, pred_receptor, pred_pep_coords)

        # 8. Shape RMSD: direct best-fit superimposition of the paired peptide CA atoms.
        #    Needs ≥3 paired atoms for a non-degenerate fit; left blank otherwise so a
        #    tiny peptide still yields a centroid distance.
        exp_pep_CA = [r["CA"] for r in get_ca_residues(exp_peptide)]
        n = min(len(exp_pep_CA), len(pred_pep_CA))
        s1_rmsd_peptide_shape = ""
        if n >= 3:
            sup2 = Superimposer()
            sup2.set_atoms(exp_pep_CA[:n], pred_pep_CA[:n])
            s1_rmsd_peptide_shape = float(sup2.rms)

        # 9. Return the Stage 1 metrics.
        return {
            "s1_centroid_distance":  s1_centroid_distance,
            "s1_rmsd_peptide_shape": s1_rmsd_peptide_shape,
            "s1_n_ca":               n,
            "s1_cif_used":           cif_used,
            "s1_ligand_rmsd":        "" if s1_ligand_rmsd is None else s1_ligand_rmsd,
        }
    except Exception as e:
        print(f"  Stage 1 RMSD failed for {pdb}: {e}")
        return None


# ── No-pocket (SMILES, no pocket hint) RMSD ───────────────────────────────────

# Evaluate the no-pocket prediction for one PDB. The no-pocket condition is a THIRD
# run alongside Stage 1 and Stage 2: a SMILES prediction made WITHOUT a pocket hint.
# Its CIF has the IDENTICAL unlabelled-ligand format as a Stage 2 SMILES prediction
# (atoms carry only sequential indices, no names), so the metrics are computed with the
# exact same logic Stage 2 uses inline in main(): identify_pred_chains to find the
# receptor/ligand chains, the SMILES-derived ca_indices to select the Cα-equivalent
# atoms, the copy-aware receptor superposition (copy_aware_centroid_distance), and a
# best-fit Superimposer for the peptide shape RMSD: the SAME functions, not copies of
# them. exp_struct, exp_ca_count, ca_indices, smiles_atom_count and exp_CA_atoms are
# reused from the Stage 2 work in main(): the no-pocket prediction is the SAME peptide,
# so the SMILES backbone walk and the experimental peptide chain are unchanged.
#
# CIF layout: <nopocket_dir>/<PDB>/<PDB>_model_0.cif.
# Returns the np_* metrics dict, or None when the CIF is missing or the calculation
# fails (the caller then leaves the np_* cells blank for that PDB, never skipping it).
def calc_nopocket_rmsd(pdb, nopocket_dir, exp_struct, exp_ca_count,
                       ca_indices, smiles_atom_count, exp_CA_atoms):
    cif_path = os.path.join(nopocket_dir, pdb, f"{pdb}_model_0.cif")
    if not os.path.exists(cif_path):
        return None
    try:
        pred_struct = MMCIFParser(QUIET=True).get_structure(pdb + "_np", cif_path)
        pred_receptor, pred_peptide = identify_pred_chains(pred_struct, smiles_atom_count, pdb)

        # The predicted peptide is stored as a single "residue"; extract its atoms.
        lig_res    = list(pred_peptide.get_residues())[0]
        pred_atoms = list(lig_res.get_atoms())

        # Same atom-count guard as Stage 2: index-based Cα selection is only valid when
        # the CIF and SMILES describe the same molecule. Unlike Stage 2 (which SKIPs the
        # whole entry) a mismatch here just leaves the np_* cells blank for this PDB.
        if len(pred_atoms) != smiles_atom_count:
            print(f"  No-pocket {pdb}: SMILES has {smiles_atom_count} atoms, "
                  f"predicted has {len(pred_atoms)}, leaving np_* blank")
            return None

        pred_CA_atoms   = [pred_atoms[i] for i in ca_indices]
        pred_pep_coords = np.array([pred_atoms[i].get_coord() for i in ca_indices])

        # Copy-aware centroid distance: identical call/semantics as the Stage 2 column.
        np_centroid_distance = copy_aware_centroid_distance(
            exp_struct, exp_ca_count, pred_receptor, pred_pep_coords)
        if np_centroid_distance is None:
            return None

        # Best-fit peptide shape RMSD: same ≥3-paired-atom rule as Stage 2.
        n = min(len(exp_CA_atoms), len(pred_CA_atoms))
        np_rmsd_peptide_shape = ""
        if n >= 3:
            sup = Superimposer()
            sup.set_atoms(exp_CA_atoms[:n], pred_CA_atoms[:n])
            np_rmsd_peptide_shape = float(sup.rms)

        return {
            "np_centroid_distance":  np_centroid_distance,
            "np_rmsd_peptide_shape": np_rmsd_peptide_shape,
            "np_n_ca":               n,
            "np_cif_used":           f"{pdb}_model_0.cif",
        }
    except Exception as e:
        print(f"  No-pocket RMSD failed for {pdb}: {e}")
        return None


# ── Main ──────────────────────────────────────────────────────────────────────

def main(nopocket_dir=None):
    """Drive the full RMSD evaluation pipeline.

    For each PDB entry that has an OK SMILES and a Boltz2 prediction:
      1. Download experimental PDB if absent.
      2. Parse experimental structure; identify receptor and peptide chains.
      3. Stage 2 (SMILES): walk the SMILES backbone to find Cα indices, then compute
         the copy-aware centroid distance and shape RMSD against the predicted ligand.
      4. Classify the binding_mode and derive the in_scope flag.
      5. Stage 1 (modifications): compute the same two metrics directly from the
         Stage 1 protein-chain CIF (see calc_stage1_rmsd).
      6. Read Boltz-2 confidence scores.
    Write the single comparison CSV (rmsd_results.csv), then print statistics computed
    over in_scope entries only.
    """
    # Safety net: cap memory before any heavy work so a runaway allocation is a
    # catchable MemoryError (→ clean SKIP below) rather than a system freeze.
    print("=== Step 0: setting memory cap ===")
    set_memory_limit(MEM_LIMIT_GB)
    print()

    # CSV schema: the np_* block is present only when --nopocket-dir is given, so the
    # output file is byte-for-byte identical to before when the flag is absent.
    fieldnames = build_fieldnames(nopocket_dir is not None)
    if nopocket_dir is not None:
        print(f"No-pocket condition enabled: reading CIFs from {nopocket_dir}\n")

    pipeline    = load_pipeline(PIPELINE_CSV)
    pep_lengths = load_peptide_lengths(CPSET_CSV)

    pdbs  = sorted(pipeline.keys())
    total = len(pdbs)

    REF_DIR = os.path.join(RESULTS_DIR, "reference_structures")
    os.makedirs(REF_DIR, exist_ok=True)

    # Resume: pick up rows from a previous run and skip those PDBs.
    results, done = load_existing_results()
    if done:
        print(f"Resuming: {len(done)} entries already in {os.path.basename(OUT_CSV)} will be skipped.\n")

    print(f"Found {total} OK entries in affinity_smiles_results.csv\n")
    print("=== Step 1: downloading missing experimental structures ===")
    download_experimental(pdbs)
    print()

    pdb_parser   = PDBParser(QUIET=True)
    mmcif_parser = MMCIFParser(QUIET=True)
    skipped = 0

    print("=== Steps 2-8: computing RMSD and reading confidence scores ===")
    for idx, pdb in enumerate(pdbs, 1):
        label = f"[{idx:02d}/{total:02d}] {pdb}"
        if pdb in done:
            print(f"{label} ... already done (resumed)")
            continue
        try:
            exp_pdb   = os.path.join(EXP_DIR,  f"{pdb}.pdb")
            # Prefer the shape-hint best model (lowest constraint violation, saved as
            # *_best.cif by Boltz2_predictor) and fall back to model_0, mirroring the
            # Stage 1 CIF lookup above.
            pred_cif  = os.path.join(PRED_DIR, f"{pdb}_best.cif")
            if not os.path.exists(pred_cif):
                pred_cif = os.path.join(PRED_DIR, f"{pdb}_model_0.cif")

            # Skip entries with any missing file; both are required for RMSD.
            missing = [p for p in (exp_pdb, pred_cif) if not os.path.exists(p)]
            if missing:
                names = ", ".join(os.path.basename(p) for p in missing)
                print(f"{label} ... SKIPPED (missing: {names})")
                skipped += 1
                continue

            pep_info = pep_lengths.get(pdb)
            if pep_info is None:
                print(f"{label} ... SKIPPED (no entry in CPSet_dataset.csv)")
                skipped += 1
                continue
            smiles_ca_count = pep_info["smiles_ca_count"]  # from backbone walk
            exp_ca_count    = pep_info["exp_ca_count"]     # from crystal structure

            smiles = pipeline[pdb]["smiles"].strip()

            # Step 3: backbone walk to find CA indices
            mol, ca_indices = find_ca_indices(smiles)
            if mol is None:
                print(f"{label} ... SKIPPED (RDKit could not parse SMILES)")
                skipped += 1
                continue

            if len(ca_indices) != smiles_ca_count:
                print(f"  WARNING {pdb}: found {len(ca_indices)} CA indices, expected {smiles_ca_count}")

            # Step 2: parse experimental structure and identify chains
            exp_struct = pdb_parser.get_structure(pdb, exp_pdb)
            # Use exp_ca_count (crystal length) to identify the peptide chain in the experiment.
            exp_receptor, exp_peptide = identify_exp_chains(exp_struct, exp_ca_count)
            if exp_peptide is None:
                print(f"{label} ... SKIPPED (only one chain in experimental structure)")
                skipped += 1
                continue

            # Save trimmed reference PDB for manual inspection.
            io = PDBIO()
            io.set_structure(exp_struct)
            ref_path = os.path.join(REF_DIR, f"{pdb}_ref.pdb")
            io.save(ref_path, ChainSelect({exp_receptor.id, exp_peptide.id}))

            # Total number of heavy atoms in the SMILES molecule.
            smiles_atom_count = mol.GetNumAtoms()

            # Parse the predicted CIF once. copy_aware_centroid_distance applies its rigid
            # transforms to coordinate copies (never mutating the structure), and the shape
            # RMSD's Superimposer is frame-independent, so a single parse suffices.
            pred_struct = mmcif_parser.get_structure(pdb, pred_cif)
            # Use smiles_atom_count (total atoms) for chain identification in predicted CIF.
            pred_receptor, pred_peptide = identify_pred_chains(pred_struct, smiles_atom_count, pdb)

            # Extract ligand atoms. The predicted peptide is stored as a single "residue".
            lig_res    = list(pred_peptide.get_residues())[0]
            pred_atoms = list(lig_res.get_atoms())

            # Atom count validation: the SMILES total atom count must exactly match the
            # number of atoms in the predicted ligand residue. A mismatch means the CIF
            # and SMILES describe different molecules; index-based Cα selection would then
            # select the wrong atoms, making any downstream RMSD meaningless.
            actual_atoms   = len(pred_atoms)
            expected_atoms = smiles_atom_count
            if expected_atoms != actual_atoms:
                print(
                    f"{label} ... SKIPPED "
                    f"(SMILES has {expected_atoms} atoms, predicted has {actual_atoms})"
                )
                skipped += 1
                continue

            # Step 4: build matched CA lists
            # Select atoms from the predicted ligand at the SMILES-derived Cα indices;
            # these are the Cα-equivalent atoms for direct RMSD comparison.
            pred_CA_atoms_original = [pred_atoms[i] for i in ca_indices]

            # Get all Cα atoms from the experimental peptide chain.
            exp_residues = get_ca_residues(exp_peptide)
            exp_CA_atoms = [r["CA"] for r in exp_residues]

            # Use the shorter list length to avoid index-out-of-range errors.
            n = min(len(exp_CA_atoms), len(pred_CA_atoms_original))
            if abs(len(exp_CA_atoms) - len(pred_CA_atoms_original)) > 1:
                print(
                    f"  WARNING {pdb}: exp has {len(exp_CA_atoms)} CA, "
                    f"pred has {len(pred_CA_atoms_original)} CA"
                )

            # Step 5: copy-aware centroid distance. Align the predicted receptor onto each
            # matching experimental receptor copy and report the distance to the nearest
            # experimental peptide copy (flip-insensitive; never matches a different chain in
            # a hetero-complex). See copy_aware_centroid_distance.
            pred_pep_coords = np.array([pred_atoms[i].get_coord() for i in ca_indices])
            s2_centroid_distance = copy_aware_centroid_distance(
                exp_struct, exp_ca_count, pred_receptor, pred_pep_coords)
            if s2_centroid_distance is None:
                print(f"{label} ... SKIPPED (no valid receptor/peptide copy for centroid)")
                skipped += 1
                continue

            # Step 5b: copy-aware receptor-frame ligand RMSD (stricter placement metric,
            # orientation-sensitive). Same copy-aware superposition as the centroid, but
            # per-residue Cα RMSD to the nearest peptide copy. See copy_aware_ligand_rmsd.
            s2_ligand_rmsd = copy_aware_ligand_rmsd(
                exp_struct, exp_ca_count, pred_receptor, pred_pep_coords)

            # Step 6: peptide shape RMSD (Q2): best-fit superimposition of the peptide alone.
            # Independent of placement, this measures the intrinsic shape similarity of the two
            # peptide conformations: a low shape RMSD with a high centroid distance indicates
            # correct fold but wrong pocket location. Needs ≥3 paired atoms for a non-degenerate
            # fit; left blank otherwise so a tiny peptide still yields a centroid distance.
            s2_rmsd_peptide_shape = ""
            if n >= 3:
                sup2 = Superimposer()
                sup2.set_atoms(exp_CA_atoms[:n], pred_CA_atoms_original[:n])
                s2_rmsd_peptide_shape = float(sup2.rms)

            # Step 7: classify the experimental binding context relative to the receptor we
            # modelled (single / peptide_copy / receptor_copy / interface / hetero) and flag
            # whether the entry is in scope for the aggregate statistics.
            binding_mode = classify_binding_mode(exp_struct, exp_ca_count, _chain_seq(pred_receptor))
            in_scope = binding_mode in ("single", "peptide_copy", "receptor_copy")

            # Step 8: confidence scores
            conf = read_confidence(pdb)
            pipe = pipeline[pdb]

            # Step 9: Stage 1 (modifications-mode) RMSD for the same PDB. None when
            # there is no usable Stage 1 prediction; the s1_* cells are then blank.
            stage1 = calc_stage1_rmsd(pdb, exp_ca_count)

            row = {
                "PDB":                   pdb,
                "bond_type":             pipe.get("p2smi_label", "").strip(),
                "s2_centroid_distance":  s2_centroid_distance,
                "s2_rmsd_peptide_shape": s2_rmsd_peptide_shape,
                "s2_n_ca":               n,
                "s1_centroid_distance":  "",
                "s1_rmsd_peptide_shape": "",
                "s1_n_ca":               "",
                "s1_cif_used":           "",
                "binding_mode":          binding_mode,
                "in_scope":              in_scope,
                "binding_affinity":      pipe["binding_affinity"],
                "iptm":                  conf["iptm"],
                "confidence_score":      conf["confidence_score"],
                "s2_ligand_rmsd":        "" if s2_ligand_rmsd is None else s2_ligand_rmsd,
                "s1_ligand_rmsd":        "",   # filled from stage1 below when available
            }
            if stage1 is not None:
                row.update(stage1)

            # Step 9b: No-pocket (SMILES prediction without a pocket hint) RMSD for the
            # same PDB, when --nopocket-dir is supplied. Same SMILES-mode logic as Stage 2
            # above, just a different CIF; a missing CIF or any failure leaves the np_*
            # cells blank for this PDB without skipping the entry. The np_* keys are only
            # added to the row when the flag is set, so a no-flag run is unchanged.
            if nopocket_dir is not None:
                nopocket = calc_nopocket_rmsd(
                    pdb, nopocket_dir, exp_struct, exp_ca_count,
                    ca_indices, smiles_atom_count, exp_CA_atoms)
                row.update(nopocket if nopocket is not None else {
                    "np_centroid_distance":  "",
                    "np_rmsd_peptide_shape": "",
                    "np_n_ca":               "",
                    "np_cif_used":           "",
                })

            results.append(row)

            # Checkpoint: flush to disk now so this entry's work survives a crash
            # (or an OOM-killed later entry) and a re-run can resume past it.
            write_outputs(results, fieldnames)

            s1_str = (
                f" | s1 centroid={stage1['s1_centroid_distance']:.2f}Å"
                if stage1 is not None else " | s1 n/a"
            )
            print(
                f"{label} ... s2 centroid={s2_centroid_distance:.2f}Å n={n}{s1_str}"
            )

        except Exception as e:
            print(f"{label} ... SKIPPED (error: {e})")
            traceback.print_exc()
            skipped += 1

    # Final write. Each successful entry already flushed via write_outputs(); this
    # final call ensures a consistent file even if the run ended with skips only.
    write_outputs(results, fieldnames)
    print(f"\nWrote {OUT_CSV}")

    # Step 10: summary
    succeeded = len(results)
    print("\n=== Summary ===")
    print(f"Total processed : {succeeded}")
    print(f"Total skipped   : {skipped}")

    if not results:
        print("No successful entries; cannot compute statistics.")
        return

    # in_scope is a bool when freshly computed and the string "True"/"False" after a
    # resume from CSV; accept either.
    def _is_true(v):
        return v is True or (isinstance(v, str) and v.strip().lower() == "true")

    def count_mode(rows, mode):
        return sum(1 for r in rows if str(r.get("binding_mode", "")) == mode)

    # Statistics are computed over in-scope entries ONLY (single / peptide_copy /
    # receptor_copy). Interface and hetero entries are kept in the CSV but excluded
    # here: a one-receptor prediction cannot reproduce their multi-chain binding.
    scoped   = [r for r in results if _is_true(r.get("in_scope"))]
    excluded = [r for r in results if not _is_true(r.get("in_scope"))]
    print(f"\nbinding_mode counts: " + ", ".join(
        f"{mode}={count_mode(results, mode)}"
        for mode in ("single", "peptide_copy", "receptor_copy", "interface", "hetero")))
    print(f"In-scope: {len(scoped)} entries | Excluded (multi-chain): {len(excluded)} "
          f"(interface={count_mode(excluded, 'interface')}, hetero={count_mode(excluded, 'hetero')})")

    if not scoped:
        print("No in-scope entries; cannot compute statistics.")
        return

    # Collect the finite float values for a column over in-scope rows. s1_* cells are
    # blank for PDBs without a usable Stage 1 prediction, so those are silently dropped.
    def col(key):
        out = []
        for r in scoped:
            try:
                v = float(r.get(key, ""))
            except (TypeError, ValueError):
                continue
            if np.isfinite(v):
                out.append(v)
        return np.array(out, dtype=float)

    def mean_str(key):
        vals = col(key)
        return f"{vals.mean():.3f} Å (n={len(vals)})" if len(vals) else "n/a"

    print(f"\nMeans over in-scope entries:")
    print(f"Mean s2_centroid_distance  : {mean_str('s2_centroid_distance')}")
    print(f"Mean s2_rmsd_peptide_shape : {mean_str('s2_rmsd_peptide_shape')}")
    print(f"Mean s1_centroid_distance  : {mean_str('s1_centroid_distance')}")
    print(f"Mean s1_rmsd_peptide_shape : {mean_str('s1_rmsd_peptide_shape')}")

    # Pearson correlation over in-scope rows where BOTH columns are finite floats. NaN
    # when fewer than two paired values exist (correlation is undefined for one point).
    def pearson(kx, ky):
        xs, ys = [], []
        for r in scoped:
            try:
                x, y = float(r.get(kx, "")), float(r.get(ky, ""))
            except (TypeError, ValueError):
                continue
            if np.isfinite(x) and np.isfinite(y):
                xs.append(x)
                ys.append(y)
        if len(xs) < 2:
            return float("nan")
        return float(np.corrcoef(xs, ys)[0, 1])

    print("\nPearson correlations (in-scope):")
    print(f"  s1_rmsd_peptide_shape vs s2_rmsd_peptide_shape : "
          f"{pearson('s1_rmsd_peptide_shape', 's2_rmsd_peptide_shape'):.4f}")
    print(f"  iptm                  vs s2_centroid_distance  : "
          f"{pearson('iptm', 's2_centroid_distance'):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Boltz2 cyclic-peptide predictions: Stage 1 vs Stage 2 RMSD "
            "metrics, optionally plus a third 'no-pocket' SMILES condition."
        )
    )
    parser.add_argument(
        "--nopocket-dir",
        default=None,
        help=(
            "Directory of no-pocket SMILES predictions (the SMILES run made WITHOUT a "
            "pocket hint), laid out as <nopocket-dir>/<PDB>/<PDB>_model_0.cif. When "
            "given, four np_* columns (np_centroid_distance, np_rmsd_peptide_shape, "
            "np_n_ca, np_cif_used) are added after the s2_ columns. When omitted, the "
            "output is unchanged."
        ),
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help=(
            "Override the results folder that ALL input/output paths are derived from "
            "(affinity_smiles_results.csv, CPSet_dataset.csv, experimental_structures/, "
            "stage2_smiles/, stage1_modifications/, logs/prediction_log_stage2.csv and "
            "rmsd_results.csv). Defaults to the built-in bronto_results path. NOTE: those "
            "input CSVs and the experimental_structures/ folder must exist under the "
            "chosen directory, or the run cannot start."
        ),
    )
    parser.add_argument(
        "--out-csv",
        default=None,
        help=(
            "Override the output CSV path specifically. Defaults to "
            "<results-dir>/rmsd_results.csv."
        ),
    )
    args = parser.parse_args()
    # Apply path overrides BEFORE main() so every derived path (and the globals the
    # helper functions read at call time) reflects them. When neither flag is given this
    # is skipped, leaving the import-time default paths; a no-flag run is unchanged.
    if args.results_dir is not None or args.out_csv is not None:
        configure_paths(args.results_dir or DEFAULT_RESULTS_DIR, out_csv=args.out_csv)
    main(nopocket_dir=args.nopocket_dir)
