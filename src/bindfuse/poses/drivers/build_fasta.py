#!/usr/bin/env python3
"""
build_fasta_pipeline.py

Converts cyclic peptides into Boltz-2 input files.  Two operating modes are
supported, selected with --mode:

  smiles (default)
    Converts 42 entries from ht_peptides.csv into SMILES via p2smi/fasta2smi,
    with RCSB sequence fetching and RDKit validation.  Results are written to
    pipeline_results.csv for consumption by Boltz2_predictor.py --mode smiles.

    Overall pipeline per entry:
      1. Fetch the FASTA sequence file from RCSB to identify all chains.
      2. Select the chain closest in length to the expected peptide length.
      3. Query the RCSB polymer-entity REST API for the full pdbx_seq_one_letter_code.
      4. Map residue codes to p2smi single-letter codes.
      5. Write a FASTA file and call p2smi's fasta2smi to generate SMILES.
      6. Validate the output SMILES with RDKit.

  modifications
    Prepares entries from CPSet_dataset.csv for Boltz-2's native modifications
    representation.  The cyclic peptide is described as a protein chain with
    cyclic: true, where non-canonical amino acids (NCAAs) are given as CCD codes
    at their exact sequence positions.  Results are written to
    modifications_results.csv for consumption by Boltz2_predictor.py --mode modifications.

    Overall pipeline per entry:
      1. Filter CPSet_dataset.csv for rows with Non-canonicala == 'N' and a
         non-empty binding affinity.
      2. Fetch FASTA and identify the peptide chain by closest-length match.
      3. Fetch the pdbx_seq_one_letter_code from the polymer entity API.
      4. Parse the raw sequence into a canonical sequence (NCAAs → 'X') plus a
         modifications list [{position, ccd}, ...].
      5. Verify the mapping with bidirectional consistency checks.
      6. Write the result to modifications_results.csv.

Both modes support --limit N for test runs and are fully resumable: rows already
present in the output CSV are skipped on the next run.

Usage:
    python3 build_fasta_pipeline.py                              # smiles mode (default)
    python3 build_fasta_pipeline.py --mode modifications         # modifications mode
    python3 build_fasta_pipeline.py --mode smiles --limit 5      # test: first 5
    python3 build_fasta_pipeline.py --mode modifications --limit 3  # test: first 3
"""

import argparse
import csv
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# openpyxl (used only by --mode affinity_ppikb) MUST be imported before the
# rdkit/numpy C extensions: loaded lazily *after* them it segfaults in
# boltzina-env (same reason ppikb_boltzina_pipeline.py imports it "before torch").
# Guarded so the boltz-env-only modes (smiles/modifications/affinity), which run
# in an env without openpyxl, still import this module fine.
try:
    import openpyxl                                          # noqa: F401
except ImportError:
    openpyxl = None

import requests
from requests.adapters import HTTPAdapter, Retry
from rdkit import Chem
from rdkit.Chem import Descriptors

# Inject the 25 missing amino acids into p2smi before anything else uses it.
# This must happen before importing p2smi.fasta2smi so that the amino-acid
# lookup tables are fully populated when fasta2smi starts processing.
from ...smiles.extend_p2smi import inject_missing_aas
inject_missing_aas(verbose=False)

import p2smi.utilities.smilesgen as sg
from p2smi.fasta2smi import generate_smiles_strings

# Reuse helpers from process_cyclic_peptides.
from ...smiles.canonical_cyclic import (
    fetch_fasta,
    _parse_fasta,
    _extract_auth_chain_ids,
    log,
)

# Redirect the log file so we don't pollute the Boltz2 process log.
from ...smiles import canonical_cyclic as _pcp

# ── Paths ─────────────────────────────────────────────────────────────────────

SCRIPT_DIR  = Path(__file__).resolve().parent
CSV_IN      = SCRIPT_DIR / "ht_peptides.csv"          # input: 42 peptide entries (smiles mode)
CSV_MOD_IN  = SCRIPT_DIR / "CPSet_dataset.csv"        # input: CPSet entries (modifications mode)
FASTA_DIR   = SCRIPT_DIR / "fasta_output"             # intermediate: mapped FASTA files
P2SMI_DIR   = SCRIPT_DIR / "p2smi_output"             # intermediate: p2smi SMILES files
RESULTS_CSV = SCRIPT_DIR / "pipeline_results.csv"     # output: one row per PDB (smiles mode)
# modifications_results.csv is written by modifications mode; read by Boltz2_predictor.py
MODIFICATIONS_RESULTS_CSV = SCRIPT_DIR / "modifications_results.csv"
# Written by detect_interface.py; consulted to decide single- vs multi-chain receptor input.
INTERFACE_RESULTS_CSV = SCRIPT_DIR / "detect_interface_results.csv"
AFFINITY_MODIFICATIONS_CSV = SCRIPT_DIR / "affinity_modifications_results.csv"
AFFINITY_SMILES_CSV        = SCRIPT_DIR / "affinity_smiles_results.csv"

# Create intermediate directories early so individual steps don't need to check.
FASTA_DIR.mkdir(exist_ok=True)
P2SMI_DIR.mkdir(exist_ok=True)

# Redirect the shared log to a pipeline-specific file so this script's output
# is not mixed into the Boltz2 prediction log.
_pcp._log_path = SCRIPT_DIR / "pipeline_log.txt"

# Column order for the smiles-mode output CSV.  The order here determines column
# order in the file and is used by both append_result() and the DictWriter header.
RESULTS_COLUMNS = [
    "PDB", "status", "smiles", "atom_count", "mol_weight",
    "binding_affinity", "error_message",
]

# Column order for the modifications-mode output CSV.
# modifications_json stores the list of {position, ccd} dicts as a JSON string
# so the entire list fits in one CSV cell without multi-line quoting issues.
MODIFICATIONS_COLUMNS = [
    "PDB", "status", "canonical_seq", "modifications_json",
    "binding_affinity", "error_message",
    # Populated from detect_interface_results.csv (see detect_interface.py):
    #   interface_class:       SINGLE_CHAIN | MULTI_COPY | INTERFACE_HOMO | HETEROCOMPLEX
    #   receptor_chains_json:  JSON list of receptor chain sequences Boltz should be
    #                          given.  Empty/[] means "use the default longest chain".
    #                          For INTERFACE_HOMO it holds every chain of the binding
    #                          pocket so the full interface is modelled.
    "interface_class", "receptor_chains_json",
]

# Column orders for the affinity-mode output CSVs.
# cyclic_flag is 'true'/'false' (string); bond_constraints_json is a JSON list
# of bond constraint dicts for the Boltz-2 YAML constraints block.
AFFINITY_MODIFICATIONS_COLUMNS = [
    "PDB", "status", "canonical_seq", "modifications_json",
    "binding_affinity", "bonds_detected", "p2smi_feasible",
    "p2smi_label", "p2smi_header", "cyclic_flag",
    "bond_constraints_json", "error_message",
]
AFFINITY_SMILES_COLUMNS = [
    "PDB", "status", "smiles", "p2smi_header", "p2smi_label",
    "atom_count", "mol_weight", "binding_affinity", "error_message",
    "source", "validation_warnings", "builder_version",
]

# ── PPIKB Stage-1 mode (--mode affinity_ppikb) ────────────────────────────────
# Structure-confidence-only track: emit a PPIKB-scale CSV in the same shape the
# predictor's affinity_modifications reader consumes, but with the receptor
# sequence carried in-row (from the xlsx) so the bronto run needs no RCSB fetch,
# and WITHOUT invoking smiles_gen (Stage 1 models the peptide as a constrained
# protein chain and needs no validated cyclic SMILES).  Consumed by
# Boltz2_predictor.py --mode affinity_ppikb.
PPIKB_XLSX          = SCRIPT_DIR / "Affinity_Dataset_branch_.xlsx"
PPIKB_SHEET         = "ppi_research"
# Input CSV for the PPIKB Stage-1 run; lives inside that run's folder so it is
# unmistakably paired with ppikb_stage1_run/{inputs,cifs,logs}/.
PPIKB_STAGE1_RUN_DIR = SCRIPT_DIR / "ppikb_stage1_run"
PPIKB_STAGE1_CSV    = PPIKB_STAGE1_RUN_DIR / "ppikb_stage1_input.csv"
PPIKB_STAGE1_COLUMNS = [
    "PDB", "status", "linear_cyclic",
    # QC: the xlsx-reported peptide length vs. the length actually modeled (the
    # deposited-chain sequence resolved from RCSB SEQRES).  length_mismatch=YES flags
    # entries where the two differ by more than PPIKB_LEN_TOLERANCE residues (usually
    # the closest-length chain heuristic picked a longer deposited construct / tag);
    # review those before folding.
    "peptide_len_hint", "modeled_len", "length_mismatch",
    # Records when the folded peptide was extended from the deposited fragment
    # back to the full reported sequence (see peptide_completion).
    "completion_note",
    "canonical_seq", "modifications_json",
    "bond_type", "cyclic_flag", "bond_constraints_json", "receptor_seq",
    "experimental_affinity_raw", "error_message",
]
# A peptide whose modeled length differs from the xlsx hint by more than this many
# residues is flagged (2 covers the common ACE/NH2 terminal-cap difference).
PPIKB_LEN_TOLERANCE = 2


def peptide_length_flag(modeled_len: int, hint: int) -> str:
    """'YES' when the modeled peptide length departs from the xlsx hint by more than
    PPIKB_LEN_TOLERANCE residues; '' when within tolerance or the hint is missing."""
    if not hint or hint <= 0:
        return ""
    return "YES" if abs(modeled_len - hint) > PPIKB_LEN_TOLERANCE else ""

# Co-crystallization solvents and non-residue ligands to strip before SMILES generation.
NON_RESIDUES = {
    'ACE', 'NH2', 'HOA', 'MPD', 'MOH', 'FMT', 'GOL',
    'MRZ', 'PL0', 'EDO', 'PEG', 'SO4', 'CL', 'NAG',
    'BME', 'DMS', 'IOD', 'BR', 'NO3', 'ZN', 'MG',
    'CA', 'NA', 'K', 'FE', 'CU', 'MN',
}

# RCSB REST API endpoint for polymer entity details.
# {pdb} is the lower-case PDB ID; {entity} is the numeric entity ID from the FASTA header.
POLYMER_ENTITY_URL = (
    "https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb}/{entity}"
)

# ── HTTP session with retries ─────────────────────────────────────────────────

def _make_session() -> requests.Session:
    """Create an HTTP session with automatic retry on common server errors.

    Retries up to 3 times with exponential back-off (1s, 2s, 4s) for the
    HTTP status codes most commonly returned by RCSB under load:
      429  Too Many Requests
      500  Internal Server Error
      502  Bad Gateway
      503  Service Unavailable
      504  Gateway Timeout
    """
    session = requests.Session()
    retry = Retry(
        total=3, backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry)
    # Mount the adapter for both http:// and https:// URLs.
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

# Module-level session shared across all RCSB requests in this script.
SESSION = _make_session()

# ── Resumability (smiles mode) ────────────────────────────────────────────────

def load_existing_results() -> dict[str, dict]:
    """Return {PDB_ID: row} for entries already written to pipeline_results.csv.

    Used at startup to build a skip-set so that successfully processed entries
    are not re-processed on subsequent runs.  PDB IDs are normalised to upper
    case for consistent lookup.
    """
    results: dict[str, dict] = {}
    if not RESULTS_CSV.exists():
        return results
    with open(RESULTS_CSV, newline="") as f:
        for row in csv.DictReader(f):
            results[row["PDB"].strip().upper()] = row
    return results


def append_result(row: dict) -> None:
    """Append one result row to pipeline_results.csv.

    Writes the CSV header on first call (when the file does not yet exist),
    then opens in append mode for all subsequent calls.  This avoids loading
    the entire file into memory for large datasets.
    """
    write_header = not RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

# ── Resumability (modifications mode) ────────────────────────────────────────

def load_existing_modifications_results() -> dict[str, dict]:
    """Return {PDB_ID: row} for entries already written to modifications_results.csv.

    This is the modifications-mode counterpart to load_existing_results().
    It provides the skip-set so that interrupted modifications runs can be resumed
    without re-processing entries that already have results.

    PDB IDs are normalised to upper case for consistent lookup because RCSB uses
    upper case but some CSV sources may have mixed case.

    Returns:
        A dict mapping upper-case PDB IDs to their result row dicts.
    """
    results: dict[str, dict] = {}
    # If the results file doesn't exist yet (first run), return an empty dict.
    if not MODIFICATIONS_RESULTS_CSV.exists():
        return results
    with open(MODIFICATIONS_RESULTS_CSV, newline="") as f:
        for row in csv.DictReader(f):
            # Normalise to upper case to match RCSB convention.
            results[row["PDB"].strip().upper()] = row
    return results


def append_modifications_result(row: dict) -> None:
    """Append one result row to modifications_results.csv.

    Mirrors the append_result() pattern used for smiles mode: writes the CSV
    header on the first call (when the file does not yet exist), then opens in
    append mode for all subsequent calls.  This keeps memory usage constant
    regardless of dataset size.

    Args:
        row: A dict with keys matching MODIFICATIONS_COLUMNS.
    """
    # Check file existence before opening to decide whether to write the header.
    write_header = not MODIFICATIONS_RESULTS_CSV.exists()
    with open(MODIFICATIONS_RESULTS_CSV, "a", newline="") as f:
        # extrasaction="ignore" keeps the write resilient if a row carries extra
        # internal keys; missing columns are written as the empty restval.
        writer = csv.DictWriter(f, fieldnames=MODIFICATIONS_COLUMNS, extrasaction="ignore")
        if write_header:
            # Write the header row once; all subsequent calls skip this branch.
            writer.writeheader()
        writer.writerow(row)


def load_interface_results() -> dict[str, dict]:
    """Return {PDB_ID: row} from detect_interface_results.csv, or {} if absent.

    Produced by detect_interface.py.  The relevant fields per row are:
      boltz_action:             KEEP_SINGLE | MULTI_CHAIN | SKIP
      classification:           SINGLE_CHAIN | MULTI_COPY | INTERFACE_HOMO | HETEROCOMPLEX
      receptor_sequences_json:  JSON list of receptor chain sequences for Boltz

    When the file is missing every entry is treated as single-chain (the previous
    behaviour), so the pipeline still runs if interface detection hasn't been done.
    """
    results: dict[str, dict] = {}
    if not INTERFACE_RESULTS_CSV.exists():
        return results
    with open(INTERFACE_RESULTS_CSV, newline="") as f:
        for row in csv.DictReader(f):
            results[row["pdb_id"].strip().upper()] = row
    return results

# ── Resumability (affinity mode) ──────────────────────────────────────────────

def load_existing_affinity_modifications() -> dict[str, dict]:
    """{PDB -> the row already written} for the modifications stage.

    A dict rather than a set of ids because the SMILES stage needs that row's
    `canonical_seq` (is the crystal short?) and `modifications_json` (which
    positions are terminal caps), and on a resume the modifications stage is
    skipped without ever computing either. Membership tests
    (`pdb_id not in existing_mods`) read identically either way.
    """
    if not AFFINITY_MODIFICATIONS_CSV.exists():
        return {}
    with open(AFFINITY_MODIFICATIONS_CSV, newline="") as f:
        return {row["PDB"].strip().upper(): row for row in csv.DictReader(f)}


def load_existing_affinity_smiles() -> set[str]:
    if not AFFINITY_SMILES_CSV.exists():
        return set()
    with open(AFFINITY_SMILES_CSV, newline="") as f:
        return {row["PDB"].strip().upper() for row in csv.DictReader(f)}


def append_affinity_modifications_result(row: dict) -> None:
    write_header = not AFFINITY_MODIFICATIONS_CSV.exists()
    with open(AFFINITY_MODIFICATIONS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=AFFINITY_MODIFICATIONS_COLUMNS, extrasaction="ignore"
        )
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def append_affinity_smiles_result(row: dict) -> None:
    # Stamped HERE rather than at each of the three call sites (OK /
    # INVALID_SMILES / ERROR) so a future exit path cannot forget it and write a
    # row that the drivers would then read as pre-versioning. See
    # smiles_gen.MOLECULE_BUILDER_VERSION for what the stamp is for.
    from ...smiles import generate as _sg_v  # local: matches the lazy import in run_affinity_pipeline
    row = {**row, "builder_version": _sg_v.MOLECULE_BUILDER_VERSION}
    write_header = not AFFINITY_SMILES_CSV.exists()
    if not write_header:
        # Appending to a file whose header predates a column writes the extra
        # value under NO header, and csv.DictReader silently buckets it into
        # restkey=None, so `srow.get("builder_version")` comes back None and
        # every appended row reads as unstamped, i.e. permanently STALE. That is
        # exactly the resume path the drivers' remediation message asks for, so
        # it must fail loudly rather than produce rows that can never verify.
        with open(AFFINITY_SMILES_CSV, newline="") as _f:
            _hdr = next(csv.reader(_f), [])
        if _hdr != AFFINITY_SMILES_COLUMNS:
            raise RuntimeError(
                f"{AFFINITY_SMILES_CSV.name} has a stale header and cannot be appended to.\n"
                f"  on disk : {_hdr}\n"
                f"  expected: {AFFINITY_SMILES_COLUMNS}\n"
                "Delete the file and re-run --mode affinity to regenerate it in full. "
                "Appending would write values the readers cannot see."
            )
    with open(AFFINITY_SMILES_CSV, "a", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=AFFINITY_SMILES_COLUMNS, extrasaction="ignore"
        )
        if write_header:
            writer.writeheader()
        writer.writerow(row)

# ── Sequence helpers ──────────────────────────────────────────────────────────

def parse_noncanonical_seq(raw: str) -> list[str]:
    """
    Parse pdbx_seq_one_letter_code into a list of residue codes.

    The RCSB one-letter-code field mixes:
      - Standard single characters for canonical amino acids: N, P, I, V, …
      - Parenthesised three-letter codes for non-canonical amino acids (NCAAs):
        (MLE), (MVA), (DAL), …

    Example:
        'N(MLE)(MVA)PIV(DAL)' → ['N', 'MLE', 'MVA', 'P', 'I', 'V', 'DAL']

    Multi-line fields from the API may contain whitespace/newlines between
    residues; the `else: i += 1` branch silently skips those characters.
    """
    residues: list[str] = []
    i = 0
    while i < len(raw):
        if raw[i] == "(":
            # Three-letter NCAA code: advance past the closing ')'.
            end = raw.index(")", i)
            residues.append(raw[i + 1 : end])
            i = end + 1
        elif raw[i].isalpha():
            # Standard single-letter canonical amino acid.
            residues.append(raw[i])
            i += 1
        else:
            i += 1  # skip whitespace / newlines in multi-line fields
    return residues


def residue_to_letter(code: str, pdb_id: str) -> str | None:
    """Map a residue code to its p2smi single-letter representation.

    Standard one-letter codes (A, C, D, …) pass through unchanged.
    Three-letter codes are resolved in two steps:
      1. CODE2NAME: three-letter RCSB code → full amino-acid name
         e.g. 'MLE' → 'N-METHYL-L-LEUCINE'
      2. all_aminos: name → entry dict with a 'Letter' key
         e.g. 'N-METHYL-L-LEUCINE' → {'Letter': 'ǆ', 'SMILES': '...', ...}

    Returns None (and logs a warning) when the code is unknown.  The caller
    drops unknown residues from the sequence rather than crashing.
    """
    if len(code) == 1:
        return code

    # Step 1: three-letter code → amino-acid name (from p2smi's lookup table).
    name = sg.CODE2NAME.get(code)
    if name is None:
        log(pdb_id, "WARNING", f"residue '{code}' not in CODE2NAME, skipping")
        return None
    # Step 2: amino-acid name → entry dict containing the single 'Letter' used by p2smi.
    entry = sg.all_aminos.get(name)
    if entry is None:
        log(pdb_id, "WARNING", f"name '{name}' not in all_aminos, skipping")
        return None
    return entry.get("Letter")

# ── RCSB polymer entity fetch ─────────────────────────────────────────────────

def fetch_noncanonical_seq(pdb_id: str, entity_id: str) -> str | None:
    """Return entity_poly.pdbx_seq_one_letter_code from the RCSB entity API.

    This field contains the full sequence with NCAAs in parenthesised form,
    e.g. 'N(MLE)(MVA)PIV(DAL)'.  It is preferred over the standard FASTA
    sequence (which uses 'X' for any non-canonical residue and loses the
    residue identity) when NCAAs are present in the peptide.

    Returns None on any network or status error; the caller falls back to
    the canonical FASTA sequence in that case.
    """
    url = POLYMER_ENTITY_URL.format(pdb=pdb_id.lower(), entity=entity_id)
    try:
        resp = SESSION.get(url, timeout=30)
        time.sleep(0.1)  # polite rate-limiting after each API call
        if resp.status_code == 200:
            return resp.json().get("entity_poly", {}).get("pdbx_seq_one_letter_code")
        log(pdb_id, "WARNING", f"polymer entity API returned {resp.status_code}")
    except Exception as exc:
        log(pdb_id, "WARNING", f"polymer entity fetch error: {exc}")
    return None

# ── FASTA writing ─────────────────────────────────────────────────────────────

def write_fasta(pdb_id: str, p2smi_seq: str) -> Path:
    """Write a minimal FASTA file containing the p2smi-mapped sequence.

    The '>PDB_ID|HT' header follows the format expected by p2smi's fasta2smi
    parser.  The 'HT' tag signals a head-to-tail cyclic peptide, which tells
    p2smi to add the appropriate cyclisation bond in the output SMILES.
    """
    path = FASTA_DIR / f"{pdb_id}.fasta"
    with open(path, "w") as f:
        f.write(f">{pdb_id}|HT\n{p2smi_seq}\n")
    return path

# ── fasta2smi ─────────────────────────────────────────────────────────────────

def run_fasta2smi_direct(fasta_path: Path, out_path: Path) -> tuple[bool, str]:
    """Call p2smi's generate_smiles_strings directly (bypasses subprocess boundary).

    Calling the function directly rather than spawning a subprocess avoids the
    overhead of a new Python interpreter start-up and, crucially, keeps the
    in-memory amino-acid injections from extend_p2smi.py active.  A subprocess
    would not inherit those injections and would fail on non-canonical residues.

    Returns (success: bool, error_message: str).
    """
    try:
        generate_smiles_strings(str(fasta_path), str(out_path))
        return True, ""
    except Exception as e:
        return False, str(e)

# ── SMILES validation ─────────────────────────────────────────────────────────

def validate_smiles(
    p2smi_path: Path,
) -> tuple[str | None, int | None, float | None, str]:
    """
    Read the first SMILES from a .p2smi file and validate with RDKit.

    p2smi output format:
        # optional comment lines starting with '#'
        LABEL: SMILES_STRING

    The SMILES is extracted by splitting on ': ' and taking the second part.
    RDKit is then used to:
      - Parse the SMILES into a molecule object (None means invalid SMILES).
      - Count heavy atoms (used as a sanity check against the expected count).
      - Calculate molecular weight (stored in pipeline_results.csv for reference).

    Returns (smiles, atom_count, mol_weight, error_message).
    An empty error_message means the SMILES is valid.
    """
    if not p2smi_path.exists():
        return None, None, None, "output file not found"

    smiles_line = ""
    with open(p2smi_path) as f:
        for line in f:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                smiles_line = stripped
                break

    if not smiles_line:
        return None, None, None, "empty p2smi output"

    # p2smi output format is "LABEL: SMILES"
    smiles = smiles_line.split(': ', 1)[-1].strip()

    # Attempt to parse with RDKit; returns None for syntactically invalid SMILES.
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles, None, None, "RDKit: invalid SMILES"

    atom_count = mol.GetNumAtoms()
    mol_weight = round(Descriptors.MolWt(mol), 4)
    return smiles, atom_count, mol_weight, ""

# ── CSV reader ────────────────────────────────────────────────────────────────

def read_ht_entries(csv_path: Path) -> list[dict]:
    """Read ht_peptides.csv and return all rows as a list of dicts.

    Strips leading/trailing whitespace from both keys and values to guard
    against inconsistent CSV formatting.
    """
    with open(csv_path, newline="") as f:
        return [{k.strip(): v.strip() for k, v in row.items()}
                for row in csv.DictReader(f)]

# ── Per-entry pipeline (smiles mode) ─────────────────────────────────────────

def process_entry(entry: dict) -> dict:
    """Run all pipeline steps for one CSV row.  Returns a result-row dict.

    The result dict always contains at least: PDB, status, smiles, atom_count,
    mol_weight, binding_affinity, error_message.  On error, status is set to a
    descriptive error code and smiles/atom_count/mol_weight are left blank.

    Step overview:
      2. Fetch FASTA from RCSB and identify the peptide chain by length.
      3. Fetch non-canonical sequence from the polymer entity API.
      4. Map residue codes to p2smi single-letter codes.
      5. Run fasta2smi to generate the cyclic SMILES.
      6. Validate the SMILES with RDKit.
    """
    pdb_id   = entry["PDB"].upper()
    length   = int(entry["aminoacid_length"])   # expected peptide chain length from CSV
    affinity = entry["Binding_affinity_kcal_mol"]

    # Base result dict, filled in as steps succeed; early return on failure.
    base: dict = {
        "PDB":              pdb_id,
        "status":           "FETCH_ERROR",
        "smiles":           "",
        "atom_count":       "",
        "mol_weight":       "",
        "binding_affinity": affinity,
        "error_message":    "",
    }

    # ── Step 2: fetch FASTA, identify peptide chain ───────────────────────────
    log(pdb_id, "FETCHING", "RCSB FASTA")
    try:
        chains = fetch_fasta(pdb_id)
        time.sleep(0.1)  # rate-limiting pause after RCSB request
    except Exception as exc:
        msg = str(exc)
        log(pdb_id, "ERROR", msg)
        base["error_message"] = msg
        return base

    if not chains:
        msg = "No chains returned from RCSB FASTA"
        log(pdb_id, "ERROR", msg)
        base["error_message"] = msg
        return base

    # Pick the chain whose length is closest to the expected peptide length.
    # abs() ensures both shorter and longer chains are considered fairly.
    peptide_chain = min(chains, key=lambda c: abs(len(chains[c]["seq"]) - length))
    entity_id     = chains[peptide_chain]["entity_id"]
    log(
        pdb_id, "INFO",
        f"chain={peptide_chain} entity={entity_id} "
        f"len={len(chains[peptide_chain]['seq'])} (hint={length})",
    )

    # ── Step 3: fetch noncanonical sequence from polymer entity API ───────────
    log(pdb_id, "FETCHING", "polymer entity API")
    raw_seq = fetch_noncanonical_seq(pdb_id, entity_id)

    if not raw_seq:
        # API unavailable or entity not found, so fall back to the canonical FASTA
        # sequence (NCAAs will be represented as 'X' and likely cause errors later,
        # but we log a warning rather than failing hard here).
        raw_seq = chains[peptide_chain]["seq"]
        log(pdb_id, "WARNING", "falling back to canonical FASTA sequence (no NCAAs)")

    # ── Step 4: residue list → p2smi letter string ────────────────────────────
    residues     = parse_noncanonical_seq(raw_seq)
    letters      = []
    missing_codes: list[str] = []

    for code in residues:
        letter = residue_to_letter(code, pdb_id)
        if letter is None:
            # Unknown code: drop it from the sequence and record it for the log.
            missing_codes.append(code)
        else:
            letters.append(letter)

    if missing_codes:
        log(pdb_id, "WARNING", f"unmapped residues (dropped): {missing_codes}")

    if not letters:
        # Every residue was unmapped; cannot generate a valid SMILES.
        msg = f"All residues unmapped: {residues}"
        log(pdb_id, "ERROR", msg)
        base["status"]        = "FASTA_ERROR"
        base["error_message"] = msg
        return base

    p2smi_seq  = "".join(letters)
    fasta_path = write_fasta(pdb_id, p2smi_seq)
    log(pdb_id, "FASTA", f"seq={p2smi_seq}")

    # ── Step 5: run fasta2smi ─────────────────────────────────────────────────
    p2smi_path = P2SMI_DIR / f"{pdb_id}.p2smi"
    ok, err    = run_fasta2smi_direct(fasta_path, p2smi_path)
    if not ok:
        log(pdb_id, "ERROR", f"fasta2smi: {err}")
        base["status"]        = "FASTA_ERROR"
        base["error_message"] = err
        return base

    # ── Step 6: validate SMILES with RDKit ────────────────────────────────────
    smiles, atom_count, mol_weight, val_err = validate_smiles(p2smi_path)

    if val_err:
        log(pdb_id, "INVALID", val_err)
        return {
            **base,
            "status":        "INVALID_SMILES",
            "smiles":        smiles or "",
            "error_message": val_err,
        }

    log(pdb_id, "OK", f"atoms={atom_count}  MW={mol_weight}")
    return {
        **base,
        "status":     "OK",
        "smiles":     smiles,
        "atom_count": atom_count,
        "mol_weight": mol_weight,
    }

# ── Modifications-mode: CSV reading ──────────────────────────────────────────

def read_cpset_entries(csv_path: Path) -> tuple[list[dict], int, int]:
    """Read CPSet_dataset.csv and filter for rows with NCAAs and binding affinity.

    CPSet_dataset.csv columns:
        PDB:                          four-letter PDB identifier
        Non-canonicala:               'N' if the peptide has non-canonical amino
                                      acids, 'C' if it is fully canonical
        Length:                       expected peptide chain length (integer)
        %ASA_i:                       interface accessible surface area (not used here)
        Binding affinity (Kcal/mol):  experimental binding affinity in kcal/mol

    Filtering rules (applied to every row):
      1. Non-canonicala == 'N':  only peptides with NCAAs can use the
                                   modifications representation; fully canonical
                                   peptides ('C') are skipped.
      2. Binding affinity (Kcal/mol) is non-empty; entries without an
         experimental affinity cannot be used for comparative evaluation.

    Args:
        csv_path: Path to CPSet_dataset.csv.

    Returns:
        (filtered_entries, total_rows, filtered_out_count) where:
            filtered_entries:    list of dicts for rows that passed both filters
            total_rows:          total row count in the CSV (excluding header)
            filtered_out_count:  number of rows removed by the filters
    """
    all_rows: list[dict] = []  # every row from the CSV before filtering
    with open(csv_path, newline="") as f:
        # DictReader uses the first row as column names; strip whitespace from
        # keys and values to guard against spacing inconsistencies in the CSV.
        for row in csv.DictReader(f):
            all_rows.append({k.strip(): v.strip() for k, v in row.items()})

    total_rows = len(all_rows)  # full row count before any filtering

    filtered: list[dict] = []  # rows that pass both filter conditions
    for row in all_rows:
        # Filter 1: only peptides that have non-canonical amino acids.
        # The column 'Non-canonicala' uses 'N' to indicate NCAAs are present.
        # ('C' means fully canonical; skip those, they don't need modifications.)
        if row.get("Non-canonicala") != "N":
            continue

        # Filter 2: require a non-empty experimental binding affinity.
        # Rows without an affinity value cannot be evaluated against ground truth.
        affinity = row.get("Binding affinity (Kcal/mol)", "").strip()
        if not affinity:
            continue

        filtered.append(row)

    filtered_out_count = total_rows - len(filtered)  # rows removed by filters
    return filtered, total_rows, filtered_out_count

# ── Modifications-mode: sequence parsing ──────────────────────────────────────

def parse_seq_to_modifications(raw_seq: str) -> tuple[str, list[dict]]:
    """Parse an RCSB pdbx_seq_one_letter_code string into a canonical sequence
    and a Boltz-2 modifications list.

    The raw RCSB sequence mixes standard single-letter amino acids with
    parenthesised CCD codes for non-canonical amino acids (NCAAs), e.g.:
        "AC(MLE)GL(DAL)FA"

    This function converts that format into two outputs:
      1. A canonical sequence string where each NCAA is replaced by 'X'.
         'X' is the standard bioinformatics placeholder for "unknown/any residue"
         and is never assigned to any real canonical amino acid in the IUPAC
         nomenclature, so it cannot create ambiguity with genuine residues.
      2. A modifications list in the format Boltz-2 expects:
         [{"position": 3, "ccd": "MLE"}, {"position": 6, "ccd": "DAL"}, ...]
         Positions are 1-based (first residue = position 1) because Boltz-2
         requires 1-based indexing for all modifications.

    Example:
        Input:  "AC(MLE)GL(DAL)FA"
        Output: ("ACXGLXFA",
                 [{"position": 3, "ccd": "MLE"}, {"position": 6, "ccd": "DAL"}])

    Args:
        raw_seq: The pdbx_seq_one_letter_code string from the RCSB polymer entity API.

    Returns:
        (canonical_seq, modifications) where canonical_seq has 'X' in place of
        each NCAA, and modifications is a list of {position, ccd} dicts.
    """
    canonical_chars: list[str] = []  # accumulates one character per residue for the output sequence
    modifications: list[dict] = []   # accumulates {position, ccd} for every NCAA encountered
    position: int = 0                # 1-based residue counter; increments for every residue (canonical or not)
    i: int = 0                       # character index into raw_seq; walks forward through the string

    while i < len(raw_seq):
        if raw_seq[i] == "(":
            # ── Non-canonical amino acid (NCAA) ───────────────────────────────
            # A '(' character opens a parenthesised CCD code, e.g. "(MLE)".
            # Find the matching ')' to extract the three-letter CCD code.
            end = raw_seq.index(")", i)   # index of the matching closing parenthesis
            ccd = raw_seq[i + 1 : end]    # slice out the CCD code, e.g. "MLE" (without parens)

            # Increment the position counter: this NCAA occupies exactly one
            # residue slot in the sequence, just like any canonical amino acid.
            position += 1

            # Record the modification at this 1-based position.
            # Boltz-2 counts residue positions from 1, not 0, so storing as 1-based
            # here means no conversion is needed when writing the YAML later.
            modifications.append({"position": position, "ccd": ccd})

            # Replace this NCAA with 'X' in the canonical sequence.
            # 'X' is chosen because it is the universal bioinformatics symbol for
            # "unknown residue" and is never a valid canonical amino acid in
            # IUPAC nomenclature, so there is no ambiguity with real residues.
            canonical_chars.append("X")

            # Advance i past the entire parenthesised token (including the closing ')').
            i = end + 1

        elif raw_seq[i].isalpha():
            # ── Canonical amino acid (single-letter code) ─────────────────────
            # A single uppercase letter represents a canonical amino acid.
            # Increment position (it is 1-based, shared with the NCAA branch).
            position += 1
            # Keep the original letter unchanged in the canonical sequence.
            canonical_chars.append(raw_seq[i])
            # Advance i by exactly 1 character to the next residue.
            i += 1

        else:
            # ── Whitespace or other non-residue characters ────────────────────
            # The RCSB API sometimes returns multi-line sequences with embedded
            # newlines or spaces between residue tokens.  Skip these silently
            # without incrementing position (they are not residues).
            i += 1

    canonical_seq = "".join(canonical_chars)  # join accumulated chars into the final sequence string
    return canonical_seq, modifications


def verify_modifications(canonical_seq: str, modifications: list[dict]) -> None:
    """Run bidirectional consistency checks on the output of parse_seq_to_modifications.

    Two independent checks are performed to guarantee that the position mapping
    is correct before any result is written to disk or passed to Boltz-2:

    Check 1: Forward (modifications list → canonical_seq):
        For every entry in the modifications list, assert that the character at
        canonical_seq[position - 1] is 'X'.  If it is anything else, the
        position counter was mis-incremented during parsing, or a CCD code was
        recorded at the wrong index.
        This catches: off-by-one errors, double-counting, and skipped residues.

    Check 2: Reverse (canonical_seq → modifications list):
        For every 'X' in canonical_seq, assert that its 1-based index appears
        in the modifications list.  An 'X' with no modification entry means
        either the raw input contained a literal 'X' character (not inside
        parentheses) that was silently treated as a canonical residue, or a
        modification was dropped during parsing.
        This catches: pre-existing 'X' residues in the raw sequence, dropped
        modifications, and silent index mismatches.

    Both directions are necessary because they catch distinct classes of bugs:
    the forward check verifies every recorded position maps back to 'X' in the
    sequence; the reverse check verifies every 'X' in the sequence has a
    corresponding modification record.  Neither check alone is sufficient.

    Args:
        canonical_seq:  The 'X'-substituted sequence from parse_seq_to_modifications.
        modifications:  The list of {position, ccd} dicts from parse_seq_to_modifications.

    Raises:
        ValueError: If either consistency check fails, with a detailed message
                    identifying the offending position and what was found vs. expected.
    """
    # Build a set of all positions that have a modifications entry for O(1) lookups.
    # Positions are 1-based integers as stored in the modifications list.
    mod_positions: set[int] = {m["position"] for m in modifications}

    # ── Check 1: Forward, every modification position must hold 'X' ─────────
    for mod in modifications:
        pos = mod["position"]   # 1-based position from the modifications list
        ccd = mod["ccd"]        # CCD code for this modification (e.g. "MLE")
        idx = pos - 1           # convert to 0-based index for Python string indexing

        # Guard against positions that fall outside the sequence entirely.
        if idx < 0 or idx >= len(canonical_seq):
            raise ValueError(
                f"Modification at position {pos} (CCD={ccd}) is out of range: "
                f"canonical_seq has length {len(canonical_seq)}.  "
                f"This indicates a position-counter error in parse_seq_to_modifications()."
            )

        actual_char = canonical_seq[idx]  # character at this position in the canonical sequence
        if actual_char != "X":
            raise ValueError(
                f"Forward check failed at position {pos} (CCD={ccd}): "
                f"expected 'X' in canonical_seq but found '{actual_char}'.  "
                f"This indicates a mis-incremented position counter in parse_seq_to_modifications()."
            )

    # ── Check 2: Reverse, every 'X' in canonical_seq must have a modification ─
    for idx, char in enumerate(canonical_seq):
        if char == "X":
            one_based_pos = idx + 1  # convert 0-based index back to 1-based for comparison
            if one_based_pos not in mod_positions:
                raise ValueError(
                    f"Reverse check failed: 'X' at position {one_based_pos} "
                    f"(0-based index {idx}) in canonical_seq has no corresponding "
                    f"entry in the modifications list.  "
                    f"This may mean the raw RCSB sequence contained a literal 'X' "
                    f"before any NCAA parentheses were processed, or that a modification "
                    f"was silently dropped during parsing."
                )

    # Both checks passed; the caller is responsible for logging the confirmation
    # because verify_modifications() does not have access to the PDB ID.

# ── Modifications-mode: per-entry pipeline ────────────────────────────────────

def process_modifications_entry(entry: dict) -> dict:
    """Run all pipeline steps for one CPSet_dataset.csv row in modifications mode.

    Returns a result-row dict with keys matching MODIFICATIONS_COLUMNS.  On error,
    'status' is set to a descriptive code and canonical_seq / modifications_json
    are left as empty strings.

    The pipeline for each entry:
      1. Fetch RCSB FASTA; identify the peptide chain by closest-length match
         to the 'Length' column in CPSet_dataset.csv.
      2. Fetch pdbx_seq_one_letter_code from the RCSB polymer entity API
         (gives the raw sequence with NCAAs in parentheses).
      3. Parse the raw sequence into canonical_seq + modifications list using
         parse_seq_to_modifications().
      4. Verify the mapping with verify_modifications() (bidirectional check).
      5. Serialise the modifications list to a compact JSON string for CSV storage.

    Args:
        entry: A dict for one row from CPSet_dataset.csv with at minimum the
               keys 'PDB', 'Length', and 'Binding affinity (Kcal/mol)'.

    Returns:
        A result dict suitable for passing to append_modifications_result().
    """
    pdb_id   = entry["PDB"].strip().upper()                      # normalise to upper case for RCSB lookups
    length   = int(entry["Length"].strip())                      # expected peptide chain length from the CSV
    affinity = entry["Binding affinity (Kcal/mol)"].strip()      # experimental binding affinity string

    # Base result dict: status starts as FETCH_ERROR; updated as each step succeeds.
    # All fields that may be absent on error are pre-initialised to empty strings.
    base: dict = {
        "PDB":                pdb_id,
        "status":             "FETCH_ERROR",
        "canonical_seq":      "",
        "modifications_json": "",
        "binding_affinity":   affinity,
        "error_message":      "",
        "interface_class":      "",
        "receptor_chains_json": "",
        # Reported so the caller can PIN this chain into detect_cyclization
        # instead of letting it select a second time. Two independent picks on
        # one PDB is what lets canonical_seq come from one chain while the ring
        # bonds are indexed against another.
        "peptide_chain":      "",
        "chain_match_status": "",
        "chain_identity":     "",
    }

    # ── Step 1: fetch FASTA and identify the peptide chain ───────────────────
    log(pdb_id, "FETCHING", "RCSB FASTA (modifications mode)")
    try:
        chains = fetch_fasta(pdb_id)
        time.sleep(0.1)  # polite 100 ms pause to avoid overwhelming the RCSB API
    except Exception as exc:
        msg = str(exc)
        log(pdb_id, "ERROR", msg)
        base["error_message"] = msg
        return base

    if not chains:
        msg = "No chains returned from RCSB FASTA"
        log(pdb_id, "ERROR", msg)
        base["error_message"] = msg
        return base

    # Chain selection. When the caller supplies the peptide sequence the source
    # database reports, pick by SEQUENCE IDENTITY via the shared selector, the
    # same rule the scoring path uses.
    #
    # Measured at full scale over all 1,692 PPIKB entries (1,680 pickable; 12
    # RCSB 404s): the length heuristic picks a DIFFERENT chain for 16 of them,
    # and in all 16 the two chains carry different sequences, so each is a real
    # wrong-molecule entry. (An earlier "657 of 1,541" figure does not hold on
    # either number: 1,541 is the linear subset of the stale Stage-1 CSV's OK
    # rows, which excludes every cyclic entry, and no construction of the
    # comparison reproduces 657; the closest of 13 tried reached 190.) The rate
    # is low because a PPIKB receptor is 100-300 residues against a 5-20 residue
    # peptide, so the length-closest chain usually IS the peptide.
    reported_seq = str(entry.get("Peptide_Sequence", "") or "").strip()
    peptide_chain = None
    if reported_seq:
        from ...core import chains as _pcs
        _sel = _pcs.select_peptide_chain(
            {c: info["seq"] for c, info in chains.items()}, reported_seq, length or None)
        base["chain_match_status"] = _sel.match_status
        base["chain_identity"] = f"{_sel.identity:.3f}"
        if _sel.chain_id:
            peptide_chain = _sel.chain_id
            log(pdb_id, "INFO",
                f"chain {peptide_chain} chosen by sequence identity "
                f"{_sel.identity:.2f} ({_sel.match_status})")
        else:
            # No chain inside the peptide-size window. Falling straight back to
            # the length heuristic would silently reinstate the very rule the
            # selector replaces, so record that it happened; 160 of 1,680 PPIKB
            # entries take this path and every one of them ships status=OK.
            log(pdb_id, "WARN",
                f"sequence selector returned no chain ({_sel.match_status}: "
                f"{_sel.reason}); falling back to the length heuristic")
    if peptide_chain is None:
        # No reference sequence (the CPSet track has none), so fall back to the
        # historical length heuristic, unchanged.
        peptide_chain = min(chains, key=lambda c: abs(len(chains[c]["seq"]) - length))
    base["peptide_chain"] = peptide_chain
    entity_id     = chains[peptide_chain]["entity_id"]  # entity ID needed for the polymer API call
    log(
        pdb_id, "INFO",
        f"chain={peptide_chain} entity={entity_id} "
        f"len={len(chains[peptide_chain]['seq'])} (hint={length})",
    )

    # ── Step 2: fetch the pdbx_seq_one_letter_code (raw sequence with NCAAs) ─
    log(pdb_id, "FETCHING", "polymer entity API (modifications mode)")
    raw_seq = fetch_noncanonical_seq(pdb_id, entity_id)

    if not raw_seq:
        # The polymer entity API failed.  Unlike smiles mode we cannot fall back
        # to the canonical FASTA here: that sequence uses 'X' for every NCAA and
        # we would not know which CCD codes to assign to each position.
        msg = "polymer entity API unavailable; cannot determine NCAA identities"
        log(pdb_id, "ERROR", msg)
        base["status"]        = "FETCH_ERROR"
        base["error_message"] = msg
        return base

    # ── Step 3: parse raw sequence into canonical_seq + modifications ────────
    try:
        canonical_seq, modifications = parse_seq_to_modifications(raw_seq)
    except Exception as exc:
        msg = f"parse_seq_to_modifications failed: {exc}"
        log(pdb_id, "ERROR", msg)
        base["status"]        = "PARSE_ERROR"
        base["error_message"] = msg
        return base

    log(
        pdb_id, "INFO",
        f"canonical_seq={canonical_seq}  modifications={modifications}",
    )

    # ── Step 4: verify the modification mapping with bidirectional checks ────
    try:
        verify_modifications(canonical_seq, modifications)
    except ValueError as exc:
        msg = f"verify_modifications failed: {exc}"
        log(pdb_id, "ERROR", msg)
        base["status"]        = "VERIFY_ERROR"
        base["error_message"] = msg
        return base

    log(pdb_id, "INFO", "modifications verification passed (both directions OK)")

    # ── Step 5: serialise modifications to JSON for CSV storage ──────────────
    # json.dumps with separators=(",", ":") produces a compact single-line JSON
    # string so the entire list fits in one CSV cell without line-break issues.
    modifications_json = json.dumps(modifications, separators=(",", ":"))

    log(pdb_id, "OK", f"modifications_json={modifications_json}")
    return {
        **base,
        "status":             "OK",
        "canonical_seq":      canonical_seq,
        "modifications_json": modifications_json,
    }

# ── Modifications-mode main loop ──────────────────────────────────────────────

def run_modifications_pipeline(args: argparse.Namespace) -> None:
    """Drive the full modifications pipeline: read CPSet → process → write results.

    This function is the entry point for --mode modifications.  It mirrors the
    structure of the smiles-mode main() loop but reads from CPSet_dataset.csv,
    calls process_modifications_entry() per row, and writes to
    modifications_results.csv.

    Args:
        args: Parsed CLI arguments (argparse.Namespace).  Uses args.limit.
    """
    print(f"Mode       : modifications")
    print(f"CSV input  : {CSV_MOD_IN}")
    print(f"Results    : {MODIFICATIONS_RESULTS_CSV}")
    print(f"Log        : {_pcp._log_path}\n")

    # Read and filter CPSet_dataset.csv; get counts for the summary printout.
    entries, total_rows, filtered_out = read_cpset_entries(CSV_MOD_IN)
    print(f"Total rows in CSV                    : {total_rows}")
    print(f"Filtered out (no NCAA or no affinity): {filtered_out}")
    print(f"Entries to process                   : {len(entries)}")

    # Apply --limit before processing, so test runs don't trigger hundreds of
    # API calls.  The limit was already announced as a WARNING in main().
    if args.limit is not None:
        entries = entries[: args.limit]
        print(f"  (limited to first {args.limit} by --limit)\n")
    else:
        print()

    # Load previously processed entries so interrupted runs can be resumed.
    existing = load_existing_modifications_results()
    print(f"Already processed   : {len(existing)} (will skip)")

    # Load interface classifications (detect_interface.py).  Out-of-scope entries
    # are marked SKIP and never sent to Boltz; interface entries carry the extra
    # receptor chain sequences so the full binding pocket is modelled.
    interface = load_interface_results()
    print(f"Interface classified: {len(interface)} "
          f"({'detect_interface_results.csv' if interface else 'not found, all treated single-chain'})\n")

    # Per-status counters for the final summary printout.
    counters: dict[str, int] = {
        "OK": 0, "FETCH_ERROR": 0, "PARSE_ERROR": 0, "VERIFY_ERROR": 0, "SKIP_INTERFACE": 0,
    }
    skipped  = 0                               # count of entries skipped (already in results CSV)
    failures: list[tuple[str, str, str]] = []  # (pdb_id, status, error_message) for failed entries

    for i, entry in enumerate(entries, 1):
        pdb_id = entry["PDB"].strip().upper()
        print(f"[{i:02d}/{len(entries)}] {pdb_id}", end="  ")

        # Skip if this PDB ID is already present in modifications_results.csv (resumability).
        if pdb_id in existing:
            prev = existing[pdb_id].get("status", "OK")
            counters[prev] = counters.get(prev, 0) + 1
            skipped += 1
            print(f"SKIPPED (prev={prev})")
            continue

        # Out-of-scope (heterocomplex) entries can't be predicted with our
        # receptor model; mark them SKIP without an RCSB round-trip.
        iface = interface.get(pdb_id)
        if iface and iface.get("boltz_action") == "SKIP":
            result = {
                **{c: "" for c in MODIFICATIONS_COLUMNS},
                "PDB": pdb_id,
                "status": "SKIP_INTERFACE",
                "binding_affinity": entry.get("Binding affinity (Kcal/mol)", "").strip(),
                "error_message": iface.get("detail", "out of scope per detect_interface"),
                "interface_class": iface.get("classification", ""),
                "receptor_chains_json": iface.get("receptor_sequences_json", ""),
            }
            append_modifications_result(result)
            counters["SKIP_INTERFACE"] += 1
            print(f"SKIP_INTERFACE ({iface.get('classification', '')})")
            continue

        result = process_modifications_entry(entry)

        # Attach interface info: for INTERFACE_HOMO the receptor sequences carry
        # every chain of the pocket; for single-chain entries this stays empty and
        # the downstream YAML builder keeps its default longest-chain behaviour.
        if iface:
            result["interface_class"] = iface.get("classification", "")
            if iface.get("boltz_action") == "MULTI_CHAIN":
                result["receptor_chains_json"] = iface.get("receptor_sequences_json", "")

        append_modifications_result(result)

        status = result["status"]
        counters[status] = counters.get(status, 0) + 1
        print(status)

        if status != "OK":
            failures.append((pdb_id, status, result["error_message"]))

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("SUMMARY (modifications mode)")
    print("=" * 60)
    print(f"  {'SKIPPED':<22} {skipped}  (already in {MODIFICATIONS_RESULTS_CSV.name})")
    for status, count in counters.items():
        print(f"  {status:<22} {count}")
    print(f"  {'TOTAL':<22} {len(entries)}")

    if failures:
        print("\nFailed entries:")
        for pdb_id, status, msg in failures:
            print(f"  {pdb_id:<8}  {status:<16}  {msg[:80]}")

    print(f"\nResults written to: {MODIFICATIONS_RESULTS_CSV}")

# ── Affinity-mode: constraint builder ────────────────────────────────────────

def build_boltz_constraints(det: dict) -> tuple[str, str]:
    """Given a detect_cyclization result dict, return (cyclic_flag, bond_constraints_json).

    cyclic_flag is 'true' if p2smi_label == 'HT', else 'false'.

    bond_constraints_json is a JSON list of bond constraint dicts, one per
    non-HT ring-closing bond.  Each dict has:
      {'atom1_res': int, 'atom1_name': str, 'atom2_res': int, 'atom2_name': str}
    where atom1_res and atom2_res are 1-based positions from seq_pos.
    """
    bonds   = det.get('bonds', [])
    seq_pos = det.get('seq_pos', {})
    seq_len = len(seq_pos)

    if not bonds:
        return 'false', '[]'

    if det.get('p2smi_label') == 'HT':
        return 'true', '[]'

    constraints = []
    for b in bonds:
        if b.bond_type == 'HT':
            continue
        elif b.bond_type == 'SS':
            p1 = seq_pos.get(b.positions[0], b.positions[0])
            p2 = seq_pos.get(b.positions[1], b.positions[1])
            constraints.append({
                'atom1_res': p1, 'atom1_name': 'SG',
                'atom2_res': p2, 'atom2_name': 'SG',
            })
        elif b.bond_type == 'SCSC':
            p1 = seq_pos.get(b.positions[0], b.positions[0])
            p2 = seq_pos.get(b.positions[1], b.positions[1])
            constraints.append({
                'atom1_res': p1, 'atom1_name': b.atoms[0],
                'atom2_res': p2, 'atom2_name': b.atoms[1],
            })
        elif b.bond_type == 'SCNT':
            p1 = seq_pos.get(b.positions[0], b.positions[0])
            constraints.append({
                'atom1_res': p1, 'atom1_name': b.atoms[0],
                'atom2_res': 1,  'atom2_name': 'N',
            })
        elif b.bond_type == 'SCCT':
            p1 = seq_pos.get(b.positions[0], b.positions[0])
            constraints.append({
                'atom1_res': p1, 'atom1_name': b.atoms[0],
                'atom2_res': seq_len, 'atom2_name': 'C',
            })

    return 'false', json.dumps(constraints, separators=(',', ':'))


# ── Affinity-mode main pipeline ───────────────────────────────────────────────

def run_affinity_pipeline(args: argparse.Namespace, debug: bool = False) -> None:
    from ...smiles import cyclization as dc
    from ...smiles import generate as _sg
    from .. import completion as _pcomp_mod
    from ...smiles import caps as _pcaps

    # Read CPSet_dataset.csv; keep rows with non-empty, non-zero binding affinity
    all_rows: list[dict] = []
    with open(CSV_MOD_IN, newline="") as f:
        for row in csv.DictReader(f):
            all_rows.append({k.strip(): v.strip() for k, v in row.items()})

    entries = [
        row for row in all_rows
        if row.get("Binding affinity (Kcal/mol)", "").strip()
        and row.get("Binding affinity (Kcal/mol)", "").strip() != "0"
    ]

    if args.limit is not None:
        entries = entries[: args.limit]

    print(f"Entries with affinity: {len(entries)}")

    existing_mods   = load_existing_affinity_modifications()
    existing_smiles = load_existing_affinity_smiles()
    print(f"Already processed (mods):   {len(existing_mods)}")
    print(f"Already processed (smiles): {len(existing_smiles)}")

    total = len(entries)
    processed = mods_ok = mods_err = smiles_ok = smiles_err = smiles_trunc = 0
    all_detect_results: list[dict] = []

    for i, entry in enumerate(entries, 1):
        pdb_id        = entry["PDB"].strip().upper()
        hint_length   = int(entry.get("Length", "0").strip() or "0")
        affinity      = entry.get("Binding affinity (Kcal/mol)", "").strip()
        non_canonical = entry.get("Non-canonicala", "").strip()

        # 4a. Run detection
        det = dc.process_entry({
            'PDB':              pdb_id,
            'aminoacid_length': str(hint_length),
            'type':             '',
        })
        all_detect_results.append(det)

        if debug:
            print(f"[DEBUG] {pdb_id}: {det['bonds_detected']} | feasible: {det['p2smi_feasible']} | label: {det['p2smi_label']}")

        if det['p2smi_feasible'] != 'YES':
            bonds_str = det.get('bonds_detected', '') or 'none'
            print(f"[{i}/{total}] {pdb_id} | bonds: {bonds_str} | feasible: NO, skip")
            continue

        processed += 1

        # 4b. Compute YAML constraint fields
        cyclic_flag, bond_constraints_json = build_boltz_constraints(det)

        # 4c. Modifications output
        mods_status: str | None = None
        # Reset per entry. This is function-scoped, so without the reset a
        # resume that skips the modifications stage would either raise NameError
        # (first entry) or, worse, silently inherit the PREVIOUS molecule's
        # sequence and rebuild Pose A's tokens from it. Seed from the existing
        # CSV so a resume still knows the full construct.
        _prev_mod = existing_mods.get(pdb_id) or {}
        canonical_seq      = (_prev_mod.get("canonical_seq") or "").strip()
        modifications_json = (_prev_mod.get("modifications_json") or "").strip()
        if pdb_id not in existing_mods:
            canonical_seq      = ""
            modifications_json = ""
            error_msg          = ""

            if non_canonical == 'N':
                mod_result         = process_modifications_entry(entry)
                canonical_seq      = mod_result.get("canonical_seq", "")
                modifications_json = mod_result.get("modifications_json", "")
                mods_status        = mod_result.get("status", "ERROR")
                error_msg          = mod_result.get("error_message", "")
            elif non_canonical == 'C':
                try:
                    chains   = fetch_fasta(pdb_id)
                    chain_id, _entity_id = dc.identify_peptide_chain(chains, hint_length)
                    if chain_id:
                        canonical_seq      = chains[chain_id]["seq"]
                        modifications_json = "[]"
                        mods_status        = "OK"
                    else:
                        mods_status = "ERROR"
                        error_msg   = "Could not identify peptide chain"
                except Exception as exc:
                    mods_status = "ERROR"
                    error_msg   = str(exc)
            else:
                mods_status = "ERROR"
                error_msg   = f"Unknown Non-canonicala value: {non_canonical!r}"

            append_affinity_modifications_result({
                "PDB":                   pdb_id,
                "status":                mods_status,
                "canonical_seq":         canonical_seq,
                "modifications_json":    modifications_json,
                "binding_affinity":      affinity,
                "bonds_detected":        det.get("bonds_detected", ""),
                "p2smi_feasible":        det.get("p2smi_feasible", ""),
                "p2smi_label":           det.get("p2smi_label", ""),
                "p2smi_header":          det.get("p2smi_header", ""),
                "cyclic_flag":           cyclic_flag,
                "bond_constraints_json": bond_constraints_json,
                "error_message":         error_msg,
            })

        if mods_status == 'OK':
            mods_ok += 1
        elif mods_status == 'ERROR':
            mods_err += 1

        # 4d. SMILES output (via smiles_gen)
        smiles_status: str | None = None
        val: dict | None = None
        # Set before the try, so the except path below can report it too. A
        # truncation warning that only survives on the success branch is the
        # same silent-loss defect it exists to prevent.
        _trunc_warn = ""
        if pdb_id not in existing_smiles:
            try:
                chain_id   = det.get('peptide_chain', '')
                raw_tokens = _sg._tokens_from_cif(pdb_id, chain_id)

                # ROOT CAUSE of Pose A truncation: _tokens_from_cif reads the
                # deposited _atom_site, i.e. only the residues the crystal
                # RESOLVED. Pose A does no coordinate injection; it self-folds,
                # so by the project's own rule it must describe the FULL molecule,
                # not whatever the crystal happened to model. 15 CPSet entries
                # were folding a fragment (1SMF: 9 residues of a 22-residue
                # construct) while Poses B/C built the full 22 from canonical_seq,
                # so the three poses were scoring three different molecules.
                #
                # canonical_seq is SEQRES-derived (the full construct). Rebuild
                # the token list from it whenever the crystal is short.
                #
                # This used to be gated behind "no cyclization bonds", on the
                # reasoning that det's seq_pos is indexed in crystal-residue
                # space so a cyclic entry's cross-links would shift. That gate
                # made the branch DEAD: run_affinity_pipeline skips everything
                # that is not p2smi_feasible == 'YES', and compute_p2smi only
                # returns 'YES' when exactly one non-staple bond exists, so
                # det['bonds'] is never empty here. All 168 CPSet entries carry
                # a cyclization label, 1SMF (the motivating case) included.
                # peptide_completion.rebuild_full_length_tokens now remaps the
                # ring bonds through the same alignment and REFUSES the rebuild
                # if any bonded position fails to survive it, so the cyclic case
                # is handled rather than excluded.
                _canon = (canonical_seq or "").strip()
                seq_pos_src = det.get('seq_pos', {})
                # Carried into the CSV, not just the log: an entry that still
                # folds a fragment must not be indistinguishable from a correct
                # one in the only artifact downstream analysis reads.
                if _canon and len(raw_tokens) < len(_canon):
                    # A cap is an 'X' in canonical_seq but has no backbone, so
                    # it is dropped from the token side of the alignment; told
                    # which reported positions are caps, the rebuild can keep
                    # them instead of reading them as unknown chemistry.
                    _caps = {}
                    for _m in json.loads(modifications_json or "[]"):
                        if _pcomp_mod.is_cap_residue(str(_m.get("ccd", ""))):
                            _caps[int(_m["position"]) - 1] = str(_m["ccd"])
                    # HT closes first->last; SCCT/SCNT anchor one end at a
                    # terminus. Those anchors are implicit, so a longer token
                    # list moves them without any position failing to remap.
                    _label = (det.get("p2smi_label") or "").strip().upper()
                    _rb = _pcomp_mod.rebuild_full_length_tokens(
                        raw_tokens, _canon,
                        seq_pos=seq_pos_src,
                        required_positions=[p for b in det.get('bonds', [])
                                            for p in b.positions],
                        ignore=NON_RESIDUES,
                        reported_caps=_caps,
                        terminal_anchor=_label in ("HT", "SCCT", "SCNT"),
                    )
                    if _rb.usable:
                        log(pdb_id, "INFO",
                            f"Pose A: rebuilding tokens from the full construct "
                            f"({len(raw_tokens)} crystal -> {len(_rb.tokens)} "
                            f"reported, {_rb.n_generated} unresolved)")
                        raw_tokens  = _rb.tokens
                        seq_pos_src = _rb.seq_pos
                    else:
                        _trunc_warn = (
                            f"TRUNCATED: folds {len(raw_tokens)} of "
                            f"{len(_canon)} reported residues; full-length "
                            f"rebuild refused: {_rb.refused}")
                        log(pdb_id, "WARN", f"Pose A {_trunc_warn}")

                # Filter out co-crystallization solvents and ligands; build a
                # position remapping so ring-bond indices still point to the
                # correct residues after non-residue tokens are removed.
                keep_flags = [t not in NON_RESIDUES for t in raw_tokens]
                old_to_new: dict[int, int] = {}
                new_idx = 0
                for old_idx, keep in enumerate(keep_flags):
                    if keep:
                        new_idx += 1
                        old_to_new[old_idx + 1] = new_idx  # 1-based old → 1-based new
                tokens = [t for t, keep in zip(raw_tokens, keep_flags) if keep]

                # Remap seq_pos values to filtered indices. seq_pos_src is det's
                # own crystal-space map, or the full-length one the rebuild above
                # produced; in the latter case there are no non-residue tokens
                # left, so old_to_new is the identity and this is a no-op.
                remapped_seq_pos = {
                    k: old_to_new.get(v, v)
                    for k, v in seq_pos_src.items()
                }

                # Pre-compute ring_bonds against the filtered token list so that
                # smiles_gen doesn't re-derive them from the unremapped seq_pos.
                ring_bonds = _sg._ring_bonds_from_det(det, remapped_seq_pos, tokens)

                # A deposited ACE/NH2 is part of the molecule the assay measured,
                # so the Stage-2 SMILES must carry it: stripping an acetyl turns
                # a neutral amide terminus into a charged free amine at the exact
                # end that sits in the pocket. 46 of 168 CPSet entries have one.
                # The flags come from `caps_from_modifications`, the SAME source
                # Poses B and C use, so the three cannot describe different
                # molecules; deriving them here from the crystal token list
                # instead would disagree whenever a cap is unresolved.
                _caps_ab = _pcaps.caps_from_modifications(
                    canonical_seq, json.loads(modifications_json or "[]"))
                new_smiles, val = _sg.smiles_from_detect(
                    det, tokens,
                    ring_bonds=ring_bonds,
                    assign_stereo=True,
                    pdb_id=pdb_id,
                    caps=_caps_ab,
                )

                if val['valid']:
                    # A fold that is still a FRAGMENT must not be indistinguishable
                    # from a complete one. `validation_warnings` cannot carry that
                    # signal: it has no readers anywhere in the project, so an
                    # OK-plus-a-note row is folded, scored and tabulated exactly
                    # like a correct one.
                    #
                    # Only THIS branch needs the distinction. The other two exits
                    # below already write a non-OK status (INVALID_SMILES / ERROR)
                    # and are excluded on that alone, so they keep the truncation
                    # in `validation_warnings` as detail rather than restating it.
                    # Measured over the 16 entries where the rebuild is attempted:
                    # only 1SMF reaches here refused; 3OY5 and 7RNW raise inside
                    # smiles_from_detect and exit as ERROR.
                    #
                    # What this status does and does not gate (verified by grep
                    # over every reader of affinity_smiles_results.csv): it DOES
                    # drop the entry from Stage 2 (`get_valid_smiles_pdbs`) and,
                    # through the intersection in `read_affinity_modifications_entries`,
                    # from Stage 1 as well. It does NOT gate the two boltzina
                    # drivers: they select on the MODIFICATIONS csv, where every
                    # row is OK, and never read this status. Such an entry is
                    # stopped there only incidentally, by assert_molecule_identity
                    # raising, which costs an ERROR row and a non-zero exit code
                    # rather than a clean skip. Worth closing, but it is a change
                    # to the drivers' selection contract, not to this file.
                    smiles_status = 'TRUNCATED_FOLD' if _trunc_warn else 'OK'
                    append_affinity_smiles_result({
                        "PDB":                 pdb_id,
                        "status":              smiles_status,
                        "smiles":              new_smiles,
                        "p2smi_header":        "",
                        "p2smi_label":         det.get("p2smi_label", ""),
                        "atom_count":          val['num_atoms'],
                        "mol_weight":          val['mol_weight'],
                        "binding_affinity":    affinity,
                        "error_message":       "",
                        "source":              "smiles_gen",
                        "validation_warnings": '; '.join(
                            [w for w in val['warnings']] + ([_trunc_warn] if _trunc_warn else [])),
                    })
                else:
                    smiles_status = 'ERROR'
                    append_affinity_smiles_result({
                        "PDB":                 pdb_id,
                        "status":              "INVALID_SMILES",
                        "smiles":              new_smiles,
                        "p2smi_header":        "",
                        "p2smi_label":         det.get("p2smi_label", ""),
                        "atom_count":          "",
                        "mol_weight":          "",
                        "binding_affinity":    affinity,
                        "error_message":       '; '.join(val['errors']),
                        "source":              "smiles_gen",
                        "validation_warnings": '; '.join(
                            list(val['warnings']) + ([_trunc_warn] if _trunc_warn else [])),
                    })

            except Exception as exc:
                smiles_status = 'ERROR'
                append_affinity_smiles_result({
                    "PDB":                 pdb_id,
                    "status":              "ERROR",
                    "smiles":              "",
                    "p2smi_header":        "",
                    "p2smi_label":         det.get("p2smi_label", ""),
                    "atom_count":          "",
                    "mol_weight":          "",
                    "binding_affinity":    affinity,
                    "error_message":       str(exc),
                    "source":              "smiles_gen",
                    "validation_warnings": _trunc_warn,
                })

        if smiles_status == 'OK':
            smiles_ok += 1
        elif smiles_status == 'ERROR':
            smiles_err += 1
        elif smiles_status == 'TRUNCATED_FOLD':
            # Counted separately, not folded into either bucket: it is neither a
            # usable entry nor a failure. Without this the run summary silently
            # loses it, which is the same invisibility that made the old
            # OK-plus-a-warning design useless.
            smiles_trunc += 1

        bonds_str    = det.get('bonds_detected', '') or 'none'
        mods_display = mods_status if mods_status is not None else "SKIP"
        val_info     = (
            f" (rings={val['num_rings']} stereo={val['all_stereo_assigned']})"
            if val is not None else ""
        )
        smiles_display = (smiles_status if smiles_status is not None else "SKIP") + val_info
        print(
            f"[{i}/{total}] {pdb_id} | bonds: {bonds_str} | "
            f"feasible: YES | mods: {mods_display} | smiles: {smiles_display}"
        )

    print(f"\nTotal processed (feasible): {processed}")
    print(f"Mods  OK: {mods_ok}  ERROR: {mods_err}")
    print(f"SMILES OK: {smiles_ok}  ERROR: {smiles_err}  "
          f"TRUNCATED_FOLD: {smiles_trunc}")

    # ── Affinity dataset summary by p2smi_label ───────────────────────────────
    feasible_dets     = [d for d in all_detect_results if d.get('p2smi_feasible') == 'YES']
    not_feasible_dets = [d for d in all_detect_results if d.get('p2smi_feasible') != 'YES']

    def _label_count(dets: list, label: str) -> int:
        return sum(1 for d in dets if (d.get('p2smi_label') or 'UNKNOWN') == label)

    print("\n=== Affinity Dataset Summary ===")
    print(f"Total entries with binding affinity: {len(all_detect_results)}")
    print()
    print(f"Feasible for prediction (p2smi_feasible=YES): {len(feasible_dets)}")
    print(f"  HT   (head-to-tail)          : {_label_count(feasible_dets, 'HT')}")
    print(f"  SS   (disulfide)             : {_label_count(feasible_dets, 'SS')}")
    print(f"  SCSC (sidechain-sidechain)   : {_label_count(feasible_dets, 'SCSC')}")
    print(f"  SCNT (sidechain-to-N-term)   : {_label_count(feasible_dets, 'SCNT')}")
    print(f"  SCCT (sidechain-to-C-term)   : {_label_count(feasible_dets, 'SCCT')}")
    print()
    print(f"Not feasible (p2smi_feasible=NO): {len(not_feasible_dets)}")
    print(f"  BICYCLIC    (2 ring-closing bonds)  : {_label_count(not_feasible_dets, 'BICYCLIC')}")
    print(f"  MULTICYCLIC (3+ ring-closing bonds) : {_label_count(not_feasible_dets, 'MULTICYCLIC')}")
    print(f"  NO_BOND     (none detected)         : {_label_count(not_feasible_dets, 'NO_BOND')}")
    print(f"  UNKNOWN                             : {_label_count(not_feasible_dets, 'UNKNOWN')}")


# ── PPIKB Stage-1 mode ────────────────────────────────────────────────────────

def read_ppikb_entries(xlsx_path: Path) -> list[dict]:
    """Return one row-dict per UNIQUE PDB_ID from the ppi_research sheet.

    Mirrors ppikb_boltzina_pipeline.load_entries + dedup_by_pdb (kept inline here so
    this prep step stays torch-free; importing that module would pull the whole
    boltzina/torch stack for two trivial helpers).  First occurrence of each PDB_ID
    wins; rows without a PDB_ID are dropped with a warning count.
    """
    if openpyxl is None:
        raise SystemExit(
            "--mode affinity_ppikb needs openpyxl; run this with boltzina-env's "
            "python (openpyxl is absent from boltz-env):\n"
            "  /home/nilsbeham/miniforge3/envs/boltzina-env/bin/python "
            "build_fasta_pipeline.py --mode affinity_ppikb")
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb[PPIKB_SHEET]
    rows = ws.iter_rows(values_only=True)
    header = [str(h).strip() if h is not None else "" for h in next(rows)]
    seen: set[str] = set()
    out: list[dict] = []
    no_pdb = 0
    for raw in rows:
        if raw is None:
            continue
        row = {h: ("" if v is None else (v.strip() if isinstance(v, str) else v))
               for h, v in zip(header, raw)}
        if not any(str(v).strip() for v in row.values()):
            continue
        pdb = str(row.get("PDB_ID", "") or "").strip().upper()
        if not pdb:
            no_pdb += 1
            continue
        if pdb in seen:
            continue
        seen.add(pdb)
        out.append(row)
    wb.close()
    if no_pdb:
        print(f"WARNING: skipped {no_pdb} rows with no PDB_ID")
    return out


def load_existing_ppikb_stage1() -> set[str]:
    if not PPIKB_STAGE1_CSV.exists():
        return set()
    with open(PPIKB_STAGE1_CSV, newline="") as f:
        return {row["PDB"].strip().upper() for row in csv.DictReader(f)}


def append_ppikb_stage1_result(row: dict) -> None:
    PPIKB_STAGE1_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = not PPIKB_STAGE1_CSV.exists()
    with open(PPIKB_STAGE1_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PPIKB_STAGE1_COLUMNS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


@dataclass
class RegisterCheck:
    """Whether ring-bond positions index the sequence that will be folded."""
    ok: bool
    reason: str = ""


def peptide_register_ok(pdb_id: str, det: dict, folded_len: int):
    """Do `det`'s ring-bond positions number the folded sequence?

    `detect_cyclization` builds `seq_pos` by ranking the auth_seq_ids it finds in
    `_atom_site` for the peptide chain, so every position it reports (and the
    implicit C-terminus `len(seq_pos)` that `build_boltz_constraints` writes for
    SCCT) counts MODELLED residues.  The folded sequence is `canonical_seq`, the
    SEQRES construct.  Those two agree only when the crystal models the whole
    polymer and nothing else shares its chain id.

    Returns None when the check cannot be made (no CIF, no polymer rows), which
    the caller treats as "do not block"; an unavailable check must not silently
    become an exclusion.
    """
    from ...smiles import cyclization as _dc
    chain_id = str(det.get("peptide_chain", "") or "").strip()
    if not chain_id or not folded_len:
        return None
    try:
        rows = _dc._parse_cif_loop(_dc.fetch_cif(pdb_id), "_atom_site")
    except Exception:                                              # noqa: BLE001
        return None

    # Same row filter dc applies, plus the two columns it drops.
    ents: dict[str, set] = {}
    for row in rows:
        if row.get("pdbx_PDB_model_num", "1") not in ("1", ".", "?"):
            continue
        if row.get("auth_asym_id", "") != chain_id:
            continue
        comp = (row.get("label_comp_id", "") or "").upper()
        if comp in ("HOH", "WAT", "DOD") or comp in _dc.IONS:
            continue
        try:
            lseq = int(row.get("label_seq_id", "."))
        except ValueError:
            # A non-polymer group carries label_seq_id '.'; it occupies an
            # auth_seq_id and so inflates seq_pos, but it is not a residue.
            ents.setdefault(row.get("label_entity_id", "?"), set())
            continue
        ents.setdefault(row.get("label_entity_id", "?"), set()).add(lseq)

    polymers = {e: s for e, s in ents.items() if s}
    if not polymers:
        return None
    if len(polymers) > 1:
        return RegisterCheck(False, (
            f"chain {chain_id} carries {len(polymers)} polymer entities "
            f"({', '.join(sorted(polymers))}), so its residue numbering is not "
            f"a single sequence"))
    modelled = next(iter(polymers.values()))
    expected = set(range(1, folded_len + 1))
    if modelled == expected:
        return RegisterCheck(True)
    missing = sorted(expected - modelled)
    extra   = sorted(modelled - expected)
    bits = []
    if missing:
        bits.append(f"{len(missing)} unmodelled residue(s) at {missing[:6]}"
                    + ("…" if len(missing) > 6 else ""))
    if extra:
        bits.append(f"{len(extra)} modelled residue(s) beyond the folded "
                    f"length at {extra[:6]}" + ("…" if len(extra) > 6 else ""))
    return RegisterCheck(False, (
        f"chain {chain_id} models {len(modelled)} of {folded_len} sequence "
        f"positions (" + "; ".join(bits) + ")"))


def build_ppikb_stage1_row(entry: dict) -> dict:
    """Build one PPIKB Stage-1 CSV row from a ppi_research entry.

    Peptide chemistry:
      canonical_seq + modifications come from process_modifications_entry (RCSB
      pdbx_seq_one_letter_code → 'X'-substituted sequence + {position, ccd} list).
      This is the SAME source the CPSet modifications track uses and needs no CIF
      and no smiles_gen.  For a fully-canonical linear peptide whose polymer-entity
      API call fails, we fall back to the xlsx Peptide_Sequence (upper-cased, no
      modifications) so a transient RCSB miss doesn't cost coverage.

    Cyclization (cyclic entries only):
      detect_cyclization gives the ring bond type + atoms; build_boltz_constraints
      turns them into (cyclic_flag, bond_constraints_json).  Cyclic entries whose
      cyclization is not Boltz-feasible (BICYCLIC / MULTICYCLIC / STAPLE / NO_BOND
      → p2smi_feasible != YES) are dropped, the same exclusion the CPSet pipeline
      applies.  Linear entries skip detection entirely and are modelled as a plain
      (non-cyclic) protein chain.

    Receptor:
      taken verbatim from the xlsx Protein_Sequence (the curated full-length
      receptor the affinity was measured against), so no RCSB fetch or crystal
      contact-resolution is needed for the single-receptor PPIKB layout.
    """
    from ...smiles import cyclization as dc

    pdb_id        = str(entry.get("PDB_ID", "") or "").strip().upper()
    linear_cyclic = str(entry.get("Linear/Cyclic", "") or "").strip()
    affinity_raw  = str(entry.get("Affinity", "") or "").strip()
    receptor_seq  = str(entry.get("Protein_Sequence", "") or "").strip()
    pep_seq_xlsx  = str(entry.get("Peptide_Sequence", "") or "").strip()
    try:
        pep_len = int(entry.get("Peptide_Length") or 0)
    except (TypeError, ValueError):
        pep_len = len(pep_seq_xlsx)

    base = {c: "" for c in PPIKB_STAGE1_COLUMNS}
    base.update({
        "PDB": pdb_id,
        "status": "ERROR",
        "linear_cyclic": linear_cyclic,
        "peptide_len_hint": pep_len or "",
        "experimental_affinity_raw": affinity_raw,
    })

    if not receptor_seq:
        base["status"] = "NO_RECEPTOR"
        base["error_message"] = "empty Protein_Sequence in xlsx"
        return base

    is_cyclic = linear_cyclic.lower().startswith("cyc")

    # ── peptide sequence + NCAA modifications (X-substituted seq + CCD list) ──
    mod_entry = {"PDB": pdb_id, "Length": str(pep_len or 0),
                 "Binding affinity (Kcal/mol)": "",
                 # Without this the chain is picked by length alone and the
                 # folding track can select a different chain from the scoring track.
                 "Peptide_Sequence": pep_seq_xlsx}
    mod = process_modifications_entry(mod_entry)
    if mod.get("status") == "OK":
        canonical_seq      = mod.get("canonical_seq", "")
        modifications_json = mod.get("modifications_json", "[]")
    elif not is_cyclic and pep_seq_xlsx:
        # Linear + canonical fallback: use the reported sequence as-is (no NCAA
        # identities available, but a linear canonical peptide has none to lose).
        canonical_seq      = pep_seq_xlsx.upper()
        modifications_json = "[]"
    else:
        base["status"] = "SEQ_ERROR"
        base["error_message"] = mod.get("error_message", "could not resolve peptide sequence")
        return base

    if not canonical_seq:
        base["status"] = "SEQ_ERROR"
        base["error_message"] = "empty canonical_seq"
        return base

    # ── fold the peptide the affinity was measured for, not the crystal fragment ──
    # canonical_seq is derived from the deposited structure, so it inherits the same
    # truncation as the scoring path (292 of 1,639 rows were shorter than the
    # reported peptide). This track self-folds, so there is nothing to pin and no
    # exclusion tier applies; only the sequence needs to be the complete one.
    # NCAA identities are remapped onto the reported numbering, not discarded.
    # Cyclic entries are NOT completed here. detect_cyclization's ring-bond
    # positions (build_boltz_constraints below) are 1-based in the DEPOSITED
    # chain, and lengthening the sequence ahead of a cross-link shifts every
    # SS/SCSC/SCNT/SCCT constraint out of register, the same off-by-N class of
    # bug as the 2R3C chain-pinning fix. Matches the scoring path, which reports
    # cyclic entries as CYCLIC_COMPLETION_DEFERRED.
    if is_cyclic:
        base["completion_note"] = "cyclic: full-length completion deferred"
        # The coverage check lives below, after dc.process_entry, because it
        # needs the bond type: a head-to-tail ring may legitimately start at a
        # different residue than the reference.
    else:
        from .. import completion as _pcomp
        canonical_seq, _mods, _note = _pcomp.complete_folded_sequence(
            canonical_seq, pep_seq_xlsx, json.loads(modifications_json or "[]"))
        if _note:
            modifications_json = json.dumps(_mods)
            base["completion_note"] = _note
            print(f"  [{pdb_id}] {_note}")

    # ── cyclization → bond type + constraints (cyclic entries only) ──────────
    if is_cyclic:
        # PIN the chain the sequence came from. Without this, detect_cyclization
        # selects again, by shortest-chain-of-length-4-or-more, so canonical_seq
        # could describe one chain while seq_pos and every ring-bond position was
        # indexed against another. Measured: 4 cyclic PPIKB entries (1TMB, 3U1J,
        # 4WK0, 2WBY) landed on a different chain that way, and in all 4 the two
        # chains carry different sequences. The scoring path already pins
        # (ppikb_boltzina_pipeline.build_peptide_mol); this is the same rule, and
        # CHAIN_SELECTION_DESIGN.md states it as a hard requirement.
        _pin = str(mod.get("peptide_chain", "") or "").strip()
        det = dc.process_entry({"PDB": pdb_id, "aminoacid_length": str(pep_len or 0),
                                "type": ""},
                               reported_seq=pep_seq_xlsx or None,
                               chain_override=_pin or None)
        # If the pin could not be honoured the ring bonds describe a chain other
        # than the folded sequence, which is an off-by-N cross-link, not a
        # degraded-quality result. Excluded rather than folded wrong; the
        # scoring path raises ChainSourceConflict for the identical condition.
        # The empty case must be included: when the override cannot be honoured
        # dc returns early with peptide_chain='', so requiring _det_chain to be
        # truthy made this unreachable in BOTH directions: a pin that could not be
        # honoured then fell through and was mislabelled DROP_INFEASIBLE (UNKNOWN).
        _det_chain = str(det.get("peptide_chain", "") or "").strip()
        if _pin and _det_chain != _pin:
            base["status"] = "CHAIN_SOURCE_CONFLICT"
            base["error_message"] = (
                f"cyclization was detected on chain {_det_chain!r} but the folded "
                f"sequence comes from chain {_pin!r}; the ring-bond positions do "
                f"not index the molecule being folded")
            return base
        if det.get("p2smi_feasible") != "YES":
            base["status"] = "DROP_INFEASIBLE"
            base["bond_type"] = det.get("p2smi_label", "UNKNOWN")
            base["error_message"] = (
                f"cyclization not Boltz-feasible "
                f"(label={det.get('p2smi_label', 'UNKNOWN')}, "
                f"bonds={det.get('bonds_detected', '') or 'none'})")
            return base
        # The ring-bond constraints and the folded sequence must be numbered in
        # the SAME space. They are not, whenever the crystal leaves residues
        # unmodelled: detect_cyclization builds seq_pos as
        # {seq_id: i+1 for i, seq_id in enumerate(sorted(modelled seq_ids))}, so
        # every position it reports (and SCCT's implicit C-terminus, seq_len)
        # counts MODELLED residues, while canonical_seq is the SEQRES construct
        # that actually gets folded. Measured over all 98 cyclic entries reaching
        # this point: 24 have different lengths on the two sides, 19 of which
        # ship OK today, and the gap can be large (4RE1 50 vs 149, 5DRZ 15 vs 36,
        # 1TMB 5 vs 13). Those entries fold with every disulfide and side-chain
        # cross-link pointing at the wrong residue.
        #
        # This is the register failure the block above reasons about, one step
        # earlier than it looks for it: completion is not what lengthens the
        # sequence relative to seq_pos; SEQRES already has. Deferring rather
        # than remapping is the conservative choice and matches how the scoring
        # path treats cyclic entries it cannot place; remapping through
        # align_reported_to_chain would recover most of these and is the obvious
        # follow-up, but it changes which molecule is folded and should not be
        # done silently.
        #
        # The test is NOT a length comparison. `dc.parse_atom_site` drops only
        # waters and ions, so a glycerol, a spin label or a PL0/MRZ group that
        # shares the peptide's auth chain id is counted as a residue: 7 cyclic
        # entries here (4X0W, 4X1N, 4X1S, 4X1R, 6N87, 6BVH, 2YQ6). In every one
        # the polymer is fully modelled and the extra group sorts LAST, so ranks
        # 1..N are already correct; a length test defers them anyway and threw
        # away 5 perfectly good entries. Conversely a length test is blind to one
        # unmodelled residue cancelling one extra non-polymer group, which is one
        # deposit away given the dataset already has 7 instances of the second
        # ingredient. Same equal-length blind spot the coverage check below is
        # written to avoid, so it must not be reintroduced here.
        #
        # The exact predicate uses two _atom_site columns dc reads and discards:
        # register holds iff every counted residue belongs to ONE polymer entity
        # and that entity's modelled label_seq_id set is exactly {1..N} for
        # N = len(canonical_seq).
        _reg = peptide_register_ok(pdb_id, det, len(canonical_seq))
        if _reg is not None and not _reg.ok:
            base["status"] = "CYCLIC_COMPLETION_DEFERRED"
            base["bond_type"] = det.get("p2smi_label", "")
            base["error_message"] = (
                f"ring-bond positions do not index the folded sequence: "
                f"{_reg.reason}")
            base["completion_note"] = base["error_message"]
            return base

        cyclic_flag, bond_constraints_json = build_boltz_constraints(det)
        bond_type = det.get("p2smi_label", "")

        # A cyclic entry that does not COVER the reported peptide must not ship
        # as OK. The scoring path excludes exactly these as
        # CYCLIC_COMPLETION_DEFERRED; shipping them OK here made the two tracks
        # disagree about which molecule the same PDB describes.
        #
        # The criterion is the scoring path's own, any reported residue with no
        # counterpart, not a length comparison. An equal-length divergence (a
        # substitution, or an internal gap paired with a tag) is invisible to a
        # length test and still a different molecule. HT rings are compared
        # across rotations, because a macrocycle has no canonical start residue.
        from ...core import chains as _pcs2
        from .. import completion as _pcomp2
        _rep = _pcs2.normalise_sequence(pep_seq_xlsx)
        _der = _pcs2.normalise_sequence(canonical_seq)
        _gap = _pcomp2.reported_coverage_gap(
            canonical_seq, pep_seq_xlsx,
            _pcomp2.cap_positions_of(json.loads(modifications_json or "[]")),
            rotatable=(bond_type == "HT"))
        if _rep and _der and _gap:
            base["status"] = "CYCLIC_COMPLETION_DEFERRED"
            base["bond_type"] = bond_type
            base["error_message"] = (
                f"cyclic peptide folds {len(_der)} residues covering "
                f"{len(_rep) - _gap} of a reported {len(_rep)} ({_gap} "
                f"unmatched); macrocycle completion is deferred, so this entry "
                f"is excluded rather than folded truncated")
            base["completion_note"] = base["error_message"]
            return base
    else:
        cyclic_flag, bond_constraints_json, bond_type = "false", "[]", "LINEAR"

    modeled_len = len(canonical_seq)
    base.update({
        "status": "OK",
        "modeled_len": modeled_len,
        "length_mismatch": peptide_length_flag(modeled_len, pep_len),
        "canonical_seq": canonical_seq,
        "modifications_json": modifications_json,
        "bond_type": bond_type,
        "cyclic_flag": cyclic_flag,
        "bond_constraints_json": bond_constraints_json,
        "receptor_seq": receptor_seq,
        "error_message": "",
    })
    return base


def run_ppikb_stage1_pipeline(args: argparse.Namespace) -> None:
    """Emit ppikb_stage1_run/ppikb_stage1_input.csv for the PPIKB (ppi_research) dataset.

    Resumable: PDBs already present in the output CSV are skipped.  Rows are
    appended one at a time so an interrupted run keeps its progress.
    """
    print(f"Mode       : affinity_ppikb (Stage-1 structure-confidence input)")
    print(f"XLSX input : {PPIKB_XLSX} [{PPIKB_SHEET}]")
    print(f"Results    : {PPIKB_STAGE1_CSV}\n")

    entries = read_ppikb_entries(PPIKB_XLSX)
    print(f"Unique PDB IDs: {len(entries)}")
    if args.limit is not None:
        entries = entries[: args.limit]
        print(f"  (limited to first {args.limit} by --limit)")

    existing = load_existing_ppikb_stage1()
    print(f"Already processed: {len(existing)} (will skip)\n")

    counts: dict[str, int] = {}
    for i, entry in enumerate(entries, 1):
        pdb_id = str(entry.get("PDB_ID", "") or "").strip().upper()
        if pdb_id in existing:
            print(f"[{i}/{len(entries)}] {pdb_id}  SKIPPED (already present)")
            continue
        try:
            row = build_ppikb_stage1_row(entry)
        except Exception as exc:                                   # noqa: BLE001
            row = {c: "" for c in PPIKB_STAGE1_COLUMNS}
            row.update({"PDB": pdb_id, "status": "ERROR",
                        "linear_cyclic": str(entry.get("Linear/Cyclic", "") or "").strip(),
                        "experimental_affinity_raw": str(entry.get("Affinity", "") or "").strip(),
                        "error_message": f"{type(exc).__name__}: {exc}"})
        append_ppikb_stage1_result(row)
        counts[row["status"]] = counts.get(row["status"], 0) + 1
        print(f"[{i}/{len(entries)}] {pdb_id}  {row['status']}  "
              f"[{row.get('linear_cyclic', '')}/{row.get('bond_type', '')}]  "
              f"{row.get('error_message', '')}")

    print("\n=== PPIKB Stage-1 build summary ===")
    for k in sorted(counts):
        print(f"  {k:<16}: {counts[k]}")
    print(f"CSV: {PPIKB_STAGE1_CSV}")


# ── CLI argument parsing ──────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments for build_fasta_pipeline.py.

    All arguments are optional with sensible defaults so the script can be
    invoked with no arguments at all, preserving the original smiles-mode
    behaviour for existing users.

    Returns:
        argparse.Namespace with attributes:
            mode  (str):       'smiles' or 'modifications'
            limit (int|None):  maximum number of entries to process, or None
    """
    p = argparse.ArgumentParser(
        description=(
            "Build Boltz-2 input files for cyclic peptides.  "
            "Use --mode smiles (default) for SMILES ligand encoding, "
            "or --mode modifications for Boltz-2's native modifications field."
        )
    )
    p.add_argument(
        "--mode",
        choices=["smiles", "modifications", "affinity", "affinity_ppikb"],
        default="smiles",          # default preserves original behaviour
        help=(
            "Prediction mode.  'smiles' (default): existing behaviour, writes "
            "pipeline_results.csv.  'modifications': writes modifications_results.csv.  "
            "'affinity': reads CPSet_dataset.csv with binding affinity, writes "
            "affinity_modifications_results.csv and affinity_smiles_results.csv.  "
            "'affinity_ppikb': reads Affinity_Dataset_branch_.xlsx (ppi_research) and "
            "writes ppikb_stage1_run/ppikb_stage1_input.csv for the Stage-1 structure-confidence run."
        ),
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Process only the first N entries.  "
            "IMPORTANT: for test runs only; remove this flag for a full production run."
        ),
    )
    p.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Print per-entry detect_cyclization result after each detection call.",
    )
    return p.parse_args()

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    """Drive the full pipeline: parse CLI args and dispatch to the correct mode.

    When --mode smiles (the default) is selected, the existing SMILES pipeline
    runs exactly as before; no existing code paths have changed.

    When --mode modifications is selected, the new modifications pipeline runs
    instead: reads CPSet_dataset.csv, calls parse_seq_to_modifications() and
    verify_modifications() per entry, and writes modifications_results.csv.

    The --limit N argument is honoured in both modes.  When active, a prominently
    visible WARNING is printed to stdout and written to the log file so test runs
    are never mistaken for full production runs.
    """
    args = parse_args()  # parse CLI arguments; defaults to --mode smiles, no --limit

    # ── --limit warning (both modes) ─────────────────────────────────────────
    # Print a prominently visible warning so nobody runs a limited test run and
    # thinks the output represents the full dataset.  Also written to the log
    # file so the warning is preserved in the audit trail.
    if args.limit is not None:
        warning = (
            f"WARNING: --limit {args.limit} is set, "
            f"only processing first {args.limit} entries.  "
            f"Remove this flag for a full run."
        )
        print(warning)
        log("PIPELINE", "WARNING", warning)

    # ── Mode dispatch ─────────────────────────────────────────────────────────
    if args.mode == "affinity_ppikb":
        run_ppikb_stage1_pipeline(args)
        return

    if args.mode == "affinity":
        run_affinity_pipeline(args, debug=args.debug)
        return

    if args.mode == "modifications":
        # Hand off entirely to the modifications-mode pipeline and return.
        run_modifications_pipeline(args)
        return

    # ── smiles mode (default): original pipeline, completely unchanged ───────
    # Everything below is the original main() body.  The only additions are:
    #   - "Mode : smiles" print at the top (cosmetic, matches modifications output)
    #   - application of args.limit to the entries list before the main loop
    print(f"Mode       : smiles")
    print(f"CSV input  : {CSV_IN}")
    print(f"FASTA dir  : {FASTA_DIR}")
    print(f"p2smi dir  : {P2SMI_DIR}")
    print(f"Results    : {RESULTS_CSV}")
    print(f"Log        : {_pcp._log_path}\n")

    entries  = read_ht_entries(CSV_IN)
    # Apply --limit if provided, capping how many entries the loop will process.
    if args.limit is not None:
        entries = entries[: args.limit]
    # Load previously processed entries to skip them (resumability).
    existing = load_existing_results()
    print(f"Entries in CSV      : {len(entries)}")
    print(f"Already processed   : {len(existing)} (will skip)\n")

    counters: dict[str, int] = {
        "OK": 0, "INVALID_SMILES": 0, "FASTA_ERROR": 0, "FETCH_ERROR": 0,
    }
    skipped  = 0
    failures: list[tuple[str, str, str]] = []  # (pdb_id, status, error_message)

    for i, entry in enumerate(entries, 1):
        pdb_id = entry["PDB"].upper()
        print(f"[{i:02d}/{len(entries)}] {pdb_id}", end="  ")

        # Skip if already in results CSV (from a previous run).
        if pdb_id in existing:
            prev = existing[pdb_id].get("status", "OK")
            counters[prev] = counters.get(prev, 0) + 1
            skipped += 1
            print(f"SKIPPED (prev={prev})")
            continue

        result = process_entry(entry)
        append_result(result)

        status = result["status"]
        counters[status] = counters.get(status, 0) + 1
        print(status)

        if status != "OK":
            failures.append((pdb_id, status, result["error_message"]))

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  {'SKIPPED':<18} {skipped}  (already in {RESULTS_CSV.name})")
    for status, count in counters.items():
        print(f"  {status:<18} {count}")
    print(f"  {'TOTAL':<18} {len(entries)}")

    if failures:
        print("\nFailed entries:")
        for pdb_id, status, msg in failures:
            print(f"  {pdb_id:<8}  {status:<16}  {msg[:80]}")

    print(f"\nResults written to: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
