#!/usr/bin/env python3
"""
Boltz2_predictor.py

Run Boltz-2 structure (and optional affinity) predictions for cyclic peptides.
Two operating modes are supported, selected with --mode:

  smiles (default)
    Reads pipeline_results.csv (produced by build_fasta_pipeline.py --mode smiles).
    Encodes the cyclic peptide as a SMILES ligand in the Boltz-2 YAML.
    CIF output goes to cif_results/ and the prediction log to prediction_log.csv.

  modifications
    Reads modifications_results.csv (produced by build_fasta_pipeline.py --mode modifications).
    Represents the cyclic peptide as a protein chain with cyclic: true, with
    non-canonical amino acids specified as CCD codes via the Boltz-2 modifications
    field.  CIF output goes to cif_results_modifications/ and the prediction log
    to prediction_log_modifications.csv.

Both modes share the same overall pipeline per entry:
  1. Skip if CIF output files already exist (re-run safety / resumability).
  2. Fetch the receptor's amino-acid sequence from RCSB: download FASTA, pick
     the longest chain (heuristic: receptor is always longer than the peptide).
  3. Write a Boltz-2 YAML input file (mode-specific format).
  4. Execute "boltz predict" as a subprocess.
  5. Copy resulting .cif files to the mode-specific CIF results directory.
  6. Append a one-line status entry to the mode-specific prediction log CSV.

Reads from:
  pipeline_results.csv:         produced by build_fasta_pipeline.py --mode smiles
  modifications_results.csv:    produced by build_fasta_pipeline.py --mode modifications

Writes to:
  boltz2_outputs/inputs/:            generated YAML files (one per PDB, both modes)
  boltz2_outputs/:                   raw Boltz-2 output directories
  cif_results/:                      final CIF files for smiles mode
  cif_results_modifications/:        final CIF files for modifications mode
  prediction_log.csv:                per-PDB status log for smiles mode
  prediction_log_modifications.csv:  per-PDB status log for modifications mode
  prediction_log.txt:                timestamped human-readable log (plain text)

Usage:
    python Boltz2_predictor.py [OPTIONS]

    --mode         smiles (default) or modifications
    --boltz-bin    Path to the boltz binary (auto-detected if omitted:
                   first checks <script_dir>/boltz-env/bin/boltz, then PATH)
    --limit N      Process only the first N OK entries (for testing)
    --out-dir PATH Directory for Boltz2 raw outputs (default: ./boltz2_outputs)
"""

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
import yaml

from ..core import msa_cache                      # sequence-keyed MSA reuse; see MSA_POLICY.md

# Anchor all default paths relative to this script's own location, so the
# script works correctly regardless of which directory it is invoked from.
SCRIPT_DIR = Path(__file__).resolve().parent
CSV_PATH = SCRIPT_DIR / "pipeline_results.csv"                    # smiles-mode input CSV
MODIFICATIONS_CSV_PATH = SCRIPT_DIR / "modifications_results.csv"  # modifications-mode input CSV
AFFINITY_MODIFICATIONS_CSV_PATH = SCRIPT_DIR / "affinity_modifications_results.csv"
AFFINITY_SMILES_CSV_PATH        = SCRIPT_DIR / "affinity_smiles_results.csv"
CPSET_CSV_PATH                  = SCRIPT_DIR / "CPSet_dataset.csv"
AFFINITY_RUN_DIR                = SCRIPT_DIR / "boltz_affinity_run"
# PPIKB Stage-1 structure-confidence track (--mode affinity_ppikb): input CSV is
# produced by build_fasta_pipeline.py --mode affinity_ppikb and carries the receptor
# sequence in-row, so this run needs NO RCSB fetch.  No affinity head is run.
PPIKB_STAGE1_RUN_DIR            = SCRIPT_DIR / "ppikb_stage1_run"
PPIKB_STAGE1_CSV_PATH           = PPIKB_STAGE1_RUN_DIR / "ppikb_stage1_input.csv"
# Produced by detect_interface.py; authoritative source for which receptor chains
# an interface (INTERFACE_HOMO) entry needs.  Used as a fallback when the affinity
# input CSVs predate the receptor_chains_json column.
INTERFACE_RESULTS_CSV_PATH      = SCRIPT_DIR / "detect_interface_results.csv"

# Cap on the token count for which run_boltz captures trunk embeddings
# (--write_embeddings).  The z tensor is (T, T, 128) float32 and does not
# compress (measured 0.92x on a 79-token fold), so its cost is O(T^2): the full
# PPIKB Stage-1 set would write ~708 GB, of which the 224 entries above 1200
# tokens account for ~516 GB, and the largest (7379 tokens) would need a single
# 27.9 GB npz that np.savez_compressed must hold in host RAM.  Above the cap the
# fold still runs normally; only the embeddings capture is dropped, and the
# skip is logged with the token count so the omissions are auditable.
EMBEDDINGS_MAX_TOKENS           = 1200

# Tolerance (Angstroms) added to each Stage 1 Cα–Cα distance when it is emitted as a
# Stage 2 shape-hint contact constraint (see compute_shape_constraints).  Boltz contact
# constraints are one-sided upper bounds, so this is slack above the measured distance,
# not a symmetric window.  Kept tight (1.0 Å) so the constraints actually pin the local
# backbone geometry rather than leaving it free to drift.
SHAPE_HINT_TOLERANCE = 1.0

# Constraints whose max_distance exceeds this (after adding tolerance) are dropped: a
# Cα–Cα distance beyond ~10 Å is too loose to constrain the fold and only adds noise.
SHAPE_HINT_MAX_DISTANCE = 10.0

# LEVER 1: tight tolerance.  Low default for the --shape-tolerance parameter, so a
# Stage 2 shape contact's max_distance sits essentially at the measured Stage 1 distance
# and the one-sided flat-bottom "dead zone" (zero force below max_distance) is as small
# as possible.  The pre-change behaviour used SHAPE_HINT_TOLERANCE (1.0 Å); pass
# --shape-tolerance 1.0 to reproduce that baseline byte-for-byte.
SHAPE_HINT_TOLERANCE_TIGHT = 0.25

# Hard lower/upper bounds Boltz accepts for a contact max_distance.  Every Stage 2 shape
# or receptor-anchor contact distance is kept inside [CONTACT_MIN_DISTANCE,
# CONTACT_MAX_DISTANCE]: values below the floor are clamped up, values above the ceiling
# are dropped, and both are logged.  (The shape block additionally drops anything above
# the tighter SHAPE_HINT_MAX_DISTANCE, so the 20 Å ceiling is never the binding limit
# there; it guards the receptor-anchor block and any future loosening.)
CONTACT_MIN_DISTANCE = 4.0
CONTACT_MAX_DISTANCE = 20.0

# LEVER 2: receptor anchors as the primary shape signal.  When --receptor-anchor-primary
# is set and the caller has not given an explicit --max-ligand-ligand-pairs, the pure
# ligand–ligand shape pairs are capped to this few (the tightest are kept) so the
# receptor-residue→ligand-atom anchors dominate the shape signal.
ANCHOR_PRIMARY_LIGAND_LIGAND_MAX = 4

# _log_path is module-level so that build_fasta_pipeline.py can redirect it
# (avoid mixing its log output into Boltz2's prediction log).
_log_path: Path = SCRIPT_DIR / "prediction_log.txt"


# ─── Reused from process_cyclic_peptides.py ──────────────────────────────────

def find_boltz_bin(hint: str | None = None) -> Path:
    """Locate the boltz binary used to run predictions.

    Resolution order:
      1. --boltz-bin CLI argument (hint), if provided.
      2. <script_dir>/boltz-env/bin/boltz:   the local virtual-environment
         that lives alongside this script.
      3. System PATH: works when the user has activated a virtual environment
         that contains boltz before running this script.

    Raises FileNotFoundError with an actionable message when nothing is found.
    """
    if hint:
        p = Path(hint)
        if p.exists():
            return p
        raise FileNotFoundError(f"boltz binary not found at: {hint}")
    # Prefer the local virtual environment so the script is self-contained.
    local = SCRIPT_DIR / "boltz-env" / "bin" / "boltz"
    if local.exists():
        return local
    # Fall back to whatever is on the system PATH (e.g., an activated venv).
    which = shutil.which("boltz")
    if which:
        return Path(which)
    raise FileNotFoundError(
        "Cannot find the boltz binary.\n"
        "Options:\n"
        "  1. Activate the virtual environment:  source boltz-env/bin/activate\n"
        "  2. Pass the path explicitly:          --boltz-bin /path/to/boltz"
    )


def fetch_fasta(pdb_id: str, max_retries: int = 3) -> dict[str, dict]:
    """Download the FASTA sequence file for a PDB entry from RCSB.

    RCSB provides a plain-text FASTA endpoint:
        https://www.rcsb.org/fasta/entry/{PDB_ID}
    Each record in the file represents one protein entity.  Multiple chains that
    share the same sequence (e.g. homo-dimers) are listed on a single header line.

    Returns {auth_chain_id: {"seq": str, "entity_id": str, "description": str}}.

    Implements exponential back-off (1s, 2s, 4s) to handle transient network
    errors or RCSB rate limiting without crashing the full batch run.
    """
    url = f"https://www.rcsb.org/fasta/entry/{pdb_id}"
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            return _parse_fasta(resp.text)
        except requests.RequestException as e:
            if attempt < max_retries - 1:
                # Exponential back-off: wait 2^attempt seconds before the next try.
                time.sleep(2 ** attempt)
            else:
                # All retries exhausted; propagate a descriptive error.
                raise RuntimeError(f"Failed to fetch FASTA for {pdb_id}: {e}") from e
    return {}


def _parse_fasta(fasta_text: str) -> dict[str, dict]:
    """Parse raw RCSB FASTA text into a per-chain dictionary.

    RCSB FASTA format (one record per entity):
        >PDB_ENTITYID|Chain AUTH_IDS[auth AUTH_IDS]|DESCRIPTION|ORGANISM
        SEQUENCESEQUENCESEQUENCE...

    The inner _flush() helper is called every time a new '>' header is
    encountered (and once more at the end).  It writes the accumulated sequence
    for the current record into the output dict, one entry per auth chain ID.
    """
    chains: dict[str, dict] = {}
    current_auth_ids: list[str] = []
    current_entity_id: str = ""
    current_description: str = ""
    current_seq_parts: list[str] = []

    def _flush() -> None:
        # Save the accumulated sequence under each auth chain ID found in the header.
        if current_auth_ids and current_seq_parts:
            seq = "".join(current_seq_parts)
            for auth_id in current_auth_ids:
                chains[auth_id] = {
                    "seq": seq,
                    "entity_id": current_entity_id,
                    "description": current_description,
                }

    for line in fasta_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            # Flush the previous record before starting a new one.
            _flush()
            parts = line[1:].split("|")
            first = parts[0]
            # Entity ID: number after the last '_' in the first field
            # e.g. "1G9I_2" → entity_id "2"
            current_entity_id = first.rsplit("_", 1)[-1] if "_" in first else ""
            # Description: third pipe-separated field (index 2)
            current_description = parts[2].strip() if len(parts) > 2 else ""
            current_auth_ids = _extract_auth_chain_ids(line)
            current_seq_parts = []
        else:
            # Sequence lines are plain amino-acid letters, so accumulate them.
            current_seq_parts.append(line)

    # Flush the last record (no trailing '>' header to trigger it).
    _flush()
    return chains


def _extract_auth_chain_ids(header: str) -> list[str]:
    """Pull the auth chain ID(s) from a RCSB FASTA header line.

    Two header styles are handled:
      1. With explicit [auth ...] block:
           >1G9I_1|Chain A[auth A]|...      → ['A']
           >1E4W_1|Chains H,L[auth H,L]|... → ['H', 'L']
      2. Without [auth ...] block (older / simpler entries):
           >1ABC_1|Chain B|Some protein|...  → ['B']

    The [auth ...] block is preferred because it always uses the 'author chain ID'
    that matches the chain labels in the deposited PDB/CIF coordinate files.
    """
    # Prefer the explicit [auth ...] block when present.
    auth_match = re.search(r"\[auth ([^\]]+)\]", header)
    if auth_match:
        return [c.strip() for c in auth_match.group(1).split(",")]
    # Fall back to the "Chain(s) X,Y" pattern before the first '|'.
    chain_match = re.search(r"Chains?\s+([A-Za-z][A-Za-z0-9,\s]*)", header)
    if chain_match:
        raw = chain_match.group(1).split("|")[0]
        return [c.strip() for c in raw.split(",") if c.strip()]
    return []


def run_boltz(
    yaml_path: Path,
    boltz_bin: Path,
    outputs_dir: Path,
    diffusion_samples: int = 1,
    use_msa_server: bool = True,
    n_tokens: "int | None" = None,
) -> subprocess.CompletedProcess:
    """Run 'boltz predict' as a subprocess and return its CompletedProcess.

    The --override flag tells boltz to overwrite any pre-existing output
    directory for this PDB rather than raising an error, which is necessary
    when re-running a previously failed or interrupted prediction.

    stdout and stderr are captured (capture_output=True) so the caller can
    inspect them and include a snippet in the log on failure.

    n_tokens is the entry's total token count (receptor + peptide residues).
    When it exceeds EMBEDDINGS_MAX_TOKENS, --write_embeddings is dropped for
    THIS ENTRY ONLY (the fold itself is unaffected) because the z tensor is
    O(T^2).  Callers that pass None get embeddings unconditionally.
    """
    affinity_ckpt = Path.home() / ".boltz" / "boltz2_aff.ckpt"
    write_embeddings = n_tokens is None or n_tokens <= EMBEDDINGS_MAX_TOKENS
    if not write_embeddings:
        log(Path(yaml_path).stem, "INFO",
            f"embeddings skipped: {n_tokens} tokens > {EMBEDDINGS_MAX_TOKENS} cap "
            f"(fold proceeds normally, no embeddings_*.npz written)")
    cmd = [
        str(boltz_bin), "predict", str(yaml_path),
        "--out_dir", str(outputs_dir),
        "--override",
        "--use_potentials",
        "--no_kernels",
        *(["--write_embeddings"] if write_embeddings else []),
        "--diffusion_samples", str(diffusion_samples),
        "--diffusion_samples_affinity", "1",
        "--sampling_steps_affinity", "100",
        "--affinity_checkpoint", str(affinity_ckpt),
    ]
    if use_msa_server:
        cmd += [
            "--use_msa_server",
            "--max_msa_seqs", "128",
            "--subsample_msa",
            "--num_subsampled_msa", "128",
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    # Fold once, reuse forever: any alignment MMseqs2 just built goes into the
    # sequence-keyed cache, so the next entry sharing this receptor costs nothing.
    # Scoped to this target's own results dir; globbing outputs_dir would rescan
    # every earlier result on every call.
    if use_msa_server and proc.returncode == 0:
        try:
            msa_cache.get_cache().harvest_run(
                Path(outputs_dir) / f"boltz_results_{Path(yaml_path).stem}")
        except Exception as exc:                                   # noqa: BLE001
            # caching is an optimisation; never fail a good fold over it
            print(f"  WARNING: MSA cache harvest failed: {exc}")
    return proc


def diagnose_boltz_failure(result: subprocess.CompletedProcess) -> str:
    """Explain why a boltz run that exited 0 still produced no CIF files.

    boltz catches several errors internally, prints them, and exits 0 anyway, so
    a returncode==0 check alone records them as "success":

      * CUDA/VRAM out-of-memory: boltz/model/models/boltz2.py prints
        "| WARNING: ran out of memory, skipping batch" and returns
        {"exception": True}; boltz/data/write/writer.py then returns without
        writing any CIF, confidence JSON, or npz.
      * Input parse/processing errors: boltz/main.py prints
        "Failed to process <path>. Skipping. Error: <msg>."

    Both go to stdout, which the caller previously discarded (only stderr was
    inspected, and only when returncode != 0).  Returns a specific reason when
    one is recognised, otherwise the original generic message.
    """
    out = f"{result.stdout or ''}\n{result.stderr or ''}"

    if "ran out of memory, skipping batch" in out:
        return ("GPU VRAM OOM: boltz caught a CUDA out-of-memory error and skipped "
                "the batch (exit 0, no CIF written)")

    m = re.search(r"Failed to process .*?\. Skipping\. Error: (.*)", out)
    if m:
        return f"YAML parse/processing error: {m.group(1).strip().rstrip('.')}"

    return "Prediction succeeded but no CIF files found in output"


def collect_cif_files(pdb_id: str, outputs_dir: Path, dest_dir: Path) -> list[Path]:
    """Copy all CIF files from the boltz output directory to dest_dir.

    Boltz organises its output as:
        outputs_dir/boltz_results_{PDB_ID}/predictions/{PDB_ID}/*.cif

    This function flattens that structure by copying all .cif files directly
    into dest_dir, making them easy to find without navigating the nested tree.
    Returns the list of destination paths for logging purposes.
    """
    # Navigate the boltz-specific nested output directory structure.
    pred_dir = outputs_dir / f"boltz_results_{pdb_id}" / "predictions" / pdb_id
    if not pred_dir.exists():
        # boltz may have failed silently; the caller will handle the empty list.
        return []
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for cif in pred_dir.glob("*.cif"):
        dest = dest_dir / cif.name
        shutil.copy2(cif, dest)
        copied.append(dest)
    return copied


def select_best_cif_by_bond(
    pdb_id: str,
    outputs_dir: Path,
    bond_constraints: list[dict],
) -> "tuple[Path, float] | None":
    """Return (cif_path, total_bond_distance) for the model with the shortest
    ring-closing bond distances, or None on failure.

    Scans all *.cif files in the boltz raw output prediction directory,
    parses chain P with Bio.PDB, computes the sum of distances for each
    ring-closing bond specified in bond_constraints, and returns the path
    and total distance of the CIF with the smallest total distance.

    bond_constraints entries have keys: atom1_res (1-based), atom1_name,
    atom2_res (1-based), atom2_name.

    Returns None (with a warning) on any failure.
    """
    from Bio.PDB import MMCIFParser
    import numpy as np

    pred_dir = outputs_dir / f"boltz_results_{pdb_id}" / "predictions" / pdb_id
    if not pred_dir.exists():
        print(f"WARNING: [{pdb_id}] pred_dir not found: {pred_dir}")
        return None

    cif_files = sorted(pred_dir.glob("*.cif"))
    if not cif_files:
        print(f"WARNING: [{pdb_id}] no CIF files found in {pred_dir}")
        return None

    parser = MMCIFParser(QUIET=True)
    best_path: "Path | None" = None
    best_dist = float("inf")

    for cif_path in cif_files:
        try:
            struct = parser.get_structure(pdb_id, str(cif_path))
            model = next(struct.get_models())
            chain_p = model["P"]
            residues = list(chain_p.get_residues())
            total_dist = 0.0
            for bc in bond_constraints:
                pos1 = bc["atom1_res"] - 1
                pos2 = bc["atom2_res"] - 1
                a1 = residues[pos1][bc["atom1_name"]].get_vector().get_array()
                a2 = residues[pos2][bc["atom2_name"]].get_vector().get_array()
                total_dist += float(np.linalg.norm(a1 - a2))
            if total_dist < best_dist:
                best_dist = total_dist
                best_path = cif_path
        except Exception as exc:
            print(f"WARNING: [{pdb_id}] skipping {cif_path.name} in bond selection: {exc}")

    if best_path is None:
        return None
    return best_path, best_dist


def select_best_cif_by_shape_violation(
    pdb_id: str,
    outputs_dir: Path,
    shape_constraints: list[dict],
    ligand_chain: str = "B",
) -> "tuple[Path, float] | None":
    """Return (cif_path, total_violation) for the model that best satisfies the
    shape-hint contact constraints, or None on failure.

    Scans all *.cif files in the boltz raw output prediction directory, reads the
    ligand chain (`ligand_chain`, default 'B') atoms by name, and for each shape
    constraint computes the violation max(0, measured_distance - max_distance).
    The model with the smallest total violation is returned, analogous to
    select_best_cif_by_bond for Stage 1's ring-closing bonds.

    shape_constraints are the dicts produced by compute_shape_constraints:
        {"contact": {"token1": [chain, atom_name], "token2": [chain, atom_name],
                     "max_distance": float, "force": bool}}

    Returns None (with a warning) on any failure.
    """
    import gemmi

    pred_dir = outputs_dir / f"boltz_results_{pdb_id}" / "predictions" / pdb_id
    if not pred_dir.exists():
        print(f"WARNING: [{pdb_id}] pred_dir not found: {pred_dir}")
        return None

    cif_files = sorted(pred_dir.glob("*.cif"))
    if not cif_files:
        print(f"WARNING: [{pdb_id}] no CIF files found in {pred_dir}")
        return None

    # Flatten the constraints into two kinds of spec:
    #   ligand–ligand (ll): both tokens are ligand atoms: (atom1, atom2, max_d).
    #   receptor-anchor (ra): token1 is a receptor residue [chain, seq_id], token2 a
    #       ligand atom: (recep_chain, recep_seq, ligand_atom, max_d).
    # The discriminator is the token chain: a ligand–ligand contact has ligand_chain on
    # both sides.  When only ll specs are present (the baseline --shape-hints path) the
    # ra branch never runs, so the selected model is byte-for-byte identical to before.
    ll_specs: list[tuple[str, str, float]] = []
    ra_specs: list[tuple[str, int, str, float]] = []
    for c in shape_constraints:
        contact = c.get("contact", {})
        t1, t2 = contact.get("token1"), contact.get("token2")
        if not t1 or not t2:
            continue
        max_d = float(contact["max_distance"])
        if t1[0] == ligand_chain and t2[0] == ligand_chain:
            ll_specs.append((t1[1], t2[1], max_d))
        elif t1[0] == ligand_chain:
            ra_specs.append((t2[0], int(t2[1]), t1[1], max_d))
        else:
            ra_specs.append((t1[0], int(t1[1]), t2[1], max_d))
    if not ll_specs and not ra_specs:
        return None

    best_path: "Path | None" = None
    best_violation = float("inf")

    for cif_path in cif_files:
        try:
            doc = gemmi.cif.read(str(cif_path))
            block = doc.sole_block()
            atom_site = block.find(
                "_atom_site.",
                ["label_asym_id", "label_seq_id", "label_atom_id",
                 "Cartn_x", "Cartn_y", "Cartn_z"],
            )
            coords: dict[str, tuple[float, float, float]] = {}
            receptor_ca: dict[tuple[str, int], tuple[float, float, float]] = {}
            for row in atom_site:
                if row[0] == ligand_chain:
                    coords[row[2]] = (float(row[3]), float(row[4]), float(row[5]))
                elif ra_specs and row[2] == "CA":
                    try:
                        seq = int(row[1])
                    except ValueError:
                        continue
                    receptor_ca[(row[0], seq)] = (
                        float(row[3]), float(row[4]), float(row[5]))

            total_violation = 0.0
            for name1, name2, max_d in ll_specs:
                a, b = coords.get(name1), coords.get(name2)
                if a is None or b is None:
                    continue
                d = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5
                if d > max_d:
                    total_violation += d - max_d
            for rchain, rseq, atom_name, max_d in ra_specs:
                a, b = receptor_ca.get((rchain, rseq)), coords.get(atom_name)
                if a is None or b is None:
                    continue
                d = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5
                if d > max_d:
                    total_violation += d - max_d
            if total_violation < best_violation:
                best_violation = total_violation
                best_path = cif_path
        except Exception as exc:
            print(f"WARNING: [{pdb_id}] skipping {cif_path.name} in shape selection: {exc}")

    if best_path is None:
        return None
    return best_path, best_violation


def boltz_to_delta_g(y: float) -> float:
    """Convert Boltz affinity_pred_value (log10 IC50 in μM) to
    binding free energy ΔG in kcal/mol.

    Formula: -(6 - y) * 1.364
    Sign convention: negative = favorable binding (matches experimental ΔG).

    Examples:
      y = -3 (IC50 = 1 nM)   → -12.28 kcal/mol (strong binder)
      y =  0 (IC50 = 1 μM)   → -8.18  kcal/mol (moderate binder)
      y =  2 (IC50 = 100 μM) → -5.46  kcal/mol (weak binder)
    """
    return -(6.0 - y) * 1.364


def _per_chain_mean_plddt(cif_path: Path) -> dict[str, float]:
    """Return {auth_chain_id: mean pLDDT} from a Boltz model CIF.

    Boltz writes the per-atom pLDDT into the CIF B-factor column, so a chain's mean
    B-factor is its mean pLDDT.  Returns {} on any failure (missing file / parse
    error) so callers can treat per-chain pLDDT as best-effort.
    """
    import gemmi
    try:
        st = gemmi.read_structure(str(cif_path))
    except Exception:                                              # noqa: BLE001
        return {}
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for ch in st[0]:
        for res in ch:
            for atom in res:
                sums[ch.name] = sums.get(ch.name, 0.0) + atom.b_iso
                counts[ch.name] = counts.get(ch.name, 0) + 1
    return {c: sums[c] / counts[c] for c in sums if counts[c]}


def read_scores(pdb_id: str, outputs_dir: Path, model: int = 0) -> dict | None:
    """Read Boltz-2 confidence scores from the JSON output file.

    Path: outputs_dir/boltz_results_{pdb_id}/predictions/{pdb_id}/confidence_{pdb_id}_model_{model}.json

    `model` selects which ranked model's confidence to read (default 0 = Boltz's
    top-confidence model, the historical behaviour).  Callers that pick a specific
    model for chemical reasons (e.g. the minimum ring-closing-distance CIF for a
    side-chain-crosslinked cyclic peptide) pass its index so the recorded confidence
    and per-chain pLDDT belong to that same model, not to model_0.

    Prints two formatted lines and returns a dict with the extracted values.
    Returns None (with a warning) when the file does not exist.
    """
    json_path = (
        outputs_dir
        / f"boltz_results_{pdb_id}"
        / "predictions"
        / pdb_id
        / f"confidence_{pdb_id}_model_{model}.json"
    )
    if not json_path.exists():
        print(f"WARNING: [{pdb_id}] confidence JSON not found: {json_path}")
        return None

    with open(json_path) as f:
        data = json.load(f)

    affinity     = data.get("affinity_pred_value")
    binary_prob  = data.get("affinity_probability_binary")
    affinity1    = data.get("affinity_pred_value1")
    binary_prob1 = data.get("affinity_probability_binary1")
    affinity2    = data.get("affinity_pred_value2")
    binary_prob2 = data.get("affinity_probability_binary2")

    affinity_path = (
        outputs_dir
        / f"boltz_results_{pdb_id}"
        / "predictions"
        / pdb_id
        / f"affinity_{pdb_id}.json"
    )
    if affinity_path.exists():
        with open(affinity_path) as f:
            aff = json.load(f)
        affinity     = aff.get("affinity_pred_value", "")
        binary_prob  = aff.get("affinity_probability_binary", "")
        affinity1    = aff.get("affinity_pred_value1", "")
        binary_prob1 = aff.get("affinity_probability_binary1", "")
        affinity2    = aff.get("affinity_pred_value2", "")
        binary_prob2 = aff.get("affinity_probability_binary2", "")
    confidence    = data.get("confidence_score")
    ptm           = data.get("ptm")
    iptm          = data.get("iptm")
    plddt         = data.get("complex_plddt")
    complex_iplddt = data.get("complex_iplddt")

    # Per-chain pTM: chains_ptm is keyed by 0-based YAML chain order, which for the
    # Stage-1 modifications layout is receptor chain(s) first ('R'/'R1'..) then the
    # peptide ('P') last.  Record the first receptor and the (last) peptide entries.
    chains_ptm = data.get("chains_ptm") or {}
    receptor_ptm = ""
    peptide_ptm  = ""
    if isinstance(chains_ptm, dict) and chains_ptm:
        keys = sorted(chains_ptm, key=lambda k: int(k) if str(k).isdigit() else k)
        receptor_ptm = chains_ptm.get(keys[0], "")
        peptide_ptm  = chains_ptm.get(keys[-1], "")

    # Per-chain mean pLDDT from the model CIF B-factors (best-effort).  Receptor is
    # chain 'R' (or 'R1','R2',... averaged); peptide is chain 'P'.
    model_cif = (
        outputs_dir / f"boltz_results_{pdb_id}" / "predictions" / pdb_id
        / f"{pdb_id}_model_{model}.cif"
    )
    per_chain_plddt = _per_chain_mean_plddt(model_cif) if model_cif.exists() else {}
    rec_vals = [v for c, v in per_chain_plddt.items() if c.upper().startswith("R")]
    receptor_plddt = sum(rec_vals) / len(rec_vals) if rec_vals else ""
    peptide_plddt  = per_chain_plddt.get("P", "")

    def _f(v, spec):
        return format(float(v), spec) if v not in (None, "") else "N/A"

    def _dg(v):
        try:
            return boltz_to_delta_g(float(v)) if v not in (None, "") else ""
        except (ValueError, TypeError):
            return ""

    print(f"[{pdb_id}] affinity: {_f(affinity, '>10.3f')}  (binary prob: {_f(binary_prob, '.3f')})")
    print(f"[{pdb_id}] confidence: {_f(confidence, '>8.3f')}  ptm: {_f(ptm, '.3f')}  "
          f"iptm: {_f(iptm, '.3f')}  plddt: {_f(plddt, '.3f')}")

    return {
        "affinity_log10_ic50_uM":           affinity,
        "affinity_delta_g_kcal_mol":        _dg(affinity),
        "affinity_binary_prob":             binary_prob,
        "affinity_log10_ic50_uM_model1":    affinity1,
        "affinity_delta_g_kcal_mol_model1": _dg(affinity1),
        "affinity_binary_prob_model1":      binary_prob1,
        "affinity_log10_ic50_uM_model2":    affinity2,
        "affinity_delta_g_kcal_mol_model2": _dg(affinity2),
        "affinity_binary_prob_model2":      binary_prob2,
        "confidence":      confidence,
        "ptm":             ptm,
        "iptm":            iptm,
        "plddt":           plddt,
        "complex_iplddt":  complex_iplddt,
        "receptor_ptm":    receptor_ptm,
        "peptide_ptm":     peptide_ptm,
        "receptor_plddt":  receptor_plddt,
        "peptide_plddt":   peptide_plddt,
    }


def log(pdb_id: str, status: str, message: str = "") -> None:
    """Print one log line and append it to the plain-text log file.

    Format: YYYY-MM-DD HH:MM:SS | PDB_ID   | STATUS     | message

    The module-level _log_path can be redirected by build_fasta_pipeline.py
    so that both scripts write to separate log files when run together.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{timestamp} | {pdb_id:<8} | {status:<10} | {message}"
    print(line)
    with open(_log_path, "a") as f:
        f.write(line + "\n")


# ─── New functions ────────────────────────────────────────────────────────────

def already_predicted(pdb_id: str, cif_results_dir: Path) -> bool:
    """Return True if CIF files for this PDB ID already exist in cif_results_dir.

    Uses a glob pattern like '1ABC_*.cif' so that any model variant (model_0,
    model_1, …) counts as evidence of a completed prediction.  This is the
    skip-check that makes the script safe to re-run after interruption.
    """
    if not cif_results_dir.exists():
        return False
    return any(cif_results_dir.glob(f"{pdb_id}_*.cif"))


def read_ok_entries(csv_path: Path, limit: int | None = None) -> list[dict]:
    """Read pipeline_results.csv and return rows where status == 'OK'.

    Only 'OK' rows have a validated SMILES string (produced by build_fasta_pipeline.py
    and checked by RDKit).  Rows with status FETCH_ERROR, FASTA_ERROR, or
    INVALID_SMILES are silently skipped; they cannot produce a valid Boltz2 input.

    The optional limit parameter caps the result list at N entries, which is
    useful for quick smoke-tests without running the entire dataset.
    """
    entries = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["status"].strip() == "OK":
                entries.append({
                    "pdb": row["PDB"].strip(),
                    "smiles": row["smiles"].strip(),
                    "binding_affinity": row["binding_affinity"].strip(),
                })
    if limit is not None:
        entries = entries[:limit]
    return entries


def get_receptor_sequence(chains: dict[str, dict]) -> str | None:
    """Return the sequence of the longest chain in the FASTA dictionary.

    For a typical receptor–ligand complex the receptor protein is by far the
    longest chain, so taking the longest is a reliable heuristic.  The peptide
    ligand (which will be provided as a SMILES string instead) is much shorter
    and should not be picked here.

    Returns None only when chains is empty (e.g. the FASTA fetch failed).
    """
    if not chains:
        return None
    longest = max(chains.values(), key=lambda c: len(c["seq"]))
    return longest["seq"]


# ══════════════════════════════════════════════════════════════════════════════
# THE MSA POLICY FOR EVERY FOLDING PATH IN THIS FILE
# ══════════════════════════════════════════════════════════════════════════════
def set_receptor_msa(protein: dict, sequence: str, use_msa_server: bool) -> str:
    """Set `protein["msa"]` for a RECEPTOR chain. Returns a short tag for logging.

    One function so no folding mode can quietly diverge. Three outcomes:

      "cached"  a previously built alignment for this exact sequence is reused:
                the YAML points at it and boltz makes no server call;
      "server"  no cached alignment, so the key is left unset (boltz's "0" =
                auto-generate) and MMseqs2 runs, capped by run_boltz's flags;
      "empty"   single-sequence, only when the caller explicitly opted out.

    Real MSAs are the DEFAULT for folding. A predicted structure conditioned on a
    single sequence is materially worse, and unlike the fixed-pose affinity path,
    where an A/B showed no effect because no structure is predicted at all (see
    MSA_AB_EXPERIMENT.md), here the MSA feeds the very thing being produced.

    The cache is keyed on the exact sequence and re-verified on every hit, so it
    cannot serve another chain's alignment; see msa_cache.
    """
    if not use_msa_server:
        protein["msa"] = "empty"
        return "empty"
    hit = msa_cache.get_cache().lookup(sequence)
    if hit is not None:
        protein["msa"] = str(hit)
        return "cached"
    protein.pop("msa", None)      # absent => boltz auto-generates (msa id 0)
    return "server"


def set_peptide_msa(peptide_inner: dict, receptor_seqs, use_msa_server: bool) -> str:
    """Set `msa` for the PEPTIDE chain. Peptides stay single-sequence.

    Homolog search over a 5-20 residue, frequently non-natural macrocycle returns
    nothing useful, so the peptide is always `msa: empty`, with one forced
    exception: boltz rejects an input where two chains share a sequence but differ
    in MSA setting ("All proteins with the same sequence must share the same
    MSA!"). For homodimer-style entries where the "peptide" repeats a full-length
    natural receptor chain, it must follow the receptor's policy instead.
    """
    seq = peptide_inner.get("sequence", "")
    if use_msa_server and any(seq == r for r in receptor_seqs):
        return set_receptor_msa(peptide_inner, seq, True)
    peptide_inner["msa"] = "empty"
    return "empty"


def create_boltz2_yaml(
    pdb_id: str,
    receptor_seq: str,
    smiles: str,
    output_path: Path,
    use_msa_server: bool = True,
) -> None:
    """Write a Boltz2 YAML input file with protein (receptor) + ligand (SMILES).

    Boltz2 YAML structure for a protein–small-molecule complex:
        version: 1
        sequences:
          - protein:
              id: A          # chain label used internally by Boltz2
              sequence: ...  # amino-acid sequence (one-letter codes)
              msa: empty     # disable MSA search; faster for screening runs
          - ligand:
              id: B
              smiles: ...    # SMILES string for the small molecule

    PyYAML settings:
      default_flow_style=False  → write in block style (human-readable)
      sort_keys=False           → preserve insertion order (version first)
      width=100000              → prevent PyYAML from hard-wrapping long sequences
    """
    receptor_protein: dict = {"id": "A", "sequence": receptor_seq}
    set_receptor_msa(receptor_protein, receptor_seq, use_msa_server)
    doc = {
        "version": 1,
        "sequences": [
            {"protein": receptor_protein},
            {
                "ligand": {
                    "id": "B",
                    "smiles": smiles,
                }
            },
        ],
    }
    with open(output_path, "w") as f:
        yaml.dump(
            doc, f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
            width=100000,
        )


def append_prediction_log(
    log_csv_path: Path,
    pdb_id: str,
    status: str,
    binding_affinity: str,
    cif_files: list[Path],
    error_message: str,
    scores: dict | None = None,
) -> None:
    """Append one row to prediction_log.csv, writing the header if the file is new.

    Multiple CIF file names are joined with ';' so the entire list fits in one CSV
    cell without quoting issues.  An empty string is written when no CIF files were
    produced (i.e., status != 'DONE').

    The write_header guard prevents duplicate headers when the script is re-run.

    When scores is provided (from read_scores()), five extra columns are appended:
    affinity, binary_prob, confidence, iptm, plddt.
    """
    write_header = not log_csv_path.exists()
    with open(log_csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "PDB", "status", "binding_affinity_exp_kcal_mol", "cif_files", "error_message",
                "best_bond_dist_A",
                "affinity_log10_ic50_uM", "affinity_delta_g_kcal_mol", "affinity_binary_prob",
                "affinity_log10_ic50_uM_model1", "affinity_delta_g_kcal_mol_model1", "affinity_binary_prob_model1",
                "affinity_log10_ic50_uM_model2", "affinity_delta_g_kcal_mol_model2", "affinity_binary_prob_model2",
                "confidence", "ptm", "iptm", "plddt", "complex_iplddt",
                "receptor_ptm", "peptide_ptm", "receptor_plddt", "peptide_plddt",
            ])
        # Join multiple CIF filenames with semicolons for a single CSV cell.
        cif_names = ";".join(p.name for p in cif_files) if cif_files else ""
        row = [pdb_id, status, binding_affinity, cif_names, error_message]
        if scores is not None:
            row.extend([
                scores.get("best_bond_dist_A",                 ""),
                scores.get("affinity_log10_ic50_uM",           ""),
                scores.get("affinity_delta_g_kcal_mol",        ""),
                scores.get("affinity_binary_prob",             ""),
                scores.get("affinity_log10_ic50_uM_model1",    ""),
                scores.get("affinity_delta_g_kcal_mol_model1", ""),
                scores.get("affinity_binary_prob_model1",      ""),
                scores.get("affinity_log10_ic50_uM_model2",    ""),
                scores.get("affinity_delta_g_kcal_mol_model2", ""),
                scores.get("affinity_binary_prob_model2",      ""),
                scores.get("confidence",      ""),
                scores.get("ptm",             ""),
                scores.get("iptm",            ""),
                scores.get("plddt",           ""),
                scores.get("complex_iplddt",  ""),
                scores.get("receptor_ptm",    ""),
                scores.get("peptide_ptm",     ""),
                scores.get("receptor_plddt",  ""),
                scores.get("peptide_plddt",   ""),
            ])
        else:
            row.extend([""] * 19)
        writer.writerow(row)


# ─── Modifications-mode functions ─────────────────────────────────────────────

def read_modifications_entries(csv_path: Path, limit: int | None = None) -> list[dict]:
    """Read modifications_results.csv and return rows where status == 'OK'.

    Each returned dict contains:
        pdb:               PDB ID (upper case)
        canonical_seq:     the 'X'-substituted peptide sequence from build pipeline
        modifications:     list of {position, ccd} dicts, parsed back from JSON
        binding_affinity:  experimental binding affinity string

    Only 'OK' rows have a valid canonical_seq and modifications_json; rows with
    FETCH_ERROR, PARSE_ERROR, or VERIFY_ERROR are silently skipped because they
    cannot produce a valid Boltz-2 input file.

    The modifications_json column in the CSV is a compact JSON string written by
    build_fasta_pipeline.py (e.g. '[{"position":3,"ccd":"MLE"}]').  It is parsed
    back into a Python list here so the caller can pass it directly to
    create_boltz2_yaml_modifications().

    Args:
        csv_path: Path to modifications_results.csv.
        limit:    If not None, cap the returned list at this many entries.

    Returns:
        List of dicts, one per OK entry.
    """
    entries: list[dict] = []  # accumulates valid entries to return

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Skip any row that did not complete the pipeline successfully.
            if row["status"].strip() != "OK":
                continue

            # Parse the modifications_json string back into a Python list.
            # This JSON was written by build_fasta_pipeline.py as a compact
            # single-line string, e.g. '[{"position":3,"ccd":"MLE"}]'.
            raw_json = row["modifications_json"].strip()
            try:
                modifications = json.loads(raw_json)  # list of {position, ccd} dicts
            except json.JSONDecodeError as exc:
                # Malformed JSON means this row is corrupted; skip it and warn.
                # This should not happen in practice because json.dumps() wrote it,
                # but guard defensively against manual edits or file corruption.
                print(
                    f"WARNING: skipping {row['PDB']}: "
                    f"could not parse modifications_json: {exc}"
                )
                continue

            entries.append({
                "pdb":              row["PDB"].strip(),
                "canonical_seq":    row["canonical_seq"].strip(),
                "modifications":    modifications,            # already a Python list
                "binding_affinity": row["binding_affinity"].strip(),
            })

    # Apply the optional entry limit before returning.
    if limit is not None:
        entries = entries[:limit]
    return entries


def create_boltz2_yaml_modifications(
    pdb_id: str,
    receptor_seq: str,
    canonical_seq: str,
    modifications: list[dict],
    output_path: Path,
    use_msa_server: bool = True,
) -> None:
    """Write a Boltz-2 YAML input for a protein–cyclic-peptide complex using the
    modifications field instead of a SMILES ligand.

    The generated YAML has two chains:

      Chain R: receptor protein (longest FASTA chain from RCSB).
      Chain P: cyclic peptide (protein entity with cyclic: true and a
                modifications list that replaces each 'X' placeholder with
                the correct non-canonical amino acid CCD code).

    Expected output YAML:
        version: 1
        sequences:
          - protein:
              id: R
              sequence: MKTAY...
              msa: empty
          - protein:
              id: P
              sequence: ACXGLXFA
              cyclic: true
              msa: empty
              modifications:
                - position: 3
                  ccd: MLE
                - position: 6
                  ccd: DAL

    Design decisions:
      msa: empty on both chains
          The receptor sequence is already known in full from the FASTA so MSA
          search for homologs adds no useful information for a single structure
          prediction.  The peptide is short, cyclic, and contains NCAAs that MSA
          tools would not find homologs for; running MSA would waste time and
          return empty results.

      cyclic: true on the protein entity (chain P), not on a ligand entity
          Boltz-2 only supports the cyclic flag on polymer (protein/nucleic acid)
          chains.  The peptide must therefore be a protein entity even though it
          acts as a ligand in the biological sense.

      Chain IDs R and P (Receptor / Peptide)
          Chosen to avoid collision with the A/B chain IDs used in smiles mode,
          so CIF files from both modes can be easily distinguished when compared.

      Modifications positions are 1-based integers
          Boltz-2 counts residue positions from 1, not 0.  The positions were
          stored as 1-based integers by parse_seq_to_modifications() in
          build_fasta_pipeline.py, so no conversion is needed here.

      No properties/affinity block
          Boltz-2's affinity prediction only supports ligand entities.  Because
          the cyclic peptide must be declared as a protein entity (to allow
          cyclic: true and modifications), including a properties: affinity block
          raises a ValueError and causes the prediction to be skipped entirely.

    Args:
        pdb_id:        PDB identifier (used for logging only; not written to YAML).
        receptor_seq:  Amino-acid sequence of the receptor (longest FASTA chain).
        canonical_seq: Peptide sequence with NCAAs replaced by 'X' (from build pipeline).
        modifications: List of {position: int, ccd: str} dicts, positions 1-based.
        output_path:   Where to write the YAML file.
    """
    # Build the receptor chain dict.
    # msa: empty disables MSA search, faster for screening, appropriate here
    # because we already have the full receptor sequence from the FASTA.
    _receptor_inner: dict = {
        "id": "R",                  # R = Receptor; consistent label for all modifications-mode jobs
        "sequence": receptor_seq,
    }
    set_receptor_msa(_receptor_inner, receptor_seq, use_msa_server)
    receptor_chain: dict = {"protein": _receptor_inner}

    # Build the peptide chain dict.
    # cyclic: true tells Boltz-2 to form a head-to-tail peptide bond between the
    # first and last residues, modelling the cyclic backbone.  This flag is only
    # valid on protein entities (not ligand entities), which is why the peptide
    # is declared as a protein chain rather than a SMILES ligand.
    # modifications: each entry maps one 'X' placeholder to a real NCAA via its
    # CCD code; positions are 1-based as required by Boltz-2.
    _peptide_inner: dict = {
        "id": "P",                  # P = Peptide; distinct from R to avoid chain label confusion
        "sequence": canonical_seq,
        "cyclic": True,             # head-to-tail cyclisation bond; only valid on polymer chains
    }
    set_peptide_msa(_peptide_inner, [receptor_seq], use_msa_server)
    _peptide_inner["modifications"] = modifications   # {position, ccd}, 1-based
    peptide_chain: dict = {"protein": _peptide_inner}

    # Assemble the complete YAML document dict.
    doc: dict = {
        "version": 1,
        "sequences": [receptor_chain, peptide_chain],
    }

    # Write to disk with PyYAML.
    # default_flow_style=False → human-readable block style (not compact inline)
    # sort_keys=False          → preserve insertion order (version: 1 comes first)
    # allow_unicode=True       → pass any unicode in sequences through unchanged
    # width=100000             → prevent PyYAML from hard-wrapping long sequences
    with open(output_path, "w") as f:
        yaml.dump(
            doc, f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
            width=100000,
        )


# ─── Affinity pipeline shared filter ─────────────────────────────────────────

def get_valid_smiles_pdbs(csv_path: Path) -> set[str]:
    """Return the set of PDB IDs that have status == 'OK' in affinity_smiles_results.csv.

    This is the master filter: both affinity stages must run on exactly the same
    148 entries so that Stage 1 CIFs can be matched 1-to-1 with Stage 2 inputs.
    """
    valid: set[str] = set()
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row["status"].strip() == "OK":
                valid.add(row["PDB"].strip())
    return valid


# ─── Flow-list helper for inline YAML atom specifiers ────────────────────────

class _FlowList(list):
    """list subclass rendered by PyYAML in inline (flow) style.

    Needed for Boltz-2 constraint atom specifiers, which must appear as
        atom1: [P, 3, SG]
    rather than the multiline block style that default_flow_style=False produces.
    """

yaml.add_representer(
    _FlowList,
    lambda dumper, data: dumper.represent_sequence(
        "tag:yaml.org,2002:seq", data, flow_style=True
    ),
)


# ─── Multi-chain receptor support (interface entries) ────────────────────────

def _parse_receptor_chains(raw: "str | None") -> "list[str] | None":
    """Parse a receptor_chains_json cell into a list of >=2 receptor sequences.

    Returns None for empty/missing values or a single-element list, so the
    existing single-receptor behaviour is preserved exactly (zero regression).
    Only interface (INTERFACE_HOMO) entries carry two or more chains.
    """
    if not raw:
        return None
    raw = raw.strip()
    if not raw:
        return None
    try:
        chains = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if isinstance(chains, list) and len(chains) >= 2:
        return [str(s) for s in chains]
    return None


def load_interface_receptor_chains(
    csv_path: Path = INTERFACE_RESULTS_CSV_PATH,
) -> "dict[str, list[str]]":
    """Return {PDB_UPPER: [seq, ...]} for interface (MULTI_CHAIN) entries.

    detect_interface.py is the source of truth for which receptor chains Boltz
    needs to see the full binding pocket.  This map is consulted as a fallback
    when the affinity input CSV predates the receptor_chains_json column, so
    multi-chain support works without regenerating the CSVs.  Single-chain and
    out-of-scope entries are omitted, so a missing key means single-chain.
    """
    mapping: "dict[str, list[str]]" = {}
    if not csv_path.exists():
        return mapping
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("boltz_action", "").strip() != "MULTI_CHAIN":
                continue
            chains = _parse_receptor_chains(row.get("receptor_sequences_json"))
            if chains:
                mapping[row["pdb_id"].strip().upper()] = chains
    return mapping


def load_interface_skip_pdbs(
    csv_path: Path = INTERFACE_RESULTS_CSV_PATH,
) -> "set[str]":
    """Return {PDB_UPPER} for entries detect_interface.py marked OUT OF SCOPE.

    detect_interface.py writes boltz_action == "SKIP" for any entry whose binding
    site the single-/multi-chain receptor pipeline cannot faithfully reproduce:
      * HETEROCOMPLEX: the peptide bridges two *different* proteins, so a receptor
        model built from one protein (or a homo-oligomer) is missing part of the
        real pocket;
      * ERROR: e.g. the "peptide" is a non-polymer ligand, not a polymer chain.
    Running the affinity head on these produces a ΔG against an incomplete binding
    site, a number that looks valid but is meaningless.  This set is the guard that
    keeps such entries from ever reaching the scorer (and from being re-introduced
    by a re-compile of the results CSV).

    INTERFACE_HOMO is NOT included here: its action is "MULTI_CHAIN", and it is
    handled by load_interface_receptor_chains(), which gives Boltz every chain of
    the pocket.  An absent or empty CSV yields an empty set, preserving the original
    "score everything that is cyclization-feasible" behaviour for runs that never
    ran interface detection.
    """
    skip: "set[str]" = set()
    if not csv_path.exists():
        return skip
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("boltz_action", "").strip() == "SKIP":
                pdb = row.get("pdb_id", "").strip().upper()
                if pdb:
                    skip.add(pdb)
    return skip


# ─── Affinity-modifications-mode functions ────────────────────────────────────

def read_affinity_modifications_entries(
    csv_path: Path, limit: int | None = None, offset: int = 0
) -> list[dict]:
    """Read affinity_modifications_results.csv and return OK rows as dicts.

    Each returned dict contains:
        pdb:                PDB ID
        canonical_seq:      peptide sequence with X for NCAAs
        modifications:      list of {position, ccd} dicts (1-based positions)
        binding_affinity:   experimental value
        bond_type:          from p2smi_label column (HT/SS/SCSC/SCNT/SCCT)
        bond_constraints:   list of {atom1_res, atom1_name, atom2_res, atom2_name}

    Filtered to only entries present in get_valid_smiles_pdbs() so both
    pipeline stages operate on exactly the same set of structures.
    """
    valid_pdbs = get_valid_smiles_pdbs(AFFINITY_SMILES_CSV_PATH)
    interface_map = load_interface_receptor_chains()
    skip_pdbs = load_interface_skip_pdbs()
    entries: list[dict] = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["status"].strip() != "OK":
                continue
            if row["PDB"].strip() not in valid_pdbs:
                continue
            # Out-of-scope per detect_interface.py (HETEROCOMPLEX / ERROR): never
            # send these to the affinity head (see load_interface_skip_pdbs).
            if row["PDB"].strip().upper() in skip_pdbs:
                print(f"  SKIP {row['PDB'].strip()}: out of scope per detect_interface "
                      f"(boltz_action=SKIP); not scored")
                continue
            raw_mods = row["modifications_json"].strip()
            try:
                modifications = json.loads(raw_mods)
            except json.JSONDecodeError as exc:
                print(
                    f"WARNING: skipping {row['PDB']}: "
                    f"could not parse modifications_json: {exc}"
                )
                continue
            raw_constraints = row["bond_constraints_json"].strip()
            try:
                bond_constraints = json.loads(raw_constraints) if raw_constraints else []
            except json.JSONDecodeError as exc:
                print(
                    f"WARNING: skipping {row['PDB']}: "
                    f"could not parse bond_constraints_json: {exc}"
                )
                continue
            # Multi-chain receptor for interface entries: prefer the
            # receptor_chains_json column; fall back to detect_interface results
            # when the CSV predates that column.  None => single-chain.
            receptor_chains = (
                _parse_receptor_chains(row.get("receptor_chains_json"))
                or interface_map.get(row["PDB"].strip().upper())
            )
            entries.append({
                "pdb":              row["PDB"].strip(),
                "canonical_seq":    row["canonical_seq"].strip(),
                "modifications":    modifications,
                "binding_affinity": row["binding_affinity"].strip(),
                "bond_type":        row["p2smi_label"].strip(),
                "bond_constraints": bond_constraints,
                "receptor_chains":  receptor_chains,
            })
    entries = entries[offset:]
    if limit is not None:
        entries = entries[:limit]
    return entries


def create_boltz2_yaml_affinity_modifications(
    pdb_id: str,
    receptor_seq: str,
    canonical_seq: str,
    modifications: list[dict],
    bond_type: str,
    bond_constraints: list[dict],
    output_path: Path,
    use_msa_server: bool = True,
    receptor_chains: "list[str] | None" = None,
) -> None:
    """Write a Boltz-2 YAML for a receptor–cyclic-peptide complex (affinity mode).

    Cyclic flag logic (derived solely from bond_type):
      HT                → cyclic: true on the peptide chain, no constraints block
      SS/SCSC/SCNT/SCCT → cyclic omitted entirely, constraints block added

    bond_constraints dicts have keys atom1_res, atom1_name, atom2_res, atom2_name.
    Chain ID 'P' is always used for the peptide in the constraints block,
    regardless of what is stored in the JSON.

    If bond_constraints is empty for a non-HT bond type, the constraints block is
    skipped and a warning is printed.

    Receptor chains:
      receptor_chains is None or length 1 → a single receptor chain with id 'R'
        (built from receptor_seq), the original, unchanged behaviour.
      receptor_chains has length >= 2 (interface entries) → one protein chain per
        sequence with ids 'R1', 'R2', ... so Boltz sees the full binding pocket.
      The peptide chain id stays 'P' and the constraints block is unchanged.
    """
    # Determine receptor chain (id, sequence) pairs.
    if receptor_chains and len(receptor_chains) >= 2:
        receptor_specs = [(f"R{i}", seq) for i, seq in enumerate(receptor_chains, 1)]
    else:
        receptor_specs = [("R", receptor_seq)]

    receptor_chain_list: list[dict] = []
    for cid, seq in receptor_specs:
        protein: dict = {"id": cid, "sequence": seq}
        set_receptor_msa(protein, seq, use_msa_server)
        receptor_chain_list.append({"protein": protein})

    # Build peptide inner dict with deliberate key order:
    # id → sequence → cyclic (HT only) → msa → modifications
    peptide_inner: dict = {"id": "P", "sequence": canonical_seq}
    if bond_type == "HT":
        peptide_inner["cyclic"] = True
    # Peptides stay single-sequence; the homodimer exception is handled inside.
    set_peptide_msa(peptide_inner, [seq for _, seq in receptor_specs], use_msa_server)
    peptide_inner["modifications"] = modifications

    peptide_chain: dict = {"protein": peptide_inner}

    doc: dict = {
        "version": 1,
        "sequences": [*receptor_chain_list, peptide_chain],
    }

    # "LINEAR" (PPIKB linear peptides) and HT need no constraints block: HT is
    # handled by cyclic:true above; LINEAR is a plain non-cyclic chain.  Only the
    # SS/SCSC/SCNT/SCCT ring bond types add a constraints block.
    if bond_type not in ("HT", "LINEAR", "", "NONE"):
        if not bond_constraints:
            print(
                f"WARNING: [{pdb_id}] bond_type={bond_type!r} but bond_constraints "
                f"is empty; skipping constraints block"
            )
        else:
            constraints: list[dict] = []
            for bc in bond_constraints:
                p1 = bc["atom1_res"]
                a1 = bc["atom1_name"]
                p2 = bc["atom2_res"]
                a2 = bc["atom2_name"]
                constraints.append({
                    "bond": {
                        "atom1": _FlowList(["P", p1, a1]),
                        "atom2": _FlowList(["P", p2, a2]),
                    }
                })
                if bond_type in ("SCSC", "SCNT", "SCCT"):
                    constraints.append({
                        "contact": {
                            "token1": _FlowList(["P", p1]),
                            "token2": _FlowList(["P", p2]),
                            "max_distance": 2.0,
                            "force": True,
                        }
                    })
            doc["constraints"] = constraints

    with open(output_path, "w") as f:
        yaml.dump(
            doc, f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
            width=100000,
        )


# ─── Affinity-smiles-mode functions ──────────────────────────────────────────

def read_affinity_smiles_entries(
    csv_path: Path, limit: int | None = None, offset: int = 0
) -> list[dict]:
    """Read affinity_smiles_results.csv and return OK rows as dicts.

    Each returned dict contains:
        pdb:               PDB ID
        smiles:            SMILES string for the ligand
        binding_affinity:  experimental binding affinity string

    Filtered to only entries in get_valid_smiles_pdbs() for consistency
    with read_affinity_modifications_entries().
    """
    valid_pdbs = get_valid_smiles_pdbs(csv_path)
    interface_map = load_interface_receptor_chains()
    skip_pdbs = load_interface_skip_pdbs()
    entries: list[dict] = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["status"].strip() != "OK":
                continue
            if row["PDB"].strip() not in valid_pdbs:
                continue
            # Out-of-scope per detect_interface.py (HETEROCOMPLEX / ERROR): the
            # affinity head must NOT run on a receptor model that omits part of the
            # real binding site.  Skip loudly so the exclusion is visible in the run
            # log rather than silently producing a meaningless ΔG.
            if row["PDB"].strip().upper() in skip_pdbs:
                print(f"  SKIP {row['PDB'].strip()}: out of scope per detect_interface "
                      f"(boltz_action=SKIP); not scored")
                continue
            receptor_chains = (
                _parse_receptor_chains(row.get("receptor_chains_json"))
                or interface_map.get(row["PDB"].strip().upper())
            )
            entries.append({
                "pdb":              row["PDB"].strip(),
                "smiles":           row["smiles"].strip(),
                "binding_affinity": row["binding_affinity"].strip(),
                "receptor_chains":  receptor_chains,
            })
    entries = entries[offset:]
    if limit is not None:
        entries = entries[:limit]
    return entries


def extract_pocket_residues(
    cif_path: Path,
    receptor_chain: "str | list[str]" = "A",
    ligand_chain: str = "B",
    distance_threshold: float = 6.0,
) -> "list[int] | list[tuple[str, int]]":
    """Return the 1-based receptor residue indices that line the ligand pocket.

    Parses the mmCIF _atom_site table for _atom_site.label_asym_id,
    _atom_site.label_seq_id, _atom_site.type_symbol, and coordinates.
    Heavy atoms only (type_symbol != 'H').  A receptor residue is included when
    any of its atoms is within distance_threshold Angstroms of any ligand atom.
    Boltz-2 CIF output uses 1-based label_seq_id matching the input YAML, so
    indices are used directly.

    receptor_chain may be:
      a single chain id (str) → returns a sorted list[int] of residue indices
        from that chain (the original single-chain behaviour, unchanged).
      a list of chain ids     → for a multi-chain (interface) Stage 1 CIF,
        collects pocket residues from every receptor chain and returns a sorted
        list of (chain_id, residue_index) tuples so each residue keeps the chain
        it came from.
    """
    import gemmi

    multi = not isinstance(receptor_chain, str)
    receptor_ids = set(receptor_chain) if multi else {receptor_chain}

    doc = gemmi.cif.read(str(cif_path))
    block = doc.sole_block()
    atom_site = block.find(
        "_atom_site.",
        ["label_asym_id", "label_seq_id", "type_symbol",
         "Cartn_x", "Cartn_y", "Cartn_z"],
    )

    # (chain_id, seq_id) -> list of receptor atom coordinates
    receptor_atoms: dict[tuple[str, int], list[tuple[float, float, float]]] = {}
    ligand_coords: list[tuple[float, float, float]] = []

    for row in atom_site:
        asym_id     = row[0]
        seq_id_str  = row[1]
        type_symbol = row[2]
        if type_symbol == "H":
            continue
        try:
            x, y, z = float(row[3]), float(row[4]), float(row[5])
        except ValueError:
            continue
        if asym_id == ligand_chain:
            ligand_coords.append((x, y, z))
        elif asym_id in receptor_ids:
            try:
                seq_id = int(seq_id_str)
            except ValueError:
                continue
            receptor_atoms.setdefault((asym_id, seq_id), []).append((x, y, z))

    if not ligand_coords:
        return []

    threshold_sq = distance_threshold ** 2
    pocket: set[tuple[str, int]] = set()

    for key, rec_coords in receptor_atoms.items():
        for rx, ry, rz in rec_coords:
            hit = False
            for lx, ly, lz in ligand_coords:
                dx, dy, dz = rx - lx, ry - ly, rz - lz
                if dx * dx + dy * dy + dz * dz <= threshold_sq:
                    pocket.add(key)
                    hit = True
                    break
            if hit:
                break

    if multi:
        return sorted(pocket)
    # Single-chain: preserve the original list[int] return type.
    return sorted(seq_id for _chain, seq_id in pocket)


def get_peptide_ca_coords(
    cif_path: Path,
    chain: str = "P",
) -> "list[tuple[float, float, float]]":
    """Return the peptide Cα coordinates from a Stage 1 CIF, in residue order.

    Parses the mmCIF _atom_site table (same gemmi approach as
    extract_pocket_residues) for the peptide chain `chain` (Stage 1 names the
    peptide protein chain 'P'), keeps only atoms named 'CA', and returns their
    (x, y, z) sorted by label_seq_id.  The Stage 1 protein chain numbering is
    1-based and matches the residue order of the SMILES built from the same
    residue list, so index k of the returned list corresponds to residue k+1.
    """
    import gemmi

    doc = gemmi.cif.read(str(cif_path))
    block = doc.sole_block()
    atom_site = block.find(
        "_atom_site.",
        ["label_asym_id", "label_seq_id", "label_atom_id",
         "Cartn_x", "Cartn_y", "Cartn_z"],
    )

    by_seq: dict[int, tuple[float, float, float]] = {}
    for row in atom_site:
        if row[0] != chain or row[2] != "CA":
            continue
        try:
            seq_id = int(row[1])
            x, y, z = float(row[3]), float(row[4]), float(row[5])
        except ValueError:
            continue
        by_seq[seq_id] = (x, y, z)

    return [by_seq[k] for k in sorted(by_seq)]


def get_receptor_ca_coords(
    cif_path: Path,
    chains: "str | list[str]" = "R",
) -> "dict[tuple[str, int], tuple[float, float, float]]":
    """Return receptor Cα coordinates from a Stage 1 CIF, keyed by (chain, seq_id).

    Same gemmi approach as get_peptide_ca_coords/extract_pocket_residues, but for
    the receptor chain(s) ('R' single, or ['R1','R2',...] for interface entries),
    keeping only 'CA' atoms.  Keys use the 1-based label_seq_id, matching the
    residue indices Boltz expects in polymer constraint tokens.
    """
    import gemmi

    chain_ids = {chains} if isinstance(chains, str) else set(chains)

    doc = gemmi.cif.read(str(cif_path))
    block = doc.sole_block()
    atom_site = block.find(
        "_atom_site.",
        ["label_asym_id", "label_seq_id", "label_atom_id",
         "Cartn_x", "Cartn_y", "Cartn_z"],
    )

    out: dict[tuple[str, int], tuple[float, float, float]] = {}
    for row in atom_site:
        if row[0] not in chain_ids or row[2] != "CA":
            continue
        try:
            seq_id = int(row[1])
            x, y, z = float(row[3]), float(row[4]), float(row[5])
        except ValueError:
            continue
        out[(row[0], seq_id)] = (x, y, z)

    return out


def _ligand_ca_atom_names(smiles: str) -> "list[str] | None":
    """Return the Boltz atom names of the ligand's Cα-equivalent atoms, in residue order.

    Boltz references a SMILES ligand atom in a constraint by the name *it* assigns.
    Because Stage 2 requests affinity, Boltz first runs ``standardize(smiles)``
    (which reorders atoms via MolToSmiles), then ``AddHs`` and names each atom
    ``ELEMENT + (CanonicalRankAtoms + 1)``.  We reproduce that exactly by importing
    Boltz's own ``standardize`` and replaying the same RDKit calls, then map our
    residue-ordered Cα atoms (from find_ca_indices on the raw pipeline SMILES, which
    smiles_gen builds residue-by-residue so sorted-by-index == residue order) onto
    the standardized molecule with a substructure match.

    Returns the list of atom names (index k == residue k+1) or None if the names
    cannot be derived safely (caller logs and skips).  Shared by both
    compute_shape_constraints and compute_receptor_contacts.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from calculate_rmsd import find_ca_indices
        from boltz.data.parse.schema import standardize
    except Exception as exc:  # pragma: no cover - import environment issue
        log("shape", "WARNING", f"ligand atom naming unavailable (import failed: {exc})")
        return None

    raw_mol, ca_raw = find_ca_indices(smiles)
    if raw_mol is None or not ca_raw:
        log("shape", "WARNING", "ligand atom naming failed: could not find Cα atoms in SMILES")
        return None

    try:
        std_smiles = standardize(smiles)
        std_mol = Chem.MolFromSmiles(std_smiles)
        if std_mol is None:
            raise ValueError("standardized SMILES did not parse")
        # Map raw heavy atoms -> standardized heavy atoms.  Same molecule, so the
        # match is 1:1; chirality is ignored because standardize may re-perceive it.
        match = std_mol.GetSubstructMatch(raw_mol, useChirality=False)
        if not match or len(match) != raw_mol.GetNumAtoms():
            log("shape", "WARNING",
                "ligand atom naming failed: raw→standardized atom map failed "
                f"(matched {len(match)}/{raw_mol.GetNumAtoms()})")
            return None
        # Boltz names: element + (CanonicalRankAtoms+1) on the H-added molecule.
        # AddHs appends H atoms, so heavy-atom indices are preserved.
        std_mol_h = AllChem.AddHs(std_mol)
        ranks = list(AllChem.CanonicalRankAtoms(std_mol_h))
        names: dict[int, str] = {}
        for atom in std_mol_h.GetAtoms():
            idx = atom.GetIdx()
            names[idx] = atom.GetSymbol().upper() + str(ranks[idx] + 1)
    except Exception as exc:
        log("shape", "WARNING", f"ligand atom naming failed: {exc}")
        return None

    return [names[match[i]] for i in ca_raw]


def compute_shape_constraints(
    stage1_cif: Path,
    smiles: str,
    ligand_chain: str = "B",
    tolerance: float = SHAPE_HINT_TOLERANCE,
    max_pairs: "int | None" = None,
) -> list[dict]:
    """Build Stage 2 contact constraints that hint the peptide conformation.

    The Stage 1 CIF already holds a good prediction of the peptide backbone (as a
    protein chain).  This function turns that shape into atom–atom contact
    constraints between the Cα-equivalent atoms of the Stage 2 SMILES ligand, so
    Boltz docks a peptide that is already roughly folded instead of one folded from
    scratch.  Returns a list of ``{"contact": {...}}`` dicts ready to extend the
    Stage 2 ``constraints`` block; returns ``[]`` (logging the reason) whenever the
    shape cannot be derived safely, so the caller always gets a valid pipeline.

    Atom naming is the linchpin: Boltz references a SMILES ligand atom in a
    constraint by the name *it* assigns.  Because Stage 2 requests affinity, Boltz
    first runs ``standardize(smiles)`` (which reorders atoms via MolToSmiles), then
    ``AddHs`` and names each atom ``ELEMENT + (CanonicalRankAtoms + 1)``.  We
    reproduce that exactly by importing Boltz's own ``standardize`` and replaying
    the same RDKit calls, then map our residue-ordered Cα atoms (from
    find_ca_indices on the raw pipeline SMILES) onto the standardized molecule with
    a substructure match.
    """
    # Cα atom names in residue order (reproduces Boltz's exact ligand naming).
    ca_names = _ligand_ca_atom_names(smiles)
    if not ca_names:
        log("shape", "WARNING", "shape hints skipped: could not derive ligand Cα atom names")
        return []

    # Stage 1 Cα coordinates in residue order.
    try:
        ca_coords = get_peptide_ca_coords(stage1_cif, chain="P")
    except Exception as exc:
        log("shape", "WARNING", f"shape hints skipped: CIF Cα read failed ({exc})")
        return []

    n = len(ca_names)
    if len(ca_coords) != n:
        log("shape", "WARNING",
            f"shape hints skipped: {n} SMILES Cα vs {len(ca_coords)} CIF Cα (mismatch)")
        return []

    # Too few non-adjacent pairs to define a shape -> skip gracefully.
    if n < 5:
        log("shape", "INFO",
            f"shape hints skipped: only {n} Cα (need ≥5 for useful constraints)")
        return []

    def dist(a: int, b: int) -> float:
        ax, ay, az = ca_coords[a]
        bx, by, bz = ca_coords[b]
        return ((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2) ** 0.5

    # Sanity-check the ordering: consecutive Cα in a peptide backbone are ~3.8 Å
    # apart.  A gross deviation means the residue ordering is wrong; warn (but still
    # proceed; the constraints are upper bounds and degrade gracefully).
    consec = [dist(i, (i + 1) % n) for i in range(n)]
    if consec and (max(consec) > 6.0 or min(consec) < 2.5):
        log("shape", "WARNING",
            f"shape hint ordering looks off (consecutive Cα {min(consec):.1f}–"
            f"{max(consec):.1f} Å); proceeding anyway")

    # Pair selection: skip adjacent (i,i+1), since those are fixed by ligand bonds and
    # uninformative.  Use only the short separations {2,3}: they define local backbone
    # geometry at distances (~6–10 Å) tight enough to actually constrain the fold.
    # Cross-ring "diameter" pairs (~12–17 Å) are too loose to constrain anything, and
    # any pair whose max_distance still exceeds SHAPE_HINT_MAX_DISTANCE is dropped.
    separations = {2, 3}
    seen: set[tuple[int, int]] = set()
    constraints: list[dict] = []
    dropped = 0
    clamped = 0
    for sep in sorted(separations):
        if sep < 2 or sep > n // 2:
            continue
        for i in range(n):
            j = (i + sep) % n
            pair = (min(i, j), max(i, j))
            if pair[0] == pair[1] or pair in seen:
                continue
            seen.add(pair)
            max_d = round(dist(pair[0], pair[1]) + tolerance, 2)
            # Drop pairs that are too loose to constrain the fold.  The project-specific
            # SHAPE_HINT_MAX_DISTANCE (10 Å) is stricter than the hard 20 Å Boltz ceiling,
            # so it is the binding limit here; CONTACT_MAX_DISTANCE is kept as a guard.
            if max_d > SHAPE_HINT_MAX_DISTANCE or max_d > CONTACT_MAX_DISTANCE:
                dropped += 1
                continue
            # Respect the 4 Å Boltz floor: clamp up rather than drop so the pair still
            # contributes a (tight) upper bound.  With realistic Cα separations this is a
            # no-op, so the tolerance=SHAPE_HINT_TOLERANCE baseline stays byte-identical.
            if max_d < CONTACT_MIN_DISTANCE:
                max_d = CONTACT_MIN_DISTANCE
                clamped += 1
            constraints.append({
                "contact": {
                    "token1": _FlowList([ligand_chain, ca_names[pair[0]]]),
                    "token2": _FlowList([ligand_chain, ca_names[pair[1]]]),
                    "max_distance": max_d,
                    "force": True,
                }
            })

    # LEVER 2: cap the number of pure ligand–ligand pairs.  When max_pairs is None
    # (the default / flag-off path) the list is returned untouched in its original
    # order, so the baseline is unchanged.  When a cap is given we keep the tightest
    # (smallest max_distance) pairs, the most informative local-geometry hints.
    truncated = 0
    if max_pairs is not None and len(constraints) > max_pairs:
        constraints.sort(key=lambda c: c["contact"]["max_distance"])
        truncated = len(constraints) - max_pairs
        constraints = constraints[:max_pairs]

    log("shape", "INFO",
        f"shape hints: {len(constraints)} contact constraints from {n} Cα "
        f"({stage1_cif.name}; tol={tolerance} Å; {dropped} dropped >"
        f"{SHAPE_HINT_MAX_DISTANCE} Å; {clamped} clamped to {CONTACT_MIN_DISTANCE} Å"
        f"; {truncated} trimmed by max_pairs={max_pairs})")
    return constraints


# Receptor-contact tuning constants (see compute_receptor_contacts).
RECEPTOR_CONTACT_THRESHOLD = 5.5   # Å: receptor Cα within this of a peptide Cα is a contact
RECEPTOR_CONTACT_TOLERANCE = 1.0   # Å: slack added to the measured distance
RECEPTOR_CONTACT_MAX       = 20    # keep at most this many (shortest) contacts


def compute_receptor_contacts(
    stage1_cif: Path,
    smiles: str,
    stage1_receptor_chains: "str | list[str]" = "R",
    ligand_chain: str = "B",
    threshold: float = RECEPTOR_CONTACT_THRESHOLD,
    tolerance: float = RECEPTOR_CONTACT_TOLERANCE,
    max_contacts: int = RECEPTOR_CONTACT_MAX,
) -> list[dict]:
    """Build Stage 2 contact constraints between receptor residues and ligand atoms.

    From the Stage 1 CIF, for each peptide Cα-equivalent atom, finds the receptor
    Cα atoms within `threshold` Å and emits a contact constraint between that
    receptor residue and the corresponding Stage 2 ligand atom, with
    ``max_distance = measured + tolerance`` and ``force: true``.  This anchors the
    peptide into the Stage 1 binding pose at the residue level (complementary to the
    pocket hint, which only says which receptor residues line the pocket).

    Receptor chains in the Stage 1 CIF are 'R' (single) or 'R1','R2',... (interface);
    they map onto the Stage 2 receptor chains 'A' / 'A1','A2',... (token1).  The
    ligand token (token2) uses the Boltz atom name from _ligand_ca_atom_names.
    Receptor residue indices are 1-based label_seq_id (the same convention the pocket
    block uses).  At most `max_contacts` are kept: the shortest (most specific).

    Returns a list of ``{"contact": {...}}`` dicts, or ``[]`` (logging why) on any
    failure, so the caller always gets a valid pipeline.
    """
    ca_names = _ligand_ca_atom_names(smiles)
    if not ca_names:
        log("shape", "WARNING",
            "receptor contacts skipped: could not derive ligand Cα atom names")
        return []

    try:
        peptide_ca = get_peptide_ca_coords(stage1_cif, chain="P")
        receptor_ca = get_receptor_ca_coords(stage1_cif, stage1_receptor_chains)
    except Exception as exc:
        log("shape", "WARNING", f"receptor contacts skipped: CIF Cα read failed ({exc})")
        return []

    n = len(ca_names)
    if len(peptide_ca) != n:
        log("shape", "WARNING",
            f"receptor contacts skipped: {n} SMILES Cα vs {len(peptide_ca)} CIF Cα")
        return []
    if not receptor_ca:
        log("shape", "WARNING", "receptor contacts skipped: no receptor Cα found in CIF")
        return []

    thr_sq = threshold ** 2
    # Candidate contacts: (distance, stage2_chain, receptor_res_idx, ligand_atom_name)
    candidates: list[tuple[float, str, int, str]] = []
    for k, (px, py, pz) in enumerate(peptide_ca):
        atom_name = ca_names[k]
        for (rchain, rseq), (rx, ry, rz) in receptor_ca.items():
            dx, dy, dz = rx - px, ry - py, rz - pz
            d_sq = dx * dx + dy * dy + dz * dz
            if d_sq > thr_sq:
                continue
            # Stage 1 'R{i}' -> Stage 2 'A{i}'  (and bare 'R' -> 'A').
            stage2_chain = "A" + rchain[1:]
            candidates.append((d_sq ** 0.5, stage2_chain, rseq, atom_name))

    # Keep the shortest (most specific) contacts up to the cap.
    candidates.sort(key=lambda c: c[0])
    kept = candidates[:max_contacts]

    constraints: list[dict] = []
    dropped = 0
    clamped = 0
    for d, stage2_chain, rseq, atom_name in kept:
        max_d = round(d + tolerance, 2)
        # Respect the hard 4–20 Å Boltz contact bounds: drop above the ceiling, clamp up
        # to the floor.  With a receptor-contact threshold of 5.5 Å both are no-ops on
        # real data, so the --receptor-contacts baseline stays byte-identical.
        if max_d > CONTACT_MAX_DISTANCE:
            dropped += 1
            continue
        if max_d < CONTACT_MIN_DISTANCE:
            max_d = CONTACT_MIN_DISTANCE
            clamped += 1
        constraints.append({
            "contact": {
                "token1": _FlowList([stage2_chain, rseq]),
                "token2": _FlowList([ligand_chain, atom_name]),
                "max_distance": max_d,
                "force": True,
            }
        })

    log("shape", "INFO",
        f"receptor contacts: {len(constraints)} kept of {len(candidates)} within "
        f"{threshold} Å ({stage1_cif.name}; tol={tolerance} Å; {dropped} dropped >"
        f"{CONTACT_MAX_DISTANCE} Å; {clamped} clamped to {CONTACT_MIN_DISTANCE} Å)")
    return constraints


def create_boltz2_yaml_affinity_smiles(
    pdb_id: str,
    receptor_seq: str,
    smiles: str,
    output_path: Path,
    pocket_residues: "list[int] | list[tuple[str, int]] | None" = None,
    use_msa_server: bool = True,
    receptor_chains: "list[str] | None" = None,
    shape_constraints: "list[dict] | None" = None,
    receptor_contacts: "list[dict] | None" = None,
    receptor_template_cif: "Path | None" = None,
) -> None:
    """Write a Boltz-2 YAML for a protein–ligand complex with affinity prediction.

    Chain A: receptor protein.
    Chain B: small-molecule ligand (SMILES).
    The properties/affinity block requests affinity prediction for binder B.

    Receptor chains:
      receptor_chains is None or length 1 → a single receptor chain with id 'A'
        (built from receptor_seq), the original, unchanged behaviour.
      receptor_chains has length >= 2 (interface entries) → one protein chain per
        sequence with ids 'A1', 'A2', ...  The ligand id stays 'B' and the
        properties/affinity block is unchanged.

    Pocket constraints:
      If pocket_residues is provided and non-empty, a constraints/pocket block is
      added with contacts [chain, residue_idx] and max_distance: 6.0.  Residue
      indices are 1-based Boltz-2 positions taken from the Stage 1 CIF.  Entries
      may be plain ints (single-chain) or (chain_id, idx) tuples (multi-chain).
      Stage 1 receptor chains are 'R1','R2',... and map 1:1 onto Stage 2 'A1',
      'A2',...; a plain int defaults to the first receptor chain.

    shape_constraints / receptor_contacts:
      Optional pre-built lists of ``{"contact": {...}}`` dicts (from
      compute_shape_constraints / compute_receptor_contacts) appended into the same
      constraints list as the pocket block.

    receptor_template_cif:
      If provided, a templates block points each Stage 2 receptor chain ('A' or
      'A1','A2',...) at the matching Stage 1 receptor chain ('R' or 'R1','R2',...)
      in that CIF (chain_id ↔ template_id direct mapping), with force: false so the
      receptor can still relax toward the Stage 1 conformation rather than locking
      to it.
    """
    # Determine receptor chain (id, sequence) pairs and the default pocket chain.
    if receptor_chains and len(receptor_chains) >= 2:
        receptor_specs = [(f"A{i}", seq) for i, seq in enumerate(receptor_chains, 1)]
        default_pocket_chain = "A1"
    else:
        receptor_specs = [("A", receptor_seq)]
        default_pocket_chain = "A"

    receptor_chain_list: list[dict] = []
    for cid, seq in receptor_specs:
        protein: dict = {"id": cid, "sequence": seq}
        set_receptor_msa(protein, seq, use_msa_server)
        receptor_chain_list.append({"protein": protein})

    doc: dict = {
        "version": 1,
        "sequences": [
            *receptor_chain_list,
            {
                "ligand": {
                    "id": "B",
                    "smiles": smiles,
                }
            },
        ],
        "properties": [{"affinity": {"binder": "B"}}],
    }
    if pocket_residues:
        contacts: list = []
        for item in pocket_residues:
            if isinstance(item, (tuple, list)):
                stage1_chain, idx = item[0], item[1]
                # Stage 1 'R{i}' -> Stage 2 'A{i}'; anything else falls back.
                if isinstance(stage1_chain, str) and stage1_chain[:1] == "R":
                    chain = "A" + stage1_chain[1:]
                else:
                    chain = default_pocket_chain
            else:
                chain, idx = default_pocket_chain, item
            contacts.append(_FlowList([chain, idx]))
        doc["constraints"] = [
            {
                "pocket": {
                    "binder": "B",
                    "contacts": contacts,
                    "max_distance": 6.0,
                }
            }
        ]
    # Shape-hint and receptor-contact constraints go in the same constraints list,
    # alongside the pocket block if one was added.
    if shape_constraints:
        doc.setdefault("constraints", []).extend(shape_constraints)
    if receptor_contacts:
        doc.setdefault("constraints", []).extend(receptor_contacts)

    # Receptor template block: map each Stage 2 receptor chain id ('A'/'A1'/...) to
    # the matching Stage 1 chain id in the CIF ('R'/'R1'/...).  template_id = 'R' +
    # cid[1:] turns 'A'->'R' and 'A1'->'R1'.  force: false lets the receptor relax.
    if receptor_template_cif is not None:
        chain_ids = [cid for cid, _ in receptor_specs]
        template_ids = ["R" + cid[1:] for cid in chain_ids]
        single = len(chain_ids) == 1
        doc["templates"] = [
            {
                "cif": str(Path(receptor_template_cif).resolve()),
                "chain_id": chain_ids[0] if single else _FlowList(chain_ids),
                "template_id": template_ids[0] if single else _FlowList(template_ids),
                "force": False,
                "threshold": 3.0,
            }
        ]
    with open(output_path, "w") as f:
        yaml.dump(
            doc, f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
            width=100000,
        )


# ─── Affinity pipeline runners ───────────────────────────────────────────────

def run_affinity_modifications(args: argparse.Namespace, boltz_bin: Path) -> dict:
    """Run the full affinity_modifications pipeline. Returns counts dict."""
    outputs_dir     = Path(args.out_dir) if args.out_dir else AFFINITY_RUN_DIR
    inputs_dir      = AFFINITY_RUN_DIR / "inputs" / "stage1_modifications"
    cif_results_dir = AFFINITY_RUN_DIR / "stage1_modifications"
    log_csv_path    = AFFINITY_RUN_DIR / "logs" / "prediction_log_stage1.csv"
    input_csv_path  = AFFINITY_MODIFICATIONS_CSV_PATH

    inputs_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    cif_results_dir.mkdir(parents=True, exist_ok=True)
    log_csv_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Boltz binary  : {boltz_bin}")
    print(f"Input CSV     : {input_csv_path}")
    print(f"Outputs dir   : {outputs_dir}")
    print(f"CIF results   : {cif_results_dir}")
    print(f"Prediction log: {log_csv_path}")
    print(f"Text log      : {_log_path}\n")

    entries = read_affinity_modifications_entries(input_csv_path, limit=args.limit, offset=args.offset)
    if getattr(args, "pdb", None):
        entries = [e for e in entries if e["pdb"].strip().upper() == args.pdb.strip().upper()]
    total = len(entries)
    print(f"Found {total} OK entries in {input_csv_path}\n")

    counts = {"DONE": 0, "ERROR": 0, "SKIPPED": 0}

    for i, entry in enumerate(entries, 1):
        pdb_id           = entry["pdb"]
        binding_affinity = entry["binding_affinity"]
        receptor_chains  = entry.get("receptor_chains")
        n_chains         = len(receptor_chains) if receptor_chains else 1
        chain_note       = f" [interface x{n_chains}]" if n_chains > 1 else ""

        print(f"[{i:02d}/{total:02d}] {pdb_id}{chain_note} ...", end=" ", flush=True)
        if n_chains > 1:
            log(pdb_id, "INFO", f"chains={n_chains} (interface)")

        if already_predicted(pdb_id, cif_results_dir) and not getattr(args, "dry_run", False):
            print("SKIPPED")
            log(pdb_id, "SKIPPED", f"CIF files already present in {cif_results_dir.name}/")
            append_prediction_log(log_csv_path, pdb_id, "SKIPPED", binding_affinity, [], "")
            counts["SKIPPED"] += 1
            continue

        try:
            chains = fetch_fasta(pdb_id)
        except RuntimeError as e:
            print("ERROR")
            log(pdb_id, "ERROR", str(e))
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], str(e))
            counts["ERROR"] += 1
            time.sleep(0.1)
            continue

        time.sleep(0.1)

        if not chains:
            msg = "No chains returned from RCSB FASTA"
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
            counts["ERROR"] += 1
            continue

        receptor_chain_id = args.receptor_chain
        if receptor_chain_id:
            if receptor_chain_id not in chains:
                msg = (
                    f"--receptor-chain {receptor_chain_id!r} not found in FASTA "
                    f"(available: {', '.join(sorted(chains))})"
                )
                print("ERROR")
                log(pdb_id, "ERROR", msg)
                append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
                counts["ERROR"] += 1
                continue
            receptor_seq = chains[receptor_chain_id]["seq"]
        else:
            receptor_seq = get_receptor_sequence(chains)
            if not receptor_seq:
                msg = "Could not determine receptor sequence from FASTA"
                print("ERROR")
                log(pdb_id, "ERROR", msg)
                append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
                counts["ERROR"] += 1
                continue

        yaml_path = inputs_dir / f"{pdb_id}.yaml"
        try:
            create_boltz2_yaml_affinity_modifications(
                pdb_id, receptor_seq,
                entry["canonical_seq"],
                entry["modifications"],
                entry["bond_type"],
                entry["bond_constraints"],
                yaml_path,
                use_msa_server=args.use_msa_server,
                receptor_chains=receptor_chains,
            )
        except Exception as e:
            msg = f"YAML creation failed: {e}"
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
            counts["ERROR"] += 1
            continue

        if getattr(args, "dry_run", False):
            print("DRY_RUN")
            print(f"\n# ── Stage 1 (modifications) YAML for {pdb_id} "
                  f"[{n_chains} receptor chain(s)] ──")
            print(yaml_path.read_text())
            continue

        if entry.get("bond_type") in ("SCSC", "SCNT", "SCCT"):
            diffusion_samples = 5
        else:
            diffusion_samples = 1
        boltz_results_dir = outputs_dir / f"boltz_results_{pdb_id}"
        if boltz_results_dir.exists():
            shutil.rmtree(boltz_results_dir)
        result = run_boltz(yaml_path, boltz_bin, outputs_dir,
                           diffusion_samples=diffusion_samples,
                           use_msa_server=args.use_msa_server)
        if result.returncode != 0:
            snippet = result.stderr.strip()[-400:]
            msg = f"boltz exited {result.returncode}: {snippet}"
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
            counts["ERROR"] += 1
            continue

        _use_best_selection = (
            entry.get("bond_type") in ("SCSC", "SCNT", "SCCT")
            and entry.get("bond_constraints")
        )
        _best_result: "tuple[Path, float] | None" = None

        if _use_best_selection:
            _best_result = select_best_cif_by_bond(
                pdb_id, outputs_dir, entry["bond_constraints"]
            )
            if _best_result:
                best_cif, best_dist = _best_result
                dest = cif_results_dir / f"{pdb_id}_best.cif"
                shutil.copy(best_cif, dest)
                MAX_BOND_DIST = 2.0
                if best_dist <= MAX_BOND_DIST:
                    log(pdb_id, "INFO",
                        f"Best model: {best_cif.name} "
                        f"bond_dist={best_dist:.3f}A (BOND FORMED)")
                else:
                    log(pdb_id, "WARNING",
                        f"Best model: {best_cif.name} "
                        f"bond_dist={best_dist:.3f}A > {MAX_BOND_DIST}A "
                        f"(BOND NOT ENFORCED: using best available)")
                cif_files = [dest]
            else:
                log(pdb_id, "WARNING", "Could not select best CIF by bond distance")
                cif_files = []
        else:
            cif_files = collect_cif_files(pdb_id, outputs_dir, cif_results_dir)

        scores = read_scores(pdb_id, outputs_dir)
        if _best_result is not None and scores is not None:
            _, best_dist = _best_result
            scores["best_bond_dist_A"] = round(best_dist, 3)

        if cif_files:
            names = ", ".join(f.name for f in cif_files)
            print("DONE")
            log(pdb_id, "DONE", f"{cif_results_dir.name}: {names}")
            append_prediction_log(log_csv_path, pdb_id, "DONE", binding_affinity, cif_files, "", scores=scores)
            counts["DONE"] += 1
        else:
            msg = diagnose_boltz_failure(result)
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg, scores=scores)
            counts["ERROR"] += 1

    print(f"\n{'─' * 40}")
    print(f"DONE:    {counts['DONE']}")
    print(f"ERROR:   {counts['ERROR']}")
    print(f"SKIPPED: {counts['SKIPPED']}")
    print(f"Results saved to: {cif_results_dir}")
    return counts


def run_affinity_smiles(args: argparse.Namespace, boltz_bin: Path) -> dict:
    """Run the full affinity_smiles pipeline. Returns counts dict."""
    outputs_dir     = Path(args.out_dir) if args.out_dir else AFFINITY_RUN_DIR
    inputs_dir      = AFFINITY_RUN_DIR / "inputs" / "stage2_smiles"
    cif_results_dir = AFFINITY_RUN_DIR / "stage2_smiles"
    log_csv_path    = AFFINITY_RUN_DIR / "logs" / "prediction_log_stage2.csv"
    input_csv_path  = AFFINITY_SMILES_CSV_PATH

    inputs_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    cif_results_dir.mkdir(parents=True, exist_ok=True)
    log_csv_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Boltz binary  : {boltz_bin}")
    print(f"Input CSV     : {input_csv_path}")
    print(f"Outputs dir   : {outputs_dir}")
    print(f"CIF results   : {cif_results_dir}")
    print(f"Prediction log: {log_csv_path}")
    print(f"Text log      : {_log_path}\n")

    entries = read_affinity_smiles_entries(input_csv_path, limit=args.limit, offset=args.offset)
    if getattr(args, "pdb", None):
        entries = [e for e in entries if e["pdb"].strip().upper() == args.pdb.strip().upper()]
    total = len(entries)
    print(f"Found {total} OK entries in {input_csv_path}\n")

    counts = {"DONE": 0, "ERROR": 0, "SKIPPED": 0}

    for i, entry in enumerate(entries, 1):
        pdb_id           = entry["pdb"]
        binding_affinity = entry["binding_affinity"]
        receptor_chains  = entry.get("receptor_chains")
        n_chains         = len(receptor_chains) if receptor_chains else 1
        chain_note       = f" [interface x{n_chains}]" if n_chains > 1 else ""

        print(f"[{i:02d}/{total:02d}] {pdb_id}{chain_note} ...", end=" ", flush=True)
        if n_chains > 1:
            log(pdb_id, "INFO", f"chains={n_chains} (interface)")

        if already_predicted(pdb_id, cif_results_dir) and not getattr(args, "dry_run", False):
            print("SKIPPED")
            log(pdb_id, "SKIPPED", f"CIF files already present in {cif_results_dir.name}/")
            append_prediction_log(log_csv_path, pdb_id, "SKIPPED", binding_affinity, [], "")
            counts["SKIPPED"] += 1
            continue

        try:
            chains = fetch_fasta(pdb_id)
        except RuntimeError as e:
            print("ERROR")
            log(pdb_id, "ERROR", str(e))
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], str(e))
            counts["ERROR"] += 1
            time.sleep(0.1)
            continue

        time.sleep(0.1)

        if not chains:
            msg = "No chains returned from RCSB FASTA"
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
            counts["ERROR"] += 1
            continue

        receptor_chain_id = args.receptor_chain
        if receptor_chain_id:
            if receptor_chain_id not in chains:
                msg = (
                    f"--receptor-chain {receptor_chain_id!r} not found in FASTA "
                    f"(available: {', '.join(sorted(chains))})"
                )
                print("ERROR")
                log(pdb_id, "ERROR", msg)
                append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
                counts["ERROR"] += 1
                continue
            receptor_seq = chains[receptor_chain_id]["seq"]
        else:
            receptor_seq = get_receptor_sequence(chains)
            if not receptor_seq:
                msg = "Could not determine receptor sequence from FASTA"
                print("ERROR")
                log(pdb_id, "ERROR", msg)
                append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
                counts["ERROR"] += 1
                continue

        stage1_cif_dir = AFFINITY_RUN_DIR / "stage1_modifications"
        stage1_cif: "Path | None" = stage1_cif_dir / f"{pdb_id}_best.cif"
        if not stage1_cif.exists():
            stage1_cif = next(stage1_cif_dir.glob(f"{pdb_id}*.cif"), None) if stage1_cif_dir.exists() else None
        pocket_residues = None
        if stage1_cif:
            try:
                # For interface entries Stage 1 used receptor chains R1, R2, ...;
                # collect pocket residues from all of them so the Stage 2 pocket
                # covers the whole binding site.
                if n_chains > 1:
                    stage1_chains = [f"R{i}" for i in range(1, n_chains + 1)]
                else:
                    stage1_chains = "R"
                pocket_residues = extract_pocket_residues(
                    stage1_cif, receptor_chain=stage1_chains, ligand_chain="P"
                )
                log(pdb_id, "INFO",
                    f"Pocket: {len(pocket_residues)} residues from {stage1_cif.name}")
            except Exception as exc:
                log(pdb_id, "WARNING",
                    f"Pocket extraction failed ({stage1_cif.name}): {exc}")
        else:
            log(pdb_id, "WARNING",
                f"Stage 1 CIF not found in {stage1_cif_dir.name}/: no pocket hint")

        # Stage 1 receptor chain ids: 'R' (single) or ['R1','R2',...] (interface).
        # Computed independently of the pocket block so it is always available for
        # the receptor-contact and template hints below.
        stage1_receptor_chains = (
            [f"R{i}" for i in range(1, n_chains + 1)] if n_chains > 1 else "R"
        )

        # LEVER 2: when --receptor-anchor-primary is set, receptor-residue→ligand-atom
        # contacts become the primary shape signal and the pure ligand–ligand pairs are
        # reduced.  Off by default, so the flag-off path below is unchanged.
        anchor_primary = getattr(args, "receptor_anchor_primary", False)

        # --anchors-only: emit ONLY receptor-residue→ligand-atom contacts as the shape
        # signal: zero ligand–ligand pairs.  Off by default; when off, every branch
        # below behaves exactly as before, so the baseline is byte-identical.
        anchors_only = getattr(args, "anchors_only", False)

        # Ligand–ligand pair cap.  None (default) = unlimited / original order.  Under
        # --receptor-anchor-primary, an unset cap falls back to a low value so the
        # anchors dominate; an explicit --max-ligand-ligand-pairs always wins.
        ll_cap = getattr(args, "max_ligand_ligand_pairs", None)
        if anchor_primary and ll_cap is None:
            ll_cap = ANCHOR_PRIMARY_LIGAND_LIGAND_MAX

        # Shape hints: turn the Stage 1 peptide conformation into contact
        # constraints between the Stage 2 ligand's Cα-equivalent atoms.  Off by
        # default (--shape-hints) so we can A/B test Stage 2 with/without it.
        # LEVER 1: --shape-tolerance (default-low) sets how far above the measured
        # Stage 1 distance each contact's max_distance sits.
        # --anchors-only fully skips this block (no ligand–ligand pairs at all).
        shape_constraints = None
        if getattr(args, "shape_hints", False) and not anchors_only:
            if stage1_cif:
                shape_constraints = compute_shape_constraints(
                    stage1_cif, entry["smiles"],
                    tolerance=args.shape_tolerance,
                    max_pairs=ll_cap,
                )
                log(pdb_id, "INFO",
                    f"Shape hints: {len(shape_constraints)} contact constraints "
                    f"(tol={args.shape_tolerance} Å, max_pairs={ll_cap})")
            else:
                log(pdb_id, "WARNING",
                    "Shape hints requested but no Stage 1 CIF, skipping")
        elif getattr(args, "shape_hints", False) and anchors_only:
            log(pdb_id, "INFO",
                "anchors-only: ligand–ligand shape pairs skipped (receptor anchors only)")

        # Receptor→ligand contacts: anchor the peptide into the Stage 1 binding pose
        # at the residue level.  Enabled by --receptor-contacts, and forced on by
        # --receptor-anchor-primary (primary signal) or --anchors-only (sole signal).
        # --receptor-contact-cutoff widens/narrows the Stage 1 CA–CA distance that makes
        # a receptor residue an anchor; --max-receptor-anchor-pairs caps the count.
        receptor_contacts = None
        if getattr(args, "receptor_contacts", False) or anchor_primary or anchors_only:
            if stage1_cif:
                receptor_contacts = compute_receptor_contacts(
                    stage1_cif, entry["smiles"], stage1_receptor_chains,
                    threshold=args.receptor_contact_cutoff,
                    max_contacts=args.max_receptor_anchor_pairs)
                log(pdb_id, "INFO",
                    f"Receptor contacts: {len(receptor_contacts)} constraints "
                    f"(cutoff={args.receptor_contact_cutoff} Å, "
                    f"max={args.max_receptor_anchor_pairs}"
                    f"{', anchor-primary' if anchor_primary else ''}"
                    f"{', anchors-only' if anchors_only else ''})")
                if anchors_only and not receptor_contacts:
                    log(pdb_id, "WARNING",
                        "anchors-only: zero receptor anchors found, no shape signal "
                        "(pocket block only)")
            else:
                log(pdb_id, "WARNING",
                    "Receptor contacts requested but no Stage 1 CIF, skipping")

        # Receptor template: guide the receptor toward its Stage 1 conformation.
        # Off by default (--receptor-template).
        receptor_template_cif = None
        if getattr(args, "receptor_template", False):
            if stage1_cif:
                receptor_template_cif = stage1_cif
                log(pdb_id, "INFO", f"Receptor template: {stage1_cif.name}")
            else:
                log(pdb_id, "WARNING",
                    "Receptor template requested but no Stage 1 CIF, skipping")

        yaml_path = inputs_dir / f"{pdb_id}.yaml"
        try:
            create_boltz2_yaml_affinity_smiles(
                pdb_id, receptor_seq, entry["smiles"], yaml_path,
                pocket_residues=pocket_residues,
                use_msa_server=args.use_msa_server,
                receptor_chains=receptor_chains,
                shape_constraints=shape_constraints,
                receptor_contacts=receptor_contacts,
                receptor_template_cif=receptor_template_cif,
            )
        except Exception as e:
            msg = f"YAML creation failed: {e}"
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
            counts["ERROR"] += 1
            continue

        if getattr(args, "dry_run", False):
            print("DRY_RUN")
            print(f"\n# ── Stage 2 (smiles) YAML for {pdb_id} "
                  f"[{n_chains} receptor chain(s)] ──")
            print(yaml_path.read_text())
            continue

        boltz_results_dir = outputs_dir / f"boltz_results_{pdb_id}"
        if boltz_results_dir.exists():
            shutil.rmtree(boltz_results_dir)
        # With a shape signal, sample 5 structures and keep the one that best satisfies
        # the constraints (lowest total violation), mirroring how Stage 1 picks its best
        # model by ring-closing bond distance.  The signal is the ligand–ligand shape
        # pairs and, under --receptor-anchor-primary, the receptor anchors too.  Without
        # any signal, 1 sample.  With anchor-primary off this reduces to the previous
        # `5 if shape_constraints else 1`, so the baseline is unchanged.
        selection_constraints: list[dict] = []
        if shape_constraints:
            selection_constraints.extend(shape_constraints)
        if (anchor_primary or anchors_only) and receptor_contacts:
            selection_constraints.extend(receptor_contacts)
        n_samples = 5 if selection_constraints else 1
        result = run_boltz(yaml_path, boltz_bin, outputs_dir,
                           diffusion_samples=n_samples,
                           use_msa_server=args.use_msa_server)
        if result.returncode != 0:
            snippet = result.stderr.strip()[-400:]
            msg = f"boltz exited {result.returncode}: {snippet}"
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
            counts["ERROR"] += 1
            continue

        scores = read_scores(pdb_id, outputs_dir)
        if selection_constraints:
            cif_files = collect_cif_files(pdb_id, outputs_dir, cif_results_dir)
            best = select_best_cif_by_shape_violation(
                pdb_id, outputs_dir, selection_constraints)
            if best is not None:
                best_cif, best_violation = best
                dest = cif_results_dir / f"{pdb_id}_best.cif"
                shutil.copy2(best_cif, dest)
                if dest not in cif_files:
                    cif_files.append(dest)
                log(pdb_id, "INFO",
                    f"Best model by shape violation: {best_cif.name} "
                    f"(total_violation={best_violation:.2f} A)")
            else:
                log(pdb_id, "WARNING",
                    "Could not select best CIF by shape violation; using all models")
        else:
            cif_files = collect_cif_files(pdb_id, outputs_dir, cif_results_dir)

        if cif_files:
            names = ", ".join(f.name for f in cif_files)
            print("DONE")
            log(pdb_id, "DONE", f"{cif_results_dir.name}: {names}")
            append_prediction_log(log_csv_path, pdb_id, "DONE", binding_affinity, cif_files, "", scores=scores)
            counts["DONE"] += 1
        else:
            msg = diagnose_boltz_failure(result)
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg, scores=scores)
            counts["ERROR"] += 1

    print(f"\n{'─' * 40}")
    print(f"DONE:    {counts['DONE']}")
    print(f"ERROR:   {counts['ERROR']}")
    print(f"SKIPPED: {counts['SKIPPED']}")
    print(f"Results saved to: {cif_results_dir}")
    return counts


# ─── Results compilation ─────────────────────────────────────────────────────

def write_results_csv(output_path: Path) -> None:
    """Compile affinity_results.csv from Stage 2 log, CPSet, and SMILES data.

    Reads:
      boltz_affinity_run/logs/prediction_log_stage2.csv:  Boltz-2 predictions
      CPSet_dataset.csv:                                   experimental affinities
      affinity_smiles_results.csv:                         SMILES status & bond type

    Writes one row per CPSet entry that has an experimental binding affinity (272
    entries total).  Entries with no valid SMILES get smiles_status=ERROR; entries
    that were never processed (bicyclic, no bond, etc.) get smiles_status=NOT_FEASIBLE.

    Output columns:
      PDB, bond_type, smiles_status, predicted_affinity, binary_prob, confidence,
      iptm, plddt, experimental_affinity, boltz_status
    """
    log_stage2_path = AFFINITY_RUN_DIR / "logs" / "prediction_log_stage2.csv"

    # CPSet: PDB → experimental binding affinity (only rows that have one)
    cpset: dict[str, str] = {}
    with open(CPSET_CSV_PATH, newline="") as f:
        for row in csv.DictReader(f):
            aff = row.get("Binding affinity (Kcal/mol)", "").strip()
            if aff:
                cpset[row["PDB"].strip()] = aff

    # SMILES results: PDB → {smiles_status, bond_type}
    smiles_info: dict[str, dict] = {}
    with open(AFFINITY_SMILES_CSV_PATH, newline="") as f:
        for row in csv.DictReader(f):
            smiles_info[row["PDB"].strip()] = {
                "smiles_status": row["status"].strip(),
                "bond_type":     row.get("p2smi_label", "").strip(),
            }

    # Stage 2 predictions: PDB → log row
    stage2: dict[str, dict] = {}
    if log_stage2_path.exists():
        with open(log_stage2_path, newline="") as f:
            for row in csv.DictReader(f):
                stage2[row["PDB"].strip()] = row

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "PDB", "bond_type", "smiles_status",
            "affinity_log10_ic50_uM", "affinity_delta_g_kcal_mol", "affinity_binary_prob",
            "affinity_log10_ic50_uM_model1", "affinity_delta_g_kcal_mol_model1", "affinity_binary_prob_model1",
            "affinity_log10_ic50_uM_model2", "affinity_delta_g_kcal_mol_model2", "affinity_binary_prob_model2",
            "confidence", "iptm", "plddt",
            "binding_affinity_exp_kcal_mol", "boltz_status",
        ])
        skip_pdbs = load_interface_skip_pdbs()
        for pdb in sorted(cpset):
            exp_aff       = cpset[pdb]
            info          = smiles_info.get(pdb, {})
            smiles_status = info.get("smiles_status", "NOT_FEASIBLE")
            bond_type     = info.get("bond_type", "")
            pred          = stage2.get(pdb, {})
            boltz_status  = pred.get("status", "")
            # Defensive guard: an out-of-scope entry (HETEROCOMPLEX / ERROR) must
            # never carry an affinity ΔG in the compiled CSV, even if a stale
            # Stage-2 prediction log still holds one from a run made before the
            # scorer-side skip existed.  Drop the prediction and flag the row so a
            # re-compile can NOT silently re-introduce the value (this is exactly how
            # the 3G5V/3G5Y/4GW1/4GW5/4M1D rows appeared).  See load_interface_skip_pdbs().
            if pdb.strip().upper() in skip_pdbs:
                if pred:
                    print(f"  GUARD {pdb}: out of scope per detect_interface; "
                          f"dropping stale Stage-2 affinity from compiled CSV")
                pred = {}
                boltz_status = "SKIPPED_INTERFACE"
            writer.writerow([
                pdb,
                bond_type,
                smiles_status,
                pred.get("affinity_log10_ic50_uM",           ""),
                pred.get("affinity_delta_g_kcal_mol",        ""),
                pred.get("affinity_binary_prob",             ""),
                pred.get("affinity_log10_ic50_uM_model1",    ""),
                pred.get("affinity_delta_g_kcal_mol_model1", ""),
                pred.get("affinity_binary_prob_model1",      ""),
                pred.get("affinity_log10_ic50_uM_model2",    ""),
                pred.get("affinity_delta_g_kcal_mol_model2", ""),
                pred.get("affinity_binary_prob_model2",      ""),
                pred.get("confidence",  ""),
                pred.get("iptm",        ""),
                pred.get("plddt",       ""),
                exp_aff,
                boltz_status,
            ])

    print(f"Wrote {len(cpset)} entries to {output_path}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def read_ppikb_stage1_entries(
    csv_path: Path, limit: int | None = None, offset: int = 0
) -> list[dict]:
    """Read ppikb_stage1_run/ppikb_stage1_input.csv and return OK rows as dicts.

    This is the PPIKB structure-confidence counterpart to
    read_affinity_modifications_entries, with two deliberate differences:
      * NO SMILES gate: Stage 1 needs no validated cyclic SMILES, so entries are
        kept regardless of whether smiles_gen could build a ligand (higher coverage);
      * the receptor sequence is carried in-row (receptor_seq column) rather than
        fetched from RCSB, so the run is self-contained on bronto.

    Each returned dict: pdb, canonical_seq, modifications (list), bond_type
    (HT/SS/SCSC/SCNT/SCCT/LINEAR), bond_constraints (list), receptor_seq,
    binding_affinity (the raw experimental Affinity string, for logging only),
    linear_cyclic, receptor_chains (always None, PPIKB is single-receptor).
    """
    entries: list[dict] = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status", "").strip() != "OK":
                continue
            try:
                modifications = json.loads(row.get("modifications_json") or "[]")
            except json.JSONDecodeError as exc:
                print(f"WARNING: skipping {row.get('PDB')}: bad modifications_json: {exc}")
                continue
            try:
                bond_constraints = json.loads(row.get("bond_constraints_json") or "[]")
            except json.JSONDecodeError as exc:
                print(f"WARNING: skipping {row.get('PDB')}: bad bond_constraints_json: {exc}")
                continue
            entries.append({
                "pdb":              row["PDB"].strip(),
                "canonical_seq":    row["canonical_seq"].strip(),
                "modifications":    modifications,
                "bond_type":        row["bond_type"].strip(),
                "bond_constraints": bond_constraints,
                "receptor_seq":     row["receptor_seq"].strip(),
                "binding_affinity": row.get("experimental_affinity_raw", "").strip(),
                "linear_cyclic":    row.get("linear_cyclic", "").strip(),
                "receptor_chains":  None,
            })
    entries = entries[offset:]
    if limit is not None:
        entries = entries[:limit]
    return entries


def run_ppikb_stage1(args: argparse.Namespace, boltz_bin: Path) -> dict:
    """Run the PPIKB Stage-1 structure-confidence pipeline. Returns counts dict.

    Folds each receptor + peptide complex (peptide as a constrained protein chain,
    exactly like affinity_modifications) and records only structural confidence:
    NO affinity is predicted.  The Stage-1 YAML carries no properties/affinity
    block, so the affinity head never runs even though run_boltz passes its
    (inert) affinity flags; this matches the existing affinity_modifications Stage 1.
    The receptor sequence comes from the input CSV, so no RCSB fetch is needed.
    """
    outputs_dir     = Path(args.out_dir) if args.out_dir else PPIKB_STAGE1_RUN_DIR
    inputs_dir      = PPIKB_STAGE1_RUN_DIR / "inputs"
    cif_results_dir = PPIKB_STAGE1_RUN_DIR / "cifs"
    log_csv_path    = PPIKB_STAGE1_RUN_DIR / "logs" / "prediction_log_ppikb_stage1.csv"
    input_csv_path  = PPIKB_STAGE1_CSV_PATH

    inputs_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    cif_results_dir.mkdir(parents=True, exist_ok=True)
    log_csv_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Boltz binary  : {boltz_bin}")
    print(f"Input CSV     : {input_csv_path}")
    print(f"Outputs dir   : {outputs_dir}")
    print(f"CIF results   : {cif_results_dir}")
    print(f"Prediction log: {log_csv_path}")
    print(f"MSA server    : {args.use_msa_server}")
    print(f"Text log      : {_log_path}\n")

    entries = read_ppikb_stage1_entries(input_csv_path, limit=args.limit, offset=args.offset)
    if getattr(args, "pdb", None):
        entries = [e for e in entries if e["pdb"].strip().upper() == args.pdb.strip().upper()]
    total = len(entries)
    print(f"Found {total} OK entries in {input_csv_path}\n")

    counts = {"DONE": 0, "ERROR": 0, "SKIPPED": 0}

    for i, entry in enumerate(entries, 1):
        pdb_id           = entry["pdb"]
        binding_affinity = entry["binding_affinity"]
        receptor_seq     = entry["receptor_seq"]
        tag              = entry.get("linear_cyclic", "") or entry.get("bond_type", "")

        print(f"[{i:04d}/{total:04d}] {pdb_id} [{tag}] ...", end=" ", flush=True)

        if already_predicted(pdb_id, cif_results_dir) and not getattr(args, "dry_run", False):
            print("SKIPPED")
            log(pdb_id, "SKIPPED", f"CIF files already present in {cif_results_dir.name}/")
            append_prediction_log(log_csv_path, pdb_id, "SKIPPED", binding_affinity, [], "")
            counts["SKIPPED"] += 1
            continue

        if not receptor_seq:
            msg = "empty receptor_seq in input CSV"
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
            counts["ERROR"] += 1
            continue

        yaml_path = inputs_dir / f"{pdb_id}.yaml"
        try:
            create_boltz2_yaml_affinity_modifications(
                pdb_id, receptor_seq,
                entry["canonical_seq"],
                entry["modifications"],
                entry["bond_type"],
                entry["bond_constraints"],
                yaml_path,
                use_msa_server=args.use_msa_server,
                receptor_chains=None,
            )
        except Exception as e:                                     # noqa: BLE001
            msg = f"YAML creation failed: {e}"
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
            counts["ERROR"] += 1
            continue

        if getattr(args, "dry_run", False):
            print("DRY_RUN")
            print(f"\n# ── PPIKB Stage-1 YAML for {pdb_id} [{tag}] ──")
            print(yaml_path.read_text())
            continue

        # SS/SCSC/SCNT/SCCT ring bonds benefit from more diffusion samples (the bond
        # must close); linear/HT peptides use a single sample (same policy as Stage 1
        # affinity_modifications).
        diffusion_samples = 5 if entry["bond_type"] in ("SCSC", "SCNT", "SCCT") else 1
        boltz_results_dir = outputs_dir / f"boltz_results_{pdb_id}"
        if boltz_results_dir.exists():
            shutil.rmtree(boltz_results_dir)
        # One token per residue, receptor + peptide, the same count the storage
        # estimate for EMBEDDINGS_MAX_TOKENS is derived from.
        n_tokens = len(receptor_seq) + len(entry["canonical_seq"])
        result = run_boltz(yaml_path, boltz_bin, outputs_dir,
                           diffusion_samples=diffusion_samples,
                           use_msa_server=args.use_msa_server,
                           n_tokens=n_tokens)
        if result.returncode != 0:
            snippet = result.stderr.strip()[-400:]
            msg = f"boltz exited {result.returncode}: {snippet}"
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
            counts["ERROR"] += 1
            continue

        # Side-chain crosslinks (SCSC/SCNT/SCCT) must actually close the ring; the
        # confidence-ranked model_0 may leave it open.  Mirror run_affinity_modifications:
        # pick the minimum ring-closing-distance model and record ITS confidence (so the
        # reported metrics belong to the chemically valid pose), and always log
        # best_bond_dist_A so an open ring is detectable downstream.  SS/HT/LINEAR keep
        # model_0 (SS closure is enforced by its own bond constraint, not best-selected).
        _use_best = (entry["bond_type"] in ("SCSC", "SCNT", "SCCT")
                     and entry["bond_constraints"])
        _best = select_best_cif_by_bond(pdb_id, outputs_dir, entry["bond_constraints"]) \
            if _use_best else None

        if _best:
            best_cif, best_dist = _best
            m = re.search(r"_model_(\d+)\.cif$", best_cif.name)
            model_idx = int(m.group(1)) if m else 0
            dest = cif_results_dir / f"{pdb_id}_best.cif"
            shutil.copy(best_cif, dest)
            cif_files = [dest]
            scores = read_scores(pdb_id, outputs_dir, model=model_idx)
            if scores is not None:
                scores["best_bond_dist_A"] = round(best_dist, 3)
            if best_dist <= 2.0:
                log(pdb_id, "INFO", f"Best model {best_cif.name} bond_dist={best_dist:.3f}A (BOND FORMED)")
            else:
                log(pdb_id, "WARNING", f"Best model {best_cif.name} bond_dist={best_dist:.3f}A > 2.0A "
                    f"(RING NOT CLOSED: confidence recorded for best available)")
        else:
            if _use_best:
                log(pdb_id, "WARNING", "Could not select best CIF by bond distance; using model_0")
            cif_files = collect_cif_files(pdb_id, outputs_dir, cif_results_dir)
            scores = read_scores(pdb_id, outputs_dir)

        if cif_files:
            names = ", ".join(f.name for f in cif_files)
            print("DONE")
            log(pdb_id, "DONE", f"{cif_results_dir.name}: {names}")
            append_prediction_log(log_csv_path, pdb_id, "DONE", binding_affinity, cif_files, "", scores=scores)
            counts["DONE"] += 1
        else:
            msg = diagnose_boltz_failure(result)
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg, scores=scores)
            counts["ERROR"] += 1

    print(f"\n{'─' * 40}")
    print(f"DONE:    {counts['DONE']}")
    print(f"ERROR:   {counts['ERROR']}")
    print(f"SKIPPED: {counts['SKIPPED']}")
    print(f"Results saved to: {cif_results_dir}")
    print(f"Confidence log  : {log_csv_path}")
    return counts


def parse_args() -> argparse.Namespace:
    """Define and parse command-line arguments.

    All arguments are optional; reasonable defaults are provided for a typical
    project layout where this script lives next to pipeline_results.csv.
    Running with no arguments at all selects smiles mode with no limit, which
    preserves the original behaviour for existing users.

    Returns:
        argparse.Namespace with attributes:
            mode      (str):       'smiles' or 'modifications'
            boltz_bin (str|None):  path hint for the boltz binary, or None
            limit     (int|None):  maximum entries to process, or None
            out_dir   (str|None):  override for the boltz raw output directory
    """
    p = argparse.ArgumentParser(
        description="Run Boltz2 predictions for cyclic peptides."
    )
    p.add_argument(
        "--mode",
        choices=["smiles", "modifications",
                 "affinity_modifications", "affinity_smiles",
                 "affinity", "affinity_ppikb"],
        default="smiles",          # default preserves original smiles behaviour
        help=(
            "Prediction mode.  'smiles' (default): SMILES ligand encoding, reads "
            "pipeline_results.csv, writes CIF to cif_results/.  "
            "'modifications': protein chain with cyclic: true and CCD modifications, "
            "reads modifications_results.csv, writes CIF to cif_results_modifications/.  "
            "'affinity_modifications': like modifications but reads affinity_modifications_results.csv, "
            "supports non-HT bond types via constraints block.  "
            "'affinity_smiles': SMILES ligand with affinity prediction block, reads "
            "affinity_smiles_results.csv, writes CIF to cif_results_affinity_smiles/.  "
            "'affinity': runs affinity_modifications (Stage 1) then affinity_smiles (Stage 2) "
            "sequentially and writes affinity_results.csv.  "
            "'affinity_ppikb': PPIKB structure-confidence-only Stage 1, reads "
            "ppikb_stage1_run/ppikb_stage1_input.csv (receptor carried in-row, no SMILES gate, no "
            "affinity head) and logs confidence metrics to ppikb_stage1_run/logs/."
        ),
    )
    p.add_argument(
        "--boltz-bin",
        default=None,
        metavar="PATH",
        help="Path to the boltz binary (auto-detected if omitted).",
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
        '--offset',
        type=int,
        default=0,
        metavar='N',
        help=(
            'Skip the first N entries before applying --limit. '
            'Use with --limit to process a specific range, e.g. '
            '--offset 50 --limit 50 processes entries 51-100.'
        )
    )
    p.add_argument(
        "--out-dir",
        default=None,
        metavar="PATH",
        help="Directory for Boltz2 raw outputs (default: ./boltz2_outputs).",
    )
    p.add_argument(
        "--receptor-chain",
        default=None,
        metavar="CHAIN",
        help=(
            "Auth chain ID to use as the receptor sequence (e.g. 'A').  "
            "Overrides the default longest-chain heuristic; useful when the "
            "longest chain in the FASTA is not the receptor."
        ),
    )
    p.add_argument(
        "--write-results",
        action="store_true",
        default=False,
        help=(
            "Compile boltz_affinity_run/affinity_results.csv from the Stage 2 "
            "prediction log, CPSet_dataset.csv, and affinity_smiles_results.csv, "
            "then exit.  No predictions are run."
        ),
    )
    # Real MSAs are the DEFAULT for every folding mode (2026-08-03). A predicted
    # structure conditioned on a single sequence is materially worse, and the cost
    # argument that justified the old default is gone: msa_cache reuses an existing
    # alignment for any receptor sequence already seen, which on PPIKB Stage-1
    # covers 1,621 of 1,639 entries with no server call at all.
    p.add_argument(
        "--use_msa_server",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use real MSAs for receptor chains, reusing msa_cache where possible "
            "and calling the MMSeqs2 server only for sequences never seen before "
            "(needs internet). Peptide chains stay single-sequence regardless. "
            "Default: enabled. Pass --no-use_msa_server to fold single-sequence, "
            "which is a deliberate downgrade and should be justified."
        ),
    )
    p.add_argument(
        "--pdb",
        default=None,
        metavar="PDBID",
        help="Process only this single PDB id (affinity modes). Useful with --dry_run.",
    )
    p.add_argument(
        "--dry_run",
        action="store_true",
        default=False,
        help=(
            "Build the Boltz-2 YAML input(s) and print them to stdout without "
            "running boltz. Handy for inspecting multi-chain interface YAMLs."
        ),
    )
    p.add_argument(
        "--shape-hints",
        dest="shape_hints",
        action="store_true",
        default=False,
        help=(
            "affinity_smiles mode: add contact constraints between the ligand's "
            "Cα-equivalent atoms derived from the Stage 1 peptide conformation, so "
            "Boltz docks a roughly pre-folded peptide. OFF by default for A/B testing."
        ),
    )
    p.add_argument(
        "--receptor-template",
        dest="receptor_template",
        action="store_true",
        default=False,
        help=(
            "affinity_smiles mode: add a templates block pointing the Stage 2 "
            "receptor chain(s) at the Stage 1 CIF (force: false, so the receptor can "
            "relax). OFF by default. Independent of --shape-hints/--receptor-contacts."
        ),
    )
    p.add_argument(
        "--receptor-contacts",
        dest="receptor_contacts",
        action="store_true",
        default=False,
        help=(
            "affinity_smiles mode: add contact constraints between Stage 1 receptor "
            "residues and the nearest ligand atoms, anchoring the peptide into the "
            "Stage 1 binding pose. OFF by default. Independent of the other hints."
        ),
    )
    p.add_argument(
        "--shape-tolerance",
        dest="shape_tolerance",
        type=float,
        default=SHAPE_HINT_TOLERANCE_TIGHT,
        metavar="ANGSTROM",
        help=(
            "LEVER 1 (affinity_smiles + --shape-hints): Å added to each measured Stage 1 "
            f"Cα–Cα distance to form a shape contact's max_distance. Default {SHAPE_HINT_TOLERANCE_TIGHT} "
            "(tight: shrinks the one-sided flat-bottom dead zone). Pass "
            f"--shape-tolerance {SHAPE_HINT_TOLERANCE} to reproduce the pre-change baseline."
        ),
    )
    p.add_argument(
        "--receptor-anchor-primary",
        dest="receptor_anchor_primary",
        action="store_true",
        default=False,
        help=(
            "LEVER 2 (affinity_smiles): make receptor-residue→ligand-atom contacts the "
            "primary shape signal; forces receptor contacts on and reduces the pure "
            "ligand–ligand shape pairs (default cap "
            f"{ANCHOR_PRIMARY_LIGAND_LIGAND_MAX} unless --max-ligand-ligand-pairs is set). "
            "OFF by default; when off, behaviour is unchanged."
        ),
    )
    p.add_argument(
        "--max-ligand-ligand-pairs",
        dest="max_ligand_ligand_pairs",
        type=int,
        default=None,
        metavar="N",
        help=(
            "affinity_smiles + --shape-hints: cap pure ligand–ligand shape pairs at the N "
            "tightest. Default unlimited (original behaviour). Use with "
            "--receptor-anchor-primary to tune the ligand-ligand vs receptor-anchor mix."
        ),
    )
    p.add_argument(
        "--max-receptor-anchor-pairs",
        dest="max_receptor_anchor_pairs",
        type=int,
        default=RECEPTOR_CONTACT_MAX,
        metavar="N",
        help=(
            "affinity_smiles: cap receptor-anchor contacts at the N shortest. Default "
            f"{RECEPTOR_CONTACT_MAX} (current behaviour). Raise it with "
            "--receptor-anchor-primary or --anchors-only to add more anchors."
        ),
    )
    p.add_argument(
        "--anchors-only",
        dest="anchors_only",
        action="store_true",
        default=False,
        help=(
            "affinity_smiles + --shape-hints: emit ONLY receptor-residue→ligand-atom "
            "contacts as the shape signal: zero ligand–ligand pairs. The pocket block "
            "is unchanged. OFF by default; when off, behaviour is unchanged. Composes "
            "with --shape-tolerance, --receptor-contact-cutoff, --max-receptor-anchor-pairs."
        ),
    )
    p.add_argument(
        "--receptor-contact-cutoff",
        dest="receptor_contact_cutoff",
        type=float,
        default=RECEPTOR_CONTACT_THRESHOLD,
        metavar="ANGSTROM",
        help=(
            "affinity_smiles: Stage 1 Cα–Cα distance within which a receptor residue "
            f"anchors a ligand atom. Default {RECEPTOR_CONTACT_THRESHOLD} Å (current "
            "behaviour). Loosen it (e.g. 8.0) to generate more receptor anchors."
        ),
    )
    return p.parse_args()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    """Orchestrate the full prediction pipeline for either smiles or modifications mode.

    Execution flow (both modes):
      1. Parse CLI arguments; print --limit warning if active.
      2. Resolve the boltz binary path.
      3. Set up mode-specific output directories and log paths.
      4. Load entries from the appropriate input CSV.
      5. For each entry:
           a. Skip if CIF files already exist in the mode-specific results dir.
           b. Fetch receptor sequence from RCSB (longest chain = receptor).
           c. Write a Boltz-2 YAML input file in the mode-specific format.
           d. Run boltz predict.
           e. Copy output CIF files to the mode-specific CIF results directory.
           f. Record the result in the mode-specific prediction log CSV.
      6. Print a final summary of DONE / ERROR / SKIPPED counts.
    """
    args = parse_args()  # parse CLI arguments; defaults to mode=smiles, no limit

    # ── --write-results early exit ────────────────────────────────────────────
    if args.write_results:
        out = AFFINITY_RUN_DIR / "affinity_results.csv"
        write_results_csv(out)
        sys.exit(0)

    # ── --limit warning ───────────────────────────────────────────────────────
    # Print a prominently visible warning so nobody mistakes a limited test run
    # for a full production run.  Also written to the log file for the audit trail.
    if args.limit is not None:
        warning = (
            f"WARNING: --limit {args.limit} is set, "
            f"only processing first {args.limit} entries.  "
            f"Remove this flag for a full run."
        )
        print(warning)
        log("PREDICTOR", "WARNING", warning)

    # Fail early if the boltz binary cannot be found; no point continuing.
    # In --dry_run we only build YAML, so a missing binary must not block us.
    try:
        boltz_bin = find_boltz_bin(args.boltz_bin)
    except FileNotFoundError as e:
        if args.dry_run:
            boltz_bin = Path("boltz")  # placeholder; never invoked in dry-run
        else:
            print(f"ERROR: {e}", file=sys.stderr)
            sys.exit(1)

    # ── Route affinity modes to extracted pipeline runners ───────────────────
    if args.mode == "affinity_ppikb":
        run_ppikb_stage1(args, boltz_bin)
        return
    if args.mode == "affinity_modifications":
        run_affinity_modifications(args, boltz_bin)
        return
    if args.mode == "affinity_smiles":
        run_affinity_smiles(args, boltz_bin)
        return
    if args.mode == "affinity":
        print("=== STAGE 1: affinity_modifications ===")
        run_affinity_modifications(args, boltz_bin)
        print("\n=== STAGE 2: affinity_smiles ===")
        run_affinity_smiles(args, boltz_bin)
        # Results compilation reads Stage 2 prediction logs, which a dry run never
        # writes; skip it so a dry run doesn't clobber an existing results CSV.
        if not args.dry_run:
            write_results_csv(AFFINITY_RUN_DIR / "affinity_results.csv")
        return

    # ── smiles / modifications: path setup ───────────────────────────────────
    if args.mode == "modifications":
        outputs_dir     = Path(args.out_dir) if args.out_dir else SCRIPT_DIR / "boltz2_outputs"
        inputs_dir      = outputs_dir / "inputs"
        cif_results_dir = SCRIPT_DIR / "cif_results_modifications"
        log_csv_path    = SCRIPT_DIR / "prediction_log_modifications.csv"
        input_csv_path  = MODIFICATIONS_CSV_PATH
    else:
        outputs_dir     = Path(args.out_dir) if args.out_dir else SCRIPT_DIR / "boltz2_outputs"
        inputs_dir      = outputs_dir / "inputs"
        cif_results_dir = SCRIPT_DIR / "cif_results"
        log_csv_path    = SCRIPT_DIR / "prediction_log.csv"
        input_csv_path  = CSV_PATH

    inputs_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    cif_results_dir.mkdir(parents=True, exist_ok=True)
    log_csv_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Mode          : {args.mode}")
    print(f"Boltz binary  : {boltz_bin}")
    print(f"Input CSV     : {input_csv_path}")
    print(f"Outputs dir   : {outputs_dir}")
    print(f"CIF results   : {cif_results_dir}")
    print(f"Prediction log: {log_csv_path}")
    print(f"Text log      : {_log_path}\n")

    # ── Load entries from the appropriate CSV ─────────────────────────────────
    if args.mode == "modifications":
        entries = read_modifications_entries(input_csv_path, limit=args.limit)
    else:
        entries = read_ok_entries(CSV_PATH, limit=args.limit)

    total = len(entries)
    print(f"Found {total} OK entries in {input_csv_path}\n")

    counts = {"DONE": 0, "ERROR": 0, "SKIPPED": 0}

    for i, entry in enumerate(entries, 1):
        pdb_id           = entry["pdb"]
        binding_affinity = entry["binding_affinity"]

        print(f"[{i:02d}/{total:02d}] {pdb_id} ...", end=" ", flush=True)

        if already_predicted(pdb_id, cif_results_dir):
            print("SKIPPED")
            log(pdb_id, "SKIPPED", f"CIF files already present in {cif_results_dir.name}/")
            append_prediction_log(log_csv_path, pdb_id, "SKIPPED", binding_affinity, [], "")
            counts["SKIPPED"] += 1
            continue

        try:
            chains = fetch_fasta(pdb_id)
        except RuntimeError as e:
            print("ERROR")
            log(pdb_id, "ERROR", str(e))
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], str(e))
            counts["ERROR"] += 1
            time.sleep(0.1)
            continue

        time.sleep(0.1)

        if not chains:
            msg = "No chains returned from RCSB FASTA"
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
            counts["ERROR"] += 1
            continue

        receptor_chain_id = args.receptor_chain
        if receptor_chain_id:
            if receptor_chain_id not in chains:
                msg = (
                    f"--receptor-chain {receptor_chain_id!r} not found in FASTA "
                    f"(available: {', '.join(sorted(chains))})"
                )
                print("ERROR")
                log(pdb_id, "ERROR", msg)
                append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
                counts["ERROR"] += 1
                continue
            receptor_seq = chains[receptor_chain_id]["seq"]
        else:
            receptor_seq = get_receptor_sequence(chains)
            if not receptor_seq:
                msg = "Could not determine receptor sequence from FASTA"
                print("ERROR")
                log(pdb_id, "ERROR", msg)
                append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
                counts["ERROR"] += 1
                continue

        yaml_path = inputs_dir / f"{pdb_id}.yaml"
        try:
            if args.mode == "modifications":
                create_boltz2_yaml_modifications(
                    pdb_id,
                    receptor_seq,
                    entry["canonical_seq"],
                    entry["modifications"],
                    yaml_path,
                    use_msa_server=args.use_msa_server,
                )
            else:
                create_boltz2_yaml(pdb_id, receptor_seq, entry["smiles"], yaml_path,
                                   use_msa_server=args.use_msa_server)
        except Exception as e:
            msg = f"YAML creation failed: {e}"
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
            counts["ERROR"] += 1
            continue

        result = run_boltz(yaml_path, boltz_bin, outputs_dir,
                           use_msa_server=args.use_msa_server)
        if result.returncode != 0:
            snippet = result.stderr.strip()[-400:]
            msg = f"boltz exited {result.returncode}: {snippet}"
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg)
            counts["ERROR"] += 1
            continue

        cif_files = collect_cif_files(pdb_id, outputs_dir, cif_results_dir)
        scores = read_scores(pdb_id, outputs_dir)

        if cif_files:
            names = ", ".join(f.name for f in cif_files)
            print("DONE")
            log(pdb_id, "DONE", f"{cif_results_dir.name}: {names}")
            append_prediction_log(log_csv_path, pdb_id, "DONE", binding_affinity, cif_files, "", scores=scores)
            counts["DONE"] += 1
        else:
            msg = diagnose_boltz_failure(result)
            print("ERROR")
            log(pdb_id, "ERROR", msg)
            append_prediction_log(log_csv_path, pdb_id, "ERROR", binding_affinity, [], msg, scores=scores)
            counts["ERROR"] += 1

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'─' * 40}")
    print(f"DONE:    {counts['DONE']}")
    print(f"ERROR:   {counts['ERROR']}")
    print(f"SKIPPED: {counts['SKIPPED']}")
    print(f"Results saved to: {cif_results_dir}")


if __name__ == "__main__":
    main()
