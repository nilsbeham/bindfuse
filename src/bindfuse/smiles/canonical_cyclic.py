#!/usr/bin/env python3
"""
Process cyclic peptide PDB complexes through Boltz2 (canonical dataset).

PURPOSE
-------
This script is the prediction step for the CANONICAL cyclic-peptide dataset
(CPSet_dataset.csv, rows where Non-canonicala == 'C').  It:
  1. Reads CPSet_dataset.csv and filters to canonical ('C') entries.
  2. For each entry, fetches all protein-chain sequences from RCSB.
  3. Identifies which chain is the peptide (by matching the expected length
     from the CSV) and verifies its cyclisation via the RCSB entity API.
  4. Writes a Boltz2 YAML input file: all chains as protein entries, with
     the peptide chain tagged "cyclic: true" when confirmed.
  5. Runs "boltz predict" as a subprocess.
  6. Copies the resulting .cif and confidence JSON files into a structured
     output directory (canonical_predictions/prediction_results/{PDB}/)
     that matches what the consolidated RMSD evaluator (calculate_rmsd.py) expects.

The script is fully resumable: entries with existing CIF files are skipped.

Reads from:
  CPSet_dataset.csv  (positional arg)

Writes to:
  <out-dir>/boltz_results_{PDB}/:   raw boltz output
  <dest-dir>/{PDB}/:                organised CIF + JSON files
  canonical_predictions/process_log.txt:   timestamped log

Usage:
    python cyclic_peptide_canonical_boltz.py <path_to_CPSet_dataset.csv> [OPTIONS]

    --boltz-bin PATH   Path to the boltz binary. Auto-detected if omitted:
                       first looks for <script_dir>/boltz-env/bin/boltz,
                       then falls back to system PATH.
    --out-dir PATH     Directory for Boltz2 raw outputs.
                       Default: <script_dir>/canonical_predictions/boltz_outputs
    --dest-dir PATH    Directory where organised predictions are written.
                       Default: <script_dir>/canonical_predictions/prediction_results

On another machine: either activate the virtual environment that contains boltz
before running, or pass --boltz-bin pointing at the binary directly.

Hardware note: Boltz2 requires a CUDA-capable NVIDIA GPU for practical runtimes.
Running on CPU is possible but takes days per prediction.
"""

import argparse
import csv
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
import yaml

# ─── Path Resolution ─────────────────────────────────────────────────────────

# All default paths are relative to this script's own location so the script
# works unchanged when copied to another machine alongside its project folder.
SCRIPT_DIR = Path(__file__).resolve().parent


def find_boltz_bin(hint: str | None = None) -> Path:
    """Locate the boltz binary.

    Resolution order:
      1. --boltz-bin CLI argument (hint)
      2. <script_dir>/boltz-env/bin/boltz  (local venv next to this script)
      3. System PATH  (boltz is in an activated virtual environment)
    """
    if hint:
        p = Path(hint)
        if p.exists():
            return p
        raise FileNotFoundError(f"boltz binary not found at: {hint}")

    # Prefer the co-located virtual environment for a fully self-contained setup.
    local = SCRIPT_DIR / "boltz-env" / "bin" / "boltz"
    if local.exists():
        return local

    # Fall back to whatever 'boltz' is on the system PATH.
    which = shutil.which("boltz")
    if which:
        return Path(which)

    raise FileNotFoundError(
        "Cannot find the boltz binary.\n"
        "Options:\n"
        "  1. Activate the virtual environment:  source boltz-env/bin/activate\n"
        "  2. Pass the path explicitly:          --boltz-bin /path/to/boltz"
    )


# ─── CSV Parsing ─────────────────────────────────────────────────────────────

def read_cyclic_entries(csv_path: str) -> list[dict]:
    """Return entries where Non-canonicala == 'C'.

    'C' marks canonical amino-acid-only cyclic peptides.  Non-canonical entries
    ('NC') are handled by a separate script (build_fasta_pipeline.py /
    Boltz2_predictor.py) because they require SMILES generation first.
    """
    entries = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["Non-canonicala"].strip() == "C":
                entries.append({
                    "pdb": row["PDB"].strip(),
                    # Peptide length is used to identify which chain is the peptide
                    # when the FASTA contains both receptor and peptide chains.
                    "length": int(row["Length"].strip()),
                })
    return entries


# ─── RCSB Sequence Fetching ──────────────────────────────────────────────────

def fetch_fasta(pdb_id: str, max_retries: int = 3) -> dict[str, dict]:
    """Fetch the FASTA file for a PDB entry from RCSB.

    Makes an HTTP GET request to:
        https://www.rcsb.org/fasta/entry/{pdb_id}

    RCSB returns a plain-text FASTA file. Each record has:
      - A header line starting with '>' in the format:
            >{PDB_ID}_{entity_id}|Chain {auth_id}[auth {auth_id}]|{description}|{organism}
      - Followed by one or more lines of amino-acid sequence.

    Returns {auth_chain_id: {"seq": str, "entity_id": str, "description": str}}.
    Retries up to max_retries times with exponential back-off on network errors.
    """
    url = f"https://www.rcsb.org/fasta/entry/{pdb_id}"
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            return _parse_fasta(resp.text)
        except requests.RequestException as e:
            if attempt < max_retries - 1:
                # Exponential back-off: 1s, 2s, 4s before successive retries.
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"Failed to fetch FASTA for {pdb_id}: {e}") from e
    return {}


def _parse_fasta(fasta_text: str) -> dict[str, dict]:
    """Parse RCSB FASTA text into a chain dict.

    Returns {auth_chain_id: {"seq": str, "entity_id": str, "description": str}}.
    When multiple chains share an identical sequence (e.g. homo-dimers), RCSB
    lists them on one header line: 'Chains A,B[auth A,B]'; each chain gets its
    own entry in the returned dict with the same sequence data.
    """
    chains: dict[str, dict] = {}
    current_auth_ids: list[str] = []
    current_entity_id: str = ""
    current_description: str = ""
    current_seq_parts: list[str] = []

    def _flush() -> None:
        # Write the current accumulated sequence to the dict under every auth chain ID.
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
            _flush()
            parts = line[1:].split("|")
            # Entity ID: number after the last '_' in the first field (e.g. "1G9I_2" → "2")
            first = parts[0]
            current_entity_id = first.rsplit("_", 1)[-1] if "_" in first else ""
            # Description: third pipe-separated field (e.g. "ANTIBIOTIC PROTEIN EGLIN C")
            current_description = parts[2].strip() if len(parts) > 2 else ""
            current_auth_ids = _extract_auth_chain_ids(line)
            current_seq_parts = []
        else:
            current_seq_parts.append(line)

    _flush()
    return chains


def _extract_auth_chain_ids(header: str) -> list[str]:
    """Extract auth chain IDs from a RCSB FASTA header line.

    Handles:
      >1G9I_1|Chain A[auth A]|...           → ['A']
      >1E4W_1|Chains H,L[auth H,L]|...      → ['H', 'L']
      >1ABC_1|Chain B|Some protein|...       → ['B']  (no [auth …] block)
    """
    # Primary: extract IDs from the [auth ...] block (always present in modern RCSB).
    auth_match = re.search(r"\[auth ([^\]]+)\]", header)
    if auth_match:
        return [c.strip() for c in auth_match.group(1).split(",")]

    # Fallback: parse the 'Chain(s) X,Y' pattern before the first pipe.
    chain_match = re.search(r"Chains?\s+([A-Za-z][A-Za-z0-9,\s]*)", header)
    if chain_match:
        raw = chain_match.group(1).split("|")[0]
        return [c.strip() for c in raw.split(",") if c.strip()]

    return []


# ─── Cyclic Peptide Detection ─────────────────────────────────────────────────

def is_cyclic_entity(pdb_id: str, entity_id: str, description: str) -> bool:
    """Return True if the RCSB polymer entity is a cyclic chain.

    Verification is done via the RCSB polymer entity REST endpoint:
        https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id}/{entity_id}

    Checks in order (stops at first positive):
      1. Entity description (from FASTA header) contains the word 'cyclic'.
      2. entity_poly.type == 'cyclic-pseudo-peptide'  (explicit RCSB classification).
      3. entity_poly.nstd_linkage == 'Y'  (non-standard inter-residue bond present,
         which includes head-to-tail cyclization).

    Returns False if the API is unreachable or entity_id is missing.
    """
    # Fast path: description already says 'cyclic', so no API call needed.
    if "cyclic" in description.lower():
        return True

    if not entity_id:
        return False

    url = (
        f"https://data.rcsb.org/rest/v1/core/polymer_entity"
        f"/{pdb_id.lower()}/{entity_id}"
    )
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200:
            entity_poly = resp.json().get("entity_poly", {})
            # Explicit RCSB cyclisation type.
            if entity_poly.get("type", "").lower() == "cyclic-pseudo-peptide":
                return True
            # Non-standard linkage flag: covers head-to-tail and side-chain cyclisations.
            if entity_poly.get("nstd_linkage") == "Y":
                return True
    except Exception:
        pass

    return False


# ─── YAML Creation ────────────────────────────────────────────────────────────

def create_boltz_yaml(
    pdb_id: str,
    chains: dict[str, dict],   # {auth_id: {seq, entity_id, description}}
    peptide_length: int,
    output_path: Path,
) -> str:
    """Write a Boltz2 YAML input file. Returns a human-readable chain summary.

    Chain ordering in the YAML:
      - Non-peptide chains (receptor subunits) first, sorted longest-first.
      - Peptide chain last.
    New sequential chain labels (A, B, C, …) are assigned in that order.

    The 'cyclic: true' flag is added only when RCSB confirms cyclisation, not
    blindly based on the CSV column, to avoid incorrect cyclisation of receptor
    subunits that happen to be short.

    PyYAML settings:
      sort_keys=False   → preserve insertion order (version first)
      width=100000      → prevent wrapping of long amino-acid sequences
    """
    if not chains:
        raise ValueError(f"No chains found for {pdb_id}")

    # Identify the peptide candidate: chain whose length is closest to the CSV hint
    peptide_chain = min(
        chains,
        key=lambda c: abs(len(chains[c]["seq"]) - peptide_length),
    )
    candidate = chains[peptide_chain]

    # Verify cyclicity from RCSB; do not blindly trust the CSV column
    cyclic = is_cyclic_entity(pdb_id, candidate["entity_id"], candidate["description"])

    # Build chain order: protein chains first (longest first), peptide last
    non_peptide = sorted(
        [(c, d) for c, d in chains.items() if c != peptide_chain],
        key=lambda x: -len(x[1]["seq"]),
    )
    ordered = non_peptide + [(peptide_chain, candidate)]

    sequences = []
    summary_parts = []
    for new_id, (orig_id, data) in zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", ordered):
        is_peptide = orig_id == peptide_chain
        entry: dict = {"id": new_id, "sequence": data["seq"]}
        if is_peptide and cyclic:
            entry["cyclic"] = True
        # Disable multiple sequence alignment for all chains, not needed for this
        # benchmark and significantly speeds up prediction.
        entry["msa"] = "empty"
        sequences.append({"protein": entry})

        tag = f", cyclic={cyclic}" if is_peptide else ""
        summary_parts.append(f"{new_id}(orig {orig_id}, {len(data['seq'])}aa{tag})")

    doc = {"version": 1, "sequences": sequences}
    with open(output_path, "w") as f:
        yaml.dump(
            doc, f,
            default_flow_style=False,
            sort_keys=False,
            allow_unicode=True,
            width=100000,   # prevent PyYAML from wrapping long sequences
        )

    return ", ".join(summary_parts)


# ─── Boltz Prediction ─────────────────────────────────────────────────────────

def run_boltz(
    yaml_path: Path,
    boltz_bin: Path,
    outputs_dir: Path,
) -> subprocess.CompletedProcess:
    """Run 'boltz predict' as a subprocess and return its result.

    --override lets boltz replace an existing output directory, making the
    script safe to re-run after a partial failure.
    stdout and stderr are captured so the caller can log them on error.
    """
    cmd = [
        str(boltz_bin), "predict", str(yaml_path),
        "--out_dir", str(outputs_dir),
        "--override",
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


# ─── CIF Collection ───────────────────────────────────────────────────────────

def collect_cif_files(pdb_id: str, outputs_dir: Path, dest_dir: Path) -> list[Path]:
    """Copy CIF and confidence JSON files from the boltz output directory to
    dest_dir / pdb_id /, organised to match the structure expected by
    calculate_rmsd.py:

        canonical_predictions/prediction_results/{PDB}/{PDB}_model_0.cif
        canonical_predictions/prediction_results/{PDB}/confidence_{PDB}_model_0.json

    Returns the list of destination paths that were written.
    """
    # Navigate the boltz-specific nested output layout.
    pred_dir = outputs_dir / f"boltz_results_{pdb_id}" / "predictions" / pdb_id
    if not pred_dir.exists():
        # boltz may have silently failed; return empty list for the caller to handle.
        return []
    # Create the per-PDB subdirectory in the organised destination.
    pdb_dest = dest_dir / pdb_id
    pdb_dest.mkdir(parents=True, exist_ok=True)
    copied = []
    for cif in pred_dir.glob("*.cif"):
        dest = pdb_dest / cif.name
        shutil.copy2(cif, dest)
        copied.append(dest)
    for json_file in pred_dir.glob("confidence_*.json"):
        dest = pdb_dest / json_file.name
        shutil.copy2(json_file, dest)
        copied.append(dest)
    return copied


# ─── Resumability ─────────────────────────────────────────────────────────────

def already_predicted(pdb_id: str, outputs_dir: Path) -> bool:
    """Return True if a completed prediction (CIF file) already exists.

    Checks the boltz raw output directory, not dest_dir, so the check is
    valid even when dest_dir is on a remote sshfs mount that may be slow.
    """
    pred_dir = outputs_dir / f"boltz_results_{pdb_id}" / "predictions" / pdb_id
    return pred_dir.exists() and any(pred_dir.glob("*.cif"))


# ─── Logging ─────────────────────────────────────────────────────────────────

# Log file lives inside canonical_predictions/ alongside the outputs.
_log_path: Path = SCRIPT_DIR / "canonical_predictions" / "process_log.txt"


def log(pdb_id: str, status: str, message: str = "") -> None:
    """Append one line to process_log.txt and print it.

    Format: YYYY-MM-DD HH:MM:SS | PDB_ID   | STATUS     | message

    Status values:
      DONE:      prediction succeeded and CIF was copied to prediction_results/
      SKIPPED:   a CIF already existed; this entry was not re-run
      ERROR:     something failed (details in message); script continues
      WARNING:   boltz exited 0 but no CIF was found in the output
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{timestamp} | {pdb_id:<8} | {status:<10} | {message}"
    print(line)
    with open(_log_path, "a") as f:
        f.write(line + "\n")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(
        description=(
            "Run Boltz2 predictions for cyclic-peptide complexes "
            "listed in CPSet_dataset.csv."
        )
    )
    p.add_argument(
        "--boltz-bin",
        default=None,
        metavar="PATH",
        help=(
            "Path to the boltz binary. "
            "Auto-detected if omitted (local venv, then system PATH)."
        ),
    )
    p.add_argument(
        "--out-dir",
        default=None,
        metavar="PATH",
        help="Directory for Boltz2 outputs (default: <script_dir>/canonical_predictions/boltz_outputs).",
    )
    p.add_argument(
        "--dest-dir",
        default=None,
        metavar="PATH",
        help=(
            "Directory where CIF files are copied after each prediction. "
            "Defaults to <script_dir>/canonical_predictions/prediction_results. "
            "Set this to an sshfs mount point to save directly to a remote machine."
        ),
    )
    return p.parse_args()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    """Orchestrate the full prediction pipeline.

    For each canonical cyclic peptide entry in CPSet_dataset.csv:
      1. Skip if a completed prediction already exists (resumability).
      2. Fetch all protein sequences for this PDB from RCSB.
      3. Build a Boltz2 YAML input (identify peptide chain, check cyclisation).
      4. Run boltz predict.
      5. Copy output CIF + confidence JSON files to dest_dir/{PDB}/.
      6. Log the result.
    """
    args = parse_args()

    # Fail early and clearly if the boltz binary cannot be found.
    try:
        boltz_bin = find_boltz_bin(args.boltz_bin)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    csv_path = SCRIPT_DIR / "CPSet_dataset.csv"
    if not csv_path.exists():
        print(f"ERROR: CPSet_dataset.csv not found at {csv_path}", file=sys.stderr)
        sys.exit(1)

    # Directory layout:
    #   outputs_dir/:    raw boltz output (can be deleted once CIFs are copied)
    #   dest_dir/:       organised CIF + JSON files (consumed by calculate_rmsd.py, the
    #                    single consolidated RMSD evaluator)
    #   inputs_dir/:     per-PDB YAML inputs (human-readable, useful for debugging)
    outputs_dir = Path(args.out_dir)   if args.out_dir   else SCRIPT_DIR / "canonical_predictions" / "boltz_outputs"
    dest_dir    = Path(args.dest_dir)  if args.dest_dir  else SCRIPT_DIR / "canonical_predictions" / "prediction_results"
    inputs_dir  = SCRIPT_DIR / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    print(f"Boltz binary : {boltz_bin}")
    print(f"Outputs dir  : {outputs_dir}")
    print(f"CIF dest     : {dest_dir}")
    print(f"Log file     : {_log_path}\n")

    entries = read_cyclic_entries(csv_path)
    print(f"Found {len(entries)} 'C' entries in {csv_path}\n")

    for i, entry in enumerate(entries, 1):
        pdb_id        = entry["pdb"]
        peptide_length = entry["length"]
        print(f"\n[{i}/{len(entries)}] {pdb_id}  (peptide length hint from CSV: {peptide_length}aa)")

        # ── Guard: skip if already done (re-run safety) ───────────────────────
        if already_predicted(pdb_id, outputs_dir):
            log(pdb_id, "SKIPPED", "CIF files already present in outputs/")
            continue

        # 1. Fetch sequences from RCSB
        try:
            chains = fetch_fasta(pdb_id)
        except RuntimeError as e:
            log(pdb_id, "ERROR", str(e))
            continue

        if not chains:
            log(pdb_id, "ERROR", "No chains returned from RCSB FASTA")
            continue

        # 2. Create Boltz2 YAML (cyclic flag determined by RCSB entity API)
        yaml_path = inputs_dir / f"{pdb_id}.yaml"
        try:
            chain_summary = create_boltz_yaml(pdb_id, chains, peptide_length, yaml_path)
        except Exception as e:
            log(pdb_id, "ERROR", f"YAML creation failed: {e}")
            continue
        print(f"  YAML: {chain_summary}")

        # 3. Run Boltz2
        print(f"  Running Boltz2...")
        result = run_boltz(yaml_path, boltz_bin, outputs_dir)
        if result.returncode != 0:
            # Include the last 400 chars of stderr to show the proximate cause.
            snippet = result.stderr.strip()[-400:]
            log(pdb_id, "ERROR", f"boltz exited {result.returncode}: {snippet}")
            continue

        # 4. Copy CIF files to dest_dir
        cif_files = collect_cif_files(pdb_id, outputs_dir, dest_dir)
        if cif_files:
            names = ", ".join(f.name for f in cif_files)
            log(pdb_id, "DONE", f"prediction_results: {names}")
        else:
            log(pdb_id, "WARNING", "Prediction succeeded but no CIF files found in output")


if __name__ == "__main__":
    main()
