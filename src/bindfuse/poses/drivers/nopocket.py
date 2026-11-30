#!/usr/bin/env python3
"""
predict_smiles_nopocket.py

Standalone Boltz-2 structure prediction for cyclic peptides using the SMILES
ligand representation ONLY, with NO pocket hint and NO modifications path.

WHY THIS SCRIPT EXISTS
----------------------
The existing pipeline (build_fasta_pipeline.py + predict_smiles_pocket.py) runs
the SMILES representation *combined* with extra machinery:
  - predict_smiles_pocket.py extracts a binding pocket from a Stage-1
    (modifications-mode) CIF and injects it into the YAML as a
    `constraints: [{pocket: {binder, contacts, max_distance}}]` block, plus a
    `properties: [{affinity}]` block.  That ties the run to a prior prediction.
  - build_fasta_pipeline.py also supports a "modifications" representation
    (peptide as a `protein` chain with `cyclic: true` + a `modifications` CCD
    list).  That path needs NCAA position bookkeeping the SMILES path does not.

This script strips all of that away.  For each PDB it:
  1. Detects the ring-closing bonds purely from the deposited mmCIF
     (detect_cyclization) and builds a cyclic SMILES (smiles_gen).
  2. Writes a minimal Boltz-2 YAML: one `protein` chain (the receptor, longest
     FASTA chain) + one `ligand` chain (the peptide as SMILES).  NO pocket,
     NO constraints, NO affinity block: pure blind structure prediction.
  3. Runs `boltz predict` and copies the resulting CIF(s) into
     <output-dir>/<PDB_ID>/.

MINIMUM INPUTS NEEDED FOR SMILES-ONLY PREDICTION (per PDB)
----------------------------------------------------------
  - The PDB ID (to fetch FASTA + mmCIF from RCSB).
  - A peptide-length hint (CPSet "Length") so detect_cyclization can pick the
    peptide chain when several short chains exist.  Optional; 0 works too.
Everything else (peptide sequence, NCAA identities, ring bonds, receptor
sequence) is derived at run time from RCSB.  No Stage-1 CIF, no pocket, no
pre-computed modifications list.

Usage:
    python predict_smiles_nopocket.py --input nopocket_input.csv
    python predict_smiles_nopocket.py --input nopocket_input.csv \
        --output-dir ./nopocket_predictions/ --resume
    python predict_smiles_nopocket.py --input nopocket_input.csv --boltz-bin /path/to/boltz
"""

# ── Critical import order: inject the 25+ missing NCAAs into p2smi FIRST ──────
# p2smi reads its amino-acid lookup tables at import time, and smiles_gen builds
# residue SMILES from those tables.  inject_missing_aas() must run before any of
# that machinery is exercised.  (smiles_gen also calls it on import, but we call
# it explicitly here to make the ordering contract obvious and self-contained.)
from ...smiles.extend_p2smi import inject_missing_aas
inject_missing_aas(verbose=False)

# ── Standard library ──────────────────────────────────────────────────────────
import argparse
import csv
import sys
from pathlib import Path

# ── Reuse the SMILES-generation stack, do not duplicate ──────────────────────
# detect_cyclization.process_entry : fetch FASTA + mmCIF, identify the peptide
#     chain, and detect ring-closing bonds (HT/SS/SCSC/SCNT/SCCT) from structure.
# smiles_gen : turn that detection result into a validated cyclic SMILES via
#     RDKit molecule assembly (_tokens_from_cif, _ring_bonds_from_det,
#     smiles_from_detect).
from ...smiles import cyclization as dc
from ...smiles import generate as sg

# ── Reuse the Boltz-2 plumbing from Boltz2_predictor.py, do not duplicate ────
# find_boltz_bin     : locate the boltz binary (local venv → PATH → error)
# fetch_fasta        : RCSB FASTA download with retry/backoff
# get_receptor_sequence : longest FASTA chain = receptor (peptide is the ligand)
# create_boltz2_yaml : write protein(A) + ligand(B, SMILES), msa: empty; the
#                      EXACT minimal SMILES YAML, with NO pocket/constraints.
# run_boltz          : subprocess wrapper for "boltz predict --override"
# collect_cif_files  : copy boltz output CIFs to a destination directory
# already_predicted  : True if CIFs already exist (used for --resume)
from ..predictor import (
    find_boltz_bin,
    fetch_fasta,
    get_receptor_sequence,
    create_boltz2_yaml,
    run_boltz,
    collect_cif_files,
    already_predicted,
)

SCRIPT_DIR: Path = Path(__file__).resolve().parent

# Co-crystallization solvents / non-residue ligands to strip from the CIF token
# stream before SMILES generation.  Identical to the set the affinity-smiles path
# uses in build_fasta_pipeline.py: these tokens appear in _atom_site but are not
# part of the peptide, so they must not become residues in the assembled SMILES.
NON_RESIDUES: set[str] = {
    'ACE', 'NH2', 'HOA', 'MPD', 'MOH', 'FMT', 'GOL',
    'MRZ', 'PL0', 'EDO', 'PEG', 'SO4', 'CL', 'NAG',
    'BME', 'DMS', 'IOD', 'BR', 'NO3', 'ZN', 'MG',
    'CA', 'NA', 'K', 'FE', 'CU', 'MN',
}

# Columns for the per-run status log.  One row per PDB processed.
RESULTS_COLUMNS: list[str] = [
    "PDB", "status", "p2smi_label", "smiles",
    "atom_count", "mol_weight", "cif_files", "error_message",
]


# ═══════════════════════════════════════════════════════════════════════════════
# Input / output helpers
# ═══════════════════════════════════════════════════════════════════════════════

def read_input(csv_path: Path) -> list[dict]:
    """Read the input CSV and return a list of {PDB, length} dicts.

    Only two fields matter for prediction: the PDB ID and the peptide-length
    hint (from the CPSet 'Length' column, surfaced here as 'Length').  Any other
    columns in the CSV (cyclization metadata, binding affinity, …) are ignored.
    A missing/blank length falls back to 0, which detect_cyclization accepts.
    """
    entries: list[dict] = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            row = {k.strip(): (v or "").strip() for k, v in row.items()}
            pdb = row.get("PDB", "").upper()
            if not pdb:
                continue
            length_raw = row.get("Length", "") or "0"
            try:
                length = int(length_raw)
            except ValueError:
                length = 0
            entries.append({"pdb": pdb, "length": length})
    return entries


def load_logged_pdbs(results_csv: Path) -> set[str]:
    """Return the set of PDB IDs already present in the results log.

    Used so a --resume run does not append duplicate SKIP rows for entries that
    were already recorded in a previous run.
    """
    if not results_csv.exists():
        return set()
    with open(results_csv, newline="") as f:
        return {row["PDB"].strip().upper() for row in csv.DictReader(f) if row.get("PDB")}


def append_result(results_csv: Path, row: dict) -> None:
    """Append one status row to the results log, writing the header if new."""
    write_header = not results_csv.exists()
    with open(results_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ═══════════════════════════════════════════════════════════════════════════════
# Step 1: Generate the cyclic SMILES for one peptide (no pocket, no mods)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_smiles(pdb_id: str, hint_length: int) -> tuple[str, str, dict]:
    """Detect cyclization from the mmCIF and build a validated cyclic SMILES.

    Mirrors the SMILES branch of build_fasta_pipeline.py's affinity pipeline,
    minus everything not needed for a SMILES-only structure run:

      1. detect_cyclization.process_entry: fetch FASTA + mmCIF, pick the peptide
         chain, detect the ring-closing bond(s).  Only single-bond cyclizations
         (HT / SS / SCSC / SCNT / SCCT) are p2smi-feasible; bicyclic/stapled
         peptides report p2smi_feasible != 'YES' and are rejected here.
      2. _tokens_from_cif: ordered CCD codes of the peptide chain.
      3. Strip NON_RESIDUES (solvents/ligands) and remap the ring-bond positions
         so they still point at the correct residues after the strip.
      4. _ring_bonds_from_det + smiles_from_detect: assemble + validate.

    Returns (smiles, p2smi_label, validation_dict).
    Raises RuntimeError with a human-readable reason on any failure.
    """
    # ── 1: structure-based cyclization detection ──────────────────────────────
    det = dc.process_entry({
        "PDB": pdb_id,
        "aminoacid_length": str(hint_length),
        "type": "",
    })
    label = det.get("p2smi_label", "UNKNOWN")
    if det.get("p2smi_feasible") != "YES":
        reason = det.get("detail") or f"not p2smi-feasible (label={label})"
        raise RuntimeError(f"cyclization not feasible for SMILES: {reason}")

    chain_id = det.get("peptide_chain", "")
    if not chain_id:
        raise RuntimeError("no peptide chain identified")

    # ── 2: ordered CCD tokens for the peptide chain ───────────────────────────
    raw_tokens = sg._tokens_from_cif(pdb_id, chain_id)
    if not raw_tokens:
        raise RuntimeError(f"no residue tokens parsed for chain {chain_id}")

    # ── 3: strip co-crystallization solvents/ligands; remap ring positions ────
    # Building a 1-based old→new position map lets the ring-closing bond indices
    # keep pointing at the right residues after non-residue tokens are removed.
    keep_flags = [t not in NON_RESIDUES for t in raw_tokens]
    old_to_new: dict[int, int] = {}
    new_idx = 0
    for old_idx, keep in enumerate(keep_flags):
        if keep:
            new_idx += 1
            old_to_new[old_idx + 1] = new_idx  # 1-based old → 1-based new
    tokens = [t for t, keep in zip(raw_tokens, keep_flags) if keep]
    if not tokens:
        raise RuntimeError("all residue tokens were stripped as non-residues")

    remapped_seq_pos = {
        k: old_to_new.get(v, v) for k, v in det.get("seq_pos", {}).items()
    }

    # ── 4: assemble the cyclic SMILES and validate it ─────────────────────────
    # Pre-compute ring_bonds against the FILTERED token list so smiles_from_detect
    # does not re-derive them from the unremapped seq_pos.
    ring_bonds = sg._ring_bonds_from_det(det, remapped_seq_pos, tokens)
    smiles, val = sg.smiles_from_detect(
        det, tokens,
        ring_bonds=ring_bonds,
        assign_stereo=True,
        pdb_id=pdb_id,
    )
    if not val.get("valid"):
        raise RuntimeError("invalid SMILES: " + "; ".join(val.get("errors", [])))

    return smiles, label, val


# ═══════════════════════════════════════════════════════════════════════════════
# Per-PDB orchestration
# ═══════════════════════════════════════════════════════════════════════════════

def process_pdb(
    pdb_id: str,
    hint_length: int,
    boltz_bin: Path,
    output_dir: Path,
    inputs_dir: Path,
    raw_dir: Path,
    resume: bool,
    already_logged: bool,
) -> tuple[str, dict]:
    """Run the full SMILES-only / no-pocket pipeline for one PDB.

    Returns (outcome, log_row) where outcome is one of "OK" | "ERROR" | "SKIP".
    The log_row is the dict to append to the results CSV (or None to skip
    appending, e.g. an already-logged SKIP).
    """
    cif_dest = output_dir / pdb_id

    # ── Resume guard: CIFs already present means this PDB is done ──────────────
    if resume and already_predicted(pdb_id, cif_dest):
        print(f"[{pdb_id}] SKIP: CIF already present in {cif_dest}")
        # Only log a SKIP row if this PDB is not already recorded, to avoid
        # piling up duplicate rows across repeated --resume runs.
        row = None if already_logged else {
            "PDB": pdb_id, "status": "SKIP", "p2smi_label": "",
            "smiles": "", "atom_count": "", "mol_weight": "",
            "cif_files": "", "error_message": "already predicted",
        }
        return "SKIP", row

    print(f"\n{'-' * 56}\n[{pdb_id}] starting (length hint={hint_length})")

    try:
        # ── Step 1: SMILES generation (detect cyclization → cyclic SMILES) ────
        smiles, label, val = generate_smiles(pdb_id, hint_length)
        print(f"[{pdb_id}] SMILES ({label}): {smiles[:70]}"
              f"{'...' if len(smiles) > 70 else ''}")

        # ── Step 2: receptor sequence = longest FASTA chain ───────────────────
        chains = fetch_fasta(pdb_id)
        receptor_seq = get_receptor_sequence(chains)
        if not receptor_seq:
            raise RuntimeError("could not determine receptor sequence from FASTA")
        print(f"[{pdb_id}] receptor: {len(receptor_seq)} aa")

        # ── Step 3: write the minimal SMILES YAML, NO pocket, NO constraints ─
        # create_boltz2_yaml writes exactly: protein(A)+ligand(B, SMILES),
        # msa: empty.  Nothing else is added here, so the run is a blind dock.
        yaml_path = inputs_dir / f"{pdb_id}.yaml"
        create_boltz2_yaml(pdb_id, receptor_seq, smiles, yaml_path)
        print(f"[{pdb_id}] YAML: {yaml_path.name}")

        # ── Step 4: run boltz predict ─────────────────────────────────────────
        result = run_boltz(yaml_path, boltz_bin, raw_dir)
        if result.returncode != 0:
            snippet = (result.stderr or "").strip()[-300:]
            raise RuntimeError(f"boltz exited {result.returncode}: {snippet}")

        # ── Step 5: collect CIF(s) into <output-dir>/<PDB_ID>/ ────────────────
        cif_files = collect_cif_files(pdb_id, raw_dir, cif_dest)
        if not cif_files:
            raise RuntimeError("boltz exited 0 but produced no CIF files")

        names = ";".join(p.name for p in cif_files)
        print(f"[{pdb_id}] OK: {names}")
        return "OK", {
            "PDB": pdb_id, "status": "OK", "p2smi_label": label,
            "smiles": smiles,
            "atom_count": val.get("num_atoms", ""),
            "mol_weight": val.get("mol_weight", ""),
            "cif_files": names, "error_message": "",
        }

    except Exception as exc:
        # Any failure (network, infeasible cyclization, bad SMILES, boltz error)
        # is caught so one PDB can never abort the whole batch.
        msg = str(exc)
        print(f"[{pdb_id}] ERROR: {msg}")
        return "ERROR", {
            "PDB": pdb_id, "status": "ERROR", "p2smi_label": "",
            "smiles": "", "atom_count": "", "mol_weight": "",
            "cif_files": "", "error_message": msg,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SMILES-only, no-pocket-hint Boltz-2 structure prediction "
                    "for cyclic peptides listed in a CSV of PDB IDs.",
    )
    p.add_argument(
        "--input", required=True, metavar="CSV",
        help="Input CSV with at least a 'PDB' column (and optional 'Length').",
    )
    p.add_argument(
        "--output-dir", default="./nopocket_predictions/", metavar="DIR",
        help="Directory for per-PDB CIF outputs (default: ./nopocket_predictions/).",
    )
    p.add_argument(
        "--boltz-bin", default=None, metavar="PATH",
        help="Path to the boltz binary (auto-detected if omitted).",
    )
    p.add_argument(
        "--resume", action="store_true",
        help="Skip PDB IDs whose CIF output already exists in the output dir.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    input_csv = Path(args.input).resolve()
    if not input_csv.exists():
        print(f"ERROR: input CSV not found: {input_csv}", file=sys.stderr)
        sys.exit(1)

    # Locate boltz up front so a missing binary fails fast and clearly.
    try:
        boltz_bin = find_boltz_bin(args.boltz_bin)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    output_dir = Path(args.output_dir).resolve()
    inputs_dir = output_dir / "_inputs"        # generated YAML files
    raw_dir = output_dir / "_boltz_raw"        # raw boltz output tree
    results_csv = output_dir / "nopocket_results.csv"

    # Create output directories once up front.
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    entries = read_input(input_csv)
    already_logged = load_logged_pdbs(results_csv)

    print(f"Input CSV    : {input_csv}")
    print(f"Output dir   : {output_dir}")
    print(f"Boltz binary : {boltz_bin}")
    print(f"Results log  : {results_csv}")
    print(f"Entries      : {len(entries)}")
    print(f"Resume       : {args.resume}")

    counts: dict[str, int] = {"OK": 0, "ERROR": 0, "SKIP": 0}

    for i, entry in enumerate(entries, 1):
        pdb_id = entry["pdb"]
        print(f"\n[{i}/{len(entries)}] {pdb_id}", end="")
        outcome, row = process_pdb(
            pdb_id, entry["length"], boltz_bin,
            output_dir, inputs_dir, raw_dir,
            args.resume, pdb_id in already_logged,
        )
        counts[outcome] = counts.get(outcome, 0) + 1
        if row is not None:
            append_result(results_csv, row)
            already_logged.add(pdb_id)

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'=' * 40}")
    print(f"OK:    {counts['OK']}")
    print(f"ERROR: {counts['ERROR']}")
    print(f"SKIP:  {counts['SKIP']}")
    print(f"Results: {results_csv}")
    print(f"CIFs:    {output_dir}/<PDB_ID>/")
    print(f"{'=' * 40}")


if __name__ == "__main__":
    main()
