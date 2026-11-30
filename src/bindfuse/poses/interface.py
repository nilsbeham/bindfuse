#!/usr/bin/env python3
"""
detect_interface.py

For every cyclic-peptide / receptor complex in CPSet_dataset.csv, work out how
many protein chains the peptide actually binds and classify the binding mode so
the prediction pipeline knows whether a single-chain receptor is a faithful
description of the binding site.

The question we are really answering for each PDB is:

    "Does this peptide need more than one protein chain to describe its
     binding site?"

Approach (see the module-level constants for the tunables):

  1. Fetch the RCSB FASTA.  Chains that share an entity_id are byte-identical
     copies, which gives us copy/identity grouping for free.  The peptide is the
     entity whose chain length is closest to the CSV 'Length' column (the same
     heuristic build_fasta_pipeline.py uses); every other polymer entity is a
     receptor.  The "known receptor sequence" the rest of the pipeline uses is
     the longest receptor chain (matching Boltz2_predictor.get_receptor_sequence).

  2. Download the experimental structure to experimental_structures/{PDB}.pdb
     exactly the way build_fasta_pipeline.py / calculate_rmsd.py do (.pdb, with a
     .cif fallback) and parse it with BioPython.

  3. Detect contacts geometrically.  A receptor chain is "engaged" by a peptide
     copy when enough distinct peptide residues have a heavy atom within the
     contact threshold of that chain (and the chain accounts for a meaningful
     share of the peptide's contacts).  The two filters keep incidental crystal
     packing contacts from masquerading as a binding interface.

  4. Decide homo vs hetero among engaged chains with BioPython sequence
     alignment, and classify:
        SINGLE_CHAIN    one peptide, one receptor copy, one engaged chain
        MULTI_COPY      each peptide binds a single chain, but there are
                        multiple peptide and/or receptor copies
        INTERFACE_HOMO  peptide bridges >=2 identical chains -> needs both
        HETEROCOMPLEX   peptide bridges >=2 different proteins -> out of scope

Usage:
    python detect_interface.py                       # all CPSet entries
    python detect_interface.py --pdb 3AVN            # single entry, debug output
    python detect_interface.py --test               # the 5 known verification cases
    python detect_interface.py --threshold 4.0      # tune the contact cutoff (A)
    python detect_interface.py --limit 20           # first N entries
"""

import argparse
import csv
import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter, Retry

from Bio.PDB import PDBParser, MMCIFParser, NeighborSearch
from Bio.PDB.PDBExceptions import PDBConstructionWarning
from Bio.Align import PairwiseAligner
from Bio.Data.PDBData import protein_letters_3to1

warnings.simplefilter("ignore", PDBConstructionWarning)

# ── Paths ─────────────────────────────────────────────────────────────────────

SCRIPT_DIR  = Path(__file__).resolve().parent
CSV_IN      = SCRIPT_DIR / "CPSet_dataset.csv"
RESULTS_CSV = SCRIPT_DIR / "detect_interface_results.csv"
EXP_DIR     = SCRIPT_DIR / "experimental_structures"
EXP_DIR.mkdir(exist_ok=True)

RESULTS_COLUMNS = [
    "pdb_id",
    "classification",
    "in_scope_single_chain",
    "boltz_action",
    "n_protein_chains",
    "n_peptide_copies",
    "max_chains_contacted",
    "peptide_chain_ids",
    "receptor_chain_ids",
    "engaged_chain_ids",
    "n_receptor_chains_for_boltz",
    "receptor_sequences_json",
    "threshold_A",
    "detail",
]

# ── Tunables ────────────────────────────────────────────────────────────────

DEFAULT_THRESHOLD      = 4.5   # heavy-atom contact cutoff in Angstrom
MIN_INTERFACE_RESIDUES = 2     # distinct peptide residues a chain needs to count
INTERFACE_FRACTION     = 0.15  # ...and >= this share of the peptide's contacts
HOMO_IDENTITY          = 0.90  # seq identity above which two chains are "the same"

# Residue names that are present inside polymer chains but are not part of the
# protein we want to treat as receptor surface (solvent only; ligands and ions
# are left in because they can be a legitimate part of the binding pocket).
SOLVENT = {"HOH", "WAT", "DOD", "H2O"}

# ── HTTP session ──────────────────────────────────────────────────────────────

def _make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

SESSION = _make_session()

# ── FASTA fetch / parse (same conventions as the rest of the pipeline) ────────

def fetch_fasta(pdb_id: str) -> dict[str, dict]:
    """Return {auth_chain_id: {"seq": str, "entity_id": str}} for a PDB entry."""
    url = f"https://www.rcsb.org/fasta/entry/{pdb_id.upper()}/display"
    resp = SESSION.get(url, timeout=30)
    resp.raise_for_status()
    time.sleep(0.1)
    return _parse_fasta(resp.text)


def _parse_fasta(text: str) -> dict[str, dict]:
    chains: dict[str, dict] = {}
    cur_ids: list[str] = []
    cur_entity = ""
    cur_seq_parts: list[str] = []

    def _flush():
        if cur_ids and cur_seq_parts:
            seq = "".join(cur_seq_parts)
            for aid in cur_ids:
                chains[aid] = {"seq": seq, "entity_id": cur_entity}

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            _flush()
            parts = line[1:].split("|")
            first = parts[0]
            cur_entity = first.rsplit("_", 1)[-1] if "_" in first else ""
            cur_ids = _extract_auth_chain_ids(line)
            cur_seq_parts = []
        else:
            cur_seq_parts.append(line)
    _flush()
    return chains


def _extract_auth_chain_ids(header: str) -> list[str]:
    """Return the list of auth chain ids from an RCSB FASTA header.

    The chains field can mix annotated and unannotated entries, e.g.
    'Chains A, B[auth X]' means label chain A keeps auth id 'A' while label
    chain B has auth id 'X'.  Each comma-separated token is parsed on its own:
    use the [auth ...] id when present, otherwise the leading label id.
    """
    import re
    body = header[1:] if header.startswith(">") else header
    parts = body.split("|")
    chain_field = parts[1] if len(parts) >= 2 else body
    m = re.match(r"\s*Chains?\s+(.*)", chain_field)
    if not m:
        return []
    ids: list[str] = []
    for tok in m.group(1).split(","):
        tok = tok.strip()
        if not tok:
            continue
        auth = re.search(r"\[auth\s+([^\]]+)\]", tok)
        if auth:
            ids.append(auth.group(1).strip())
        else:
            lead = tok.split("[")[0].strip()
            if lead:
                ids.append(lead)
    return ids

# ── Structure download (mirrors build_fasta_pipeline.download_experimental) ───

def fetch_structure(pdb_id: str):
    """Download {PDB}.pdb (fallback {PDB}.cif) into experimental_structures/ and
    return a parsed BioPython Structure.  Files already on disk are reused."""
    pdb_id = pdb_id.upper()
    pdb_path = EXP_DIR / f"{pdb_id}.pdb"
    cif_path = EXP_DIR / f"{pdb_id}.cif"

    if not pdb_path.exists() and not cif_path.exists():
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        r = SESSION.get(url, timeout=60)
        if r.status_code == 200 and r.text.lstrip().startswith(("HEADER", "ATOM", "REMARK", "CRYST")):
            pdb_path.write_text(r.text)
        else:
            # No PDB-format file (often a large/complex assembly), so fall back to CIF.
            url = f"https://files.rcsb.org/download/{pdb_id}.cif"
            r = SESSION.get(url, timeout=60)
            r.raise_for_status()
            cif_path.write_text(r.text)
        time.sleep(0.1)

    if pdb_path.exists():
        return PDBParser(QUIET=True).get_structure(pdb_id, str(pdb_path))
    return MMCIFParser(QUIET=True).get_structure(pdb_id, str(cif_path))

# ── Sequence helpers ──────────────────────────────────────────────────────────

_ALIGNER = PairwiseAligner()
_ALIGNER.mode = "global"
_ALIGNER.match_score = 1
_ALIGNER.mismatch_score = 0
_ALIGNER.open_gap_score = -1
_ALIGNER.extend_gap_score = -0.5


def seq_identity(a: str, b: str) -> float:
    """Fraction of identical residues over the shorter sequence (0..1)."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    aln = _ALIGNER.align(a, b)[0]
    matches = 0
    for (s1, e1), (s2, e2) in zip(*aln.aligned):
        for i in range(e1 - s1):
            if a[s1 + i] == b[s2 + i]:
                matches += 1
    return matches / min(len(a), len(b))


def chain_sequence(chain) -> str:
    """One-letter sequence of a structure chain (non-standard residues -> 'X')."""
    letters = []
    for res in chain:
        if res.id[0] != " ":           # HETATM / water
            if res.resname.upper() in SOLVENT:
                continue
        if "CA" not in res:            # not an amino-acid-like residue
            continue
        letters.append(protein_letters_3to1.get(res.resname.upper(), "X"))
    return "".join(letters)

# ── Atom helpers ──────────────────────────────────────────────────────────────

def is_heavy(atom) -> bool:
    el = (atom.element or "").strip().upper()
    if el in ("H", "D"):
        return False
    if not el and atom.get_name().strip().startswith(("H", "D")):
        return False
    return True


def chain_heavy_atoms(chain) -> list:
    atoms = []
    for res in chain:
        if res.id[0] != " " and res.resname.upper() in SOLVENT:
            continue
        for atom in res:
            if is_heavy(atom):
                atoms.append(atom)
    return atoms

# ── Chain bookkeeping ─────────────────────────────────────────────────────────

@dataclass
class ChainInfo:
    chain_id:  str
    entity_id: str
    seq:       str            # full FASTA sequence (preferred) or structure-derived
    is_peptide: bool = False
    engaged_by: set = field(default_factory=set)   # peptide chain ids that engage it


def classify_chains(fasta: dict[str, dict], hint_len: int) -> tuple[dict, list, list]:
    """Split FASTA chains into peptide copies and receptor chains.

    Returns (chain_info_by_id, peptide_ids, receptor_ids).
    """
    if not fasta:
        return {}, [], []

    # If every chain belongs to one entity, there is no separate peptide polymer:
    # the "peptide" is a non-polymer ligand (peptidomimetic CCD), which the
    # polymer-based pipeline cannot represent.  Treat all chains as receptor and
    # leave peptide_ids empty so process_entry can report this precisely.
    distinct_entities = {d["entity_id"] for d in fasta.values()}
    if len(distinct_entities) <= 1:
        info = {cid: ChainInfo(cid, d["entity_id"], d["seq"], is_peptide=False)
                for cid, d in fasta.items()}
        return info, [], sorted(fasta)

    # Peptide entity = entity of the chain whose length is closest to the hint.
    peptide_chain = min(fasta, key=lambda c: abs(len(fasta[c]["seq"]) - hint_len))
    peptide_entity = fasta[peptide_chain]["entity_id"]

    info: dict[str, ChainInfo] = {}
    peptide_ids, receptor_ids = [], []
    for cid, d in fasta.items():
        is_pep = d["entity_id"] == peptide_entity
        info[cid] = ChainInfo(cid, d["entity_id"], d["seq"], is_peptide=is_pep)
        (peptide_ids if is_pep else receptor_ids).append(cid)
    return info, sorted(peptide_ids), sorted(receptor_ids)

# ── Contact detection ─────────────────────────────────────────────────────────

def engaged_chains_for_peptide(
    pep_chain,
    receptor_ids: list[str],
    neighbor_search: NeighborSearch,
    threshold: float,
    min_res: int,
    min_frac: float,
    debug: bool = False,
) -> dict[str, int]:
    """For one peptide chain, return {receptor_chain_id: n_contacting_pep_residues}
    restricted to chains that pass the engagement filters."""
    receptor_set = set(receptor_ids)
    # receptor_chain_id -> set of peptide residue ids in contact
    contacts: dict[str, set] = {}
    for res in pep_chain:
        if res.id[0] != " " and res.resname.upper() in SOLVENT:
            continue
        rid = res.id
        for atom in res:
            if not is_heavy(atom):
                continue
            for hit in neighbor_search.search(atom.coord, threshold, level="A"):
                cid = hit.get_parent().get_parent().id
                if cid in receptor_set:
                    contacts.setdefault(cid, set()).add(rid)

    if not contacts:
        return {}

    total_res = len({rid for s in contacts.values() for rid in s})
    counts = {cid: len(s) for cid, s in contacts.items()}

    if debug:
        for cid in sorted(counts, key=counts.get, reverse=True):
            print(f"      receptor {cid}: {counts[cid]} contacting peptide residues "
                  f"(of {total_res} total, {counts[cid]/total_res:.0%})")

    engaged = {
        cid: n for cid, n in counts.items()
        if n >= min_res and n >= min_frac * total_res
    }
    # Always keep the dominant chain even if it just missed the fraction gate
    # (e.g. a tiny peptide where the absolute count is what matters).
    if not engaged and counts:
        top = max(counts, key=counts.get)
        if counts[top] >= 1:
            engaged = {top: counts[top]}
    return engaged

# ── Per-entry processing ───────────────────────────────────────────────────────

def _empty_result(pdb_id: str, threshold: float, classification: str, detail: str) -> dict:
    return {
        "pdb_id": pdb_id,
        "classification": classification,
        "in_scope_single_chain": "",
        "boltz_action": "SKIP" if classification == "ERROR" else "",
        "n_protein_chains": 0,
        "n_peptide_copies": 0,
        "max_chains_contacted": 0,
        "peptide_chain_ids": "",
        "receptor_chain_ids": "",
        "engaged_chain_ids": "",
        "n_receptor_chains_for_boltz": 0,
        "receptor_sequences_json": "[]",
        "threshold_A": threshold,
        "detail": detail,
    }


def process_entry(entry: dict, threshold: float, min_res: int,
                  min_frac: float, debug: bool = False) -> dict:
    pdb_id   = entry["PDB"].strip().upper()
    hint_len = int(entry.get("Length", "0") or 0)

    # ── FASTA → chain roles ───────────────────────────────────────────────────
    try:
        fasta = fetch_fasta(pdb_id)
    except Exception as e:
        return _empty_result(pdb_id, threshold, "ERROR", f"FASTA fetch failed: {e}")
    if not fasta:
        return _empty_result(pdb_id, threshold, "ERROR", "No chains in FASTA")

    info, peptide_ids, receptor_ids = classify_chains(fasta, hint_len)
    if debug:
        print(f"  hint_len={hint_len}")
        print(f"  peptide chains : {peptide_ids} "
              f"(len {len(fasta[peptide_ids[0]]['seq']) if peptide_ids else '?'})")
        print(f"  receptor chains: {receptor_ids}")

    if not receptor_ids:
        return _empty_result(pdb_id, threshold, "ERROR", "No receptor (protein) chain found")

    # ── Structure ─────────────────────────────────────────────────────────────
    try:
        structure = fetch_structure(pdb_id)
    except Exception as e:
        return _empty_result(pdb_id, threshold, "ERROR", f"Structure fetch failed: {e}")

    try:
        model = next(structure.get_models())
    except StopIteration:
        return _empty_result(pdb_id, threshold, "ERROR", "Empty structure (no models)")

    present = {ch.id for ch in model}
    receptor_present = [c for c in receptor_ids if c in present]
    peptide_present  = [c for c in peptide_ids if c in present]

    if not peptide_present:
        if peptide_ids:
            # FASTA had a peptide entity but its auth ids don't line up with the
            # structure (rare), so guess the peptide from structure by length.
            cand = sorted(
                (ch for ch in model if ch.id not in set(receptor_present)),
                key=lambda ch: abs(len(chain_sequence(ch)) - hint_len),
            )
            peptide_present = [cand[0].id] if cand else []
        if not peptide_present:
            # No separate peptide polymer at all (single-entity structure): the
            # peptide is a non-polymer ligand the polymer pipeline can't model.
            n = len(receptor_present)
            return _empty_result(
                pdb_id, threshold, "ERROR",
                f"peptide is not a separate polymer chain (likely a non-polymer "
                f"ligand); {n} receptor chain(s) present, outside polymer pipeline")
    if not receptor_present:
        return _empty_result(pdb_id, threshold, "ERROR",
                             "Could not match receptor FASTA chains to structure chains")

    # ── NeighborSearch over all receptor heavy atoms ───────────────────────────
    recep_atoms = []
    for cid in receptor_present:
        recep_atoms.extend(chain_heavy_atoms(model[cid]))
    if not recep_atoms:
        return _empty_result(pdb_id, threshold, "ERROR", "No receptor atoms in structure")
    ns = NeighborSearch(recep_atoms)

    # ── Contacts per peptide copy ──────────────────────────────────────────────
    per_copy_engaged: dict[str, dict[str, int]] = {}
    for pid in peptide_present:
        if debug:
            print(f"    peptide copy {pid}:")
        eng = engaged_chains_for_peptide(
            model[pid], receptor_present, ns, threshold, min_res, min_frac, debug=debug
        )
        per_copy_engaged[pid] = eng
        for cid in eng:
            info[cid].engaged_by.add(pid)

    max_chains = max((len(e) for e in per_copy_engaged.values()), default=0)
    union_engaged = sorted({cid for e in per_copy_engaged.values() for cid in e})

    # Representative copy = the one engaging the most chains (defines the mode).
    rep_pid = max(per_copy_engaged, key=lambda p: len(per_copy_engaged[p]))
    rep_engaged = sorted(per_copy_engaged[rep_pid])

    # Helper: full sequence for a receptor chain (FASTA preferred, else structure).
    def receptor_seq(cid: str) -> str:
        if cid in fasta:
            return fasta[cid]["seq"]
        return chain_sequence(model[cid])

    # ── Homo/hetero among the representative copy's engaged chains ─────────────
    def all_same(chain_ids: list[str]) -> bool:
        seqs = [receptor_seq(c) for c in chain_ids]
        for i in range(len(seqs)):
            for j in range(i + 1, len(seqs)):
                if seq_identity(seqs[i], seqs[j]) < HOMO_IDENTITY:
                    return False
        return True

    # ── Classify ───────────────────────────────────────────────────────────────
    n_recep   = len(receptor_present)
    n_copies  = len(peptide_present)

    if max_chains >= 2:
        if all_same(rep_engaged):
            classification = "INTERFACE_HOMO"
            in_scope = False
            action = "MULTI_CHAIN"
            boltz_chains = rep_engaged            # both copies, identical seq
            detail = (f"peptide {rep_pid} bridges identical chains {rep_engaged} "
                      f"(needs multi-chain input)")
        else:
            classification = "HETEROCOMPLEX"
            in_scope = False
            action = "SKIP"
            boltz_chains = rep_engaged
            detail = (f"peptide {rep_pid} bridges distinct proteins {rep_engaged} "
                      f"(out of scope)")
    else:
        # peptide engages a single chain (per copy)
        engaged_one = union_engaged[:1] if union_engaged else receptor_present[:1]
        if n_copies == 1 and n_recep == 1:
            classification = "SINGLE_CHAIN"
            detail = "single peptide on a single receptor chain"
        else:
            classification = "MULTI_COPY"
            detail = (f"{n_copies} peptide copies, {n_recep} receptor chains; "
                      f"each peptide binds one chain (copy-aware RMSD needed)")
        in_scope = True
        action = "KEEP_SINGLE"
        boltz_chains = engaged_one

    # Deduplicate boltz receptor chains only for the single-chain case; for an
    # INTERFACE_HOMO we deliberately keep one entry per chain so Boltz builds both.
    if classification in ("SINGLE_CHAIN", "MULTI_COPY"):
        seqs_for_boltz = [receptor_seq(boltz_chains[0])] if boltz_chains else []
    else:
        seqs_for_boltz = [receptor_seq(c) for c in boltz_chains]

    return {
        "pdb_id": pdb_id,
        "classification": classification,
        "in_scope_single_chain": str(in_scope),
        "boltz_action": action,
        "n_protein_chains": n_recep,
        "n_peptide_copies": n_copies,
        "max_chains_contacted": max_chains,
        "peptide_chain_ids": ",".join(peptide_present),
        "receptor_chain_ids": ",".join(receptor_present),
        "engaged_chain_ids": ",".join(boltz_chains),
        "n_receptor_chains_for_boltz": len(seqs_for_boltz),
        "receptor_sequences_json": json.dumps(seqs_for_boltz),
        "threshold_A": threshold,
        "detail": detail,
    }

# ── Resumability ───────────────────────────────────────────────────────────────

def load_existing_results() -> set[str]:
    if not RESULTS_CSV.exists():
        return set()
    with open(RESULTS_CSV, newline="") as f:
        return {row["pdb_id"].strip().upper() for row in csv.DictReader(f)}


def append_result(row: dict) -> None:
    write_header = not RESULTS_CSV.exists()
    with open(RESULTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow(row)

# ── Test mode ──────────────────────────────────────────────────────────────────

TEST_CASES = [
    ("1BCK", "SINGLE_CHAIN"),
    ("4IB5", "MULTI_COPY"),
    ("7K2F", "MULTI_COPY"),
    ("3AVN", "INTERFACE_HOMO"),
    ("5W5U", "HETEROCOMPLEX"),
]


def run_test_cases(entries_by_pdb: dict[str, dict], threshold: float,
                   min_res: int, min_frac: float) -> None:
    print("=" * 70)
    print("TEST MODE: 5 verification cases with debug output")
    print("=" * 70)
    n_pass = 0
    for pdb_id, expected in TEST_CASES:
        entry = entries_by_pdb.get(pdb_id)
        print(f"\n{'─' * 70}")
        print(f"PDB: {pdb_id}   expected: {expected}")
        print(f"{'─' * 70}")
        if entry is None:
            print("  NOT FOUND in CSV, skipping")
            continue
        result = process_entry(entry, threshold, min_res, min_frac, debug=True)
        got = result["classification"]
        ok = "✓ PASS" if got == expected else "✗ FAIL"
        if got == expected:
            n_pass += 1
        print(f"  → classification={got}  in_scope={result['in_scope_single_chain']}  "
              f"action={result['boltz_action']}  {ok}")
        print(f"    detail: {result['detail']}")
        print(f"    receptor chains for boltz: {result['n_receptor_chains_for_boltz']}")
    print(f"\n{'=' * 70}")
    print(f"RESULT: {n_pass}/{len(TEST_CASES)} cases match expected classification")
    print("=" * 70)

# ── Summary ────────────────────────────────────────────────────────────────────

def print_summary(results: list[dict]) -> None:
    counts: dict[str, int] = {}
    for r in results:
        counts[r["classification"]] = counts.get(r["classification"], 0) + 1
    print("\n=== Interface Detection Summary ===")
    for cls in ("SINGLE_CHAIN", "MULTI_COPY", "INTERFACE_HOMO", "HETEROCOMPLEX", "ERROR"):
        print(f"  {cls:<16}: {counts.get(cls, 0)}")
    in_scope = sum(1 for r in results if r["in_scope_single_chain"] == "True")
    print(f"\n  in-scope for single-chain prediction: {in_scope}/{len(results)}")

# ── Main ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Detect receptor interface / binding mode from PDB structures.")
    parser.add_argument("--pdb", type=str, default=None, metavar="PDBID",
                        help="Process a single PDB id with debug output")
    parser.add_argument("--test", action="store_true",
                        help="Run the 5 known verification cases")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        metavar="A", help=f"Heavy-atom contact cutoff in Angstrom (default {DEFAULT_THRESHOLD})")
    parser.add_argument("--min-residues", type=int, default=MIN_INTERFACE_RESIDUES,
                        metavar="N", help="Min distinct peptide residues for a chain to count as engaged")
    parser.add_argument("--min-fraction", type=float, default=INTERFACE_FRACTION,
                        metavar="F", help="Min share of peptide contacts for a chain to count as engaged")
    parser.add_argument("--limit", type=int, default=None, metavar="N",
                        help="Process only the first N entries")
    args = parser.parse_args()

    with open(CSV_IN, newline="") as f:
        entries = [{k.strip(): (v or "").strip() for k, v in row.items()}
                   for row in csv.DictReader(f)]
    entries_by_pdb = {e["PDB"].strip().upper(): e for e in entries}

    # ── Single-PDB debug mode ──────────────────────────────────────────────────
    if args.pdb:
        pdb_id = args.pdb.strip().upper()
        entry = entries_by_pdb.get(pdb_id, {"PDB": pdb_id, "Length": "0"})
        print(f"Processing {pdb_id} (threshold={args.threshold} A)")
        result = process_entry(entry, args.threshold, args.min_residues,
                               args.min_fraction, debug=True)
        print()
        for k in RESULTS_COLUMNS:
            print(f"  {k:<28}: {result[k]}")
        return

    # ── Test mode ──────────────────────────────────────────────────────────────
    if args.test:
        run_test_cases(entries_by_pdb, args.threshold, args.min_residues, args.min_fraction)
        return

    # ── Full / limited run ─────────────────────────────────────────────────────
    if args.limit is not None:
        entries = entries[: args.limit]
        print(f"WARNING: --limit {args.limit} active, not a full run\n")

    existing = load_existing_results()
    print(f"Entries in CSV    : {len(entries)}")
    print(f"Already processed : {len(existing)} (will skip)")
    print(f"Contact threshold : {args.threshold} A\n")

    done = skipped = errors = 0
    all_results: list[dict] = []

    for i, entry in enumerate(entries, 1):
        pdb_id = entry["PDB"].strip().upper()
        if pdb_id in existing:
            skipped += 1
            continue

        try:
            result = process_entry(entry, args.threshold, args.min_residues, args.min_fraction)
        except Exception as e:
            # Never let one entry kill the whole run.
            result = _empty_result(pdb_id, args.threshold, "ERROR", f"unhandled: {e}")

        append_result(result)
        all_results.append(result)

        if result["classification"] == "ERROR":
            errors += 1
            tag = f"ERROR  ({result['detail']})"
        else:
            done += 1
            tag = (f"{result['classification']:<14} "
                   f"chains={result['n_protein_chains']} copies={result['n_peptide_copies']} "
                   f"maxcontact={result['max_chains_contacted']} "
                   f"action={result['boltz_action']}")
        print(f"[{i:>4}/{len(entries)}] {pdb_id:<6} | {tag}")
        time.sleep(0.05)

    print(f"\nDONE={done}  SKIP={skipped}  ERROR={errors}")
    print_summary(all_results)
    print(f"\nResults written to: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
