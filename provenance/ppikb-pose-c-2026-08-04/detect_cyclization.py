#!/usr/bin/env python3
"""
detect_cyclization.py

Reads cyclo_pep.csv, fetches each PDB structure from RCSB, and detects
cyclization purely from the mmCIF structure. The `type` column is copied
verbatim to output for post-hoc verification only — never used for detection.

Usage:
    python detect_cyclization.py              # all 400 entries
    python detect_cyclization.py --test       # 6 test cases with debug output
    python detect_cyclization.py --limit N    # first N entries
"""

import argparse
import csv
import math
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter, Retry

# ── Paths ─────────────────────────────────────────────────────────────────────

SCRIPT_DIR  = Path(__file__).resolve().parent
CSV_IN      = SCRIPT_DIR / "cyclo_pep.csv"
RESULTS_CSV = SCRIPT_DIR / "cyclization_results.csv"
CIF_CACHE   = SCRIPT_DIR / "cif_cache"
CIF_CACHE.mkdir(exist_ok=True)

RESULTS_COLUMNS = [
    "pdb_id", "is_cyclic", "p2smi_feasible", "p2smi_label",
    "bonds_detected", "ground_truth",
]

# ── Mol* bond distance constants ──────────────────────────────────────────────

def molstar_pair(a: int, b: int) -> int:
    """Exact translation of Mol*'s pair() from common.ts."""
    s = a + b
    return s * (s + 1) // 2 + max(a, b)


ELEM_IDX: dict[str, int] = {
    'H': 0, 'h': 0, 'D': 0, 'd': 0, 'T': 0, 't': 0,
    'He': 2, 'HE': 2, 'he': 2, 'Li': 3, 'LI': 3, 'li': 3,
    'Be': 4, 'BE': 4, 'be': 4, 'B': 5, 'b': 5,
    'C': 6, 'c': 6, 'N': 7, 'n': 7, 'O': 8, 'o': 8,
    'F': 9, 'f': 9, 'Ne': 10, 'NE': 10, 'ne': 10,
    'Na': 11, 'NA': 11, 'na': 11, 'Mg': 12, 'MG': 12, 'mg': 12,
    'Al': 13, 'AL': 13, 'al': 13, 'Si': 14, 'SI': 14, 'si': 14,
    'P': 15, 'p': 15, 'S': 16, 's': 16,
    'Cl': 17, 'CL': 17, 'cl': 17, 'Ar': 18, 'AR': 18, 'ar': 18,
    'K': 19, 'k': 19, 'Ca': 20, 'CA': 20, 'ca': 20,
    'Sc': 21, 'SC': 21, 'sc': 21, 'Ti': 22, 'TI': 22, 'ti': 22,
    'V': 23, 'v': 23, 'Cr': 24, 'CR': 24, 'cr': 24,
    'Mn': 25, 'MN': 25, 'mn': 25, 'Fe': 26, 'FE': 26, 'fe': 26,
    'Co': 27, 'CO': 27, 'co': 27, 'Ni': 28, 'NI': 28, 'ni': 28,
    'Cu': 29, 'CU': 29, 'cu': 29, 'Zn': 30, 'ZN': 30, 'zn': 30,
    'Ga': 31, 'GA': 31, 'ga': 31, 'Ge': 32, 'GE': 32, 'ge': 32,
    'As': 33, 'AS': 33, 'as': 33, 'Se': 34, 'SE': 34, 'se': 34,
    'Br': 35, 'BR': 35, 'br': 35, 'Kr': 36, 'KR': 36, 'kr': 36,
    'Rb': 37, 'RB': 37, 'rb': 37, 'Sr': 38, 'SR': 38, 'sr': 38,
    'Y': 39, 'y': 39, 'Zr': 40, 'ZR': 40, 'zr': 40,
    'Nb': 41, 'NB': 41, 'nb': 41, 'Mo': 42, 'MO': 42, 'mo': 42,
    'Tc': 43, 'TC': 43, 'tc': 43, 'Ru': 44, 'RU': 44, 'ru': 44,
    'Rh': 45, 'RH': 45, 'rh': 45, 'Pd': 46, 'PD': 46, 'pd': 46,
    'Ag': 47, 'AG': 47, 'ag': 47, 'Cd': 48, 'CD': 48, 'cd': 48,
    'In': 49, 'IN': 49, 'in': 49, 'Sn': 50, 'SN': 50, 'sn': 50,
    'Sb': 51, 'SB': 51, 'sb': 51, 'Te': 52, 'TE': 52, 'te': 52,
    'I': 53, 'i': 53, 'Xe': 54, 'XE': 54, 'xe': 54,
    'Cs': 55, 'CS': 55, 'cs': 55, 'Ba': 56, 'BA': 56, 'ba': 56,
    'La': 57, 'LA': 57, 'la': 57, 'Ce': 58, 'CE': 58, 'ce': 58,
    'Pr': 59, 'PR': 59, 'pr': 59, 'Nd': 60, 'ND': 60, 'nd': 60,
    'Pm': 61, 'PM': 61, 'pm': 61, 'Sm': 62, 'SM': 62, 'sm': 62,
    'Eu': 63, 'EU': 63, 'eu': 63, 'Gd': 64, 'GD': 64, 'gd': 64,
    'Tb': 65, 'TB': 65, 'tb': 65, 'Dy': 66, 'DY': 66, 'dy': 66,
    'Ho': 67, 'HO': 67, 'ho': 67, 'Er': 68, 'ER': 68, 'er': 68,
    'Tm': 69, 'TM': 69, 'tm': 69, 'Yb': 70, 'YB': 70, 'yb': 70,
    'Lu': 71, 'LU': 71, 'lu': 71, 'Hf': 72, 'HF': 72, 'hf': 72,
    'Ta': 73, 'TA': 73, 'ta': 73, 'W': 74, 'w': 74,
    'Re': 75, 'RE': 75, 're': 75, 'Os': 76, 'OS': 76, 'os': 76,
    'Ir': 77, 'IR': 77, 'ir': 77, 'Pt': 78, 'PT': 78, 'pt': 78,
    'Au': 79, 'AU': 79, 'au': 79, 'Hg': 80, 'HG': 80, 'hg': 80,
    'Tl': 81, 'TL': 81, 'tl': 81, 'Pb': 82, 'PB': 82, 'pb': 82,
    'Bi': 83, 'BI': 83, 'bi': 83, 'Po': 84, 'PO': 84, 'po': 84,
    'At': 85, 'AT': 85, 'at': 85, 'Rn': 86, 'RN': 86, 'rn': 86,
    'Fr': 87, 'FR': 87, 'fr': 87, 'Ra': 88, 'RA': 88, 'ra': 88,
    'Ac': 89, 'AC': 89, 'ac': 89, 'Th': 90, 'TH': 90, 'th': 90,
    'Pa': 91, 'PA': 91, 'pa': 91, 'U': 92, 'u': 92,
    'Np': 93, 'NP': 93, 'np': 93, 'Pu': 94, 'PU': 94, 'pu': 94,
    'Am': 95, 'AM': 95, 'am': 95, 'Cm': 96, 'CM': 96, 'cm': 96,
    'Bk': 97, 'BK': 97, 'bk': 97, 'Cf': 98, 'CF': 98, 'cf': 98,
    'Es': 99, 'ES': 99, 'es': 99, 'Fm': 100, 'FM': 100, 'fm': 100,
    'Md': 101, 'MD': 101, 'md': 101, 'No': 102, 'NO': 102, 'no': 102,
    'Lr': 103, 'LR': 103, 'lr': 103, 'Rf': 104, 'RF': 104, 'rf': 104,
    'Db': 105, 'DB': 105, 'db': 105, 'Sg': 106, 'SG': 106, 'sg': 106,
    'Bh': 107, 'BH': 107, 'bh': 107, 'Hs': 108, 'HS': 108, 'hs': 108,
    'Mt': 109, 'MT': 109, 'mt': 109,
}

ELEM_THRESH: dict[int, float] = {
    0: 1.42, 1: 1.42, 3: 2.7, 4: 2.7, 6: 1.75, 7: 1.6, 8: 1.52,
    11: 2.7, 12: 2.7, 13: 2.7, 14: 1.9, 15: 2.0, 16: 1.9, 17: 1.8,
    19: 2.7, 20: 2.7, 21: 2.7, 22: 2.7, 23: 2.7, 24: 2.7, 25: 2.7,
    26: 2.7, 27: 2.7, 28: 2.7, 29: 2.7, 30: 2.7, 31: 2.7, 33: 2.68,
    37: 2.7, 38: 2.7, 39: 2.7, 40: 2.7, 41: 2.7, 42: 2.7, 43: 2.7,
    44: 2.7, 45: 2.7, 46: 2.7, 47: 2.7, 48: 2.7, 49: 2.7, 50: 2.7,
    55: 2.7, 56: 2.7, 57: 2.7, 58: 2.7, 59: 2.7, 60: 2.7, 61: 2.7,
    62: 2.7, 63: 2.7, 64: 2.7, 65: 2.7, 66: 2.7, 67: 2.7, 68: 2.7,
    69: 2.7, 70: 2.7, 71: 2.7, 72: 2.7, 73: 2.7, 74: 2.7, 75: 2.7,
    76: 2.7, 77: 2.7, 78: 2.7, 79: 2.7, 80: 2.7, 81: 2.7, 82: 2.7,
    83: 2.7, 87: 2.7, 88: 2.7, 89: 2.7, 90: 2.7, 91: 2.7, 92: 2.7,
    93: 2.7, 94: 2.7, 95: 2.7, 96: 2.7, 97: 2.7, 98: 2.7, 99: 2.7,
    100: 2.7, 101: 2.7, 102: 2.7, 103: 2.7, 104: 2.7, 105: 2.7,
    106: 2.7, 107: 2.7, 108: 2.7, 109: 2.88,
}

DEFAULT_THRESH: float = 2.001

PAIR_THRESH: dict[int, float] = {
    0: 0.8, 20: 1.31, 27: 1.2, 35: 1.15, 44: 1.1, 54: 1.0, 60: 1.84,
    72: 1.88, 84: 1.75, 85: 1.56, 86: 1.76, 98: 1.6, 99: 1.68, 100: 1.63,
    112: 1.6, 113: 1.59, 114: 1.36, 129: 1.45, 135: 1.47, 144: 1.6,
    152: 1.45, 170: 1.4, 180: 1.55, 202: 2.4, 222: 2.24, 224: 1.91,
    225: 1.98, 243: 2.02, 269: 2.0, 293: 1.9, 316: 1.8, 420: 2.37,
    480: 2.3, 512: 2.3, 544: 2.3, 612: 2.1, 629: 1.54, 665: 1.0,
    813: 2.6, 851: 2.65, 854: 2.27, 894: 1.93, 896: 2.1, 937: 2.05,
    938: 2.06, 981: 1.62, 1258: 2.68, 1309: 2.33, 1484: 1.0, 1763: 2.14,
    1823: 2.48, 1882: 2.1, 1944: 1.72, 2063: 2.72, 2380: 2.34, 3132: 2.6,
    3367: 2.44, 3733: 2.11, 3819: 2.6, 3821: 2.36, 4736: 2.75, 5724: 2.73,
    5959: 2.63, 6519: 2.84, 6750: 2.87, 8991: 2.81,
}


def bond_threshold(elem_a: str, elem_b: str) -> float:
    """Exact translation of getPairingThreshold() from Mol* common.ts."""
    ia = ELEM_IDX.get(elem_a, -1)
    ib = ELEM_IDX.get(elem_b, -1)
    ta = ELEM_THRESH.get(ia, DEFAULT_THRESH)
    tb = ELEM_THRESH.get(ib, DEFAULT_THRESH)
    if ia >= 0 and ib >= 0:
        pair_val = PAIR_THRESH.get(molstar_pair(ia, ib), -1)
        if pair_val > 0:
            return pair_val
    if ib < 0:
        return ta
    return (ta + tb) / 1.95


# ── Chemistry constants ────────────────────────────────────────────────────────

BACKBONE_ATOMS = {'N', 'CA', 'C', 'O', 'OXT'}

STD_AA = {
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
}

IONS = {
    'ZN', 'MG', 'CA', 'NA', 'K', 'FE', 'CU', 'MN', 'CO', 'NI',
    'CD', 'HG', 'PB', 'PT', 'AU', 'AG', 'LI', 'CS', 'BA', 'SR',
    'RB', 'AL', 'CR', 'GA', 'IN', 'TL', 'SN', 'PD', 'RH', 'RU',
    'OS', 'IR', 'RE', 'W', 'MO', 'NB', 'ZR', 'Y', 'SC', 'V',
    'TC', 'LA', 'CE', 'EU', 'GD', 'TB', 'YB', 'LU', 'AC', 'TH',
    'U', 'CL', 'BR', 'F', 'I',
}

# ── HTTP session ───────────────────────────────────────────────────────────────

def _make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session

SESSION = _make_session()

# ── CIF fetch and caching ──────────────────────────────────────────────────────

def fetch_cif(pdb_id: str) -> str:
    cache_path = CIF_CACHE / f"{pdb_id.upper()}.cif"
    if cache_path.exists():
        return cache_path.read_text()
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.cif"
    resp = SESSION.get(url, timeout=60)
    resp.raise_for_status()
    time.sleep(0.1)
    cache_path.write_text(resp.text)
    return resp.text

# ── CIF loop parser ────────────────────────────────────────────────────────────

def _tokenize_cif(text: str) -> list[str]:
    """Tokenize CIF text into a flat list of string tokens."""
    tokens: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c in ' \t\r\n':
            i += 1
        elif c == '#':
            while i < n and text[i] != '\n':
                i += 1
        elif c == ';' and (i == 0 or text[i - 1] == '\n'):
            # semicolon-delimited multiline string
            i += 1
            start = i
            while i < n:
                if text[i] == '\n' and i + 1 < n and text[i + 1] == ';':
                    tokens.append(text[start:i])
                    i += 2
                    while i < n and text[i] != '\n':
                        i += 1
                    break
                i += 1
        elif c == "'":
            i += 1
            start = i
            while i < n:
                if text[i] == "'" and (i + 1 >= n or text[i + 1] in ' \t\r\n'):
                    tokens.append(text[start:i])
                    i += 1
                    break
                i += 1
        elif c == '"':
            i += 1
            start = i
            while i < n and text[i] != '"':
                i += 1
            tokens.append(text[start:i])
            if i < n:
                i += 1
        else:
            start = i
            while i < n and text[i] not in ' \t\r\n':
                i += 1
            tokens.append(text[start:i])
    return tokens


def _parse_cif_loop(cif_text: str, prefix: str) -> list[dict]:
    """Parse the first mmCIF loop_ block whose columns start with `prefix`.
    Returns a list of row dicts keyed by short column name (after the dot).
    """
    pref_lower = prefix.lower()
    lines = cif_text.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped == 'loop_':
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().lower().startswith(pref_lower + '.'):
                # collect column names
                cols: list[str] = []
                while j < len(lines) and lines[j].strip().lower().startswith(pref_lower + '.'):
                    col = lines[j].strip().split('.', 1)[1]
                    cols.append(col)
                    j += 1
                # collect data lines until a new section
                data_parts: list[str] = []
                while j < len(lines):
                    sl = lines[j].strip()
                    if (sl == 'loop_' or sl.startswith('data_') or sl.startswith('stop_')):
                        break
                    if sl.startswith('_') and '.' in sl.split()[0] if sl else False:
                        break
                    data_parts.append(lines[j])
                    j += 1
                tokens = _tokenize_cif(''.join(data_parts))
                nc = len(cols)
                if nc == 0:
                    return []
                rows: list[dict] = []
                for k in range(0, len(tokens) - nc + 1, nc):
                    rows.append({cols[m]: tokens[k + m] for m in range(nc)})
                return rows
        i += 1
    return []

# ── FASTA fetching (adapted from Boltz2_predictor.py) ─────────────────────────

def fetch_fasta(pdb_id: str) -> dict[str, dict]:
    url = f"https://www.rcsb.org/fasta/entry/{pdb_id.upper()}/display"
    for attempt in range(3):
        try:
            resp = SESSION.get(url, timeout=30)
            resp.raise_for_status()
            time.sleep(0.1)
            return _parse_fasta(resp.text)
        except requests.RequestException as e:
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"FASTA fetch failed for {pdb_id}: {e}") from e
    return {}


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
    auth_match = re.search(r"\[auth ([^\]]+)\]", header)
    if auth_match:
        return [c.strip() for c in auth_match.group(1).split(",")]
    chain_match = re.search(r"Chains?\s+([A-Za-z][A-Za-z0-9,\s]*)", header)
    if chain_match:
        raw = chain_match.group(1).split("|")[0]
        return [c.strip() for c in raw.split(",") if c.strip()]
    return []


def identify_peptide_chain(chains: dict[str, dict], hint_length: int,
                           reported_seq: str | None = None) -> tuple[str, str]:
    """Return (chain_id, entity_id) for the peptide chain.

    When `reported_seq` is given — the peptide sequence the source database
    reports for this entry — the chain is chosen by sequence identity against it
    via `peptide_chain_select`, which is the only way to confirm the coordinates
    correspond to the sequence the affinity was measured for.  Callers that have
    a reference sequence MUST pass it.

    Without one (the CPSet track has no independent reference sequence — see
    peptide_chain_select's module docstring) this falls back to the historical
    length heuristic: shortest chain with len >= 4, ties broken by closeness to
    `hint_length`.  That fallback is known to pick the wrong molecule ~12% of the
    time on data where a reference exists to check against, so it is a
    last resort, not a default.
    """
    if reported_seq:
        import peptide_chain_select as pcs
        sel = pcs.select_peptide_chain({cid: info["seq"] for cid, info in chains.items()},
                                       reported_seq, hint_length or None)
        if sel.chain_id:
            return sel.chain_id, chains[sel.chain_id]["entity_id"]
        return "", ""

    eligible = [(cid, info) for cid, info in chains.items() if len(info["seq"]) >= 4]
    if not eligible:
        # fallback: take the shortest chain regardless
        eligible = list(chains.items())
    if not eligible:
        return "", ""
    min_len = min(len(info["seq"]) for _, info in eligible)
    candidates = [(cid, info) for cid, info in eligible if len(info["seq"]) == min_len]
    # prefer candidate whose length matches hint
    for cid, info in candidates:
        if len(info["seq"]) == hint_length:
            return cid, info["entity_id"]
    return candidates[0][0], candidates[0][1]["entity_id"]

# ── Atom data structure ────────────────────────────────────────────────────────

@dataclass
class Atom:
    seq_id:    int    # auth_seq_id
    atom_name: str    # label_atom_id
    element:   str    # type_symbol (element, not atom name)
    x:         float
    y:         float
    z:         float
    comp_id:   str    # label_comp_id (residue 3-letter code)


def parse_atom_site(cif_text: str, chain_id: str) -> list[Atom]:
    """Parse model-1 atoms for the given auth chain ID from _atom_site."""
    rows = _parse_cif_loop(cif_text, '_atom_site')
    atoms: list[Atom] = []
    for row in rows:
        # model 1 only
        model = row.get('pdbx_PDB_model_num', '1')
        if model not in ('1', '.', '?'):
            continue
        if row.get('auth_asym_id', '') != chain_id:
            continue
        try:
            seq_id = int(row.get('auth_seq_id', '0'))
            x = float(row.get('Cartn_x', '0'))
            y = float(row.get('Cartn_y', '0'))
            z = float(row.get('Cartn_z', '0'))
        except ValueError:
            continue
        atom_name = row.get('label_atom_id', '')
        element   = row.get('type_symbol', '')
        comp_id   = row.get('label_comp_id', '')
        if comp_id.upper() in ('HOH', 'WAT', 'DOD') or comp_id.upper() in IONS:
            continue
        atoms.append(Atom(seq_id, atom_name, element, x, y, z, comp_id))
    return atoms


def _dist(a: Atom, b: Atom) -> float:
    dx = a.x - b.x
    dy = a.y - b.y
    dz = a.z - b.z
    return math.sqrt(dx*dx + dy*dy + dz*dz)

# ── Bond data structure ────────────────────────────────────────────────────────

@dataclass
class Bond:
    bond_type: str        # HT | SS | SCSC | SCNT | SCCT | STAPLE
    # For HT: positions=[], atoms=[]
    # For SS: positions=[seq_id1, seq_id2], atoms=[]
    # For SCSC: positions=[seq_id1, seq_id2], atoms=[atom1, atom2]
    # For SCNT/SCCT: positions=[sc_seq_id], atoms=[sc_atom_name]
    # For STAPLE: positions=[pep_seq_id1, pep_seq_id2], atoms=[], ccd_code set
    positions: list
    atoms:     list
    ccd_code:  str
    source:    str        # struct_conn | coord_geometry


def bond_dedup_key(b: Bond) -> tuple:
    if b.bond_type == 'HT':
        return ('HT',)
    if b.bond_type == 'SS':
        return ('SS', min(b.positions), max(b.positions))
    if b.bond_type == 'SCSC':
        return ('SCSC', min(b.positions), max(b.positions))
    if b.bond_type == 'SCNT':
        return ('SCNT', b.positions[0])
    if b.bond_type == 'SCCT':
        return ('SCCT', b.positions[0])
    if b.bond_type == 'STAPLE':
        return ('STAPLE', b.ccd_code, min(b.positions), max(b.positions))
    return (b.bond_type, tuple(b.positions))


def format_bond(b: Bond, seq_pos: dict) -> str:
    if b.bond_type == 'HT':
        return 'HT'
    if b.bond_type == 'SS':
        p1, p2 = sorted(seq_pos.get(p, p) for p in b.positions)
        return f'SS@{p1},{p2}'
    if b.bond_type == 'SCSC':
        p1 = seq_pos.get(b.positions[0], b.positions[0])
        p2 = seq_pos.get(b.positions[1], b.positions[1])
        a1 = b.atoms[0] if b.atoms else ''
        a2 = b.atoms[1] if len(b.atoms) > 1 else ''
        return f'SCSC@{p1}:{a1},{p2}:{a2}'
    if b.bond_type == 'SCNT':
        p = seq_pos.get(b.positions[0], b.positions[0])
        a = b.atoms[0] if b.atoms else ''
        return f'SCNT@{p}:{a}'
    if b.bond_type == 'SCCT':
        p = seq_pos.get(b.positions[0], b.positions[0])
        a = b.atoms[0] if b.atoms else ''
        return f'SCCT@{p}:{a}'
    if b.bond_type == 'STAPLE':
        p1, p2 = sorted(seq_pos.get(p, p) for p in b.positions)
        return f'STAPLE:{b.ccd_code}@{p1},{p2}'
    return b.bond_type


def format_bonds_human(raw_bonds_str: str) -> str:
    """Convert raw bonds_detected string to concise plain-English description."""
    if not raw_bonds_str:
        return 'none detected'
    parts = re.split(r',\s*(?=HT\b|SS@|SCSC@|SCNT@|SCCT@|STAPLE:)', raw_bonds_str.strip())
    type_names: list[str] = []
    for part in parts:
        part = part.strip()
        if part == 'HT':
            type_names.append('head-to-tail')
        elif part.startswith('SS@'):
            type_names.append('disulfide')
        elif part.startswith('SCSC@'):
            type_names.append('sidechain-sidechain')
        elif part.startswith('SCNT@'):
            type_names.append('sidechain-to-N-terminus')
        elif part.startswith('SCCT@'):
            type_names.append('sidechain-to-C-terminus')
        elif part.startswith('STAPLE:'):
            ccd = part[7:].split('@')[0]
            type_names.append(f'staple ({ccd})')
        else:
            type_names.append(part)
    seen: list[str] = []
    counts: dict[str, int] = {}
    for name in type_names:
        counts[name] = counts.get(name, 0) + 1
        if name not in seen:
            seen.append(name)
    parts_human: list[str] = []
    for name in seen:
        if counts[name] > 1:
            parts_human.append(f'{counts[name]}x {name}')
        else:
            parts_human.append(name)
    return ' + '.join(parts_human)

# ── Layer 1: _struct_conn ──────────────────────────────────────────────────────

def layer1_struct_conn(
    cif_text: str,
    chain_id: str,
    n_term: int,
    c_term: int,
    debug: bool = False,
) -> list[Bond]:
    rows = _parse_cif_loop(cif_text, '_struct_conn')

    if debug:
        print(f"  [L1] _struct_conn rows found: {len(rows)}")
        for r in rows:
            ctype = r.get('conn_type_id', '?')
            c1 = r.get('ptnr1_auth_asym_id', '?')
            c2 = r.get('ptnr2_auth_asym_id', '?')
            s1 = r.get('ptnr1_auth_seq_id', '?')
            s2 = r.get('ptnr2_auth_seq_id', '?')
            a1 = r.get('ptnr1_label_atom_id', '?')
            a2 = r.get('ptnr2_label_atom_id', '?')
            comp1 = r.get('ptnr1_label_comp_id', '?')
            comp2 = r.get('ptnr2_label_comp_id', '?')
            print(f"    {ctype} {c1}/{s1}/{a1}({comp1}) -- {c2}/{s2}/{a2}({comp2})")

    bonds: list[Bond] = []

    # staple tracking: non-AA comp_id → set of peptide residue seq_ids bonded to it
    staple_hits: dict[str, set] = {}  # ccd_code → {(seq_id, atom_name)}

    for row in rows:
        conn_type = row.get('conn_type_id', '').upper()
        if conn_type in ('METALC', 'HYDROG'):
            continue

        c1 = row.get('ptnr1_auth_asym_id', '')
        c2 = row.get('ptnr2_auth_asym_id', '')
        comp1 = row.get('ptnr1_label_comp_id', '')
        comp2 = row.get('ptnr2_label_comp_id', '')

        try:
            s1 = int(row.get('ptnr1_auth_seq_id', '0'))
            s2 = int(row.get('ptnr2_auth_seq_id', '0'))
        except ValueError:
            continue

        a1 = row.get('ptnr1_label_atom_id', '')
        a2 = row.get('ptnr2_label_atom_id', '')

        # Staple detection: COVALE where one partner is on the peptide chain and
        # the other's comp_id is not a standard amino acid or water.
        if conn_type == 'COVALE':
            p1_on_chain = (c1 == chain_id)
            p2_on_chain = (c2 == chain_id)
            if p1_on_chain and c2 != chain_id and comp2.upper() not in STD_AA and comp2.upper() not in ('HOH', 'WAT', ''):
                ccd = comp2.upper()
                staple_hits.setdefault(ccd, set()).add(s1)
            if p2_on_chain and c1 != chain_id and comp1.upper() not in STD_AA and comp1.upper() not in ('HOH', 'WAT', ''):
                ccd = comp1.upper()
                staple_hits.setdefault(ccd, set()).add(s2)

        # Only process bonds where BOTH partners are on the peptide chain
        if c1 != chain_id or c2 != chain_id:
            continue

        if conn_type == 'DISULF':
            bonds.append(Bond('SS', [s1, s2], [], '', 'struct_conn'))
            continue

        if conn_type == 'COVALE':
            # SG-SG mislabelled as COVALE
            if a1 == 'SG' and a2 == 'SG':
                bonds.append(Bond('SS', [s1, s2], [], '', 'struct_conn'))
                continue

            # HT: both atoms backbone, first is N-term N, second is C-term C/OXT
            if (a1 in BACKBONE_ATOMS and a2 in BACKBONE_ATOMS
                    and s1 == n_term and a1 == 'N'
                    and s2 == c_term and a2 in ('C', 'OXT')):
                bonds.append(Bond('HT', [], [], '', 'struct_conn'))
                continue
            # also handle reversed order
            if (a1 in BACKBONE_ATOMS and a2 in BACKBONE_ATOMS
                    and s2 == n_term and a2 == 'N'
                    and s1 == c_term and a1 in ('C', 'OXT')):
                bonds.append(Bond('HT', [], [], '', 'struct_conn'))
                continue

            # At least one atom not in backbone → sidechain bond
            if a1 not in BACKBONE_ATOMS or a2 not in BACKBONE_ATOMS:
                is_a_nterm = (s1 == n_term and a1 == 'N')
                is_b_nterm = (s2 == n_term and a2 == 'N')
                is_a_cterm = (s1 == c_term and a1 in ('C', 'OXT'))
                is_b_cterm = (s2 == c_term and a2 in ('C', 'OXT'))

                if is_a_nterm or is_b_nterm:
                    sc_seq = s2 if is_a_nterm else s1
                    sc_atom = a2 if is_a_nterm else a1
                    bonds.append(Bond('SCNT', [sc_seq], [sc_atom], '', 'struct_conn'))
                elif is_a_cterm or is_b_cterm:
                    sc_seq = s2 if is_a_cterm else s1
                    sc_atom = a2 if is_a_cterm else a1
                    bonds.append(Bond('SCCT', [sc_seq], [sc_atom], '', 'struct_conn'))
                else:
                    bonds.append(Bond('SCSC', [s1, s2], [a1, a2], '', 'struct_conn'))

    # Convert confirmed staples to STAPLE bonds
    for ccd, pep_positions in staple_hits.items():
        if len(pep_positions) >= 2:
            pos_list = sorted(pep_positions)
            bonds.append(Bond('STAPLE', pos_list[:2], [], ccd, 'struct_conn'))

    return bonds

# ── Layer 2: coordinate geometry ──────────────────────────────────────────────

def layer2_geometry(
    atoms: list[Atom],
    n_term: int,
    c_term: int,
    debug: bool = False,
) -> list[Bond]:
    bonds: list[Bond] = []

    # index atoms by (seq_id, atom_name) for quick lookup
    by_name: dict[tuple, Atom] = {}
    by_seq: dict[int, list[Atom]] = {}
    for a in atoms:
        by_name[(a.seq_id, a.atom_name)] = a
        by_seq.setdefault(a.seq_id, []).append(a)

    # ── HT check ──────────────────────────────────────────────────────────────
    n_atom = by_name.get((n_term, 'N'))
    for c_name in ('C', 'OXT'):
        c_atom = by_name.get((c_term, c_name))
        if n_atom and c_atom:
            d = _dist(n_atom, c_atom)
            thresh = bond_threshold('N', 'C')
            if debug:
                print(f"  [L2] HT check N@{n_term} -- {c_name}@{c_term}: d={d:.3f} thresh={thresh:.3f}")
            if d <= thresh:
                bonds.append(Bond('HT', [], [], '', 'coord_geometry'))
                if debug:
                    print(f"       → HT DETECTED")
                break

    # ── SS check ──────────────────────────────────────────────────────────────
    sg_atoms = [a for a in atoms if a.atom_name in ('SG', 'SD')]
    seen_ss: set[tuple] = set()
    for i, a in enumerate(sg_atoms):
        for b in sg_atoms[i+1:]:
            if abs(a.seq_id - b.seq_id) <= 1:
                continue
            key = (min(a.seq_id, b.seq_id), max(a.seq_id, b.seq_id))
            if key in seen_ss:
                continue
            seen_ss.add(key)
            d = _dist(a, b)
            thresh = bond_threshold('S', 'S')
            if debug:
                print(f"  [L2] SS check SG@{a.seq_id} -- SG@{b.seq_id}: d={d:.3f} thresh={thresh:.3f}")
            if d <= thresh:
                bonds.append(Bond('SS', [a.seq_id, b.seq_id], [], '', 'coord_geometry'))
                if debug:
                    print(f"       → SS DETECTED")

    # ── SC check ──────────────────────────────────────────────────────────────
    sc_atoms = [a for a in atoms if a.atom_name not in BACKBONE_ATOMS
                and a.atom_name != 'CB'
                and a.comp_id.upper() in STD_AA]
    seen_sc: set[tuple] = set()

    for sc in sc_atoms:
        for other in atoms:
            if other.comp_id.upper() not in STD_AA:
                continue
            if abs(sc.seq_id - other.seq_id) <= 1:
                continue
            # skip SG/SD–SG/SD pairs (handled by SS check)
            if sc.atom_name in ('SG', 'SD') and other.atom_name in ('SG', 'SD'):
                continue
            # canonical pair key (avoid double-counting symmetric pairs)
            pair = tuple(sorted([(sc.seq_id, sc.atom_name), (other.seq_id, other.atom_name)]))
            if pair in seen_sc:
                continue
            # only pairs where at least one is a sidechain atom
            if other.atom_name in BACKBONE_ATOMS:
                # sc is sidechain, other is backbone: valid pair
                pass
            else:
                # both sidechain: valid pair, mark as seen in both orderings
                pass
            seen_sc.add(pair)

            d = _dist(sc, other)
            thresh = bond_threshold(sc.element, other.element)
            if d > thresh:
                continue

            if debug:
                print(f"  [L2] SC bond {sc.atom_name}@{sc.seq_id} -- {other.atom_name}@{other.seq_id}: "
                      f"d={d:.3f} thresh={thresh:.3f}")

            # classify
            is_other_nterm = (other.seq_id == n_term and other.atom_name == 'N')
            is_other_cterm = (other.seq_id == c_term and other.atom_name in ('C', 'OXT'))
            is_sc_nterm    = (sc.seq_id == n_term and sc.atom_name == 'N')  # can't happen (N is backbone)
            is_sc_cterm    = (sc.seq_id == c_term and sc.atom_name in ('C', 'OXT'))  # can't happen

            if is_other_nterm:
                bonds.append(Bond('SCNT', [sc.seq_id], [sc.atom_name], '', 'coord_geometry'))
                if debug:
                    print(f"       → SCNT")
            elif is_other_cterm:
                bonds.append(Bond('SCCT', [sc.seq_id], [sc.atom_name], '', 'coord_geometry'))
                if debug:
                    print(f"       → SCCT")
            else:
                bonds.append(Bond('SCSC', [sc.seq_id, other.seq_id], [sc.atom_name, other.atom_name], '', 'coord_geometry'))
                if debug:
                    print(f"       → SCSC")

    return bonds

# ── Staple detection via cross-chain coordinate geometry ──────────────────────

def detect_staples_geometry(
    peptide_atoms: list[Atom],
    cif_text: str,
    chain_id: str,
    seq_pos: dict,
    already_bonded: set,
    debug: bool = False,
) -> list[Bond]:
    """Find non-AA molecules (any chain) bonded to 2+ distinct peptide residues."""
    rows = _parse_cif_loop(cif_text, '_atom_site')

    # Collect all non-STD_AA, non-solvent atoms across all chains (model 1),
    # grouped by (auth_asym_id, auth_seq_id, label_comp_id).
    candidates: dict[tuple, list[Atom]] = {}
    for row in rows:
        if row.get('pdbx_PDB_model_num', '1') not in ('1', '.', '?'):
            continue
        comp = row.get('label_comp_id', '').upper()
        if comp in STD_AA or comp in ('HOH', 'WAT', ''):
            continue
        asym = row.get('auth_asym_id', '')
        try:
            seq_id = int(row.get('auth_seq_id', '0'))
            x = float(row.get('Cartn_x', '0'))
            y = float(row.get('Cartn_y', '0'))
            z = float(row.get('Cartn_z', '0'))
        except ValueError:
            continue
        atom_name = row.get('label_atom_id', '')
        element   = row.get('type_symbol', '')
        candidates.setdefault((asym, seq_id, comp), []).append(
            Atom(seq_id, atom_name, element, x, y, z, comp)
        )

    bonds: list[Bond] = []
    for (asym, res_seq_id, comp), cand_atoms in candidates.items():
        # Skip if this candidate residue is itself already captured as part of
        # a detected ring-closing bond (e.g. HCS forming an SS bridge)
        if res_seq_id in already_bonded:
            continue
        bonded_pep_seq_ids: set[int] = set()
        bonded_pep_atoms: set[str] = set()
        pep_hit_pairs: dict[int, tuple] = {}  # pep_seq_id → (cand_atom, pep_atom)
        for cand in cand_atoms:
            for pep in peptide_atoms:
                # Skip atoms that belong to the same residue on the same chain
                if asym == chain_id and pep.seq_id == res_seq_id:
                    continue
                if _dist(cand, pep) <= bond_threshold(cand.element, pep.element):
                    bonded_pep_seq_ids.add(pep.seq_id)
                    bonded_pep_atoms.add(pep.atom_name)
                    if pep.seq_id not in pep_hit_pairs:
                        pep_hit_pairs[pep.seq_id] = (cand, pep)

        if debug and bonded_pep_seq_ids:
            print(f"  [staple_geo] {comp}@{asym}/{res_seq_id} bonds peptide "
                  f"seq_ids {sorted(bonded_pep_seq_ids)} via pep_atoms {bonded_pep_atoms}")

        sidechain_hits = {sid for sid, (_, pep_a) in pep_hit_pairs.items()
                          if pep_a.atom_name not in BACKBONE_ATOMS}

        if len(sidechain_hits) < 2:
            continue  # pure chain residue or only one sidechain contact — not a ring

        for sid in sorted(sidechain_hits):
            cand_a, pep_a = pep_hit_pairs[sid]
            bonds.append(Bond('SCSC', [cand_a.seq_id, pep_a.seq_id],
                              [cand_a.atom_name, pep_a.atom_name], '', 'coord_geometry'))

    return bonds

# ── Layer 3: pdbx_cyclic_flag ──────────────────────────────────────────────────

def fetch_pdbx_cyclic_flag(pdb_id: str, entity_id: str) -> str | None:
    if not entity_id:
        return None
    url = f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id.lower()}/{entity_id}"
    try:
        resp = SESSION.get(url, timeout=30)
        time.sleep(0.05)
        if resp.status_code == 200:
            return resp.json().get("entity_poly", {}).get("pdbx_cyclic_flag")
    except Exception:
        pass
    return None


# ── Bond merging ───────────────────────────────────────────────────────────────

def merge_bonds(l1: list[Bond], l2: list[Bond]) -> list[Bond]:
    """Merge Layer-1 and Layer-2 bonds, deduplicating by (type, positions).
    Bonds found in both layers get source='both'.
    """
    seen: dict[tuple, Bond] = {}
    for b in l1:
        k = bond_dedup_key(b)
        seen[k] = b
    for b in l2:
        k = bond_dedup_key(b)
        if k in seen:
            existing = seen[k]
            # upgrade source to 'both'
            seen[k] = Bond(existing.bond_type, existing.positions, existing.atoms,
                           existing.ccd_code, 'both')
        else:
            seen[k] = b
    return list(seen.values())

# ── p2smi header ──────────────────────────────────────────────────────────────

def build_p2smi_header(pep_id: str, ctype: str, seq_len: int,
                       bridge_positions: list[int]) -> str:
    if ctype == 'HT':
        return f">{pep_id}|HT"
    marker = ['X'] * seq_len
    if ctype == 'SS':
        for p in bridge_positions:
            if 1 <= p <= seq_len:
                marker[p - 1] = 'C'
        return f">{pep_id}|SS{''.join(marker)}"
    if ctype == 'SCSC':
        if len(bridge_positions) >= 2:
            if 1 <= bridge_positions[0] <= seq_len:
                marker[bridge_positions[0] - 1] = 'N'
            if 1 <= bridge_positions[1] <= seq_len:
                marker[bridge_positions[1] - 1] = 'Z'
        return f">{pep_id}|SC{''.join(marker)}"
    if ctype == 'SCNT':
        if bridge_positions and 1 <= bridge_positions[0] <= seq_len:
            marker[bridge_positions[0] - 1] = 'N'
        return f">{pep_id}|SC{''.join(marker)}"
    if ctype == 'SCCT':
        if bridge_positions and 1 <= bridge_positions[0] <= seq_len:
            marker[bridge_positions[0] - 1] = 'Z'
        return f">{pep_id}|SC{''.join(marker)}"
    return f">{pep_id}|{ctype}"


def compute_p2smi(pdb_id: str, bonds: list[Bond], seq_len: int,
                  seq_pos: dict) -> tuple[str, str, str]:
    """Return (p2smi_feasible, p2smi_label, p2smi_header)."""
    staple_bonds     = [b for b in bonds if b.bond_type == 'STAPLE']
    non_staple_bonds = [b for b in bonds if b.bond_type != 'STAPLE']

    if staple_bonds:
        return 'NO', 'STAPLE', 'SKIP'
    if not non_staple_bonds:
        return 'NO', 'NO_BOND', 'SKIP'
    if len(non_staple_bonds) > 1:
        label = 'BICYCLIC' if len(non_staple_bonds) == 2 else 'MULTICYCLIC'
        return 'NO', label, 'SKIP'

    b = non_staple_bonds[0]
    if b.bond_type == 'HT':
        return 'YES', 'HT', build_p2smi_header(pdb_id, 'HT', seq_len, [])
    if b.bond_type == 'SS':
        bridge = sorted(seq_pos.get(p, p) for p in b.positions)
        return 'YES', 'SS', build_p2smi_header(pdb_id, 'SS', seq_len, bridge)
    if b.bond_type == 'SCSC':
        bridge = [seq_pos.get(b.positions[0], b.positions[0]),
                  seq_pos.get(b.positions[1], b.positions[1])]
        return 'YES', 'SCSC', build_p2smi_header(pdb_id, 'SCSC', seq_len, bridge)
    if b.bond_type == 'SCNT':
        bridge = [seq_pos.get(b.positions[0], b.positions[0])]
        return 'YES', 'SCNT', build_p2smi_header(pdb_id, 'SCNT', seq_len, bridge)
    if b.bond_type == 'SCCT':
        bridge = [seq_pos.get(b.positions[0], b.positions[0])]
        return 'YES', 'SCCT', build_p2smi_header(pdb_id, 'SCCT', seq_len, bridge)

    return 'NO', 'UNKNOWN', 'SKIP'

# ── Resumability ───────────────────────────────────────────────────────────────

def load_existing_results() -> set[str]:
    if not RESULTS_CSV.exists():
        return set()
    with open(RESULTS_CSV, newline='') as f:
        return {row['pdb_id'].strip().upper() for row in csv.DictReader(f)}


def append_result(row: dict) -> None:
    write_header = not RESULTS_CSV.exists()
    with open(RESULTS_CSV, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS, extrasaction='ignore')
        if write_header:
            w.writeheader()
        w.writerow(row)

# ── Per-entry processing ───────────────────────────────────────────────────────

def process_entry(entry: dict, debug: bool = False,
                  reported_seq: str | None = None,
                  chain_override: str | None = None) -> dict:
    """Detect cyclization for one entry.

    `chain_override` pins the peptide chain instead of selecting one here.  A
    caller that has already chosen the chain from the coordinates it is going to
    score MUST pass it: seq_pos and every ring-bond position produced below are
    indexed against whichever chain is used, so re-deriving the choice can shift
    every cross-link onto the wrong residues.  Two crystal copies of one peptide
    differing by a single resolved terminal residue is enough to do it.

    `reported_seq` (or `entry['peptide_sequence']`) is the source database's
    peptide sequence; when no override is given and a reported sequence is
    present, the chain is picked by identity against it rather than by length.
    """
    pdb_id      = entry['PDB'].strip().upper()
    hint_length = int(entry.get('aminoacid_length', 0) or 0)
    ground_truth = entry.get('type', '').strip()
    if reported_seq is None:
        reported_seq = entry.get('peptide_sequence') or None

    base = {
        'pdb_id':        pdb_id,
        'peptide_chain': '',
        'is_cyclic':     'UNKNOWN',
        'bonds_detected': '',
        'staple_detected': 'NO',
        'p2smi_feasible': 'NO',
        'p2smi_label':   'UNKNOWN',
        'p2smi_header':  'SKIP',
        'source':        'none',
        'detail':        '',
        'ground_truth':  ground_truth,
        'bonds':         [],
        'seq_pos':       {},
    }

    # ── Fetch FASTA → identify peptide chain ──────────────────────────────────
    try:
        chains = fetch_fasta(pdb_id)
    except Exception as e:
        base['detail'] = f'FASTA fetch error: {e}'
        return base

    if not chains:
        base['detail'] = 'No chains in FASTA'
        return base

    if chain_override:
        if chain_override not in chains:
            base['detail'] = (f'chain {chain_override} (chosen from the deposited '
                              f'coordinates) is absent from the RCSB FASTA chains '
                              f'{sorted(chains)}')
            return base
        chain_id, entity_id = chain_override, chains[chain_override]['entity_id']
    else:
        chain_id, entity_id = identify_peptide_chain(chains, hint_length, reported_seq)
    if not chain_id:
        base['detail'] = ('No chain matches the reported peptide sequence'
                          if reported_seq else 'Could not identify peptide chain')
        return base

    base['peptide_chain'] = chain_id
    if debug:
        print(f"  chain={chain_id}  entity={entity_id}  "
              f"FASTA_len={len(chains[chain_id]['seq'])}  hint={hint_length}")

    # ── Fetch CIF ─────────────────────────────────────────────────────────────
    try:
        cif_text = fetch_cif(pdb_id)
    except Exception as e:
        base['detail'] = f'CIF fetch error: {e}'
        return base

    # ── Parse atom_site for peptide chain ─────────────────────────────────────
    atoms = parse_atom_site(cif_text, chain_id)
    if not atoms:
        base['detail'] = f'No atoms found for chain {chain_id}'
        return base

    seq_ids    = sorted(set(a.seq_id for a in atoms))
    n_term     = seq_ids[0]
    c_term     = seq_ids[-1]
    seq_pos    = {sid: i + 1 for i, sid in enumerate(seq_ids)}
    seq_len    = len(seq_ids)

    if debug:
        print(f"  atoms={len(atoms)}  seq_ids={seq_ids[:5]}...  n_term={n_term}  c_term={c_term}")

    # ── Layer 1: _struct_conn ─────────────────────────────────────────────────
    l1_bonds = layer1_struct_conn(cif_text, chain_id, n_term, c_term, debug=debug)

    # ── Layer 2: coordinate geometry ──────────────────────────────────────────
    l2_bonds = layer2_geometry(atoms, n_term, c_term, debug=debug)

    # ── Merge ─────────────────────────────────────────────────────────────────
    all_bonds = merge_bonds(l1_bonds, l2_bonds)

    # ── Layer 3: pdbx_cyclic_flag (sanity check only) ─────────────────────────
    cyclic_flag = fetch_pdbx_cyclic_flag(pdb_id, entity_id)
    if debug:
        print(f"  pdbx_cyclic_flag={cyclic_flag}")

    # ── Staple geometry: same-chain or cross-chain coordinate detection ────────
    already_bonded: set = set()
    for b in all_bonds:
        for pos in b.positions:
            already_bonded.add(pos)
    geo_staples = detect_staples_geometry(atoms, cif_text, chain_id, seq_pos, already_bonded, debug=debug)
    all_bonds = merge_bonds(all_bonds, geo_staples)

    # Remove SC-type bonds subsumed by confirmed staples: once a residue is
    # classified as a staple attachment point, any SCSC/SCNT/SCCT bond that
    # shares one of its positions is double-counting the same covalent connection.
    staple_pos = {p for b in all_bonds if b.bond_type == 'STAPLE' for p in b.positions}
    all_bonds = [b for b in all_bonds
                 if not (b.bond_type in ('SCSC', 'SCNT', 'SCCT')
                         and any(p in staple_pos for p in b.positions))]

    if debug:
        print(f"  L1 bonds: {[b.bond_type for b in l1_bonds]}")
        print(f"  L2 bonds: {[b.bond_type for b in l2_bonds]}")
        print(f"  merged:   {[b.bond_type for b in all_bonds]}")

    # ── is_cyclic ─────────────────────────────────────────────────────────────
    if all_bonds:
        is_cyclic = 'YES'
        if cyclic_flag == 'N':
            print(f"  WARNING [{pdb_id}]: bonds detected but pdbx_cyclic_flag=N")
    elif cyclic_flag == 'N':
        is_cyclic = 'NO'
    else:
        is_cyclic = 'UNKNOWN'

    # ── Format output fields ───────────────────────────────────────────────────
    bond_strs          = [format_bond(b, seq_pos) for b in all_bonds]
    bonds_detected_raw = ', '.join(bond_strs) if bond_strs else ''

    p2smi_feasible, p2smi_label, p2smi_header = compute_p2smi(
        pdb_id, all_bonds, seq_len, seq_pos
    )

    return {
        'pdb_id':           pdb_id,
        'is_cyclic':        is_cyclic,
        'bonds_detected':   format_bonds_human(bonds_detected_raw),
        'p2smi_feasible':   p2smi_feasible,
        'p2smi_label':      p2smi_label,
        'ground_truth':     ground_truth,
        # internal fields — used by test/print_summary, not written to CSV
        'peptide_chain':    chain_id,
        'p2smi_header':     p2smi_header,
        'bonds':            all_bonds,
        'seq_pos':          seq_pos,
        'peptide_chain_id': chain_id,
    }

# ── Test mode ─────────────────────────────────────────────────────────────────

TEST_CASES = [
    ('4OS4', 'BICYCLIC 2x SCSC via 81R sidechain bonds, feasible NO'),
    ('5JQY', 'SS detected, feasible YES'),
    ('6D8C', 'BICYCLIC HT + SCSC (TRP-CYS sidechain bond), feasible NO'),
    ('5KGN', 'non-standard cap cyclization ACE CH3 to SG, feasible NO'),
    ('4W4Z', 'SS only - BAL is inline NCAA not staple, feasible YES'),
    ('5OTU', 'SS only, feasible YES'),
    ('5OTW', 'SS only, feasible YES'),
]


def run_test_cases(entries_by_pdb: dict[str, dict]) -> None:
    print("=" * 70)
    print("TEST MODE — 6 cases with full debug output")
    print("=" * 70)
    for pdb_id, expected in TEST_CASES:
        pdb_up = pdb_id.upper()
        entry = entries_by_pdb.get(pdb_up)
        if entry is None:
            print(f"\n[{pdb_up}] NOT FOUND in CSV — skipping")
            continue
        print(f"\n{'─' * 70}")
        print(f"PDB: {pdb_up}  expected: {expected}")
        print(f"{'─' * 70}")
        result = process_entry(entry, debug=True)
        print(f"  RESULT: is_cyclic={result['is_cyclic']}  "
              f"bonds={result['bonds_detected']}  "
              f"p2smi_feasible={result['p2smi_feasible']}  "
              f"p2smi_label={result['p2smi_label']}")
        print(f"  header: {result['p2smi_header']}")
        print(f"  GT: {result['ground_truth']}")

# ── Summary ────────────────────────────────────────────────────────────────────

def print_summary(results: list[dict]) -> None:
    cnt: dict[str, int] = {
        'HT': 0, 'SS': 0, 'SCSC': 0, 'SCNT_SCCT': 0,
        'STAPLE': 0, 'BICYCLIC_PLUS': 0, 'NO_BOND': 0,
    }
    feasible = 0
    not_feasible = 0

    for r in results:
        label = r.get('p2smi_label', '')
        if label == 'HT':
            cnt['HT'] += 1
        elif label == 'SS':
            cnt['SS'] += 1
        elif label == 'SCSC':
            cnt['SCSC'] += 1
        elif label in ('SCNT', 'SCCT'):
            cnt['SCNT_SCCT'] += 1
        elif label == 'STAPLE':
            cnt['STAPLE'] += 1
        elif label in ('BICYCLIC', 'MULTICYCLIC'):
            cnt['BICYCLIC_PLUS'] += 1
        elif label == 'NO_BOND':
            cnt['NO_BOND'] += 1

        if r.get('p2smi_feasible') == 'YES':
            feasible += 1
        else:
            not_feasible += 1

    print("\n=== Detection Summary ===")
    print("Bond types found:")
    print(f"  {'HT':<16}: {cnt['HT']}")
    print(f"  {'SS':<16}: {cnt['SS']}")
    print(f"  {'SCSC':<16}: {cnt['SCSC']}")
    print(f"  {'SCNT/SCCT':<16}: {cnt['SCNT_SCCT']}")
    print(f"  {'STAPLE':<16}: {cnt['STAPLE']}")
    print(f"  {'BICYCLIC+':<16}: {cnt['BICYCLIC_PLUS']}   (multiple non-staple bonds — p2smi cannot handle)")
    print(f"  {'NO_BOND':<16}: {cnt['NO_BOND']}   (inspect manually)")
    print("\np2smi feasibility:")
    print(f"  {'Feasible':<16}: {feasible}")
    print(f"  {'Not feasible':<16}: {not_feasible}")

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description='Detect cyclization type from PDB mmCIF data.')
    parser.add_argument('--test',  action='store_true', help='Run 6 test cases with debug output')
    parser.add_argument('--limit', type=int, default=None, metavar='N')
    args = parser.parse_args()

    with open(CSV_IN, newline='') as f:
        entries = [{k.strip(): v.strip() for k, v in row.items()}
                   for row in csv.DictReader(f)]

    entries_by_pdb = {e['PDB'].strip().upper(): e for e in entries}

    if args.test:
        run_test_cases(entries_by_pdb)
        return

    if args.limit is not None:
        entries = entries[:args.limit]
        print(f"WARNING: --limit {args.limit} active — not a full run\n")

    existing = load_existing_results()
    print(f"Entries in CSV    : {len(entries)}")
    print(f"Already processed : {len(existing)} (will skip)\n")

    all_results: list[dict] = []

    for i, entry in enumerate(entries, 1):
        pdb_id = entry['PDB'].strip().upper()
        gt = entry.get('type', '')

        if pdb_id in existing:
            continue

        result = process_entry(entry)
        append_result(result)
        all_results.append(result)

        bonds_str  = result['bonds_detected'] or 'none'
        feasible   = result['p2smi_feasible']
        print(f"[{i:>4}/{len(entries)}] {pdb_id:<6} | bonds: {bonds_str:<40} | feasible: {feasible:<4} | GT: {gt}")

        time.sleep(0.05)

    print_summary(all_results)
    print(f"\nResults written to: {RESULTS_CSV}")


if __name__ == '__main__':
    main()
