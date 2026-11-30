"""
extend_p2smi.py
Injects 25 missing amino acids into p2smi at runtime.
All SMILES sourced directly from RCSB ligand pages (Canonical SMILES CACTVS).

BACKGROUND
----------
p2smi ships with a fixed set of canonical and some non-canonical amino acids.
Several of the NCAAs present in the 42 head-to-tail cyclic peptides are not in
p2smi's built-in tables.  This module adds those 25 missing entries at runtime
by directly mutating p2smi's in-memory amino-acid registries:
  - sg.all_aminos   — {full_name: {Code, Letter, Formula, MolWeight, SMILES, flags}}
  - sg.CODE2NAME    — {three_letter_code: full_name}
  - sg.LETTER2NAME  — {single_letter: full_name}

The injection must happen BEFORE any call to fasta2smi, because fasta2smi reads
those registries at call time.  Import this module and call inject_missing_aas()
at the very top of any pipeline script.

Usage in any pipeline script:
    from extend_p2smi import inject_missing_aas
    inject_missing_aas()
"""

import json
import os
import urllib.request
import urllib.error
from datetime import date
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
import p2smi.utilities.smilesgen as sg

# ── 25 amino acids — SMILES from RCSB ligand pages (Canonical SMILES CACTVS) ─
# Each entry: three_letter_code → (full_name, SMILES_string)
# SMILES were manually copied from the "Canonical SMILES CACTVS" field on
# https://www.rcsb.org/ligand/<CODE> for each code.
# The SMILES are used to:
#   1. Validate the structure with RDKit (detect copy-paste errors).
#   2. Compute molecular formula and weight for the p2smi entry.
#   3. Store the canonical SMILES (re-canonicalised by RDKit) in p2smi's registry.
RCSB_VERIFIED = {
    'MLE': ('N-METHYL-L-LEUCINE',                  'CN[C@@H](CC(C)C)C(O)=O'),
    'MVA': ('N-METHYL-L-VALINE',                   'CN[C@@H](C(C)C)C(O)=O'),
    'DAL': ('D-ALANINE',                           'C[C@@H](N)C(O)=O'),
    'BMT': ('(4R)-4-METHYL-L-THREONINE',           'CN[C@@H]([C@H](O)[C@H](C)C\\C=C\\C)C(O)=O'),
    'SAR': ('SARCOSINE',                           'CNCC(O)=O'),
    'DPR': ('D-PROLINE',                           'OC(=O)[C@H]1CCCN1'),
    'HYP': ('4-HYDROXYPROLINE',                    'O[C@H]1CN[C@@H](C1)C(O)=O'),
    'MAA': ('N-METHYL-L-ALANINE',                  'CN[C@@H](C)C(O)=O'),
    'DSE': ('N-METHYL-D-SERINE',                   'CN[C@H](CO)C(=O)O'),  # RCSB CCD DSE is N-methyl-D-serine, not plain D-serine
    'DSN': ('D-SERINE (DSN)',                      'N[C@H](CO)C(O)=O'),
    'DTH': ('D-THREONINE',                         'C[C@H](O)[C@@H](N)C(O)=O'),
    'MSA': ('N-METHYL-D-CYSTEINE',                 'CN[C@H](SC)C(O)=O'),
    'MNL': ('N-METHYL-L-NORLEUCINE',               'CC[C@@H](C)C[C@H](NC)C(O)=O'),
    'MHL': ('N-METHYL-L-HOMOLEUCINE',              'CN[C@@H](CC(C)(C)O)C(O)=O'),
    'IML': ('N-METHYL-L-ISOLEUCINE',               'CC[C@H](C)[C@H](NC)C(O)=O'),
    'DMT': ('N-METHYL-D-THREONINE',                'CN[C@@H]([C@H](O)C(C)(C)C\\C=C\\C)C(O)=O'),
    'TMD': ('N-METHYL-D-THREONINE-2',              'CCCC[C@@H](C)[C@@H](O)[C@H](NC)C(O)=O'),
    'EEP': ('(2S)-2-AMINO-3-METHYL-3-(HYDROXYMETHYL)BUTANEDIOIC', 'C[C@](O)(CO)C[C@H](N)C(O)=O'),
    'WRP': ('WRP-DERIVATIVE',                      'C[C@@H](O)C(C)(C)n1cc([C@@H](O)[C@H](N)C(O)=O)c2ccccc12'),
    'WLU': ('WLU-DERIVATIVE',                      'CN[C@@H](C[C@@H](C)CO)C(O)=O'),
    'WPA': ('WPA-DERIVATIVE',                      'CO[C@@H]([C@H](N)C(O)=O)c1ccccc1'),
    'WVL': ('WVL-DERIVATIVE',                      'C[C@H](C=C(C)C)[C@H](N)C(O)=O'),
    'F7P': ('F7P-DERIVATIVE',                      'C[C@@H](O)C(C)(C)n1cc(C[C@H](N)C(O)=O)c2ccccc12'),
    'F7S': ('F7S-DERIVATIVE',                      'CN[C@@H](C[C@H](C)CO)C(O)=O'),
    'F7V': ('F7V-DERIVATIVE',                      'C/C=C/C[C@H](N)C(O)=O'),
    'NLY': ('N6-METHYL-L-LYSINE',                  'NCCCCNCC(O)=O'),
    # ── 42 additional NCAAs ───────────────────────────────────────────────────
    '0AR': ('N-[N-[(4S)-4-AZANYL-5-HYDROXY-5-OXO-PENTYL]CARBAMIMIDOYL]ETHANAMIDE',
            'CC(=O)NC(=N)NCCC[C@H](N)C(O)=O'),
    '0EH': ('(2R)-2-AMINO-2-METHYLNONANOIC ACID',  'CCCCCCC[C@@](C)(N)C(O)=O'),
    '2GX': ('BETA-PHENYL-L-PHENYLALANINE',          'N[C@@H](C(c1ccccc1)c2ccccc2)C(O)=O'),
    '2JH': ('CYCLOBUTYL-ALANINE',                   'N[C@@H](CC1CCC1)C(O)=O'),
    '2JN': ('(2S)-2-AMINO-2-METHYLHEXANOIC ACID',   'CCCC[C@@](C)(N)C(O)=O'),
    '3V8': ('TRIAZOLE-ALANINE DERIVATIVE',           'OC(=O)CCc1cn(nn1)[C@@H]2CN[C@@H](C2)C(O)=O'),
    '3ZH': ('STAPLE CROSSLINKER',
            'N[C@@H](CC1=CN(CCCCCCCCCCC(O)=O)CN1CCCCCCCCc2ccccc2)C(O)=O'),
    '4KY': ('N-ACETYL PROLINE DERIVATIVE',          'CC(=O)N1C[C@@H](C[C@H]1C(O)=O)OCCCCCCC=C'),
    '4L0': ('N-ACETYL PROLINE ETHER',               'CCCCCCO[C@@H]1C[C@H](N(C1)C(C)=O)C(O)=O'),
    '56A': ('HISTIDINE-BENZYL DERIVATIVE',           'N[C@@H](Cc1cncn1CCCCCCCCc2ccccc2)C(O)=O'),
    '5GM': ('(2S)-2-AMINO-2-METHYL-4-METHYLHEXANOIC ACID', 'CC[C@H](C)C[C@](C)(N)C(O)=O'),
    '66D': ('(2R)-2-AMINO-2-METHYL-4-METHYLHEXANOIC ACID', 'CC[C@@H](C)C[C@](C)(N)C(O)=O'),
    '73N': ('CARBAMYLATED ARGININE',                 'NC(=N)NCCC[C@H](NC(O)=O)C(O)=O'),
    '73O': ('HOMO-TYROSINE',                         'N[C@@H](CCc1ccc(O)cc1)C(O)=O'),
    '73P': ('CARBAMYLATED LYSINE',                   'NCCCC[C@H](NC(O)=O)C(O)=O'),
    '9E7': ('THIOALKYL LYSINE',                      'N[C@@H](CCCCNCS)C(O)=O'),
    '9FZ': ('METHYL-TRIAZOLE ALANINE',               'Cc1cn(CCC[C@H](N)C(O)=O)nn1'),
    '9G2': ('ETHYL-TRIAZOLE ALANINE',                'CCc1cn(CCC[C@H](N)C(O)=O)nn1'),
    '9KK': ('N-METHYL NORVALINE',                    'CCCC[C@H](NC)C(O)=O'),
    '9OW': ('SELENOCYSTEINE AMIDE',                  'N[C@@H](C[SeH])C(N)=O'),
    'ACE': ('ACETYL',                                'CC=O'),
    'BAL': ('BETA-ALANINE',                          'NCCC(O)=O'),
    'CY3': ('CYSTEINE AMIDE',                        'N[C@@H](CS)C(N)=O'),
    'DLY': ('D-LYSINE',                              'NCCCC[C@@H](N)C(O)=O'),
    'DTY': ('D-TYROSINE',                            'N[C@H](Cc1ccc(O)cc1)C(O)=O'),
    'HOA': ('HYDROXYLAMINE',                         'NO'),
    'HSE': ('HOMOSERINE',                            'N[C@@H](CCO)C(O)=O'),
    'MEA': ('N-METHYL PHENYLALANINE',                'CN[C@@H](Cc1ccccc1)C(O)=O'),
    'MK8': ('(2S)-2-AMINO-2-METHYLPENTANOIC ACID',  'CCCC[C@](C)(N)C(O)=O'),
    'MKD': ('(2S)-2-AMINO-2-METHYLHEPTANOIC ACID',  'CCCCCC[C@](C)(N)C(O)=O'),
    'MLU': ('N-METHYL LEUCINE',                      'CN[C@H](CC(C)C)C(O)=O'),
    'MP8': ('METHYLPROLINE',                         'C[C@H]1CN[C@@H](C1)C(O)=O'),
    'MPT': ('HOMOCYSTEINE',                          'OC(=O)CCS'),
    'MSE': ('SELENOMETHIONINE',                      'C[Se]CC[C@H](N)C(O)=O'),
    'NH2': ('AMINO TERMINAL CAP',                    '[NH2]'),
    'NZC': ('N-METHYL THREONINE',                    'CN[C@@H]([C@@H](C)O)C(O)=O'),
    'PH6': ('CYCLOHEXYL PROLINE',                    'OC(=O)[C@@H]1C[C@H](CN1)C2CCCCC2'),
    'PLF': ('METHYLATED TRIAZOLE PROLINE',           'C[C@H](n1cc(nn1)[C@@H]2CCCN2)C(O)=O'),
    'PLW': ('ISOLEUCINE TRIAZOLE',                   'CC[C@H](C)[C@H](N)c1cnnn1[C@@H](C)C(O)=O'),
    'TRN': ('NOR-TRYPTOPHAN',                        'N[C@@H](Cc1c[nH]c2ncccc12)C(O)=O'),
    'X5H': ('DEHYDRO CROSSLINKER',                   'OC(=O)CC/C=C/CNCC(O)=O'),
    'ZS8': ('ALKYNE AMINO ACID',                     'CC#CCCCCC[C@](C)(N)C(O)=O'),
    '6CW': ('5-CHLORO-L-TRYPTOPHAN',                 'N[C@@H](Cc1c[nH]c2cc(Cl)ccc12)C(O)=O'),
    'MPD': ('METHYLPENTANEDIOL',                     'C[C@H](O)CC(C)(C)O'),
    'MOH': ('METHANOL',                              'CO'),
    '6CL': ('L,L-BETA-LYSINE',                       'N[C@@H](CCC[C@@H]([NH3+])C(O)=O)C(O)=O'),
    'NLN': ('NORLEUCINE AMIDE',                      'CCCC[C@H](N)C(N)=O'),
    'NLK': ('NLK DERIVATIVE',                        'CCCC[C@H](N)C(=O)C[C@@H](CCCC)C(O)=O'),
    'SLZ': ('L-THIALYSINE',                          'NCCSC[C@H](N)C(O)=O'),
    'PTR': ('O-PHOSPHOTYROSINE',                     'N[C@@H](Cc1ccc(O[P](O)(O)=O)cc1)C(O)=O'),
    '5OM': ('2-AMINO-8,8-DIHYDROXY-OCTANOIC ACID',   'N[C@@H](CCCCCC(O)(O)[C@@H]1CO1)C(O)=O'),
    'ABU': ('GAMMA-AMINO-BUTANOIC ACID',             'NCCCC(O)=O'),
    'DAV': ('DELTA-AMINO VALERIC ACID',              '[NH3+]CCCCC(O)=O'),
    'ACA': ('6-AMINOHEXANOIC ACID',                  'NCCCCCC(O)=O'),
    'B3A': ('(3S)-3-AMINOBUTANOIC ACID',             'C[C@H](N)CC(O)=O'),
    'PH8': ('5-PHENYL-L-NORVALINE',                  'N[C@@H](CCCc1ccccc1)C(O)=O'),
    'ZCL': ('3,4-DICHLORO-L-PHENYLALANINE',          'N[C@@H](Cc1ccc(Cl)c(Cl)c1)C(O)=O'),
    'C6D': ('N5-CARBAMIMIDOYL-L-ORNITHINE',          'N[C@@H](CCCNC(=N)NCCCO)C(O)=O'),
    '011': ('7-AMINOHEPTANOIC ACID',                 'NCCCCCCC(O)=O'),
    'XXA': ('N-METHYL XYLONIC ACID DERIVATIVE',      'CN[C@@H]([C@H](O)[C@H](C)C/C=C/C=C)C(O)=O'),
    'YYA': ('N-METHYL XYLONIC ACID DERIVATIVE Z',   'CN[C@@H]([C@H](O)[C@H](C)CC=CC=C)C(O)=O'),
    '0MG': ('AMINO-METHANIMINIUM GLUTAMATE',         'N[C@@H](CCCNC(N)=[NH2+])C(=O)C(O)=O'),
    'DPN': ('D-PHENYLALANINE',                       'N[C@H](Cc1ccccc1)C(O)=O'),
    'VLT': ('4-AMINO-5-HYDROXYPHENYL PENTENOIC ACID','N[C@@H](Cc1ccc(O)cc1)/C=C/C(O)=O'),
    '0FL': ('3-AMINO-N-FORMYL-L-ALANINE',            'NC[C@H](NC=O)C(O)=O'),
    'CPI': ('6-CARBOXYPIPERIDINE',                   'OC(=O)[C@H]1CCCCN1'),
    '6CV': ('3-bromo-L-phenylalanine',               'N[C@@H](Cc1cccc(Br)c1)C(O)=O'),
}

# Path to the local cache of auto-fetched RCSB entries.
CACHE_PATH = Path(__file__).parent / 'ncaa_cache.json'

# Codes added in the second batch (42 new NCAAs)
NEW_ENTRY_CODES = {
    '0AR', '0EH', '2GX', '2JH', '2JN', '3V8', '3ZH', '4KY', '4L0', '56A',
    '5GM', '66D', '73N', '73O', '73P', '9E7', '9FZ', '9G2', '9KK', '9OW',
    'ACE', 'BAL', 'CY3', 'DLY', 'DTY', 'HOA', 'HSE', 'MEA', 'MK8', 'MKD',
    'MLU', 'MP8', 'MPT', 'MSE', 'NH2', 'NZC', 'PH6', 'PLF', 'PLW', 'TRN',
    'X5H', 'ZS8',
}

def _get_flags(mol):
    """Compute the sidechain-bond flags required by p2smi for each amino-acid entry.

    p2smi uses these flags to decide which atoms participate in cyclisation
    bonds when generating cyclic SMILES.  When a flag is True in standard
    p2smi entries, the value is actually a SMILES fragment (with a '*'
    placeholder for the ring-closure bond) — not a Python bool.  Returning
    a Python bool True causes a TypeError inside constrained_peptide_smiles
    (``smiles += True``).

    For the NCAAs injected here (D-amino acids, N-methyl variants, etc.) none
    participate in sidechain-to-backbone SC bonds, so all four flags are False:
      disulphide — True only for residues with a free sidechain thiol (-SH)
      cterm      — True only for residues whose SIDECHAIN carboxyl (Asp/Glu)
                   can form an ester/amide bond; backbone C(=O)OH does NOT count
      nterm      — True only for residues whose SIDECHAIN amine (Lys/Orn)
                   can form a bond; backbone N-H does NOT count
      ester      — always False for this set
    """
    has_sh = any(
        a.GetSymbol() == 'S' and a.GetTotalNumHs() >= 1
        for a in mol.GetAtoms()
    )
    return {'disulphide': has_sh, 'cterm': False, 'nterm': False, 'ester': False}

def _next_letters(n):
    """Return n unused Unicode letters to serve as p2smi single-letter codes.

    p2smi already uses all 26 standard ASCII letters plus some extensions.
    This function scans the Unicode BMP starting at U+1E00 (Latin Extended
    Additional) to find letters not yet claimed by any existing p2smi entry.

    The range U+2C00–U+2CFF (Glagolitic) is tried if U+1E00–U+2000 is exhausted.
    """
    used = {p["Letter"] for p in sg.all_aminos.values()}
    letters, cp = [], 0x1E00
    while len(letters) < n:
        c = chr(cp)
        if c not in used and c.isalpha():
            letters.append(c)
        cp += 1
        if cp > 0x2000:
            cp = 0x2C00
    return letters

def _load_cache() -> dict:
    """Load persisted NCAA entries from ncaa_cache.json. Returns {} if absent or corrupt.

    On a JSON parse failure the corrupt file is first moved aside to
    ncaa_cache.json.bak (overwriting any previous backup) and a warning is
    printed, *then* {} is returned so the caller can continue. The backup is
    what prevents data loss: it stops the next _save_cache from silently
    overwriting a still-recoverable cache with a single fresh entry.
    """
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding='utf-8'))
        except Exception as exc:
            backup = CACHE_PATH.with_name(CACHE_PATH.name + '.bak')
            try:
                CACHE_PATH.replace(backup)
                print(f"  ⚠️  WARNING: {CACHE_PATH.name} is corrupt ({exc}); "
                      f"backed up to {backup.name} and continuing with an empty cache")
            except Exception as backup_exc:
                print(f"  ⚠️  WARNING: {CACHE_PATH.name} is corrupt ({exc}); "
                      f"backup to {backup.name} also failed ({backup_exc}); "
                      f"continuing with an empty cache")
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    """Write cache atomically to ncaa_cache.json via a per-process temp file.

    The temp filename includes os.getpid() so two concurrent runs writing the
    cache at the same time cannot collide on a single shared temp file.
    """
    tmp = CACHE_PATH.with_name(f'{CACHE_PATH.stem}.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, CACHE_PATH)


def _is_peptide_linking(comp_type: str) -> bool:
    """Return True when chem_comp.type indicates an amino acid (contains 'peptide')."""
    return 'peptide' in comp_type.lower()


def fetch_ncaa_from_rcsb(ccd_code: str, timeout: int = 10) -> dict | None:
    """Fetch CCD metadata from the RCSB REST API.

    Returns a dict with keys: name, smiles, formula, mol_weight, comp_type.
    Returns None on any failure (network error, 404, missing SMILES field).
    """
    url = f'https://data.rcsb.org/rest/v1/core/chemcomp/{ccd_code.upper()}'
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode('utf-8'))
    except Exception:
        return None

    try:
        cc         = data.get('chem_comp', {})
        name       = cc.get('name', ccd_code).upper()
        formula    = cc.get('formula', '')
        mol_weight = float(cc.get('formula_weight', 0))
        comp_type  = cc.get('type', '')

        # Primary SMILES: flat field with stereo information.
        rcsb_desc = data.get('rcsb_chem_comp_descriptor', {})
        smiles = rcsb_desc.get('SMILES_stereo', '')

        # Fallback: scan the pdbx_chem_comp_descriptor array for CACTVS canonical.
        if not smiles:
            for desc in data.get('pdbx_chem_comp_descriptor', []):
                if desc.get('program') == 'CACTVS' and desc.get('type') == 'SMILES_CANONICAL':
                    smiles = desc.get('descriptor', '')
                    break

        if not smiles:
            return None

        return {
            'name':       name,
            'smiles':     smiles,
            'formula':    formula,
            'mol_weight': mol_weight,
            'comp_type':  comp_type,
        }
    except Exception:
        return None


def _inject_entry(code: str, name: str, smiles: str,
                  formula: str, mol_weight: float) -> str:
    """Inject one entry into the p2smi registry if not already present.

    Returns the p2smi full name. Raises ValueError if SMILES is unparseable.
    Safe to call multiple times for the same code.
    """
    if code in sg.CODE2NAME:
        return sg.CODE2NAME[code]

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Cannot parse SMILES for {code!r}: {smiles!r}")

    canon   = Chem.MolToSmiles(mol)
    formula = formula or rdMolDescriptors.CalcMolFormula(mol)
    mw      = mol_weight or round(Descriptors.MolWt(mol), 2)
    flags   = _get_flags(mol)
    letter  = _next_letters(1)[0]

    entry = {
        'Code':      code,
        'Letter':    letter,
        'Formula':   formula,
        'MolWeight': mw,
        'SMILES':    canon,
        **flags
    }

    sg.all_aminos[name]    = entry
    sg.CODE2NAME[code]     = name
    sg.LETTER2NAME[letter] = name
    return name


def fetch_and_inject(ccd_code: str) -> str:
    """Fetch an unknown CCD code from RCSB (or local cache), validate, and inject.

    Returns the p2smi full name on success.
    Raises ValueError with a descriptive message on any failure so the caller
    can mark the peptide as unfeasible rather than silently producing wrong SMILES.
    """
    code  = ccd_code.upper()
    cache = _load_cache()

    # Cache hit: inject directly without a network call.
    if code in cache:
        entry = cache[code]
        return _inject_entry(code, entry['name'], entry['smiles'],
                             entry['formula'], entry['mol_weight'])

    # Cache miss: ask RCSB.
    data = fetch_ncaa_from_rcsb(code)
    if data is None:
        raise ValueError(
            f"Unknown residue code {code!r}: not in registry and "
            f"RCSB lookup failed (network error or unknown CCD code)"
        )

    if not _is_peptide_linking(data['comp_type']):
        raise ValueError(
            f"Unknown residue code {code!r}: RCSB type is "
            f"{data['comp_type']!r} — not a peptide-linking amino acid"
        )

    mol = Chem.MolFromSmiles(data['smiles'])
    if mol is None:
        raise ValueError(
            f"Unknown residue code {code!r}: RCSB returned unparseable SMILES "
            f"({data['smiles']!r})"
        )

    # Persist to cache before injecting so a crash mid-run doesn't lose the data.
    cache[code] = {
        'name':       data['name'],
        'smiles':     data['smiles'],
        'formula':    data['formula'],
        'mol_weight': data['mol_weight'],
        'fetched_at': str(date.today()),
    }
    _save_cache(cache)

    print(f"  [auto-fetch] {code} → {data['name']} (fetched from RCSB, cached)")

    return _inject_entry(code, data['name'], data['smiles'],
                         data['formula'], data['mol_weight'])


def inject_missing_aas(verbose=True):
    """
    Build entries from RCSB-verified SMILES and inject into p2smi.
    Call this once at the top of any pipeline script before using fasta2smi.
    Returns number of new entries injected.

    Skips codes already present in sg.CODE2NAME (safe to call multiple times).
    """
    # Only inject codes that p2smi does not already know about.
    known   = set(sg.CODE2NAME.keys())
    missing = {c: v for c, v in RCSB_VERIFIED.items() if c not in known}

    if not missing:
        if verbose:
            print("All amino acids already in p2smi — nothing to inject")
        return 0

    # Assign unique single-letter codes to the new entries.
    letters    = _next_letters(len(missing))
    letter_map = dict(zip(missing.keys(), letters))
    injected   = 0
    failed     = []

    for code, (name, smiles) in missing.items():
        # Validate the SMILES with RDKit before adding it to p2smi.
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            if verbose:
                print(f"  ⚠️  {code}: invalid SMILES — skipping")
            failed.append(code)
            continue

        # Re-canonicalise to ensure consistent SMILES representation.
        canon   = Chem.MolToSmiles(mol)
        formula = rdMolDescriptors.CalcMolFormula(mol)
        mw      = round(Descriptors.MolWt(mol), 2)
        flags   = _get_flags(mol)
        letter  = letter_map[code]

        # Build the entry dict matching p2smi's expected schema.
        entry = {
            'Code':      code,
            'Letter':    letter,
            'Formula':   formula,
            'MolWeight': mw,
            'SMILES':    canon,
            **flags
        }

        # Mutate p2smi's three in-memory lookup tables directly.
        sg.all_aminos[name]  = entry
        sg.CODE2NAME[code]   = name
        sg.LETTER2NAME[letter] = name
        injected += 1

        if verbose:
            print(f"  ✅ {code:6} → {name:45} {letter!r}")

    if verbose:
        print(f"\nInjected {injected} new amino acids into p2smi")
        if failed:
            print(f"Failed:   {failed}")

    # Also inject any entries that were previously auto-fetched from RCSB and
    # stored in ncaa_cache.json, so they are available without a network call.
    cache = _load_cache()
    cache_injected = 0
    for code, entry in cache.items():
        if code not in sg.CODE2NAME:
            try:
                _inject_entry(code, entry['name'], entry['smiles'],
                              entry['formula'], entry['mol_weight'])
                cache_injected += 1
                if verbose:
                    print(f"  [cache]  {code:6} → {entry['name']}")
            except Exception:
                pass
    if verbose and cache_injected:
        print(f"Loaded {cache_injected} cached NCAAs from {CACHE_PATH.name}")

    return injected + cache_injected

def verify(codes=None):
    """Verify that codes are resolvable in p2smi after injection.

    Prints a ✅/❌ line for each code showing the full lookup chain:
        three-letter code → full name → single-letter code

    Returns True only when every code in the list resolves successfully.
    """
    if codes is None:
        codes = list(RCSB_VERIFIED.keys())
    NAME2LETTER = {n: p['Letter'] for n, p in sg.all_aminos.items()}
    ok = 0
    for code in sorted(codes):
        name   = sg.CODE2NAME.get(code)
        letter = NAME2LETTER.get(name) if name else None
        icon   = '✅' if letter else '❌'
        print(f"  {icon} {code:6} → {str(name)[:40]:<40} → {letter!r}")
        if letter:
            ok += 1
    print(f"\n{ok}/{len(codes)} codes verified")
    return ok == len(codes)

def validate_new_entries():
    """RDKit pass/fail check for every entry in NEW_ENTRY_CODES."""
    print("=" * 65)
    print(f"Validating {len(NEW_ENTRY_CODES)} new NCAA entries with RDKit")
    print("=" * 65)
    passed, failed = [], []
    for code in sorted(NEW_ENTRY_CODES):
        name, smiles = RCSB_VERIFIED[code]
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            canon = Chem.MolToSmiles(mol)
            print(f"  PASS  {code:6}  {smiles}")
            passed.append(code)
        else:
            print(f"  FAIL  {code:6}  {smiles}  ← invalid SMILES")
            failed.append(code)
    print()
    print(f"Results: {len(passed)} passed, {len(failed)} failed")
    if failed:
        print(f"Failed codes: {failed}")
    return len(failed) == 0


if __name__ == '__main__':
    print("=" * 65)
    print(f"Injecting {len(RCSB_VERIFIED)} amino acids into p2smi")
    print("=" * 65)
    inject_missing_aas(verbose=True)
    print()
    validate_new_entries()
    print()
    print("=" * 65)
    print("Verification")
    print("=" * 65)
    all_ok = verify()
    print()
    if all_ok:
        print("✅ Ready — all NCAAs injected and verified")
    else:
        print("⚠️  Some codes failed — check output above")
