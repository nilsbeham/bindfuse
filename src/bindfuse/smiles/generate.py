"""
smiles_gen.py: Cyclic peptide SMILES generator
================================================

WHY THIS MODULE EXISTS
----------------------
p2smi builds SMILES by concatenating residue SMILES strings and manually
inserting ring-closure digits (e.g. "1" in "N1...C1"). That approach breaks
the moment two residues both use the same digit internally (e.g. an aromatic
ring "c1...c1" inside an NCAA clashing with the ring-closure "1"). It also
cannot handle NCAAs that appear at the ring-closing positions, because p2smi
has no way to know which atom within the NCAA SMILES to bond to.

This module replaces string concatenation with proper RDKit molecule assembly:
residues are added atom-by-atom to an RWMol (mutable molecule graph), the
ring-closing bond is added directly between the correct RDKit atoms, and only
then is MolToSmiles called once to produce the final SMILES. There are no
string-level ring-closure numbers to clash.


THE FIVE-STAGE PIPELINE
-----------------------
Given tokens = ['GLY', 'GLY'] and an HT ring bond, the pipeline is:

  Stage 1  get_residue_name()
           'GLY' → 'Glycine'  (p2smi internal name lookup)

  Stage 2  build_linear_mol(['Glycine', 'Glycine'])
           Assembles a linear GLY-GLY dipeptide as one RWMol.
           Key operation: for each new residue, find the carboxyl C and its
           terminal -OH in the PREVIOUS residue, delete the -OH, and add a
           C–N peptide bond to the new residue's backbone N.

           After adding GLY2, the molecule looks like:
               N(0)–C(1)–C(2)=O(3)–N(4)–C(5)–C(6)=O(7)–OH(8)
                    GLY1 (atoms 0-3)     GLY2 (atoms 4-8)
                              └──────────────┘
                              peptide bond just formed

           Returns: (rwmol, residue_ranges)
           residue_ranges = [(0,3), (4,8)]
           Each (start,end) is the inclusive global atom index range for
           that residue in the assembled molecule.

  Stage 3  _local_atom_names(rwmol, start, res_smiles)
           For each residue, figures out which global atom index corresponds
           to which PDB atom name (N, CA, CB, SG, NZ, …).
           Works by parsing the original single-residue SMILES to find the
           N→CA→C=O backbone, then BFS from CA into the sidechain.

           For GLY1 (start=0): {N:0, CA:1, C:2, O:3}
           For GLY2 (start=4): {N:4, CA:5, C:6, O:7}
           Note: OXT (the terminal -OH) is excluded from the map because it
           was already removed from rwmol during Stage 2.

  Stage 4  build_atom_map()  (orchestrates Stages 2+3)
           Returns atom_map = {1: {N:0,CA:1,C:2,O:3}, 2: {N:4,CA:5,C:6,O:7}}
           This is the lookup table for Stage 5: "give me the index of atom
           'N' in residue 1" → 0.

  Stage 5  _apply_ring_bonds()
           For HT: look up atom_map[1]['N']=0 and atom_map[2]['C']=6.
           Call _fix_carboxyl(rwmol, 6): this finds and removes the terminal
           -OH at index 8, leaving C(6)=O(7) ready to accept a bond.
           AddBond(0, 6, SINGLE) closes the ring.
           Final molecule (8 atoms):
               N(0)–C(1)–C(2)=O(3)–N(4)–C(5)–C(6)=O(7)
                └──────────────────────────────────────┘
                              HT ring-closing bond

  MolToSmiles → 'O=C1CNC(=O)CN1'  (cyclo-GLY-GLY)


CYCLIZATION TYPES AND HOW THEY BECOME RINGS
--------------------------------------------
HT  (head-to-tail):
    The ring IS the backbone. N of residue 1 bonds directly to C of last
    residue. All backbone atoms are part of the ring. No free termini.

SS  (disulfide, e.g. CYS₁–ALA₂–CYS₃):
    Only the S–S bond closes the ring. The macrocycle runs:
        SG₁ → CB₁ → CA₁ → C₁ → N₂ → CA₂ → C₂ → N₃ → CA₃ → CB₃ → SG₃
        └──────────────────── S–S bond ──────────────────────────────────┘
    The backbone N-terminus (H₂N–) and C-terminus (–COOH) are free dangling
    groups on ring atoms, NOT part of the ring.

SCSC/SCNT/SCCT:
    Similar to SS: the ring runs through sidechain atoms + backbone backbone +
    the closing bond. Termini remain free unless one endpoint IS the terminal
    N or C (SCNT/SCCT).


VALIDATION (5 checks in validate_smiles)
-----------------------------------------
Check 1: RDKit can parse the SMILES at all.
Check 2: The molecule has ≥1 ring (ring closure did not silently fail).
Check 3: Molecular weight matches sum of residue registry MWs minus bond losses
         (18.015 Da per amide/ester, 2.016 Da per S–S or C–C).
Check 4: All tetrahedral chiral centres have @/@@ assigned (warning only).
Check 5: Heavy atom count matches the same sum-minus-losses arithmetic.

Gap: none of these checks verify WHICH two atoms are at the ring junction.
A bond to the wrong sidechain atom (CB instead of SG) can pass all 5 checks
if MW and atom count happen to match. _check_backbone_integrity catches the
assembly-level errors that feed such cases.
"""

from rdkit import Chem
from rdkit.Chem import RWMol, AllChem
from dataclasses import dataclass
import p2smi.utilities.smilesgen as sg
from .extend_p2smi import inject_missing_aas

inject_missing_aas(verbose=False)


#: Vintage stamp for the molecule GRAPH this module builds.
#:
#: Written into `affinity_smiles_results.csv` by build_fasta_pipeline, and read
#: back by the Pose B / Pose C drivers' `assert_molecule_identity`. Its only job
#: is to let a driver tell two very different failures apart:
#:
#:   * the reconstructed ligand disagrees with the canonical record because the
#:     driver's own logic is wrong  -> a real bug, must stop the entry;
#:   * it disagrees because the record was written by an OLDER builder and the
#:     canonical molecule has legitimately changed since  -> stale artifact,
#:     the driver is fine, the CSV needs regenerating.
#:
#: Before this existed the two were indistinguishable, so a molecule-level fix
#: (caps, ring systems, backbone-N) surfaced as 39 spurious "reconstruction
#: diverged" errors and took both CPSet drivers down with it.
#:
#: BUMP THIS whenever a change alters the molecule graph produced for the same
#: (tokens, ring_bonds, caps) inputs. Forgetting to bump is the SAFE direction:
#: the mismatch then reports as a genuine error and you investigate. Bumping
#: unnecessarily is also safe: entries report STALE, which is non-fatal and
#: merely asks for a rebuild. An absent stamp (any CSV written before this
#: mechanism) counts as an older builder.
MOLECULE_BUILDER_VERSION = "2026-08-04.caps-v1"


@dataclass
class RingBond:
    """One ring-closing bond as reported by detect_cyclization.

    pos1/pos2 are 1-based positions in the token list.
    atom1/atom2 are PDB atom names (e.g. 'SG', 'NZ', 'C4').
    For HT bonds atom1='N' and atom2='C' are set by convention in
    _ring_bonds_from_det; the actual residue positions are 1 and n_res.
    """
    pos1: int
    atom1: str
    pos2: int
    atom2: str
    bond_type: str  # 'HT', 'SS', 'SCSC', 'SCNT', 'SCCT'


# Standard 20 AAs: 3-letter CCD → p2smi full name.
# sg.CODE2NAME covers NCAAs injected by extend_p2smi; this dict covers the
# canonical 20 so we never have to rely on the full-name search loop for them.
_STD_CCD = {
    'ALA': 'L-Alanine',       'ARG': 'L-Arginine',    'ASN': 'L-Asparagine',
    'ASP': 'L-Aspartic_Acid', 'CYS': 'L-Cysteine',    'GLN': 'L-Glutamine',
    'GLU': 'L-Glutamic_Acid', 'GLY': 'Glycine',        'HIS': 'L-Histidine',
    'ILE': 'L-Isoleucine',    'LEU': 'L-Leucine',      'LYS': 'L-Lysine',
    'MET': 'L-Methionine',    'PHE': 'L-Phenylalanine','PRO': 'L-Proline',
    'SER': 'L-Serine',        'THR': 'L-Threonine',    'TRP': 'L-Tryptophan',
    'TYR': 'L-Tyrosine',      'VAL': 'L-Valine',
}


def get_residue_name(ccd_code: str) -> str:
    """Map a CCD code or IUPAC single-letter code to the p2smi amino acid name.

    Search order: CODE2NAME (NCAAs from extend_p2smi) → _STD_CCD (canonical 20)
    → LETTER2NAME (single-letter) → full scan of all_aminos.
    Raises ValueError if nothing matches.
    """
    name = sg.CODE2NAME.get(ccd_code)
    if name:
        return name
    name = _STD_CCD.get(ccd_code.upper())
    if name:
        return name
    if len(ccd_code) == 1:
        name = sg.LETTER2NAME.get(ccd_code.upper())
        if name:
            return name
    for n, props in sg.all_aminos.items():
        if props.get('Code') == ccd_code:
            return n
    # Last resort: fetch from RCSB, validate, inject, and cache for future runs.
    try:
        from .extend_p2smi import fetch_and_inject
        return fetch_and_inject(ccd_code)
    except Exception as exc:
        # Surface the real cause (network down vs. not-a-peptide vs. bad SMILES)
        # before collapsing it into the generic error the caller expects.
        print(f"  ⚠️  auto-fetch failed for {ccd_code!r}: {exc}")
    raise ValueError(f"Unknown residue code: {ccd_code!r}")


def _find_alpha_backbone_n(mol) -> int | None:
    """Index of the alpha-amino backbone N: the N two bonds from a carboxyl/carbonyl C.

    Matches N–CA–C(=O), which is the alpha-amino acid backbone. Returns None for
    beta/omega-amino acids (backbone N is further than 2 hops) and for residues
    with no such N; callers fall back to the p2smi atom-0 convention there.

    Candidates are ranked so a side-chain amide N can never win over the real
    backbone N: an N whose CA also carries the residue's free carboxyl (-C(=O)O,
    i.e. the C-terminus that the next peptide bond condenses onto) is preferred.
    Amide side chains (Asn/Gln) have a C(=O)N carbon with no hydroxyl oxygen, so
    they rank below the true backbone and only win if nothing else matches.

    The rank key follows `_n_pref` in `_local_atom_names` (aromatic, then
    small-ring, then lowest index) and inserts a carboxyl preference ahead of the
    index tie-break. The two orderings therefore agree on every registry residue
    today but are NOT identical: `_n_pref` has no carboxyl key, so a residue with
    two non-aromatic, non-small-ring candidate nitrogens where the lower-index one
    lacks the free carboxyl would be bonded here and named there differently.
    That divergence is deliberately left to fail loudly in `build_atom_map`'s
    peptide-bond assertion rather than being silently impossible; do not read
    this as a construction-level guarantee. (Adding the same carboxyl preference
    to `_n_pref` would make it one; that also changes residue-1 naming, so it
    needs its own registry sweep and is not done here.)

    Deprioritising aromatic N keeps a matching aromatic N from being selected and
    then rejected by the aromatic guard in `build_linear_mol`, which would turn a
    buildable residue into an error.
    """
    rings = mol.GetRingInfo().AtomRings()
    best = None
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 7:
            continue
        for ca in atom.GetNeighbors():
            if ca.GetAtomicNum() != 6:
                continue
            for c in ca.GetNeighbors():
                if c.GetIdx() == atom.GetIdx() or c.GetAtomicNum() != 6:
                    continue
                oxygens = [
                    nb for nb in c.GetNeighbors()
                    if nb.GetAtomicNum() == 8
                ]
                has_double_o = any(
                    mol.GetBondBetweenAtoms(c.GetIdx(), nb.GetIdx()).GetBondType()
                    == Chem.BondType.DOUBLE
                    for nb in oxygens
                )
                if not has_double_o:
                    continue
                # A free -OH on the same carbon marks the residue's carboxyl
                # terminus; that is the strongest backbone signal.
                is_carboxyl = any(
                    nb.GetDegree() == 1 and
                    mol.GetBondBetweenAtoms(c.GetIdx(), nb.GetIdx()).GetBondType()
                    == Chem.BondType.SINGLE
                    for nb in oxygens
                )
                ni = atom.GetIdx()
                key = (atom.GetIsAromatic(),
                       any(ni in r and len(r) <= 5 for r in rings),
                       not is_carboxyl,
                       ni)
                if best is None or key < best:
                    best = key
    return None if best is None else best[-1]


def build_linear_mol(residue_names: list) -> tuple:
    """Assemble residues into a linear peptide RWMol by forming peptide bonds.

    Returns (rwmol, residue_ranges).

    residue_ranges[i] = (start, end): inclusive global atom indices in rwmol
    for residue i (0-based). So residue 1 (1-based) = residue_ranges[0].

    Strategy per residue added:
      1. CombineMols: glues two disconnected fragments into one molecule
         object without forming any bond between them.
      2. Find the carboxyl C and its -OH in the LAST residue already in rwmol.
      3. Find the backbone N in the NEW residue.
      4. RemoveAtom(oh_idx): condensation reaction, drops the -OH.
      5. AddBond(carboxyl_C, backbone_N, SINGLE): forms the peptide bond.
      6. Update residue_ranges to account for the index shift caused by step 4.

    The last residue keeps its -OH throughout this function. It will be
    removed later by _fix_carboxyl inside _apply_ring_bonds when the
    ring-closing bond is added.
    """
    first_smiles = sg.aminodata[residue_names[0]]['SMILES']
    first_mol = Chem.MolFromSmiles(first_smiles)
    if first_mol is None:
        raise ValueError(f"Cannot parse SMILES for {residue_names[0]!r}")
    n0 = first_mol.GetNumAtoms()
    rwmol = RWMol(first_mol)
    residue_ranges = [(0, n0 - 1)]

    for i, name in enumerate(residue_names[1:], 1):
        res_smiles = sg.aminodata[name]['SMILES']
        new_mol = Chem.MolFromSmiles(res_smiles)
        if new_mol is None:
            raise ValueError(f"Cannot parse SMILES for {name!r}")
        new_n = new_mol.GetNumAtoms()

        # ── Find carboxyl C and its -OH in the last assembled residue ─────
        # We need a C that has both a =O and a single-bonded terminal O (the
        # -OH to be removed). For residues with sidechain carboxyls (GLU, ASP)
        # we must pick the BACKBONE carboxyl, not the sidechain one.
        # Backbone test: at least one C-neighbour of the carboxyl C is bonded
        # to an N. For backbone C: CA is the neighbour, and CA is bonded to
        # the backbone N. For sidechain COOH (CD of GLU): its neighbour CG is
        # bonded only to CB, never to N, so the test fails correctly.
        last_start, last_end = residue_ranges[-1]
        carboxyl_c_idx = oh_idx = None
        _fallback_c = _fallback_oh = None
        for aidx in range(last_start, last_end + 1):
            atom = rwmol.GetAtomWithIdx(aidx)
            if atom.GetAtomicNum() != 6:
                continue
            double_o = single_oh = None
            for nb in atom.GetNeighbors():
                if nb.GetAtomicNum() != 8:
                    continue
                bnd = rwmol.GetBondBetweenAtoms(aidx, nb.GetIdx())
                if bnd.GetBondType() == Chem.BondType.DOUBLE:
                    double_o = nb.GetIdx()
                elif nb.GetDegree() == 1:
                    single_oh = nb.GetIdx()
            if double_o is None or single_oh is None:
                continue
            # Prefer backbone C: it has a C-neighbor (CA) bonded to N.
            # This prevents picking sidechain carboxyls in GLU, ASP, X5H, etc.
            _is_backbone = any(
                any(nb2.GetAtomicNum() == 7 for nb2 in nb.GetNeighbors())
                for nb in atom.GetNeighbors()
                if nb.GetAtomicNum() == 6
            )
            if _is_backbone:
                carboxyl_c_idx, oh_idx = aidx, single_oh
                break
            if _fallback_c is None:
                _fallback_c, _fallback_oh = aidx, single_oh
        if carboxyl_c_idx is None:
            if _fallback_c is not None:
                carboxyl_c_idx, oh_idx = _fallback_c, _fallback_oh
            else:
                raise ValueError(f"No carboxyl C in residue {residue_names[i-1]!r}")

        # ── Find backbone N in new residue ────────────────────────────────
        # The alpha-amino topology search (N→CA→C=O) is authoritative. Atom 0
        # is only a fallback for beta/omega-amino acids, whose backbone N is
        # more than 2 hops from the carboxyl and so is invisible to the search
        # (e.g. BAL: 'NCCC(=O)O' → atom 0 is N).
        #
        # Atom 0 must NOT be trusted first: ~21 registry entries store a
        # SIDE-CHAIN nitrogen first (D-Arg/Asn/Gln/Lys and others, e.g.
        # DGN = 'NC(=O)CC[C@@H](N)C(=O)O'). Taking atom 0 there formed the
        # peptide bond onto the side-chain amide N, which only surfaced later
        # as a non-physical bond length after coordinate injection.
        # The atom-0 fallback also covers the case where the only topological
        # match is aromatic: the guard below would reject it, so prefer a
        # non-aromatic atom 0 rather than failing a residue that used to build.
        backbone_n_local = _find_alpha_backbone_n(new_mol)
        _atom0_is_n = new_mol.GetAtomWithIdx(0).GetAtomicNum() == 7
        if (backbone_n_local is None
                or (new_mol.GetAtomWithIdx(backbone_n_local).GetIsAromatic()
                    and _atom0_is_n
                    and not new_mol.GetAtomWithIdx(0).GetIsAromatic())):
            if _atom0_is_n:
                backbone_n_local = 0
        if backbone_n_local is None:
            raise ValueError(f"No backbone N in residue {name!r}")
        # Aromatic N cannot accept another bond without violating valence.
        # Known affected residues: PLF, PLW (triazole backbone N).
        if new_mol.GetAtomWithIdx(backbone_n_local).GetIsAromatic():
            raise ValueError(
                f"Backbone N of {name!r} is aromatic and cannot form a "
                f"standard peptide bond"
            )

        # ── Glue, remove OH, add peptide bond ────────────────────────────
        # cur_n is the total atom count BEFORE combining. After CombineMols,
        # the new residue occupies indices [cur_n, cur_n+new_n-1].
        cur_n = rwmol.GetNumAtoms()
        combined = Chem.CombineMols(rwmol.GetMol(), new_mol)
        rwmol = RWMol(combined)

        backbone_n_global = cur_n + backbone_n_local
        rwmol.RemoveAtom(oh_idx)

        # RemoveAtom shifts every index ≥ oh_idx down by 1. oh_idx is always
        # within the last residue's range (< cur_n), so the new residue's
        # atoms shift too: backbone_n_global goes from cur_n+local to
        # cur_n+local-1 if oh_idx < backbone_n_global (always true here).
        if carboxyl_c_idx > oh_idx:
            carboxyl_c_idx -= 1
        if backbone_n_global > oh_idx:
            backbone_n_global -= 1

        rwmol.AddBond(carboxyl_c_idx, backbone_n_global, Chem.BondType.SINGLE)

        # ── Update residue_ranges to account for the removed atom ─────────
        # Three cases for each existing range (s, e):
        #   oh_idx <  s  →  both s and e shift down by 1
        #   s ≤ oh_idx ≤ e  →  only e shifts down (oh_idx was inside this range)
        #   oh_idx >  e  →  range unchanged (oh_idx was after this range)
        # Since oh_idx is always inside the last residue's range, only the
        # last existing range falls into the middle case.
        updated = []
        for s, e in residue_ranges:
            if oh_idx < s:
                updated.append((s - 1, e - 1))
            elif oh_idx <= e:
                updated.append((s, e - 1))
            else:
                updated.append((s, e))
        residue_ranges = updated
        # New residue was at [cur_n, cur_n+new_n-1] before OH removal.
        # After removing oh_idx (which is < cur_n), everything ≥ oh_idx
        # shifted by -1, so the new residue is now at [cur_n-1, cur_n+new_n-2].
        residue_ranges.append((cur_n - 1, cur_n + new_n - 2))

        Chem.SanitizeMol(rwmol,
                         Chem.SanitizeFlags.SANITIZE_ALL ^
                         Chem.SanitizeFlags.SANITIZE_PROPERTIES)

    return rwmol, residue_ranges


def _local_atom_names(rwmol, start: int, end: int, res_smiles: str) -> dict:
    """Return {PDB_atom_name: global_idx} for one residue in the assembled mol.

    The function answers: "which global atom index in rwmol corresponds to
    atom name 'SG' (or 'CA', 'NZ', …) for the residue starting at index
    `start`?"

    It works by parsing the original single-residue SMILES (res_smiles) to
    determine the backbone topology, then maps local indices → global via
    `to_global` (see below). build_linear_mol preserves each residue's internal
    atom ordering, but removes the carboxyl -OH (OXT) of every non-terminal
    residue; `to_global` accounts for that one-atom shift using the residue's
    [start, end] range, so it is correct even for residues whose SMILES place
    sidechain atoms after the carboxyl group.

    OXT (the terminal -OH oxygen) is always excluded from the returned map.
    For non-last residues the -OH was already removed by build_linear_mol,
    so there is no atom at that index to point to. For the last residue the
    -OH still exists but will be removed by _fix_carboxyl during ring closure;
    excluding it from the map means ring-closing code uses the backbone C
    directly (via atom_map[n_res]['C']), not the hydroxyl.

    TWO CODE PATHS:
    (A) Standard: N→CA→C(=O) backbone found in 3 atoms.
        Used for all 20 canonical AAs and most NCAAs.
        Sidechain atoms named by BFS from CA: CB (depth 1), CG/OG (depth 2),
        with numeric suffixes when a parent branches (e.g. THR: OG1/CG2).

    (B) DFS fallback: for beta/omega amino acids where the backbone is longer
        (e.g. BAL: N→Cβ→Cα→C=O = 3 hops). Tries all N atoms and all paths
        up to 8 bonds to a carboxyl C. Intermediate atoms get greek-letter
        names (CB, CG, CD …) in order along the backbone path.
    """
    res_mol = Chem.MolFromSmiles(res_smiles)
    local: dict = {}  # {local_idx: name}

    # ── Offset-aware local→global translation ─────────────────────────────
    # build_linear_mol removes each non-terminal residue's carboxyl -OH (OXT)
    # to form the peptide bond. That removal shifts every standalone local
    # index ABOVE the OXT down by one in the assembled molecule. A blind
    # `start + lidx` is therefore wrong for residues whose SMILES lists
    # sidechain atoms after the carboxyl group (e.g. NZC: CN[C@H](C(=O)O)...O,
    # where CB/CG/OG come after the OXT). n_removed is 0 for the terminal
    # residue (OXT kept) or 1 for every other residue (OXT removed).
    n_standalone = res_mol.GetNumAtoms()
    n_removed = n_standalone - (end - start + 1)
    _oxt = {'lidx': None}   # local idx of the removed OXT, set when found below

    def to_global(lidx: int) -> int:
        o = _oxt['lidx']
        if n_removed > 0 and o is not None and lidx > o:
            return start + lidx - n_removed
        return start + lidx

    # ── Code path A: find N→CA→C(=O) backbone (standard 3-atom pattern) ──
    # Collect all candidates first, then rank them: prefer N that is (1) not
    # aromatic and (2) not in a small ring (≤5 atoms). This matters for NCAAs
    # like PLF/PLW where an aromatic ring N might match the pattern before the
    # actual backbone N.
    _cands = []
    for atom in res_mol.GetAtoms():
        if atom.GetAtomicNum() != 7:
            continue
        for nb in atom.GetNeighbors():
            if nb.GetSymbol() != 'C':
                continue
            found = False
            for nb2 in nb.GetNeighbors():
                if nb2.GetIdx() == atom.GetIdx() or nb2.GetSymbol() != 'C':
                    continue
                for nb3 in nb2.GetNeighbors():
                    bond = res_mol.GetBondBetweenAtoms(nb2.GetIdx(), nb3.GetIdx())
                    if nb3.GetSymbol() == 'O' and bond.GetBondType() == Chem.BondType.DOUBLE:
                        _cands.append((atom.GetIdx(), nb.GetIdx(), nb2.GetIdx()))
                        found = True
                        break
                if found:
                    break
            if found:
                break  # one path per N atom is enough

    if not _cands:
        # ── Code path B: DFS fallback for non-standard backbone lengths ───
        # For beta-amino acids (N–Cβ–Cα–C=O) and omega-amino acids the
        # N→CA→C=O 3-atom pattern doesn't match. Instead, do an unconstrained
        # DFS from every N in the residue and collect all paths up to 8 bonds
        # that end at a carboxyl C (C with both =O and single O neighbours).
        # Pick the shortest path; among ties, prefer paths that don't pass
        # through ring atoms (avoids picking a path through an aromatic ring).
        def _is_carboxyl_c(atom):
            if atom.GetAtomicNum() != 6:
                return False
            has_double_o = has_single_o = False
            for nb in atom.GetNeighbors():
                if nb.GetAtomicNum() != 8:
                    continue
                bnd = res_mol.GetBondBetweenAtoms(atom.GetIdx(), nb.GetIdx())
                if bnd.GetBondType() == Chem.BondType.DOUBLE:
                    has_double_o = True
                else:
                    has_single_o = True
            return has_double_o and has_single_o

        carboxyl_c_set = {a.GetIdx() for a in res_mol.GetAtoms() if _is_carboxyl_c(a)}
        _ring_atoms = {a for ring in res_mol.GetRingInfo().AtomRings() for a in ring}

        best_paths = []
        for n_atom in res_mol.GetAtoms():
            if n_atom.GetAtomicNum() != 7:
                continue
            n_idx = n_atom.GetIdx()
            stack = [(n_idx, [n_idx], {n_idx})]
            while stack:
                curr, path, visited_set = stack.pop()
                if len(path) > 9:  # max 8 bonds = 9 atoms in path
                    continue
                if len(path) > 1 and curr in carboxyl_c_set:
                    path_len = len(path) - 1
                    has_ring_inter = any(
                        path[i] in _ring_atoms for i in range(1, len(path) - 1)
                    )
                    best_paths.append((path_len, int(has_ring_inter), path))
                    continue  # don't extend past carboxyl C
                for nb in res_mol.GetAtomWithIdx(curr).GetNeighbors():
                    nidx = nb.GetIdx()
                    if nb.GetAtomicNum() <= 1 or nidx in visited_set:
                        continue
                    stack.append((nidx, path + [nidx], visited_set | {nidx}))

        if best_paths:
            best_paths.sort(key=lambda x: (x[0], x[1]))
            path_len, _, best_path = best_paths[0]

            if path_len >= 2:  # skip degenerate N-C=O (path_len == 1)
                n_idx = best_path[0]
                c_idx = best_path[-1]
                intermediates = best_path[1:-1]

                # Identify the OXT (single-bonded terminal O on the carbonyl C)
                # before translating any indices, so to_global accounts for the
                # atom removed during assembly. Detect by bond type rather than
                # position so it is correct regardless of neighbour ordering.
                for _nb in res_mol.GetAtomWithIdx(c_idx).GetNeighbors():
                    if _nb.GetAtomicNum() == 8 and res_mol.GetBondBetweenAtoms(
                            c_idx, _nb.GetIdx()).GetBondType() != Chem.BondType.DOUBLE:
                        _oxt['lidx'] = _nb.GetIdx()
                        break

                # Name intermediate backbone atoms with greek letters in order:
                # first intermediate = CB (or NB, OB… depending on element),
                # second = CG, etc. This matches PDB naming convention for
                # standard alpha-AAs and extends naturally for longer backbones.
                GREEK = ['B', 'G', 'D', 'E', 'Z', 'H']
                result = {'N': to_global(n_idx), 'C': to_global(c_idx)}
                for k, inter_idx in enumerate(intermediates):
                    if k < len(GREEK):
                        elem = res_mol.GetAtomWithIdx(inter_idx).GetSymbol()
                        result[f'{elem}{GREEK[k]}'] = to_global(inter_idx)

                o_neighbors = [nb for nb in res_mol.GetAtomWithIdx(c_idx).GetNeighbors()
                               if nb.GetAtomicNum() == 8]
                for i, o_atom in enumerate(o_neighbors):
                    result['O' if i == 0 else 'OXT'] = to_global(o_atom.GetIdx())
                result.pop('OXT', None)
                # Secondary pass: name remaining heavy atoms (e.g. ring atoms
                # not on the backbone path) with element+rank names.
                _covered = set(result.values())
                _elem_rank_s: dict = {}
                for _a in sorted(res_mol.GetAtoms(), key=lambda x: x.GetIdx()):
                    if _a.GetAtomicNum() <= 1:
                        continue
                    _gidx = to_global(_a.GetIdx())
                    if _gidx in _covered:
                        continue
                    _elem = _a.GetSymbol()
                    _amap = _a.GetAtomMapNum()
                    if _amap > 0:
                        result[str(_amap)] = _gidx
                    else:
                        _rank = _elem_rank_s.get(_elem, 0) + 1
                        _elem_rank_s[_elem] = _rank
                        result[f'{_elem}{_rank}'] = _gidx
                return result

        return {}

    # ── Code path A continued: rank candidates and name backbone atoms ────
    _atom_rings = res_mol.GetRingInfo().AtomRings()

    def _n_pref(ni):
        arom = res_mol.GetAtomWithIdx(ni).GetIsAromatic()
        small = any(ni in r and len(r) <= 5 for r in _atom_rings)
        return (arom, small)

    _cands.sort(key=lambda c: _n_pref(c[0]))
    n_idx, ca_idx, c_idx = _cands[0]
    local[n_idx] = 'N'
    local[ca_idx] = 'CA'
    local[c_idx] = 'C'

    # Backbone O (=O) and OXT (single terminal O) on the carbonyl carbon.
    # OXT will be stripped from the final return value; see docstring.
    for nb in res_mol.GetAtomWithIdx(c_idx).GetNeighbors():
        if nb.GetSymbol() != 'O':
            continue
        bond = res_mol.GetBondBetweenAtoms(c_idx, nb.GetIdx())
        if bond.GetBondType() == Chem.BondType.DOUBLE:
            local[nb.GetIdx()] = 'O'
        elif nb.GetIdx() != ca_idx:
            local[nb.GetIdx()] = 'OXT'
            _oxt['lidx'] = nb.GetIdx()

    # ── Sidechain BFS from CA ─────────────────────────────────────────────
    # Visits atoms layer by layer (depth = greek letter: B, G, D, E, Z, H).
    # Naming rules:
    #   - If a parent branches to multiple children, ALL siblings get a numeric
    #     suffix ranked by atom index (e.g. THR CB→OG1 and CG2; PHE CG→CD1 and CD2).
    #   - If the same element appears multiple times at the same depth even from
    #     non-branching parents (e.g. PHE CE1/CE2 on different paths), they also
    #     get numeric suffixes.
    #   - Otherwise, the atom gets just element+letter (e.g. CYS SG, SER OG).
    LETTERS = 'BGDEZH'
    visited = set(local.keys())

    initial_sidechain = sorted([
        nb.GetIdx()
        for nb in res_mol.GetAtomWithIdx(ca_idx).GetNeighbors()
        if nb.GetIdx() not in visited and nb.GetAtomicNum() > 1
    ])
    visited.update(initial_sidechain)
    # current_with_parents: list of (atom_idx, parent_idx)
    current_with_parents = [(idx, ca_idx) for idx in initial_sidechain]

    depth = 1
    while current_with_parents and depth <= len(LETTERS):
        letter = LETTERS[depth - 1]

        # Group children by parent to identify branching parents
        parent_children: dict = {}
        for idx, parent_idx in current_with_parents:
            parent_children.setdefault(parent_idx, []).append(idx)
        branching_parents = {p for p, kids in parent_children.items() if len(kids) > 1}

        # Count atoms per element at this depth (sorted by atom index) for
        # same-element deduplication across non-branching parents
        elem_atoms: dict = {}
        for idx, _ in sorted(current_with_parents, key=lambda x: x[0]):
            elem = res_mol.GetAtomWithIdx(idx).GetSymbol()
            elem_atoms.setdefault(elem, []).append(idx)

        for idx, parent_idx in current_with_parents:
            elem = res_mol.GetAtomWithIdx(idx).GetSymbol()
            parent_kids = sorted(parent_children[parent_idx])

            if parent_idx in branching_parents:
                # Parent branches: rank all siblings by atom index.
                # Mixed-element branches (e.g. THR: O+C from CB) get
                # OG1/CG2 rather than OG/CG.
                rank = parent_kids.index(idx) + 1
                local[idx] = f'{elem}{letter}{rank}'
            elif len(elem_atoms.get(elem, [])) > 1:
                # Same element appears multiple times at this depth
                # (e.g. PHE CE1/CE2 from separate non-branching parents)
                rank = elem_atoms[elem].index(idx) + 1
                local[idx] = f'{elem}{letter}{rank}'
            else:
                local[idx] = f'{elem}{letter}'

        # Advance BFS
        nxt = []
        for idx, _ in current_with_parents:
            children = sorted([
                nb.GetIdx()
                for nb in res_mol.GetAtomWithIdx(idx).GetNeighbors()
                if nb.GetIdx() not in visited and nb.GetAtomicNum() > 1
            ])
            visited.update(children)
            for child in children:
                nxt.append((child, idx))

        current_with_parents = nxt
        depth += 1

    # ── N-side BFS ────────────────────────────────────────────────────────
    # Some crosslinker NCAAs (e.g. X5H) have a sidechain that hangs off the
    # backbone N rather than CA. The CA BFS would never reach these atoms.
    # We do a second BFS starting from N, visiting only atoms not yet named.
    n_side_seeds = sorted([
        nb.GetIdx()
        for nb in res_mol.GetAtomWithIdx(n_idx).GetNeighbors()
        if nb.GetIdx() not in visited and nb.GetAtomicNum() > 1
    ])
    if n_side_seeds:
        visited.update(n_side_seeds)
        n_current = [(idx, n_idx) for idx in n_side_seeds]
        n_depth = 1
        while n_current and n_depth <= len(LETTERS):
            letter = LETTERS[n_depth - 1]
            parent_children_n: dict = {}
            for idx, parent_idx in n_current:
                parent_children_n.setdefault(parent_idx, []).append(idx)
            branching_n = {p for p, kids in parent_children_n.items() if len(kids) > 1}
            elem_atoms_n: dict = {}
            for idx, _ in sorted(n_current, key=lambda x: x[0]):
                elem = res_mol.GetAtomWithIdx(idx).GetSymbol()
                elem_atoms_n.setdefault(elem, []).append(idx)
            for idx, parent_idx in n_current:
                elem = res_mol.GetAtomWithIdx(idx).GetSymbol()
                parent_kids = sorted(parent_children_n[parent_idx])
                if parent_idx in branching_n:
                    rank = parent_kids.index(idx) + 1
                    local[idx] = f'{elem}{letter}{rank}'
                elif len(elem_atoms_n.get(elem, [])) > 1:
                    rank = elem_atoms_n[elem].index(idx) + 1
                    local[idx] = f'{elem}{letter}{rank}'
                else:
                    local[idx] = f'{elem}{letter}'
            nxt_n = []
            for idx, _ in n_current:
                children = sorted([
                    nb.GetIdx()
                    for nb in res_mol.GetAtomWithIdx(idx).GetNeighbors()
                    if nb.GetIdx() not in visited and nb.GetAtomicNum() > 1
                ])
                visited.update(children)
                for child in children:
                    nxt_n.append((child, idx))
            n_current = nxt_n
            n_depth += 1

    # ── Secondary pass ────────────────────────────────────────────────────
    # Ring atoms not reachable by BFS from CA or N (e.g. aromatic ring atoms
    # in indole of TRP) get element+rank fallback names so find_atom_in_residue
    # can still locate them via its element+rank fuzzy fallback.
    _elem_rank_s: dict = {}
    for _a in sorted(res_mol.GetAtoms(), key=lambda x: x.GetIdx()):
        if _a.GetAtomicNum() <= 1:
            continue
        _lidx = _a.GetIdx()
        if _lidx in local:
            continue
        _elem = _a.GetSymbol()
        _amap = _a.GetAtomMapNum()
        if _amap > 0:
            local[_lidx] = str(_amap)
        else:
            _rank = _elem_rank_s.get(_elem, 0) + 1
            _elem_rank_s[_elem] = _rank
            local[_lidx] = f'{_elem}{_rank}'

    return {name: to_global(lidx) for lidx, name in local.items() if name != 'OXT'}


def _check_backbone_integrity(rwmol: RWMol,
                              residue_ranges: list,
                              residue_names: list) -> None:
    """Verify each residue has a recognisable N→…→C=O backbone in the assembled mol.

    Called immediately after build_linear_mol, before _local_atom_names.
    Catches two silent assembly errors that pass all 5 validate_smiles checks:

    1. Wrong backbone N: if atom 0 of an NCAA SMILES is a sidechain N rather
       than the backbone N, build_linear_mol forms the peptide bond to the
       wrong nitrogen. MW and atom count are unaffected.

    2. Wrong carboxyl C: if the backbone test in build_linear_mol fails for an
       NCAA with a sidechain COOH near a nitrogen, the -OH is removed from the
       wrong C. Same result: wrong bond, undetectable by MW/atom checks.

    Both errors leave the assembled residue without an N→C=O path within its
    atom range, which this function detects.

    Handles alpha (2-hop), beta (3-hop), and omega (longer) backbones via a
    DFS capped at 8 bonds. Restricted to atoms within each residue's range to
    avoid traversing into adjacent residues.
    """
    for pos_idx, (start, end) in enumerate(residue_ranges):
        residue_atoms = set(range(start, end + 1))

        # Collect all C atoms in this range that have a =O neighbour
        carboxyl_c_set = set()
        for aidx in residue_atoms:
            atom = rwmol.GetAtomWithIdx(aidx)
            if atom.GetAtomicNum() != 6:
                continue
            for nb in atom.GetNeighbors():
                if nb.GetAtomicNum() != 8:
                    continue
                bnd = rwmol.GetBondBetweenAtoms(aidx, nb.GetIdx())
                if bnd.GetBondType() == Chem.BondType.DOUBLE:
                    carboxyl_c_set.add(aidx)
                    break

        if not carboxyl_c_set:
            raise ValueError(
                f"Residue {pos_idx + 1} ({residue_names[pos_idx]!r}): "
                f"no C=O found in assembled range [{start},{end}]: "
                f"wrong carboxyl C selected during assembly"
            )

        # DFS from each non-aromatic N in this range, restricted to residue atoms,
        # up to 8 bonds, which handles alpha, beta, omega backbone lengths
        found = False
        for aidx in residue_atoms:
            atom = rwmol.GetAtomWithIdx(aidx)
            if atom.GetAtomicNum() != 7 or atom.GetIsAromatic():
                continue
            stack = [(aidx, [aidx])]
            while stack and not found:
                curr, path = stack.pop()
                if len(path) > 9:           # 8 bonds = 9 atoms maximum
                    continue
                if len(path) > 1 and curr in carboxyl_c_set:
                    found = True
                    break
                for nb in rwmol.GetAtomWithIdx(curr).GetNeighbors():
                    nidx = nb.GetIdx()
                    if nidx in residue_atoms and nidx not in path:
                        stack.append((nidx, path + [nidx]))
            if found:
                break

        if not found:
            raise ValueError(
                f"Residue {pos_idx + 1} ({residue_names[pos_idx]!r}): "
                f"no N→…→C=O backbone path within assembled range [{start},{end}]: "
                f"wrong backbone N used or atom index drift"
            )


def build_atom_map(residue_names: list, residue_smiles_list: list) -> tuple:
    """Orchestrate linear assembly and atom naming for all residues.

    Returns (atom_map, rwmol).

    atom_map = {1: {'N': 0, 'CA': 1, 'CB': 2, 'SG': 3, 'C': 4, 'O': 5},
                2: {'N': 6, 'CA': 7, ...},
                ...}

    Keys are 1-based residue positions. Values map PDB atom names to global
    atom indices in the assembled (still linear) rwmol. This is the lookup
    table used by _apply_ring_bonds to find the ring-closing atoms by name.
    """
    rwmol, residue_ranges = build_linear_mol(residue_names)
    _check_backbone_integrity(rwmol, residue_ranges, residue_names)
    atom_map: dict = {}
    for pos, (start, end) in enumerate(residue_ranges, 1):
        atom_map[pos] = _local_atom_names(rwmol, start, end,
                                          residue_smiles_list[pos - 1])

    # build_linear_mol and _local_atom_names identify the backbone nitrogen
    # independently, so a disagreement between them yields a graph that is
    # internally consistent (it passes _check_backbone_integrity and the Stage-2
    # SMILES gate) while being chemically wrong; that is exactly how the
    # side-chain-N mislink survived undetected until coordinate transfer.
    # Assert the inter-residue bond landed on the atom NAMED 'N'.
    #
    # Only the nitrogen side is checked. Which carbonyl carbon donates the bond
    # is deliberately not constrained: alpha-keto-acid residues (e.g. 0MG,
    # 'NC(=[NH2+])NCCC[C@H](N)C(=O)C(=O)O') condense from their terminal COOH
    # while 'C' names the alpha-keto carbon, and that mismatch is pre-existing
    # and unrelated to backbone-N selection.
    for pos in range(2, len(residue_ranges) + 1):
        this_n = atom_map[pos].get('N')
        if this_n is None:
            continue
        prev_start, prev_end = residue_ranges[pos - 2]
        if not any(prev_start <= nb.GetIdx() <= prev_end
                   for nb in rwmol.GetAtomWithIdx(this_n).GetNeighbors()):
            raise ValueError(
                f"peptide bond to residue {pos} ({residue_names[pos-1]!r}) does "
                f"not attach to the atom named 'N': the assembled bond and the "
                f"atom naming disagree on which nitrogen is the backbone N"
            )
    return atom_map, rwmol


def find_atom_in_residue(atom_name: str, pos_map: dict) -> int:
    """Return global atom index for atom_name in pos_map, with fuzzy fallback.

    Exact match is tried first. If that fails, four fallbacks are tried in order:
    1. Append '1': covers cases where detect_cyclization reports 'OG' but the
       residue has 'OG1' (e.g. THR where the O branches from CB).
    2. Strip one trailing digit: 'OG1' → 'OG'. Skips backbone names (N, CA,
       C, O) to avoid mapping 'N1' → 'N' or 'C4' → backbone 'C'.
    3. Sulfur swap: 'SG' ↔ 'SD'. Handles thioether NCAAs whose CIF atom name
       doesn't match the p2smi atom name for the unique sulfur.
    4. Element + rank: if only one atom of that element exists in the residue,
       return it directly. If multiple, use the trailing digit as a 1-based rank.

    Raises ValueError if all fallbacks fail, listing available atom names to
    aid debugging.
    """
    if atom_name in pos_map:
        return pos_map[atom_name]

    # Fallback 1: append '1'
    if atom_name + '1' in pos_map:
        return pos_map[atom_name + '1']

    # Fallback 2: strip one trailing digit (skip backbone atom names to avoid
    # mapping e.g. 'C4' → backbone 'C' or 'N1' → backbone 'N').
    _BACKBONE = frozenset({'N', 'CA', 'C', 'O'})
    if atom_name and atom_name[-1].isdigit():
        stripped = atom_name[:-1]
        if stripped in pos_map and stripped not in _BACKBONE:
            return pos_map[stripped]

    # Fallback S: sulfur-specific swap, SG ↔ SD (handles MET/thioether residues)
    if atom_name == 'SG' and 'SD' in pos_map:
        return pos_map['SD']
    if atom_name == 'SD' and 'SG' in pos_map:
        return pos_map['SG']

    # Fallback 3: element + rank match
    elem = atom_name[0].upper() if atom_name else ''
    elem_atoms = sorted(
        [(k, v) for k, v in pos_map.items()
         if k and k[0].upper() == elem and k not in _BACKBONE],
        key=lambda x: x[0],
    )
    if len(elem_atoms) == 1:
        return elem_atoms[0][1]
    if elem_atoms and atom_name and atom_name[-1].isdigit():
        rank = int(atom_name[-1])
        if 1 <= rank <= len(elem_atoms):
            return elem_atoms[rank - 1][1]

    raise ValueError(
        f"Atom {atom_name!r} not found in residue. "
        f"Available: {sorted(pos_map)}"
    )


def _lookup(pos_map: dict, atom_name: str) -> int:
    """Return global atom index; delegates to find_atom_in_residue."""
    return find_atom_in_residue(atom_name, pos_map)


def _fix_carboxyl(rwmol, atom_idx: int) -> int | None:
    """If atom_idx is a carboxyl C (has =O and terminal -OH), remove the -OH.

    Returns the removed atom index so callers can adjust other indices, or
    None if nothing was removed (atom is not a carboxyl C).

    This models the condensation step for amide and ester ring-closing bonds:
    the -OH leaves as part of water (or as OH⁻) when the new bond forms.
    For SS and C-C bonds the ring-closing atoms are not carboxyl carbons so
    this function returns None and no atom is removed.
    """
    atom = rwmol.GetAtomWithIdx(atom_idx)
    if atom.GetSymbol() != 'C':
        return None
    has_double_o = False
    oh_idx = None
    for nb in atom.GetNeighbors():
        bnd = rwmol.GetBondBetweenAtoms(atom_idx, nb.GetIdx())
        if nb.GetSymbol() == 'O':
            if bnd.GetBondType() == Chem.BondType.DOUBLE:
                has_double_o = True
            elif nb.GetDegree() == 1:   # terminal -OH
                oh_idx = nb.GetIdx()
    if has_double_o and oh_idx is not None:
        rwmol.RemoveAtom(oh_idx)
        return oh_idx
    return None


def _adjust_atom_map(atom_map: dict, removed_idx: int) -> None:
    """Drop the removed atom's own entry and decrement every index above it, in-place.

    Called after every RemoveAtom in _apply_ring_bonds to keep the atom_map
    consistent with the molecule's current atom numbering.

    Deleting the entry for `removed_idx` itself is not cosmetic. It used to be
    left behind pointing at an index the molecule no longer has, which is out of
    range whenever the leaving group was the LAST atom; `_canonical_atom_order`
    then dies on `old2new[idx]` with a bare `IndexError: tuple index out of
    range` naming nothing. That is reachable exactly when the C-terminal residue
    contributes a named hydroxyl oxygen ('O1') as the highest index, i.e. for the
    omega-amino acids (BAL/ABU/ACA/011) that `_token_has_backbone` used to strip
    out of the token list before they could ever get here. Six CPSet entries
    (5ID0, 5W5S, 5W5U, 6AZK, 6DN5, 6DN6) surfaced it the moment that filter was
    corrected. When the leaving group is NOT the last atom the stale entry stayed
    in range and silently aliased whichever atom slid into its slot, so this also
    closes a wrong-atom lookup that raised nothing at all.
    """
    for pos_map in atom_map.values():
        for name in [n for n, i in pos_map.items() if i == removed_idx]:
            del pos_map[name]
        for name in pos_map:
            if pos_map[name] > removed_idx:
                pos_map[name] -= 1


def _apply_ring_bonds(rwmol: RWMol, atom_map: dict,
                      ring_bonds: list, n_res: int) -> None:
    """Add ring-closing bonds to the linear peptide, completing cyclization.

    For each RingBond:
      1. Look up the two ring-closing atoms by name in atom_map.
      2. Reject aromatic atoms: they cannot accept an extra bond.
      3. Remove leaving groups before adding the bond:
           - If atom is a carboxyl C: remove its terminal -OH (_fix_carboxyl).
             This covers amide (N-C), ester (O-C), isopeptide (N-C), and C-C
             bonds where a carboxyl C is one endpoint.
           - If atom is O: zero explicit and implicit Hs. This covers ester
             bonds where the O of a serine/threonine sidechain acts as the
             nucleophile and loses its H.
           - S-S and C-C bonds: no heavy atom removed, RDKit adjusts implicit
             H count automatically during the sanitization after AddBond.
      4. Adjust atom_map after any RemoveAtom so subsequent bonds in the same
         ring_bonds list still resolve to the correct indices.

    idx2 is processed before idx1 because both atoms are looked up before any
    removal. If we removed idx1 first, idx2 might shift and need recomputation.
    """
    for bond in ring_bonds:
        if bond.bond_type == 'HT':
            # HT always connects N of residue 1 to backbone C of last residue.
            # atom1/atom2 in the RingBond are 'N' and 'C' by convention.
            idx1 = atom_map[1]['N']
            idx2 = atom_map[n_res]['C']
        elif bond.bond_type == 'SCCT':
            # Sidechain-to-C-terminus: sidechain atom bonds to the backbone C
            # of the last residue (same as HT for the C-terminal end).
            idx1 = _lookup(atom_map[bond.pos1], bond.atom1)
            idx2 = atom_map[n_res]['C']
        else:
            idx1 = _lookup(atom_map[bond.pos1], bond.atom1)
            idx2 = _lookup(atom_map[bond.pos2], bond.atom2)

        a1 = rwmol.GetAtomWithIdx(idx1)
        a2 = rwmol.GetAtomWithIdx(idx2)

        # Aromatic atoms are part of a delocalized system; adding a new σ bond
        # would break aromaticity and cause sanitization to fail or silently
        # produce wrong valence. Known case: PLF/PLW triazole backbone N.
        if a1.GetIsAromatic():
            raise ValueError(
                f"Ring-closing atom {bond.atom1!r} (residue {bond.pos1}) is aromatic "
                f"and cannot form an additional bond"
            )
        if a2.GetIsAromatic():
            raise ValueError(
                f"Ring-closing atom {bond.atom2!r} (residue {bond.pos2}) is aromatic "
                f"and cannot form an additional bond"
            )

        # Remove carboxyl -OH from any C atom in the ring bond.
        # Check idx2 first so its index is still valid when we look at idx1.
        # If idx2 is removed, idx1 may shift; handle via the returned index.
        if rwmol.GetAtomWithIdx(idx2).GetAtomicNum() == 6:
            removed = _fix_carboxyl(rwmol, idx2)
            if removed is not None:
                if removed < idx1: idx1 -= 1
                if removed < idx2: idx2 -= 1
                _adjust_atom_map(atom_map, removed)

        if rwmol.GetAtomWithIdx(idx1).GetAtomicNum() == 6:
            removed = _fix_carboxyl(rwmol, idx1)
            if removed is not None:
                if removed < idx1: idx1 -= 1
                if removed < idx2: idx2 -= 1
                _adjust_atom_map(atom_map, removed)

        # For O atoms: GetTotalNumHs() can return 0 even when an implicit H
        # still exists (a known RDKit quirk after partial sanitization). We
        # check degree instead: if O already has 2 bonds it is at normal O
        # valence and cannot accept a third without first releasing a H.
        for target_idx in [idx1, idx2]:
            atom = rwmol.GetAtomWithIdx(target_idx)
            if atom.GetAtomicNum() == 8:
                if atom.GetDegree() >= 2 or atom.GetTotalNumHs() > 0:
                    atom.SetNumExplicitHs(0)
                    atom.SetNoImplicit(True)
        rwmol.UpdatePropertyCache(strict=False)

        rwmol.AddBond(idx1, idx2, Chem.BondType.SINGLE)
        try:
            Chem.SanitizeMol(rwmol, Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except Exception as e:
            raise ValueError(
                f"Ring-closing bond {bond.atom1!r}@{bond.pos1} -- "
                f"{bond.atom2!r}@{bond.pos2} creates invalid valence: {e}"
            ) from e


def build_cyclic_smiles(residues: list, ring_bonds: list, caps=None) -> str:
    """Top-level entry point: CCD token list + ring bonds → cyclic SMILES.

    Orchestrates the full pipeline:
      get_residue_name → build_atom_map (linear assembly + naming) →
      _apply_ring_bonds (cyclization + leaving group removal) →
      final sanitization → MolToSmiles.

    Also verifies after the fact that each ring-closing bond actually exists
    in the final molecule (GetBondBetweenAtoms), as a last-resort sanity check.
    """
    residue_names = [get_residue_name(r) for r in residues]
    residue_smiles_list = [sg.aminodata[n]['SMILES'] for n in residue_names]
    atom_map, rwmol = build_atom_map(residue_names, residue_smiles_list)
    n_res = len(residues)
    _apply_ring_bonds(rwmol, atom_map, ring_bonds, n_res)
    try:
        Chem.SanitizeMol(rwmol)
    except Exception as e:
        raise ValueError(f"Sanitization failed: {e}") from e
    mol = rwmol.GetMol()
    for bond in ring_bonds:
        # Resolve ring-closing atoms exactly as _apply_ring_bonds did, using
        # _lookup (not direct dict access) so a fuzzy-matched name (e.g. a CIF
        # 'OG1' that maps to the BFS-assigned 'OG2') resolves to the same atom
        # the bond was actually formed on.
        if bond.bond_type == 'HT':
            idx1, name1 = atom_map[1]['N'], 'N'
            idx2, name2 = atom_map[n_res]['C'], 'C'
        elif bond.bond_type == 'SCCT':
            idx1, name1 = _lookup(atom_map[bond.pos1], bond.atom1), bond.atom1
            idx2, name2 = atom_map[n_res]['C'], 'C'
        else:
            idx1, name1 = _lookup(atom_map[bond.pos1], bond.atom1), bond.atom1
            idx2, name2 = _lookup(atom_map[bond.pos2], bond.atom2), bond.atom2
        if mol.GetBondBetweenAtoms(idx1, idx2) is None:
            raise ValueError(
                f'Ring-closing bond {bond.atom1!r}@{bond.pos1} -- '
                f'{bond.atom2!r}@{bond.pos2} was not formed in the molecule'
            )
        # Check 8: ring-junction element verification (spec-driven). Each
        # junction atom's actual element must match the element implied by its
        # spec atom name (SS→S+S, amide→N+C, ester→O+C). A mismatch means the
        # bond formed on the wrong kind of atom, the class of error that the
        # MW and atom-count inventory checks cannot detect. Works identically
        # for a hand-authored spec, so it transfers to the future design path.
        for idx, name in ((idx1, name1), (idx2, name2)):
            # Only verifiable when the atom name encodes an element (starts with
            # a letter). Map-number fallback names like '5' carry no element, so
            # skip them rather than raise a spurious mismatch.
            if not (name and name[0].isalpha()):
                continue
            expected = _element_from_name(name)
            actual = mol.GetAtomWithIdx(idx).GetSymbol()
            if expected.upper() != actual.upper():
                raise ValueError(
                    f'Ring-junction element mismatch for {bond.bond_type} bond '
                    f'{bond.atom1!r}@{bond.pos1} -- {bond.atom2!r}@{bond.pos2}: '
                    f'atom {name!r} resolved to {actual} but its name implies '
                    f'{expected}'
                )
    # Terminal caps LAST, after every ring bond is applied and verified above:
    # an amide C-cap removes the carboxyl -OH, shifting every atom index above it
    # and invalidating `atom_map` for the lookups this loop performs. A deposited
    # ACE/NH2 is part of the molecule the affinity was measured for, and Poses B
    # and C rebuild the same capped graph for their Stage-2 SMILES gate, so all
    # three pose sources describe one molecule.
    if caps and any(caps):
        from . import caps as peptide_caps
        mol, _, atom_map = peptide_caps.cap_assembled_mol(
            mol, atom_map, n_res, ring_bonds, caps[0], caps[1])
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def _ring_bonds_from_det(det: dict, seq_pos: dict, tokens: list) -> list:
    """Convert detect_cyclization bond list to RingBond list.

    seq_pos maps CIF sequence IDs to 1-based positions in the token list.
    For HT bonds the ring-closing atoms are always N of residue 1 and C of
    the last residue, regardless of what detect_cyclization reports.
    For SS/SCSC/SCNT/SCCT the atom names come from detect_cyclization's Bond
    objects (b.atoms[0], b.atoms[1]).
    """
    ring_bonds = []
    for b in det['bonds']:
        if b.bond_type == 'HT':
            ring_bonds.append(RingBond(1, 'N', len(tokens), 'C', 'HT'))
        elif b.bond_type == 'SS':
            p1 = seq_pos[b.positions[0]]
            p2 = seq_pos[b.positions[1]]
            a1 = b.atoms[0] if b.atoms else 'SG'
            a2 = b.atoms[1] if len(b.atoms) > 1 else 'SG'
            ring_bonds.append(RingBond(p1, a1, p2, a2, 'SS'))
        elif b.bond_type == 'SCSC':
            p1 = seq_pos[b.positions[0]]
            p2 = seq_pos[b.positions[1]]
            ring_bonds.append(RingBond(p1, b.atoms[0], p2, b.atoms[1], 'SCSC'))
        elif b.bond_type == 'SCNT':
            p1 = seq_pos[b.positions[0]]
            ring_bonds.append(RingBond(p1, b.atoms[0], 1, 'N', 'SCNT'))
        elif b.bond_type == 'SCCT':
            p1 = seq_pos[b.positions[0]]
            ring_bonds.append(RingBond(p1, b.atoms[0], len(tokens), 'C', 'SCCT'))
    return ring_bonds


def assign_stereo_from_cif(smiles: str, pdb_id: str, chain_id: str) -> str:
    """Registry-authoritative stereo: preserve the input @/@@ markers; never strip or override.

    The input `smiles` comes from build_cyclic_smiles, which assembles each residue
    from its curated registry SMILES (p2smi, and RCSB stereo SMILES for auto-fetched
    NCAAs). That per-residue stereo is correct and complete, the detection token
    captures experimental D/L (the CIF comp_id is e.g. 'DAL', not 'ALA'), and molecule
    assembly preserves chiral tags. So the registry SMILES already carries the right
    chirality; this function must NOT re-derive it.

    Why this is now a near no-op: a previous implementation stripped all stereo and
    re-assigned every centre from CIF 3D coordinates. That was measured to corrupt
    chirality in 66% of peptides (≥236 wrong R↔S inversions + 96 centres lost across
    132 structures), e.g. silently turning D-Ala into L-Ala, because the conformer
    was attached to a differently-ordered molecule and NCAA atoms were matched by
    divergent names. Re-deriving correct stereo here is therefore strictly harmful.

    Behaviour: return the input unchanged when every tetrahedral centre is already
    specified (the common case). If some centres are genuinely unspecified, leave them
    unspecified; an honest '?' is safer than a guess. `pdb_id`/`chain_id` are kept only
    for API compatibility and a possible future fill-'?'-only gap filler; they are never
    used to override existing stereo.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles

    # We never strip or recompute assigned centres. Only report genuinely
    # unspecified ones (rare; the registry SMILES normally specifies them all).
    try:
        centers = Chem.FindMolChiralCenters(
            mol, includeUnassigned=True, useLegacyImplementation=False)
    except Exception:
        return smiles
    unassigned = [idx for idx, lab in centers if lab == '?']
    if unassigned:
        print(f"  [stereo] {pdb_id}: {len(unassigned)} unspecified centre(s) "
              f"left as-is (registry-authoritative; no 3D override)")
    return smiles


# Cap residues and terminal protecting groups that carry no backbone N-CA-C=O.
# Tokens matching these codes (or whose SMILES lacks the backbone pattern) are
# stripped from the token list before SMILES generation to avoid empty atom maps.
_CAP_RESIDUES = frozenset({'ACE', 'NH2'})


def _has_free_carboxyl(mol) -> bool:
    """True if some carbon carries both a double-bonded O and a terminal -OH.

    That is the group `build_linear_mol` condenses the next peptide bond onto
    (smiles_gen.py ~330-350); it accepts any such carbon, backbone or fallback.
    """
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6:
            continue
        oxygens = [nb for nb in atom.GetNeighbors() if nb.GetAtomicNum() == 8]
        has_double_o = any(
            mol.GetBondBetweenAtoms(atom.GetIdx(), nb.GetIdx()).GetBondType()
            == Chem.BondType.DOUBLE for nb in oxygens)
        has_oh = any(
            nb.GetDegree() == 1 and
            mol.GetBondBetweenAtoms(atom.GetIdx(), nb.GetIdx()).GetBondType()
            == Chem.BondType.SINGLE for nb in oxygens)
        if has_double_o and has_oh:
            return True
    return False


def _token_has_backbone(token: str) -> bool:
    """Return False for tokens that will produce an empty atom map.

    MIRRORS `build_linear_mol`'s own backbone-N selection (smiles_gen.py ~366-373):
    the alpha search `_find_alpha_backbone_n` is authoritative, and atom 0 is the
    documented fallback for beta/omega-amino acids, whose backbone N sits more than
    two bonds from the carboxyl and is therefore invisible to the alpha search.

    THIS PREDICATE USED TO IMPLEMENT ONLY THE ALPHA HALF, a hand-rolled N-C-C(=O)
    walk, so it answered "is this an ALPHA amino acid", not its own documented
    contract ("will this produce an empty atom map"). Every beta/omega residue the
    assembler builds happily via the atom-0 fallback was reported backbone-less and
    silently dropped from the token list: BAL (beta-alanine), ABU, ACA, 011, VLT and
    the rest. The molecule was then assembled MISSING A WHOLE RESIDUE, with no error
    anywhere: 7K2K lost an entire beta-alanine. Pose A never saw this because
    `smiles_from_detect` skips this filter whenever ring_bonds are supplied and
    strips only NON_RESIDUES, which is exactly why the two tracks disagreed on 16
    CPSet entries and why the divergence read as a "stale reference".

    The atom-0 branch additionally requires a free carboxyl. Atom 0 being N is a
    weak signal on its own; it is also true of NH2 ([NH2]), HYDROXYLAMINE (NO) and
    the 1,1-diols, none of which have anything for the next residue to condense
    onto. `_CAP_RESIDUES` already excludes the two real caps by code; this makes the
    structural test agree with them rather than relying on the name list alone.

    Note the asymmetry, which is deliberate: a residue that passes here can still
    fail loudly in `build_linear_mol` (aromatic backbone N: PLF/PLW; no carboxyl:
    CY3/9OW "cysteine amide"). Those tokens are KEPT on purpose. Dropping a token
    silently builds the wrong molecule and reports OK; keeping it produces an error
    naming the residue. Never widen this predicate in the direction that turns a
    loud failure into a silent omission; that is the bug this docstring describes.

    THE OMEGA BRANCH IS DELIBERATELY STRICTER THAN THE ASSEMBLER, in one respect:
    it requires a free carboxyl. `build_linear_mol` does not; it needs a carboxyl
    on the PRECEDING residue, never on the one whose N it is selecting, so a
    beta/omega residue with an amide C-terminus would assemble at the final
    position and is nonetheless dropped here. That is a knowing trade, not an
    oversight. The gate is what keeps `NH2` ([NH2]), `HYDROXYLAMINE` (NO) and the
    1,1-diols out, and it matters beyond CPSet: `ppikb_boltzina_pipeline` applies
    this predicate to `_tokens_from_cif` output, which has NOT been through
    `NON_RESIDUES`, so N-bearing non-residues reach it directly. Without the gate
    they would be kept and every such entry would start erroring. No current entry
    in either dataset is a beta/omega residue with an amide C-terminus; if one
    appears, prefer relaxing this to a position-aware test over deleting it.

    The N test itself is structural, NOT positional. An earlier draft used
    `build_linear_mol`'s atom-0 convention directly, but atom order is a property
    of how the SMILES was written, not of the molecule: `get_residue_name` falls
    through to `extend_p2smi.fetch_and_inject`, which takes RCSB's canonical
    SMILES in arbitrary order, so a beta-alanine written 'OC(=O)CCN' would have
    been dropped SILENTLY here while the assembler raises 'No backbone N' LOUDLY
    on the same input. B3A is exactly that case and was live in the data.

    ANY nitrogen satisfies the test, aromatic included. Excluding aromatic N
    looks tighter and is wrong in the same direction as the atom-0 draft: a
    residue whose only N is an aromatic one with a free carboxyl would be dropped
    SILENTLY here, while `build_linear_mol`'s `_atom0_is_n` test ignores
    aromaticity, selects it, and raises the loud "Backbone N of {name!r} is
    aromatic" error. Deferring that decision to the assembler keeps the loud
    failure. No registry entry hits this today; the point is the auto-fetch path.
    The test is therefore strictly more permissive than atom-0 and can only move
    tokens toward being kept.

    Unknown tokens are kept so they fail with a clearer error downstream.
    """
    if token in _CAP_RESIDUES:
        return False
    try:
        name = get_residue_name(token)
        smiles = sg.aminodata[name]['SMILES']
    except Exception:
        return True  # unknown → keep; will raise a cleaner error later
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # Unparseable registry SMILES: keep, so build_linear_mol raises
        # "Cannot parse SMILES for {name!r}" instead of the residue vanishing.
        return True
    if _find_alpha_backbone_n(mol) is not None:
        return True
    has_n = any(a.GetAtomicNum() == 7 for a in mol.GetAtoms())
    return has_n and _has_free_carboxyl(mol)


# Residues with macrocyclic internal structure that cannot be handled by the
# linear-assembly strategy. Adding them would produce incorrect ring topology.
_SKIP_RESIDUES = {'DW7', '5LH', 'DW4'}


def _connectivity_hash(mol):
    """Bond-order- and stereo-agnostic heavy-atom graph hash (or None on failure).

    ElementGraph keeps element identity and connectivity but drops bond orders. This is
    essential here because distance-perceived reference bonds are all single
    while the generated molecule carries real double bonds.
    """
    try:
        from rdkit.Chem import rdMolHash
        return rdMolHash.MolHash(mol, rdMolHash.HashFunction.ElementGraph)
    except Exception:
        return None


def verify_connectivity(generated_smiles: str, reference_mol):
    """Compare the generated molecule's heavy-atom graph to a reference graph.

    Source-agnostic comparison ENGINE (bond-order- and stereo-agnostic, via
    ElementGraph). This is the seam for the FUTURE de-novo design path: a
    _reference_mol_from_spec(tokens, ring_bonds) that re-derives the molecule
    INDEPENDENTLY of the main builder produces a clean reference graph and plugs
    in here unchanged; the engine never learns where the reference came from.

    NOT used for the CIF reverse-engineering path: distance-based perception over
    a whole folded peptide is too noisy (spurious close-contact bonds, unmodeled
    side-chain atoms) to compare as a graph: it flags known-good entries. The
    CIF path instead uses the targeted _verify_detected_bonds_geometry check.

    Returns (match, detail):
      match = True   graphs identical (connectivity confirmed)
      match = False  graphs differ (detail = short element-count diff)
      match = None   comparison unavailable (no reference / unparseable)
    """
    if reference_mol is None:
        return None, 'no reference available'
    gen = Chem.MolFromSmiles(generated_smiles)
    if gen is None:
        return None, 'generated SMILES unparseable'
    h_gen = _connectivity_hash(gen)
    h_ref = _connectivity_hash(reference_mol)
    if h_gen is None or h_ref is None:
        return None, 'graph hashing failed'
    if h_gen == h_ref:
        return True, 'match'
    from collections import Counter
    fg = Counter(a.GetSymbol() for a in gen.GetAtoms())
    fr = Counter(a.GetSymbol() for a in reference_mol.GetAtoms())
    diffs = [f'{e}: smiles {fg.get(e, 0)} vs cif {fr.get(e, 0)}'
             for e in sorted(set(fg) | set(fr)) if fg.get(e, 0) != fr.get(e, 0)]
    return False, ('; '.join(diffs) if diffs
                   else 'same formula, different connectivity')


# Covalent bond upper bound (Å). Real covalent bonds between heavy atoms are
# ≤ ~2.1 Å (S–S, the longest common one, is ~2.05); the closest NON-bonded
# contacts, including hydrogen bonds, are ≥ ~2.7 Å. 2.5 Å cleanly separates
# "these atoms are bonded" from "these atoms merely sit near each other".
_BOND_DIST_MAX = 2.5


def _verify_detected_bonds_geometry(det: dict, pdb_id: str, chain_id: str):
    """CIF ground-truth cross-check: is each detected ring bond a real covalent
    contact in the crystal? Warning-only.

    Whole-molecule distance-based bond perception is too noisy on folded peptides
    (spurious close contacts, unmodeled side-chain atoms) to compare graphs. The
    robust signal is targeted: for each detected bond, measure the heavy-atom
    distance between exactly the two atoms it joins, and flag any that exceeds a
    covalent bond length. det['bonds'] already carries the CIF seq_ids and atom
    names, so no token/position remapping is needed.

    Coverage: two-endpoint bonds (SS, SCSC). HT (termini) and SCNT/SCCT (one
    endpoint is a terminus, not carried in det['bonds']) are skipped; HT is the
    most reliable type and the spec-driven checks already cover the rest.

    Scope: this validates DETECTION→spec (is the spec consistent with the
    structure?). Checks 6–8 validate spec→SMILES (does the molecule match the
    spec). Together they span the pipeline.

    Returns (all_ok, problems): all_ok is True/False, or None when nothing was
    checkable (no CIF, no two-endpoint bond).

    Future design path: a de-novo designed peptide has no CIF, so this check is
    reverse-engineering-only. The transferable verification is Checks 6–8; a
    design-time cross-check would re-derive the graph independently and compare
    via verify_connectivity().
    """
    try:
        from . import cyclization as dc
        cif = dc.fetch_cif(pdb_id)
        atoms = dc.parse_atom_site(cif, chain_id)
        coord: dict = {}
        for a in atoms:
            coord.setdefault((a.seq_id, a.atom_name), (a.x, a.y, a.z))

        def dist(p, q):
            return ((p[0]-q[0])**2 + (p[1]-q[1])**2 + (p[2]-q[2])**2) ** 0.5

        checked = 0
        problems = []
        for b in det.get('bonds', []):
            if b.bond_type not in ('SS', 'SCSC') or len(b.positions) < 2:
                continue
            s1, s2 = b.positions[0], b.positions[1]
            if b.bond_type == 'SS':
                n1, n2 = 'SG', 'SG'
            elif len(b.atoms) >= 2:
                n1, n2 = b.atoms[0], b.atoms[1]
            else:
                continue
            p = coord.get((s1, n1)) or (coord.get((s1, 'SD')) if b.bond_type == 'SS' else None)
            q = coord.get((s2, n2)) or (coord.get((s2, 'SD')) if b.bond_type == 'SS' else None)
            if p is None or q is None:
                continue
            checked += 1
            d = dist(p, q)
            if d > _BOND_DIST_MAX:
                problems.append(
                    f'{b.bond_type} {n1}@{s1}-{n2}@{s2}: {d:.2f} Å '
                    f'(> {_BOND_DIST_MAX}, not a covalent bond)')
        if checked == 0:
            return None, []
        return (len(problems) == 0), problems
    except Exception:
        return None, []


def smiles_from_detect(det: dict, tokens: list,
                        assign_stereo: bool = False,
                        pdb_id: str = '',
                        ring_bonds: list = None,
                        caps=None) -> tuple:
    """Convert a detect_cyclization result dict into a cyclic SMILES.

    Main entry point when called from build_fasta_pipeline. Handles cap
    residue filtering (ACE, NH2), delegates to build_cyclic_smiles, and
    optionally calls assign_stereo_from_cif.

    Returns (smiles, validation_dict) where validation_dict is the output of
    validate_smiles().
    """
    bad = [t for t in tokens if t in _SKIP_RESIDUES]
    if bad:
        raise ValueError(f'Contains unsupported macrocyclic residue: {bad}')

    if ring_bonds is None:
        # Filter cap-like tokens (ACE, NH2, and residues without backbone).
        # Remap seq_pos so ring-bond positions stay consistent after removal.
        filtered = [(old_pos, t) for old_pos, t in enumerate(tokens, 1)
                    if _token_has_backbone(t)]
        if len(filtered) < len(tokens):
            old_to_new = {old: new for new, (old, _) in enumerate(filtered, 1)}
            tokens = [t for _, t in filtered]
            seq_pos = {k: old_to_new.get(v, v)
                       for k, v in det.get('seq_pos', {}).items()}
            ring_bonds = _ring_bonds_from_det(det, seq_pos, tokens)
        else:
            ring_bonds = _ring_bonds_from_det(det, det['seq_pos'], tokens)
    smiles = build_cyclic_smiles(tokens, ring_bonds, caps=caps)
    chain_id = det.get('peptide_chain', '')
    if assign_stereo and pdb_id and chain_id:
        smiles = assign_stereo_from_cif(smiles, pdb_id, chain_id)
    val = validate_smiles(smiles, tokens, ring_bonds, caps=caps)

    # Check 9: CIF ground-truth connectivity cross-check (WARNING only).
    # Confirms each detected ring bond is a real covalent contact in the crystal
    # (heavy-atom distance ≤ a covalent bond length). A failure is surfaced as a
    # warning and NEVER sets valid=False: crystal disorder/missing atoms must
    # not drop a structure (protects data retention). Only runs with a structure.
    if pdb_id and chain_id:
        ok, problems = _verify_detected_bonds_geometry(det, pdb_id, chain_id)
        val['connectivity_match'] = ok
        if ok is False:
            val['warnings'].append(
                'CIF geometry: detected bond(s) not at covalent distance: '
                + '; '.join(problems) + ' (review; not auto-rejected)')
    return smiles, val


def _tokens_from_cif(pdb_id: str, chain_id: str) -> list:
    """Extract ordered CCD codes from CIF atom_site for the given chain."""
    from . import cyclization as dc
    cif = dc.fetch_cif(pdb_id)
    atoms = dc.parse_atom_site(cif, chain_id)
    seq_ids = sorted(set(a.seq_id for a in atoms))
    seq_comp: dict = {}
    for a in atoms:
        if a.seq_id not in seq_comp:
            seq_comp[a.seq_id] = a.comp_id
    return [seq_comp[sid] for sid in seq_ids]


def _element_from_name(atom_name: str) -> str:
    """Infer an element symbol (uppercase) from a PDB atom name.

    The element is the first letter of the atom name, with one exception: a name
    starting with 'SE' is selenium, not sulfur. Returns uppercase tokens
    ('C', 'N', 'O', 'S', 'SE', …) so callers should compare case-insensitively
    against RDKit's GetSymbol() (which returns e.g. 'Se' for selenium).

    Examples: 'SG'→'S', 'NZ'→'N', 'OG1'→'O', 'CD'→'C', 'CA'→'C' (carbon, not Ca),
    'SE'/'SEC'→'SE'. Shared by _bond_loss (leaving-group accounting) and the
    ring-junction element check in build_cyclic_smiles.
    """
    if not atom_name:
        return 'C'
    if atom_name.upper().startswith('SE'):
        return 'SE'
    return atom_name[0].upper()


def _bond_loss(atom1_name: str, atom2_name: str) -> tuple[float, int]:
    """Return (mw_lost, heavy_atoms_lost) for a ring-closing bond.

    Used by validate_smiles to compute expected MW and atom count.

    Bond chemistry → what leaves:
      N + C (amide/isopeptide): H₂O (18.015 Da, 1 heavy atom = the OH)
      S + S (disulfide):        2H  ( 2.016 Da, 0 heavy atoms)
      C + C (C-C crosslink):    2H  ( 2.016 Da, 0 heavy atoms)
      O + C (ester):            H₂O (18.015 Da, 1 heavy atom)
      Default:                  2H  ( 2.016 Da, 0 heavy atoms)

    Special case for N+C: if the C atom name ends in a digit (e.g. 'C4', 'C5')
    it is a vinyl/alkyl carbon (Michael acceptor in some crosslinks), not a
    carboxyl C. The bond then loses only 2H, not water.

    Element is inferred from the first letter of the PDB atom name.
    Exception: 'SE' prefix = selenium (not S + something).
    'CA', 'CB' etc. are carbon (C), not calcium (Ca).
    """
    e1 = _element_from_name(atom1_name)
    e2 = _element_from_name(atom2_name)
    pair = frozenset([e1, e2])

    if pair == frozenset(['S', 'S']):
        return 2.016, 0   # disulfide
    elif pair == frozenset(['C', 'C']):
        return 2.016, 0   # C-C bond
    elif 'N' in pair and 'C' in pair:
        # Digit-suffix C names (C4, C5…) are vinyl/alkyl carbons (Michael
        # acceptors), not carboxyl Cs, so only 2H is lost, not water.
        c_name = atom1_name if e1 == 'C' else atom2_name
        if c_name and c_name[-1].isdigit():
            return 2.016, 0
        return 18.015, 1  # amide/isopeptide
    elif 'O' in pair and 'C' in pair:
        return 18.015, 1  # ester
    else:
        return 2.016, 0   # default: just lose 2H


def _expected_stereo_counts(tokens: list) -> tuple | None:
    """Sum assigned (R, S) CIP centres across each token's standalone registry SMILES.

    Used by validate_smiles to verify the assembled molecule did not silently lose or
    invert chirality. For amino acids the CIP label of a centre is invariant between
    the free residue and the peptide (the backbone N always outranks the carbonyl C at
    Cα, sidechain centres are unaffected by backbone bonds), so the per-residue sum is a
    valid reference for the whole-molecule multiset.

    Returns (n_R, n_S), or None if any token cannot be resolved, in which case the
    caller skips the check rather than risk a false positive.
    """
    nR = nS = 0
    for tok in tokens:
        try:
            name = get_residue_name(tok)
            smi = sg.aminodata[name]['SMILES']
            m = Chem.MolFromSmiles(smi)
            if m is None:
                return None
            cen = Chem.FindMolChiralCenters(
                m, includeUnassigned=False, useLegacyImplementation=False)
        except Exception:
            return None
        for _idx, lab in cen:
            if lab == 'R':
                nR += 1
            elif lab == 'S':
                nS += 1
    return (nR, nS)


#: Heavy-atom / MW / formula contribution of each terminal cap, relative to the
#: UNCAPPED assembled molecule. Derived from what `peptide_caps._add_caps`
#: actually builds, not from the CCD:
#:   ACE:   adds C, O, CH3 and bonds the acetyl C to residue 1's backbone N,
#:          which loses one implicit H. Net +2 C, +1 O; +3 heavy atoms;
#:          +C2H2O = 42.037 Da.
#:   NH2:   adds N to the C-terminal carboxyl C and REMOVES that carboxyl's
#:          hydroxyl O. Net +1 N, -1 O; 0 heavy atoms; -O +N +H = -0.984 Da.
#: The hydroxyl is always present when a C-cap is legal, because
#: `peptide_caps.caps_conflict` forbids a C-cap on an HT or SCCT ring bond,
#: the only ways the C-terminus is otherwise consumed.
_CAP_DELTA = {
    "n": {"atoms": 3, "mw": 42.037, "formula": {"C": 2, "O": 1}},
    "c": {"atoms": 0, "mw": -0.984, "formula": {"N": 1, "O": -1}},
}


def _cap_sides(caps):
    """('n',) / ('c',) / ('n','c') / () from a (has_n_cap, has_c_cap) pair."""
    if not caps:
        return ()
    return tuple(s for s, on in zip(("n", "c"), caps) if on)


def validate_smiles(smiles: str, tokens: list[str],
                    ring_bonds: list[RingBond] = None,
                    caps=None) -> dict:
    """Run 5 sanity checks on a generated cyclic peptide SMILES.

    All expected values are derived from the residue registry (no hardcoded
    bounds), so the function works for any residue including NCAAs and PEG
    linkers.

    Returns a dict:
      valid: bool, False if any error-level check fails
      errors: list[str], fatal issues (SMILES unusable)
      warnings: list[str], non-fatal but worth inspecting
      mol_weight, expected_weight, num_atoms, expected_atoms, num_rings,
      expected_rings, formula, expected_formula, all_stereo_assigned

    Check overview:
      1. Parse:         RDKit MolFromSmiles succeeds
      2. Rings:         molecule has ≥1 ring (ring closure did not silently fail)
      3. MW:            actual MW within 2 Da of registry sum minus bond losses
      4. Stereo:        all chiral centres have @/@@ assigned (warning only)
      5. Atom count:    actual heavy atom count within 2 of registry sum minus losses
      6. Formula:       per-element heavy-atom counts match registry sum minus losses
      7. Ring count:    exact: Σ(rings per residue) + number of ring bonds

    Connectivity note: Checks 6–7 are spec-driven (tokens + ring_bonds + registry)
    and so apply unchanged to a hand-authored spec. The "which atoms are bonded"
    question is answered by the ring-junction element check in build_cyclic_smiles
    and, when a structure is available, the CIF graph comparison in
    smiles_from_detect. These together close the gap that inventory checks (MW,
    atom count) leave: a bond to the wrong atom can match mass and count but will
    fail the ring-count, formula, or junction-element checks.
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    result = {
        'valid': True,
        'errors': [],
        'warnings': [],
        'mol_weight': None,
        'expected_weight': None,
        'num_atoms': None,
        'expected_atoms': None,
        'num_rings': None,
        'expected_rings': None,
        'formula': None,
        'expected_formula': None,
        'connectivity_match': None,
        'all_stereo_assigned': False,
        'stereo_matches_registry': None,
    }

    # ── Check 1: RDKit can parse the SMILES ───────────────────────────
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        result['valid'] = False
        result['errors'].append('RDKit cannot parse SMILES')
        return result

    result['num_atoms'] = mol.GetNumAtoms()
    result['mol_weight'] = round(Descriptors.MolWt(mol), 2)
    result['num_rings'] = mol.GetRingInfo().NumRings()

    # ── Check 2: molecule is cyclic ───────────────────────────────────
    if result['num_rings'] == 0:
        result['valid'] = False
        result['errors'].append('molecule has no rings: ring closure failed')

    # ── Check 3: molecular weight from residue registry ───────────────
    # Expected MW formula:
    #   Σ(residue MW) − (n_backbone_bonds × 18.015) − Σ(ring_bond_loss)
    #
    # n_backbone_bonds = n_residues - 1: that many -OH groups were removed
    # during build_linear_mol to form the linear chain's n-1 peptide bonds.
    # Each ring-closing bond then contributes additional loss via _bond_loss.
    # For HT this adds one more 18.015 (N+C amide), bringing the total to
    # n_residues × 18.015, matching the classical "cyclic peptide MW" formula.
    try:
        residue_mws = []
        for token in tokens:
            try:
                name = get_residue_name(token)
                mw = sg.aminodata[name].get('MolWeight')
                if mw is None:
                    result['warnings'].append(
                        f'No MolWeight for {token}; skipping MW check')
                    mw = 0
                residue_mws.append(float(mw))
            except Exception:
                result['warnings'].append(
                    f'Unknown residue {token}; skipping MW check')
                residue_mws.append(0)
        backbone_bonds = len(tokens) - 1
        mw_lost = backbone_bonds * 18.015
        for bond in (ring_bonds or []):
            a1 = bond.atom1 if bond.bond_type != 'HT' else 'N'
            a2 = bond.atom2 if bond.bond_type != 'HT' else 'C'
            mw_loss, atom_loss = _bond_loss(a1, a2)
            mw_lost += mw_loss
        expected = sum(residue_mws) - mw_lost
        # `tokens` is cap-free by construction (caps carry no backbone, so
        # _token_has_backbone / NON_RESIDUES strip them), but `smiles` was built
        # WITH the caps attached. Without this the capped molecule is measured
        # against the uncapped registry sum and every capped entry fails MW,
        # atom-count and formula at once: 39 of 39 buildable capped CPSet
        # entries went OK -> INVALID_SMILES.
        for _side in _cap_sides(caps):
            expected += _CAP_DELTA[_side]['mw']
        result['expected_weight'] = round(expected, 2)
        diff = abs(result['mol_weight'] - result['expected_weight'])
        if diff > 2.0:
            result['valid'] = False
            result['errors'].append(
                f'MW mismatch: got {result["mol_weight"]} '
                f'expected {result["expected_weight"]} (diff={diff:.1f} Da)')
        elif diff > 0.5:
            result['warnings'].append(
                f'MW slightly off by {diff:.1f} Da '
                f'(got {result["mol_weight"]} '
                f'expected {result["expected_weight"]})')
    except Exception as e:
        result['warnings'].append(f'Could not compute expected MW: {e}')

    # ── Check 4: all chiral centres have stereo assigned ──────────────
    # A chiral centre with '?' means @/@@ was not assigned, either because
    # assign_stereo_from_cif was not called or because the CIF had insufficient
    # coverage. The SMILES is still structurally correct (stereo is missing,
    # not wrong), so this is a warning rather than an error.
    chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    unassigned = [c for c in chiral if c[1] == '?']
    result['all_stereo_assigned'] = len(unassigned) == 0
    if unassigned:
        result['warnings'].append(
            f'{len(unassigned)} unassigned chiral centres '
            f'out of {len(chiral)}')

    # ── Check 4b: assembled stereo matches the registry (correctness) ──
    # Check 4 only confirms a marker EXISTS. This compares the assembled molecule's
    # R/S multiset against the sum of each residue's standalone registry SMILES, so a
    # silent inversion (a D-residue flipped to L during assembly, or any future stereo
    # regression) is surfaced rather than passing unnoticed, closing the gap that let
    # the old 3D step corrupt chirality undetected. CIP labels are invariant between
    # the free residue and the peptide for amino acids, so a mismatch is a real
    # loss/inversion. WARNING only: it never sets valid=False, so a good structure is
    # never dropped (protects data retention).
    expected = _expected_stereo_counts(tokens)
    if expected is not None:
        act_R = sum(1 for c in chiral if c[1] == 'R')
        act_S = sum(1 for c in chiral if c[1] == 'S')
        result['stereo_matches_registry'] = (act_R, act_S) == expected
        if (act_R, act_S) != expected:
            result['warnings'].append(
                f'stereo differs from registry: expected '
                f'{expected[0]}R/{expected[1]}S, assembled has '
                f'{act_R}R/{act_S}S ({len(unassigned)} unassigned); '
                f'possible inversion or loss; review')

    # ── Checks 5–7: heavy-atom count, per-element formula, ring count ──
    # One pass over the residue registry SMILES feeds three spec-driven checks:
    #   Check 5  total heavy-atom count (legacy, kept; tolerance 2)
    #   Check 6  per-element formula (C/N/O/S/…), stronger than the total count
    #   Check 7  exact ring count = Σ(rings per residue) + len(ring_bonds)
    # All three use only tokens + ring_bonds + the registry, so they apply
    # unchanged to a hand-authored spec (the future design path).
    #
    # Leaving-group accounting: every backbone peptide bond expels one hydroxyl
    # O; each amide/ester ring bond expels one more O; SS/CC ring bonds expel
    # only H (no heavy atom); see _bond_loss. The single heavy atom lost per
    # amide/ester bond is always that hydroxyl O, so formula loss is O-only.
    try:
        from collections import Counter
        expected_atoms = 0
        expected_formula: Counter = Counter()
        residue_ring_total = 0
        all_known = True
        for token in tokens:
            try:
                name = get_residue_name(token)
                res_mol = Chem.MolFromSmiles(sg.aminodata[name]['SMILES'])
            except Exception:
                result['warnings'].append(
                    f'Unknown residue {token}; skipping atom/formula/ring checks')
                all_known = False
                continue
            if res_mol is None:
                result['warnings'].append(f'Could not parse SMILES for {token}')
                all_known = False
                continue
            expected_atoms += res_mol.GetNumAtoms()
            for a in res_mol.GetAtoms():
                expected_formula[a.GetSymbol()] += 1
            residue_ring_total += res_mol.GetRingInfo().NumRings()

        backbone_bonds = len(tokens) - 1
        atoms_lost = backbone_bonds
        oxygens_lost = backbone_bonds
        for bond in (ring_bonds or []):
            a1 = bond.atom1 if bond.bond_type != 'HT' else 'N'
            a2 = bond.atom2 if bond.bond_type != 'HT' else 'C'
            _mw_loss, atom_loss = _bond_loss(a1, a2)
            atoms_lost += atom_loss
            oxygens_lost += atom_loss   # the lost heavy atom is the hydroxyl O

        # ── Check 5: total heavy-atom count ───────────────────────────
        if all_known:
            expected_atoms -= atoms_lost
            for _side in _cap_sides(caps):        # see _CAP_DELTA
                expected_atoms += _CAP_DELTA[_side]['atoms']
            result['expected_atoms'] = expected_atoms
            diff = abs(result['num_atoms'] - expected_atoms)
            if diff > 2:
                result['valid'] = False
                result['errors'].append(
                    f'Atom count mismatch: got {result["num_atoms"]} '
                    f'expected {expected_atoms} (diff={diff})')
            elif diff > 0:
                result['warnings'].append(
                    f'Atom count off by {diff} '
                    f'(got {result["num_atoms"]} expected {expected_atoms})')

        # ── Check 6 & 7 need the ring-bond leaving-group accounting, so
        #     they only run when ring_bonds is supplied and all residues known.
        if all_known and ring_bonds is not None:
            # ── Check 6: per-element formula ──────────────────────────
            expected_formula['O'] -= oxygens_lost
            for _side in _cap_sides(caps):        # see _CAP_DELTA
                for _el, _n in _CAP_DELTA[_side]['formula'].items():
                    expected_formula[_el] += _n
            actual_formula: Counter = Counter()
            for a in mol.GetAtoms():
                actual_formula[a.GetSymbol()] += 1
            result['formula'] = dict(actual_formula)
            result['expected_formula'] = {k: v for k, v in expected_formula.items() if v}
            elem_diffs = []
            for elem in set(expected_formula) | set(actual_formula):
                exp = expected_formula.get(elem, 0)
                act = actual_formula.get(elem, 0)
                if exp != act:
                    elem_diffs.append(f'{elem}: got {act} expected {exp}')
            if elem_diffs:
                result['valid'] = False
                result['errors'].append(
                    'Formula mismatch: ' + ', '.join(sorted(elem_diffs)))

            # ── Check 7: exact ring count ─────────────────────────────
            expected_rings = residue_ring_total + len(ring_bonds)
            result['expected_rings'] = expected_rings
            if result['num_rings'] != expected_rings:
                result['valid'] = False
                result['errors'].append(
                    f'Ring count mismatch: got {result["num_rings"]} '
                    f'expected {expected_rings} '
                    f'(Σ residue rings {residue_ring_total} + '
                    f'{len(ring_bonds)} ring bonds)')
    except Exception as e:
        result['warnings'].append(
            f'Could not compute expected atom/formula/ring counts: {e}')

    return result


def _print_validation(label: str, smiles: str, tokens: list,
                      ring_bonds: list = None) -> None:
    v = validate_smiles(smiles, tokens, ring_bonds)
    status = 'PASS' if v['valid'] else 'FAIL'
    print(f"  validate [{status}]  atoms={v['num_atoms']} (exp {v['expected_atoms']})  "
          f"MW={v['mol_weight']} (exp {v['expected_weight']})  "
          f"rings={v['num_rings']}  stereo_ok={v['all_stereo_assigned']}")
    for e in v['errors']:
        print(f"    ERROR: {e}")
    for w in v['warnings']:
        print(f"    WARN:  {w}")


if __name__ == '__main__':
    from . import cyclization as dc

    # ── Test 1: HT, cyclo-RLFGDLINR (all standard AAs) ──────────────────────
    print("Test 1: HT (cyclo-RLFGDLINR):")
    try:
        tokens1 = ['ARG', 'LEU', 'PHE', 'GLY', 'ASP', 'LEU', 'ILE', 'ASN', 'ARG']
        ring_bonds1 = [RingBond(1, 'N', 9, 'C', 'HT')]
        smiles1 = build_cyclic_smiles(tokens1, ring_bonds1)
        mol1 = Chem.MolFromSmiles(smiles1)
        print(f"  {'PASS' if mol1 else 'FAIL'}: {smiles1[:80]}")
        _print_validation('HT', smiles1, tokens1, ring_bonds1)
    except Exception as e:
        print(f"  FAIL: {e}")

    # ── Test 2: SS, 5JQY ─────────────────────────────────────────────────────
    print("Test 2: SS (5JQY):")
    try:
        det2 = dc.process_entry({'PDB': '5JQY', 'aminoacid_length': '18', 'type': ''})
        tokens2 = _tokens_from_cif('5JQY', det2['peptide_chain'])
        print(f"  sequence ({len(tokens2)}): {tokens2}")
        print(f"  bonds: {[(b.bond_type, b.positions, b.atoms) for b in det2['bonds']]}")
        ring_bonds2 = _ring_bonds_from_det(det2, det2['seq_pos'], tokens2)
        smiles2, _ = smiles_from_detect(det2, tokens2)
        mol2 = Chem.MolFromSmiles(smiles2)
        print(f"  {'PASS' if mol2 else 'FAIL'}: {smiles2[:80]}")
        _print_validation('SS', smiles2, tokens2, ring_bonds2)
    except Exception as e:
        print(f"  FAIL: {e}")

    # ── Test 3: SCSC, 5LSO ───────────────────────────────────────────────────
    print("Test 3: SCSC (5LSO):")
    try:
        det3 = dc.process_entry({'PDB': '5LSO', 'aminoacid_length': '6', 'type': ''})
        tokens3 = _tokens_from_cif('5LSO', det3['peptide_chain'])
        print(f"  sequence ({len(tokens3)}): {tokens3}")
        print(f"  bonds: {[(b.bond_type, b.positions, b.atoms) for b in det3['bonds']]}")
        ring_bonds3 = _ring_bonds_from_det(det3, det3['seq_pos'], tokens3)
        smiles3, _ = smiles_from_detect(det3, tokens3)
        mol3 = Chem.MolFromSmiles(smiles3)
        print(f"  {'PASS' if mol3 else 'FAIL'}: {smiles3[:80]}")
        _print_validation('SCSC', smiles3, tokens3, ring_bonds3)
    except Exception as e:
        print(f"  FAIL: {e}")

    # ── Test 4: validate_smiles edge cases ────────────────────────────────────
    print("Test 4: validate_smiles edge cases:")
    # 4a: invalid SMILES
    v = validate_smiles('not-a-smiles', ['ALA'])
    print(f"  4a invalid SMILES: valid={v['valid']} errors={v['errors']}")
    # 4b: linear (non-cyclic) SMILES
    v = validate_smiles('NCC(=O)NCC(=O)O', ['GLY', 'GLY'])
    print(f"  4b linear SMILES:  valid={v['valid']} errors={v['errors']}")
    # 4c: unknown residue token
    tokens4c = ['ALA', 'GLY', 'UNK_XYZ']
    smiles4c = build_cyclic_smiles(['ALA', 'GLY'], [RingBond(1, 'N', 2, 'C', 'HT')])
    v = validate_smiles(smiles4c, tokens4c)
    print(f"  4c unknown token:  valid={v['valid']} warnings={v['warnings']}")
