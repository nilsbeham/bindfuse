"""Attach terminal capping groups to the assembled peptide ligand.

Why this exists: a deposited N-terminal acetyl (ACE) or C-terminal amide (NH2)
is part of the molecule the affinity was measured for. Dropping it leaves a free
amine or acid where the assay had a neutral amide — different mass, different
H-bonding, and under physiological protonation a different charge, at the exact
end of the peptide that sits in the binding site.

Be precise about what changes in the GRAPH, though: the assembler builds neutral
termini (-NH2, -COOH), never a zwitterion, so RDKit reports formal charge 0 both
before and after capping (verified across all 39 buildable capped CPSet entries,
whole-molecule and per-terminal-atom). The charge argument is about protonation
state in solution, which this pipeline never represents. What capping actually
changes in the molecule handed to the model is constitution: neutral amine ->
neutral amide, neutral acid -> neutral amide, +3 heavy atoms per ACE and net 0
per NH2 (one N added, the carboxyl -OH removed). Do not go looking for a formal
charge delta to confirm the fix worked — there isn't one, and there shouldn't be.

227 of the 1,688 PPIKB entries have such a cap in the deposited
structure, and the workbook records 437 acetyl and 626 amide terminal
modifications, so the assay really did measure a capped molecule.

They were being stripped twice over: `clean_structure`'s keep-predicate requires
a CA atom (caps have none), and `smiles_gen._token_has_backbone` rejects them
because the residue assembler links residues through an N-CA-C(=O) backbone that
a cap does not have.

Rather than teach that assembler about backbone-less residues — validated
chemistry code with a long bug history — caps are attached HERE, after assembly,
as an explicit post-step. The cap's atoms then live in the ligand mol itself, so
they reach the model the same way every other ligand atom does: mol -> complex
mmCIF LIG residue -> parse_mmcif -> ligand tokens. Keeping the coordinates alone
would not be enough; the atoms have to be in the molecule that defines the
ligand's composition.
"""
from __future__ import annotations

from rdkit import Chem
from rdkit.Geometry import Point3D

import peptide_chain_select as pcs

#: Heavy atoms each cap contributes, by PDB atom name.
ACE_ATOMS = ("C", "O", "CH3")
NH2_ATOMS = ("N",)


class IncompleteCap(Exception):
    """A deposited cap does not model all of its own atoms.

    Attaching a partial acetyl (say, without its carbonyl oxygen) would build a
    different functional group, and dropping it silently would restore the
    charged free terminus this whole fix exists to avoid. Neither is acceptable,
    so the entry is reported instead — a data condition, not a failure.
    """


def find_terminal_caps(chain_residues) -> tuple[object | None, object | None]:
    """(n_terminal_cap, c_terminal_cap) residues, or None where absent.

    A cap is only recognised at the terminus it belongs to: ACE/FOR acylate the
    N-terminus, NH2/NME amidate the C-terminus. A cap residue sitting anywhere
    else is not a terminal cap and is left alone.
    """
    if not chain_residues:
        return None, None
    n_cap = c_cap = None
    first, last = chain_residues[0], chain_residues[-1]
    if first.name.strip().upper() in ("ACE", "FOR"):
        n_cap = first
    if last.name.strip().upper() in ("NH2", "NME"):
        c_cap = last
    # A cap residue anywhere other than the terminus it belongs to cannot be
    # attached by this module, and dropping it silently would ship a differently
    # capped molecule (1LKK chain B carries ACE at BOTH ends). Refuse instead.
    stray = [r.name for i, r in enumerate(chain_residues)
             if pcs.is_cap_residue(r.name)
             and r is not n_cap and r is not c_cap]
    if stray:
        raise IncompleteCap(
            f"cap residue(s) {stray} sit away from the terminus they belong to; "
            f"attaching them is not supported and dropping them would change the "
            f"molecule")
    # The recogniser accepts NME/FOR but the builder only knows ACE and NH2, so a
    # cap it cannot construct must not be silently mis-built (an NME would lose
    # its methyl and become a primary amide). Neither occurs in the current data.
    if n_cap is not None and n_cap.name.strip().upper() != "ACE":
        raise IncompleteCap(f"N-terminal cap {n_cap.name} is not supported by the builder")
    if c_cap is not None and c_cap.name.strip().upper() != "NH2":
        raise IncompleteCap(f"C-terminal cap {c_cap.name} is not supported by the builder")
    return n_cap, c_cap


def _carboxyl_hydroxyl(mol, carbon_idx: int) -> int | None:
    """The -OH oxygen of a free carboxyl on `carbon_idx` (not the carbonyl =O)."""
    for nb in mol.GetAtomWithIdx(carbon_idx).GetNeighbors():
        if nb.GetSymbol() != "O" or nb.GetDegree() != 1:
            continue
        bond = mol.GetBondBetweenAtoms(carbon_idx, nb.GetIdx())
        if bond.GetBondType() == Chem.BondType.SINGLE:
            return nb.GetIdx()
    return None


def check_geometry(mol, bond_min: float, bond_max: float) -> list[tuple[int, int, float]]:
    """Bonds outside the physical window, worst first. Empty means the mol is sane."""
    conf = mol.GetConformer()
    bad = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        d = (conf.GetAtomPosition(i) - conf.GetAtomPosition(j)).Length()
        if not (bond_min < d < bond_max):
            bad.append((i, j, d))
    return sorted(bad, key=lambda x: -abs(x[2] - 1.4))


#: Which terminus each cap belongs to (mirrors peptide_completion's split).
NTERM_CAPS = frozenset({"ACE", "FOR"})
CTERM_CAPS = frozenset({"NH2", "NME"})


def caps_from_modifications(canonical_seq: str, modifications) -> tuple[bool, bool]:
    """(has_n_cap, has_c_cap) for one entry, from the modifications CSV.

    THE single source of the cap decision for all three CPSet pose sources.  A
    and B and C must agree about which molecule they describe, and the only way
    to guarantee that is to derive the answer once, from data all three already
    read, rather than three times from three different places (Pose A sees the
    crystal token list, B and C see `canonical_seq`; those can disagree when the
    crystal leaves a cap unresolved).

    Two encodings occur and both are handled.  Normally a cap is an `X` in
    `canonical_seq` with a `{position, ccd}` entry naming it.  But the
    `non_canonical == 'C'` branch of the affinity pipeline hardcodes
    `modifications_json = "[]"`, so for 12 CPSet entries the cap survives only as
    a bare terminal `X` with nothing naming it — the same convention
    `tokens_and_ring_bonds` already resolves positionally.  Reading only the
    modifications list would silently miss exactly those 12.
    """
    seq = (canonical_seq or "").strip()
    if not seq:
        return False, False
    by_pos = {int(m["position"]): str(m.get("ccd", "")).strip().upper()
              for m in (modifications or []) if m.get("position") is not None}
    first, last = by_pos.get(1, ""), by_pos.get(len(seq), "")
    # A terminal X with no modification entry is a cap by this pipeline's own
    # convention; an interior X is an unresolved residue and is NOT guessed.
    n_cap = first in NTERM_CAPS or (seq[0] == "X" and not first)
    c_cap = last in CTERM_CAPS or (len(seq) > 1 and seq[-1] == "X" and not last)
    return n_cap, c_cap


def caps_conflict(ring_bonds, n_cap: bool, c_cap: bool) -> list[str]:
    """Termini a ring closure already consumes, which a cap cannot also occupy.

    A cap and a ring bond compete for the same backbone atom: an ACE acylates
    residue 1's N, an NH2 amidates residue N's C, and HT/SCNT/SCCT close onto
    exactly those atoms.  Attaching both would over-coordinate the atom (or, for
    SCCT, add an amide N to a carbon whose carboxyl -OH the ring bond already
    consumed, so `_carboxyl_hydroxyl` finds nothing to remove and the result is
    a chemically impossible C-terminus).

    Empty means the caps and the ring system are compatible.  On the CPSet set
    this returns empty for all 46 capped entries — the deposited chemistry is
    self-consistent: every SCCT entry (ring at the C-terminus) carries an ACE at
    the free N-terminus, every SCNT entry (ring at the N-terminus) carries an
    NH2 at the free C-terminus, and no head-to-tail macrocycle carries a cap at
    all, because it has no free terminus to cap.  The guard exists so that a
    deposit which violates that pattern fails loudly instead of silently
    building a different molecule.
    """
    n_used = c_used = False
    for b in ring_bonds or ():
        bt = str(getattr(b, "bond_type", "") or "").strip().upper()
        if bt == "HT":
            n_used = c_used = True
        elif bt == "SCNT":
            n_used = True
        elif bt == "SCCT":
            c_used = True
    bad = []
    if n_cap and n_used:
        bad.append("N-terminal cap onto a ring-closing N")
    if c_cap and c_used:
        bad.append("C-terminal cap onto a ring-closing C")
    return bad


def attach_caps_graph(mol, atom_map: dict, n_residues: int,
                      n_cap: bool = False, c_cap: bool = False):
    """Attach caps as GRAPH only — no coordinates required or set.

    Needed by the two consumers that define the molecule without a pose: the
    Stage-2 SMILES that Pose A folds, and the SMILES-equality gate the Pose B/C
    drivers run before injection. Those must describe the same capped molecule
    the crystal shows, or the three pose sources stop scoring the same thing.

    `attach_caps` is the coordinate-carrying version and delegates here.
    """
    rw = Chem.RWMol(mol)
    added = _add_caps(rw, atom_map, n_residues, n_cap, c_cap, coords=None)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out, added


def _add_caps(rw, atom_map: dict, n_residues: int, n_cap, c_cap, coords) -> int:
    """Shared graph surgery. `coords`, when given, maps atom name -> gemmi atom.

    One implementation so the graph the SMILES describes and the graph the pose
    carries can never drift apart.
    """
    conf = rw.GetConformer() if coords is not None else None
    added = 0

    if n_cap:
        n_idx = atom_map.get(1, {}).get("N")
        if n_idx is None:
            raise ValueError("cannot attach an N-terminal cap: residue 1 has no 'N'")
        idx = {}
        for name in ACE_ATOMS:
            idx[name] = rw.AddAtom(Chem.Atom(8 if name == "O" else 6))
            if coords is not None:
                src = coords["n"][name]
                conf.SetAtomPosition(idx[name], Point3D(src.pos.x, src.pos.y, src.pos.z))
            added += 1
        rw.AddBond(idx["C"], idx["O"], Chem.BondType.DOUBLE)
        rw.AddBond(idx["C"], idx["CH3"], Chem.BondType.SINGLE)
        rw.AddBond(idx["C"], n_idx, Chem.BondType.SINGLE)     # acetyl -> backbone N

    if c_cap:
        c_idx = atom_map.get(n_residues, {}).get("C")
        if c_idx is None:
            raise ValueError(
                f"cannot attach a C-terminal cap: residue {n_residues} has no 'C'")
        # An amide C-terminus replaces the carboxyl -OH; leaving it would make a
        # chemically impossible C(=O)(OH)(NH2).
        oh = _carboxyl_hydroxyl(rw, c_idx)
        n_new = rw.AddAtom(Chem.Atom(7))
        if coords is not None:
            src = coords["c"]["N"]
            conf.SetAtomPosition(n_new, Point3D(src.pos.x, src.pos.y, src.pos.z))
        rw.AddBond(c_idx, n_new, Chem.BondType.SINGLE)
        added += 1
        if oh is not None:
            rw.RemoveAtom(oh)          # indices above `oh` shift down by one
            added -= 1                 # net atom change, so callers can log honestly
    return added


def assert_deposited_cap_complete(chain_residues, n_cap: bool, c_cap: bool) -> None:
    """The deposit must model every atom of a cap the ligand is about to carry.

    Only for coordinate-injection paths.  Pose A folds and Pose B scores a
    predicted pose, so neither needs the crystal to contain the cap; Pose C
    copies deposited coordinates, and a cap that the ligand carries but the
    deposit does not model leaves `inject_conformer` with atoms it cannot place.
    It already fails in that case — but as `could not place 1 atom(s) ['O']`,
    which names neither the cap nor the reason.  Two CPSet entries hit this:
    1SLE's ACE models C and CH3 but no carbonyl O, and 5W89's NH2 is named in
    `modifications_json` but absent from the coordinates entirely.

    Raising here rather than generating the missing atoms is deliberate: this is
    the injection path, and inventing a cap atom would be exactly the fabrication
    the completion policy forbids.
    """
    if not (n_cap or c_cap) or not chain_residues:
        return
    first, last = chain_residues[0], chain_residues[-1]
    if n_cap:
        if not pcs.is_cap_residue(first.name):
            raise IncompleteCap(
                f"the ligand carries an N-terminal cap but the deposited chain "
                f"starts with {first.name!r}, which is not a cap residue")
        have = {a.name.strip() for a in first}
        missing = [nm for nm in ACE_ATOMS if nm not in have]
        if missing:
            raise IncompleteCap(
                f"deposited N-terminal cap {first.name} does not model atom(s) "
                f"{missing}; its coordinates cannot be copied and generating them "
                f"would fabricate chemistry on a coordinate-injection path")
    if c_cap:
        if not pcs.is_cap_residue(last.name):
            raise IncompleteCap(
                f"the ligand carries a C-terminal cap but the deposited chain "
                f"ends with {last.name!r}, which is not a cap residue")
        if "N" not in {a.name.strip() for a in last}:
            raise IncompleteCap(
                f"deposited C-terminal cap {last.name} does not model its 'N'")


def cap_assembled_mol(mol, atom_map: dict, n_residues: int, ring_bonds,
                      n_cap: bool, c_cap: bool):
    """Graph-only capping of an assembled, cap-FREE peptide mol.

    The one entry point the three CPSet pose sources share, so Pose A's Stage-2
    SMILES and the mol Poses B and C rebuild for the SMILES-equality gate cannot
    describe different molecules.  Assemble cap-free, then cap here — the residue
    assembler links through an N-CA-C(=O) backbone that a cap does not have, and
    teaching it about backbone-less residues is the change this module exists to
    avoid.

    Must be called AFTER ring bonds are applied and verified: an amide C-cap
    removes the carboxyl -OH, which shifts every atom index above it.

    Returns (mol, n_added, atom_map) — the THIRD value is not optional bookkeeping.
    Because of that -OH removal the caller's `atom_map` is stale the moment a C-cap
    is attached: measured over the 29 buildable C-capped CPSet entries, 22 have at
    least one backbone N/CA/C/O sitting above the removed hydroxyl (5O4Y has 41 of
    60 indices stale). Both drivers hand `atom_map` to
    `peptide_completion.assert_injection_matches_deposited` AFTER capping, and a
    stale map made that guard compare the wrong atoms — 5O45, 5O4Y and 5Y7W raised
    a spurious `AnchorSwap` that vanishes once the indices are corrected. The map
    is rebuilt here from a per-atom tag rather than by arithmetic on the removed
    index, so it stays correct however `_add_caps` changes.
    """
    if not (n_cap or c_cap):
        return mol, 0, atom_map
    bad = caps_conflict(ring_bonds, n_cap, c_cap)
    if bad:
        raise IncompleteCap(
            "; ".join(bad) + " — the ring closure already consumes that "
            "backbone atom, so the cap cannot be attached without building a "
            "different molecule")
    work = Chem.Mol(mol)
    for atom in work.GetAtoms():
        atom.SetIntProp("_precap_idx", atom.GetIdx())
    capped, added = attach_caps_graph(work, atom_map, n_residues,
                                      n_cap=n_cap, c_cap=c_cap)
    old2new = {a.GetIntProp("_precap_idx"): a.GetIdx()
               for a in capped.GetAtoms() if a.HasProp("_precap_idx")}
    remapped = {pos: {nm: old2new[i] for nm, i in names.items() if i in old2new}
                for pos, names in (atom_map or {}).items()}
    # Clear the tag: the drivers set Chem.SetDefaultPickleProperties(AllProps) so
    # that the per-atom "name" survives into the pickle parse_mmcif reads, which
    # means any stray property rides along with it. This one is scaffolding for
    # the remap above and has no business reaching the ligand.
    for atom in capped.GetAtoms():
        if atom.HasProp("_precap_idx"):
            atom.ClearProp("_precap_idx")
    return capped, added, remapped


def attach_caps(mol, atom_map: dict, n_residues: int,
                n_cap=None, c_cap=None) -> tuple[object, int]:
    """Return (mol_with_caps, n_cap_atoms_added).

    `atom_map` is build_mol's {1-based residue position: {atom name: index}}.
    Cap coordinates come from the deposited residues, so every cap atom carries a
    genuine experimental position — nothing here is generated.

    The molecule must already carry a conformer; cap atoms are appended to it.
    """
    if n_cap is None and c_cap is None:
        return mol, 0
    if mol.GetNumConformers() == 0:
        raise ValueError("attach_caps needs a mol that already has a conformer")

    coords = {}
    if n_cap is not None:
        by_name = {a.name.strip(): a for a in n_cap}
        missing = [nm for nm in ACE_ATOMS if nm not in by_name]
        if missing:
            raise IncompleteCap(
                f"N-terminal cap {n_cap.name} does not model atom(s) {missing}")
        coords["n"] = by_name
    if c_cap is not None:
        by_name = {a.name.strip(): a for a in c_cap}
        if "N" not in by_name:
            raise IncompleteCap(
                f"C-terminal cap {c_cap.name} does not model its 'N'")
        coords["c"] = by_name

    rw = Chem.RWMol(mol)
    added = _add_caps(rw, atom_map, n_residues,
                      n_cap is not None, c_cap is not None, coords)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out, added
