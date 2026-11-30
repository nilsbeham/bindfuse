"""Shared full-length peptide completion for the experimental-coordinate paths.

The problem this solves: when a deposited structure does not resolve every
residue of the peptide the affinity was measured for, the PPIKB tracks derive
their ligand from the crystal and so silently score a *fragment* against a label
that describes the whole molecule.  Nothing is fabricated by that; the atoms
are real, but the molecule being scored is not the molecule the Kd belongs to.
See CHAIN_SELECTION_DESIGN.md and the coverage/truncation investigations.

The policy implemented here is two-tier:

  * **exclude** when so much is missing that any completion would be mostly
    generated rather than measured. An entry is attempted only if it passes BOTH
    `MAX_MISSING_RESIDUES` (<= 3) AND `MAX_GENERATED_FRACTION` (<= 0.25);
    failing EITHER excludes it (the code is two independent early returns, so
    read as an OR on exclusion, an AND on admission);
  * **complete** otherwise: every resolved atom is pinned to its exact
    deposited coordinate and only the missing residues are generated, then the
    result is checked for physically plausible bond lengths (particularly at
    the junctions between real and generated atoms).  A completion whose
    geometry is implausible means the real anchors do not leave room for a
    sensible answer, and the entry is dropped rather than kept broken.

Deliberately NOT handled here (scoped follow-up):
  * cyclic peptides: the ring closure cannot be placed from sequence alone for
    SCSC/SCNT/SCCT/BICYCLIC/STAPLE, and the macrocycle must be rebuilt rather
    than a tail appended.  They get their own status, never the generic one.
  * an embedding retry ladder, measured to recover ~10-15 entries, declined as
    not worth the complexity.

This module owns the mechanism for every consumer; do not re-implement it.
`ppikb_boltzina_pipeline` (Pose C) uses the full path including coordinates;
`build_fasta_pipeline`'s PPIKB Stage-1 row builder uses `complete_folded_sequence`,
because that track self-folds and has no coordinates to pin.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

import peptide_chain_select as pcs

# ── policy constants ─────────────────────────────────────────────────────────
#: More missing residues than this and completion would be guesswork, not repair.
#: Justified against the real distribution: at <=3 the median completed molecule
#: is 23% generated and the worst is 42%; at 4 the worst jumps to 62%.
MAX_MISSING_RESIDUES = 3
#: Independent cap, because a residue count alone does not bound how much of a
#: SHORT peptide would be invented (a 4-mer missing 2 is 50% generated).
MAX_GENERATED_FRACTION = 0.25
#: The gate above is applied to a PROJECTION made before assembly, which counts
#: only the missing residues. The realised figure also includes atoms of
#: partially resolved residues (a disordered side chain the crystal omitted), so
#: it is always higher: 16 of 125 completions exceeded 0.25 in practice. The cap
#: is therefore re-applied to the realised value after the molecule exists.
#: Atoms the assembler cannot name are a separate failure (see below), not slack.
MAX_UNMATCHED_FRACTION = 0.05

#: Bond window for the COMPLETED molecule. Deliberately tighter than the drivers'
#: _BOND_MIN/_BOND_MAX (0.7-2.2 A), which is a PARSE-sanity window: 0.70-1.15 A is
#: physically empty (the shortest heavy-heavy bond in this chemistry is C=O at
#: 1.23 A, the shortest possible is C#N at ~1.16 A), so that floor admits
#: impossible geometry. Measured with the loose window: 2HWN shipped a 0.959 A
#: C-N bond as status=OK, 1KJG 1.133 A, 1MK7 1.119 A, and roughly 10-20% of
#: completions carried at least one bond outside 1.15-1.95 A.
COMPLETION_BOND_MIN = 1.15
COMPLETION_BOND_MAX = 2.15
#: Sulfur is the exception at the top end: a disulfide is 2.03-2.05 A by design
#: (the whole point of the SS ring-bond type), and C-S runs to ~1.82 A.
COMPLETION_BOND_MAX_SULFUR = 2.20

# ── statuses ─────────────────────────────────────────────────────────────────
COMPLETE = "COMPLETE"                       # crystal already resolves everything
COMPLETED = "COMPLETED"                     # completed and geometry verified
TOO_MUCH_MISSING = "TOO_MUCH_MISSING"
UNIDENTIFIED_RESIDUE = "UNIDENTIFIED_RESIDUE"
CYCLIC_COMPLETION_DEFERRED = "CYCLIC_COMPLETION_DEFERRED"
FAILED_CHEMISTRY = "FAILED_CHEMISTRY"
COMPLETION_FAILED = "COMPLETION_FAILED"     # could not build or embed
RECEPTOR_CLASH = "RECEPTOR_CLASH"           # generated residues sit inside the receptor

#: Statuses that keep the entry on record but out of the primary analysis.
NON_PRIMARY_STATUSES = frozenset({
    TOO_MUCH_MISSING, UNIDENTIFIED_RESIDUE, CYCLIC_COMPLETION_DEFERRED,
    FAILED_CHEMISTRY, COMPLETION_FAILED, RECEPTOR_CLASH,
})

ONE_TO_THREE = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY",
    "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU", "M": "MET", "N": "ASN",
    "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL",
    "W": "TRP", "Y": "TYR",
}

#: Heavy atoms contributed by each residue inside a chain (backbone N,CA,C,O +
#: side chain).  Used only to project the generated fraction BEFORE the molecule
#: is built, so the exclusion decision can be made without paying for assembly.
_HEAVY = {"G": 4, "A": 5, "S": 6, "C": 6, "T": 7, "P": 7, "V": 7, "N": 8,
          "D": 8, "L": 8, "I": 8, "M": 8, "Q": 9, "E": 9, "K": 9, "H": 10,
          "F": 11, "R": 11, "Y": 12, "W": 14}
_HEAVY_AVG = sum(_HEAVY.values()) / len(_HEAVY)


@dataclass
class CompletionPlan:
    """What should happen to one entry, decided before any molecule is built."""
    status: str
    reason: str = ""
    tokens: list[str] = field(default_factory=list)      # full-length CCD codes
    ref2chain: dict[int, int] = field(default_factory=dict)
    missing: list[int] = field(default_factory=list)     # 0-based reported indices
    generated_fraction: float = 0.0
    reported_seq: str = ""

    @property
    def usable(self) -> bool:
        return self.status in (COMPLETE, COMPLETED)


@dataclass
class CompletionResult:
    status: str
    reason: str = ""
    mol: object | None = None
    n_pinned: int = 0
    n_generated: int = 0
    generated_fraction: float = 0.0
    worst_bond: float = 0.0
    n_junction_bonds: int = 0
    #: build_mol's {1-based residue position: {atom name: index}}. Heavy-atom
    #: indices survive the AddHs/embed/RemoveHs round trip, so this stays valid
    #: for the returned mol and lets callers attach terminal caps afterwards.
    atom_map: dict = field(default_factory=dict)


def _align_positions(letters: list[str], idx: list[int],
                     reported: str) -> dict[int, int]:
    """{reported index -> original index} from a compacted letter sequence.

    `letters[k]` is the one-letter code of the residue/token whose ORIGINAL
    index is `idx[k]`.  Anything dropped before alignment (a cap, a
    co-crystallised solvent) simply has no entry in `idx`, which is what keeps
    it from shifting the register while still letting the caller address the
    original list.
    """
    seq = "".join(letters)
    if not seq or not reported:
        return {}
    # Indexing [0] rather than len()-ing: a Bio.Align result counts every
    # co-optimal path and overflows int64 on long repetitive sequences.
    alignment = pcs._ALIGNER.align(seq, reported)[0]
    out: dict[int, int] = {}
    for (cs, ce), (rs, _re) in zip(alignment.aligned[0], alignment.aligned[1]):
        for k in range(int(ce) - int(cs)):
            out[int(rs) + k] = idx[int(cs) + k]
    return out


def align_reported_to_chain(chain_residues, reported_seq) -> tuple[dict[int, int], str]:
    """{reported index -> chain residue index} for every aligned residue pair.

    Cap residues are skipped when building the sequence used for alignment: a
    cap reads as 'X' and never appears in the reported sequence, so leaving it
    in would shift the whole register by one.
    """
    reported = pcs.normalise_sequence(reported_seq)
    idx, letters = [], []
    for i, res in enumerate(chain_residues):
        if is_cap_residue(res.name):
            continue
        idx.append(i)
        letters.append(pcs.residue_one_letter(res.name))
    return _align_positions(letters, idx, reported), reported


def align_tokens_to_reported(tokens, reported_seq, ignore=()) -> dict[int, int]:
    """{reported index -> token index}: the CCD-code sibling of the above.

    The CPSet SMILES path holds three-letter CCD codes rather than gemmi
    residues, so it cannot use `align_reported_to_chain`.  `ignore` names tokens
    that are not part of the peptide at all (co-crystallised solvent/ligand);
    like caps they are dropped before aligning so they cannot shift the
    register, but the returned indices still address `tokens` as given.
    """
    reported = pcs.normalise_sequence(reported_seq)
    skip = {str(t).strip().upper() for t in ignore}
    idx, letters = [], []
    for i, tok in enumerate(tokens):
        name = str(tok).strip().upper()
        if name in skip or is_cap_residue(name):
            continue
        idx.append(i)
        letters.append(pcs.residue_one_letter(name))
    return _align_positions(letters, idx, reported)


@dataclass
class TokenRebuild:
    """Result of projecting a crystal token list onto the reported sequence."""
    tokens: list[str] = field(default_factory=list)
    #: CIF sequence id -> 1-based position in `tokens`, ready for
    #: `smiles_gen._ring_bonds_from_det`.
    seq_pos: dict = field(default_factory=dict)
    #: Non-empty means the rebuild must NOT be applied; the caller keeps what it
    #: had and logs this reason.  Never a silent no-op.
    refused: str = ""
    n_generated: int = 0

    @property
    def usable(self) -> bool:
        return not self.refused and bool(self.tokens)


def rebuild_full_length_tokens(crystal_tokens, reported_seq, seq_pos=None,
                               required_positions=(),
                               ignore=(), reported_caps=None,
                               terminal_anchor: bool = False) -> TokenRebuild:
    """Full-length token list for a SELF-FOLDING path, ring bonds remapped.

    A path that injects coordinates must derive its molecule from the crystal;
    a path that folds its own structure must derive it from the reported
    sequence, because there is nothing to inject and a residue the crystal
    failed to resolve is still part of the molecule the affinity describes.
    Pose A folds, so it belongs to the second group; see the Pose A truncation
    note in `build_fasta_pipeline`.

    Positions the crystal resolved keep the crystal's own CCD code (preserving
    D-residues and NCAAs); positions it did not resolve get the standard code
    for the reported letter.

    Ring bonds are the reason this cannot be a one-liner: `seq_pos` is indexed
    in CRYSTAL-residue space, so every cross-link would land on the wrong
    residue if the token list grew underneath it.  They are remapped here
    through the same alignment, and `required_positions` (the CIF sequence ids
    the detected bonds actually reference) must ALL survive that remap or the
    rebuild is refused outright.  A truncated molecule is a known, recorded
    defect; a macrocycle whose cross-link moved is a silent wrong answer.

    `reported_caps` maps a 0-based REPORTED index to the cap's CCD code. A cap
    is written as 'X' in `canonical_seq` but is dropped from the token side of
    the alignment (it has no backbone), so without this those positions look
    like unresolved residues of unknown chemistry and refuse an otherwise fine
    rebuild: 3TDZ and 5C3F are each a single standard residue short and were
    refused purely for carrying an ACE the crystal does resolve.

    `terminal_anchor` must be set for bond types whose ring closure is anchored
    at the FIRST or LAST token rather than at a numbered position (HT closes
    1->N; SCCT and SCNT anchor one end at the terminus). Growing the token list
    moves that anchor onto a different residue, and because the anchor is
    implicit it is invisible to `required_positions`. Refused rather than
    silently redefining the macrocycle.
    """
    reported = pcs.normalise_sequence(reported_seq)
    if not reported:
        return TokenRebuild(refused="no reported peptide sequence")
    ref2tok = align_tokens_to_reported(crystal_tokens, reported, ignore=ignore)
    if not ref2tok:
        return TokenRebuild(
            refused="no crystal token aligns to the reported sequence")

    caps = {int(k): str(v).strip().upper() for k, v in (reported_caps or {}).items()}
    missing = [i for i in range(len(reported))
               if i not in ref2tok and i not in caps]
    unknown = sorted({reported[i] for i in missing if reported[i] not in ONE_TO_THREE})
    if unknown:
        # The old code silently dropped the rebuild here (a dict lookup returned
        # None and `all()` was False), which is exactly the failure mode this
        # module exists to stop.  Refuse loudly instead.
        return TokenRebuild(refused=(
            f"{len(missing)} unresolved residue(s) include {','.join(unknown)}, "
            f"which have no known chemical structure, so the full-length "
            f"molecule cannot be built"))
    # A generated cysteine silently redefines the RING SYSTEM, which is a
    # different failure from a generated residue that merely extends the chain.
    # Cross-links are detected from coordinates, so a Cys the crystal never
    # resolved contributes no bond and reaches the assembler as a FREE THIOL.
    # 1SMF is the measured case: a 6-cysteine knottin resolved as 9 residues
    # holding 2 of them and one disulfide, whose full-length rebuild ships 1
    # disulfide and 4 free thiols. It is also MULTICYCLIC at full length, so the
    # `p2smi_feasible` verdict taken on the crystal (exactly one non-staple
    # bond) no longer describes the molecule being built, and the rebuild would
    # carry it past an exclusion it should have hit. Refusing keeps the entry a
    # known, recorded truncation instead of trading it for an invented molecule.
    gen_cys = [i + 1 for i in missing if reported[i] == "C"]
    if gen_cys:
        return TokenRebuild(refused=(
            f"{len(gen_cys)} unresolved cysteine(s) at reported position(s) "
            f"{gen_cys} would be generated as free thiols; the crystal resolves "
            f"no coordinates for them, so which disulfides they form, and "
            f"whether the full-length molecule is still singly cyclic, cannot "
            f"be determined"))
    if terminal_anchor and missing:
        return TokenRebuild(refused=(
            f"the ring closure is anchored at a terminus and {len(missing)} "
            f"terminal/internal residue(s) would be generated, which moves the "
            f"anchor onto a residue the crystal never resolved"))

    tokens = []
    for i in range(len(reported)):
        if i in ref2tok:
            tokens.append(str(crystal_tokens[ref2tok[i]]).strip())
        elif i in caps:
            tokens.append(caps[i])
        else:
            tokens.append(ONE_TO_THREE[reported[i]])

    tok2ref = {t: r for r, t in ref2tok.items()}
    new_seq_pos: dict = {}
    for sid, pos in (seq_pos or {}).items():
        ref = tok2ref.get(int(pos) - 1)
        if ref is not None:
            new_seq_pos[sid] = ref + 1
    lost = [sid for sid in required_positions if sid not in new_seq_pos]
    if lost:
        return TokenRebuild(refused=(
            f"ring-bond position(s) {lost} do not survive the crystal->reported "
            f"remap, so the cross-links cannot be placed in full-length "
            f"numbering"))

    return TokenRebuild(tokens=tokens, seq_pos=new_seq_pos,
                        n_generated=len(missing))


#: Re-exported so callers have one place to ask "is this a cap?".
CAP_RESIDUES = pcs.CAP_RESIDUES
is_cap_residue = pcs.is_cap_residue
#: Which terminus each cap belongs to. Same split peptide_caps applies to the
#: coordinate path (ACE/FOR acylate the N-terminus, NH2/NME amidate the C).
NTERM_CAPS = frozenset({"ACE", "FOR"})
CTERM_CAPS = frozenset({"NH2", "NME"})


def align_derived_to_reported(derived_seq: str, reported_seq: str,
                              cap_positions=()) -> dict[int, int]:
    """{reported index -> derived index}, caps excluded from the alignment.

    A cap occupies an 'X' in this pipeline's sequences, and 'X' wildcard-matches
    any residue, so leaving a cap in place lets it absorb a real reported
    residue and hide a truncation. `cap_positions` are 0-based indices into
    `derived_seq` to drop before aligning; the returned indices still address
    `derived_seq` as given.
    """
    derived = pcs.normalise_sequence(derived_seq)
    reported = pcs.normalise_sequence(reported_seq)
    if not derived or not reported:
        return {}
    caps = set(cap_positions)
    idx = [i for i in range(len(derived)) if i not in caps]
    return _align_positions([derived[i] for i in idx], idx, reported)


def cap_positions_of(modifications) -> set[int]:
    """0-based positions of the terminal caps in a modifications list."""
    return {int(m["position"]) - 1 for m in (modifications or [])
            if is_cap_residue(str(m.get("ccd", "")))}


def reported_positions_missing(derived_seq: str, reported_seq: str,
                               cap_positions=()) -> list[int]:
    """0-based reported indices with no counterpart in the derived sequence.

    The sequence-level twin of `plan_completion`'s `missing`, so a self-folding
    track can apply the SAME criterion the scoring path applies instead of a
    weaker length comparison. Length alone cannot see an equal-length divergence
    (a substitution, or a cap counted as if it were a reported residue), and
    those are exactly the cases where the two tracks silently disagree about
    which molecule an entry describes.
    """
    reported = pcs.normalise_sequence(reported_seq)
    if not reported:
        return []
    if not pcs.normalise_sequence(derived_seq):
        return list(range(len(reported)))
    r2d = align_derived_to_reported(derived_seq, reported_seq, cap_positions)
    return [i for i in range(len(reported)) if i not in r2d]


def reported_coverage_gap(derived_seq: str, reported_seq: str,
                          cap_positions=(), rotatable: bool = False) -> int:
    """How many reported residues the derived molecule fails to cover.

    `rotatable` is for HEAD-TO-TAIL macrocycles only. A closed ring has no
    canonical first residue, so the deposit and the reference can describe the
    same molecule starting at different points: 1BM2 is the recorded case, the
    workbook reading `YVNVPK` against a deposit that begins mid-ring. Every
    rotation is the same chemistry, so the best one is the honest measure, and
    applying the linear criterion to a macrocycle invents a difference.

    It must NOT be set for side-chain-bridged cyclics (SS/SCSC/SCNT/SCCT):
    those are linear chains carrying a bridge, and rotating one would compare
    against a molecule that does not exist.
    """
    reported = pcs.normalise_sequence(reported_seq)
    if not reported:
        return 0
    if not rotatable:
        return len(reported_positions_missing(derived_seq, reported_seq,
                                              cap_positions))
    best = len(reported)
    for k in range(len(reported)):
        rot = reported[k:] + reported[:k]
        best = min(best, len(reported_positions_missing(derived_seq, rot,
                                                        cap_positions)))
        if best == 0:
            break
    return best


def plan_completion(chain_residues, reported_seq: str, *,
                    is_cyclic: bool = False) -> CompletionPlan:
    """Decide what to do with one entry, without building anything.

    `chain_residues` are the modelled residues of the peptide chain, in order
    (gemmi residues).  `reported_seq` is the source database's peptide sequence,
    the molecule the affinity value actually describes.
    """
    ref2chain, reported = align_reported_to_chain(chain_residues, reported_seq)
    if not reported:
        return CompletionPlan(TOO_MUCH_MISSING, "no reported peptide sequence")
    missing = [i for i in range(len(reported)) if i not in ref2chain]

    generated = sum(_HEAVY.get(reported[i], _HEAVY_AVG) for i in missing)
    total = sum(_HEAVY.get(c, _HEAVY_AVG) for c in reported) + 1
    frac = generated / total

    base = dict(ref2chain=ref2chain, missing=missing,
                generated_fraction=round(frac, 4), reported_seq=reported)

    if not missing:
        return CompletionPlan(COMPLETE, "", tokens=_tokens(chain_residues, ref2chain,
                                                           reported, missing), **base)
    # Cyclic first: its ring closure cannot be inferred from the sequence, so the
    # entry is not attemptable regardless of how little is missing. Reported under
    # its own status so this stays visible as deferred work.
    if is_cyclic:
        return CompletionPlan(CYCLIC_COMPLETION_DEFERRED,
                              f"cyclic peptide missing {len(missing)} residue(s); "
                              f"macrocycle completion is deferred", **base)
    if any(reported[i] not in ONE_TO_THREE for i in missing):
        n = sum(1 for i in missing if reported[i] not in ONE_TO_THREE)
        return CompletionPlan(UNIDENTIFIED_RESIDUE,
                              f"{n} missing residue(s) have no known chemical "
                              f"structure (reported as 'X')", **base)
    if len(missing) > MAX_MISSING_RESIDUES:
        return CompletionPlan(TOO_MUCH_MISSING,
                              f"{len(missing)} residues missing "
                              f"(> {MAX_MISSING_RESIDUES})", **base)
    if frac > MAX_GENERATED_FRACTION:
        return CompletionPlan(TOO_MUCH_MISSING,
                              f"{frac:.0%} of the completed molecule would be "
                              f"generated (> {MAX_GENERATED_FRACTION:.0%})", **base)
    return CompletionPlan(COMPLETED, "",
                          tokens=_tokens(chain_residues, ref2chain, reported, missing),
                          **base)


def _tokens(chain_residues, ref2chain, reported, missing) -> list[str]:
    """Full-length token list: the crystal's own CCD code where resolved, the
    standard three-letter code where the residue must be generated."""
    tokens = []
    for i, c in enumerate(reported):
        if i in ref2chain:
            tokens.append(chain_residues[ref2chain[i]].name.strip())
        else:
            tokens.append(ONE_TO_THREE[c])
    return tokens


def complete_peptide_mol(chain_residues, plan: CompletionPlan, build_mol,
                         ring_bonds=()) -> CompletionResult:
    """Build the full-length molecule with the resolved atoms pinned.

    Bond geometry is judged against this module's own COMPLETION_BOND_* window,
    NOT the drivers' 0.7-2.2 A parse-sanity window; the function used to accept
    bond_min/bond_max parameters and silently ignore them, which invited callers
    to believe they were setting the threshold.

    `build_mol` is injected (affinity_experimental_driver.build_mol) to keep this
    module free of the boltz/torch import chain: the Stage-1 CSV builder needs
    `plan_completion` only and must not pay for that.

    Every resolved atom is held at its exact deposited coordinate: RDKit's
    coordMap keeps them there during embedding, and they are written back
    verbatim afterwards so no numerical drift survives.  Only the missing
    residues receive generated positions.
    """
    if plan.status not in (COMPLETE, COMPLETED):
        return CompletionResult(plan.status, plan.reason)

    try:
        mol, atom_map = build_mol(plan.tokens, list(ring_bonds))
    except Exception as exc:                                       # noqa: BLE001
        return CompletionResult(COMPLETION_FAILED,
                                f"could not assemble the full-length peptide: "
                                f"{type(exc).__name__}: {exc}")

    coord_map: dict[int, Point3D] = {}
    unmatched = 0
    for ref_i, chain_i in plan.ref2chain.items():
        names = atom_map.get(ref_i + 1, {})
        for atom in chain_residues[chain_i]:
            idx = names.get(atom.name.strip())
            if idx is None:
                # A deposited atom whose PDB name the assembler does not produce
                # (build_mol names atoms by graph traversal, which does not
                # reproduce PDB nomenclature for TRP NE1/CE3/CZ3/CH2, HIS ring
                # nitrogens, GLN OE1/NE2, ILE CD1, PTR phosphate ...). Such an
                # atom was MEASURED but would be handed a generated position.
                unmatched += 1
                continue
            if idx not in coord_map:
                coord_map[idx] = Point3D(atom.pos.x, atom.pos.y, atom.pos.z)
    if not coord_map:
        return CompletionResult(COMPLETION_FAILED,
                                "no deposited atom could be mapped onto the "
                                "assembled molecule")
    deposited = sum(len(chain_residues[i]) for i in plan.ref2chain.values())
    if unmatched > MAX_UNMATCHED_FRACTION * max(deposited, 1):
        return CompletionResult(
            COMPLETION_FAILED,
            f"{unmatched} of {deposited} deposited atoms could not be matched to "
            f"the assembled molecule by name, so they would be regenerated "
            f"despite having been measured",
            n_pinned=len(coord_map))

    # Realised generated fraction, checked BEFORE embedding. It needs only the
    # atom count and the pin count, both known here, while EmbedMolecule is the
    # most expensive and highest-failure step in the function. Checking after it
    # meant 6 over-threshold entries were reported as COMPLETION_FAILED ("no
    # conformer satisfies the deposited atom positions") when the honest reason
    # is that too much of the molecule would have been generated either way.
    n_generated_pre = mol.GetNumAtoms() - len(coord_map)
    realised_pre = n_generated_pre / mol.GetNumAtoms()
    if realised_pre > MAX_GENERATED_FRACTION:
        return CompletionResult(
            TOO_MUCH_MISSING,
            f"{realised_pre:.0%} of the completed molecule would be generated once "
            f"partially resolved residues are counted (> {MAX_GENERATED_FRACTION:.0%}); "
            f"the pre-build projection was {plan.generated_fraction:.0%}",
            n_pinned=len(coord_map), n_generated=n_generated_pre,
            generated_fraction=round(realised_pre, 4))

    try:
        mol_h = AllChem.AddHs(Chem.Mol(mol))
        conf_id = AllChem.EmbedMolecule(mol_h, coordMap=coord_map,
                                        randomSeed=0xBEEF, useRandomCoords=True,
                                        maxAttempts=200)
        if conf_id < 0:
            return CompletionResult(
                COMPLETION_FAILED,
                "no conformer satisfies the deposited atom positions",
                n_pinned=len(coord_map))
        built = AllChem.RemoveHs(mol_h, sanitize=False)
        conf = built.GetConformer()
    except Exception as exc:                                       # noqa: BLE001
        return CompletionResult(COMPLETION_FAILED,
                                f"embedding failed: {type(exc).__name__}: {exc}",
                                n_pinned=len(coord_map))

    # The pinned atoms must be EXACTLY the deposited coordinates, not merely
    # close to them, so write them back rather than trusting the restraint.
    for idx, pos in coord_map.items():
        conf.SetAtomPosition(idx, pos)

    pinned = set(coord_map)
    worst, worst_dev, n_junction, bad = 0.0, -1.0, 0, []
    for bond in built.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        d = (conf.GetAtomPosition(i) - conf.GetAtomPosition(j)).Length()
        if (i in pinned) != (j in pinned):
            n_junction += 1
        # A disulfide at 2.03 A is a perfectly good bond, so report the worst
        # bond by distance from the window rather than from an assumed 1.4 A.
        has_s = "S" in (built.GetAtomWithIdx(i).GetSymbol(),
                        built.GetAtomWithIdx(j).GetSymbol())
        hi = COMPLETION_BOND_MAX_SULFUR if has_s else COMPLETION_BOND_MAX
        dev = max(COMPLETION_BOND_MIN - d, d - hi, 0.0)
        if dev > worst_dev:
            worst, worst_dev = d, dev
        if not (COMPLETION_BOND_MIN <= d <= hi):
            bad.append((i, j, d))
    n_generated = built.GetNumAtoms() - len(pinned)
    # No second realised-fraction check here: AddHs/RemoveHs preserves the
    # heavy-atom count and `pinned` is `coord_map`, so this value is identical to
    # the pre-embed one already tested above. A duplicate test was verifiably
    # dead code (0 hits over all 1,692 entries) and only invited the reader to
    # think two different things were being checked.
    if bad:
        i, j, d = max(bad, key=lambda x: abs(x[2] - 1.4))
        return CompletionResult(
            FAILED_CHEMISTRY,
            f"{len(bad)} bond(s) outside {COMPLETION_BOND_MIN}-{COMPLETION_BOND_MAX} A "
            f"after completion "
            f"(worst {d:.2f} A between atoms {i}-{j}); the deposited anchors do "
            f"not leave room for a physically sensible completion",
            n_pinned=len(pinned), n_generated=n_generated,
            generated_fraction=round(n_generated / built.GetNumAtoms(), 4),
            worst_bond=round(d, 3), n_junction_bonds=n_junction)

    return CompletionResult(
        COMPLETED if plan.missing else COMPLETE, "", mol=built,
        n_pinned=len(pinned), n_generated=n_generated,
        generated_fraction=round(n_generated / built.GetNumAtoms(), 4),
        worst_bond=round(worst, 3), n_junction_bonds=n_junction,
        atom_map=atom_map)


def full_length_sequence(plan: CompletionPlan) -> str:
    """One-letter full-length sequence for consumers that self-fold.

    The PPIKB Stage-1 track predicts its own structure, so it has no coordinates
    to pin; it only needs to be told the complete molecule to fold.
    """
    return plan.reported_seq


# ── injected-coordinate verification ─────────────────────────────────────────
#: How far an injected backbone atom may sit from its deposited position. The
#: transfer is a copy, so a correct match is exact; anything above float noise
#: means the graph match paired the wrong atoms.
BACKBONE_TOLERANCE = 0.05
BACKBONE_NAMES = ("N", "CA", "C", "O")


class AnchorSwap(Exception):
    """The graph match paired chemically similar atoms in swapped positions.

    `_match_atoms` compares elements and connectivity only (`_generic`, bond-
    agnostic, `useChirality=False`). Once a terminal residue's OXT is absent, its
    carboxyl C (bonded to CA and one O) becomes graph-isomorphic to its CB,
    bonded to CA and OG. The match can then swap the whole branch (C<->CB and
    O<->OG together), which leaves every internal bond length correct and so
    slips past any bond-window check. It only shows up against an external
    reference: a terminal cap bonded to the mis-placed anchor came out at
    2.46-4.08 A in 8 PPIKB ligands.

    A bond-length window cannot catch this class in general. The deposited
    structure can: the injected coordinates are copies, so every backbone atom
    must land exactly on its deposited counterpart.
    """


def assert_injection_matches_deposited(mol, atom_map: dict, token_to_residue: dict,
                                       tokens: list | None = None,
                                       tolerance: float = BACKBONE_TOLERANCE) -> int:
    """Verify injected backbone coordinates against the deposited structure.

    `token_to_residue` maps 1-based token position -> the deposited residue it
    was built from. An explicit mapping rather than a positional list because
    the two are NOT 1:1 on every path: the CPSet drivers build tokens from
    SEQRES-derived `canonical_seq`, which can be longer than the modelled chain,
    so token N is not necessarily modelled residue N. Positions absent from the
    mapping are skipped.

    Only N/CA/C/O are checked. That is deliberate: those four names are
    unambiguous and the assembler's graph-derived naming is reliable for them,
    whereas side-chain naming does not reproduce PDB nomenclature everywhere
    (TRP NE1/CE3/CZ3/CH2, HIS ring nitrogens, ...) and would false-positive.
    Checking the backbone is sufficient: every swap of this class involves a
    backbone atom being mistaken for a side-chain one.

    Returns the number of atoms checked; raises AnchorSwap on any mismatch.
    """
    if mol.GetNumConformers() == 0:
        raise ValueError("assert_injection_matches_deposited needs a conformer")
    conf = mol.GetConformer()
    checked = 0
    for pos, names in sorted(atom_map.items()):
        residue = token_to_residue.get(pos)
        if residue is None:
            continue
        # Register guard. `atom_map` is indexed against the token list, which on
        # the PPIKB assembled path comes from `_tokens_from_cif` (the RAW cif,
        # filtered by `_token_has_backbone`), while `token_to_residue` is indexed
        # against the CLEANED cif: different filters over different files. They
        # diverge because `parse_atom_site` keeps co-crystallised SO4/NAG/GOL/IOD
        # sharing the peptide's auth chain and `_token_has_backbone` keeps unknown
        # codes, while `clean_structure` drops them. Comparing coordinates across a
        # shifted register would be meaningless, so a position whose token and
        # residue disagree is skipped rather than judged.
        #
        # STALE FIGURE (noted 2026-08-05): the "206 of 1,535 entries" that used to
        # be quoted here was measured against the PRE-2026-08-05 `_token_has_backbone`,
        # which tested for an ALPHA backbone and so silently dropped every
        # beta/omega-amino acid. That predicate now keeps 7 more token codes on the
        # CPSet inventory alone (011, ABU, ACA, B3A, BAL, DAV, VLT; 105 -> 112 of 116
        # distinct tokens, nothing newly dropped), so the raw-token side of this
        # comparison is strictly longer than it was and the divergence count can only
        # have moved. It has NOT been re-measured at PPIKB scale; that needs the full
        # 1,692-entry sweep, which is part of the pending `--overwrite` regeneration.
        # Do not quote 206 until then; the guard's logic is unaffected either way.
        if tokens is not None:
            if pos > len(tokens) or tokens[pos - 1].strip().upper() != residue.name.strip().upper():
                continue
        deposited = {a.name.strip(): a for a in residue}
        # Only judge a residue when BOTH sides name a complete backbone. The
        # assembler names atoms by graph traversal, which for some non-standard
        # residues does not mean what PDB nomenclature means: ASJ comes out as
        # {N, C, CB, CG, O, C1, O1, O2} with no CA at all, and its 'C' is a
        # carboxyl carbon bonded to two oxygens rather than the backbone amide
        # carbonyl. Comparing those by name reports a swap that is really a
        # naming mismatch (6 of 35 flags were ASJ). A residue the assembler
        # cannot name conventionally is skipped, not guessed at.
        if not all(n in names and n in deposited for n in BACKBONE_NAMES):
            continue
        for name in BACKBONE_NAMES:
            idx = names.get(name)
            src = deposited.get(name)
            if idx is None or src is None:
                continue
            p = conf.GetAtomPosition(idx)
            d = ((p.x - src.pos.x) ** 2 + (p.y - src.pos.y) ** 2
                 + (p.z - src.pos.z) ** 2) ** 0.5
            if d > tolerance:
                raise AnchorSwap(
                    f"residue {pos} ({residue.name}) atom {name!r} was injected "
                    f"{d:.2f} A from its deposited position; the graph match "
                    f"paired it with the wrong atom")
            checked += 1
    return checked


#: Heavy-atom distance beyond which the peptide and its receptor are not in
#: contact at all. A binding complex has atoms well inside this; 5 A is generous
#: (a hydrogen bond is ~2.8-3.2 A, a vdW contact ~3.5-4 A).
MAX_CONTACT_DISTANCE = 5.0
#: A single peptide-receptor pair at bond length is a COVALENT INHIBITOR, not a
#: clash: this dataset is full of them (aldehyde, chloromethane and other
#: warheads that bond the catalytic Ser/Cys). A naive "min distance < 1.5 A =
#: clash" rule flagged 11 entries and every one was a genuine covalent complex.
#: What distinguishes them is the COUNT: a covalent link is one close pair with
#: ordinary contacts above it (measured: exactly 1-2 pairs < 2.0 A, 3-5 < 2.5 A),
#: whereas interpenetrating chains put many pairs inside bonding distance.
COVALENT_BOND_MAX = 2.0
#: More than this many pairs inside COVALENT_BOND_MAX means the chains overlap
#: rather than being linked at one point.
MAX_COVALENT_PAIRS = 2


class ReceptorMismatch(Exception):
    """The peptide and its selected receptor are not a physically coherent complex.

    `select_receptor_chains` has two silent fallbacks: when no chain is larger
    than the peptide it returns the largest other chain, and when no candidate
    has a Ca within 8 A it returns the largest candidate anyway. Either can hand
    the affinity head a "complex" whose two halves never touch, a number with no
    physical meaning, scored as a clean OK. The CPSet driver is looser still and
    takes every other Ca-bearing chain with no contact filter at all.
    """


def assert_peptide_receptor_contact(structure, pep_id: str, receptor_ids,
                                    max_contact: float = MAX_CONTACT_DISTANCE) -> tuple:
    """Verify the peptide actually binds its receptor.

    Returns (min_heavy_atom_distance, n_pairs_within_COVALENT_BOND_MAX). A count
    of 1-2 is a covalent inhibitor and is reported, not excluded.

    Uses HEAVY ATOMS, not Ca: two chains can have Ca atoms 8 A apart while their
    side chains interdigitate, and conversely a Ca-based filter can pass a pair
    whose closest real approach is far. Raises ReceptorMismatch when the two are
    out of contact entirely, or when they interpenetrate.
    """
    import numpy as np

    def heavy(names):
        pts = []
        for chain in structure[0]:
            if chain.name not in names:
                continue
            for res in chain:
                for atom in res:
                    pts.append([atom.pos.x, atom.pos.y, atom.pos.z])
        return np.asarray(pts) if pts else np.zeros((0, 3))

    pep = heavy({pep_id})
    rec = heavy(set(receptor_ids))
    if len(pep) == 0 or len(rec) == 0:
        raise ReceptorMismatch(
            f"cannot check contact: peptide chain {pep_id!r} has {len(pep)} atoms, "
            f"receptor {list(receptor_ids)} has {len(rec)}")
    # chunked so a large receptor does not materialise a huge pairwise matrix
    best, n_close = float("inf"), 0
    for i in range(0, len(rec), 2000):
        block = rec[i:i + 2000]
        d = np.linalg.norm(block[:, None, :] - pep[None, :, :], axis=2)
        best = min(best, float(d.min()))
        n_close += int((d < COVALENT_BOND_MAX).sum())
    if best > max_contact:
        raise ReceptorMismatch(
            f"peptide chain {pep_id} and receptor {list(receptor_ids)} never come "
            f"closer than {best:.1f} A (> {max_contact} A): they are not a bound "
            f"complex, so an affinity for them is meaningless")
    if n_close > MAX_COVALENT_PAIRS:
        raise ReceptorMismatch(
            f"peptide chain {pep_id} and receptor {list(receptor_ids)} have "
            f"{n_close} atom pairs within {COVALENT_BOND_MAX} A (min {best:.2f} A) "
            f"so the chains interpenetrate rather than being covalently linked at "
            f"one point")
    return best, n_close


#: Heavy-atom separation below which a GENERATED atom and a receptor atom are
#: simply occupying the same space. Deliberately below the covalent-inhibitor
#: allowance used above: a generated residue is one the crystal never resolved,
#: so it cannot be the warhead of a covalent complex and has no legitimate
#: reason to sit at bonding distance from the protein. The shortest real
#: non-bonded heavy-atom contact in this chemistry is a strong hydrogen bond at
#: ~2.6 A, so 2.2 A leaves margin for a tight but genuine contact while still
#: catching interpenetration.
GENERATED_CLASH_DISTANCE = 2.2
#: How close an atom must be to a deposited position to count as "measured".
#: complete_peptide_mol writes pinned atoms back verbatim, so a match is exact;
#: this is a float-noise tolerance, not a search radius.
DEPOSITED_MATCH_TOLERANCE = 0.05


class ReceptorClash(Exception):
    """A generated residue was placed inside the receptor.

    Completion pins the resolved atoms and lets ETKDG place the rest. Nothing
    told it the receptor exists (`EmbedMolecule` sees the peptide alone), so a
    completed tail can be threaded straight through the protein and still pass
    every gate the module has: the bond window only looks at the ligand's own
    internal geometry, and the realised-fraction gate only counts atoms. This is
    the check that makes a completed pose physically falsifiable.
    """


def generated_atom_indices(mol, chain_residues,
                           tol: float = DEPOSITED_MATCH_TOLERANCE) -> list[int]:
    """Ligand atom indices that do NOT sit on a deposited coordinate.

    Identified by POSITION rather than by index, deliberately. Cap attachment
    appends atoms and then re-canonicalises the molecule, so any index recorded
    during completion is stale by the time the ligand is scored. A coordinate is
    stable under both operations.

    Atoms taken from the crystal, including cap atoms, which carry deposited
    coordinates, match and are excluded. What remains is exactly what ETKDG
    invented.
    """
    import numpy as np
    if mol.GetNumConformers() == 0:
        raise ValueError("generated_atom_indices needs a mol with a conformer")
    dep = np.asarray([[a.pos.x, a.pos.y, a.pos.z]
                      for res in chain_residues for a in res])
    conf = mol.GetConformer()
    pts = np.asarray([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                       conf.GetAtomPosition(i).z]
                      for i in range(mol.GetNumAtoms())])
    if len(dep) == 0 or len(pts) == 0:
        return list(range(mol.GetNumAtoms()))
    d = np.linalg.norm(pts[:, None, :] - dep[None, :, :], axis=2)
    return [int(i) for i in np.where(d.min(axis=1) > tol)[0]]


def assert_generated_clear_of_receptor(mol, chain_residues, structure,
                                       receptor_ids,
                                       min_sep: float = GENERATED_CLASH_DISTANCE):
    """Verify no generated residue overlaps the receptor.

    Returns (n_generated_atoms, closest_generated_to_receptor_distance). A mol
    with nothing generated (the `assembled` and `from_structure` paths) returns
    (0, inf) without touching the receptor, so this is safe to call everywhere.

    Raises ReceptorClash when any generated heavy atom is within `min_sep` of a
    receptor heavy atom.
    """
    import numpy as np
    gen = generated_atom_indices(mol, chain_residues)
    if not gen:
        return 0, float("inf")
    conf = mol.GetConformer()
    pts = np.asarray([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                       conf.GetAtomPosition(i).z] for i in gen])
    rec = np.asarray([[a.pos.x, a.pos.y, a.pos.z]
                      for chain in structure[0] if chain.name in set(receptor_ids)
                      for res in chain for a in res])
    if len(rec) == 0:
        return len(gen), float("inf")
    best, worst_pair = float("inf"), None
    for i in range(0, len(rec), 2000):
        block = rec[i:i + 2000]
        d = np.linalg.norm(block[:, None, :] - pts[None, :, :], axis=2)
        m = float(d.min())
        if m < best:
            best = m
            r, g = np.unravel_index(int(d.argmin()), d.shape)
            worst_pair = (gen[int(g)], i + int(r))
    if best < min_sep:
        n_bad = 0
        for i in range(0, len(rec), 2000):
            block = rec[i:i + 2000]
            d = np.linalg.norm(block[:, None, :] - pts[None, :, :], axis=2)
            n_bad += int((d < min_sep).sum())
        raise ReceptorClash(
            f"{n_bad} generated-atom/receptor pair(s) within {min_sep} A "
            f"(closest {best:.2f} A, ligand atom {worst_pair[0]}): the "
            f"completion placed {len(gen)} generated atom(s) inside the "
            f"receptor, which is not a physically possible pose")
    return len(gen), best


#: A deposited receptor below this identity to the protein the affinity was
#: measured against is a different molecule: a different construct, homolog or
#: domain. Same valley argument as the peptide bar.
MIN_RECEPTOR_IDENTITY = 0.80


class ReceptorIdentityMismatch(Exception):
    """Retained for callers that want to gate on receptor identity.

    NOT raised by `assert_receptor_identity` any more. Investigation showed the
    reference side is unreliable, not the receptor: of the 137 entries below 0.50
    identity, ~129 are cases where the workbook's `Protein_Sequence` holds the
    PEPTIDE's parent protein or the peptide itself rather than the binding
    partner (5MEO lists telomerase against an HLA receptor; 6AXK lists
    circumsporozoite protein against a Fab; 13 entries match the selected peptide
    chain itself). Only ~8 are plausible genuine wrong-chain picks, and 174 of
    the 177 that a 0.80 bar would reject are in real heavy-atom contact with the
    peptide. Excluding on this would discard good data because of a bad column.
    """


def assert_receptor_identity(receptor_seqs, reported_protein: str,
                             min_identity: float = MIN_RECEPTOR_IDENTITY) -> float:
    """Best identity of any scored receptor chain against the reported protein.

    RECORDS, never rejects; see ReceptorIdentityMismatch for why. A low value
    usually means the workbook's Protein_Sequence is the wrong reference, not
    that the receptor is wrong. Downstream analysis can stratify on the recorded
    value; the pipeline must not silently discard 177 entries over it.
    """
    reported = pcs.normalise_sequence(reported_protein)
    if not reported:
        return 0.0          # nothing to check against; caller records it
    best = 0.0
    for seq in receptor_seqs:
        if not seq:
            continue
        best = max(best, pcs.align_stats(seq, reported).identity)
    return best


class StereoMismatch(Exception):
    """The injected coordinates disagree with the molecule's assigned chirality.

    Chirality on the assembled path comes entirely from the residue registry
    (CCD code -> SMILES, so DAL really is D-alanine). Nothing ever checked it
    against the coordinates: `_assert_stereo_preserved` returns immediately when
    the mol has no conformer, and `build_mol` calls it on a freshly assembled
    mol whose conformer is only attached later by `inject_conformer`, so it is
    structurally dead on the assembled path, which is the majority path.

    Measured consequence: 1I8G reaches the affinity head with a Cbeta whose
    registry tag says R and whose deposited coordinates say S. It is a SOLUTION
    NMR entry whose model 1 has an inverted centre; the registry is right and the
    coordinates are wrong. Either way the input is internally inconsistent: the
    pose is one diastereomer while `ref_pos` (a consumed feature) is embedded for
    the other.
    """


def assert_stereo_matches_coordinates(mol) -> int:
    """Registry-assigned chirality must agree with the conformer. Returns n checked.

    Compares each atom's chiral tag against the tag re-derived from the attached
    3D coordinates. Unassigned centres are skipped rather than flagged: they are
    a separate (real) problem (`reference_conformer_mol`'s ETKDG then picks a
    configuration at random each run), but they are not a disagreement.
    """
    if mol.GetNumConformers() == 0:
        return 0
    probe = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(probe)
    checked = 0
    for atom in mol.GetAtoms():
        tag = atom.GetChiralTag()
        if tag == Chem.ChiralType.CHI_UNSPECIFIED:
            continue
        from_coords = probe.GetAtomWithIdx(atom.GetIdx()).GetChiralTag()
        if from_coords == Chem.ChiralType.CHI_UNSPECIFIED:
            continue
        checked += 1
        if tag != from_coords:
            nbrs = [n.GetSymbol() for n in atom.GetNeighbors()]
            raise StereoMismatch(
                f"atom {atom.GetIdx()} ({atom.GetSymbol()}, neighbours {nbrs}) is "
                f"assigned {tag.name} by the residue registry but the injected "
                f"coordinates give {from_coords.name}; the pose is the opposite "
                f"diastereomer at that centre")
    return checked


# ── self-folding tracks ──────────────────────────────────────────────────────

def complete_folded_sequence(derived_seq: str, reported_seq: str,
                             modifications: list[dict]) -> tuple[str, list[dict], str]:
    """Full-length sequence + remapped NCAA modifications for a self-folding track.

    The PPIKB Stage-1 track derives its peptide from the deposited structure, so
    it inherits the same truncation as the scoring path: 292 of 1,639 rows fold a
    peptide shorter than the one the affinity describes. The fix is only to fold
    the complete molecule; the two-tier EXCLUSION does NOT transfer here, because
    nothing is pinned to experimental coordinates. Every atom of a predicted pose
    is generated by design, so there is no "mostly generated rather than measured"
    tradeoff for a threshold to guard against.

    The derived sequence carries NCAA identities (as 'X' plus a {position, ccd}
    list) that the reported sequence lacks, so those are remapped onto the
    reported numbering via the alignment rather than discarded. A modification
    whose position does not align is dropped and reported, never silently moved.

    Returns (sequence, modifications, note).
    """
    derived = pcs.normalise_sequence(derived_seq)
    reported = pcs.normalise_sequence(reported_seq)
    if not reported:
        return derived_seq, modifications, "no reported sequence; kept derived"
    if not derived:
        return reported, [], "no derived sequence; folded the reported peptide"
    # "Already complete" must mean the derived molecule COVERS the reported
    # peptide, not merely that it is as long. A length test counts a terminal
    # cap as if it were a reported residue (a cap occupies an 'X'), so a capped
    # fragment could equal the reported length and skip completion entirely:
    # ACE+TIMMQR+NH2 reads as 8 against a reported 8 while covering only 6 of
    # them. Same blind spot the cyclic Stage-1 gate had; use the alignment, with
    # the caps held out of it so their 'X' cannot absorb a real residue.
    caps = cap_positions_of(modifications)
    r2d = align_derived_to_reported(derived, reported, caps)
    if len(r2d) == len(reported):
        # Complete, or the deposited construct is longer (an expression tag), so
        # leave it alone; lengthening is not this function's job.
        return derived_seq, modifications, ""
    d2r = {d: r for r, d in r2d.items()}

    # A cap is classified BEFORE the alignment is consulted, and is never
    # written onto a reported position. Boltz `modifications` SUBSTITUTE the
    # residue at their position (`affinity_stage1_driver`: raw[pos-1] = ccd), so
    # placing a cap on position 1 deleted the reported first residue, and
    # because a cap reads as 'X', the aligner frequently placed it INTERNALLY,
    # deleting an interior residue instead. Either way the "completed" peptide
    # came out one real residue short, which is the very defect completion
    # exists to remove. Caps are therefore added as EXTRA positions, mirroring
    # the coordinate path, where `peptide_caps.attach_caps_graph` appends cap
    # ATOMS rather than replacing a residue.
    remapped, dropped = [], 0
    nterm_caps, cterm_caps = [], []
    for mod in modifications or []:
        ccd = str(mod.get("ccd", "")).strip().upper()
        if is_cap_residue(ccd):
            (nterm_caps if ccd in NTERM_CAPS else cterm_caps).append(mod)
            continue
        old = int(mod["position"]) - 1          # stored 1-based
        if old in d2r:
            remapped.append({**mod, "position": d2r[old] + 1})
        else:
            dropped += 1

    # 'X' is this pipeline's established placeholder for "a residue whose
    # identity lives in modifications_json", so a cap occupies its own X.
    offset = len(nterm_caps)
    seq = ("X" * offset) + reported + ("X" * len(cterm_caps))
    out = [{**m, "position": m["position"] + offset} for m in remapped]
    for i, mod in enumerate(nterm_caps):
        out.append({**mod, "position": i + 1})
    for i, mod in enumerate(cterm_caps):
        out.append({**mod, "position": offset + len(reported) + i + 1})
    out.sort(key=lambda m: m["position"])

    note = (f"folded the full reported peptide ({len(reported)} residues) instead of "
            f"the {len(derived)}-residue deposited fragment")
    n_caps = len(nterm_caps) + len(cterm_caps)
    if n_caps:
        note += (f"; {n_caps} terminal cap(s) added as extra position(s) so the "
                 f"folded molecule is the capped peptide, not a substitution")
    if dropped:
        note += f"; {dropped} NCAA modification(s) could not be remapped and were dropped"
    return seq, out, note
