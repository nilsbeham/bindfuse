"""Shared peptide-chain selection by reported-sequence identity.

Single source of truth for "which chain in this deposited structure is the
peptide the affinity value was measured for?".  Every consumer of the
skip-structure scoring path must go through here — previously the answer was
computed independently in `detect_cyclization.identify_peptide_chain`
(shortest chain >= 4 residues), `affinity_experimental_driver.identify_chains`
(Ca count closest to the reported length) and the PPIKB path of
`Boltz2_predictor.py`, none of which ever compared against the reported
sequence.  The audit in ~/Desktop/ppikb_chain_selection_audit/ showed that
picking by length alone scores the wrong molecule for 157/1323 PPIKB entries,
all of them reported as a clean status=OK.

The property this module defends is *correspondence*, not completeness: the
coordinates handed to the affinity head must genuinely be the sequence claimed
for them.  A peptide the crystal only partially resolves is fine and is scored;
a complete-looking chain that is a different molecule is not.  Identity and
coverage are therefore reported separately and gate independently (see
`classify`).

Scoring reuses the metric validated in the audit: Biopython local alignment,
identity normalised by the SHORTER sequence (so a truncated-but-correct chain
still scores ~1.0), with `X` as a wildcard for NCAAs/UNK.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from Bio.Align import PairwiseAligner, substitution_matrices

# ── match statuses ────────────────────────────────────────────────────────────
# Returned in ChainSelection.match_status.  The pipeline-level status mapping
# lives in `pipeline_status()` at the bottom of this module.
MATCH_CONFIDENT = "MATCH_CONFIDENT"
MATCH_AMBIGUOUS = "AMBIGUOUS_CHAIN"          # two genuinely different chains fit
MULTI_CHAIN = "MULTI_CHAIN_PEPTIDE"          # reported ligand spans >1 chain
LOW_CONFIDENCE = "LOW_CONFIDENCE_MATCH"      # best fit is below the confident bar
NO_MATCH = "NO_PEPTIDE_MATCH"                # nothing in the structure fits
REFERENCE_UNINFORMATIVE = "REFERENCE_UNINFORMATIVE"   # reported seq is ~all X
NO_REFERENCE = "UNVERIFIED_NO_REFERENCE"     # no reported sequence exists at all

# ── thresholds ────────────────────────────────────────────────────────────────
# IDENTITY_CONFIDENT sits in the empirical valley of the PPIKB identity
# distribution: per-0.05 bin counts around it are 19 (0.70-0.75), 3 (0.75-0.80),
# 25 (0.80-0.85) — i.e. the 0.75-0.80 bin is the global minimum between the
# "same peptide, point differences" mode (>=0.80, 1245 entries) and the
# "different molecule" mode.  It is not a round number chosen for looks.
IDENTITY_CONFIDENT = 0.80
# Below this the best candidate is not plausibly the reported peptide at all.
# The 0.35-0.60 band (20 entries) is dominated on inspection by genuinely
# different molecules, so 0.35 is a deliberately permissive floor: everything
# under it is unambiguous non-match.
IDENTITY_NO_MATCH = 0.35
# A second, genuinely different chain scoring this close to the winner means
# sequence identity alone cannot say which one the affinity belongs to.
AMBIGUITY_MARGIN = 0.10
# Two candidate sequences at or above this identity to each other are treated as
# the same molecule (crystallographic copies, or copies differing only in which
# terminal residues the map resolved) rather than as competing candidates.
SAME_MOLECULE_IDENTITY = 0.90
# Candidates that align to the same region of the reported peptide AND score
# within this of each other are copies of one molecule, not competitors. Cheap
# gaps mean two copies resolving different windows both score ~1.00, so without
# this every multi-copy crystal would look ambiguous.
COPY_IDENTITY_TOLERANCE = 0.02
# Identity is normalised by the shorter sequence, so a 3-mer reference matches
# perfectly anywhere inside a longer chain. Requiring the match to also cover
# most of the CHAIN closes that hole: a real peptide chain is mostly peptide,
# whereas a 3-mer landing inside an 18-residue chain covers 17% of it.
MIN_CHAIN_COVERAGE = 0.5
# `X` matches anything, so a reference that is mostly X can score 1.0 against an
# arbitrary chain.  A confident call needs at least this many aligned positions
# where NEITHER side is X.  25 PPIKB references are >50% X and 6 are entirely X.
MIN_INFORMATIVE_MATCHES = 3

ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"

_SUB = substitution_matrices.Array(ALPHABET, dims=2)
for _a in ALPHABET:
    for _b in ALPHABET:
        _SUB[_a, _b] = 1.0 if (_a == _b or _a == "X" or _b == "X") else -1.0

_ALIGNER = PairwiseAligner()
_ALIGNER.mode = "local"
_ALIGNER.substitution_matrix = _SUB
# Gaps are deliberately cheap. Crystals routinely leave interior residues
# unmodelled, and with the audit's original -2/-0.5 penalties local alignment
# preferred to TRUNCATE at the gap rather than cross it — so a chain that models
# the right peptide minus one interior residue scored 0.71 instead of 1.00 and
# would be thrown out as a mismatch. Measured on the real cases: 1FKN
# (EVNLAAEF -> EVNXAEF), 1F8A and 1A37 all go 0.71 -> 1.00 here, while genuinely
# different molecules stay at 0.25-0.50, well under IDENTITY_CONFIDENT.
# Penalising a partially resolved crystal is exactly the failure this module
# exists to avoid: correspondence is the property under test, not completeness.
_ALIGNER.open_gap_score = -0.5
_ALIGNER.extend_gap_score = -0.1


def normalise_sequence(seq: str) -> str:
    """Uppercase, drop non-letters, map anything outside the 20 + X to X.

    The spreadsheet writes D-amino acids in lowercase and NCAAs as free text;
    uppercasing merges the D-forms onto their L-parent (which is what the
    deposited chain's one-letter code gives too) and everything unrecognised
    becomes the X wildcard.
    """
    seq = re.sub(r"[^A-Za-z]", "", seq or "").upper()
    return "".join(c if c in ALPHABET else "X" for c in seq)


@dataclass
class AlignStats:
    identity: float          # matched columns / len(shorter) — truncation-tolerant
    aligned_len: int         # ungapped aligned columns
    informative: int         # matched columns where neither side is X
    ref_start: int = 0       # aligned span on the REPORTED sequence, 0-based
    ref_end: int = 0         # exclusive


def align_stats(chain_seq: str, reported_seq: str) -> AlignStats:
    """Local-alignment identity of `chain_seq` against `reported_seq`.

    Identity is normalised by the shorter of the two sequences, so a chain that
    models only part of the reported peptide but models it correctly still
    scores ~1.0.  That is deliberate: this metric answers "is this the right
    molecule?", and completeness is reported separately as coverage.

    `ref_start`/`ref_end` record WHERE on the reported peptide the chain aligns.
    Two crystal copies that resolve different windows of one peptide overlap
    there; the two chains of a two-chain ligand (insulin A + B) do not, and that
    distinction is what separates "pick the better copy" from "the reported
    ligand is not in any single chain".
    """
    a, b = normalise_sequence(chain_seq), normalise_sequence(reported_seq)
    if not a or not b:
        return AlignStats(0.0, 0, 0)
    # len() on a Bio.Align alignment counts every co-optimal path, which
    # overflows int64 for long repetitive sequences. Index directly.
    try:
        top = _ALIGNER.align(a, b)[0]
    except (IndexError, OverflowError, ValueError):
        return AlignStats(0.0, 0, 0)
    matched = aligned = informative = 0
    for ca, cb in zip(top[0], top[1]):
        if ca == "-" or cb == "-":
            continue
        aligned += 1
        if ca == cb or ca == "X" or cb == "X":
            matched += 1
            if ca != "X" and cb != "X":
                informative += 1
    if aligned == 0:
        return AlignStats(0.0, 0, 0)
    # aligned_blocks is (target_blocks, query_blocks); index 1 is `b`, the reference.
    ref_blocks = top.aligned[1]
    ref_start = int(ref_blocks[0][0]) if len(ref_blocks) else 0
    ref_end = int(ref_blocks[-1][1]) if len(ref_blocks) else 0
    return AlignStats(matched / min(len(a), len(b)), aligned, informative,
                      ref_start, ref_end)


@dataclass
class Candidate:
    """One distinct peptide-sized sequence, plus every chain carrying it."""
    seq: str
    chain_ids: list[str]
    identity: float
    aligned_len: int
    informative: int
    coverage: float          # aligned_len / len(reported) — completeness, NOT correctness
    chain_coverage: float = 0.0   # aligned_len / len(chain) — guards chance matches
    ref_start: int = 0
    ref_end: int = 0

    @property
    def chain_id(self) -> str:
        return self.chain_ids[0]

    @property
    def n_copies(self) -> int:
        return len(self.chain_ids)

    def overlaps(self, other: "Candidate") -> bool:
        """True when both align to overlapping regions of the reported peptide."""
        lo = max(self.ref_start, other.ref_start)
        hi = min(self.ref_end, other.ref_end)
        if hi <= lo:
            return False
        shorter = min(self.ref_end - self.ref_start, other.ref_end - other.ref_start)
        return shorter > 0 and (hi - lo) / shorter >= 0.5


@dataclass
class ChainSelection:
    match_status: str
    chain_id: str | None = None
    identity: float = 0.0
    coverage: float = 0.0
    margin: float = 0.0                      # winner identity - best different-molecule rival
    reason: str = ""
    best: Candidate | None = None
    runner_up: Candidate | None = None
    candidates: list[Candidate] = field(default_factory=list)
    n_copies: int = 0

    @property
    def usable(self) -> bool:
        """True when the coordinates may feed the primary affinity analysis."""
        return self.match_status == MATCH_CONFIDENT


def enumerate_candidates(chain_seqs: dict[str, str], reported_len: int,
                         *, min_len: int = 2) -> list[tuple[str, list[str]]]:
    """Group peptide-sized chains into distinct sequences.

    Chains longer than `max(2 * reported_len, reported_len + 15)` are receptor,
    not peptide.  The window exists to stop a short reported peptide matching by
    chance somewhere inside a 300-residue receptor — without it a 3-mer scores
    1.0 against almost any structure.  Identical sequences are crystallographic
    copies of one molecule and collapse to a single candidate; the chain ids are
    kept in file order so the representative pick is deterministic.
    """
    if reported_len <= 0:
        raise ValueError("reported_len must be positive to size the candidate window")
    window = max(reported_len * 2, reported_len + 15)
    groups: dict[str, list[str]] = {}
    for chain_id, seq in chain_seqs.items():
        norm = normalise_sequence(seq)
        if not (min_len <= len(norm) <= window):
            continue
        groups.setdefault(norm, []).append(chain_id)
    return list(groups.items())


def classify(best: Candidate | None, rival: Candidate | None,
             reported_seq: str) -> tuple[str, float, str]:
    """Decide the match status from the scored candidates.

    Identity and coverage gate independently and only identity gates here: a
    high-identity, low-coverage match (right peptide, partially resolved
    crystal) is CONFIDENT and usable, while a high-coverage, low-identity match
    (wrong molecule, fully resolved) is not.  Coverage rides along on the
    selection for downstream analysis to filter on if it wants to.

    `rival` is the best candidate that is NOT another copy of `best` (see
    `select_peptide_chain`).  A rival only threatens the pick if it too clears
    the confident bar — a candidate at 0.4 is not a credible alternative
    reading of the structure, so the margin to it is reported but does not gate.
    """
    if best is None:
        return NO_MATCH, 0.0, "no chain within the peptide-size window"

    margin = best.identity - rival.identity if rival is not None else best.identity

    n_informative_ref = sum(1 for c in normalise_sequence(reported_seq) if c != "X")
    if best.identity >= IDENTITY_CONFIDENT and best.informative < MIN_INFORMATIVE_MATCHES:
        # The alignment score is carried by wildcards and says nothing about which
        # molecule this is.  The threshold is absolute, not relative to the
        # reference's own X content: a reference that is entirely X has nothing to
        # verify against no matter how well it "scores", and scaling the
        # requirement down to zero for it would wave through exactly the entries
        # that most need flagging.
        return (REFERENCE_UNINFORMATIVE, margin,
                f"only {best.informative} aligned residues are non-X on both sides "
                f"(reported sequence has {n_informative_ref} non-X of "
                f"{len(normalise_sequence(reported_seq))}); the match cannot be verified")

    if best.identity < IDENTITY_NO_MATCH:
        return (NO_MATCH, margin,
                f"best candidate identity {best.identity:.2f} < {IDENTITY_NO_MATCH}")
    if best.identity < IDENTITY_CONFIDENT:
        return (LOW_CONFIDENCE, margin,
                f"best candidate identity {best.identity:.2f} < {IDENTITY_CONFIDENT}")
    if best.chain_coverage < MIN_CHAIN_COVERAGE:
        # The reported peptide matches only a small part of this chain, so the
        # chain is something larger that happens to contain the motif.
        return (LOW_CONFIDENCE, margin,
                f"the reported peptide covers only {best.chain_coverage:.0%} of chain "
                f"{best.chain_id} ({best.aligned_len} of {len(best.seq)} residues); "
                f"the chain is larger than the reported ligand")

    if rival is not None and rival.identity >= IDENTITY_CONFIDENT:
        if not best.overlaps(rival):
            # Both chains match the reported sequence but over different parts of
            # it: the reported "peptide" is a multi-chain ligand (insulin A + B is
            # the recurring case).  Scoring either chain alone scores a fraction of
            # the molecule the affinity was measured for.
            return (MULTI_CHAIN, margin,
                    f"reported peptide spans multiple chains: {best.chain_id} covers "
                    f"reported residues {best.ref_start + 1}-{best.ref_end}, "
                    f"{rival.chain_id} covers {rival.ref_start + 1}-{rival.ref_end}")
        if margin < AMBIGUITY_MARGIN:
            return (MATCH_AMBIGUOUS, margin,
                    f"chains {best.chain_id} ({best.identity:.2f}) and "
                    f"{rival.chain_id} ({rival.identity:.2f}) are different sequences "
                    f"that both match the reported peptide over the same region")
    return MATCH_CONFIDENT, margin, ""


def select_peptide_chain(chain_seqs: dict[str, str], reported_seq: str,
                         reported_len: int | None = None) -> ChainSelection:
    """Pick the chain that best matches `reported_seq`.

    `chain_seqs` maps auth chain id -> one-letter sequence over modelled
    amino-acid residues, in file order.  `reported_len` defaults to the length
    of the reported sequence and only sizes the candidate window; it never
    decides the pick.

    Returns a ChainSelection whose `match_status` is one of the module
    constants.  A caller must not treat anything other than MATCH_CONFIDENT as
    fit for the primary affinity-correlation analysis, but every status carries
    a chain id where one exists so the entry can still be scored and kept as
    weaker-signal data.
    """
    reported = normalise_sequence(reported_seq)
    if not reported:
        return ChainSelection(NO_REFERENCE,
                              reason="no reported peptide sequence to verify against")
    if not chain_seqs:
        return ChainSelection(NO_MATCH, reason="structure has no amino-acid chains")

    length = reported_len if reported_len and reported_len > 0 else len(reported)

    candidates: list[Candidate] = []
    for seq, chain_ids in enumerate_candidates(chain_seqs, length):
        st = align_stats(seq, reported)
        candidates.append(Candidate(seq=seq, chain_ids=chain_ids,
                                    identity=st.identity, aligned_len=st.aligned_len,
                                    informative=st.informative,
                                    coverage=st.aligned_len / len(reported),
                                    chain_coverage=st.aligned_len / len(seq),
                                    ref_start=st.ref_start, ref_end=st.ref_end))
    if not candidates:
        return ChainSelection(NO_MATCH,
                              reason=f"no chain of 2..{max(length * 2, length + 15)} "
                                     f"residues (reported length {length})")

    # Ties on identity are broken by coverage (more of the peptide modelled),
    # then by chain id, so the pick is reproducible run to run.
    candidates.sort(key=lambda c: (-c.identity, -c.coverage, c.chain_id))
    best = candidates[0]

    # A rival must be a genuinely different reading of the structure. A candidate
    # is another COPY of `best` — not a competitor — when its sequence agrees with
    # best's, or when it covers the same region of the reported peptide and fits
    # it equally well (two crystal copies resolving different windows both score
    # ~1.00). A candidate that overlaps best but fits distinctly WORSE is a
    # different molecule occupying the same region and stays a rival, so
    # `classify` can weigh it; suppressing those was what made AMBIGUOUS_CHAIN
    # unreachable and silently published the winner as OK.
    rival = None
    for cand in candidates[1:]:
        if align_stats(cand.seq, best.seq).identity >= SAME_MOLECULE_IDENTITY:
            continue
        if (best.overlaps(cand)
                and abs(best.identity - cand.identity) <= COPY_IDENTITY_TOLERANCE):
            continue
        rival = cand
        break

    status, margin, reason = classify(best, rival, reported)
    return ChainSelection(match_status=status, chain_id=best.chain_id,
                          identity=best.identity, coverage=best.coverage,
                          margin=margin, reason=reason, best=best,
                          runner_up=rival, candidates=candidates,
                          n_copies=best.n_copies)


# ── adapters for the project's three structure-reading conventions ────────────
# The callers read structures three different ways (RCSB FASTA text, Biopython
# MMCIFParser, gemmi).  They all reduce to {chain_id: one_letter_sequence}, which
# is what `select_peptide_chain` consumes.  Note FASTA gives SEQRES (including
# residues the crystal never resolved) while the two structure readers give
# MODELLED residues only — for the correspondence check we want the modelled
# sequence, because that is what supplies the coordinates being scored.

#: Terminal capping groups. They are real chemistry and belong in the scored
#: LIGAND, but they are NOT part of the reported peptide sequence and carry no
#: backbone, so they must be excluded from any sequence used for matching —
#: leaving one in reads as an 'X' and shifts the whole alignment register by one.
CAP_RESIDUES = frozenset({"ACE", "NH2", "NME", "FOR"})


def is_cap_residue(resname: str) -> bool:
    return (resname or "").strip().upper() in CAP_RESIDUES


def residue_one_letter(resname: str) -> str:
    """Three-letter residue code -> one-letter, with NCAAs mapped to their parent.

    This must go through gemmi's chemical-component table rather than a plain
    20-letter dictionary. This project's peptides are largely D-amino acids and
    NCAAs, and the table maps DLY -> k, DAL -> a, DCY -> c and so on, which
    upper-cases onto the L-parent letter — the same convention the reported
    sequences use (the workbook writes D-residues in lowercase).

    A dictionary lookup returns 'X' for every one of those. 2R3C is the case
    that exposed it: chain D is `DLY GLY DAL DCY DGL DSN DPR DGL DTR DGN DTR
    DLE DCY DAL DAL`, which reads as `KGACESPEWQWLCAA` here and as
    `XGXXXXXXXXXXXXX` through gemmi's whole-polymer `one_letter_code` — turning
    a 0.93-identity match into an unverifiable all-X sequence.
    """
    import gemmi
    info = gemmi.find_tabulated_residue(resname)
    if info is not None and info.is_amino_acid():
        code = info.one_letter_code
        if code and code.isalpha():
            return code.upper()
    return "X"


def sequences_from_biopython_model(model) -> dict[str, str]:
    """{chain id: modelled one-letter sequence} from a Bio.PDB model."""
    seqs: dict[str, str] = {}
    for chain in model.get_chains():
        letters = [residue_one_letter(res.get_resname())
                   for res in chain.get_residues()
                   if "CA" in res and not is_cap_residue(res.get_resname())]
        if letters:
            seqs[chain.id] = "".join(letters)
    return seqs


def sequences_from_gemmi(structure) -> dict[str, str]:
    """{chain id: modelled one-letter sequence} from a gemmi structure.

    Iterates residues directly rather than using `get_polymer()` +
    `one_letter_code`: an NCAA/D-residue peptide is often not recognised as a
    polymer at all, and the whole-sequence helper blanks its residues to 'X'.
    """
    seqs: dict[str, str] = {}
    for chain in structure[0]:
        seq = "".join(residue_one_letter(res.name) for res in chain
                      if not is_cap_residue(res.name))
        if seq:
            seqs[chain.name] = seq
    return seqs


# ── multi-row reconciliation ──────────────────────────────────────────────────
# 445 PDB IDs appear in more than one spreadsheet row (1933 rows total); 210 of
# those carry more than one distinct peptide sequence and 420 more than one
# distinct affinity value.  The pipeline used to keep whichever row came first.
ROW_MARGIN = 0.10          # winning row must beat the runner-up row by this much
# A row matching the modelled chain with no mismatches, where the runner-up has at
# least one, wins outright regardless of margin. This is what makes alanine scans
# tractable: for a 10-mer, a single-residue sibling sits exactly ROW_MARGIN away,
# and for a 40-mer it sits well inside it, so a fractional margin alone would
# declare every scan ambiguous. A crystal models what was crystallised, so an
# exact hit against one row and a near-miss against its mutants is decisive.
EXACT_MATCH_IDENTITY = 0.99
AMBIGUOUS_ROW = "AMBIGUOUS_ROW"


@dataclass
class RowMatch:
    row_index: int
    reported_seq: str
    selection: ChainSelection


@dataclass
class RowReconciliation:
    winner: RowMatch | None
    status: str
    reason: str
    matches: list[RowMatch] = field(default_factory=list)
    #: Several rows report the SAME peptide with different affinity values.  This
    #: is an aggregation question (which measurement to trust), not a
    #: chain-selection one, so it rides alongside `status` instead of replacing
    #: it — the coordinates are still correctly matched.
    duplicate_measurement: bool = False
    n_affinity_values: int = 1


def reconcile_rows(chain_seqs: dict[str, str], rows: list[dict], *,
                   seq_key: str = "Peptide_Sequence",
                   len_key: str = "Peptide_Length",
                   affinity_key: str = "Affinity") -> RowReconciliation:
    """Match each spreadsheet row for one PDB to the chain that fits THAT row.

    The deposited structure holds one peptide; the rows are separate
    measurements, often an alanine scan whose non-crystallised mutants share the
    PDB id.  The row whose sequence the structure actually models wins — row
    order carries no information and must not decide this.

    When two rows reporting DIFFERENT peptides fit the modelled chain equally
    well, the structure genuinely cannot say which affinity belongs to it; that
    is reported as AMBIGUOUS_ROW rather than guessed.  This is common: of the
    210 PDB IDs carrying more than one distinct peptide sequence, 156 have
    sibling rows >=0.80 identical to each other (alanine scans), which is the
    regime where a sequence comparison has the least discriminating power.
    """
    if not rows:
        raise ValueError("reconcile_rows needs at least one spreadsheet row")

    matches: list[RowMatch] = []
    for i, row in enumerate(rows):
        seq = normalise_sequence(str(row.get(seq_key) or ""))
        try:
            length = int(row.get(len_key) or 0)
        except (TypeError, ValueError):
            length = 0
        matches.append(RowMatch(i, seq,
                                select_peptide_chain(chain_seqs, seq, length or None)))

    scored = sorted(matches, key=lambda m: (-m.selection.identity,
                                            -m.selection.coverage, m.row_index))
    best = scored[0]

    same_seq_rows = [m for m in matches if m.reported_seq == best.reported_seq]
    affinities = {str(rows[m.row_index].get(affinity_key)) for m in same_seq_rows}
    dup = len(affinities) > 1

    if not any(m.reported_seq for m in matches):
        # Nothing to verify against — distinct from "we looked and found nothing",
        # which is what NO_MATCH claims. Not reachable from the PPIKB workbook
        # (every row has a sequence), but it is the CPSet condition.
        return RowReconciliation(None, NO_REFERENCE,
                                 "no row reports a peptide sequence to verify against",
                                 matches, dup, len(affinities))
    if best.selection.identity <= 0.0:
        return RowReconciliation(None, NO_MATCH,
                                 "no spreadsheet row matches any chain", matches,
                                 dup, len(affinities))

    rivals = [m for m in scored[1:] if m.reported_seq != best.reported_seq]
    if rivals:
        rival = rivals[0]
        gap = best.selection.identity - rival.selection.identity
        decisive = (gap > ROW_MARGIN - 1e-9
                    or (best.selection.identity >= EXACT_MATCH_IDENTITY
                        and rival.selection.identity < EXACT_MATCH_IDENTITY))
        if not decisive:
            return RowReconciliation(
                best, AMBIGUOUS_ROW,
                f"rows {best.row_index} ({best.selection.identity:.2f}) and "
                f"{rival.row_index} ({rival.selection.identity:.2f}) report "
                f"different peptides that fit the structure equally well", matches,
                dup, len(affinities))

    return RowReconciliation(best, best.selection.match_status,
                             best.selection.reason, matches, dup, len(affinities))


# ── pipeline status mapping ───────────────────────────────────────────────────
# Existing pipeline statuses: OK, ERROR, NO_SMILES, NO_STRUCT, NO_RECEPTOR, SKIP.
# The new values below sit alongside them and are all "scored and kept on record,
# excluded from the primary affinity-correlation analysis".
PIPELINE_STATUS = {
    MATCH_CONFIDENT: "OK",
    MATCH_AMBIGUOUS: MATCH_AMBIGUOUS,
    MULTI_CHAIN: MULTI_CHAIN,
    LOW_CONFIDENCE: LOW_CONFIDENCE,
    NO_MATCH: NO_MATCH,
    REFERENCE_UNINFORMATIVE: REFERENCE_UNINFORMATIVE,
    NO_REFERENCE: NO_REFERENCE,
    AMBIGUOUS_ROW: AMBIGUOUS_ROW,
}
#: Statuses that keep an entry out of the primary affinity-correlation analysis
#: while preserving it for weaker-signal use (distillation / fine-tuning).
NON_PRIMARY_STATUSES = frozenset({
    MATCH_AMBIGUOUS, MULTI_CHAIN, LOW_CONFIDENCE, NO_MATCH,
    REFERENCE_UNINFORMATIVE, NO_REFERENCE, AMBIGUOUS_ROW,
})


def pipeline_status(status: str | ChainSelection) -> str:
    """Map a match status (or a ChainSelection) onto the predictions-CSV value.

    Raises rather than defaulting: an unmapped status silently becoming "OK"
    would put unverified coordinates back into the primary analysis, which is
    the whole failure this module exists to prevent.
    """
    key = status.match_status if isinstance(status, ChainSelection) else status
    try:
        return PIPELINE_STATUS[key]
    except KeyError:
        raise ValueError(f"unmapped match status {key!r}") from None
