"""One MSA standard for every track that scores a fixed pose.

The rule boltz actually enforces (`featurizerv2.py`, the "MSA does not match input
sequence, creating dummy" path): **the MSA's first sequence must line up with the
structure chain residue-for-residue.** If it does not, boltz silently swaps in a
dummy alignment and only prints a warning — so a pipeline can believe it is using
coevolution information while the model sees none.

That silent substitution is why the tracks diverged (all four re-measured from the
on-disk run artifacts, 2026-08-03):

  * PPIKB Pose C passed ``msa: "empty"`` outright — 0 of 1,739 chains ever had one.
  * CPSet Pose C copied the Stage-2 MSA, whose query is the FULL construct, onto a
    complex CIF holding the DEPOSITED (partially resolved) receptor. Lengths
    differ, so 87 of 115 chains (76%) silently became dummies.
  * CPSet Pose A (162/162) and Pose B (120/120) genuinely had MSAs, because there
    the pose is a prediction of the same full sequence the MSA was built for.

So "reuse the existing MSA" is not enough — an alignment built for the construct
sequence has to be **cropped onto the residues actually present in the scored
chain** before it counts. This module does that, once, for every caller.

THE POLICY, identical for PPIKB Pose C and CPSet Pose A/B/C
-----------------------------------------------------------
For every protein chain whose coordinates reach the affinity head:

  1. Take the target sequence from the STRUCTURE the model will see, not from a
     workbook or a construct FASTA. `chain_sequence_from_structure` reads it out
     of the same npz `featurizerv2` reads, so the thing we align to is the thing
     boltz compares against.
  2. Find a source alignment for that chain (`find_source_alignment`).
  3. Crop it onto the target sequence (`crop_alignment_to_chain`), gated on
     coverage and identity — see the two constants below.
  4. Materialise it as a processed MSA npz and point the record's `msa_id` at it
     (`materialise_msa`), capped at `MAX_SEQS` so every track has equal depth.
  5. **Re-run boltz's own check** on the result (`verify_chain`). A crop that
     would still dummy is an error, never a silent pass.
  6. If any step fails, the chain falls back to single-sequence and the caller
     records the machine-readable reason. No track defaults to empty silently.

Fallbacks are legitimate; unreported fallbacks are not.
"""
from __future__ import annotations

import csv as _csv
import re
from pathlib import Path

import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices

from boltz.data import const
from boltz.data.parse.csv import parse_csv
from boltz.data.types import MSA

#: Written into the results CSV so the MSA state is never left to inference.
MSA_REAL = "real"           # a correctly-cropped alignment reached the model
MSA_FALLBACK = "fallback"   # single-sequence, and we know why

#: Minimum fraction of the SCORED chain that must map onto the source MSA query
#: for the crop to be credible. Below this the two are not the same protein
#: region and a crop would attach the wrong coevolution signal.
MIN_QUERY_COVERAGE = 0.90

#: Minimum identity over the mapped region. Coverage says "the same length of
#: thing lines up"; identity says "it is the same protein".
#:
#: This gate is only meaningful because the aligner uses standard gap costs — see
#: the long note on `_ALIGNER`. With cheap gaps both this and the coverage gate are
#: trivially satisfiable by a shredded alignment and neither means anything.
#:
#: Given a real alignment, the two gates are complementary and this one can be
#: generous: an unrelated sequence under a LOCAL aligner produces a short
#: high-scoring segment and fails on coverage long before identity matters, so what
#: identity guards against is a spuriously extended alignment at junk similarity.
#: Setting it at "same protein, same strain" instead throws away the legitimate
#: cases this dataset is full of — engineered mutants and strain variants. Measured
#: example: PPIKB 1A30's source is an HIV-1 Gag-Pol construct and its deposited
#: protease aligns as one block at 100% coverage and **79.8%** identity. That is the
#: right coevolution signal for the chain, and an MSA is built from homologs far
#: below 79.8% anyway. (An earlier revision quoted 91% here; that figure was itself
#: a cheap-gap artifact.)
MIN_MAPPED_IDENTITY = 0.70

#: Above this the source and the scored chain are the same sequence for practical
#: purposes. Between MIN_MAPPED_IDENTITY and here the crop is still used, but it
#: is reported as low-identity so the entries remain stratifiable afterwards.
CLEAN_IDENTITY = 0.95

#: Depth cap. Every processed MSA already on disk — CPSet Pose A/B and all 1,626
#: PPIKB alignments — was written by the CLI at `--max_msa_seqs 128`, so anything
#: this module builds must match or the tracks are no longer comparable.
MAX_SEQS = 128

_ALPHABET = set("ACDEFGHIKLMNPQRSTVWYX")

# A dedicated aligner. Deliberately NOT `peptide_chain_select._ALIGNER`: chain
# selection and MSA cropping are separate concerns with separate gap economics,
# and this module must not move when that one is retuned.
_SUB = substitution_matrices.load("BLOSUM62")
_ALIGNER = PairwiseAligner()
_ALIGNER.mode = "local"
_ALIGNER.substitution_matrix = _SUB
# STANDARD BLOSUM62 gap costs. This module originally copied chain selection's
# cheap gaps (-0.5/-0.1) on the reasoning that a crystal leaving interior residues
# unmodelled must align across the hole rather than truncate at it. That reasoning
# is right for scoring identity between two whole sequences and WRONG here, and it
# silently destroyed both gates.
#
# With near-free gaps a local alignment maximises score by SHREDDING the chain
# across a long query — placing only the residues that happen to match, scattered
# over hundreds of columns, and paying almost nothing for the jumps. Coverage
# counts residues placed anywhere, and identity is computed only over placed
# residues, so one degenerate alignment satisfies both at once: the gates stop
# being independent and start being two views of the same artifact.
#
# Measured: 61% of RANDOM sequences (144 trials, shuffled residues against real
# PPIKB queries) passed both the 90% coverage and 70% identity gates under
# -0.5/-0.1. Under -11/-1 it is 0%. The motivating 1A30 case is the same story —
# cheap gaps give 21 blocks (19 of length <=3) and an inflated 91% identity, while
# standard gaps give ONE block at 100% coverage and 79.8% identity, which is the
# honest number. Unresolved interior loops are still crossed fine: they cost one
# gap open plus extends, which long matching flanks easily pay for.
_ALIGNER.open_gap_score = -11
_ALIGNER.extend_gap_score = -1

# res_type id -> one-letter, for reading a sequence back out of a structure npz.
_THREE_TO_ONE = {}
for _letter, _three in const.prot_letter_to_token.items():
    _THREE_TO_ONE.setdefault(_three, _letter)
_TOKEN_TO_LETTER = {
    i: _THREE_TO_ONE.get(tok, "X") for i, tok in enumerate(const.tokens)
}


def normalise_sequence(seq: str) -> str:
    """Uppercase, drop non-letters, map anything outside the 20 + X to X."""
    seq = re.sub(r"[^A-Za-z]", "", seq or "").upper()
    return "".join(c if c in _ALPHABET else "X" for c in seq)


def _normalise_keep_length(seq: str) -> str:
    """Like `normalise_sequence` but NEVER changes the length.

    The crop builds a residue-index -> column-index list alongside the sequence it
    aligns. `normalise_sequence` DELETES non-letters, so a single `.`, `*` or digit
    in an alignment row — legal in some a3m dialects, and `_columns` passes them
    through — would make the two disagree in length and shift every column lookup
    after it. That is the same silent-scramble failure this module exists to stop,
    and it would be invisible: row 0 is rewritten verbatim, so boltz still accepts
    the result. Substituting X instead keeps the correspondence true by
    construction.
    """
    return "".join(c.upper() if c.upper() in _ALPHABET else "X" for c in seq or "")


# ─── reading source alignments ───────────────────────────────────────────────

def read_alignment(path) -> tuple[list[str], list]:
    """(aligned rows, per-row taxonomy keys) from an a3m or a boltz MSA csv.

    Rows are returned VERBATIM, insertions included — `_columns` strips them.
    The first row is the query.
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        rows, keys = [], []
        with open(path, newline="") as fh:
            rd = _csv.DictReader(fh)
            if rd.fieldnames is None or "sequence" not in rd.fieldnames:
                raise ValueError(f"{path}: not a boltz MSA csv (no 'sequence' column)")
            for rec in rd:
                seq = (rec.get("sequence") or "").strip()
                if seq:
                    rows.append(seq)
                    keys.append(rec.get("key", -1))
        return rows, keys

    rows, buf = [], []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if buf:
                    rows.append("".join(buf))
                    buf = []
            elif line.strip():
                buf.append(line.strip())
    if buf:
        rows.append("".join(buf))
    return rows, [-1] * len(rows)


def _columns(row: str) -> str:
    """The row's ALIGNED COLUMNS: uppercase + gaps, insertions dropped.

    This is the single most important line in the module. In a3m (and in the csv
    boltz derives from it) a lower-case letter is an INSERTION relative to the
    query and occupies no column — `parse_a3m`/`parse_csv` both skip it and count
    it as a deletion instead. Raw rows therefore have DIFFERENT lengths from one
    another (measured on PPIKB 1A30: 82 distinct raw lengths over 9,639 rows,
    3,476 of them carrying insertions), and only after dropping the lower-case
    characters does every row become exactly as long as the query.

    Indexing a raw row by a query column number — which is what this module used
    to do — therefore reads the wrong residue for every row with an insertion,
    from the first insertion onward. That corruption is invisible downstream: the
    first row is rewritten as the scored chain verbatim, so boltz's match check
    still passes and the model is simply fed a scrambled alignment.
    """
    return "".join(c for c in row if c == "-" or not c.islower())


def find_source_alignment(search_dirs, pdb_id: str, entity: int = 0):
    """First existing source alignment for `pdb_id` across the given directories.

    Prefers boltz's own `msa/<PDB>_<entity>.csv` (what the CLI writes and what the
    processed npz beside it was built from) and falls back to a raw a3m.
    """
    pid = pdb_id.upper()
    patterns = (
        f"boltz_results_{pid}/msa/{pid}_{entity}.csv",
        f"boltz_results_{pid}/msa/*.csv",
        f"{pid}_{entity}.csv",
        f"{pid}*.csv",
        f"boltz_results_{pid}/msa/*_unpaired_tmp_env/uniref.a3m",
        f"boltz_results_{pid}/msa/*.a3m",
        f"{pid}*.a3m",
    )
    for base in search_dirs:
        base = Path(base)
        if not base.is_dir():
            continue
        for pattern in patterns:
            hits = sorted(base.glob(pattern))
            if hits:
                return hits[0]
    return None


# ─── the crop ────────────────────────────────────────────────────────────────

def crop_alignment_to_chain(rows: list[str], chain_seq: str,
                            stop_after_unique: int | None = None):
    """Project an alignment onto `chain_seq`. Returns (cropped_rows, reason).

    `cropped_rows` is None when the crop is refused.

    The source alignment's query is the construct sequence; the scored chain is
    whatever the crystal resolved. Aligning the two gives, for each residue of the
    scored chain, the column it occupies in the source query — every alignment row
    is then projected onto exactly those columns.

    Refuses (rather than emitting something plausible) when the scored chain is
    not confidently contained in the query: a wrong crop would sail past boltz's
    length check and put a *different protein's* coevolution signal on this chain,
    which is worse than an honest fallback.
    """
    # length-preserving: chain_seq indexes the structure's residues one-for-one,
    # and col_for_chain_res is keyed on that index
    chain_seq = _normalise_keep_length(chain_seq)
    if not chain_seq:
        return None, "scored chain has no sequence"
    if not rows:
        return None, "source alignment is empty"

    query_cols = _columns(rows[0])
    # residue index in the query -> its column number
    col_of_qres = [i for i, ch in enumerate(query_cols) if ch != "-"]
    query_ungapped = _normalise_keep_length("".join(query_cols[i] for i in col_of_qres))
    if not query_ungapped:
        return None, "source alignment query is empty"
    # the two are built from the same characters and must stay in step; if they
    # ever diverge every column lookup below is off and nothing downstream notices
    if len(query_ungapped) != len(col_of_qres):
        raise AssertionError(
            f"query/column desync: {len(query_ungapped)} residues vs "
            f"{len(col_of_qres)} columns — normalisation changed the length")

    # NB: never call len() on a Bio.Align alignment iterator — for long,
    # repetitive sequences the number of co-optimal alignments overflows int64
    # (OverflowError). Index the first one directly instead.
    try:
        top = _ALIGNER.align(query_ungapped, chain_seq)[0]
    except (IndexError, OverflowError, ValueError) as exc:
        return None, f"scored chain does not align to the MSA query ({type(exc).__name__})"
    q_blocks, c_blocks = top.aligned[0], top.aligned[1]

    col_for_chain_res: dict[int, int] = {}
    identical = 0
    for (qs, qe), (cs, ce) in zip(q_blocks, c_blocks):
        for k in range(int(qe) - int(qs)):
            qi, ci = int(qs) + k, int(cs) + k
            col_for_chain_res[ci] = col_of_qres[qi]
            if query_ungapped[qi] == chain_seq[ci]:
                identical += 1

    covered = len(col_for_chain_res)
    frac = covered / len(chain_seq)
    # A residue of the scored chain with no column in the source query (an
    # engineered tag, a mutation, a terminus the construct lacks) does NOT
    # invalidate the crop: the first row is written as the scored chain verbatim,
    # so boltz's match check still passes, and the unmapped position simply
    # carries a gap — no coevolution signal, but no wrong signal either.
    # Refuse only when so little maps that the alignment is not credible.
    if frac < MIN_QUERY_COVERAGE:
        return None, (f"only {covered}/{len(chain_seq)} scored residues map onto the "
                      f"MSA query ({frac:.0%} < {MIN_QUERY_COVERAGE:.0%}) — the "
                      f"alignment is not credible")
    ident = identical / max(covered, 1)
    if ident < MIN_MAPPED_IDENTITY:
        return None, (f"scored chain matches the MSA query at only {ident:.0%} "
                      f"identity over the mapped region (< {MIN_MAPPED_IDENTITY:.0%}) "
                      f"— not the same protein")
    note = "" if ident >= CLEAN_IDENTITY else " [LOW-IDENTITY SOURCE]"

    # `stop_after_unique` is an optimisation with NO effect on the result:
    # parse_csv dedupes on the ungapped row and stops at max_seqs, so once that
    # many distinct cropped rows exist, every further row is either a duplicate or
    # past the cap. Projecting them anyway costs real time on the deep PPIKB
    # alignments (up to 16,384 rows x 1,449 columns).
    out = []
    seen = set()
    for row in rows:
        cols = _columns(row)
        projected = []
        for i in range(len(chain_seq)):
            c = col_for_chain_res.get(i)
            projected.append(cols[c] if c is not None and c < len(cols) else "-")
        row_out = "".join(projected)
        out.append(row_out)
        if stop_after_unique is not None:
            # row 0's projection is discarded below in favour of chain_seq, so it
            # is chain_seq that parse_csv will dedupe against — counting the
            # projection instead would cap the alignment one sequence short
            key = (chain_seq if len(out) == 1 else row_out).replace("-", "").upper()
            seen.add(key)
            if len(seen) >= stop_after_unique:
                break
    # the first row must be exactly the scored chain, not merely the same length
    out[0] = chain_seq
    return out, (f"cropped {len(rows)} sequences onto {len(chain_seq)} residues "
                 f"({covered} mapped, {len(chain_seq) - covered} gapped, "
                 f"{ident:.0%} identity){note}")


def write_boltz_csv(rows: list[str], keys, path) -> Path:
    """Write cropped rows in boltz's MSA csv format so `parse_csv` can read them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["key", "sequence"])
        for i, row in enumerate(rows):
            # row 0 is the query we substituted; it is never a paired taxonomy row
            w.writerow([-1 if i == 0 else (keys[i] if i < len(keys) else -1), row])
    return path


# ─── reading the target sequence out of the structure boltz will see ─────────

def chain_sequence_from_structure(struct, chain_id: int) -> str:
    """One-letter sequence of a structure-npz chain, as `featurizerv2` sees it.

    Taking the target from here — rather than from a CIF re-parse, a workbook, or
    a construct FASTA — is what makes the crop verifiable: it is literally the
    residue array boltz compares the MSA against.
    """
    ch = struct.chains[chain_id]
    start = int(ch["res_idx"])
    residues = struct.residues[start:start + int(ch["res_num"])]
    return "".join(_TOKEN_TO_LETTER.get(int(t), "X") for t in residues["res_type"])


# ─── materialise + verify ────────────────────────────────────────────────────

def materialise_msa(source_path, chain_seq: str, processed_msa_dir, stem: str,
                    work_dir=None, max_seqs: int = MAX_SEQS):
    """Crop `source_path` onto `chain_seq` and write `<processed_msa_dir>/<stem>.npz`.

    Returns (stem, reason) on success or (None, reason) on an honest fallback.
    `stem` is what the record's `msa_id` must be set to: the inference dataset
    resolves it as `msa_dir / f"{msa_id}.npz"` (`inferencev2.py`), so a string
    stem is exactly what it wants — an integer is not required.
    """
    source_path = Path(source_path)
    try:
        rows, keys = read_alignment(source_path)
    except (OSError, ValueError) as exc:
        return None, f"unreadable source alignment {source_path.name}: {exc}"
    if not rows:
        return None, f"source alignment {source_path.name} is empty"

    cropped, reason = crop_alignment_to_chain(rows, chain_seq,
                                              stop_after_unique=max_seqs)
    if cropped is None:
        return None, reason

    processed_msa_dir = Path(processed_msa_dir)
    processed_msa_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(work_dir or processed_msa_dir) / "msa_cropped"
    # An MSA that cannot be built is a fallback, not a dead entry: raising here
    # would turn a missing alignment into status=ERROR and drop a ΔG datapoint
    # that the old (dummy-MSA) code would have scored. parse_csv raises KeyError
    # on any residue letter outside boltz's alphabet.
    try:
        csv_path = write_boltz_csv(cropped, keys, scratch / f"{stem}.csv")
        msa: MSA = parse_csv(csv_path, max_seqs=max_seqs)
        if len(msa.sequences) == 0:
            return None, "cropped alignment parsed to zero sequences"
        msa.dump(processed_msa_dir / f"{stem}.npz")
    except (OSError, ValueError, KeyError) as exc:
        return None, (f"cropped alignment could not be written as a processed MSA "
                      f"({type(exc).__name__}: {exc})")
    # parse_csv dedupes on the ungapped row, so depth after cropping is usually
    # lower than before — report it rather than let it be discovered later.
    return stem, f"{reason}; depth {len(msa.sequences)} after dedup/cap"


def verify_chain(struct, chain_id: int, msa_path) -> tuple[bool, str]:
    """Replay featurizerv2's accept/dummy decision. (True, why) means REAL.

    This is the guard that makes a wrong crop loud. Cropping writes row 0 as the
    scored chain verbatim, which is precisely the thing boltz's length check
    tests — so a crop can be internally corrupt and still "pass". Calling this
    after materialising, and treating False as an error, is what keeps a silent
    dummy from coming back.
    """
    msa_path = Path(msa_path)
    if not msa_path.exists():
        return False, f"msa npz {msa_path.name} missing"
    ch = struct.chains[chain_id]
    start = int(ch["res_idx"])
    residues = struct.residues[start:start + int(ch["res_num"])]
    msa = MSA.load(msa_path)
    first = msa.sequences[0]
    fr = msa.residues[first["res_start"]:first["res_end"]]
    if len(residues) != len(fr):
        return False, (f"length mismatch: structure {len(residues)} vs MSA query "
                       f"{len(fr)}")
    mism = residues["res_type"] != fr["res_type"]
    n = int(mism.sum())
    if not n:
        return True, f"exact match over {len(residues)} residues"
    idx = np.where(mism)[0]
    is_met = residues["res_type"][idx] == const.token_ids["MET"]
    is_unk = residues["res_type"][idx] == const.token_ids["UNK"]
    is_msa_unk = fr["res_type"][idx] == const.token_ids["UNK"]
    if (np.all(is_met) and np.all(is_msa_unk)) or np.all(is_unk):
        return True, f"{n} MET/UNK positions reconciled by boltz"
    return False, f"res_type mismatch at {n}/{len(residues)} positions"


def log_fallback(pdb_id: str, chain: str, reason: str) -> None:
    """The one place a genuine fallback is announced. Same wording every track."""
    print(f"  [{pdb_id}] chain {chain}: MSA FALLBACK (single-sequence) — {reason}")


# ─── the policy itself, one call per entry ───────────────────────────────────

def _chain_field(chain, key, value=None):
    """Records are plain dicts from manifest.json in the CPSet drivers and boltz
    `Record` dataclasses from parse_yaml in PPIKB. Read/write either."""
    if isinstance(chain, dict):
        if value is None:
            return chain[key]
        chain[key] = value
        return value
    if value is None:
        return getattr(chain, key)
    setattr(chain, key, value)
    return value


def apply_policy(record, struct, processed_msa_dir, source_dirs, pdb_id,
                 work_dir=None, max_seqs: int = MAX_SEQS):
    """Bring every protein chain of `record` up to the standard, in place.

    Per chain, in order:
      1. If it already carries an MSA that boltz would ACCEPT, keep it.
      2. Otherwise crop a source alignment onto the chain as the structure npz
         holds it, materialise it, and re-verify.
      3. Otherwise set `msa_id = -1` — an explicit, logged, single-sequence
         fallback — and say why.

    Step 1 is what keeps CPSet Pose A/B untouched (their Stage-2 MSA already
    matches the predicted full-length chain), while step 2 is what rescues Pose C
    and PPIKB. Same code, same gates, same log line for all four.

    Returns (summary, per_chain) where summary is one of "real" / "fallback" /
    "mixed" and per_chain is [(chain_name, MSA_REAL|MSA_FALLBACK, reason), ...].
    """
    processed_msa_dir = Path(processed_msa_dir)
    chains = record["chains"] if isinstance(record, dict) else record.chains
    rec_id = record["id"] if isinstance(record, dict) else record.id
    prot = const.chain_type_ids["PROTEIN"]
    report = []

    for chain in chains:
        if _chain_field(chain, "mol_type") != prot:
            continue
        cid = int(_chain_field(chain, "chain_id"))
        name = str(_chain_field(chain, "chain_name"))
        if cid >= len(struct.chains):
            _chain_field(chain, "msa_id", -1)
            reason = "chain absent from the structure being scored"
            log_fallback(pdb_id, name, reason)
            report.append((name, MSA_FALLBACK, reason))
            continue
        # The record and the structure npz are built from the same chain order, so
        # cid indexes the same chain in both — that is what stops an MSA from ever
        # being attached to a different protein's coordinates (the featurizer keys
        # on this same cid). Assert it rather than assume it: if cid lands on the
        # ligand the crop would burn an alignment pass and then refuse on coverage,
        # which reads as a data problem instead of the ordering bug it is.
        if int(struct.chains[cid]["mol_type"]) != prot:
            _chain_field(chain, "msa_id", -1)
            reason = (f"record chain {cid} is not a protein chain in the scored "
                      f"structure — record/structure chain order disagree")
            log_fallback(pdb_id, name, reason)
            report.append((name, MSA_FALLBACK, reason))
            continue

        # 1. keep an already-valid alignment
        current = _chain_field(chain, "msa_id")
        if current not in (-1, "-1"):     # -1 is boltz's only "no MSA" sentinel
            ok, why = verify_chain(struct, cid, processed_msa_dir / f"{current}.npz")
            if ok:
                report.append((name, MSA_REAL, f"reused existing MSA ({why})"))
                continue
            stale = why
        else:
            stale = "no MSA was supplied (msa=empty)"

        # 2. re-crop a source alignment onto the chain as the STRUCTURE holds it
        chain_seq = chain_sequence_from_structure(struct, cid)
        entity = _chain_field(chain, "entity_id")
        src = find_source_alignment(source_dirs, pdb_id,
                                    entity=entity if isinstance(entity, int) else 0)
        if src is None:
            # Nothing filed under this PDB. The sequence-keyed cache is a second,
            # PDB-independent pool: the same receptor folded under ANY other entry
            # serves here. This is what lets a track score an entry whose own
            # folding run never happened. Imported lazily — msa_cache imports this
            # module, so a top-level import would be circular.
            try:
                from . import msa_cache
                src = msa_cache.get_cache().find_source_for(chain_seq)
            except Exception:                                      # noqa: BLE001
                src = None
        if src is None:
            _chain_field(chain, "msa_id", -1)
            reason = f"{stale}; no source alignment found for {pdb_id.upper()}"
            log_fallback(pdb_id, name, reason)
            report.append((name, MSA_FALLBACK, reason))
            continue

        stem = f"{rec_id}_{name}_msa"
        got, why = materialise_msa(src, chain_seq, processed_msa_dir, stem,
                                   work_dir=work_dir, max_seqs=max_seqs)
        if got is None:
            _chain_field(chain, "msa_id", -1)
            reason = f"{stale}; re-crop refused — {why}"
            log_fallback(pdb_id, name, reason)
            report.append((name, MSA_FALLBACK, reason))
            continue

        # 3. a crop that boltz would still dummy is a defect, not a fallback:
        #    row 0 is written verbatim, so this can only fail if something is
        #    structurally wrong with the projection. Refuse to ship it quietly.
        ok, vwhy = verify_chain(struct, cid, processed_msa_dir / f"{got}.npz")
        if not ok:
            _chain_field(chain, "msa_id", -1)
            raise RuntimeError(
                f"[{pdb_id}] chain {name}: re-cropped MSA still fails boltz's own "
                f"check ({vwhy}) — the crop is wrong, not merely unavailable. "
                f"Source: {src}")
        _chain_field(chain, "msa_id", got)
        report.append((name, MSA_REAL, f"re-cropped from {Path(src).name} ({why})"))

    kinds = {k for _n, k, _r in report}
    summary = (MSA_REAL if kinds == {MSA_REAL}
               else MSA_FALLBACK if kinds == {MSA_FALLBACK}
               else "mixed" if kinds else "no-protein-chain")
    return summary, report


# Backwards compatibility: the previous name, kept because
# `ppikb_boltzina_pipeline.py` imports it. Same contract as before —
# (ok, reason) — but the crop underneath is the corrected one.
def crop_a3m_to_chain(a3m_path, chain_seq: str, out_path) -> tuple[bool, str]:
    """Deprecated shim — prefer `materialise_msa`, which also verifies.

    Despite the name it writes boltz **csv**, so it must not be handed an `.a3m`
    destination: boltz dispatches its parser on the suffix and would try to read
    the csv as an a3m.
    """
    if Path(out_path).suffix.lower() == ".a3m":
        raise ValueError(
            f"{out_path}: this writes boltz csv, not a3m — give it a .csv path "
            f"(or use materialise_msa, which handles the whole round trip)")
    try:
        rows, keys = read_alignment(a3m_path)
    except (OSError, ValueError) as exc:
        return False, f"unreadable source alignment: {exc}"
    cropped, reason = crop_alignment_to_chain(rows, chain_seq)
    if cropped is None:
        return False, reason
    write_boltz_csv(cropped, keys, out_path)
    return True, reason


#: Old name for the source finder, kept for the same reason.
find_source_a3m = find_source_alignment
