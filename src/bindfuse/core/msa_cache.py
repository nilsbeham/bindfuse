"""Content-addressed MSA cache, keyed by the exact receptor sequence.

Why this exists
---------------
Every folding run that passes ``--use_msa_server`` hits the MMseqs2 server once per
protein entity, per target. Across a dataset the same receptor recurs constantly:
measured on PPIKB Stage-1, **1,639 entries carry only 712 distinct receptor
sequences**, so 56.6% of those server calls rebuild an alignment that already
exists. And 700 of the 712 are already on disk from earlier runs — after indexing
those, **1,621 of 1,639 entries (99%) need no server call at all**, leaving 12.

That matters more going forward than it did in the past: distillation-structure
generation for boltzina is expected to be a large recurring folding workload, and
MSA generation is network-bound wall-clock that no GPU improvement touches.

The safety property
-------------------
A cache that serves the wrong alignment is worse than no cache. boltz requires an
MSA's first sequence to match the chain residue-for-residue and **silently
substitutes a dummy when it does not** (see `msa_align`), so a mismatched cache hit
would degrade a fold with no error anywhere.

Two things prevent that:

  * the key is the sha256 of the **exact normalised sequence**, not a PDB id, a
    chain name, or any other proxy that can drift;
  * `lookup` **re-reads the candidate file and compares its query to the requested
    sequence** before returning it. A hash collision, a corrupted file, or a stale
    index entry all fail closed — the caller regenerates instead.

The index (`index.json`) is only an accelerator. It is never trusted on its own;
deleting it costs a rescan and nothing else.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from . import msa_align

#: Default cache location. One directory of `<key>.csv` plus an index.
DEFAULT_CACHE_DIR = Path("/home/nilsbeham/boltz2_project/msa_cache")

#: Cached alignments are truncated to this many unique sequences.
#:
#: This is not a shortcut, it is the depth the model actually sees: every folding
#: run in this project passes `--max_msa_seqs 128 --subsample_msa
#: --num_subsampled_msa 128`, and `parse_csv(max_seqs=128)` keeps the first 128
#: unique rows — exactly what truncation leaves. Storing the raw alignments instead
#: cost 4.3 GB for 641 entries (~7 MB each) and, far worse, made every verified
#: lookup re-read 7 MB to check one sequence.
#:
#: The full alignments are NOT touched: they stay in their original run trees. The
#: cache is a derived artifact and can be deleted and rebuilt at any time.
MAX_SEQS = msa_align.MAX_SEQS       # 128, the one project-wide depth

#: Trees scanned by `populate_from_trees` when no explicit list is given — every
#: place this project has previously written boltz MSAs.
DEFAULT_SOURCE_TREES = [
    Path("/home/nilsbeham/Desktop/ppikb_structural_confidence_vs_affinity"),
    Path("/home/nilsbeham/Desktop/bronto_results msa 128 new SMILES "
         "(improved @ and safty) as well as guarding for interfaces"),
    Path("/home/nilsbeham/boltz2_project/ppikb_stage1_run"),
    Path("/home/nilsbeham/boltz2_project/boltz_affinity_run"),
]


def key_for(sequence: str) -> str:
    """Cache key: sha256 of the normalised sequence. Empty sequence -> ''."""
    seq = msa_align.normalise_sequence(sequence)
    if not seq:
        return ""
    return hashlib.sha256(seq.encode()).hexdigest()[:32]


def query_of(csv_path) -> str:
    """The ungapped query (first) sequence of a boltz MSA csv/a3m, normalised."""
    rows, _keys = msa_align.read_alignment(csv_path)
    if not rows:
        return ""
    cols = msa_align._columns(rows[0])
    return msa_align.normalise_sequence("".join(c for c in cols if c != "-"))


def _write_truncated(src, dest, max_seqs: int = MAX_SEQS) -> None:
    """Copy `src` to `dest` keeping only the first `max_seqs` UNIQUE sequences.

    Uniqueness is judged the way `parse_csv` judges it — ungapped and upper-cased —
    so the file that lands here is byte-for-byte what boltz would have parsed out
    of the full alignment at the same cap.

    **Atomic.** The write goes to a temp file and is `replace`d into position, so an
    interrupted populate/harvest/store can never leave a half-written file under a
    valid key. That case is nastier than it sounds: `lookup` only compares the QUERY
    row, so a body-truncated file still matches its key and still passes boltz's
    dummy check — it would silently fold at reduced MSA depth with nothing to show
    for it. The temp name keeps a `.csv` suffix because `read_alignment` dispatches
    its parser on the extension.
    """
    rows, keys = msa_align.read_alignment(src)
    kept_rows, kept_keys, seen = [], [], set()
    for i, row in enumerate(rows):
        k = row.replace("-", "").upper()
        if k in seen:
            continue
        seen.add(k)
        kept_rows.append(row)
        kept_keys.append(keys[i] if i < len(keys) else -1)
        if len(kept_rows) >= max_seqs:
            break
    dest = Path(dest)
    tmp = dest.with_name(f"{dest.stem}.writing.{os.getpid()}.csv")
    try:
        msa_align.write_boltz_csv(kept_rows, kept_keys, tmp)
        tmp.replace(dest)
    finally:
        Path(tmp).unlink(missing_ok=True)


class MSACache:
    def __init__(self, cache_dir=DEFAULT_CACHE_DIR):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.json"
        self.index: dict[str, dict] = {}
        if self.index_path.exists():
            try:
                self.index = json.load(open(self.index_path))
            except (OSError, ValueError):
                self.index = {}

    # ── core ────────────────────────────────────────────────────────────────
    def lookup(self, sequence: str):
        """Path to a cached MSA whose query IS `sequence`, or None.

        Verified on every call — see the module docstring. A file that does not
        match is treated as absent and evicted from the index.
        """
        k = key_for(sequence)
        if not k:
            return None
        path = self.dir / f"{k}.csv"
        if not path.exists():
            self.index.pop(k, None)
            return None
        want = msa_align.normalise_sequence(sequence)
        try:
            got = query_of(path)
        except (OSError, ValueError):
            got = ""
        if got != want:
            # fail closed: never hand back an alignment for a different sequence
            self.index.pop(k, None)
            return None
        return path

    def store(self, sequence: str, msa_path) -> Path | None:
        """Copy `msa_path` into the cache under `sequence`. Returns the cached path.

        Refuses if the file's own query is not `sequence` — storing a mislabelled
        alignment is exactly the failure the verification on lookup exists to stop,
        and it is cheaper to catch it here.
        """
        k = key_for(sequence)
        if not k:
            return None
        msa_path = Path(msa_path)
        want = msa_align.normalise_sequence(sequence)
        try:
            got = query_of(msa_path)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{msa_path}: unreadable, not cached ({exc})") from exc
        if got != want:
            raise ValueError(
                f"{msa_path}: its query ({len(got)} res) is not the sequence it is "
                f"being stored under ({len(want)} res) — refusing to cache a "
                f"mislabelled alignment")
        dest = self.dir / f"{k}.csv"
        if not dest.exists():
            _write_truncated(msa_path, dest)
        self.index[k] = {"length": len(want), "source": str(msa_path)}
        return dest

    def find_source_for(self, chain_seq: str):
        """A cached alignment usable as a CROP SOURCE for `chain_seq`, or None.

        Distinct from `lookup`, which demands the cached query BE the sequence.
        A deposited chain is usually a fragment of the construct that was folded,
        so the alignment that covers it is filed under the construct's key. Three
        steps, cheapest first:

          1. exact key hit (the chain is the whole construct);
          2. a cached query that CONTAINS the chain as a substring;
          3. k-mer overlap, which catches the case (2) misses: a chain that is the
             cached construct **minus an internal unmodelled loop**, so it is not a
             substring of anything. That is not an edge case — it is ordinary
             crystallographic disorder. Measured: 1VPP chain W is the same protein
             as chain V (identical prefix, one 6-residue internal gap), and V got a
             real cropped MSA while W fell back to single-sequence purely because
             substring matching failed.

        This only has to find a *plausible* source. `crop_alignment_to_chain` then
        applies the real coverage and identity gates, so a k-mer false positive is
        rejected downstream rather than silently used.
        """
        want = msa_align.normalise_sequence(chain_seq)
        if not want:
            return None
        exact = self.lookup(want)
        if exact is not None:
            return exact

        K, MIN_FRAC = 12, 0.60
        probes = [want[i:i + K] for i in range(0, max(len(want) - K, 1), max(K, 1))]
        probes = [p for p in probes if len(p) == K]
        best, best_score = None, 0.0
        for key in list(self.index):
            path = self.dir / f"{key}.csv"
            if not path.exists():
                continue
            try:
                q = query_of(path)
            except (OSError, ValueError):
                continue
            if not q or len(q) < len(want) * 0.8:
                continue          # too short to cover the chain; crop would refuse
            if want in q:
                return path
            if not probes:
                continue
            score = sum(1 for p in probes if p in q) / len(probes)
            if score >= MIN_FRAC and score > best_score:
                best, best_score = path, score
        return best

    def save(self) -> None:
        tmp = self.index_path.with_suffix(".json.tmp")
        json.dump(self.index, open(tmp, "w"), indent=1)
        tmp.replace(self.index_path)

    # ── population + harvesting ─────────────────────────────────────────────
    def populate_from_trees(self, trees=None, verbose=True) -> dict:
        """Index every boltz MSA already on disk. Idempotent; safe to re-run.

        Copies nothing that is already present and never overwrites, so an existing
        cache entry always wins — a rescan cannot corrupt a good entry.
        """
        trees = [Path(t) for t in (trees or DEFAULT_SOURCE_TREES)]
        stats = {"scanned": 0, "added": 0, "already": 0, "unreadable": 0}
        for tree in trees:
            if not tree.is_dir():
                continue
            for csvp in sorted(tree.glob("boltz_results_*/msa/*.csv")):
                stats["scanned"] += 1
                try:
                    q = query_of(csvp)
                except (OSError, ValueError):
                    stats["unreadable"] += 1
                    continue
                if not q:
                    stats["unreadable"] += 1
                    continue
                k = key_for(q)
                if (self.dir / f"{k}.csv").exists():
                    self.index.setdefault(k, {"length": len(q), "source": str(csvp)})
                    stats["already"] += 1
                    continue
                _write_truncated(csvp, self.dir / f"{k}.csv")
                self.index[k] = {"length": len(q), "source": str(csvp)}
                stats["added"] += 1
        self.save()
        if verbose:
            print(f"MSA cache {self.dir}: scanned {stats['scanned']}, "
                  f"added {stats['added']}, already present {stats['already']}, "
                  f"unreadable {stats['unreadable']} -> {len(self.index)} entries")
        return stats

    def compact(self, verbose=True) -> dict:
        """Truncate any cached file still holding more than MAX_SEQS sequences.

        For entries written before truncation existed. Rewrites via a temp file and
        only replaces once the new file's query is confirmed unchanged, so an
        interrupted compaction cannot leave a cache entry that no longer matches its
        own key.
        """
        stats = {"checked": 0, "compacted": 0, "skipped": 0, "bytes_before": 0,
                 "bytes_after": 0}
        for path in sorted(self.dir.glob("*.csv")):
            stats["checked"] += 1
            before = path.stat().st_size
            try:
                rows, _ = msa_align.read_alignment(path)
                q = query_of(path)
            except (OSError, ValueError):
                stats["skipped"] += 1
                continue
            if not q or len(rows) <= MAX_SEQS:
                stats["bytes_before"] += before
                stats["bytes_after"] += before
                continue
            # the temp file MUST keep a .csv suffix: read_alignment dispatches its
            # parser on the extension, so a ".csv.tmp" is read as a3m and every
            # verification below fails closed for the wrong reason
            tmp = path.with_name(f"{path.stem}.compacting.csv")
            try:
                _write_truncated(path, tmp)
                if query_of(tmp) != q:                 # must never change the query
                    tmp.unlink(missing_ok=True)
                    stats["skipped"] += 1
                    continue
                tmp.replace(path)
            except (OSError, ValueError):
                tmp.unlink(missing_ok=True)
                stats["skipped"] += 1
                continue
            stats["compacted"] += 1
            stats["bytes_before"] += before
            stats["bytes_after"] += path.stat().st_size
        if verbose:
            gb = lambda b: b / 1e9                              # noqa: E731
            print(f"compacted {stats['compacted']}/{stats['checked']} cache entries, "
                  f"{stats['skipped']} skipped: "
                  f"{gb(stats['bytes_before']):.2f} GB -> "
                  f"{gb(stats['bytes_after']):.2f} GB")
        return stats

    def harvest_run(self, results_dir, verbose=False) -> int:
        """Add MSAs a completed boltz run just generated. Returns how many were new.

        Call after folding so the next entry that shares a receptor pays nothing.
        """
        n = 0
        for csvp in sorted(Path(results_dir).glob("**/msa/*.csv")):
            try:
                q = query_of(csvp)
            except (OSError, ValueError):
                continue
            if not q:
                continue
            k = key_for(q)
            if (self.dir / f"{k}.csv").exists():
                continue
            _write_truncated(csvp, self.dir / f"{k}.csv")
            self.index[k] = {"length": len(q), "source": str(csvp)}
            n += 1
        if n:
            self.save()
            if verbose:
                print(f"  cached {n} newly generated MSA(s)")
        return n


#: Process-wide instance; folding scripts share one cache.
_CACHE: MSACache | None = None


def get_cache(cache_dir=DEFAULT_CACHE_DIR) -> MSACache:
    global _CACHE
    if _CACHE is None or _CACHE.dir != Path(cache_dir):
        _CACHE = MSACache(cache_dir)
    return _CACHE


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--populate", action="store_true",
                    help="index every MSA already on disk in the known trees")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--compact", action="store_true",
                    help="truncate any entry still holding more than MAX_SEQS rows")
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()
    c = get_cache(args.cache_dir)
    if args.populate:
        c.populate_from_trees()
    if args.compact:
        c.compact()
    if args.stats or not args.populate:
        lens = [v.get("length", 0) for v in c.index.values()]
        print(f"{len(c.index)} cached alignments in {c.dir}")
        if lens:
            print(f"  receptor length: min {min(lens)}  median "
                  f"{sorted(lens)[len(lens) // 2]}  max {max(lens)}")
