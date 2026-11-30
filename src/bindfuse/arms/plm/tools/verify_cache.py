#!/usr/bin/env python3
"""verify_cache.py -- prove an embedding cache is complete and internally consistent.

Two concurrent cache builds once wrote the same memmaps at the same offsets. The
only visible symptom was interleaved log lines; the arrays themselves loaded fine
and had the right shape. A silently corrupt cache poisons every model trained on
it with no error anywhere, so "it loaded" is not evidence of anything.

TWO KINDS OF SPLIT
------------------
*packed* splits (`train`, `val`, `test`, `ppb_*`) own their `.npy` files. Their
offsets must tile the array exactly, start to finish: any gap or overlap means a
row was written twice at one position or not at all.

*view* splits (`train_core`, `train_dev`) are index subsets of a packed split --
`build_inner_split.py` symlinks the `.npy` and keeps the ORIGINAL offsets so the
same bytes serve both. Their offsets are therefore full of gaps by construction
(train_core has 160, one per row that went to train_dev), and demanding
contiguity of them is simply the wrong test.

That wrong test fired once: it reported `train_core FAIL gap/overlap` on a
perfectly good cache and aborted stage 2 through `set -e`. What actually matters
for a view is the same guarantee minus the tiling: every row in bounds, and no
two rows claiming the same bytes.

Checks, per split:
  * index row count == the source JSONL row count      (nothing lost or doubled)
  * ids in the index match the JSONL, in order         (no reordering)
  * packed: offsets tile the array exactly from 0      (no gap, no overrun)
  * view:   every span inside the array, no two spans overlap
  * no all-zero rows                                   (a preallocated memmap
    starts zeroed, so an unwritten row is invisible except by this)

Exit code is nonzero if anything fails, so it can gate a training run.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent.parent


def _spans_ok(split: str, side: str, idx, off: str, ln: str, n_rows: int,
              view: bool) -> bool:
    """Offsets are sane for this split's mode. Returns True/False, prints why not."""
    ok = True
    if not view:
        # packed: the rows must tile [0, n_rows) with nothing left over.
        pos = 0
        for i in idx:
            if i[off] != pos:
                print(f"  {split:12s} FAIL {side} gap/overlap at row {i['id']} "
                      f"(offset {i[off]}, expected {pos})")
                return False
            pos += i[ln]
        if pos != n_rows:
            print(f"  {split:12s} FAIL {side} offsets end at {pos}, array is {n_rows}")
            ok = False
        return ok

    # view: bounds + pairwise disjointness. Sort by start so one pass suffices;
    # the index order is the JSONL order, which for a subset is ascending but is
    # not guaranteed to be, and an unsorted scan would miss a real overlap.
    spans = sorted((i[off], i[off] + i[ln], i["id"]) for i in idx)
    for s, e, rid in spans:
        if s < 0 or e > n_rows:
            print(f"  {split:12s} FAIL {side} row {rid} spans [{s},{e}) "
                  f"outside array of {n_rows}")
            return False
    for (s0, e0, id0), (s1, _e1, id1) in zip(spans, spans[1:]):
        if s1 < e0:
            print(f"  {split:12s} FAIL {side} rows {id0} and {id1} overlap "
                  f"([{s0},{e0}) vs starting {s1})")
            return False
    return ok


def check(split: str, cache: Path, data: Path) -> bool:
    try:
        idx = json.loads((cache / f"{split}_index.json").read_text())
    except FileNotFoundError:
        print(f"  {split:12s} MISSING index")
        return False
    rows = [json.loads(l) for l in (data / f"{split}.jsonl").read_text().splitlines() if l.strip()]
    ok = True

    if len(idx) != len(rows):
        print(f"  {split:12s} FAIL index {len(idx)} rows vs jsonl {len(rows)}")
        ok = False
    if [i["id"] for i in idx] != [r["id"] for r in rows]:
        print(f"  {split:12s} FAIL ids differ or are reordered")
        ok = False
    if not idx:
        print(f"  {split:12s} FAIL empty index")
        return False

    # A view is exactly a split whose arrays are symlinks into another split's.
    view = (cache / f"{split}_ligand.npy").is_symlink()

    for side, off, ln in (("ligand", "lo", "ll"), ("receptor", "ro", "rl")):
        arr = np.load(cache / f"{split}_{side}.npy", mmap_mode="r")
        if not _spans_ok(split, side, idx, off, ln, arr.shape[0], view):
            ok = False
        # a never-written row is all zeros; sample rather than scan 1.6 M tokens
        step = max(1, len(idx) // 200)
        for i in idx[::step]:
            if not np.any(arr[i[off]:i[off] + i[ln]]):
                print(f"  {split:12s} FAIL {side} row {i['id']} is all zeros (never written)")
                ok = False
                break
    if ok:
        kind = "view" if view else "packed"
        print(f"  {split:12s} OK  {len(idx)} rows ({kind})")
    return ok


def main() -> int:
    cache = HERE / "cache"
    data = HERE / "data"
    splits = sys.argv[1:] or [p.name[:-len("_index.json")]
                              for p in sorted(cache.glob("*_index.json"))]
    # A split named on the command line but missing its JSONL used to be dropped
    # by a generator filter, so `all()` ran over the remainder and still printed
    # CACHE OK. That is the exact failure this script exists to prevent, and it
    # fired once: the ppb2_* views were requested, silently skipped because their
    # JSONL is symlinked under a different name, and stage 1 trained on an
    # unverified cache. An EXPLICITLY requested split that cannot be checked is
    # now an error; only auto-discovered splits may be skipped.
    explicit = bool(sys.argv[1:])
    results = []
    for s in splits:
        if not (data / f"{s}.jsonl").exists():
            if explicit:
                print(f"  {s:12s} FAIL no data/{s}.jsonl -- cannot verify a "
                      f"split that was explicitly requested")
                results.append(False)
            else:
                print(f"  {s:12s} skipped (no JSONL; auto-discovered, not requested)")
            continue
        results.append(check(s, cache, data))
    allok = bool(results) and all(results)
    if not results:
        print("  nothing was verified")
    print("CACHE OK" if allok else "CACHE FAILED")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
