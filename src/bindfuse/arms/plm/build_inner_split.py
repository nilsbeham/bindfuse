#!/usr/bin/env python3
"""build_inner_split.py -- carve a selection set out of TRAIN, so val stays clean.

The problem this solves: early stopping and checkpoint selection have to happen
against something, and using `val` for it makes val's predictions optimistically
biased -- measured at within_r +0.15 on val versus ~0.00 on test. Since val is
earmarked for training the stacking MLP, that bias would be fed straight into the
ensemble weights.

Splitting val in two was the obvious fix and the wrong one: val is small and the
MLP needs the rows. Carving the selection set out of TRAIN costs ~15 % of
training data and leaves all 615 three-way val rows untouched.

It is also a BETTER selection signal, which was not the goal but is the result.
Measured:

    val                     699 rows, 1385 comparable pairs, median spread 0.25
    252 rows from train     252 rows, 5009 comparable pairs, median spread 1.21

Train's assays are far denser and its labels far more spread out, so a dev set a
third the size gives 3.6x the comparisons. This also explains why val and test
disagreed at zero-shot on within-assay ranking (0.477 vs 0.551, opposite sides of
chance): val is thin enough there that the metric is noise-dominated.

Split is by RECEPTOR CLUSTER at 90 % identity, so the dev set shares no near-
identical receptor with the core -- otherwise early stopping is reading rows the
model effectively trained on.

Writes index views, not copies: the `.npy` embedding arrays are symlinked and the
offsets in the index still address the same memmap, so this costs no disk and no
recompute.
"""
from __future__ import annotations
import argparse, json, random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-target", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", type=Path, default=HERE / "cache")
    a = ap.parse_args()

    clusters = json.loads((HERE / "data/receptor_clusters_90.json").read_text())
    rows = [json.loads(l) for l in (HERE / "data/train.jsonl").read_text().splitlines() if l.strip()]
    index = json.loads((a.cache / "train_index.json").read_text())
    assert len(index) == len(rows) and all(i["id"] == r["id"] for i, r in zip(index, rows)), \
        "cache index and train.jsonl are out of sync -- rebuild the cache"

    by = defaultdict(list)
    for pos, r in enumerate(rows):
        # An unmapped receptor becomes its own cluster: it cannot be shown to be
        # distinct from anything, so it must not be allowed to join a group.
        by[clusters.get(r["receptor"], f"UNMAPPED::{r['id']}")].append(pos)

    order = sorted(by)
    random.Random(a.seed).shuffle(order)
    dev, taken = [], set()
    for k in order:
        if len(dev) >= a.dev_target:
            break
        dev += by[k]
        taken.add(k)
    core = [p for k in by if k not in taken for p in by[k]]
    assert not (set(core) & set(dev)) and len(core) + len(dev) == len(rows)

    dev_seqs = {rows[p]["receptor"] for p in dev}
    assert not (dev_seqs & {rows[p]["receptor"] for p in core}), "exact receptor straddle"

    for name, sel in (("train_core", core), ("train_dev", dev)):
        (a.cache / f"{name}_index.json").write_text(
            json.dumps([index[p] for p in sorted(sel)]))
        for side in ("ligand", "receptor"):
            link = a.cache / f"{name}_{side}.npy"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(f"train_{side}.npy")
        (HERE / f"data/{name}.jsonl").write_text(
            "".join(json.dumps(rows[p]) + "\n" for p in sorted(sel)))
        n_assay = len({rows[p]["assay_id"] for p in sel})
        print(f"  {name:11s} {len(sel):5d} rows, {n_assay} assays")
    print(f"  split by receptor cluster: {len(taken)} clusters to dev, "
          f"{len(by)-len(taken)} to core")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
