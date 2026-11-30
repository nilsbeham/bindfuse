#!/usr/bin/env python3
"""ppb_overlap.py -- how much of ppb_affinity is near-identical to OUR val/test?

Exact string matching said 1.1 % of our val rows share a receptor with
ppb_affinity. That is a LOWER BOUND and a weak one: a construct differing by a
purification tag, a few disordered termini, or a point mutation counts as a miss
while being the same protein to a PLM. This measures it properly, at 90 %
identity -- the same threshold and the same aligner settings the project uses for
its own receptor clusters.

Method: 5-mer containment prefilter via an inverted index (a pair at >=90 %
identity shares nearly all k-mers, so this is lossless in practice and removes
almost every pair), then global Needleman-Wunsch with BLOSUM62 on the survivors.
Identity = matches / length of the shorter sequence, the mmseqs/cd-hit
convention.

Output: the list of ppb_affinity row indices that would have to be dropped before
retraining, so the retrained head is naive to our evaluation receptors.
"""
from __future__ import annotations
import json, os, sys
from collections import defaultdict
from pathlib import Path

ISO = Path("/home/nilsbeham/ppiseq_iso_2026-08-05")
os.environ.setdefault("HF_HOME", str(ISO / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(ISO / "ppiseq_src"))

import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices
from datasets import load_dataset

K, PREFILTER, THRESH = 5, 0.30, 0.90
HERE = Path(__file__).parent.parent


def chains(s):
    return [c.strip() for c in str(s).split(",") if c.strip()]


def main() -> int:
    tr, va, te = load_dataset("proteinea/ppb_affinity", "filtered",
                              split=["train", "validation", "test"],
                              trust_remote_code=True)
    ours = set()
    for split in ("val", "test"):
        for l in (HERE / f"data/{split}.jsonl").read_text().splitlines():
            if l.strip():
                ours.add(json.loads(l)["receptor"])
    ours = sorted(ours)
    print(f"our val+test receptors: {len(ours)}", flush=True)

    # inverted index over ppb chains
    ppb_rows = []      # (split, row_idx, [chains])
    for name, ds in (("train", tr), ("validation", va), ("test", te)):
        for i in range(len(ds)):
            ppb_rows.append((name, i,
                             chains(ds[i]["Receptor Sequences"]) + chains(ds[i]["Ligand Sequences"])))
    uniq = sorted({c for _, _, cs in ppb_rows for c in cs if len(c) >= K})
    print(f"ppb_affinity: {len(ppb_rows)} rows, {len(uniq)} distinct chains", flush=True)

    inv = defaultdict(set)
    for j, c in enumerate(uniq):
        for i in range(len(c) - K + 1):
            inv[c[i:i + K]].add(j)
    kmc = [len({c[i:i + K] for i in range(len(c) - K + 1)}) for c in uniq]

    aligner = Align.PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score, aligner.extend_gap_score, aligner.mode = -11, -1, "global"

    hits = set()          # indices into `uniq` that are >=90% identical to one of ours
    for n, q in enumerate(ours):
        kq = {q[i:i + K] for i in range(len(q) - K + 1)}
        if not kq:
            continue
        cnt = defaultdict(int)
        for km in kq:
            for j in inv.get(km, ()):
                cnt[j] += 1
        for j, shared in cnt.items():
            if j in hits:
                continue
            if shared / min(len(kq), kmc[j]) < PREFILTER:
                continue
            s = uniq[j]
            aln = aligner.align(q, s)[0]
            m = sum(1 for x, y in zip(aln[0], aln[1]) if x == y and x != "-")
            if m / min(len(q), len(s)) >= THRESH:
                hits.add(j)
        if (n + 1) % 100 == 0:
            print(f"  {n+1}/{len(ours)}  {len(hits)} ppb chains flagged", flush=True)

    hitseq = {uniq[j] for j in hits}
    drop = defaultdict(list)
    for name, i, cs in ppb_rows:
        if any(c in hitseq for c in cs):
            drop[name].append(i)
    tot = {"train": len(tr), "validation": len(va), "test": len(te)}
    print(f"\n{len(hits)} of {len(uniq)} ppb chains are >={THRESH:.0%} identical to one of our "
          f"val/test receptors")
    for k in ("train", "validation", "test"):
        print(f"  ppb {k:11s}: drop {len(drop[k]):4d} of {tot[k]:4d} rows "
              f"({len(drop[k])/tot[k]:.1%})")
    (HERE / "data/ppb_leak_rows.json").write_text(json.dumps({k: v for k, v in drop.items()}))
    print(f"\nwrote data/ppb_leak_rows.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
