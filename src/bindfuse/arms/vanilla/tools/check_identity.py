#!/usr/bin/env python3
"""check_identity.py -- verify the split holds at the 90 % sequence-identity level.

The dataset ships a `seq_cluster_90` column, but it clusters PEPTIDES, not
receptors: every distinct peptide_seq maps to exactly one cluster id, while a
single receptor sequence spans up to 186 of them. So the receptor rule in the
methods text ("receptors grouped at 90 % identity, whole groups moved as a
unit") cannot be checked from that column -- it has to be aligned.

Method
------
All-vs-all between splits would be ~380k alignments. Since two sequences at
>= 90 % identity necessarily share almost all of their k-mers, a 5-mer
containment prefilter removes the unrelated pairs at negligible cost, and only
the survivors are aligned properly (global Needleman-Wunsch, BLOSUM62).

Identity is reported as matches / length of the shorter sequence, which is the
convention mmseqs/cd-hit use when they say "90 % identity".
"""
from __future__ import annotations
import argparse, itertools, json, pickle, sys
from pathlib import Path

from Bio import Align
from Bio.Align import substitution_matrices

K = 5
PREFILTER = 0.30      # 5-mer containment; two seqs at 90 % id sit far above this


def kmers(s: str) -> set:
    return {s[i:i + K] for i in range(len(s) - K + 1)}


def identity(a: str, b: str, aligner) -> float:
    aln = aligner.align(a, b)[0]
    ta, tb = aln[0], aln[1]
    match = sum(1 for x, y in zip(ta, tb) if x == y and x != "-")
    return match / min(len(a), len(b))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recs", required=True, type=Path)
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    recs = pickle.load(args.recs.open("rb"))
    aligner = Align.PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score, aligner.extend_gap_score = -11, -1
    aligner.mode = "global"

    km = {k: {s: kmers(s) for s in v if len(s) >= K} for k, v in recs.items()}
    hits = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        pairs, checked, found = 0, 0, []
        for sa, ka in km[a].items():
            for sb, kb in km[b].items():
                pairs += 1
                if not ka or not kb:
                    continue
                cont = len(ka & kb) / min(len(ka), len(kb))
                if cont < PREFILTER:
                    continue
                checked += 1
                pid = identity(sa, sb, aligner)
                if pid >= args.threshold:
                    found.append((round(pid, 4), len(sa), len(sb), sa[:40], sb[:40]))
        hits[f"{a}|{b}"] = found
        print(f"{a:5s} vs {b:5s}: {pairs} pairs, {checked} aligned after prefilter, "
              f"{len(found)} receptor pairs at >= {args.threshold:.0%} identity", flush=True)
    args.out.write_text(json.dumps(hits, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
