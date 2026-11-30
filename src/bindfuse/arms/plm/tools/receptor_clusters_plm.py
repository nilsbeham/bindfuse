#!/usr/bin/env python3
"""receptor_clusters.py -- cluster every receptor in the project at 90 % identity.

Why this file exists
--------------------
The methods describe receptors grouped at 90 % identity with whole groups moved
to evaluation or training as a unit. The shipped `seq_cluster_90` column does
NOT do that: every distinct peptide_seq maps to exactly one of its ids while a
single receptor sequence spans up to 186 of them, i.e. it clusters peptides.

So the receptor grouping is computed here, once, as a pure function of the
receptor sequences -- independent of any split -- and written out for
build_vanilla.py to use as the indivisible unit of assignment.

Method: 5-mer containment prefilter (two sequences at >= 90 % identity share
nearly all k-mers, so this is lossless in practice and removes ~99.8 % of pairs),
then global Needleman-Wunsch with BLOSUM62 on the survivors. Identity is
matches / length of the shorter sequence, the mmseqs/cd-hit convention.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices

K, PREFILTER = 5, 0.30


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", required=True, type=Path)
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    D = args.csv_dir
    A = pd.concat([pd.read_csv(D / f) for f in
                   ("eval1_canonical.csv", "eval2_ncaa.csv", "train_residue.csv", "train_canonical_plm.csv")],
                  ignore_index=True)
    seqs = sorted({s for s in A.receptor_seq.dropna() if isinstance(s, str) and len(s) >= K})
    print(f"{len(seqs)} distinct receptor sequences")

    km = {s: {s[i:i + K] for i in range(len(s) - K + 1)} for s in seqs}
    aligner = Align.PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score, aligner.extend_gap_score, aligner.mode = -11, -1, "global"

    parent = {s: s for s in seqs}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges = 0
    for a in range(len(seqs)):
        sa, ka = seqs[a], km[seqs[a]]
        for b in range(a + 1, len(seqs)):
            sb, kb = seqs[b], km[seqs[b]]
            if not ka or not kb or len(ka & kb) / min(len(ka), len(kb)) < PREFILTER:
                continue
            aln = aligner.align(sa, sb)[0]
            match = sum(1 for x, y in zip(aln[0], aln[1]) if x == y and x != "-")
            if match / min(len(sa), len(sb)) >= args.threshold:
                ra, rb = find(sa), find(sb)
                if ra != rb:
                    parent[ra] = rb
                edges += 1
        if a % 200 == 0:
            print(f"  {a}/{len(seqs)}", flush=True)

    roots, out = {}, {}
    for s in seqs:
        r = find(s)
        out[s] = roots.setdefault(r, f"rc{len(roots):04d}")
    sizes = pd.Series(list(out.values())).value_counts()
    print(f"\n{edges} pairs at >= {args.threshold:.0%} identity")
    print(f"{len(roots)} receptor clusters; largest {int(sizes.iloc[0])} sequences, "
          f"{int((sizes == 1).sum())} singletons")
    args.out.write_text(json.dumps(out, indent=0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
