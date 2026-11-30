#!/usr/bin/env python3
"""enforce_identity.py -- make the splits obey the 90 % receptor-identity rule.

The methods text says receptors were grouped at 90 % identity and whole groups
moved to evaluation or training as a unit. The shipped `seq_cluster_90` column
does not implement that -- it clusters PEPTIDES (every distinct peptide_seq maps
to exactly one id; one receptor sequence spans up to 186 of them) -- so the rule
has to be enforced by aligning receptors directly.

Builds the graph of receptor pairs at >= 90 % identity across the whole dataset,
takes connected components, and reports every component that straddles two
splits together with the rows it would cost to resolve.

Resolution policy, applied by --apply:
  * component spans train and an eval set -> the eval set keeps it, the train
    rows are dropped. Evaluation integrity is the scarce thing; train is bigger.
  * component spans val and test only     -> whole component goes to whichever
    side already holds more of its rows, ties to val.
"""
from __future__ import annotations
import argparse, json, pickle
from collections import defaultdict
from pathlib import Path

import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices

K, PREFILTER = 5, 0.30


def kmers(s): return {s[i:i + K] for i in range(len(s) - K + 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--csv-dir", required=True, type=Path)
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    C = args.data / "consolidated"
    m = json.loads((C / "manifest.json").read_text())["records"]
    t = json.loads((C / "manifest_test.json").read_text())["records"]
    vs = set((C / "val_split.txt").read_text().split())
    D = args.csv_dir
    A = pd.concat([pd.read_csv(D / "eval1_canonical.csv"),
                   pd.read_csv(D / "eval2_ncaa.csv"),
                   pd.read_csv(D / "train_residue.csv")],
                  ignore_index=True).set_index("dataset_row_id")
    split_of = {}
    for r in m:
        split_of[r["id"]] = "val" if r["id"] in vs else "train"
    for r in t:
        split_of[r["id"]] = "test"

    rec_of = {i: A.loc[i].receptor_seq for i in split_of}
    by_rec = defaultdict(list)
    for i, s in rec_of.items():
        by_rec[s].append(i)

    seqs = [s for s in by_rec if isinstance(s, str) and len(s) >= K]
    km = {s: kmers(s) for s in seqs}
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
        for b in range(a + 1, len(seqs)):
            sa, sb = seqs[a], seqs[b]
            ka, kb = km[sa], km[sb]
            if not ka or not kb:
                continue
            if len(ka & kb) / min(len(ka), len(kb)) < PREFILTER:
                continue
            aln = aligner.align(sa, sb)[0]
            match = sum(1 for x, y in zip(aln[0], aln[1]) if x == y and x != "-")
            if match / min(len(sa), len(sb)) >= args.threshold:
                ra, rb = find(sa), find(sb)
                if ra != rb:
                    parent[ra] = rb
                edges += 1
        if a % 200 == 0:
            print(f"  {a}/{len(seqs)} receptors", flush=True)

    comps = defaultdict(list)
    for s in seqs:
        comps[find(s)].extend(by_rec[s])

    report, cost = [], defaultdict(int)
    for root, ids in comps.items():
        c = defaultdict(int)
        for i in ids:
            c[split_of[i]] += 1
        if len(c) < 2:
            continue
        if "train" in c and ("val" in c or "test" in c):
            action = f"drop {c['train']} train rows"
            cost["train_dropped"] += c["train"]
            if "val" in c and "test" in c:
                keep = "val" if c["val"] >= c["test"] else "test"
                move = "test" if keep == "val" else "val"
                action += f"; move {c[move]} {move} rows -> {keep}"
                cost[f"moved_to_{keep}"] += c[move]
        else:
            keep = "val" if c.get("val", 0) >= c.get("test", 0) else "test"
            move = "test" if keep == "val" else "val"
            action = f"move {c[move]} {move} rows -> {keep}"
            cost[f"moved_to_{keep}"] += c[move]
        report.append({"counts": dict(c), "action": action,
                       "n_receptors": len({rec_of[i] for i in ids}),
                       "ids": ids})

    print(f"\n{edges} receptor pairs at >= {args.threshold:.0%} identity")
    print(f"{len(report)} identity groups straddle two splits:\n")
    for r in sorted(report, key=lambda x: -sum(x["counts"].values())):
        print(f"  {str(r['counts']):45s} {r['n_receptors']:2d} receptors -> {r['action']}")
    print(f"\ntotal cost: {dict(cost)}")
    args.out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
