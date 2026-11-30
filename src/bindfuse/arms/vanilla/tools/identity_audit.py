#!/usr/bin/env python3
"""
Pairwise receptor sequence identity ACROSS splits: train vs val, train vs test,
and val vs test. The v2 split guarantees only EXACT receptor disjointness; this
asks the sharper question -- are there near-identical receptors (point mutants,
alternative constructs, close homologues) sitting on opposite sides?

Why val-vs-test matters: the checkpoint was selected on val and reported on test.
If the two halves share near-identical receptors, that selection is partly
informed by test-like data and the test number is optimistic.

  identity = matches / length of the SHORTER sequence, from a global alignment
             (conservative: a short construct fully contained in a long one
             scores 1.0, which is what we want to catch)

Writes results/run2/identity_cross_split.csv (every pair above --report).
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from Bio import Align

R = Path(__file__).resolve().parents[1]
C = R / "data/vanilla/consolidated"

ap = argparse.ArgumentParser()
ap.add_argument("--prefilter", type=float, default=0.25,
                help="5-mer containment below which a pair is not aligned at all")
ap.add_argument("--report", type=float, default=0.50, help="write pairs above this identity")
ap.add_argument("--flag", type=float, default=0.90, help="identity that counts as a leak")
a = ap.parse_args()

man = json.loads((C / "manifest.json").read_text())["records"]
val_old = set((C / "val_split.txt").read_text().split())

SPLITS = {
    "train": [r["id"] for r in man if r["id"] not in val_old],
    "val":   sorted(set((C / "val_split_v2.txt").read_text().split())),
    "test":  sorted(set((C / "test_split_v2.txt").read_text().split())),
}

AA = "ARNDCQEGHILKMFPSTWYVXBZUO-"
def seq_of(sid):
    z = np.load(C / "msa" / f"{sid}_0.npz", allow_pickle=True)
    s = z["sequences"][0]
    v = z["residues"]["res_type"][s["res_start"]:s["res_end"]].astype(int)
    return "".join(AA[i] if i < len(AA) else "X" for i in v)

# receptor hash -> (sequence, [sample_ids])
REC, MEMBERS = {}, {}
for sp, ids in SPLITS.items():
    MEMBERS[sp] = {}
    for i in ids:
        try:
            s = seq_of(i)
        except Exception:
            continue
        h = hashlib.md5(s.encode()).hexdigest()[:12]
        REC[h] = s
        MEMBERS[sp].setdefault(h, []).append(i)
    print(f"{sp}: {len(ids)} rows, {len(MEMBERS[sp])} unique receptors")

def kmers(s, k=5):
    return set(s[i:i+k] for i in range(len(s)-k+1))
K = {h: kmers(s) for h, s in REC.items()}

al = Align.PairwiseAligner(mode="global", match_score=1, mismatch_score=0,
                           open_gap_score=-1, extend_gap_score=-0.5)

def identity(h1, h2):
    s1, s2 = REC[h1], REC[h2]
    aln = al.align(s1, s2)[0]
    m = sum(1 for x, y in zip(*[str(r) for r in [aln[0], aln[1]]]) if x == y and x != "-")
    return m / min(len(s1), len(s2))

rows = []
for A, B in (("train", "val"), ("train", "test"), ("val", "test")):
    ha, hb = list(MEMBERS[A]), list(MEMBERS[B])
    cand = []
    for x in ha:
        kx = K[x]
        for y in hb:
            if x == y:
                cand.append((x, y, 1.0)); continue
            ky = K[y]
            c = len(kx & ky) / max(1, min(len(kx), len(ky)))
            if c >= a.prefilter:
                cand.append((x, y, c))
    print(f"{A} vs {B}: {len(ha)}x{len(hb)} pairs, {len(cand)} aligned after prefilter")
    for x, y, c in cand:
        idt = 1.0 if x == y else identity(x, y)
        if idt >= a.report:
            rows.append(dict(pair=f"{A}-{B}", rec_a=x, rec_b=y, identity=idt,
                             kmer=c, n_rows_a=len(MEMBERS[A][x]), n_rows_b=len(MEMBERS[B][y]),
                             len_a=len(REC[x]), len_b=len(REC[y])))

D = pd.DataFrame(rows).sort_values("identity", ascending=False)
out = R / "results/run2/identity_cross_split.csv"
D.to_csv(out, index=False)
print(f"\nwrote {out}  ({len(D)} pairs >= {a.report:.2f} identity)")

print(f"\n{'comparison':14s} {'pairs>=90%':>11s} {'max id':>8s}  rows affected on the 2nd split")
for p in ("train-val", "train-test", "val-test"):
    d = D[D.pair == p]
    hi = d[d.identity >= a.flag]
    B = p.split("-")[1]
    affected = sorted(set(i for h in hi.rec_b for i in MEMBERS[B][h]))
    mx = f"{d.identity.max():.3f}" if len(d) else "--"
    print(f"{p:14s} {len(hi):>11d} {mx:>8s}  {len(affected)} of {len(SPLITS[B])} {B} rows")
    if len(hi):
        pd.Series(affected).to_csv(R / f"results/run2/leak90_{p}_{B}_rows.csv",
                                   index=False, header=["sample_id"])
        print(f"    -> results/run2/leak90_{p}_{B}_rows.csv")
    for _, r in hi.head(8).iterrows():
        print(f"      {r.identity:.3f}  {r.rec_a} ({r.len_a}aa, {r.n_rows_a} rows) "
              f"~ {r.rec_b} ({r.len_b}aa, {r.n_rows_b} rows)")
