#!/usr/bin/env python3
"""INDEPENDENT leakage audit of the actual training .pt.

Deliberately shares no code with build_deleaked_split_v4.py: it reads the graph
ids out of the dataset that will really be trained on, re-parses SEQRES, and
re-runs every chain x receptor alignment, evaluating BOTH exclusion clauses over
ALL pairs. This is the number that matters -- everything else is upstream of it.
"""
import sys, json, gzip, collections
from pathlib import Path
from multiprocessing import Pool
import torch, parasail

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gems_src"))
import gems_compat  # noqa: F401
from Dataset import PDBbind_Dataset  # noqa: F401

MIN_LEN, NEAR_ID, NEAR_ALN, THRESH = 50, 0.80, 10, 0.30
OURS = None

def init(o):
    global OURS; OURS = o

def worst(seq):
    mil, near, top = 0.0, False, 0.0
    for o in OURS:
        r = parasail.sw_stats_striped_16(seq, o, 11, 1, parasail.blosum62)
        if r.matches <= 0: continue
        ml = min(len(seq), len(o)); v = r.matches / ml
        if ml >= MIN_LEN: mil = max(mil, v)
        if v >= NEAR_ID and r.length >= NEAR_ALN: near = True
        top = max(top, v)
    return mil, near, top

if __name__ == "__main__":
    pt = sys.argv[1]; seqres = sys.argv[2]
    ds = torch.load(pt, weights_only=False)
    ids = sorted({str(g.id).split("_")[0].lower() for g in ds.input_data.values()})
    print(f"training file: {pt}\n  graphs {len(ds.input_data)}  unique codes {len(ids)}")
    ours = json.load(open(ROOT / "data/our_receptors.json"))["all"]
    want = set(ids)
    seqs = collections.defaultdict(list)
    with gzip.open(seqres, "rt") as f:
        code, prot = None, False
        for line in f:
            if line.startswith(">"):
                code = line[1:].split()[0].split("_")[0].lower(); prot = "mol:protein" in line
            elif code in want and prot and line.strip():
                seqs[code].append(line.strip())
    chains = sorted({c for v in seqs.values() for c in v if len(c) >= 5})
    print(f"  codes with protein SEQRES {len(seqs)}  unique chains {len(chains)}  "
          f"-> {len(chains)*len(ours):,} alignments")
    with Pool(26, initializer=init, initargs=(ours,)) as p:
        res = dict(zip(chains, p.map(worst, chains, chunksize=8)))
    viol, mx, mxtop = [], 0.0, 0.0
    for code, chs in seqs.items():
        mil = max((res[c][0] for c in chs if c in res), default=0.0)
        near = any(res[c][1] for c in chs if c in res)
        mxtop = max(mxtop, max((res[c][2] for c in chs if c in res), default=0.0))
        mx = max(mx, mil)
        if mil >= THRESH or near:
            viol.append((code, round(mil, 4), near))
    unscreened = sorted(want - set(seqs))
    print(f"\n  VIOLATIONS (id>={THRESH} at min_len>={MIN_LEN}, or near-identical short hit): {len(viol)}")
    if viol: print("   ", viol[:20])
    print(f"  max identity over pairs with min_len>={MIN_LEN} : {mx:.4f}   (must be < {THRESH})")
    print(f"  max identity over ALL pairs incl. short         : {mxtop:.4f}   (unguarded regime, informational)")
    print(f"  codes with no protein SEQRES (unscreened)       : {len(unscreened)} {unscreened}")
    print("\nRESULT:", "CLEAN - training file satisfies the rule" if not viol and not unscreened
          else "LEAKAGE PRESENT")
    sys.exit(0 if (not viol and not unscreened) else 1)
