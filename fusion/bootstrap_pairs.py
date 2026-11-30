#!/usr/bin/env python3
"""Same paired assay-level bootstrap, but on PAIR ACCURACY -- 2958 comparisons
instead of 670 rows, so potentially better powered than the correlation."""
import json, sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path("/home/nilsbeham/boltz_finetune/run_003_arch_verify")
man = json.loads((ROOT/"data/vanilla/consolidated/manifest.json").read_text())["records"]
assay = {r["id"]:(r.get("affinity") or {}).get("assay_id") for r in man}
def load(csv):
    d=pd.read_csv(csv); d["assay"]=d.sample_id.map(assay); d=d[d.assay.notna()]
    return d[d.groupby("assay").affinity_pred.transform("size")>=2].set_index("sample_id")
def pairs_by_assay(d):
    out={}
    for a,g in d.groupby("assay"):
        p,t=g.affinity_pred.values,g.affinity_target.values
        r=[(np.sign(t[i]-t[j])==np.sign(p[i]-p[j]))
           for i,j in itertools.combinations(range(len(g)),2) if t[i]!=t[j]]
        if r: out[a]=np.array(r,dtype=float)
    return out
A,B=load(sys.argv[1]),load(sys.argv[2])
c=A.index.intersection(B.index); A,B=A.loc[c],B.loc[c]
pa,pb=pairs_by_assay(A),pairs_by_assay(B)
keys=[k for k in pa if k in pb]
accA=np.concatenate([pa[k] for k in keys]).mean()
accB=np.concatenate([pb[k] for k in keys]).mean()
print(f"assays {len(keys)}, comparisons {sum(len(pa[k]) for k in keys)}")
print(f"  A pair accuracy {100*accA:.2f}%\n  B pair accuracy {100*accB:.2f}%")
print(f"  observed difference {100*(accB-accA):+.2f} points\n")
rng=np.random.default_rng(0); d=[]
for _ in range(8000):
    pick=rng.choice(keys,size=len(keys),replace=True)
    d.append(np.concatenate([pb[k] for k in pick]).mean()
             - np.concatenate([pa[k] for k in pick]).mean())
d=np.array(d); lo,hi=np.percentile(d,[2.5,97.5])
print(f"bootstrap ({len(d)} resamples of assays):")
print(f"  mean {100*d.mean():+.2f} pts   95% CI [{100*lo:+.2f}, {100*hi:+.2f}]   P(B>A) {100*(d>0).mean():.1f}%")
print(f"  -> {'DISTINGUISHABLE' if lo>0 or hi<0 else 'NOT distinguishable'} from zero")
