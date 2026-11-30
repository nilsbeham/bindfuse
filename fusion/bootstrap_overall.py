#!/usr/bin/env python3
"""
Paired bootstrap on the PROJECT'S METRIC: Pearson correlation between predicted
and experimental affinity across all validation rows, assay ignored.

Resamples ASSAYS with replacement rather than rows, because rows sharing an
assay share a receptor and a measurement protocol and are not independent.
Both models are scored on the same resample each iteration, so the shared
sampling noise cancels and the comparison is paired.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R=Path("/home/nilsbeham/boltz_finetune/run_003_arch_verify")
man=json.loads((R/"data/vanilla/consolidated/manifest.json").read_text())["records"]
assay={r["id"]:(r.get("affinity") or {}).get("assay_id") for r in man}
def load(c):
    d=pd.read_csv(c); d["assay"]=d.sample_id.map(assay).fillna("__none__")
    return d.set_index("sample_id")
A,B=load(sys.argv[1]),load(sys.argv[2])
k=A.index.intersection(B.index); A,B=A.loc[k],B.loc[k]
r=lambda d: np.corrcoef(d.affinity_pred,d.affinity_target)[0,1]
mae=lambda d: float((d.affinity_pred-d.affinity_target).abs().mean())
print(f"paired on {len(k)} rows / {A.assay.nunique()} assays")
print(f"  A  r={r(A):+.4f}  MAE={mae(A):.3f}   {sys.argv[1].split('/')[0]}")
print(f"  B  r={r(B):+.4f}  MAE={mae(B):.3f}   {sys.argv[2].split('/')[0]}")
print(f"  observed  dr = {r(B)-r(A):+.4f}\n")
groups={a:idx.values for a,idx in A.groupby("assay").groups.items()}
keys=list(groups); rng=np.random.default_rng(0); d=[]
for _ in range(4000):
    pick=np.concatenate([groups[keys[i]] for i in rng.integers(0,len(keys),len(keys))])
    d.append(r(B.loc[pick])-r(A.loc[pick]))
d=np.array(d); d=d[np.isfinite(d)]; lo,hi=np.percentile(d,[2.5,97.5])
print(f"bootstrap ({len(d)} resamples of assays):")
print(f"  mean dr  {d.mean():+.4f}    95% CI [{lo:+.4f}, {hi:+.4f}]    P(B>A) {100*(d>0).mean():.1f}%")
print(f"  -> {'DISTINGUISHABLE from zero' if lo>0 or hi<0 else 'NOT distinguishable from zero'}")
