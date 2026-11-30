#!/usr/bin/env python3
"""Report both models on the rebalanced held-out splits (fresh runs only)."""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
C=Path("data/vanilla/consolidated")
meta={}
for mf in ("manifest_val_v2.json","manifest_test_v2.json"):
    for r in json.loads((C/mf).read_text())["records"]:
        a=r["affinity"]; meta[r["id"]]=(a["value"],a["mw"],a["assay_id"])
def load(d):
    x=pd.read_csv(f"{d}/validation_predictions/val_predictions_epoch_0.csv").set_index("sample_id")
    x["mw"]=[meta[i][1] for i in x.index]; x["assay"]=[meta[i][2] for i in x.index]
    return x
r=lambda a,b: stats.pearsonr(a,b)[0]
def within(d,c="affinity_pred",nb=8):
    d=d.copy(); d["b"]=pd.qcut(d.mw,nb,labels=False,duplicates="drop"); a,b=[],[]
    for _,g in d.groupby("b"): a+=list(g[c]-g[c].mean()); b+=list(g.affinity_target-g.affinity_target.mean())
    return r(np.array(a),np.array(b))
def block(tag,dv,df):
    k=dv.index.intersection(df.index); dv,df=dv.loc[k],df.loc[k]; y=dv.affinity_target
    print(f"\n=== {tag}   n={len(k)}  {dv.assay.nunique()} assays  corr(MW,affinity) {r(dv.mw,y):+.3f} ===")
    print(f"{'':14s} {'overall r':>10s} {'within MW':>10s} {'MAE':>8s}")
    for nm,d in (("vanilla",dv),("fine-tuned",df)):
        print(f"{nm:14s} {r(d.affinity_pred,y):10.3f} {within(d):10.3f} {float((d.affinity_pred-y).abs().mean()):8.3f}")
    g={a:i.values for a,i in dv.groupby("assay").groups.items()}; ks=list(g); rng=np.random.default_rng(0)
    do,dw=[],[]
    for _ in range(4000):
        p=np.concatenate([g[ks[i]] for i in rng.integers(0,len(ks),len(ks))])
        do.append(r(df.affinity_pred.loc[p],y.loc[p])-r(dv.affinity_pred.loc[p],y.loc[p]))
        dw.append(within(df.loc[p])-within(dv.loc[p]))
    for nm,a in (("overall",np.array(do)),("within MW",np.array(dw))):
        a=a[np.isfinite(a)]; lo,hi=np.percentile(a,[2.5,97.5])
        print(f"  delta {nm:10s} {a.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  P {100*(a>0).mean():.1f}%")
TV,TF=load("ckpt_test_v2_vanilla"),load("ckpt_test_v2_finetuned")
VV,VF=load("ckpt_val_v2_vanilla"), load("ckpt_val_v2_finetuned")
block("REBALANCED TEST",TV,TF); block("REBALANCED VAL",VV,VF)
block("BOTH POOLED",pd.concat([TV,VV]),pd.concat([TF,VF]))
