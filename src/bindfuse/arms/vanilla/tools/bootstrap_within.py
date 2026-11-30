#!/usr/bin/env python3
"""
Paired bootstrap on the within-assay ranking correlation.

The screen's headline is vanilla 0.169 -> best arm 0.199. With only 670 val
rows in multi-row assays, +0.030 could easily be noise, and recommending a
final configuration on an indistinguishable difference would be wrong.

Resamples ASSAYS (not rows) with replacement, because rows inside an assay are
not independent -- they share a receptor and a measurement protocol. Both models
are scored on the SAME resampled assays each iteration, so the comparison is
paired and the shared sampling noise cancels.
"""
import json, sys, glob
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/home/nilsbeham/boltz_finetune/run_003_arch_verify")
man = json.loads((ROOT / "data/vanilla/consolidated/manifest.json").read_text())["records"]
assay = {r["id"]: (r.get("affinity") or {}).get("assay_id") for r in man}

def load(csv):
    d = pd.read_csv(csv); d["assay"] = d.sample_id.map(assay)
    d = d[d.assay.notna()]
    n = d.groupby("assay").affinity_pred.transform("size")
    return d[n >= 2].set_index("sample_id")

def within_r(d):
    if len(d) < 3: return np.nan
    pw = d.affinity_pred - d.groupby("assay").affinity_pred.transform("mean")
    tw = d.affinity_target - d.groupby("assay").affinity_target.transform("mean")
    if pw.std() < 1e-9 or tw.std() < 1e-9: return np.nan
    return np.corrcoef(pw, tw)[0, 1]

a_csv, b_csv = sys.argv[1], sys.argv[2]
A, B = load(a_csv), load(b_csv)
common = A.index.intersection(B.index)
A, B = A.loc[common], B.loc[common]
print(f"paired on {len(common)} rows, {A.assay.nunique()} assays")
print(f"  A = {Path(a_csv).parent.parent.parent.name:24s} within-r {within_r(A):.4f}")
print(f"  B = {Path(b_csv).parent.parent.parent.name:24s} within-r {within_r(B):.4f}")
print(f"  observed difference  B - A = {within_r(B) - within_r(A):+.4f}\n")

assays = A.assay.unique()
rng = np.random.default_rng(0)
diffs = []
for _ in range(4000):
    pick = rng.choice(assays, size=len(assays), replace=True)
    # rebuild with duplicated assays kept distinct so group means stay correct
    ia, ib = [], []
    for k, s in enumerate(pick):
        sub = A.index[A.assay == s]
        ia.append(pd.DataFrame({"assay": f"{s}#{k}",
                                "affinity_pred": A.loc[sub].affinity_pred.values,
                                "affinity_target": A.loc[sub].affinity_target.values}))
        ib.append(pd.DataFrame({"assay": f"{s}#{k}",
                                "affinity_pred": B.loc[sub].affinity_pred.values,
                                "affinity_target": B.loc[sub].affinity_target.values}))
    d = within_r(pd.concat(ib)) - within_r(pd.concat(ia))
    if np.isfinite(d): diffs.append(d)
diffs = np.array(diffs)
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"bootstrap over {len(diffs)} resamples of assays:")
print(f"  mean difference   {diffs.mean():+.4f}")
print(f"  95% CI            [{lo:+.4f}, {hi:+.4f}]")
print(f"  P(B > A)          {100*(diffs > 0).mean():.1f}%")
print(f"\n  -> {'DISTINGUISHABLE from zero' if lo > 0 else 'NOT distinguishable from zero'}")
