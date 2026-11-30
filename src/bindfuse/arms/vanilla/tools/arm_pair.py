#!/usr/bin/env python3
"""OUR ep4 (Pose-A embeddings) vs THEIR ep13 (residue arm) on shared complexes."""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from numpy.random import default_rng

R = Path(__file__).resolve().parents[1]
J = pd.read_csv(R / "results/run2/cross_arm_joined.csv").set_index("sample_id")
CY = pd.read_csv(R / "results/run2/test_v2_cyclic_flags.csv").set_index("sample_id")
J = J.join(CY[["cyclic", "ss_macro", "max_ring"]])
J["assay_id"] = J.assay_id.fillna("NA").astype(str)
A, B, y = J.poseA_ep4.values, J.res_ep13.values, J.affinity_target.values
r = lambda a, b: stats.pearsonr(a, b)[0]
z = lambda v: (v - v.mean()) / v.std()

print(f"shared complexes: {len(J)}   cyclic {int(J.cyclic.sum())}  linear {int((~J.cyclic).sum())}\n")
print("=" * 74)
print("A. AGREEMENT  ours ep4  vs  theirs ep13")
print("=" * 74)
print(f"  r(pred_A, pred_B) = {r(A,B):+.3f}    rho = {stats.spearmanr(A,B)[0]:+.3f}")
print(f"  shared variance   = {100*r(A,B)**2:.0f}%   -> {100-100*r(A,B)**2:.0f}% of each arm is independent")

def blk(mask, name):
    s = J[mask]
    if len(s) < 15:
        print(f"\n--- {name}: n={len(s)}, skipped ---"); return
    a, b, t = s.poseA_ep4.values, s.res_ep13.values, s.affinity_target.values
    ens = z(a) + z(b)
    print(f"\n{name:38s} n={len(s):4d}  {s.assay_id.nunique():3d} assays")
    print(f"   {'ours ep4':>10s} {'theirs ep13':>12s} {'agree r':>9s} {'ens(z-mean)':>12s}")
    print(f"r  {r(a,t):10.3f} {r(b,t):12.3f} {r(a,b):9.3f} {r(ens,t):12.3f}")
    print(f"rho{stats.spearmanr(a,t)[0]:10.3f} {stats.spearmanr(b,t)[0]:12.3f} "
          f"{stats.spearmanr(a,b)[0]:9.3f} {stats.spearmanr(ens,t)[0]:12.3f}")
    print(f"MAE{np.abs(a-t).mean():10.3f} {np.abs(b-t).mean():12.3f} {'':9s} {'':12s}")

print("\n" + "=" * 74)
print("B. BY SUBSET   (r vs experiment, and how much the arms agree)")
print("=" * 74)
blk(J.index == J.index, "ALL SHARED")
blk(~J.cyclic, "LINEAR peptides")
blk(J.cyclic, "CYCLIC peptides (macrocycle)")
blk(J.cyclic & J.ss_macro, "  cyclic via disulfide")
blk(J.cyclic & ~J.ss_macro, "  cyclic head-to-tail / other")
for c in sorted(J.cls.dropna().unique()):
    if c != "?": blk(J.cls == c, c)
for m in ("Kd", "IC50", "Ki"):
    blk(J.measurement_type == m, f"measurement: {m}")

print("\n" + "=" * 74)
print("C. HOW MUCH WOULD COMBINING THEM BUY?")
print("=" * 74)
r1, r2, r12 = r(A, y), r(B, y), r(A, B)
print(f"  ours ep4 r={r1:.3f}   theirs ep13 r={r2:.3f}   agreement r={r12:.3f}")
print(f"  equal-weight z-mean            r = {(r1+r2)/np.sqrt(2+2*r12):.3f}   (analytic)")
R2 = (r1**2 + r2**2 - 2*r1*r2*r12) / (1 - r12**2)
print(f"  optimal linear (in-sample)     r = {np.sqrt(R2):.3f}   <- ceiling, overfit")
print(f"  empirical z-mean               r = {r(z(A)+z(B), y):.3f}")

uniq = J.assay_id.unique(); rng = default_rng(0)
folds = np.array_split(rng.permutation(len(uniq)), 5)
X = np.c_[z(A), z(B)]; oos = np.zeros(len(J))
for f in folds:
    te = np.isin(J.assay_id.values, uniq[f]); tr = ~te
    c = np.linalg.lstsq(np.c_[X[tr], np.ones(tr.sum())], y[tr], rcond=None)[0]
    oos[te] = np.c_[X[te], np.ones(te.sum())] @ c
print(f"  assay-clustered 5-fold CV blend r = {r(oos,y):.3f}   <- THE HONEST NUMBER")

idx = pd.Series(range(len(J))).groupby(J.assay_id.values).groups
ks = list(idx); rng = default_rng(1); d = []
for _ in range(2000):
    p = np.concatenate([np.asarray(idx[ks[i]]) for i in rng.integers(0, len(ks), len(ks))])
    d.append(r(oos[p], y[p]) - max(r(A[p], y[p]), r(B[p], y[p])))
d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
print(f"  gain over the better single arm  {d.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
      f"P(>0) {100*(d>0).mean():.1f}%")
