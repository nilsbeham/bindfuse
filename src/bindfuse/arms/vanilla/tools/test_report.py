#!/usr/bin/env python3
"""
Unbiased test-set report: vanilla vs fine-tuned on the 631 held-out rows.

The test split was never trained on and never used to pick a checkpoint, so
unlike the validation r=0.323 these numbers carry no selection bias.

Assays are resampled (not rows) in the bootstrap: rows sharing an assay share a
receptor and a measurement protocol and are not independent. Both models are
scored on the same resample each iteration, so the comparison is paired.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

R = Path("/home/nilsbeham/boltz_finetune/run_003_arch_verify")
man = json.loads((R / "data/vanilla/consolidated/manifest_test.json").read_text())["records"]
assay = {r["id"]: (r.get("affinity") or {}).get("assay_id") for r in man}

def load(p):
    d = pd.read_csv(p)
    d["assay"] = d.sample_id.map(assay).fillna("__none__")
    return d.set_index("sample_id")

A, B = load(sys.argv[1]), load(sys.argv[2])          # A = vanilla, B = fine-tuned
k = A.index.intersection(B.index); A, B = A.loc[k], B.loc[k]

r    = lambda d, c="affinity_pred": np.corrcoef(d[c], d.affinity_target)[0, 1]
mae  = lambda d, c="affinity_pred": float((d[c] - d.affinity_target).abs().mean())
def within(d, c="affinity_pred"):
    ps, ts = [], []
    for _, g in d.groupby("assay"):
        if len(g) < 2: continue
        ps += list(g[c] - g[c].mean()); ts += list(g.affinity_target - g.affinity_target.mean())
    return (np.corrcoef(ps, ts)[0, 1] if len(ps) > 2 else float("nan")), len(ps)
def between(d, c="affinity_pred"):
    m = d.groupby("assay")[[c, "affinity_target"]].mean()
    return np.corrcoef(m[c], m.affinity_target)[0, 1]

print(f"HELD-OUT TEST SET  --  {len(k)} rows, {A.assay.nunique()} assays\n")
print(f"{'':22s} {'vanilla':>10s} {'fine-tuned':>12s} {'change':>10s}")
print("-" * 58)
wa, n_in = within(A); wb, _ = within(B)
rows = [("overall Pearson r", r(A), r(B), "+"),
        ("MAE (log10 units)", mae(A), mae(B), "-"),
        ("between-assay r", between(A), between(B), "+"),
        (f"within-assay r (n={n_in})", wa, wb, "+")]
for name, a, b, d in rows:
    print(f"{name:22s} {a:10.3f} {b:12.3f} {b-a:+10.3f}")

print(f"\n{'individual heads':22s} {'r':>10s} {'MAE':>12s}")
for c in ("affinity_pred_model1", "affinity_pred_model2", "affinity_pred"):
    if c in B: print(f"  {c:20s} {r(B,c):10.3f} {mae(B,c):12.3f}")

groups = {a: idx.values for a, idx in A.groupby("assay").groups.items()}
keys = list(groups); rng = np.random.default_rng(0)
dr, dm = [], []
for _ in range(4000):
    pick = np.concatenate([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
    dr.append(r(B.loc[pick]) - r(A.loc[pick]))
    dm.append(mae(B.loc[pick]) - mae(A.loc[pick]))
dr = np.array(dr); dr = dr[np.isfinite(dr)]
dm = np.array(dm); dm = dm[np.isfinite(dm)]
lo, hi = np.percentile(dr, [2.5, 97.5]); mlo, mhi = np.percentile(dm, [2.5, 97.5])
print(f"\npaired bootstrap, {len(dr)} resamples of assays:")
print(f"  delta r    {dr.mean():+.3f}   95% CI [{lo:+.3f}, {hi:+.3f}]   P(better) {100*(dr>0).mean():.1f}%")
print(f"  delta MAE  {dm.mean():+.3f}   95% CI [{mlo:+.3f}, {mhi:+.3f}]   P(better) {100*(dm<0).mean():.1f}%")
print(f"  -> correlation gain is {'REAL (CI excludes zero)' if lo > 0 else 'NOT distinguishable from zero'}")
