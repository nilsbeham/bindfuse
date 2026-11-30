#!/usr/bin/env python3
"""diagnose_within.py -- split an eval set's within-assay score by assay novelty.

train_dev reports within_r +0.37 while val reports -0.03 from the SAME head. The
splits differ in one way that matters: `build_inner_split.py` divides by receptor
cluster, and an assay can span receptor clusters, so 102 of train_dev's 300 rows
belong to an assay whose other members were in the training set. For those rows
the model has already seen the assay's offset and part of its internal ordering.

This measures the two halves separately, so the train_dev number can be compared
to val on equal terms instead of being quoted as if it were held out.
"""
from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np, pandas as pd, torch
from omegaconf import OmegaConf
from scipy.stats import pearsonr, spearmanr
from ..train_head import BASE_CFG, Cache, CachedBackbone, HERE, assay_batches, build, run_head

ap = argparse.ArgumentParser()
ap.add_argument("--head", required=True, type=Path)
ap.add_argument("--split", required=True)
ap.add_argument("--train-split", default="train_core")
a = ap.parse_args()

seen = {json.loads(l)["assay_id"]
        for l in open(HERE / f"data/{a.train_split}.jsonl") if l.strip()}

model, _, _ = build("scratch", OmegaConf.load(BASE_CFG), "cuda")
model = model.cuda(); model.backbone = CachedBackbone().cuda()
sd = torch.load(a.head, map_location="cpu", weights_only=False)
model.load_state_dict(sd, strict=False)
model.eval()

c = Cache(a.split, HERE / "cache")
pred = np.full(len(c), np.nan)
with torch.no_grad():
    for ids in assay_batches(c.idx, 16, 8000, random.Random(0), shuffle=False):
        pred[ids] = run_head(model, c.batch(ids, "cuda")).float().reshape(-1).cpu().numpy()

df = pd.DataFrame(dict(p=pred, l=[r["affinity"] for r in c.idx],
                       a=[r["assay_id"] for r in c.idx]))
df["novel"] = ~df.a.isin(seen)

def within(d, label):
    d = d[d.groupby("a").a.transform("size") >= 2]
    if len(d) < 3:
        print(f"  {label:34s} too few rows ({len(d)})"); return
    pc = d.p - d.groupby("a").p.transform("mean")
    lc = d.l - d.groupby("a").l.transform("mean")
    ordered = total = 0
    for _, g in d.groupby("a"):
        v, w = g.p.values, g.l.values
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                if w[i] != w[j]:
                    total += 1; ordered += (v[i]-v[j])*(w[i]-w[j]) > 0
    r = pearsonr(pc, lc).statistic if pc.std() > 0 and lc.std() > 0 else float("nan")
    print(f"  {label:34s} within_r {r:+.4f}  pairs {ordered/total:.3f}  "
          f"({len(d)} rows / {d.a.nunique()} assays / {total} pairs)")

print(f"{a.split}: n={len(df)}, overall spearman "
      f"{spearmanr(df.p, df.l).correlation:+.4f}  pearson {pearsonr(df.p, df.l).statistic:+.4f}")
within(df, "ALL")
within(df[~df.novel], f"assay ALSO in {a.train_split}")
within(df[df.novel], f"assay NOT in {a.train_split} (honest)")
