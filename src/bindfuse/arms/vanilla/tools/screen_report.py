#!/usr/bin/env python3
"""
Summarise the screen. Scores every arm on val/affinity_within_r -- the
objective -- and shows the between-assay number beside it, because the pilot
run demonstrated that overall Pearson r can rise while the objective falls.
Reads the saved prediction CSVs rather than the console text, so the numbers
are recomputed from raw predictions and not parsed out of a log.
"""
import json, sys, glob, os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/home/nilsbeham/boltz_finetune/run_003_arch_verify")
man = json.loads((ROOT / "data/vanilla/consolidated/manifest.json").read_text())["records"]
assay = {r["id"]: (r.get("affinity") or {}).get("assay_id") for r in man}

def score(csv):
    d = pd.read_csv(csv)
    d["assay"] = d.sample_id.map(assay)
    d = d[d.assay.notna()]
    if len(d) < 10:
        return None
    g = d.groupby("assay")
    m = g.agg(p=("affinity_pred", "mean"), t=("affinity_target", "mean"), n=("affinity_pred", "size"))
    big = d[d.assay.isin(m[m.n >= 2].index)].copy()
    big["pw"] = big.affinity_pred - big.groupby("assay").affinity_pred.transform("mean")
    big["tw"] = big.affinity_target - big.groupby("assay").affinity_target.transform("mean")
    ok = tot = 0
    for _, gg in big.groupby("assay"):
        v, q = gg.tw.values, gg.pw.values
        for i in range(len(gg)):
            for j in range(i + 1, len(gg)):
                if v[i] == v[j]:
                    continue
                tot += 1; ok += (np.sign(v[i]-v[j]) == np.sign(q[i]-q[j]))
    return dict(
        n=len(d),
        within=np.corrcoef(big.pw, big.tw)[0, 1] if big.pw.std() > 1e-9 else 0.0,
        between=np.corrcoef(m.p, m.t)[0, 1] if m.p.std() > 1e-9 else 0.0,
        overall=np.corrcoef(d.affinity_pred, d.affinity_target)[0, 1],
        pair=ok / max(tot, 1), npair=tot,
        wspread=big.pw.std() / big.tw.std(),
        mae=float((d.affinity_pred - d.affinity_target).abs().mean()))

roots = sys.argv[1:] or sorted(glob.glob(str(ROOT / "screen/*")))
rows = []
for r in roots:
    r = Path(r)
    if not r.is_dir():
        continue
    for csv in sorted(glob.glob(str(r / "**/val_predictions_epoch_*.csv"), recursive=True)):
        ep = int(os.path.basename(csv).split("_")[-1][:-4]) + 1
        s = score(csv)
        if s:
            rows.append(dict(arm=r.name, epoch=ep, **s))
if not rows:
    print("no prediction CSVs found yet"); sys.exit(0)
df = pd.DataFrame(rows).sort_values(["within"], ascending=False)
print(f"{'arm':>22} {'ep':>3} {'WITHIN-r':>9} {'between':>8} {'overall':>8} "
      f"{'pairs':>7} {'wspread':>8} {'mae':>6} {'n':>5}")
print("-" * 90)
for _, r in df.iterrows():
    print(f"{r.arm:>22} {int(r.epoch):>3} {r.within:>9.3f} {r.between:>8.3f} {r.overall:>8.3f} "
          f"{100*r.pair:>6.1f}% {r.wspread:>8.2f} {r.mae:>6.3f} {int(r.n):>5}")
print("\nreference -- pilot run (huber, buggy weighting), val within-r by epoch:")
print("   start 0.202 | ep2 0.098 | ep3 0.098 | ep4 0.068 | ep5 0.062 | ep6 0.072")
