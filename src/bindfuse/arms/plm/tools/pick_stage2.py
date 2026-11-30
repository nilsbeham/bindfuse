#!/usr/bin/env python3
"""pick_stage2.py -- choose the stage-2 configuration and the refit epoch count.

Emits shell assignments on stdout (BM=, RW=, EPOCHS=, CORE=) and the reasoning
on stderr.

Selection is on train_dev -- a 300-row slice carved out of OUR TRAINING SET by
receptor cluster. Never on val: val is the training set for the stacking MLP and
is not available for choosing anything here.

Where the configs tie, the tie is REPORTED as a tie rather than being resolved
silently by a third decimal place. "Best" on 300 rows across 3 seeds is a weak
instrument, and a 0.005 gap between two group means whose seed sd is 0.01 is not
evidence of anything.
"""
from __future__ import annotations
import json, statistics as st, sys
from pathlib import Path

runs = [json.loads(f.read_text())
        for f in Path("out").glob("stage2_*_rank*_s*/summary.json")]
ok = [d for d in runs if d.get("usable")]
if not ok:
    sys.exit("ABORT: no usable stage-2 run")
if len(ok) < len(runs):
    for d in runs:
        if not d.get("usable"):
            print(f"  EXCLUDED {d['tag']}: {d.get('stopped_reason')} "
                  f"{d.get('unstable_epochs') or ''}", file=sys.stderr)

groups: dict = {}
for d in ok:
    groups.setdefault((d["batch_mode"], d["rank_weight"]), []).append(d)

rows = []
for key, ds in sorted(groups.items()):
    v = [d["best"] for d in ds]
    rows.append((st.mean(v), st.pstdev(v) if len(v) > 1 else 0.0, key, ds))
rows.sort(key=lambda r: -r[0])

for mean, sd, key, ds in rows:
    print(f"  batch_mode={key[0]:<5s} rank_weight={key[1]:<4g} "
          f"within_r {mean:+.4f} +- {sd:.4f} over {len(ds)} seeds "
          f"(median best epoch {int(st.median([d['best_epoch'] for d in ds]))})",
          file=sys.stderr)

win_mean, win_sd, win_key, win_ds = rows[0]
if len(rows) > 1:
    gap = win_mean - rows[1][0]
    pooled = max(win_sd, rows[1][1], 1e-9)
    verdict = ("A TIE -- the gap is inside one seed sd, so this is a null result "
               "and the pick is arbitrary" if gap < pooled else
               f"a real separation ({gap / pooled:.1f} seed sd)")
    print(f"  top two differ by {gap:+.4f} against seed sd {pooled:.4f}: {verdict}",
          file=sys.stderr)

epochs = int(st.median([d["best_epoch"] for d in win_ds]))
core = max(win_ds, key=lambda d: d["best"])
print(f"  chosen: batch_mode={win_key[0]} rank_weight={win_key[1]:g}, "
      f"refit for {epochs} epochs; core head = {core['tag']}", file=sys.stderr)
print(f"BM={win_key[0]}")
print(f"RW={win_key[1]:g}")
print(f"EPOCHS={epochs}")
print(f"CORE=out/{core['tag']}/head_best.pt")
