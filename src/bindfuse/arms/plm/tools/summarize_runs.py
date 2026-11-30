#!/usr/bin/env python3
"""summarize_runs.py -- tabulate runs, refusing to average anything that failed.

The reason this exists: three stage-1 runs diverged to all-NaN and were reported
as a completed mean +- sd, because the reporting read `best_metrics` (the
pre-crash epoch, which looks perfectly healthy) and never looked at whether the
run finished. Here, a run that is not `usable` is printed with its reason and
EXCLUDED from every aggregate, and the exclusion is stated in the output rather
than being silent.
"""
from __future__ import annotations
import argparse, json, statistics as st
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("globs", nargs="+")
ap.add_argument("--metrics", default="spearman,pearson,within_r,pairs_ordered,rmse")
ap.add_argument("--group-by", default="", help="comma-separated summary keys, e.g. batch_mode,rank_weight")
a = ap.parse_args()
METRICS = a.metrics.split(",")
GROUP = [g for g in a.group_by.split(",") if g]

runs = []
for g in a.globs:
    for f in sorted(Path(".").glob(g)):
        runs.append(json.loads(f.read_text()))
if not runs:
    raise SystemExit("no runs matched")

bad = [d for d in runs if not d.get("usable")]
ok = [d for d in runs if d.get("usable")]

print(f"{len(runs)} runs: {len(ok)} usable, {len(bad)} excluded")
for d in bad:
    why = d.get("stopped_reason", "?")
    if d.get("unstable_epochs"):
        why += f" + unstable at epochs {d['unstable_epochs']}"
    print(f"  EXCLUDED {d['tag']:42s} {why}")
print()

hdr = f"{'tag':42s} {'ep':>3s} " + " ".join(f"{m[:9]:>9s}" for m in METRICS)
print(hdr); print("-" * len(hdr))
for d in sorted(ok, key=lambda d: d["tag"]):
    m = d["best_metrics"] or d["history"][-1]
    print(f"{d['tag']:42s} {m['epoch']:3d} " +
          " ".join(f"{m.get(k, float('nan')):+9.4f}" for k in METRICS))

def agg(rows, label):
    m = [r["best_metrics"] or r["history"][-1] for r in rows]
    line = f"{label:42s} {'':3s} "
    for k in METRICS:
        v = [x.get(k) for x in m if x.get(k) is not None]
        line += (f" {st.mean(v):+8.4f}" if v else " " * 9)
    print(line)
    if len(m) > 1:
        line = f"{'  +- sd over ' + str(len(m)) + ' seeds':42s} {'':3s} "
        for k in METRICS:
            v = [x.get(k) for x in m if x.get(k) is not None]
            line += (f" {st.pstdev(v):8.4f} " if len(v) > 1 else " " * 9)
        print(line)

print("-" * len(hdr))
if GROUP:
    seen: dict = {}
    for d in ok:
        seen.setdefault(tuple(str(d.get(g)) for g in GROUP), []).append(d)
    for key, rows in sorted(seen.items()):
        agg(rows, "MEAN " + " ".join(f"{g}={v}" for g, v in zip(GROUP, key)))
        print()
else:
    agg(ok, "MEAN of usable runs")
