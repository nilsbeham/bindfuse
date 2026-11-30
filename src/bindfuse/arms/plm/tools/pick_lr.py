#!/usr/bin/env python3
"""pick_lr.py -- choose the stage-1 learning rate from the screen, by rule not by eye.

Prints the chosen lr to stdout and a justification to stderr; exits 1 if nothing
qualifies, so the calling script stops rather than proceeding on a broken head.

The rule, in order:
  1. the run must be `usable` -- not diverged, never unstable, and it must have
     produced a best epoch at all
  2. among those, take the HIGHEST lr. Higher is preferred because a lower lr
     that merely never got anywhere also never diverges, and picking on the
     monitor alone would systematically choose the slowest-learning setting that
     happened to peak on a 857-row validation set.
  3. unless its best monitor is more than `--tol` below the best usable run,
     in which case fall back to whichever usable run scored highest -- the point
     of preferring the top of the stable range is speed, not martyrdom.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--glob", default="out/stage1_screen_lr*/summary.json")
ap.add_argument("--tol", type=float, default=0.02)
a = ap.parse_args()

runs = []
for f in sorted(Path(".").glob(a.glob)):
    d = json.loads(f.read_text())
    runs.append(d)
    print(f"  lr {d['lr']:<8g} stopped={d['stopped_reason']:<10s} "
          f"unstable={d['unstable_epochs'] or '-'!s:<8s} "
          f"best {d['monitor']} "
          f"{d['best'] if d['best'] is not None else float('nan'):+.4f} "
          f"@ep{d['best_epoch']:<3d} {'USABLE' if d['usable'] else 'REJECTED'}",
          file=sys.stderr)
if not runs:
    print("no screen runs found", file=sys.stderr); sys.exit(1)

ok = [d for d in runs if d["usable"]]
if not ok:
    print("ABORT: every screened lr diverged or went unstable. Do not proceed -- "
          "widen the screen downward instead of quoting a pre-crash epoch.",
          file=sys.stderr)
    sys.exit(1)

top = max(ok, key=lambda d: d["best"])
hi = max(ok, key=lambda d: d["lr"])
pick = hi if hi["best"] >= top["best"] - a.tol else top
why = ("highest stable lr" if pick is hi else
       f"highest stable lr {hi['lr']:g} scored {top['best'] - hi['best']:.4f} "
       f"below the best stable run, beyond --tol {a.tol}")
print(f"chose lr {pick['lr']:g} ({why}); {len(ok)}/{len(runs)} screened lrs were usable",
      file=sys.stderr)
print(f"{pick['lr']:g}")
