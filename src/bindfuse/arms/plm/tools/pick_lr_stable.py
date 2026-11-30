#!/usr/bin/env python3
"""pick_lr_stable.py -- choose a learning rate by multi-seed stability.

Implements section 5 of PROTOCOL_v2d.md. Prints the chosen lr to stdout and a
full audit trail to stderr; exits 1 if no lr qualifies, so the caller stops
rather than quoting a number from a configuration that only sometimes trains.

WHY THIS REPLACES tools/pick_lr.py
----------------------------------
The old rule screened ONE seed per lr and preferred the highest lr that had not
diverged in that single run. Both halves of that are unsound, and both failed
observably on 2026-08-30:

  v2c_pep_screen_lr5e-4   lr 5e-4, seed 7 -> USABLE,   best +0.6434 @ epoch 27
  v2c_pep_s7              lr 5e-4, seed 7 -> DIVERGED, unstable at epoch 16

Identical configuration, identical seed, opposite outcome: training is not
bitwise reproducible here (non-deterministic GPU kernels), so "did not diverge
once" is not evidence of stability. At that lr 2 of 4 executions blew up to NaN.
Preferring the highest surviving lr walks straight into that edge, because the
highest lr that survives one roll of the dice is by construction the one closest
to the cliff.

The replacement requires ALL seeds at an lr to be usable, then ranks eligible
lrs by MEAN monitor across seeds. Requiring unanimity is the point: dropping the
diverged seed and averaging the survivors conditions the estimate on success and
biases it upward.
"""
from __future__ import annotations
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--glob", required=True,
                help="glob over summary.json files; must span both lrs and seeds")
ap.add_argument("--min-seeds", type=int, default=3,
                help="an lr with fewer than this many runs is incomplete, not eligible")
ap.add_argument("--tie", type=float, default=0.005,
                help="mean-monitor difference below which the lower lr wins")
a = ap.parse_args()

# The lr is keyed by its numeric value but REPORTED as the literal token that
# appears in the run tag ("2e-4"), not as float formatting ("0.0002"). Those are
# the same number and different strings, and the caller uses the output to build
# a directory glob: emitting %g made `out/v2d_s1_lr0.0002_s*/` match nothing and
# aborted the chain after the whole stage-1 grid had already been trained.
TAG_LR = re.compile(r"_lr([^_]+)_s\d+$")
by_lr: dict[float, list[dict]] = defaultdict(list)
tag_token: dict[float, str] = {}
for f in sorted(Path(".").glob(a.glob)):
    d = json.loads(f.read_text())
    lr = float(d["lr"])
    by_lr[lr].append(d)
    m = TAG_LR.search(d.get("tag", ""))
    if m:
        tag_token.setdefault(lr, m.group(1))
if not by_lr:
    print(f"no runs matched {a.glob}", file=sys.stderr); sys.exit(1)

print(f"  {'lr':<9s} {'seeds':<7s} {'usable':<8s} {'mean monitor':<14s} "
      f"{'sd':<8s} verdict", file=sys.stderr)
eligible = []
for lr in sorted(by_lr):
    runs = by_lr[lr]
    ok = [d for d in runs if d["usable"]]
    seeds = sorted(d["seed"] for d in runs)
    bad = sorted(d["seed"] for d in runs if not d["usable"])
    if len(runs) < a.min_seeds:
        verdict = f"INCOMPLETE ({len(runs)}/{a.min_seeds} seeds)"
        mean = sd = float("nan")
    elif bad:
        verdict = f"UNSTABLE (seed{'s' if len(bad) > 1 else ''} {','.join(map(str, bad))})"
        mean = sd = float("nan")
    else:
        vals = [d["best"] for d in ok]
        mean = sum(vals) / len(vals)
        sd = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
        verdict = "eligible"
        eligible.append((lr, mean, sd, len(ok)))
    print(f"  {lr:<9g} {str(seeds):<7s} {len(ok)}/{len(runs):<6d} "
          f"{mean:<+14.4f} {sd:<8.4f} {verdict}", file=sys.stderr)

if not eligible:
    print("ABORT: no learning rate was stable across all seeds. Do not quote a "
          "number for this arm -- widen the grid downward instead.", file=sys.stderr)
    sys.exit(1)

best_mean = max(m for _, m, _, _ in eligible)
contenders = [(lr, m) for lr, m, _, _ in eligible if m >= best_mean - a.tie]
pick = min(contenders)[0]                      # lowest lr among the tied leaders
why = ("highest mean monitor" if len(contenders) == 1 else
       f"lowest of {len(contenders)} lrs within --tie {a.tie} of the best mean")
out = tag_token.get(pick, f"{pick:g}")
print(f"chose lr {out} ({why}); {len(eligible)}/{len(by_lr)} candidate lrs were "
      f"stable across all seeds", file=sys.stderr)
print(out)
