#!/usr/bin/env python3
"""compare_baselines.py -- what did the strict filter cost, and what was it hiding?

Puts the PPI-only head trained under the OLD filter next to the one trained under
strict2, on the same rows of ours. Both have seen zero peptides, so any gap is
attributable to their pretraining data alone, and the pretraining data differs in
exactly one way: strict2 removed 1367 more ppb train rows for overlapping with
our sequences.

Reading it:
  strict2 clearly LOWER  -> the old number was inflated by leakage; removing it
                            cost real, and fake, performance in unknown shares
  roughly EQUAL          -> the overlap existed but the model was not exploiting
                            it; the filter buys correctness, not accuracy
  strict2 HIGHER         -> the dropped rows were hurting, i.e. noise not signal

Neither head has been fine-tuned, so this is not a model comparison. It is a
measurement of what the PPI corpus alone transfers to our peptides.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

HERE = Path(__file__).parent.parent
KEYS = ["pearson", "spearman", "within_r", "between_r", "size_ctrl_r", "mae", "spread_ratio"]


def load(name):
    p = HERE / f"results/scores_{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main() -> int:
    old, new = load("stage1_clean"), load("v2b_stage1_clean")
    if old is None or new is None:
        sys.exit("need results/scores_stage1_clean.json and scores_v2b_stage1_clean.json")
    print("PPI-only heads (zero peptide training) on OUR rows\n")
    print("  old filter : our val/test RECEPTORS only, global align -> 5746 ppb train rows")
    print("  strict2    : + our peptides, + our train split, local align, pair rule,")
    print("               + non-antibody grey band                  -> 4379 ppb train rows\n")
    for split in ("val", "test"):
        o, n = old[split]["seed_mean_pred"], new[split]["seed_mean_pred"]
        print(f"{split}  (n={o['n']})")
        print(f"  {'metric':<14s} {'old filter':>11s} {'strict2':>11s} {'delta':>9s}")
        for k in KEYS:
            d = n[k] - o[k]
            print(f"  {k:<14s} {o[k]:>+11.4f} {n[k]:>+11.4f} {d:>+9.4f}")
        oc = old[split].get("bootstrap_ci", {}).get("pearson")
        nc = new[split].get("bootstrap_ci", {}).get("pearson")
        if oc and nc:
            print(f"  95% CI pearson  old [{oc[0]:+.3f},{oc[1]:+.3f}]   "
                  f"strict2 [{nc[0]:+.3f},{nc[1]:+.3f}]")
        print()
    print("NOTE: the two CIs above are independent, not a paired interval, so overlap")
    print("is weak evidence of no difference. A paired test needs both heads' per-row")
    print("predictions, which are in results/preds_{val,test}_*.csv if it matters.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
