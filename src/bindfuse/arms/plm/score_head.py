#!/usr/bin/env python3
"""score_head.py -- evaluate a saved head on a split, from cached embeddings.

Exists so the TEST split is touched exactly once, at the end, by the single
config the validation sweep selected. Everything the sweep reports is a maximum
over ~40 epochs and 18 configurations and is therefore biased upward; this is
the number that is not.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from .train_head import (BASE_CFG, Cache, CachedBackbone, HERE, assay_batches,
                        build, evaluate)

import random
import torch
from omegaconf import OmegaConf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True, type=Path)
    ap.add_argument("--arm", choices=["warm", "scratch"], default="scratch",
                    help="only decides the starting point that --head then overwrites")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--cache", type=Path, default=HERE / "cache")
    ap.add_argument("--max-rows", type=int, default=16)
    ap.add_argument("--token-budget", type=int, default=8000)
    a = ap.parse_args()

    cfg = OmegaConf.load(BASE_CFG)
    model, _, _ = build(a.arm, cfg, "cuda")
    model = model.cuda()
    model.backbone = CachedBackbone().cuda()
    head = torch.load(a.head, map_location="cpu", weights_only=False)
    head = head.get("head", head) if isinstance(head, dict) and "head" in head else head
    before = {k: v.detach().clone() for k, v in model.state_dict().items()
              if not k.startswith("backbone.")}
    missing, unexpected = model.load_state_dict(head, strict=False)
    moved = sum(1 for k, v in model.state_dict().items()
                if k in before and not torch.equal(before[k], v))
    print(f"head load: {len(missing)} missing, {len(unexpected)} unexpected, "
          f"{moved}/{len(before)} head tensors changed")
    assert moved == len(before), "the saved head did not fully arrive"

    rng = random.Random(0)
    out = {}
    for split in a.splits.split(","):
        c = Cache(split, a.cache)
        b = assay_batches(c.idx, a.max_rows, a.token_budget, rng, shuffle=False)
        m = evaluate(model, c, "cuda", b)
        out[split] = m
        print(f"{split:5s} n={m['n']:4d}  spearman {m['spearman']:+.4f}  "
              f"pearson {m['pearson']:+.4f}  within_r {m['within_r']:+.4f}  "
              f"pairs {m['pairs_ordered']:.3f}  rmse {m['rmse']:.3f}  "
              f"sd {m['pred_std']:.3f}  ({m['n_within']} rows / {m['n_pairs']} pairs)")
    (a.head.parent / "final_scores.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
