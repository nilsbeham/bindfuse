#!/usr/bin/env python3
"""Prove the retrain starts from RESET weights -- by inspecting the REAL run,
not just by building a model in this process.

An earlier version of this script only compared a locally-built random model
against the shipped checkpoints. That is a tautology: any random init differs
from any trained checkpoint, so it could never fail. This version checks the
three things that can actually go wrong:

  A. the launcher passes --pretrained (would load GEMS's trained weights)
  B. gems_src/train.py has a load_state_dict path outside `if pretrained:`
  C. the weights present at model CONSTRUCTION are a fresh seeded init
     -- checked against {save_dir}/model_configuration.pt, which train.py writes
     at line 367, right after construction and before any optimiser step.
     NOTE: train.py's `if pretrained: load_state_dict` sits at line 555, i.e.
     AFTER that file is written, so C alone cannot see a pretrained load --
     check A is what guards against that. The two together cover it.

Usage: verify_fresh_init.py [run_dir ...]
"""
import sys, glob, re
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "gems_src"
sys.path.insert(0, str(SRC))
import gems_compat  # noqa: F401
import model.GEMS18 as M

SHIPPED = sorted(glob.glob(str(SRC / "model/GEMS18d_00AEPL_kikdic_d0200*stdict.pt")))
fail = []

# ---- A. launcher never asks for pretrained weights
raw = (ROOT / "train_deleaked.sh").read_text().splitlines()
code = "\n".join(l for l in raw if not l.lstrip().startswith("#"))   # ignore comments
passes = ("--pretrained" in code) or ("--start_epoch" in code)
if passes:
    fail.append("A: train_deleaked.sh passes --pretrained/--start_epoch")
print(f"A. launcher passes --pretrained/--start_epoch (comments stripped): {passes}  -> {'FAIL' if passes else 'ok'}")

# ---- B. train.py loads weights only under `if pretrained:`
src = (SRC / "train.py").read_text()
loads = [(i + 1, l.strip()) for i, l in enumerate(src.splitlines()) if "load_state_dict" in l]
guarded = all(re.search(r"if pretrained:", src[:src.index(l)]) for _, l in loads) if loads else True
print(f"B. load_state_dict sites in train.py: {[n for n, _ in loads]}  guarded={guarded}")
if len(loads) != 1 or not guarded:
    fail.append(f"B: unexpected load_state_dict sites {loads}")

# ---- C. what the real run actually started from
runs = sys.argv[1:] or sorted(glob.glob(str(ROOT / "runs/*")))
checked = 0
for r in runs:
    cfg = Path(r) / "model_configuration.pt"
    if not cfg.exists():
        continue
    obj = torch.load(cfg, map_location="cpu", weights_only=False)
    sd = obj.state_dict() if hasattr(obj, "state_dict") else obj
    flat = torch.cat([v.flatten().float() for v in sd.values()])
    # fresh init has small, zero-centred weights; a trained net does not match any seed exactly
    matches_shipped = []
    for p in SHIPPED:
        s2 = torch.load(p, map_location="cpu", weights_only=True)
        if all(k in s2 and torch.equal(sd[k].cpu().float(), s2[k].cpu().float()) for k in sd):
            matches_shipped.append(Path(p).name)
    # reproduce the seeded init and compare
    seeds = {}
    for seed in range(8):
        torch.manual_seed(seed)
        net = M.GEMS18d(dropout_prob=0.2, in_channels=60, edge_dim=20, conv_dropout_prob=0.0)
        f = net.state_dict()
        seeds[seed] = all(torch.equal(sd[k].cpu().float(), f[k].cpu().float()) for k in sd)
    hit = [s for s, v in seeds.items() if v]
    print(f"C. {Path(r).name:34s} mean {flat.mean():+.5f} std {flat.std():.5f}  "
          f"== shipped: {matches_shipped or 'none'}  == manual_seed(n) for n in {hit}")
    if matches_shipped:
        fail.append(f"C: {r} started from a shipped checkpoint")
    if not hit:
        fail.append(f"C: {r} start weights match no fresh seed 0-7 (were they loaded from somewhere?)")
    checked += 1

if not checked:
    print("C. no run directory with model_configuration.pt found")
    fail.append("C: no run inspected -- cannot prove anything; train first, then re-run")

print("\nVERDICT:", "PASS - weights are reset" if not fail else "FAIL:\n  " + "\n  ".join(fail))
sys.exit(1 if fail else 0)
