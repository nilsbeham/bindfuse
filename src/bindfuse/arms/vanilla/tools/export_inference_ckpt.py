#!/usr/bin/env python3
"""
Export a training checkpoint as a checkpoint you can actually run inference with.

WHY THIS EXISTS -- read before using any epoch checkpoint outside train.sh.

The model trains with EMA (model/boltz2_affinity.yaml: ema true, ema_decay 0.999)
and `eval_with_ema=True`. The EMA callback swaps the shadow weights in at
on_validation_start and swaps them back out at on_validation_end. PyTorch
Lightning runs ModelCheckpoint LAST among callbacks, i.e. AFTER that restore.

Consequence, verified by direct tensor comparison on run 1's best checkpoint:

    checkpoint["state_dict"]  = the RAW weights   (what an optimiser step left)
    checkpoint["ema"]["ema_weights"] = the EMA weights
    502 of 5539 tensors differ (all in affinity_module1/2), max |diff| 2.2e-03

**Every validation Pearson this project has ever reported was computed with the
EMA weights.** Loading `state_dict` straight into the model -- which is what
boltz's normal predict path and `load_from_checkpoint` both do -- silently gives
you the OTHER set of weights and a number that will not match the run.

Scoring with `train.sh ... resume=<ckpt> +validation_only=true` is safe: Lightning
restores the EMA callback state and swaps the shadow in for you. Anything else is
not. This script makes a checkpoint that is safe everywhere, by writing the EMA
weights into state_dict.

It also drops optimizer_states / lr_schedulers / loops, which are useless for
inference and are ~2 GiB of the 3.96 GiB file.

The source checkpoint is never modified or deleted.

    tools/export_inference_ckpt.py IN.ckpt OUT.ckpt
    tools/export_inference_ckpt.py IN.ckpt OUT.ckpt --raw   # keep raw weights
"""
import argparse, sys
from pathlib import Path
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--raw", action="store_true",
                    help="keep the raw state_dict instead of applying EMA "
                         "(only for deliberately studying the non-EMA weights)")
    ap.add_argument("--force", action="store_true", help="overwrite dst")
    a = ap.parse_args()

    if not a.src.is_file():
        print(f"no such checkpoint: {a.src}", file=sys.stderr); return 2
    if a.dst.exists() and not a.force:
        print(f"refusing to overwrite {a.dst} (use --force)", file=sys.stderr); return 2

    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    ema = (ck.get("ema") or {}).get("ema_weights")

    applied = 0
    if a.raw:
        mode = "RAW (EMA NOT applied)"
    elif ema is None:
        print("ABORT: no EMA weights in this checkpoint. If the run really had "
              "ema=false, re-run with --raw and say so when you report the "
              "numbers.", file=sys.stderr)
        return 3
    else:
        for k, v in ema.items():
            if k in sd and sd[k].shape == v.shape and sd[k].dtype == v.dtype:
                if not torch.equal(sd[k], v):
                    applied += 1
                sd[k] = v.clone()
        mode = f"EMA applied ({applied} tensors changed)"

    out = {
        "state_dict": sd,
        "hyper_parameters": ck.get("hyper_parameters"),
        "hparams_name": ck.get("hparams_name"),
        "pytorch-lightning_version": ck.get("pytorch-lightning_version"),
        "epoch": ck.get("epoch"),
        "global_step": ck.get("global_step"),
        # provenance, so an exported file can never be mistaken for a training one
        "boltz_export": {
            "source": str(a.src.resolve()),
            "weights": "raw" if a.raw else "ema",
            "tensors_replaced": applied,
            "note": "inference-only export; optimizer/scheduler/loop state dropped",
        },
    }
    a.dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.dst)

    s_mb, d_mb = a.src.stat().st_size / 2**20, a.dst.stat().st_size / 2**20
    print(f"{a.src.name}  ->  {a.dst}")
    print(f"  epoch {ck.get('epoch')}  step {ck.get('global_step')}")
    print(f"  {mode}")
    print(f"  {s_mb:,.0f} MiB -> {d_mb:,.0f} MiB")
    print(f"  source left untouched: {a.src}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
