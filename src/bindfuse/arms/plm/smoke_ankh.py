#!/usr/bin/env python3
"""smoke.py -- measure whether Ankh2-Ext1 + hierarchical pooling can be trained
on this card at all, before committing hours to it.

Reports, per receptor length: peak VRAM and seconds per optimiser step, for a
forward + backward + step on real rows from our data. Nothing is saved and no
result is produced -- this exists solely to size the real run.

The backbone is loaded READ-ONLY from the HF cache and is never written back:
every run starts from the pristine published checkpoint.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ISO = Path("/home/nilsbeham/ppiseq_iso_2026-08-05")
os.environ.setdefault("HF_HOME", str(ISO / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(ISO / "ppiseq_src"))

import torch
from ppiseq.models import HierarchicalPoolingModel
from ppiseq.models.backbones import load_ankh_model

CKPT = "ElnaggarLab/ankh2-ext1"
DATA = Path("/home/nilsbeham/ppiseq_v2split_2026-08-27/data")
MAXLEN = 2000


def main() -> int:
    dev = torch.device("cuda")
    t0 = time.time()
    enc, tok = load_ankh_model(ckpt=CKPT, use_lora=True, rank=16, alpha=32,
                               dropout=0.0, target_modules=["q", "v"], bias="none")
    print(f"backbone loaded in {time.time()-t0:.0f}s")
    total = sum(p.numel() for p in enc.parameters())
    train = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    print(f"encoder params {total/1e6:.1f} M, trainable via LoRA {train/1e6:.2f} M "
          f"({train/total:.3%})")

    model = HierarchicalPoolingModel(
        backbone=enc, global_pooler="attention", chains_pooler="attention",
        shared_global_pooler=True, shared_chains_pooler=True,
        aggregation_method="concat", use_ffn=True, bias=False,
        model_name="ankh", embedding_name="last_hidden_state",
        gradient_checkpointing=True, loss_fn="mse", loss_fn_options=None,
    ).to(dev)
    head = sum(p.numel() for n, p in model.named_parameters()
               if not n.startswith("backbone.") and p.requires_grad)
    print(f"pooling head params {head/1e6:.2f} M (freshly initialised)")

    rows = [json.loads(l) for l in (DATA / "train_core.jsonl").read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: len(r["receptor"]))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

    # bf16 autocast is tested because fp32 leaves no headroom: the fp32 pass below
    # peaks at 23-24 GiB on a 32 GiB card and already OOMs at batch 2 x 1874
    # tokens. Ankh2 was trained in bf16, so autocast here is a speed/memory
    # choice, not a precision compromise -- master weights stay fp32.
    AMP = os.environ.get("AMP", "bf16")
    print(f"\n  precision: {AMP}")
    print(f"  {'rec len':>8s} {'batch':>6s} {'peak VRAM':>10s} {'s/step':>8s}")
    for frac, bs in ((0.50, 8), (0.50, 4), (0.90, 2), (1.00, 1)):
        r = rows[min(int(frac * len(rows)), len(rows) - 1)]
        batch = [r] * bs
        lig = tok([" ".join(x["ligand"]) for x in batch], return_tensors="pt",
                  padding=True, truncation=True, max_length=MAXLEN).to(dev)
        rec = tok([" ".join(x["receptor"]) for x in batch], return_tensors="pt",
                  padding=True, truncation=True, max_length=MAXLEN).to(dev)
        y = torch.tensor([[x["affinity"]] for x in batch], dtype=torch.float32, device=dev)
        torch.cuda.reset_peak_memory_stats()
        try:
            ts = time.time()
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(AMP == "bf16")):
                    out = model(ligand_input_ids=lig["input_ids"],
                                receptor_input_ids=rec["input_ids"],
                                ligand_attention_mask=lig["attention_mask"],
                                receptor_attention_mask=rec["attention_mask"],
                                labels=y)
                out["loss"].float().backward()
                opt.step()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"  {rec['input_ids'].shape[1]:>8d} {bs:>6d} {peak:>9.1f}G "
                  f"{(time.time()-ts)/3:>8.2f}")
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  {rec['input_ids'].shape[1]:>8d} {bs:>6d} {'OOM':>10s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
