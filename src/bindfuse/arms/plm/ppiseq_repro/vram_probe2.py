"""Stage-by-stage VRAM accounting for the Ankh2-Ext1 HP full fine-tune."""
import argparse
from functools import partial

import torch

from ppiseq.data_adapters import ppi_datasets
from ppiseq.data_adapters.collators import HierarchicalPoolingCollator
from ppiseq.data_adapters.preprocessing import log_transform_labels
from ppiseq.models.backbones import load_backbone
from ppiseq.models.hierarchical_pooling import HierarchicalPoolingModel

p = argparse.ArgumentParser()
p.add_argument("--grad-ckpt", action="store_true")
p.add_argument("--idx", type=int, default=2471)
p.add_argument("--max-length", type=int, default=2000)
p.add_argument("--optim", default="adamw", choices=["adamw", "none"])
args = p.parse_args()

G = 2 ** 30


def mem(tag):
    print(f"    {tag:38s} alloc={torch.cuda.memory_allocated()/G:6.2f} "
          f"peak={torch.cuda.max_memory_allocated()/G:6.2f} GiB", flush=True)


train_ds, _ = ppi_datasets.load_ppi_dataset("ppb_affinity", "filtered")
backbone, tokenizer = load_backbone(
    ckpt="ElnaggarLab/ankh2-ext1", use_lora=False, rank=16, alpha=32,
    dropout=0.0, target_modules=["q", "v"], bias="none",
)
cfg = backbone.config
print(f"backbone: layers={cfg.num_layers} d_model={cfg.d_model} "
      f"heads={cfg.num_heads} d_ff={cfg.d_ff}")

model = HierarchicalPoolingModel(
    backbone=backbone, global_pooler="attention", chains_pooler="attention",
    shared_global_pooler=True, shared_chains_pooler=True,
    aggregation_method="concat", use_ffn=True, bias=False,
    model_name="ankh", embedding_name="last_hidden_state",
    gradient_checkpointing=args.grad_ckpt, loss_fn="mse", loss_fn_options=None,
).cuda()

# HF from_pretrained returns the backbone in EVAL mode, and `training` does not
# propagate from a parent module unless train() is called explicitly. The real
# Trainer calls model.train(); without this the T5 stack stays in eval mode and
# gradient checkpointing (`if self.gradient_checkpointing and self.training`)
# silently does nothing.
model.train()

n = sum(q.numel() for q in model.parameters())
print(f"params={n/1e9:.3f}B  grad_ckpt={args.grad_ckpt} optim={args.optim}")
# confirm checkpointing actually latched onto the T5 stack
print(f"backbone.gradient_checkpointing flag = "
      f"{getattr(model.backbone.backbone, 'gradient_checkpointing', 'N/A')}")
print(f"model.training = {model.training}")
mem("after model .cuda()")

opt = torch.optim.AdamW(model.parameters(), lr=1e-5) if args.optim == "adamw" else None

collator = HierarchicalPoolingCollator(
    tokenizer=tokenizer, model_name="ankh", max_length=args.max_length,
    labels_preprocessing_function=partial(log_transform_labels, base=10, eps=1e-10),
)
batch = {k: v.cuda() for k, v in collator([train_ds[args.idx]]).items()}
print("  shapes:", {k: tuple(v.shape) for k, v in batch.items() if v.dim() > 1})

try:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(**batch)
    mem("after forward")
    out["loss"].backward()
    mem("after backward")
    if opt is not None:
        opt.step()
        opt.zero_grad(set_to_none=True)
        mem("after optimizer step")
    print("  RESULT: OK")
except torch.cuda.OutOfMemoryError as e:
    mem("at OOM")
    print("  RESULT: OOM ->", str(e).split("\n")[0][:140])
