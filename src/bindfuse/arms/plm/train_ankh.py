#!/usr/bin/env python3
"""train_ankh.py -- Ankh2-Ext1 + hierarchical pooling, LoRA fine-tune.

This is the paper's SECOND method: the backbone is updated (through LoRA
adapters) rather than frozen. Everything in this project until now trained a head
on top of a frozen ProtT5 and read precomputed embeddings; that is impossible
here, because the backbone changes every step, so every sequence is tokenised and
pushed through 48 encoder layers on every pass. A run costs hours, not minutes.

FRESH WEIGHTS, ALWAYS
---------------------
The backbone is loaded read-only from the HF cache and is never written back, so
every run starts from the pristine published Ankh2-Ext1. The pooling head is
randomly initialised. Nothing is inherited from the ProtT5/ConvBERT-PAD arms --
those checkpoints are a different architecture and would not load anyway, but the
guarantee is worth stating because "warm start" means something specific
elsewhere in this tree.

WHAT IS ACTUALLY BEING COMPARED
-------------------------------
Our rows carry ONE chain per side. Hierarchical pooling's per-chain stage
therefore has a single chain to pool and collapses to global attention pooling +
FFN. So this is not a test of hierarchical pooling as such; it is a test of
(Ankh2 backbone + LoRA-updated backbone) against (ProtT5 + frozen backbone +
ConvBERT-PAD). Recorded here so the write-up cannot overclaim.

TIME BUDGET
-----------
`--max-hours` is a hard wall-clock stop that ends training cleanly and keeps the
best-monitor checkpoint. With runs this long the alternative is discovering at
hour 14 that the schedule never fit. Stopping on time with the best epoch so far
is a result; being killed mid-epoch is not.

LEARNING RATE
-------------
Two parameter groups, and no grid -- at ~4 h/run a screen would cost days:

  LoRA adapters   1e-4   they modulate a pretrained 1.16 B backbone
  pooling head    2e-4   it is randomly initialised and has further to travel

1e-4/2e-4 is the standard operating range for LoRA on a model this size and 2e-4
is what the pre-registered grid chose for a fresh ConvBERT-PAD head on these same
rows. This is a judgement call, made once, before seeing any result, and it is
recorded as a limitation rather than presented as tuned.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ISO = Path("/home/nilsbeham/ppiseq_iso_2026-08-05")
os.environ.setdefault("HF_HOME", str(ISO / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(ISO / "ppiseq_src"))

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

from ppiseq.models import HierarchicalPoolingModel
from ppiseq.models.backbones import load_ankh_model

HERE = Path(__file__).parent
DATA = HERE.parent / "data"
CKPT = "ElnaggarLab/ankh2-ext1"
MAXLEN = 2000


def load_rows(split: str):
    p = DATA / f"{split}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def encode(tok, seqs, device):
    """Exactly ppiseq's ankh path: residues as words, explicit </s>, no extra
    special tokens. Getting this wrong shifts every position by one and the model
    still trains, badly, without complaint."""
    words = [list(s[:MAXLEN - 1]) + ["</s>"] for s in seqs]
    enc = tok(words, add_special_tokens=False, max_length=MAXLEN, padding="longest",
              truncation=True, return_tensors="pt", is_split_into_words=True)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def make_batches(rows, mode, max_rows, token_budget, rng, shuffle):
    """Token-budget batching. Cost is rows x longest-sequence-in-batch because
    attention is quadratic in the padded length, so a fixed row count either
    wastes the card on short rows or OOMs on long ones."""
    def pack(idxs):
        out, cur = [], []
        for i in idxs:
            trial = cur + [i]
            longest = max(max(len(rows[j]["receptor"]), len(rows[j]["ligand"])) for j in trial)
            if cur and (len(trial) > max_rows or len(trial) * min(longest, MAXLEN) > token_budget):
                out.append(cur)
                cur = [i]
            else:
                cur = trial
        if cur:
            out.append(cur)
        return out

    if mode == "assay":
        by: dict = {}
        for i, r in enumerate(rows):
            by.setdefault(r["assay_id"], []).append(i)
        keys = list(by)
        if shuffle:
            rng.shuffle(keys)
        batches = []
        for k in keys:
            m = by[k][:]
            if shuffle:
                rng.shuffle(m)
            batches += pack(m)
        if shuffle:
            rng.shuffle(batches)
        return batches
    order = list(range(len(rows)))
    if shuffle:
        rng.shuffle(order)
    return pack(order)


def build_model(device, seed):
    torch.manual_seed(seed)
    enc, tok = load_ankh_model(ckpt=CKPT, use_lora=True, rank=16, alpha=32,
                              dropout=0.0, target_modules=["q", "v"], bias="none")
    model = HierarchicalPoolingModel(
        backbone=enc, global_pooler="attention", chains_pooler="attention",
        shared_global_pooler=True, shared_chains_pooler=True,
        aggregation_method="concat", use_ffn=True, bias=False,
        model_name="ankh", embedding_name="last_hidden_state",
        gradient_checkpointing=True, loss_fn="mse", loss_fn_options=None,
    ).to(device)
    return model, tok


def trainable_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if k in {n for n, p in model.named_parameters() if p.requires_grad}}


@torch.no_grad()
def predict(model, tok, rows, device, batches, amp):
    model.eval()
    pred = np.zeros(len(rows), dtype=np.float64)
    for b in batches:
        li, lm = encode(tok, [rows[i]["ligand"] for i in b], device)
        ri, rm = encode(tok, [rows[i]["receptor"] for i in b], device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(ligand_input_ids=li, receptor_input_ids=ri,
                        ligand_attention_mask=lm, receptor_attention_mask=rm, labels=None)
        p = out["logits"].float().squeeze(-1).cpu().numpy()
        for j, i in enumerate(b):
            pred[i] = p[j]
    model.train()
    return pred


def metrics(pred, rows):
    lab = np.array([r["affinity"] for r in rows], float)
    assay = np.array([r["assay_id"] for r in rows])
    ok = np.isfinite(pred)
    if ok.sum() < 3 or pred[ok].std() == 0:
        return dict(pearson=0.0, spearman=0.0, within_r=0.0, pred_std=float(pred[ok].std() if ok.any() else 0),
                    diverged=not ok.any(), n_nan=int((~ok).sum()), unstable=False)
    pc, lc = pred.copy(), lab.copy()
    for k in np.unique(assay):
        m = assay == k
        if m.sum() > 1:
            pc[m] -= pc[m].mean()
            lc[m] -= lc[m].mean()
        else:
            pc[m] = lc[m] = np.nan
    w = ~np.isnan(pc)
    return dict(
        pearson=float(pearsonr(pred[ok], lab[ok]).statistic),
        spearman=float(spearmanr(pred[ok], lab[ok]).correlation),
        within_r=float(pearsonr(pc[w], lc[w]).statistic) if w.sum() > 2 and pc[w].std() > 0 else 0.0,
        pred_std=float(pred[ok].std()),
        diverged=False, n_nan=int((~ok).sum()),
        unstable=bool(pred[ok].std() > 3 * lab.std()),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-split", required=True)
    ap.add_argument("--val-split", required=True)
    ap.add_argument("--init", type=Path, default=None,
                    help="trainable-state checkpoint to warm start from (stage 2)")
    ap.add_argument("--batch-mode", choices=["assay", "random"], default="assay")
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--max-hours", type=float, required=True)
    ap.add_argument("--max-rows", type=int, default=8)
    ap.add_argument("--token-budget", type=int, default=2600)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    out = HERE / "out" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    rng = random.Random(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    tr, va = load_rows(a.train_split), load_rows(a.val_split)
    model, tok = build_model(dev, a.seed)
    if a.init:
        sd = torch.load(a.init, map_location="cpu")
        missing = model.load_state_dict(sd, strict=False)
        loaded = len(sd)
        print(f"  warm start from {a.init}: {loaded} trainable tensors loaded", flush=True)
        assert loaded > 0, "warm start checkpoint was empty"

    lora = [p for n, p in model.named_parameters() if p.requires_grad and "lora" in n.lower()]
    head = [p for n, p in model.named_parameters() if p.requires_grad and "lora" not in n.lower()]
    print(f"  trainable: {sum(p.numel() for p in lora)/1e6:.2f} M LoRA + "
          f"{sum(p.numel() for p in head)/1e6:.2f} M head", flush=True)
    opt = torch.optim.AdamW([{"params": lora, "lr": a.lr_lora},
                             {"params": head, "lr": a.lr_head}], weight_decay=a.weight_decay)

    vb = make_batches(va, "random", a.max_rows, a.token_budget, rng, shuffle=False)
    steps_per_epoch = max(1, len(make_batches(tr, a.batch_mode, a.max_rows, a.token_budget,
                                              random.Random(0), shuffle=False)) // a.accum)
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[a.lr_lora, a.lr_head], total_steps=total, pct_start=0.1,
        anneal_strategy="cos", cycle_momentum=False)

    t0 = time.time()
    hist, best, best_ep, oom = [], -2.0, 0, 0
    z = metrics(predict(model, tok, va, dev, vb, True), va)
    z["epoch"] = 0
    hist.append(z)
    print(f"  epoch  0 (zero-shot)  pearson {z['pearson']:+.4f}  spearman {z['spearman']:+.4f}  "
          f"sd {z['pred_std']:.3f}  [{(time.time()-t0)/60:.1f} min]", flush=True)

    stopped = "completed"
    for ep in range(1, a.epochs + 1):
        batches = make_batches(tr, a.batch_mode, a.max_rows, a.token_budget, rng, shuffle=True)
        model.train()
        for gi in range(0, len(batches), a.accum):
            group = batches[gi:gi + a.accum]
            n_rows = sum(len(b) for b in group) or 1
            opt.zero_grad(set_to_none=True)
            did = False
            for b in group:
                try:
                    li, lm = encode(tok, [tr[i]["ligand"] for i in b], dev)
                    ri, rm = encode(tok, [tr[i]["receptor"] for i in b], dev)
                    y = torch.tensor([[tr[i]["affinity"]] for i in b],
                                     dtype=torch.float32, device=dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        o = model(ligand_input_ids=li, receptor_input_ids=ri,
                                  ligand_attention_mask=lm, receptor_attention_mask=rm,
                                  labels=y)
                    (o["loss"].float() * (len(b) / n_rows)).backward()
                    did = True
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    oom += 1
                    if oom > 300:
                        raise RuntimeError("sustained GPU out-of-memory")
            if did:
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
                opt.step()
            if sched.last_epoch < total - 1:
                sched.step()

        m = metrics(predict(model, tok, va, dev, vb, True), va)
        m["epoch"] = ep
        m["minutes"] = round((time.time() - t0) / 60, 1)
        hist.append(m)
        (out / "history.json").write_text(json.dumps(hist, indent=1))
        flag = ""
        if m["unstable"] or m["diverged"]:
            flag = "  <- UNSTABLE"
        elif m["pearson"] > best:
            best, best_ep = m["pearson"], ep
            torch.save(trainable_state(model), out / "best.pt")
            flag = "  <- best"
        print(f"  epoch {ep:2d}  pearson {m['pearson']:+.4f}  spearman {m['spearman']:+.4f}  "
              f"within {m['within_r']:+.4f}  sd {m['pred_std']:.3f}  "
              f"[{m['minutes']:.0f} min, {oom} OOM]{flag}", flush=True)
        if m["diverged"]:
            stopped = "diverged"
            print("  DIVERGED -- stopping", flush=True)
            break
        if (time.time() - t0) / 3600 >= a.max_hours:
            stopped = "time_budget"
            print(f"  wall-clock budget of {a.max_hours} h reached -- stopping cleanly, "
                  f"best epoch {best_ep} retained", flush=True)
            break
        if best_ep and ep - best_ep >= a.patience:
            stopped = "early_stop"
            print(f"  early stop: no pearson improvement in {a.patience} epochs", flush=True)
            break

    usable = stopped != "diverged" and best_ep > 0
    (out / "summary.json").write_text(json.dumps(dict(
        tag=a.tag, arch="ankh2-ext1 + hierarchical_pooling (LoRA r16 a32 q,v)",
        train_split=a.train_split, val_split=a.val_split, n_train=len(tr), n_val=len(va),
        lr_lora=a.lr_lora, lr_head=a.lr_head, batch_mode=a.batch_mode, seed=a.seed,
        init=str(a.init) if a.init else None, monitor="pearson",
        epochs_run=hist[-1]["epoch"], best_epoch=best_ep, best=best if best_ep else None,
        stopped_reason=stopped, usable=usable, oom=oom,
        hours=round((time.time() - t0) / 3600, 2),
        zeroshot=hist[0], best_metrics=hist[best_ep] if best_ep else None, history=hist,
    ), indent=1))
    print(f"  done in {(time.time()-t0)/3600:.2f} h; stopped_reason={stopped}; "
          f"best pearson {best:+.4f} @ epoch {best_ep}; {oom} OOM skips\n"
          f"  >>> {'USABLE' if usable else 'NOT USABLE'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
