#!/usr/bin/env python3
"""train_head.py -- ProtT5 + ConvBERT-PAD affinity head on our peptide data.

Trains ONLY the head (11.04 M params), reading the frozen ProtT5 embeddings from
`cache/` instead of recomputing them. See `cache_embeddings.py` for why that is
exact. `--verify` checks the claim against the live backbone before training.

WHAT IS DIFFERENT FROM THE PPISEQ RECIPE, AND WHY
-------------------------------------------------
ppiseq trains with MSE on randomly-ordered batches of size 1. Two changes:

1. **Assay-grouped batches.** Each batch is drawn from ONE assay. This is what
   makes a ranking loss meaningful here: a ranking loss over a RANDOM batch
   optimises between-assay ordering, which every model in this project already
   does well (PPISeq zero-shot: between-receptor r 0.32) and which is not the
   question being asked. Ranking within an assay is the question, and it is the
   thing everything has failed at so far (47.3% and 45.4% of pairs ordered, i.e.
   at or below a coin flip).

   This is affordable because 82 % of our 1731 training rows sit in a multi-row
   assay, median within-assay pAff spread 0.72. On ppb_affinity it would not
   have been.

2. **MSE + within-batch margin ranking.** Pure MSE optimises absolute magnitude,
   and magnitude is dominated by the assay's offset -- which is how a model ends
   up memorising assay offsets while its within-assay ranking collapses. That
   exact pathology is documented on the Boltz arms and is visible in the PLM
   zero-shot numbers. `--rank-weight` adds ppiseq's own `margin_ranking` loss
   over the pairs inside each (single-assay) batch.

   `--rank-weight 0` reproduces plain MSE, so the change is measurable rather
   than assumed.

Two initialisations, `--arm`:
    warm      continue from the Phase-1 ConvBERT-PAD head (trained on
              ppb_affinity protein-protein data). Tests transfer.
    scratch   fresh head on the pretrained frozen backbone. Tests what our
              peptide data alone supports.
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
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.stats import pearsonr, spearmanr
from torch import nn

from ppiseq.layers import losses
from ppiseq.models.backbones import load_backbone
from ppiseq.training_utils import (get_collator_cls, get_model_embedding_name,
                                   get_model_name_from_ckpt, get_ppi_downstream_model)

HERE = Path(__file__).parent
REPRO = Path("/home/nilsbeham/ppiseq_reproduction_2026-08-06")
BASE_CFG = REPRO / "logs/run1_resolved_config.yaml"
PHASE1 = REPRO / "checkpoints/run1_prott5_convbert-pad_best_epoch3_step609/pytorch_model.bin"


# --------------------------------------------------------------- cache
class Cache:
    def __init__(self, split: str, root: Path):
        self.idx = json.loads((root / f"{split}_index.json").read_text())
        self.lig = np.load(root / f"{split}_ligand.npy", mmap_mode="r")
        self.rec = np.load(root / f"{split}_receptor.npy", mmap_mode="r")

    def __len__(self):
        return len(self.idx)

    def batch(self, ids: list[int], device) -> dict:
        """Pad a set of cached rows back into the (B, L, 1024) the head expects."""
        rows = [self.idx[i] for i in ids]
        Lm = max(r["ll"] for r in rows)
        Rm = max(r["rl"] for r in rows)
        B = len(rows)
        le = torch.zeros(B, Lm, 1024)
        re_ = torch.zeros(B, Rm, 1024)
        lm = torch.zeros(B, Lm, dtype=torch.long)
        rm = torch.zeros(B, Rm, dtype=torch.long)
        for b, r in enumerate(rows):
            le[b, :r["ll"]] = torch.from_numpy(np.asarray(self.lig[r["lo"]:r["lo"] + r["ll"]], dtype=np.float32))
            re_[b, :r["rl"]] = torch.from_numpy(np.asarray(self.rec[r["ro"]:r["ro"] + r["rl"]], dtype=np.float32))
            lm[b, :r["ll"]] = 1
            rm[b, :r["rl"]] = 1
        y = torch.tensor([[r["affinity"]] for r in rows], dtype=torch.float32)
        # assay ids ride along so the ranking loss can restrict itself to
        # within-assay pairs even when a batch mixes several assays.
        return dict(ligand_embed=le.to(device), receptor_embed=re_.to(device),
                    ligand_attention_mask=lm.to(device), receptor_attention_mask=rm.to(device),
                    labels=y.to(device), assays=[r["assay_id"] for r in rows])


class CachedBackbone(nn.Module):
    """Stands in for `BackbonePairEmbeddingExtraction` and hands back the cached
    tensors. Substituting the module rather than rewriting the head's `forward`
    means the head's arithmetic stays byte-identical to ppiseq's."""

    def __init__(self):
        super().__init__()
        self.pending = None

    def forward(self, *_args, **_kw):
        assert self.pending is not None, "CachedBackbone called with nothing staged"
        out, self.pending = self.pending, None
        return out


def run_head(model, b: dict):
    model.backbone.pending = (b["ligand_embed"], b["receptor_embed"])
    return model(ligand_input_ids=None, receptor_input_ids=None,
                 ligand_attention_mask=b["ligand_attention_mask"],
                 receptor_attention_mask=b["receptor_attention_mask"],
                 labels=None)["logits"]


# --------------------------------------------------------------- batching
def random_batches(index, max_rows: int, token_budget: int, rng: random.Random,
                   shuffle: bool) -> list[list[int]]:
    """Plain shuffled batches, for a dataset with no assay structure.

    ppb_affinity has no assay grouping -- every row is its own group -- so
    `assay_batches` would emit ~5655 batches of one row and a ranking loss would
    have no pairs to rank. Stage 1 is therefore pure MSE on random batches,
    which is also exactly what ppiseq's own recipe does.
    """
    order = list(range(len(index)))
    if shuffle:
        rng.shuffle(order)
    out, cur = [], []
    for i in order:
        trial = cur + [i]
        longest = max(index[j]["rl"] for j in trial)
        if cur and (len(trial) > max_rows or len(trial) * longest > token_budget):
            out.append(cur)
            cur = [i]
        else:
            cur = trial
    if cur:
        out.append(cur)
    return out


def assay_batches(index, max_rows: int, token_budget: int, rng: random.Random,
                  shuffle: bool) -> list[list[int]]:
    """One batch per assay, split when it is too big to fit.

    Token budget is rows x longest-receptor-in-batch, because the head's
    attention is quadratic in the padded length: 4 rows of 2000 tokens costs far
    more than 20 rows of 400. A fixed row count would either waste the card on
    short assays or blow up on the long ones.
    """
    by: dict[str, list[int]] = {}
    for i, r in enumerate(index):
        by.setdefault(r["assay_id"], []).append(i)
    out = []
    keys = list(by)
    if shuffle:
        rng.shuffle(keys)
    for k in keys:
        members = by[k][:]
        if shuffle:
            rng.shuffle(members)
        cur: list[int] = []
        for i in members:
            trial = cur + [i]
            longest = max(index[j]["rl"] for j in trial)
            if cur and (len(trial) > max_rows or len(trial) * longest > token_budget):
                out.append(cur)
                cur = [i]
            else:
                cur = trial
        if cur:
            out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out


def mixed_batches(index, max_rows: int, token_budget: int, rng: random.Random,
                  shuffle: bool) -> list[list[int]]:
    """Pack several small assays into one batch, keeping ranking pairs within-assay.

    Pure `assay_batches` on our 1528-row training core yields 552 batches with a
    MEDIAN SIZE OF 1 -- 303 of 575 assays are singletons, and 92 % of batches
    hold under 8 rows. A one-row batch gives a maximally noisy gradient and
    contributes nothing at all to the ranking loss, so most of the training
    signal is spent on batches that cannot express the objective.

    Packing fixes the gradient noise without changing the objective: the ranking
    term still only ever compares rows from the SAME assay (see
    `_grouped_ranking`), so between-assay offsets stay unranked exactly as in
    `assay` mode. Only MSE sees the batch as a whole, and MSE is per-row anyway.

    Groups are packed in order of longest receptor so that rows sharing a batch
    have similar lengths. Padding is rows x longest, so mixing a 40-token peptide
    assay with a 2000-token one would spend the whole budget on padding and
    defeat the point. Batch ORDER is then shuffled, so the length sort does not
    leak into the optimisation order.
    """
    groups = assay_batches(index, max_rows, token_budget, rng, shuffle)
    groups.sort(key=lambda g: max(index[j]["rl"] for j in g))
    out, cur = [], []
    for g in groups:
        trial = cur + g
        longest = max(index[j]["rl"] for j in trial)
        if cur and (len(trial) > max_rows or len(trial) * longest > token_budget):
            out.append(cur)
            cur = list(g)
        else:
            cur = trial
    if cur:
        out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out


def accum_groups(batches: list[list[int]], accum_samples: int) -> list[list[list[int]]]:
    """Chunk micro-batches into groups of >= `accum_samples` rows: one optimiser step each.

    THIS IS THE FIX FOR THE DIVERGENCE. ppiseq trains with batch size 1 and
    gradient accumulation 32, so every optimiser step sees exactly 32 samples,
    and their peak lr 5e-4 is tuned against that. The token-budgeted batching
    here produced a VARIABLE step size -- mean 19.3 rows, minimum 7 -- i.e. a
    gradient up to 4.5x noisier than the one that lr was chosen for, taking 1.4x
    as many steps per epoch. All three stage-1 seeds blew up to all-NaN within
    an epoch of the warmup ending. Grad clipping at 1.0 was already on and did
    not save them.

    Accumulating back up to a fixed sample count restores ppiseq's effective
    batch while keeping the token budget as the memory guard it exists to be.
    `--accum-samples 1` reproduces the old step-per-batch behaviour.
    """
    out, cur, n = [], [], 0
    for b in batches:
        cur.append(b)
        n += len(b)
        if n >= accum_samples:
            out.append(cur)
            cur, n = [], 0
    if cur:
        # The remainder is a partial step. Left alone it can be a SINGLE row --
        # exactly the maximally-noisy update this function exists to prevent, and
        # it would land once per epoch. Fold it into the previous step unless it
        # is already at least half a step on its own.
        if out and n < accum_samples // 2:
            out[-1].extend(cur)
        else:
            out.append(cur)
    return out


# --------------------------------------------------------------- metrics
def evaluate(model, cache: Cache, device, batches) -> dict:
    model.eval()
    preds = np.full(len(cache), np.nan)
    with torch.no_grad():
        for ids in batches:
            b = cache.batch(ids, device)
            preds[ids] = run_head(model, b).float().reshape(-1).cpu().numpy()
    model.train()
    label = np.array([r["affinity"] for r in cache.idx])
    assay = np.array([r["assay_id"] for r in cache.idx])
    ok = np.isfinite(preds)
    p, l, a = preds[ok], label[ok], assay[ok]
    # A diverged head emits NaN for every row. That is a real outcome of a too-hot
    # learning rate and must be REPORTED, not raised: crashing here killed six
    # configurations of the lr sweep and lost the information that they diverged.
    if len(p) < 2 or p.std() == 0:
        return dict(n=int(ok.sum()), n_nan=int((~ok).sum()), diverged=True,
                    unstable=True, spearman=0.0, pearson=0.0, within_r=0.0,
                    pairs_ordered=0.5, rmse=float("nan"), pred_std=0.0,
                    label_std=float(label.std()), n_within=0, n_pairs=0)
    df = pd.DataFrame(dict(p=p, l=l, a=a))
    d = df[df.groupby("a").a.transform("size") >= 2]
    pc = d.p - d.groupby("a").p.transform("mean")
    lc = d.l - d.groupby("a").l.transform("mean")
    ordered = total = 0
    for _, g in d.groupby("a"):
        v, w = g.p.values, g.l.values
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                if w[i] == w[j]:
                    continue
                total += 1
                ordered += (v[i] - v[j]) * (w[i] - w[j]) > 0
    return dict(
        n=int(ok.sum()),
        spearman=float(spearmanr(p, l).correlation),
        pearson=float(pearsonr(p, l).statistic),
        within_r=float(pearsonr(pc, lc).statistic) if pc.std() > 0 and lc.std() > 0 else 0.0,
        pairs_ordered=float(ordered / total) if total else 0.5,
        rmse=float(np.sqrt(np.mean((p - l) ** 2))),
        pred_std=float(p.std()), label_std=float(l.std()),
        n_within=int(len(d)), n_pairs=int(total),
        n_nan=int((~ok).sum()), diverged=False,
        # A head on its way to NaN widens its output spread first. Seed 23 of the
        # diverged stage-1 batch reached pred sd 3.232 against a label sd of 1.76
        # one full epoch BEFORE every prediction went NaN, so the all-NaN test
        # alone catches the blow-up a checkpoint too late. Anything predicting a
        # 3x wider range than the labels actually occupy is not a usable model
        # whether or not it goes on to overflow.
        unstable=bool(p.std() > 3.0 * l.std()),
    )


# --------------------------------------------------------------- build
def build(arm: str, cfg, device, init_head=None):
    model_name = get_model_name_from_ckpt(cfg.ckpt)
    backbone, tokenizer = load_backbone(ckpt=cfg.ckpt, use_lora=False, rank=0, alpha=0,
                                        dropout=0.0, target_modules=None, bias="none")
    model = get_ppi_downstream_model(backbone=backbone, model_name=model_name, cfg=cfg,
                                     embedding_name=get_model_embedding_name(cfg.ckpt))
    if arm == "warm":
        src = init_head or PHASE1
        sd = torch.load(src, map_location="cpu", weights_only=False)
        sd = sd["head"] if isinstance(sd, dict) and "head" in sd else sd
        before = {k: v.detach().clone() for k, v in model.state_dict().items()
                  if not k.startswith("backbone.")}
        model.load_state_dict(sd, strict=False)
        moved = sum(1 for k, v in model.state_dict().items()
                    if k in before and not torch.equal(before[k], v))
        assert moved == len(before), f"Phase-1 head incomplete: {moved}/{len(before)}"
        print(f"  warm start from {Path(src).name}: head {moved}/{len(before)} "
              f"tensors loaded", flush=True)
        del sd, before
    else:
        print("  scratch: fresh head", flush=True)
    return model, tokenizer, model_name


def verify(model, tokenizer, model_name, cfg, cache: Cache, device, n: int = 12):
    """Prove the cache reproduces the live backbone before trusting a sweep to it."""
    live_bb = model.backbone
    rows = [json.loads(l) for l in (HERE / "data/val.jsonl").read_text().splitlines()][:n]
    collator = get_collator_cls(cfg.architecture)(
        tokenizer=tokenizer, model_name=model_name, max_length=cfg.max_length,
        labels_preprocessing_function=None)
    model.eval()
    live = []
    with torch.no_grad():
        for r in rows:
            b = collator([{"ligand": r["ligand"], "receptor": r["receptor"], "affinity": 0.0}])
            b = {k: v.to(device) for k, v in b.items()}
            live.append(float(model(**{k: v for k, v in b.items() if k != "labels"})["logits"].reshape(-1)[0]))
    model.backbone = CachedBackbone().to(device)
    cached = []
    with torch.no_grad():
        for i in range(len(rows)):
            cached.append(float(run_head(model, cache.batch([i], device)).reshape(-1)[0]))
    d = np.abs(np.array(live) - np.array(cached))
    print(f"  cache check on {n} rows: max |live-cached| = {d.max():.2e}, "
          f"mean {d.mean():.2e}", flush=True)
    # fp16 storage of values around 1e0 carries ~1e-3 absolute error; anything
    # beyond that means the cache is not what the live model would have seen.
    assert d.max() < 5e-2, f"cache diverges from the live backbone by {d.max():.3e}"
    model.train()
    return live_bb


def _margin_ranking(logits: torch.Tensor, targets: torch.Tensor,
                    margin: float = 0.5) -> torch.Tensor:
    """ppiseq's `compute_margin_ranking_loss`, with two fixes.

    1. **Shape bug at batch size exactly 2.** Upstream does
       `-torch.combinations(t).diff(dim=1).sign().squeeze()`. With 2 rows there
       is exactly one pair, so `.squeeze()` removes BOTH dimensions and yields a
       0-d tensor while the inputs are still 1-d -- torch then refuses with
       "All input tensors should have same dimension". Our 2-row assays are the
       single most common multi-row size (165 of 575 assays are size 2-3), so
       upstream's version cannot be used here at all. `.reshape(-1)` instead of
       `.squeeze()`.

    2. **Ties are dropped.** `sign()` returns 0 for equal targets, and
       `margin_ranking_loss` with target 0 contributes a constant `margin` with
       no gradient -- harmless to learning but it inflates the reported loss by
       an amount that depends on how many ties a batch happens to contain, which
       makes the loss curve unreadable. Pairs with equal labels carry no ranking
       information; excluding them is what the metric does too.
    """
    t = targets.reshape(-1)
    o = logits.reshape(-1)
    pt = torch.combinations(t)
    po = torch.combinations(o)
    sign = torch.sign(pt[:, 0] - pt[:, 1])
    keep = sign != 0
    if not bool(keep.any()):
        return logits.sum() * 0.0
    return torch.nn.functional.margin_ranking_loss(
        po[keep, 0], po[keep, 1], sign[keep], margin=margin)


def _grouped_ranking(logits: torch.Tensor, labels: torch.Tensor,
                     assays: list, margin: float) -> torch.Tensor:
    """Margin ranking over within-assay pairs only, averaged across the assays present.

    In `assay` batch mode there is exactly one group and this reduces to
    `_margin_ranking`. In `mixed` mode it is what keeps the objective unchanged:
    rows from different assays share a batch for gradient-noise reasons but are
    never compared to each other, so the loss still asks the within-assay
    question and never rewards learning between-assay offsets.
    """
    pos: dict = {}
    for k, a in enumerate(assays):
        pos.setdefault(a, []).append(k)
    flat_o, flat_t = logits.reshape(-1), labels.reshape(-1)
    terms = [
        _margin_ranking(flat_o[torch.tensor(ix, device=logits.device)],
                        flat_t[torch.tensor(ix, device=logits.device)], margin)
        for ix in pos.values() if len(ix) >= 2
    ]
    if not terms:
        return logits.sum() * 0.0
    return torch.stack(terms).mean()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["warm", "scratch"], required=True,
                    help="warm = start from --init-head (default: the Phase-1 head)")
    ap.add_argument("--init-head", type=Path, default=None,
                    help="head to warm-start from; omit to use the ORIGINAL Phase-1 head. "
                         "Stage 2 must point this at the clean stage-1 head.")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--batch-mode", choices=["assay", "mixed", "random"], default="assay")
    ap.add_argument("--accum-samples", type=int, default=32,
                    help="rows per optimiser step; micro-batches are accumulated up to "
                         "this many. 32 reproduces ppiseq's batch 1 x accum 32, which is "
                         "what their lr was tuned against. 1 = step per micro-batch.")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--rank-weight", type=float, default=1.0)
    ap.add_argument("--mse-weight", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--max-rows", type=int, default=16)
    ap.add_argument("--token-budget", type=int, default=8000)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--monitor", default="within_r")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cache", type=Path, default=HERE / "cache")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--save-final", action="store_true",
                    help="save head_final.pt at the LAST epoch and disable early stopping. "
                         "For the refit on all 1828 rows, where --val-split is inside the "
                         "training data and so cannot select anything: the epoch count comes "
                         "from the honestly-held-out grid instead.")
    a = ap.parse_args()

    tag = a.tag or f"{a.arm}_lr{a.lr:g}_rank{a.rank_weight:g}_s{a.seed}"
    out = HERE / "out" / tag
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    rng = random.Random(a.seed)
    device = "cuda"

    cfg = OmegaConf.load(BASE_CFG)
    tr, va = Cache(a.train_split, a.cache), Cache(a.val_split, a.cache)
    make_batches = {"assay": assay_batches, "mixed": mixed_batches,
                    "random": random_batches}[a.batch_mode]
    model, tokenizer, model_name = build(a.arm, cfg, device, a.init_head)
    model = model.to(device)

    if a.verify:
        verify(model, tokenizer, model_name, cfg, va, device)
    else:
        model.backbone = CachedBackbone().to(device)
    for p in model.parameters():
        p.requires_grad_(True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  trainable {trainable/1e6:.2f} M (head only -- backbone is cached, not a parameter)",
          flush=True)

    val_batches = make_batches(va.idx, a.max_rows, a.token_budget, rng, shuffle=False)
    mse = losses.get("mse")
    rank = _grouped_ranking   # within-assay pairs only, whatever the batch mode

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    _probe = make_batches(tr.idx, a.max_rows, a.token_budget, rng, shuffle=True)
    n_batches = len(_probe)
    # The schedule must be indexed by OPTIMISER steps. Counting micro-batches
    # instead is how the warmup ended up 1.4x shorter than ppiseq's in wall terms.
    n_steps_ep = len(accum_groups(_probe, a.accum_samples))
    total_steps = n_steps_ep * a.epochs
    warm = max(1, int(a.warmup_frac * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) *
        (0.5 * (1 + math.cos(math.pi * min(1.0, max(0, s - warm) / max(1, total_steps - warm))))))
    _sizes = sorted(len(b) for b in _probe)
    print(f"  {n_batches} {a.batch_mode}-batches/epoch (median {_sizes[len(_sizes)//2]} rows) "
          f"-> {n_steps_ep} optimiser steps/epoch x {a.epochs} epochs = {total_steps}, "
          f"warmup {warm}\n  accum {a.accum_samples} rows/step   "
          f"loss = {a.mse_weight:g}*MSE + {a.rank_weight:g}*margin_rank"
          f"(margin {a.margin:g})   lr {a.lr:g} wd {a.weight_decay:g}", flush=True)

    hist = []
    z = evaluate(model, va, device, val_batches)
    z["epoch"] = 0
    hist.append(z)
    print(f"  epoch  0 (zero-shot)  pearson {z['pearson']:+.4f}  spearman {z['spearman']:+.4f}  "
          f"within_r {z['within_r']:+.4f}  "
          f"pairs {z['pairs_ordered']:.3f}  sd {z['pred_std']:.3f}", flush=True)

    best, best_ep, oom = -1e9, 0, 0
    stopped_reason, unstable_epochs = "epoch_cap", []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        batches = make_batches(tr.idx, a.max_rows, a.token_budget, rng, shuffle=True)
        for grp in accum_groups(batches, a.accum_samples):
            n_rows = sum(len(ids) for ids in grp)
            opt.zero_grad(set_to_none=True)
            contributed = False
            for ids in grp:
                try:
                    b = tr.batch(ids, device)
                    logits = run_head(model, b)
                    loss = a.mse_weight * mse(logits, b["labels"])
                    if a.rank_weight:
                        loss = loss + a.rank_weight * rank(logits, b["labels"],
                                                           b["assays"], a.margin)
                    # Weight by share of the step's rows so the accumulated
                    # gradient is the mean over all n_rows, not the mean of
                    # per-batch means -- otherwise a 1-row batch would carry the
                    # same weight as a 16-row one and the effective batch size
                    # would still be variable, which is the bug being fixed.
                    (loss * (len(ids) / n_rows)).backward()
                    contributed = True
                except (torch.OutOfMemoryError, RuntimeError) as e:
                    if "out of memory" not in str(e).lower():
                        raise
                    torch.cuda.empty_cache()
                    oom += 1
                    print(f"| WARNING: OOM on a {len(ids)}-row batch, skipped ({oom} total)",
                          flush=True)
                    if oom > 200:
                        raise RuntimeError("aborted: sustained GPU out-of-memory") from e
            if contributed:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            # step the schedule either way: it is indexed by planned steps, and
            # skipping it on an all-OOM group would desync warmup from the epoch.
            sched.step()

        m = evaluate(model, va, device, val_batches)
        m["epoch"] = ep
        m["lr"] = sched.get_last_lr()[0]
        hist.append(m)
        (out / "history.json").write_text(json.dumps(hist, indent=1))
        if a.save_final:
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()
                        if not k.startswith("backbone.")}, out / "head_final.pt")
        flag = ""
        if m.get("unstable"):
            unstable_epochs.append(ep)
            flag = "  <- UNSTABLE (pred sd > 3x label sd)"
        # An unstable epoch must never become the saved checkpoint. The monitor
        # can still look good while the head is already blowing up, and that is
        # exactly the checkpoint that would then be quoted as a result.
        elif not a.save_final and m[a.monitor] > best:
            best, best_ep = m[a.monitor], ep
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()
                        if not k.startswith("backbone.")}, out / "head_best.pt")
            flag = "  <- best"
        print(f"  epoch {ep:2d}  pearson {m['pearson']:+.4f}  spearman {m['spearman']:+.4f}  "
              f"within_r {m['within_r']:+.4f}  "
              f"pairs {m['pairs_ordered']:.3f}  sd {m['pred_std']:.3f}{flag}", flush=True)
        if m.get("diverged"):
            stopped_reason = "diverged"
            print(f"  DIVERGED at epoch {ep} (all {m['n_nan']} predictions NaN) -- "
                  f"lr {a.lr:g} is too hot for this head. Stopping.", flush=True)
            break
        if not a.save_final and best_ep and ep - best_ep >= a.patience:
            stopped_reason = "early_stop"
            print(f"  early stop: no {a.monitor} improvement in {a.patience} epochs", flush=True)
            break

    # `diverged` / `stopped_reason` / `unstable` sit at the TOP LEVEL on purpose.
    # Three stage-1 runs blew up to all-NaN and were reported as finished results
    # because the summary only carried `best_metrics`, which is the pre-crash
    # epoch and looks entirely healthy. Any reader of this file -- human or
    # script -- must be able to see that the run failed without opening the log.
    diverged = stopped_reason == "diverged"
    usable = not diverged and not unstable_epochs and (a.save_final or best_ep > 0)
    summary = dict(tag=tag, arm=a.arm, lr=a.lr, batch_mode=a.batch_mode,
                   accum_samples=a.accum_samples, rank_weight=a.rank_weight,
                   mse_weight=a.mse_weight, weight_decay=a.weight_decay, seed=a.seed,
                   train_split=a.train_split, val_split=a.val_split,
                   n_train=len(tr), n_val=len(va),
                   selection="fixed_epochs" if a.save_final else "best_on_val",
                   diverged=diverged, stopped_reason=stopped_reason,
                   unstable=bool(unstable_epochs), unstable_epochs=unstable_epochs,
                   usable=usable,
                   epochs_run=hist[-1]["epoch"], best_epoch=best_ep,
                   monitor=a.monitor, best=best if best_ep else None, oom=oom,
                   minutes=round((time.time() - t0) / 60, 1),
                   zeroshot=hist[0],
                   best_metrics=hist[best_ep] if best_ep else None, history=hist)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    verdict = ("USABLE" if usable else
               f"NOT USABLE ({stopped_reason}" +
               (f", unstable at epochs {unstable_epochs}" if unstable_epochs else "") + ")")
    print(f"  done in {summary['minutes']} min; stopped_reason={stopped_reason}; "
          f"best {a.monitor} {best:+.4f} @ epoch {best_ep}; {oom} OOM skips\n"
          f"  >>> {verdict}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
