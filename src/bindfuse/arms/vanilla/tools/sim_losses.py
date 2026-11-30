#!/usr/bin/env python3
"""
sim_losses.py -- trainable simulation of the affinity fine-tune, so candidate
losses can be compared by what they DO to a model rather than by where their
per-pair minimum sits.

The point of the exercise
-------------------------
A per-pair argmin says Huber-on-magnitude wants a shrunken difference. It does
not say whether swapping the loss recovers anything, because the real question
is what happens over many gradient steps when the model has only PARTIAL skill
and the labels are noisy. So: build a small model that cannot fully solve the
task, train it under each candidate loss with the same assay-group batching the
real trainer uses, and measure the same three numbers the console monitor prints.

Structure copied from the real dataset
--------------------------------------
  assay size distribution   long tail, median 1, p99 ~15, max 41  (val, measured)
  within-assay label spread sd 0.710                              (measured)
  between-assay offsets     the dominant variance component       (measured)
  label noise               sd 0.25 (median replicate spread)     (measured)
  batching                  groups of 4 drawn from one assay      (AssayGroupSampler)

`skill` is the knob that matters: it sets how much of the true within-assay
signal is present in the model's inputs at all. skill=0 is an unlearnable task
(no loss can help); skill=1 is fully determined. The real system sits somewhere
in between and we do not know where, which is exactly why this is swept.
"""
from __future__ import annotations
import argparse, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

# ---------------------------------------------------------------- data

def true_weights(d=32, seed=1234):
    """The ground-truth mapping. MUST be shared by train and val, or the model
    is asked to generalise to a different universe and every loss scores zero."""
    return torch.randn(d, generator=torch.Generator().manual_seed(seed)) / math.sqrt(d)


def make_data(n_rows=3156, n_assays=436, skill=0.5, label_noise=0.25,
              within_sd=0.710, between_sd=1.33, d=32, seed=0, w_true=None):
    """Return (X, y, assay) with a controllable amount of recoverable signal."""
    g = torch.Generator().manual_seed(seed)
    # assay sizes: long-tailed, like the real thing
    w = torch.rand(n_assays, generator=g) ** 3
    sizes = torch.clamp((w / w.sum() * n_rows).round(), min=1).long()
    assay = torch.repeat_interleave(torch.arange(n_assays), sizes)[:n_rows]
    n_rows = len(assay)

    X = torch.randn(n_rows, d, generator=g)
    # the recoverable part of the within-assay signal lives in the inputs
    if w_true is None:
        w_true = true_weights(d)
    latent = X @ w_true
    latent = (latent - latent.mean()) / latent.std()
    # the rest of the within-assay variation is invisible to the model forever
    hidden = torch.randn(n_rows, generator=g)
    within = (skill * latent + math.sqrt(max(0.0, 1 - skill**2)) * hidden) * within_sd

    offs = torch.randn(n_assays, generator=g) * between_sd
    y_true = within + offs[assay]
    y = y_true + torch.randn(n_rows, generator=g) * label_noise
    return X, y, assay, within, latent


def assay_batches(assay, group=4, seed=0):
    """AssayGroupSampler: each batch is drawn from a single assay where possible."""
    rng = np.random.default_rng(seed)
    byassay = {}
    for i, a in enumerate(assay.tolist()):
        byassay.setdefault(a, []).append(i)
    keys = list(byassay)
    rng.shuffle(keys)
    out = []
    for k in keys:
        idx = byassay[k][:]
        rng.shuffle(idx)
        for s in range(0, len(idx), group):
            out.append(idx[s:s + group])
    rng.shuffle(out)
    return out

# ---------------------------------------------------------------- losses

def _pairs(pred, targ):
    n = len(pred)
    if n < 2:
        return None
    i, j = torch.triu_indices(n, n, offset=1)
    return pred[i] - pred[j], targ[i] - targ[j]


def pair_term(kind, pred, targ, *, margin=1.0, gap=0.0, clamp=3.0, delta=1.0):
    p = _pairs(pred, targ)
    if p is None:
        return pred.sum() * 0.0
    dp, dt = p
    if gap > 0:                       # AbRank-style: drop pairs inside the noise band
        keep = dt.abs() >= gap
        if keep.sum() == 0:
            return pred.sum() * 0.0
        dp, dt = dp[keep], dt[keep]
    s = torch.sign(dt)
    if kind == "huber":               # what Boltz-2 ships today
        return F.huber_loss(dp, dt, delta=delta, reduction="mean")
    if kind == "ranknet":             # logistic on the sign
        return F.softplus(-s * dp).mean()
    if kind == "ranknet_w":           # logistic, weighted by how big the gap is
        w = dt.abs().clamp(max=clamp)
        return (w * F.softplus(-s * dp)).sum() / w.sum().clamp(min=1e-6)
    if kind == "hinge":               # AbRank margin loss
        return F.relu(margin - s * dp).mean()
    if kind == "none":
        return pred.sum() * 0.0
    raise ValueError(kind)


def var_hinge(pred, floor):
    """VICReg-style one-sided penalty: costs nothing unless spread drops below floor."""
    return F.relu(floor - pred.std()) if len(pred) > 1 else pred.sum() * 0.0

# ---------------------------------------------------------------- metrics

def evaluate(model, X, y, assay, within, tag=""):
    model.eval()
    with torch.no_grad():
        p = model(X).squeeze(-1)
    df_a = assay.numpy()
    pn, yn = p.numpy(), y.numpy()
    # within-assay: remove the assay mean from both sides
    import pandas as pd
    d = pd.DataFrame({"a": df_a, "p": pn, "y": yn})
    big = d[d.groupby("a").p.transform("size") >= 2].copy()
    if len(big) > 2:
        big["pw"] = big.p - big.groupby("a").p.transform("mean")
        big["yw"] = big.y - big.groupby("a").y.transform("mean")
        wr = np.corrcoef(big.pw, big.yw)[0, 1] if big.pw.std() > 1e-9 else 0.0
        spread = big.pw.std() / big.yw.std()
        # pair accuracy
        acc, n = 0, 0
        for a, g in big.groupby("a"):
            v, q = g.yw.values, g.pw.values
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    if v[i] == v[j]:
                        continue
                    acc += (np.sign(v[i] - v[j]) == np.sign(q[i] - q[j])); n += 1
        pa = acc / max(n, 1)
    else:
        wr, spread, pa = 0.0, 0.0, 0.5
    overall = np.corrcoef(pn, yn)[0, 1]
    model.train()
    return dict(within_r=wr, spread=spread, pair_acc=pa, overall_r=overall,
                mae=float(np.abs(pn - yn).mean()))

# ---------------------------------------------------------------- train

def run(cfg, Xtr, ytr, atr, wtr, Xva, yva, ava, wva, epochs=12, seed=0, d=32):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(),
                          nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    floor = cfg.get("var_floor", 0.0)
    hist = []
    for ep in range(epochs):
        for b in assay_batches(atr, group=4, seed=seed * 100 + ep):
            idx = torch.tensor(b)
            pred = model(Xtr[idx]).squeeze(-1)
            targ = ytr[idx]
            loss = F.huber_loss(pred, targ, delta=0.5) * cfg.get("w_abs", 1.0)
            loss = loss + cfg.get("w_pair", 1.0) * pair_term(
                cfg["pair"], pred, targ, margin=cfg.get("margin", 1.0),
                gap=cfg.get("gap", 0.0))
            if floor > 0:
                loss = loss + cfg.get("w_var", 1.0) * var_hinge(pred, floor)
            opt.zero_grad(); loss.backward(); opt.step()
        hist.append(evaluate(model, Xva, yva, ava, wva))
    return hist
