#!/usr/bin/env python3
"""
Sweep 2 -- faithful to the actual setup in the one way that matters most:
the real model is PRETRAINED. It already has within-assay skill (val within-r
0.202) before our fine-tune touches it, and the question is what each loss does
to skill that already exists. A from-scratch toy model answers a different
question. So: pretrain on held-out assays, then fine-tune, then measure.
"""
import sys
sys.path.insert(0, "/home/nilsbeham/boltz_finetune/run_003_arch_verify/tools")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .sim_losses import make_data, true_weights, evaluate, assay_batches, pair_term, var_hinge

D = 32

def net():
    return nn.Sequential(nn.Linear(D,64), nn.GELU(), nn.Linear(64,64), nn.GELU(), nn.Linear(64,1))

def pretrain(W, skill, seed, steps=1500):
    """Give the model genuine partial skill on data it will never see again."""
    X,y,a,_,_ = make_data(6000, 800, skill=skill, seed=5000+seed, d=D, w_true=W)
    m = net(); torch.manual_seed(seed)
    m = net()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(steps):
        i = torch.randint(0, len(X), (64,))
        loss = F.huber_loss(m(X[i]).squeeze(-1), y[i], delta=0.5)
        opt.zero_grad(); loss.backward(); opt.step()
    return m

def finetune(m, cfg, Xtr,ytr,atr, Xva,yva,ava, epochs, seed, lr=3e-4):
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    hist=[evaluate(m, Xva,yva,ava,None)]
    for ep in range(epochs):
        for b in assay_batches(atr, group=4, seed=seed*100+ep):
            idx=torch.tensor(b); pred=m(Xtr[idx]).squeeze(-1); targ=ytr[idx]
            loss = F.huber_loss(pred,targ,delta=0.5)*cfg.get("w_abs",1.0)
            loss = loss + cfg.get("w_pair",1.0)*pair_term(cfg["pair"],pred,targ,
                        margin=cfg.get("margin",1.0), gap=cfg.get("gap",0.0))
            if cfg.get("var_floor",0)>0:
                loss = loss + cfg.get("w_var",1.0)*var_hinge(pred,cfg["var_floor"])
            opt.zero_grad(); loss.backward(); opt.step()
        hist.append(evaluate(m,Xva,yva,ava,None))
    return hist

CONFIGS = {
 "abs only (control)":        dict(pair="none",      w_pair=0.0),
 "abs + huber pair [NOW]":    dict(pair="huber",     w_pair=1.0),
 "abs + huber, gap>=1.0":     dict(pair="huber",     w_pair=1.0, gap=1.0),
 "abs + ranknet":             dict(pair="ranknet",   w_pair=1.0),
 "abs + ranknet |d|-weight":  dict(pair="ranknet_w", w_pair=1.0),
 "abs + hinge m=1, gap>=1.0": dict(pair="hinge",     w_pair=1.0, margin=1.0, gap=1.0),
 "abs + huber + var-floor":   dict(pair="huber",     w_pair=1.0, var_floor=0.5, w_var=2.0),
 "abs + ranknet_w + var-floor":dict(pair="ranknet_w",w_pair=1.0, var_floor=0.5, w_var=2.0),
}
SKILL  = float(sys.argv[1]) if len(sys.argv)>1 else 0.3
EPOCHS = int(sys.argv[2]) if len(sys.argv)>2 else 10
SEEDS  = list(range(int(sys.argv[3]) if len(sys.argv)>3 else 4))

W = true_weights(D)
Xtr,ytr,atr,_,_ = make_data(3156, 436, skill=SKILL, seed=11, d=D, w_true=W)
Xva,yva,ava,_,lva = make_data(1098, 588, skill=SKILL, seed=99, d=D, w_true=W)
print(f"skill={SKILL} epochs={EPOCHS} seeds={len(SEEDS)}  (PRETRAINED start)")
base=[]
for s in SEEDS:
    m=pretrain(W,SKILL,s); base.append(evaluate(m,Xva,yva,ava,None))
print(f"pretrained start:  within-r {np.mean([b['within_r'] for b in base]):.3f}   "
      f"spread {np.mean([b['spread'] for b in base]):.2f}   "
      f"pair acc {100*np.mean([b['pair_acc'] for b in base]):.1f}%\n")
print(f"{'loss':>28} {'ep1':>6} {'ep3':>6} {'final':>6} {'best':>6} {'spread':>7} {'pairacc':>8}")
for name,cfg in CONFIGS.items():
    hs=[finetune(pretrain(W,SKILL,s),cfg,Xtr,ytr,atr,Xva,yva,ava,EPOCHS,s) for s in SEEDS]
    g=lambda k: np.mean([h[k]["within_r"] for h in hs])
    print(f"{name:>28} {g(1):>6.3f} {g(min(3,EPOCHS)):>6.3f} {g(EPOCHS):>6.3f} "
          f"{np.mean([max(x['within_r'] for x in h) for h in hs]):>6.3f} "
          f"{np.mean([h[EPOCHS]['spread'] for h in hs]):>7.2f} "
          f"{100*np.mean([h[EPOCHS]['pair_acc'] for h in hs]):>7.1f}%")
