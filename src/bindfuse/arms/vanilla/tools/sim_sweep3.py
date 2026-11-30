#!/usr/bin/env python3
"""
Sweep 3 -- calibrated. Pretraining is stopped at the point where the toy model
reproduces the real model's starting condition (val within-assay r = 0.202),
so the experiment asks the right question: given skill that ALREADY EXISTS,
what does each fine-tuning loss do to it?
"""
import sys
sys.path.insert(0,"/home/nilsbeham/boltz_finetune/run_003_arch_verify/tools")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .sim_losses import make_data, true_weights, evaluate, assay_batches, pair_term, var_hinge
D=32
def net(): return nn.Sequential(nn.Linear(D,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,1))

def pretrain(W, skill, seed, steps=500):
    X,y,a,_,_ = make_data(20000,2000,skill=skill,seed=5000+seed,d=D,w_true=W)
    torch.manual_seed(seed); m=net(); opt=torch.optim.AdamW(m.parameters(),lr=3e-3)
    for _ in range(steps):
        i=torch.randint(0,len(X),(128,))
        loss=F.huber_loss(m(X[i]).squeeze(-1),y[i],delta=0.5)
        opt.zero_grad(); loss.backward(); opt.step()
    return m

def finetune(m,cfg,Xtr,ytr,atr,Xva,yva,ava,epochs,seed,lr=3e-4):
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-4)
    hist=[evaluate(m,Xva,yva,ava,None)]
    for ep in range(epochs):
        for b in assay_batches(atr,group=4,seed=seed*100+ep):
            idx=torch.tensor(b); pred=m(Xtr[idx]).squeeze(-1); targ=ytr[idx]
            loss=F.huber_loss(pred,targ,delta=0.5)*cfg.get("w_abs",1.0)
            loss=loss+cfg.get("w_pair",1.0)*pair_term(cfg["pair"],pred,targ,
                    margin=cfg.get("margin",1.0),gap=cfg.get("gap",0.0))
            if cfg.get("var_floor",0)>0:
                loss=loss+cfg.get("w_var",1.0)*var_hinge(pred,cfg["var_floor"])
            opt.zero_grad(); loss.backward(); opt.step()
        hist.append(evaluate(m,Xva,yva,ava,None))
    return hist

CONFIGS={
 "abs only (control)":         dict(pair="none",     w_pair=0.0),
 "abs + huber pair [SHIPPED]": dict(pair="huber",    w_pair=1.0),
 "  ^ + gap>=0.25":            dict(pair="huber",    w_pair=1.0, gap=0.25),
 "  ^ + gap>=0.50":            dict(pair="huber",    w_pair=1.0, gap=0.50),
 "  ^ + gap>=1.00":            dict(pair="huber",    w_pair=1.0, gap=1.00),
 "ranknet":                    dict(pair="ranknet",  w_pair=1.0),
 "ranknet |d|-weighted":       dict(pair="ranknet_w",w_pair=1.0),
 "ranknet, gap>=1.00":         dict(pair="ranknet",  w_pair=1.0, gap=1.00),
 "hinge m=1, gap>=1.00":       dict(pair="hinge",    w_pair=1.0, margin=1.0, gap=1.00),
 "huber + var-floor 0.5":      dict(pair="huber",    w_pair=1.0, var_floor=0.5, w_var=2.0),
 "hinge gap>=1 + var-floor":   dict(pair="hinge",    w_pair=1.0, margin=1.0, gap=1.0,
                                    var_floor=0.5, w_var=2.0),
}
SKILL=float(sys.argv[1]) if len(sys.argv)>1 else 0.3
EPOCHS=int(sys.argv[2]) if len(sys.argv)>2 else 12
NS=int(sys.argv[3]) if len(sys.argv)>3 else 6
W=true_weights(D)
Xtr,ytr,atr,_,_=make_data(3156,436,skill=SKILL,seed=11,d=D,w_true=W)
Xva,yva,ava,_,_=make_data(1098,588,skill=SKILL,seed=99,d=D,w_true=W)
st=[evaluate(pretrain(W,SKILL,s),Xva,yva,ava,None) for s in range(NS)]
print(f"skill={SKILL} epochs={EPOCHS} seeds={NS}")
print(f"START (pretrained, = the real model at fine-tune step 0): "
      f"within-r {np.mean([e['within_r'] for e in st]):.3f}  "
      f"spread {np.mean([e['spread'] for e in st]):.2f}  "
      f"pairacc {100*np.mean([e['pair_acc'] for e in st]):.1f}%\n")
print(f"{'loss':>28} {'ep1':>6} {'ep4':>6} {'ep12':>6} {'best':>6} {'spread':>7} {'pairacc':>8}")
rows=[]
for name,cfg in CONFIGS.items():
    hs=[finetune(pretrain(W,SKILL,s),cfg,Xtr,ytr,atr,Xva,yva,ava,EPOCHS,s) for s in range(NS)]
    g=lambda k: np.mean([h[k]["within_r"] for h in hs])
    sd=lambda k: np.std([h[k]["within_r"] for h in hs])/np.sqrt(NS)
    print(f"{name:>28} {g(1):>6.3f} {g(4):>6.3f} {g(EPOCHS):>6.3f} "
          f"{np.mean([max(x['within_r'] for x in h) for h in hs]):>6.3f} "
          f"{np.mean([h[EPOCHS]['spread'] for h in hs]):>7.2f} "
          f"{100*np.mean([h[EPOCHS]['pair_acc'] for h in hs]):>7.1f}%   +-{sd(EPOCHS):.3f}")
