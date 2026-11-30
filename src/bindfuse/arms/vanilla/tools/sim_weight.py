#!/usr/bin/env python3
"""
Causal test: does over-weighting the pairwise Huber term (which is exactly what
the [N,1]x[N] broadcast bug does, by a factor of the pair count) reproduce the
collapse seen in the real run?  If w=2 is healthy and w=12 collapses, the bug is
a cause. If they look the same, the bug is real but incidental -- say so.
"""
import sys
sys.path.insert(0,"/home/nilsbeham/boltz_finetune/run_003_arch_verify/tools")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from .sim_losses import make_data, true_weights, evaluate, assay_batches, pair_term
D=32
def net(): return nn.Sequential(nn.Linear(D,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,1))
def pretrain(W,skill,seed,steps=500):
    X,y,a,_,_=make_data(20000,2000,skill=skill,seed=5000+seed,d=D,w_true=W)
    torch.manual_seed(seed); m=net(); opt=torch.optim.AdamW(m.parameters(),lr=3e-3)
    for _ in range(steps):
        i=torch.randint(0,len(X),(128,))
        loss=F.huber_loss(m(X[i]).squeeze(-1),y[i],delta=0.5)
        opt.zero_grad(); loss.backward(); opt.step()
    return m

SKILL=0.3; EPOCHS=6; NS=6
W=true_weights(D)
Xtr,ytr,atr,_,_=make_data(3156,436,skill=SKILL,seed=11,d=D,w_true=W)
Xva,yva,ava,_,_=make_data(1098,588,skill=SKILL,seed=99,d=D,w_true=W)
st=np.mean([evaluate(pretrain(W,SKILL,s),Xva,yva,ava,None)["within_r"] for s in range(NS)])
print(f"start within-r {st:.3f}   (real model: 0.202)\n")
print(f"{'pairwise weight':>16} | " + " ".join(f"{'ep'+str(e):>6}" for e in range(1,EPOCHS+1))
      + f" | {'spread':>7} {'pairacc':>8}")
print("-"*72)
for w in (0.0, 2.0, 6.0, 12.0, 24.0):
    curves=[]
    for s in range(NS):
        m=pretrain(W,SKILL,s); opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-4)
        h=[]
        for ep in range(EPOCHS):
            for b in assay_batches(atr,group=4,seed=s*100+ep):
                idx=torch.tensor(b); pred=m(Xtr[idx]).squeeze(-1); targ=ytr[idx]
                loss=F.huber_loss(pred,targ,delta=0.5) + w*pair_term("huber",pred,targ)
                opt.zero_grad(); loss.backward(); opt.step()
            h.append(evaluate(m,Xva,yva,ava,None))
        curves.append(h)
    row=" ".join(f"{np.mean([c[e]['within_r'] for c in curves]):>6.3f}" for e in range(EPOCHS))
    sp=np.mean([c[-1]['spread'] for c in curves]); pa=np.mean([c[-1]['pair_acc'] for c in curves])
    tag = "  <-- shipped intent" if w==2.0 else ("  <-- what the bug produced" if w in (6.0,12.0) else "")
    print(f"{w:>16.1f} | {row} | {sp:>7.2f} {100*pa:>7.1f}%{tag}")
print("\nreal run for comparison:  0.202  0.098  0.098  0.068  0.062")
