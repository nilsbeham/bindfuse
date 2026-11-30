#!/usr/bin/env python3
"""Sweep candidate losses across signal levels. CPU only -- the GPU is busy."""
import os, sys, json
sys.path.insert(0, "/home/nilsbeham/boltz_finetune/run_003_arch_verify/tools")
import numpy as np, torch
from .sim_losses import make_data, run, true_weights, evaluate

D = 32
CONFIGS = {
 "abs only (control)":      dict(pair="none",      w_pair=0.0),
 "abs + huber pair [NOW]":  dict(pair="huber",     w_pair=1.0),
 "abs + ranknet":           dict(pair="ranknet",   w_pair=1.0),
 "abs + ranknet |d|-weight":dict(pair="ranknet_w", w_pair=1.0),
 "abs + hinge m=1 gap=1":   dict(pair="hinge",     w_pair=1.0, margin=1.0, gap=1.0),
 "abs + huber + var-floor": dict(pair="huber",     w_pair=1.0, var_floor=0.5, w_var=2.0),
}
SKILLS = [float(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else [0.0,0.2,0.4,0.6])]
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
SEEDS  = [0, 1, 2]

print(f"epochs={EPOCHS} seeds={SEEDS} d={D}")
print("ceiling = the within-assay correlation a perfect model could reach given label noise\n")
out = {}
for skill in SKILLS:
    W = true_weights(D)
    Xtr, ytr, atr, wtr, ltr = make_data(3156, 436, skill=skill, seed=11, d=D, w_true=W)
    Xva, yva, ava, wva, lva = make_data(1098, 588, skill=skill, seed=99, d=D, w_true=W)
    # empirical ceiling: correlate the recoverable latent with the noisy label, within assay
    import pandas as pd
    dd = pd.DataFrame({"a": ava.numpy(), "l": lva.numpy(), "y": yva.numpy()})
    big = dd[dd.groupby("a").l.transform("size") >= 2].copy()
    big["lw"] = big.l - big.groupby("a").l.transform("mean")
    big["yw"] = big.y - big.groupby("a").y.transform("mean")
    ceil = np.corrcoef(big.lw, big.yw)[0, 1]
    print(f"===== skill = {skill:.1f}   (within-assay ceiling r = {ceil:.3f}) =====")
    print(f"{'loss':>26} {'final within-r':>15} {'spread':>8} {'pair acc':>9} {'best-ep r':>10} {'ep1 r':>7}")
    for name, cfg in CONFIGS.items():
        hs = [run(cfg, Xtr,ytr,atr,wtr, Xva,yva,ava,wva, epochs=EPOCHS, seed=s, d=D)
              for s in SEEDS]
        fin = np.mean([h[-1]["within_r"] for h in hs])
        spr = np.mean([h[-1]["spread"]   for h in hs])
        pa  = np.mean([h[-1]["pair_acc"] for h in hs])
        best= np.mean([max(x["within_r"] for x in h) for h in hs])
        ep1 = np.mean([h[0]["within_r"] for h in hs])
        out[(skill,name)] = dict(final=fin, spread=spr, pair=pa, best=best, ep1=ep1,
                                 curve=[float(np.mean([h[k]["within_r"] for h in hs])) for k in range(EPOCHS)])
        print(f"{name:>26} {fin:>15.3f} {spr:>8.2f} {100*pa:>8.1f}% {best:>10.3f} {ep1:>7.3f}")
    print()
json.dump({f"{k[0]}|{k[1]}": {kk: (float(vv) if not isinstance(vv,list) else [float(z) for z in vv]) for kk,vv in v.items()} for k, v in out.items()},
          open(os.environ.get("SIM_OUT", "sim_out.json"), "w"), indent=1)
