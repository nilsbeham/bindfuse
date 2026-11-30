#!/usr/bin/env python3
"""score_ankh.py -- score Ankh2+HP checkpoints on our v2 val and test.

Mirrors ../score_v2.py so the two architectures are compared on identical
metrics: Pearson r, Spearman rho, within-assay r, between-assay r, size-
controlled r (log MW partialled out), r(pred, log MW), MAE, RMSE, fraction of
within-assay pairs ordered, spread ratio, plus an assay-clustered bootstrap.

Reports the seed ensemble AND the per-seed mean +- sd, because averaging three
seeds' predictions is an ensemble and ensembling is not a property of the method.
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path

ISO = Path("/home/nilsbeham/ppiseq_iso_2026-08-05")
os.environ.setdefault("HF_HOME", str(ISO / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(ISO / "ppiseq_src"))

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from .train_ankh import build_model, encode, load_rows, make_batches, predict  # noqa: E402

HERE = Path(__file__).parent
RES = HERE / "results"
AA_MASS = dict(A=71.08, R=156.19, N=114.10, D=115.09, C=103.14, E=129.12, Q=128.13,
               G=57.05, H=137.14, I=113.16, L=113.16, K=128.17, M=131.19, F=147.18,
               P=97.12, S=87.08, T=101.10, W=186.21, Y=163.18, V=99.13)


def mw(seq):
    return sum(AA_MASS.get(c, 110.0) for c in seq) + 18.02


def partial_r(x, y, z):
    z = np.column_stack([np.ones_like(z), z])
    rx = x - z @ np.linalg.lstsq(z, x, rcond=None)[0]
    ry = y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    return float(pearsonr(rx, ry).statistic) if rx.std() > 0 and ry.std() > 0 else float("nan")


def metrics(pred, lab, assay, size):
    pc, lc = pred.copy(), lab.copy()
    mp, ml = [], []
    for k in np.unique(assay):
        m = assay == k
        if m.sum() > 1:
            pc[m] -= pc[m].mean(); lc[m] -= lc[m].mean()
        else:
            pc[m] = lc[m] = np.nan
        mp.append(pred[m].mean()); ml.append(lab[m].mean())
    w = ~np.isnan(pc)
    npair = ok = 0
    for k in np.unique(assay):
        m = np.where(assay == k)[0]
        for i in range(len(m)):
            for j in range(i + 1, len(m)):
                npair += 1
                ok += (pred[m[i]] - pred[m[j]]) * (lab[m[i]] - lab[m[j]]) > 0
    lz = np.log(size)
    return dict(n=int(len(pred)),
                pearson=float(pearsonr(pred, lab).statistic),
                spearman=float(spearmanr(pred, lab).correlation),
                within_r=float(pearsonr(pc[w], lc[w]).statistic) if w.sum() > 2 else float("nan"),
                between_r=float(pearsonr(mp, ml).statistic) if len(mp) > 2 else float("nan"),
                size_ctrl_r=partial_r(pred, lab, lz),
                r_pred_size=float(pearsonr(pred, lz).statistic),
                r_label_size=float(pearsonr(lab, lz).statistic),
                mae=float(np.abs(pred - lab).mean()),
                rmse=float(np.sqrt(((pred - lab) ** 2).mean())),
                pairs_ordered=float(ok / npair) if npair else float("nan"),
                n_pairs=int(npair), n_within=int(w.sum()), n_assays=int(len(np.unique(assay))),
                spread=float(pred.std() / lab.std()))


def boot(pred, lab, assay, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    keys = np.unique(assay)
    idx = {k: np.where(assay == k)[0] for k in keys}
    out = []
    for _ in range(n):
        sel = np.concatenate([idx[keys[d]] for d in rng.choice(len(keys), len(keys), True)])
        if lab[sel].std() and pred[sel].std():
            out.append(pearsonr(pred[sel], lab[sel]).statistic)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", action="append", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--splits", default="val,test")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    dev = torch.device("cuda")
    result = {}
    for split in a.splits.split(","):
        rows = load_rows(split)
        lab = np.array([r["affinity"] for r in rows], float)
        assay = np.array([r["assay_id"] for r in rows])
        size = np.array([mw(r["ligand"]) for r in rows], float)
        P = []
        for h in a.head:
            model, tok = build_model(dev, 0)
            sd = torch.load(h, map_location="cpu")
            model.load_state_dict(sd, strict=False)
            b = make_batches(rows, "random", 8, 2600, None, shuffle=False)
            P.append(predict(model, tok, rows, dev, b, True))
            del model
            torch.cuda.empty_cache()
        per = [metrics(p, lab, assay, size) for p in P]
        ens = metrics(np.mean(P, 0), lab, assay, size)
        lo, hi = boot(np.mean(P, 0), lab, assay)
        result[split] = dict(n_heads=len(P), heads=[str(h) for h in a.head], per_seed=per,
                             seed_mean={k: float(np.mean([m[k] for m in per])) for k in per[0]},
                             seed_sd={k: float(np.std([m[k] for m in per])) for k in per[0]},
                             ensemble=ens, bootstrap_ci={"pearson": [lo, hi]})
        print(f"\n{a.name}  {split}  n={ens['n']}  ({len(P)} head(s), predictions averaged)")
        print(f"  pearson {ens['pearson']:+.4f}   spearman {ens['spearman']:+.4f}   "
              f"within {ens['within_r']:+.4f}   between {ens['between_r']:+.4f}")
        print(f"  size-ctrl {ens['size_ctrl_r']:+.4f}   r(pred,logMW) {ens['r_pred_size']:+.4f}   "
              f"r(label,logMW) {ens['r_label_size']:+.4f}")
        print(f"  MAE {ens['mae']:.4f}   RMSE {ens['rmse']:.4f}   "
              f"pairs {ens['pairs_ordered']:.4f}   spread {ens['spread']:.4f}")
        sd = result[split]["seed_sd"]
        print(f"  seed sd: pearson {sd['pearson']:.4f}  spearman {sd['spearman']:.4f}")
        print(f"  95% CI pearson  [{lo:+.4f}, {hi:+.4f}]")
        with (RES / f"preds_{split}_{a.name}.csv").open("w") as f:
            f.write("dataset_row_id,assay_id,pAff,mw," +
                    ",".join(f"pred_s{i}" for i in range(len(P))) + f",pred_{a.name}\n")
            for i, r in enumerate(rows):
                f.write(f"{r['id']},{r['assay_id']},{lab[i]:.4f},{size[i]:.2f}," +
                        ",".join(f"{p[i]:.6f}" for p in P) + f",{np.mean(P,0)[i]:.6f}\n")
    (RES / f"scores_{a.name}.json").write_text(json.dumps(result, indent=1))
    print(f"\nwrote {RES}/scores_{a.name}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
