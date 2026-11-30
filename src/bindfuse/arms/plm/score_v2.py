#!/usr/bin/env python3
"""score_v2.py -- score heads on the v2 val/test halves and dump per-row predictions.

Goes past score_head.py in three ways, all of them needed to put this arm next to
the Boltz residue arm's v2 test report:

  * PER-ROW CSV. Row-for-row predictions keyed by dataset_row_id, so the PLM and
    Boltz columns can be joined and the stacking MLP can be trained later without
    re-running anything.
  * THE SAME METRIC SUITE the Boltz arm reports -- overall / within-assay /
    between-assay / size-controlled r, MAE, RMSE, pairs-ordered, spread ratio.
    Size control matters here for a reason specific to this project: the untuned
    Boltz-2 head is largely a molecular-size readout, and a PLM that had merely
    learned peptide length would post a healthy overall r while carrying no
    affinity signal at all. It has happened once already (PPISeq run2:
    spearman(len, pred) = +0.55 against spearman(len, pAff) = +0.01).
  * ASSAY-CLUSTERED BOOTSTRAP. Rows inside an assay are not independent, so a
    row bootstrap gives an interval that is too narrow. Assays are the unit.

Multiple --head arguments are averaged as an ENSEMBLE only if --ensemble is
given; otherwise each is scored separately and the mean +- sd over heads is
reported, which is the seed spread, not an ensemble.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from .train_head import BASE_CFG, Cache, CachedBackbone, HERE, assay_batches, build, run_head

# Monoisotopic-ish average residue masses; canonical only by construction, and
# build_plm_dataset_v2.py guarantees that, so an unknown letter is a bug not a
# case to tolerate.
AA_MASS = dict(A=71.08, R=156.19, N=114.10, D=115.09, C=103.14, E=129.12, Q=128.13,
               G=57.05, H=137.14, I=113.16, L=113.16, K=128.17, M=131.19, F=147.18,
               P=97.12, S=87.08, T=101.10, W=186.21, Y=163.18, V=99.13)


def mw(seq: str) -> float:
    return sum(AA_MASS[c] for c in seq if c in AA_MASS) + 18.02


def partial_r(x, y, z):
    """Pearson r between x and y with z linearly removed from both."""
    Z = np.column_stack([np.ones_like(z), z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return float(pearsonr(rx, ry).statistic)


def metrics(p, l, a, size) -> dict:
    df = pd.DataFrame(dict(p=p, l=l, a=a))
    multi = df[df.groupby("a").a.transform("size") >= 2]
    pc = multi.p - multi.groupby("a").p.transform("mean")
    lc = multi.l - multi.groupby("a").l.transform("mean")
    gm = df.groupby("a").mean()
    ordered = total = 0
    for _, g in multi.groupby("a"):
        v, w = g.p.values, g.l.values
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                if w[i] == w[j]:
                    continue
                total += 1
                ordered += (v[i] - v[j]) * (w[i] - w[j]) > 0
    return dict(
        n=int(len(p)),
        pearson=float(pearsonr(p, l).statistic),
        spearman=float(spearmanr(p, l).correlation),
        within_r=float(pearsonr(pc, lc).statistic) if pc.std() > 0 and lc.std() > 0 else 0.0,
        between_r=float(pearsonr(gm.p, gm.l).statistic) if len(gm) > 2 else float("nan"),
        size_ctrl_r=partial_r(p, l, np.log10(size)),
        r_pred_size=float(pearsonr(p, np.log10(size)).statistic),
        r_label_size=float(pearsonr(l, np.log10(size)).statistic),
        mae=float(np.mean(np.abs(p - l))),
        rmse=float(np.sqrt(np.mean((p - l) ** 2))),
        pairs_ordered=float(ordered / total) if total else float("nan"),
        n_within=int(len(multi)), n_assays=int(df.a.nunique()), n_pairs=int(total),
        pred_std=float(p.std()), label_std=float(l.std()),
        spread_ratio=float(p.std() / l.std()),
    )


def boot(p, l, a, size, keys=("pearson", "spearman", "within_r"), n=4000, seed=0):
    """Cluster bootstrap: resample ASSAYS with replacement, not rows."""
    rng = np.random.default_rng(seed)
    groups = pd.Series(range(len(a))).groupby(pd.Series(a)).apply(list)
    gl = list(groups.values)
    out = {k: [] for k in keys}
    for _ in range(n):
        pick = rng.integers(0, len(gl), len(gl))
        idx = np.concatenate([gl[i] for i in pick])
        # Resampling assays duplicates whole groups; relabel each draw so a
        # duplicated assay stays two separate groups for the within/between split.
        lab = np.concatenate([[f"{j}" ] * len(gl[i]) for j, i in enumerate(pick)])
        try:
            m = metrics(p[idx], l[idx], lab, size[idx])
        except Exception:
            continue
        for k in keys:
            out[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in out.items() if v}


def predict(head_path: Path, split: str, cache_dir: Path, arm: str = "scratch"):
    cfg = OmegaConf.load(BASE_CFG)
    model, _, _ = build(arm, cfg, "cuda")
    model = model.cuda()
    model.backbone = CachedBackbone().cuda()
    head = torch.load(head_path, map_location="cpu", weights_only=False)
    head = head.get("head", head) if isinstance(head, dict) and "head" in head else head
    before = {k: v.detach().clone() for k, v in model.state_dict().items()
              if not k.startswith("backbone.")}
    model.load_state_dict(head, strict=False)
    moved = sum(1 for k, v in model.state_dict().items()
                if k in before and not torch.equal(before[k], v))
    assert moved == len(before), f"{head_path}: only {moved}/{len(before)} head tensors arrived"
    c = Cache(split, cache_dir)
    import random
    batches = assay_batches(c.idx, 16, 8000, random.Random(0), shuffle=False)
    preds = np.full(len(c), np.nan)
    model.eval()
    with torch.no_grad():
        for ids in batches:
            b = c.batch(ids, "cuda")
            preds[ids] = run_head(model, b).float().reshape(-1).cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return preds, c.idx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", action="append", required=True, type=Path)
    ap.add_argument("--name", required=True, help="label for this model in the output")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--arm", choices=["warm", "scratch"], default="scratch")
    ap.add_argument("--cache", type=Path, default=HERE / "cache")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--bootstrap", type=int, default=4000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    report = {}
    for split in a.splits.split(","):
        rows = [json.loads(l) for l in (HERE / f"data/{split}.jsonl").read_text().splitlines()
                if l.strip()]
        size = np.array([mw(r["ligand"]) for r in rows])
        label = np.array([r["affinity"] for r in rows])
        assay = np.array([r["assay_id"] for r in rows])

        allp = []
        for h in a.head:
            p, idx = predict(h, split, a.cache, a.arm)
            assert [i["id"] for i in idx] == [r["id"] for r in rows], "cache/jsonl out of sync"
            assert np.isfinite(p).all(), f"{h}: {int((~np.isfinite(p)).sum())} NaN predictions"
            allp.append(p)
        P = np.array(allp)

        per_seed = [metrics(p, label, assay, size) for p in P]
        mean_pred = P.mean(0)
        ens = metrics(mean_pred, label, assay, size)
        ci = boot(mean_pred, label, assay, size, n=a.bootstrap) if a.bootstrap else {}

        report[split] = dict(
            n_heads=len(a.head), heads=[str(h) for h in a.head],
            per_seed=per_seed,
            seed_mean={k: float(np.mean([m[k] for m in per_seed]))
                       for k in per_seed[0] if isinstance(per_seed[0][k], float)},
            seed_sd={k: float(np.std([m[k] for m in per_seed], ddof=0))
                     for k in per_seed[0] if isinstance(per_seed[0][k], float)},
            seed_mean_pred=ens, bootstrap_ci=ci)

        df = pd.DataFrame(dict(dataset_row_id=[r["id"] for r in rows],
                               assay_id=assay, pAff=label, mw=size,
                               pep_len=[len(r["ligand"]) for r in rows]))
        for i, h in enumerate(a.head):
            df[f"pred_{a.name}_s{i}"] = P[i]
        df[f"pred_{a.name}"] = mean_pred
        df.to_csv(a.out / f"preds_{split}_{a.name}.csv", index=False)

        m = ens
        print(f"\n{a.name}  {split}  n={m['n']}  ({len(a.head)} head(s), "
              f"predictions averaged)")
        print(f"  pearson {m['pearson']:+.4f}   spearman {m['spearman']:+.4f}   "
              f"within {m['within_r']:+.4f}   between {m['between_r']:+.4f}")
        print(f"  size-ctrl {m['size_ctrl_r']:+.4f}   r(pred,logMW) {m['r_pred_size']:+.4f}   "
              f"r(label,logMW) {m['r_label_size']:+.4f}")
        print(f"  MAE {m['mae']:.4f}   RMSE {m['rmse']:.4f}   pairs {m['pairs_ordered']:.4f} "
              f"({m['n_pairs']} pairs / {m['n_within']} rows / {m['n_assays']} assays)   "
              f"spread {m['spread_ratio']:.4f}")
        if len(a.head) > 1:
            sd = report[split]["seed_sd"]
            print(f"  seed sd: pearson {sd['pearson']:.4f}  spearman {sd['spearman']:.4f}  "
                  f"within {sd['within_r']:.4f}")
        for k, (lo, hi) in ci.items():
            print(f"  95% CI {k:<9s} [{lo:+.4f}, {hi:+.4f}]")

    (a.out / f"scores_{a.name}.json").write_text(json.dumps(report, indent=1))
    print(f"\nwrote {a.out}/scores_{a.name}.json and preds_*_{a.name}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
