#!/usr/bin/env python3
"""summarize_cv.py -- pool the five held-out folds into one cross-validated result.

Two figures are reported and they answer different questions:

  POOLED  -- concatenate all 2805 out-of-fold predictions and compute one
             correlation. This is the estimate of how the method performs on the
             whole canonical dataset. It is the headline.

  PER-FOLD MEAN +- SD -- correlation computed inside each fold, then averaged.
             The SD is the point of the exercise: it measures how much a single
             617/446 split could have flattered or maligned the method by luck of
             the draw. Every earlier number in this project is one sample from
             this distribution.

Pooling correlations across folds is only legitimate because the label scale is
shared (pAff) and every row is predicted exactly once; it is still slightly
optimistic relative to the per-fold mean whenever folds differ in label spread,
which is why both are printed rather than one.

Uncertainty on the pooled figure uses the assay-clustered bootstrap, resampling
assays rather than rows. Assays do not cross fold boundaries by construction, so
an assay is always drawn whole.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent.parent
RES = HERE / "results"
K = 5


def within_between(pred, label, assay):
    a = np.asarray(assay)
    pc, lc = pred.astype(float).copy(), label.astype(float).copy()
    mp, ml = [], []
    for k in np.unique(a):
        m = a == k
        if m.sum() > 1:
            pc[m] -= pc[m].mean()
            lc[m] -= lc[m].mean()
        else:
            pc[m] = lc[m] = np.nan
        mp.append(pred[m].mean())
        ml.append(label[m].mean())
    ok = ~np.isnan(pc) & ~np.isnan(lc)
    w = float(pearsonr(pc[ok], lc[ok]).statistic) if ok.sum() > 2 and pc[ok].std() > 0 else float("nan")
    b = float(pearsonr(mp, ml).statistic) if len(mp) > 2 else float("nan")
    return w, b


def boot(pred, label, assay, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(assay)
    keys = np.unique(a)
    idx = {k: np.where(a == k)[0] for k in keys}
    out = []
    for _ in range(n):
        draw = rng.choice(len(keys), len(keys), replace=True)
        sel = np.concatenate([idx[keys[d]] for d in draw])
        if label[sel].std() == 0 or pred[sel].std() == 0:
            continue
        out.append(pearsonr(pred[sel], label[sel]).statistic)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main() -> int:
    P, L, A, F = [], [], [], []
    rows = []
    for f in range(K):
        c = RES / f"preds_cv{f}_test_cv{f}.csv"
        if not c.exists():
            cands = sorted(RES.glob(f"preds_cv{f}_test_cv{f}*.csv")) or sorted(RES.glob(f"preds_*cv{f}_test*.csv"))
            if not cands:
                print(f"missing predictions for fold {f}", file=sys.stderr)
                return 1
            c = cands[0]
        import csv
        with c.open() as fh:
            r = list(csv.DictReader(fh))
        # score_v2.py writes one column per seed plus an ensemble column named
        # after the run, and the label column is `pAff`. Reading "pred"/"label"
        # here failed loudly, which is the right outcome, but the names are
        # resolved rather than hard-coded so a renamed run does not break this.
        ens = f"pred_cv{f}"
        assert ens in r[0], f"{c.name}: no ensemble column {ens} (have {list(r[0])})"
        p = np.array([float(x[ens]) for x in r])
        l = np.array([float(x["pAff"]) for x in r])
        a = [x["assay_id"] for x in r]
        pr = float(pearsonr(p, l).statistic)
        sp = float(spearmanr(p, l).correlation)
        w, b = within_between(p, l, a)
        rows.append((f, len(r), pr, sp, w, b))
        P.append(p); L.append(l); A += a; F += [f] * len(r)
    P, L = np.concatenate(P), np.concatenate(L)

    print(f"5-FOLD CROSS-VALIDATION -- PPI->FT track, whole canonical pool")
    print(f"folds are disjoint on 90% receptor clusters, assays, and peptides\n")
    print(f"  {'fold':<6s} {'n':>5s} {'r':>9s} {'rho':>9s} {'within':>9s} {'between':>9s}")
    for f, n, pr, sp, w, b in rows:
        print(f"  {f:<6d} {n:>5d} {pr:>+9.4f} {sp:>+9.4f} {w:>+9.4f} {b:>+9.4f}")
    arr = np.array([[r[2], r[3], r[4], r[5]] for r in rows])
    print(f"  {'mean':<6s} {'':>5s} " + " ".join(f"{v:>+9.4f}" for v in arr.mean(0)))
    print(f"  {'sd':<6s} {'':>5s} " + " ".join(f"{v:>9.4f}" for v in arr.std(0, ddof=1)))

    pr = float(pearsonr(P, L).statistic)
    sp = float(spearmanr(P, L).correlation)
    w, b = within_between(P, L, A)
    lo, hi = boot(P, L, A)
    print(f"\n  POOLED over all {len(P)} out-of-fold predictions")
    print(f"    pearson  {pr:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]  (assay-clustered bootstrap)")
    print(f"    spearman {sp:+.4f}")
    print(f"    within-assay {w:+.4f}   between-assay {b:+.4f}")
    print(f"\n  The per-fold SD of r is {arr.std(0, ddof=1)[0]:.4f}. Any single train/test")
    print(f"  split of this dataset is one draw from that spread.")

    (RES / "cv_pooled_predictions.csv").write_text(
        "fold,assay_id,pred,label\n" +
        "".join(f"{f},{a},{p:.6f},{l:.6f}\n" for f, a, p, l in zip(F, A, P, L)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
