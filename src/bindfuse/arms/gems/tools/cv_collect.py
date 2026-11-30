#!/usr/bin/env python3
"""Score the finished CV: run each fold's best checkpoint on ITS held-out fold,
pool the out-of-fold predictions and report the correlation.

    tools/cv_collect.py [--folds-json data/cv/folds_periphery5.json]

Reports
  * pooled out-of-fold Pearson / Spearman / RMSE over all 4,755 complexes
  * per-fold r, because the folds are deliberately unbalanced: one holds the
    dense congeneric core (few receptors, many analogues) and the others hold
    the diverse periphery.  A single pooled number hides that difference, and
    the difference is the interesting part.
  * per-fold r restricted to each origin split, so the CV number can be lined
    up against the split-based test result
"""
import argparse, csv, json, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/gems_src')
from model.GEMS18 import GEMS18d                                  # noqa: E402


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    from scipy.stats import rankdata
    return pearson(rankdata(a), rankdata(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds-json', default=f'{ROOT}/data/cv/folds_periphery5.json')
    ap.add_argument('--runs', default=f'{ROOT}/runs_cv')
    ap.add_argument('--prefix', default='GEMS18d_cv5',
                    help='run-name prefix; GEMS18d_cv5scratch for the from-scratch control arm')
    ap.add_argument('--datasets', default=f'{ROOT}/data/cv/datasets')
    ap.add_argument('--out', default=f'{ROOT}/data/cv/oof_predictions.csv')
    a = ap.parse_args()

    rows = {r['id']: r for r in csv.DictReader(open(f'{ROOT}/data/cv/pool.csv'))}
    fold = json.load(open(a.folds_json))
    n_folds = max(fold.values()) + 1
    n_pin = sum(1 for v in fold.values() if v == -1)
    if n_pin:
        print(f'note: {n_pin} complexes are pinned to training in every fold '
              f'(the congeneric core) and are NOT part of the out-of-fold set')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    recs = []
    for f in range(n_folds):
        ck = f'{a.runs}/{a.prefix}_f{f}/{a.prefix}_f{f}_best_stdict.pt'
        if not os.path.exists(ck):
            sys.exit(f'fold {f}: no checkpoint at {ck} -- has run_cv.sh {f} finished?')
        ds = torch.load(f'{a.datasets}/cv_f{f}_heldout.pt', weights_only=False)
        m = GEMS18d(dropout_prob=0.2, in_channels=ds[0].x.shape[1],
                    edge_dim=ds[0].edge_attr.shape[1], conv_dropout_prob=0.0).to(dev)
        m.load_state_dict(torch.load(ck, map_location=dev)); m.eval()

        from torch_geometric.loader import DataLoader
        with torch.no_grad():
            for batch in DataLoader(ds, batch_size=128):
                batch = batch.to(dev)
                p = m(batch).view(-1).cpu().numpy() * 16.0      # Dataset.py stores pK/16
                y = batch.y.view(-1).cpu().numpy() * 16.0
                for i, gid in enumerate(batch.id):
                    recs.append(dict(id=gid, fold=f, pred=float(p[i]), true=float(y[i]),
                                     origin=rows[gid]['origin_split'],
                                     assay_id=rows[gid]['assay_id']))
        print(f'fold {f}: {len(ds)} held-out complexes scored', flush=True)

    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0])); w.writeheader(); w.writerows(recs)

    P = np.array([r['pred'] for r in recs]); Y = np.array([r['true'] for r in recs])
    print(f'\nPOOLED out-of-fold  n={len(recs)}  Pearson {pearson(P, Y):.4f}  '
          f'Spearman {spearman(P, Y):.4f}  RMSE {np.sqrt(((P-Y)**2).mean()):.4f}')
    print(f'\n{"fold":>5} {"n":>6} {"r":>8}   per-origin r (train / val / test)')
    for f in range(n_folds):
        sub = [r for r in recs if r['fold'] == f]
        p = np.array([r['pred'] for r in sub]); y = np.array([r['true'] for r in sub])
        cells = []
        for o in ('train', 'val', 'test'):
            s = [r for r in sub if r['origin'] == o]
            cells.append(f'{pearson([r["pred"] for r in s], [r["true"] for r in s]):.3f}({len(s)})'
                         if len(s) > 2 else f'  -  ({len(s)})')
        print(f'{f:>5} {len(sub):>6} {pearson(p, y):>8.4f}   ' + '  '.join(cells))
    print(f'\nwrote {a.out}')


if __name__ == '__main__':
    sys.exit(main())
