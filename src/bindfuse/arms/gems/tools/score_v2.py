#!/usr/bin/env python3
"""Score the v2-split runs on the v2 TEST set: each seed, plus the ensemble.

The published GEMS18d is itself a 5-model ensemble, so the ensemble row is the
like-for-like comparison; the per-seed rows show run-to-run spread.

    tools/score_v2.py [--runs runs_v2] [--prefix GEMS18d_v2s] [--seeds 0 1 2 3 4]
"""
import argparse, collections, csv, glob, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/gems_src')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=f'{ROOT}/runs_v2')
    ap.add_argument('--prefix', default='GEMS18d_v2s')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--split', default='test', choices=('test', 'val', 'train'))
    ap.add_argument('--out', default=f'{ROOT}/data/cv/v2_test_predictions.csv')
    ap.add_argument('--pattern', default=None,
                    help='checkpoint path template with {s} for the seed/fold; '
                         'overrides --runs/--prefix. e.g. '
                         'runs/RUN_f{s}/RUN_f{s}_best_stdict.pt')
    ap.add_argument('--label', default='seed')
    a = ap.parse_args()

    from model.GEMS18 import GEMS18d
    from torch_geometric.loader import DataLoader
    from scipy.stats import spearmanr

    graphs = torch.load(f'{ROOT}/data/finetune_v2b/00AEPL_{a.split}_v2.pt',
                        weights_only=False)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    pool = {r['id']: r for r in csv.DictReader(open(f'{ROOT}/data/cv/pool.csv'))}

    preds, ids, y = {}, None, None
    for s in a.seeds:
        ck = (a.pattern.replace('{s}', str(s)) if a.pattern
              else f'{a.runs}/{a.prefix}{s}_f0/{a.prefix}{s}_f0_best_stdict.pt')
        ck = ck if os.path.isabs(ck) else os.path.join(ROOT, ck)
        if not os.path.exists(ck):
            print(f'  (missing {ck}, skipping {a.label} {s})'); continue
        m = GEMS18d(dropout_prob=0.2, in_channels=graphs[0].x.shape[1],
                    edge_dim=graphs[0].edge_attr.shape[1], conv_dropout_prob=0.0).to(dev)
        m.load_state_dict(torch.load(ck, map_location=dev)); m.eval()
        p, yy, ii = [], [], []
        with torch.no_grad():
            for b in DataLoader(graphs, batch_size=64, shuffle=False):
                b = b.to(dev)
                p += (m(b).view(-1) * 16).cpu().tolist()
                yy += (b.y.view(-1) * 16).cpu().tolist()
                ii += list(b.id)
        preds[s] = np.array(p); ids, y = ii, np.array(yy)
    if not preds:
        print('no checkpoints found'); return 1

    mw = np.array([float(pool[i]['mw']) for i in ids])
    nn = np.array([g.x.shape[0] for g in graphs], dtype=float)
    ens = np.mean(list(preds.values()), axis=0)

    def line(lab, p):
        print(f'{lab:<18}{np.corrcoef(y,p)[0,1]:>9.4f}{spearmanr(y,p).statistic:>10.4f}'
              f'{np.sqrt(((y-p)**2).mean()):>9.4f}{np.corrcoef(p,nn)[0,1]:>+10.4f}')

    print(f'v2 {a.split.upper()} split, n={len(y)}')
    print(f'{"model":<18}{"Pearson":>9}{"Spearman":>10}{"RMSE":>9}{"r(pred,n)":>10}')
    for s, p in sorted(preds.items()):
        line(f'  {a.label} {s}', p)
    r = [np.corrcoef(y, p)[0, 1] for p in preds.values()]
    print(f'{"  mean +- sd":<18}{np.mean(r):>9.4f}{"":>10}{"":>9}   (sd {np.std(r):.4f})')
    line(f'ENSEMBLE ({len(preds)})', ens)
    print(f'{"molecular weight":<18}{np.corrcoef(y,mw)[0,1]:>9.4f}   (control)')

    # assay-clustered bootstrap on the ensemble
    cl = collections.defaultdict(list)
    for k, i in enumerate(ids):
        # An empty assay_id means the grouping is unknown, not that the rows
        # share an assay: give each its own cluster.
        cl[pool[i]['assay_id'] or f'_noassay_{i}'].append(k)
    keys = list(cl); rng = np.random.default_rng(0); boot = []
    for _ in range(2000):
        ix = np.concatenate([cl[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
        if y[ix].std() > 0:
            boot.append(np.corrcoef(y[ix], ens[ix])[0, 1])
    print(f'\nensemble assay-clustered bootstrap 95% CI '
          f'[{np.percentile(boot,2.5):.3f}, {np.percentile(boot,97.5):.3f}]')

    with open(a.out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'true', 'ensemble'] + [f'seed{s}' for s in sorted(preds)])
        for k, i in enumerate(ids):
            w.writerow([i, y[k], ens[k]] + [preds[s][k] for s in sorted(preds)])
    print(f'wrote {a.out}')


if __name__ == '__main__':
    sys.exit(main())
