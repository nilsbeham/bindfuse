#!/usr/bin/env python3
"""Score a single checkpoint (or molecular weight alone) on the pooled
out-of-fold set, so every arm is compared on exactly the same complexes.

    tools/score_zeroshot.py --datasets data/cv/datasets_thr090 \
                            --ckpt models/pretrained_f2_ORIGINAL.pt
"""
import argparse, csv, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/gems_src')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=f'{ROOT}/data/cv/datasets')
    ap.add_argument('--ckpt', default=f'{ROOT}/models/pretrained_f2_ORIGINAL.pt')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    from model.GEMS18 import GEMS18d
    from torch_geometric.loader import DataLoader

    graphs = []
    f = 0
    while os.path.exists(f'{a.datasets}/cv_f{f}_heldout.pt'):
        graphs += torch.load(f'{a.datasets}/cv_f{f}_heldout.pt', weights_only=False)
        f += 1
    if not graphs:
        sys.exit(f'no held-out datasets in {a.datasets}')

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = GEMS18d(dropout_prob=0.2, in_channels=graphs[0].x.shape[1],
                edge_dim=graphs[0].edge_attr.shape[1], conv_dropout_prob=0.0).to(dev)
    m.load_state_dict(torch.load(a.ckpt, map_location=dev)); m.eval()

    ids, y, p = [], [], []
    with torch.no_grad():
        for b in DataLoader(graphs, batch_size=64, shuffle=False):
            b = b.to(dev)
            p += (m(b).view(-1) * 16).cpu().tolist()
            y += (b.y.view(-1) * 16).cpu().tolist()
            ids += list(b.id)
    y, p = np.array(y), np.array(p)

    rows = {r['id']: r for r in csv.DictReader(open(f'{ROOT}/data/cv/pool.csv'))}
    mw = np.array([float(rows[i]['mw']) for i in ids])
    nn = np.array([g.x.shape[0] for g in graphs], dtype=float)

    print(f'pooled out-of-fold n={len(y)}  from {os.path.basename(a.ckpt)}')
    print(f'  zero-shot checkpoint   Pearson {np.corrcoef(y, p)[0,1]:.4f}   '
          f'RMSE {np.sqrt(((y-p)**2).mean()):.4f}')
    print(f'  molecular weight alone Pearson {np.corrcoef(y, mw)[0,1]:.4f}   (control)')
    print(f'  r(prediction, node count) {np.corrcoef(p, nn)[0,1]:+.4f}   '
          f'(global_add_pool size dependence)')
    if a.out:
        with open(a.out, 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['id', 'y', 'pred', 'mw', 'n_nodes'])
            w.writerows(zip(ids, y, p, mw, nn))
        print(f'wrote {a.out}')


if __name__ == '__main__':
    sys.exit(main())
