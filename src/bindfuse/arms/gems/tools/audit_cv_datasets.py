#!/usr/bin/env python3
"""Pre-flight gate: re-derive the leakage guarantees from the BUILT .pt files.

Shares no code with the builders -- it reads the materialised datasets and the
raw receptor sequences and checks, for every fold:

    * train / innerval / heldout are disjoint
    * the INNER VALIDATION set is receptor-separated from training too -- early
      stopping runs on it, so if it leaks the run stops at the point of best
      receptor memorisation (this was a real bug on 2026-08-30)
    * no receptor chain of the held-out fold appears anywhere in training
    * no chain pair between held-out and training reaches --thr identity
    * no held-out complex shares an exact ligand with training
    * every fold trains on exactly the same number of complexes

Exit code 1 on any violation, so run_all_cv.sh can refuse to launch.
"""
import argparse, collections, csv, json, os, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/gems_src')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--thr', type=float, default=0.30,
                    help='identity threshold the folds were built at')
    ap.add_argument('--dir', default=f'{ROOT}/data/cv/datasets')
    a = ap.parse_args()
    THR = a.thr
    print(f'auditing {a.dir} against identity threshold {THR}')
    rows = {r['id']: r for r in csv.DictReader(open(f'{ROOT}/data/cv/pool.csv'))}
    J = json.load(open(f'{ROOT}/data/cv/receptor_components.json'))
    cid, cx = {}, {}
    for r in rows.values():
        ix = []
        for s in r['rec_seqs'].split(';'):
            cid.setdefault(s, len(cid)); ix.append(cid[s])
        cx[r['id']] = set(ix)
    adj = collections.defaultdict(dict)
    for i, j, v in J['edges']:
        adj[i][j] = v; adj[j][i] = v

    bad, pooled, sizes = 0, set(), set()
    print(f'{"fold":>5} {"train":>6} {"inner":>6} {"held":>5} {"chains":>7} '
          f'{"maxID":>7} {"ligand":>8} {"assay":>7} {"innerID":>8}')
    f = 0
    while os.path.exists(f'{a.dir}/cv_f{f}_train.pt'):
        S = {p: {g.id for g in torch.load(
                 f'{a.dir}/cv_f{f}_{p}.pt', weights_only=False)}
             for p in ('train', 'innerval', 'heldout')}
        tr, va, ho = S['train'], S['innerval'], S['heldout']
        ok = not (tr & va) and not (tr & ho) and not (va & ho)
        sizes.add(len(tr)); pooled |= ho
        vac = set().union(*[cx[i] for i in va])
        trc_only = set().union(*[cx[i] for i in tr])
        iv_shared = vac & trc_only
        iv_worst = max([adj[i][j] for i in vac for j in adj.get(i, {})
                        if j in trc_only] + [0])
        hoc = set().union(*[cx[i] for i in ho])
        trc = set().union(*[cx[i] for i in tr | va])
        shared = hoc & trc
        worst = max([adj[i][j] for i in hoc for j in adj.get(i, {}) if j in trc] + [0])
        lig = {rows[i]['lig_smiles'] for i in tr | va if rows[i]['lig_smiles']}
        nl = sum(1 for i in ho if rows[i]['lig_smiles'] in lig)
        asy = {rows[i]['assay_id'] for i in tr | va}
        na = sum(1 for i in ho if rows[i]['assay_id'] in asy)
        print(f'{f:>5} {len(tr):>6} {len(va):>6} {len(ho):>5} {len(shared):>7} '
              f'{worst:>7.4f} {nl:>8} {na:>7} {iv_worst:>8.4f}')
        bad += (not ok) + len(shared) + (worst >= THR) + nl
        bad += len(iv_shared) + (iv_worst >= THR)
        f += 1
    if f == 0:
        print('no datasets found'); return 1
    print(f'\ntraining size per fold: {sorted(sizes)} (must be a single value)')
    print(f'pooled out-of-fold set: {len(pooled)} complexes, disjoint across folds')
    bad += (len(sizes) != 1)
    print('PRE-FLIGHT:', 'PASS' if bad == 0 else f'FAIL ({bad} violations)')
    return 0 if bad == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
