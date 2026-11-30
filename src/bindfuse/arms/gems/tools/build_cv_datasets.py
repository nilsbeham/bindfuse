#!/usr/bin/env python3
"""Materialise the per-fold PyTorch datasets for the merged 5-fold CV.

    tools/build_cv_datasets.py --folds-json data/cv/folds_thr030.json

For each CV fold f it writes three files into data/cv/datasets/:

    cv_f<f>_train.pt      the 4 other folds, minus the inner validation slice
    cv_f<f>_innerval.pt   ~10% carved out of those 4 folds, GROUP-AWARE
    cv_f<f>_heldout.pt    fold f -- never seen during training or early stopping

The inner validation set exists because train.py early-stops on a validation
Pearson.  Early-stopping on the held-out fold would leak it into model
selection, which is exactly the mistake this whole CV is meant to avoid, so the
inner set is carved from the training folds only -- and carved by GROUP (the
same indivisible receptor/ligand groups the folds themselves respect), never by
row, or a congeneric series would straddle it.

Input graphs come from the rebuilt, bond-repaired datasets:
    data/finetune_v2b/00AEPL_{train,val,test}_v2.pt   (3036 + 1001 + 718 = 4755)
"""
import argparse, collections, csv, json, os, random, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/gems_src')

INNER_FRAC = 0.10


def load_pool():
    graphs = {}
    for s in ('train', 'val', 'test'):
        for g in torch.load(f'{ROOT}/data/finetune_v2b/00AEPL_{s}_v2.pt',
                            weights_only=False):
            graphs[g.id] = g
    return graphs


def groups_of(rows, folds_json):
    """Recover the indivisible groups implied by the fold file's own grouping.

    The fold file only records fold membership, so regroup here by the same
    two hard keys the builder used and that are recoverable from pool.csv:
    exact receptor identity and identical ligand.  Within one fold that is a
    conservative (never finer) reconstruction, which is all the inner split
    needs -- it must not SPLIT a group, and merging two is harmless.
    """
    par = {}
    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    def union(x, y):
        a, b = find(x), find(y)
        if a != b: par[a] = b
    for key in ('rec_key', 'lig_smiles'):
        d = collections.defaultdict(list)
        for r in rows:
            if r[key]:
                d[r[key]].append(r['id'])
        for m in d.values():
            for x in m[1:]:
                union(m[0], x)
    for r in rows:
        find(r['id'])
    g = collections.defaultdict(list)
    for r in rows:
        g[find(r['id'])].append(r['id'])
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds-json', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=f'{ROOT}/data/cv/datasets')
    a = ap.parse_args()

    rows = list(csv.DictReader(open(f'{ROOT}/data/cv/pool.csv')))
    fold = json.load(open(a.folds_json))
    graphs = load_pool()
    missing = [r['id'] for r in rows if r['id'] not in graphs]
    if missing:
        sys.exit(f'{len(missing)} pool rows have no graph, e.g. {missing[:3]}')
    n_folds = max(fold.values()) + 1
    n_pin = sum(1 for v in fold.values() if v == -1)
    if n_pin:
        print(f'{n_pin} complexes pinned to training in every fold (fold -1)')
    os.makedirs(a.out, exist_ok=True)

    grp = groups_of(rows, fold)
    gid_of = {cid: g for g, mem in grp.items() for cid in mem}
    rnd = random.Random(a.seed)

    print(f'{len(rows)} complexes, {n_folds} folds, {len(grp)} groups for the inner split\n')
    print(f'{"fold":>5} {"train":>7} {"innerval":>9} {"heldout":>8}  inner-val groups')
    for f in range(n_folds):
        tr_ids = [r['id'] for r in rows if fold[r['id']] != f]
        ho_ids = [r['id'] for r in rows if fold[r['id']] == f]
        # fold -1 is the pinned core: it is in tr_ids above and never held out

        gs = sorted({gid_of[i] for i in tr_ids})
        rnd.shuffle(gs)
        target, inner, taken = INNER_FRAC * len(tr_ids), set(), 0
        for g in gs:
            mem = [i for i in grp[g] if fold[i] not in (f, -1)]
            # never let one dominant group become the whole inner set: the
            # congeneric core is ~2,300 rows and would swallow a 10% target
            if not mem or len(mem) > target * 0.5:
                continue
            if taken + len(mem) > target * 1.25:
                continue
            inner.update(mem); taken += len(mem)
            if taken >= target:
                break
        va_ids = sorted(inner)
        tr_only = [i for i in tr_ids if i not in inner]

        for name, idlist in (('train', tr_only), ('innerval', va_ids),
                             ('heldout', ho_ids)):
            torch.save([graphs[i] for i in idlist],
                       f'{a.out}/cv_f{f}_{name}.pt')
        assert not (set(tr_only) & set(va_ids)) and not (set(tr_only) & set(ho_ids))
        assert not (set(va_ids) & set(ho_ids))
        print(f'{f:>5} {len(tr_only):>7} {len(va_ids):>9} {len(ho_ids):>8}  '
              f'{len({gid_of[i] for i in va_ids})}')

    print(f'\nwrote {3 * n_folds} datasets to {a.out}')


if __name__ == '__main__':
    sys.exit(main())
