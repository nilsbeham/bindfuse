#!/usr/bin/env python3
"""Per-fold datasets for the size-matched 5-fold CV.

    tools/build_cv_matched_datasets.py [--train-size 3036] [--inner-frac 0.10]

DESIGN
    Held out : one of five disjoint periphery folds (~367 complexes), separated
               from everything in training by receptor sequence identity
               (<30% Smith-Waterman, de-leak guards) AND exact ligand identity.
    Training : the other four periphery folds, PLUS a fixed block of the
               congeneric core, topped up so every fold trains on exactly
               --train-size complexes -- the same size as the v2 train split
               (3,036), so CV numbers and the reported test number describe
               models trained on equal amounts of data.
    Inner val: ~10% carved from the TRAINING periphery, using the SAME
               30%-identity + ligand grouping as the folds -- so the inner set is
               receptor-separated from the rest of training, not merely
               distinct-by-exact-hash.  train.py early-stops on it; if it leaks
               against training, stopping lands on the point of best receptor
               memorisation instead of best generalisation.  Early-stopping on
               the held-out fold itself would leak that fold into selection.

    The core block is drawn once from a seeded permutation and reused across
    folds, so it is a stable baseline rather than a fifth source of variance.
    Roughly half the training set therefore rotates between folds, which is the
    point: both the training data and the held-out data change, so the result
    speaks to generalisation and not only to the luck of one boundary.
"""
import argparse, collections, csv, json, os, random, sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/gems_src')


def load_graphs():
    g = {}
    for s in ('train', 'val', 'test'):
        for x in torch.load(f'{ROOT}/data/finetune_v2b/00AEPL_{s}_v2.pt',
                            weights_only=False):
            g[x.id] = x
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-size', type=int, default=3036)
    ap.add_argument('--inner-frac', type=float, default=0.10)
    ap.add_argument('--folds-json', default=f'{ROOT}/data/cv/folds_periphery5.json')
    ap.add_argument('--seed', type=int, default=20260830)
    ap.add_argument('--out', default=f'{ROOT}/data/cv/datasets')
    ap.add_argument('--thr', default='0.30',
                    help='identity threshold whose components define the inner '
                         'split; MUST match the threshold the folds were built at')
    a = ap.parse_args()

    rows = list(csv.DictReader(open(f'{ROOT}/data/cv/pool.csv')))
    by_id = {r['id']: r for r in rows}
    fold = json.load(open(a.folds_json))
    graphs = load_graphs()
    missing = [i for i in fold if i not in graphs]
    if missing:
        sys.exit(f'{len(missing)} ids have no graph, e.g. {missing[:3]}')
    K = max(fold.values()) + 1
    core = sorted(i for i, v in fold.items() if v == -1)
    os.makedirs(a.out, exist_ok=True)

    # Indivisible groups within the periphery, for a group-aware inner split.
    # BUG FIX (2026-08-30): this previously grouped by EXACT receptor hash, so the
    # inner-validation set could contain receptors up to 100% identical to
    # training receptors -- 60-70% of inner rows had a >=30% match in train.
    # Early stopping was therefore selecting checkpoints on a leaky set, i.e.
    # the point of best receptor memorisation rather than best generalisation.
    # The inner split must use the SAME identity components as the folds (--thr).
    comp = json.load(open(f'{ROOT}/data/cv/receptor_components.json'))
    if a.thr not in comp['thresholds']:
        sys.exit(f'no components at threshold {a.thr}; have '
                 f'{sorted(comp["thresholds"])}')
    assign_rec = comp['thresholds'][a.thr]['assignment']
    par = {}
    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    bysmi = collections.defaultdict(set)
    for r in rows:
        if fold[r['id']] >= 0 and r['lig_smiles']:
            bysmi[r['lig_smiles']].add(assign_rec[r['id']])
    for ks in bysmi.values():
        ks = sorted(ks)
        for k in ks[1:]:
            x, y = find(ks[0]), find(k)
            if x != y: par[x] = y
    gid = {r['id']: find(assign_rec[r['id']]) for r in rows if fold[r['id']] >= 0}

    rnd = random.Random(a.seed)
    core_perm = core[:]; rnd.shuffle(core_perm)

    print(f'core {len(core)} | periphery {sum(1 for v in fold.values() if v >= 0)} '
          f'| target train {a.train_size}/fold\n')
    print(f'{"fold":>5} {"train":>7} {"= core":>8} {"+ peri":>7} {"innerval":>9} '
          f'{"heldout":>8} {"core:peri":>10}  rotating')
    for f in range(K):
        held = sorted(i for i, v in fold.items() if v == f)
        avail = [i for i, v in fold.items() if v >= 0 and v != f]

        gs = sorted({gid[i] for i in avail}); rnd.shuffle(gs)
        want, inner, taken = a.inner_frac * a.train_size, set(), 0
        for g in gs:
            mem = [i for i in avail if gid[i] == g]
            if not mem or len(mem) > want * 0.5 or taken + len(mem) > want * 1.25:
                continue
            inner.update(mem); taken += len(mem)
            if taken >= want:
                break
        tr_peri = sorted(set(avail) - inner)
        n_core = a.train_size - len(tr_peri)
        if n_core < 0 or n_core > len(core):
            sys.exit(f'fold {f}: need {n_core} core rows, have {len(core)}')
        tr = sorted(core_perm[:n_core]) + tr_peri

        for name, ids in (('train', tr), ('innerval', sorted(inner)),
                          ('heldout', held)):
            torch.save([graphs[i] for i in ids], f'{a.out}/cv_f{f}_{name}.pt')
        assert not (set(tr) & inner) and not (set(tr) & set(held))
        assert not (inner & set(held))
        print(f'{f:>5} {len(tr):>7} {n_core:>8} {len(tr_peri):>7} {len(inner):>9} '
              f'{len(held):>8} {n_core*100//len(tr)}:{len(tr_peri)*100//len(tr):<7} '
              f'{len(tr_peri)/len(tr):.0%}')

    print(f'\nwrote {3*K} datasets to {a.out}')
    print(f'v2 train split for reference: 3036 complexes')


if __name__ == '__main__':
    sys.exit(main())
