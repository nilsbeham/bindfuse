#!/usr/bin/env python3
"""A genuine disjoint 5-fold CV, grouped by receptor similarity AND ligand.

    tools/build_periphery_folds.py [--folds 5] [--thr 0.30] [--seed 0]

Groups are indivisible under BOTH keys the user cares about:
    * receptor -- shared chain, or any chain pair at >= `--thr` identity
    * ligand   -- identical canonical SMILES

Those groups do not divide into five equal parts, because exactly one of them
holds 2,919 rows (61% of the pool): one receptor family measured across many
papers, welded together by peptides that recur across its members.  Forcing it
into folds was tried and measured (tools/partition_cv_folds.py, a balanced
min-cut with ligand as the cut cost): the best achievable was 43% of held-out
rows sharing an exact ligand with their own training set, and 87.6% in the worst
fold.  That is not a test set.

So this script does the other thing: the oversized group is PINNED TO TRAINING
(fold -1) and the remaining 343 groups are split into k balanced disjoint folds
by longest-processing-time.  Result: equal folds, every row held out exactly
once, 0.0% ligand overlap, constant training size.

The cost, stated plainly: the congeneric core is never evaluated.  It is a
redundant block that cannot be held out without leaking into itself.  The v2
test set is 82% periphery, so what this CV measures is what the reported test
number measures.
"""
import argparse, collections, csv, json, os, random, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--thr', type=float, default=0.30)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=f'{ROOT}/data/cv/folds_periphery5.json')
    a = ap.parse_args()

    rows = list(csv.DictReader(open(f'{ROOT}/data/cv/pool.csv')))
    by_id = {r['id']: r for r in rows}
    allids = set(by_id)
    comp = json.load(open(f'{ROOT}/data/cv/receptor_components.json'))
    key = f'{a.thr:.2f}'
    if key not in comp['thresholds']:
        sys.exit(f'no components at {key}; rerun tools/cluster_cv_receptors.py')
    assign_rec = comp['thresholds'][key]['assignment']

    groups = collections.defaultdict(list)
    for cid, g in assign_rec.items():
        groups[g].append(cid)
    par = {g: g for g in groups}
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    bysmi = collections.defaultdict(set)
    for r in rows:
        if r['lig_smiles']:
            bysmi[r['lig_smiles']].add(assign_rec[r['id']])
    n_lig = 0
    for gs in bysmi.values():
        gs = sorted(gs)
        for g in gs[1:]:
            x, y = find(gs[0]), find(g)
            if x != y:
                par[x] = y; n_lig += 1
    merged = collections.defaultdict(list)
    for g, mem in groups.items():
        merged[find(g)].extend(mem)
    units = sorted(merged.values(), key=len, reverse=True)
    core, peri = units[0], units[1:]
    npe = sum(len(u) for u in peri)
    print(f'{len(rows)} complexes -> {len(units)} groups '
          f'(receptor >= {a.thr:.2f} + identical ligand; {n_lig} ligand merges)')
    print(f'  core pinned to training : {len(core):5d} rows ({len(core)/len(rows):.0%})')
    print(f'  periphery, cross-validated: {npe:5d} rows in {len(peri)} groups '
          f'(largest {len(peri[0])})')

    rnd = random.Random(a.seed)
    load = [0] * a.folds
    fold_of = {cid: -1 for cid in core}
    for u in sorted(peri, key=lambda u: (-len(u), rnd.random())):
        k = min(range(a.folds), key=lambda x: (load[x], rnd.random()))
        for cid in u:
            fold_of[cid] = k
        load[k] += len(u)

    print(f'\n{"fold":>5} {"held out":>9} {"train":>7} {"recept":>7} {"assays":>7} '
          f'{"pAff":>6} {"sd":>5} {"lig in train":>14} {"assay in train":>15}  tr/val/test')
    ok = True
    for k in range(a.folds):
        held = {i for i, v in fold_of.items() if v == k}
        rest = allids - held
        rl = {by_id[i]['lig_smiles'] for i in rest if by_id[i]['lig_smiles']}
        ra = {by_id[i]['assay_id'] for i in rest}
        nl = sum(1 for i in held if by_id[i]['lig_smiles'] in rl)
        na = sum(1 for i in held if by_id[i]['assay_id'] in ra)
        p = [float(by_id[i]['pAff']) for i in held]
        mu = sum(p) / len(p); sd = (sum((x - mu) ** 2 for x in p) / len(p)) ** 0.5
        org = collections.Counter(by_id[i]['origin_split'] for i in held)
        print(f'{k:>5} {len(held):>9} {len(rest):>7} '
              f'{len({by_id[i]["rec_key"] for i in held}):>7} '
              f'{len({by_id[i]["assay_id"] for i in held}):>7} {mu:>6.2f} {sd:>5.2f} '
              f'{nl:>8} ({nl/len(held):4.1%}) {na:>9} ({na/len(held):4.1%})  '
              f'{org["train"]}/{org["val"]}/{org["test"]}')
        ok &= (nl == 0)

    # hard guarantee: no receptor chain, and nothing within thr of it, in two folds
    cid = {}
    chain_folds = collections.defaultdict(set)
    for r in rows:
        for s in r['rec_seqs'].split(';'):
            cid.setdefault(s, len(cid))
            chain_folds[cid[s]].add(fold_of[r['id']])
    shared = sum(1 for s in chain_folds.values() if len({x for x in s if x >= 0}) > 1)
    worst = 0.0
    for i, j, v in comp['edges']:
        fi = {x for x in chain_folds.get(i, ()) if x >= 0}
        fj = {x for x in chain_folds.get(j, ()) if x >= 0}
        if fi and fj and (fi | fj) - (fi & fj):
            worst = max(worst, v)
    print(f'\nVERIFY chains shared between folds : {shared} (must be 0)')
    print(f'VERIFY max receptor identity across folds: {worst:.4f} (must be < {a.thr})')
    print(f'VERIFY exact-ligand overlap             : {"0 in every fold" if ok else "NONZERO"}')
    json.dump(fold_of, open(a.out, 'w'), indent=0)
    print(f'wrote {a.out}')
    return 0 if (ok and not shared and worst < a.thr) else 1


if __name__ == '__main__':
    sys.exit(main())
