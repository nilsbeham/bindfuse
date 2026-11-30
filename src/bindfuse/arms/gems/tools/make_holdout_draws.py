#!/usr/bin/env python3
"""Repeated grouped 80/20 hold-outs -- the comparison values for the v2 test result.

WHY NOT A 5-FOLD PARTITION
    The pool contains one indivisible congeneric group of 2,919 rows (61%): the
    same receptor family, measured across many papers.  A balanced fold is 951
    rows, so that group must span at least four of five folds -- putting its
    rows on both sides of every boundary.  Measured consequence: 40-53% of each
    balanced fold shares an exact ligand with its own training set, against
    2.6% for the v2 test set.  Equal folds and test-set-like difficulty cannot
    both hold on this data.

WHAT THIS DOES
    Draws N independent 80/20 hold-outs instead.  Each held-out set is 951 rows
    (exactly 20%) assembled from WHOLE indivisible groups taken from the 1,836-row
    periphery; the congeneric core always stays in training, which is also where
    it sits in the v2 split (the v2 test set is 82% periphery).  Every draw
    therefore has the same size and the same character as the real test set, and
    the spread across draws is the evidence for whether the v2 boundary was a
    favourable one.

    This mirrors how the v2 split was validated in the first place: re-deal the
    boundary many times and see where the actual draw falls.

    tools/make_holdout_draws.py --draws 10
"""
import argparse, collections, csv, json, os, random, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--draws', type=int, default=10)
    ap.add_argument('--frac', type=float, default=0.20)
    ap.add_argument('--seed', type=int, default=20260830)
    ap.add_argument('--groups', default=f'{ROOT}/data/cv/folds_thr030.json',
                    help='fold file whose largest fold is the congeneric core')
    ap.add_argument('--out', default=f'{ROOT}/data/cv/holdout_draws.json')
    a = ap.parse_args()

    rows = list(csv.DictReader(open(f'{ROOT}/data/cv/pool.csv')))
    by_id = {r['id']: r for r in rows}
    allids = {r['id'] for r in rows}
    n = len(rows)
    target = round(a.frac * n)

    # indivisible groups, same definition the fold builder used
    comp = json.load(open(f'{ROOT}/data/cv/receptor_components.json'))
    grp_assign = comp['thresholds']['0.30']['assignment']
    groups = collections.defaultdict(list)
    for cid, g in grp_assign.items():
        groups[g].append(cid)
    # ligand identity also binds
    par = {g: g for g in groups}
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    bysmi = collections.defaultdict(set)
    for r in rows:
        if r['lig_smiles']:
            bysmi[r['lig_smiles']].add(grp_assign[r['id']])
    for gs in bysmi.values():
        gs = sorted(gs)
        for g in gs[1:]:
            x, y = find(gs[0]), find(g)
            if x != y: par[x] = y
    merged = collections.defaultdict(list)
    for g, mem in groups.items():
        merged[find(g)].extend(mem)
    units = list(merged.values())
    core = max(units, key=len)
    peri = [u for u in units if u is not core]
    npe = sum(len(u) for u in peri)
    print(f'{n} complexes | core {len(core)} (always training) | periphery {npe} '
          f'in {len(peri)} groups | hold-out target {target}')
    if npe < target:
        sys.exit(f'periphery ({npe}) smaller than a {a.frac:.0%} hold-out ({target})')

    rnd = random.Random(a.seed)
    draws = {}
    print(f'\n{"draw":>5} {"held out":>9} {"train":>7} {"assays":>7} {"recept":>7} '
          f'{"lig in train":>13} {"assay in train":>15}  origin tr/val/test')
    for d in range(a.draws):
        order = list(range(len(peri)))
        rnd.shuffle(order)
        held, tot = [], 0
        for u in order:
            m = peri[u]
            if tot + len(m) > target:
                continue
            held.extend(m); tot += len(m)
            if tot >= target * 0.995:
                break
        held = set(held)
        rest = allids - held
        rl = {by_id[i]['lig_smiles'] for i in rest if by_id[i]['lig_smiles']}
        ra = {by_id[i]['assay_id'] for i in rest}
        nl = sum(1 for i in held if by_id[i]['lig_smiles'] in rl)
        na = sum(1 for i in held if by_id[i]['assay_id'] in ra)
        org = collections.Counter(by_id[i]['origin_split'] for i in held)
        print(f'{d:>5} {len(held):>9} {len(rest):>7} '
              f'{len({by_id[i]["assay_id"] for i in held}):>7} '
              f'{len({by_id[i]["rec_key"] for i in held}):>7} '
              f'{nl:>7} ({nl/len(held):4.1%}) {na:>9} ({na/len(held):4.1%})  '
              f'{org["train"]}/{org["val"]}/{org["test"]}')
        draws[str(d)] = sorted(held)

    json.dump(draws, open(a.out, 'w'), indent=0)
    print(f'\nwrote {a.out}')


if __name__ == '__main__':
    sys.exit(main())
