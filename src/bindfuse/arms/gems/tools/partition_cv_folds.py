#!/usr/bin/env python3
"""Balanced k-way partition: receptors HARD-separated, ligand overlap MINIMISED.

    tools/partition_cv_folds.py --thr 0.90 --folds 5 [--assay-weight 0.2] [--restarts 12]

Design
    NODES are receptor groups: complexes are merged if they share a receptor
    chain outright, or if any chain pair reaches `--thr` Smith-Waterman identity
    under the de-leak guards.  A node is never split, so no receptor and nothing
    within `--thr` of it ever appears in two folds.  This is the hard guarantee.

    EDGES are weighted by what a cut would cost:
        w(u,v) = LIG_W * rows sharing an exact ligand
               + ASSAY_W * rows sharing an assay
    Ligand carries full weight; assay is downweighted by default because
    assay_id is a paper DOI and papers legitimately span receptor families.

    A balanced k-way partition then minimises that cut under a hard capacity of
    ceil(n/k) rows per fold: greedy seeding, then move AND swap refinement
    (swaps matter -- with tight capacity most single moves are blocked), over
    several random restarts, keeping the best.

Feasibility note: a fold holds n/k rows, so every receptor group must fit.  That
caps `--thr` from below -- at 0.70 the largest group is 1,423 and at 0.30 it is
2,816, both larger than a 951-row fold, so balanced folds do not exist there.
"""
import argparse, collections, csv, json, math, os, random, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_units(rows, edges_json, thr):
    pos = {r['id']: k for k, r in enumerate(rows)}
    par = list(range(len(rows)))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    def union(x, y):
        a, b = find(x), find(y)
        if a != b: par[a] = b
    chain_ids, by_chain = {}, collections.defaultdict(list)
    for r in rows:
        for s in r['rec_seqs'].split(';'):
            chain_ids.setdefault(s, len(chain_ids))
            by_chain[chain_ids[s]].append(pos[r['id']])
    for m in by_chain.values():
        for k in m[1:]:
            union(m[0], k)
    for i, j, v in edges_json['edges']:
        if v >= thr and by_chain.get(i) and by_chain.get(j):
            union(by_chain[i][0], by_chain[j][0])
    g = collections.defaultdict(list)
    for k in range(len(rows)):
        g[find(k)].append(k)
    return list(g.values())


def build_edges(rows, units, lig_w, assay_w):
    unit_of = {k: u for u, mem in enumerate(units) for k in mem}
    w = collections.Counter()
    for key, mult in (('lig_smiles', lig_w), ('assay_id', assay_w)):
        if mult == 0:
            continue
        d = collections.defaultdict(list)
        for k, r in enumerate(rows):
            if r[key]:
                d[r[key]].append(k)
        for members in d.values():
            us = collections.Counter(unit_of[k] for k in members)
            ul = sorted(us)
            for i in range(len(ul)):
                for j in range(i + 1, len(ul)):
                    w[(ul[i], ul[j])] += mult * min(us[ul[i]], us[ul[j]])
    adj = collections.defaultdict(dict)
    for (a, b), v in w.items():
        adj[a][b] = v; adj[b][a] = v
    return adj


def cut_of(assign, adj):
    return sum(v for a, nb in adj.items() for b, v in nb.items()
               if a < b and assign[a] != assign[b])


def solve(units, adj, K, cap, rnd, rounds):
    size = [len(u) for u in units]
    order = sorted(range(len(units)), key=lambda u: (-size[u], rnd.random()))
    assign = [-1] * len(units); load = [0] * K
    for u in order:
        best, key = None, None
        for f in range(K):
            if load[f] + size[u] > cap:
                continue
            gain = sum(v for b, v in adj[u].items() if assign[b] == f)
            k = (-gain, load[f], rnd.random())
            if key is None or k < key:
                best, key = f, k
        if best is None:
            return None, float('inf')
        assign[u] = best; load[best] += size[u]

    def pull(u, f):
        return sum(v for b, v in adj[u].items() if assign[b] == f)

    for _ in range(rounds):
        moved = 0
        idx = list(range(len(units))); rnd.shuffle(idx)
        for u in idx:                                   # single moves
            f0 = assign[u]; here = pull(u, f0)
            for f in range(K):
                if f != f0 and load[f] + size[u] <= cap and pull(u, f) > here:
                    load[f0] -= size[u]; load[f] += size[u]
                    assign[u] = f; here = pull(u, f); f0 = f; moved += 1
        for a in idx:                                   # swaps
            for b in idx:
                if a >= b or assign[a] == assign[b]:
                    continue
                fa, fb = assign[a], assign[b]
                if (load[fa] - size[a] + size[b] > cap or
                        load[fb] - size[b] + size[a] > cap):
                    continue
                before = pull(a, fa) + pull(b, fb)
                w_ab = adj[a].get(b, 0)
                after = pull(a, fb) + pull(b, fa) - 2 * w_ab
                if after > before:
                    assign[a], assign[b] = fb, fa
                    load[fa] += size[b] - size[a]; load[fb] += size[a] - size[b]
                    moved += 1
        if not moved:
            break
    return assign, cut_of(assign, adj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--thr', type=float, default=0.90)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--assay-weight', type=float, default=0.2)
    ap.add_argument('--lig-weight', type=float, default=1.0)
    ap.add_argument('--restarts', type=int, default=12)
    ap.add_argument('--rounds', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(f'{ROOT}/data/cv/pool.csv')))
    J = json.load(open(f'{ROOT}/data/cv/receptor_components.json'))
    n, K = len(rows), a.folds
    units = build_units(rows, J, a.thr)
    size = [len(u) for u in units]
    cap = math.ceil(n / K)
    print(f'thr {a.thr:.2f}: {n} complexes -> {len(units)} receptor groups '
          f'(largest {max(size)}), capacity {cap}/fold')
    if max(size) > cap:
        sys.exit(f'INFEASIBLE: largest receptor group {max(size)} > capacity {cap}')
    adj = build_edges(rows, units, a.lig_weight, a.assay_weight)

    best, bcut = None, float('inf')
    for r in range(a.restarts):
        assign, cut = solve(units, adj, K, cap, random.Random(a.seed + r), a.rounds)
        if cut < bcut:
            best, bcut = assign, cut
        print(f'  restart {r}: cut {cut:.0f}' + ('  <- best' if cut == bcut else ''))
    assign = best
    print(f'best cut {bcut:.0f}')

    fold_of = {rows[k]['id']: assign[u] for u, mem in enumerate(units) for k in mem}
    out = a.out or f'{ROOT}/data/cv/folds_bal{int(a.thr*100):03d}.json'
    json.dump(fold_of, open(out, 'w'), indent=0)

    by_id = {r['id']: r for r in rows}; allids = set(by_id)
    print(f'\n{"fold":>5} {"n":>6} {"recept":>7} {"pAff":>6} {"sd":>5} '
          f'{"lig in train":>14} {"assay in train":>15}  origin tr/val/test')
    tl = ta = 0
    for f in range(K):
        held = {i for i in allids if fold_of[i] == f}
        rest = allids - held
        rl = {by_id[i]['lig_smiles'] for i in rest if by_id[i]['lig_smiles']}
        ra = {by_id[i]['assay_id'] for i in rest}
        nl = sum(1 for i in held if by_id[i]['lig_smiles'] in rl)
        na = sum(1 for i in held if by_id[i]['assay_id'] in ra)
        tl += nl; ta += na
        p = [float(by_id[i]['pAff']) for i in held]
        mu = sum(p) / len(p); sd = (sum((x - mu) ** 2 for x in p) / len(p)) ** 0.5
        org = collections.Counter(by_id[i]['origin_split'] for i in held)
        print(f'{f:>5} {len(held):>6} {len({by_id[i]["rec_key"] for i in held}):>7} '
              f'{mu:>6.2f} {sd:>5.2f} {nl:>8} ({nl/len(held):4.1%}) {na:>9} '
              f'({na/len(held):4.1%})  {org["train"]}/{org["val"]}/{org["test"]}')
    print(f'{"POOLED":>5} {n:>6} {"":>7} {"":>6} {"":>5} {tl:>8} ({tl/n:4.1%}) '
          f'{ta:>9} ({ta/n:4.1%})')
    # hard guarantee re-check
    chain_folds = collections.defaultdict(set)
    cid = {}
    for r in rows:
        for s in r['rec_seqs'].split(';'):
            cid.setdefault(s, len(cid))
            chain_folds[cid[s]].add(fold_of[r['id']])
    worst = max([v for i, j, v in J['edges']
                 if chain_folds.get(i) and chain_folds.get(j)
                 and (chain_folds[i] | chain_folds[j]) - (chain_folds[i] & chain_folds[j])]
                + [0.0])
    print(f'\nVERIFY chains shared between folds: '
          f'{sum(1 for s in chain_folds.values() if len(s) > 1)} (must be 0)')
    print(f'VERIFY max receptor identity across folds: {worst:.4f} (must be < {a.thr})')
    print(f'wrote {out}')


if __name__ == '__main__':
    sys.exit(main())
