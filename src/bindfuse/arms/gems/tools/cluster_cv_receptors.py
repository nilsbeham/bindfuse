#!/usr/bin/env python3
"""All-vs-all Smith-Waterman over the 1,094 receptors in the CV pool, then
single-linkage components at a range of identity thresholds.

Uses exactly the identity definition and the guards from the de-leak filter
(tools/build_deleaked_split_v6.py) so the CV folds are separated by the same
yardstick the pretraining set was separated by:

    identity  = matches / min(len_a, len_b)      (BLOSUM62, gap 11/1)
    MIN_LEN   = 50   -- a hit is only trusted if the shorter chain is >= 50 aa,
                        otherwise a short domain aligns to anything by chance
    NEAR_ID / NEAR_ALN = 0.80 / 10 -- but a >=80% hit over >=10 aligned columns
                        counts regardless of length: that is a real shared motif

A complex may carry several chains; two complexes are linked if ANY chain pair
links.  Components are then the unit of fold assignment.

    tools/cluster_cv_receptors.py            # report thresholds, write json
"""
import json, os, sys, itertools
from multiprocessing import Pool
import csv
import parasail

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPEN, EXTEND = 11, 1
MIN_LEN, NEAR_ID, NEAR_ALN = 50, 0.80, 10
THRESHOLDS = [0.30, 0.40, 0.50, 0.70, 0.90, 0.95]

SEQS = None      # filled per worker


def init(seqs):
    global SEQS
    SEQS = seqs


def row(i):
    """Identity of chain i against every chain j > i.  Returns (i, [(j, id)])."""
    a = SEQS[i]
    out = []
    for j in range(i + 1, len(SEQS)):
        b = SEQS[j]
        r = parasail.sw_stats_striped_16(a, b, OPEN, EXTEND, parasail.blosum62)
        if r.matches <= 0:
            continue
        ml = min(len(a), len(b))
        v = r.matches / ml
        if v < THRESHOLDS[0]:
            continue
        trusted = (ml >= MIN_LEN) or (v >= NEAR_ID and r.length >= NEAR_ALN)
        if trusted:
            out.append((j, round(v, 4)))
    return i, out


def components(n, edges, thr):
    par = list(range(n))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for i, j, v in edges:
        if v >= thr:
            a, b = find(i), find(j)
            if a != b:
                par[a] = b
    grp = {}
    for i in range(n):
        grp.setdefault(find(i), []).append(i)
    return list(grp.values())


def main():
    rows = list(csv.DictReader(open(f'{ROOT}/data/cv/pool.csv')))
    # unique CHAIN sequences, and the map complex -> its chain indices
    chain_ids, seqs = {}, []
    cx_chains = {}
    for r in rows:
        idxs = []
        for s in r['rec_seqs'].split(';'):
            if s not in chain_ids:
                chain_ids[s] = len(seqs); seqs.append(s)
            idxs.append(chain_ids[s])
        cx_chains[r['id']] = sorted(set(idxs))
    n = len(seqs)
    print(f'{len(rows)} complexes, {n} unique receptor CHAINS', flush=True)

    with Pool(os.cpu_count(), initializer=init, initargs=(seqs,)) as p:
        edges = []
        for k, (i, out) in enumerate(p.imap_unordered(row, range(n), chunksize=8), 1):
            edges.extend((i, j, v) for j, v in out)
            if k % 200 == 0:
                print(f'  {k}/{n} chains scanned, {len(edges)} edges >= {THRESHOLDS[0]}', flush=True)

    print(f'\n{len(edges)} chain pairs at identity >= {THRESHOLDS[0]}\n')
    print(f'{"thr":>6} {"chain comps":>12} {"complex comps":>14} {"largest":>8} {"top-5 sizes"}')
    report = {}
    for thr in THRESHOLDS:
        comps = components(n, edges, thr)
        lab = {}
        for ci, c in enumerate(comps):
            for x in c:
                lab[x] = ci
        # a complex joins every component its chains touch -> merge those too
        par = {ci: ci for ci in range(len(comps))}
        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        for cid, idxs in cx_chains.items():
            cs = [lab[i] for i in idxs]
            for a in cs[1:]:
                ra, rb = find(cs[0]), find(a)
                if ra != rb:
                    par[ra] = rb
        cx_comp = {cid: find(lab[idxs[0]]) for cid, idxs in cx_chains.items()}
        sizes = {}
        for cid, g in cx_comp.items():
            sizes[g] = sizes.get(g, 0) + 1
        top = sorted(sizes.values(), reverse=True)[:5]
        print(f'{thr:>6.2f} {len(comps):>12} {len(sizes):>14} {top[0]:>8}  {top}')
        report[f'{thr:.2f}'] = dict(n_components=len(sizes), largest=top[0],
                                    top5=top, assignment=cx_comp)

    json.dump(dict(edges=[[i, j, v] for i, j, v in edges],
                   thresholds=report), open(f'{ROOT}/data/cv/receptor_components.json', 'w'))
    print(f'\nwrote data/cv/receptor_components.json')


if __name__ == '__main__':
    sys.exit(main())
