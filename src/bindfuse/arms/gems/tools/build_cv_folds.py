#!/usr/bin/env python3
"""Assign the 4,755 merged complexes to 5 CV folds with no leakage between them.

    tools/build_cv_folds.py --thr 0.90 [--folds 5] [--seed 0] [--no-ligand-union]

Grouping (union-find; a group is indivisible and lands wholly in one fold):
  1. RECEPTOR   -- two complexes are joined if any of their receptor chains reach
                   `thr` Smith-Waterman identity under the de-leak guards
                   (identity = matches/min(len), MIN_LEN 50, or >=0.80 over >=10
                   aligned columns).  Edges come from cluster_cv_receptors.py.
  2. ASSAY      -- same assay_id.  Two rows from one paper share protocol,
                   reference compound and often the whole congeneric series;
                   splitting them lets a fold predict its own calibration.
  3. LIGAND     -- identical canonical SMILES.  The same molecule measured
                   against two receptors is still the same graph half.

Balancing: components are placed largest-first into the currently smallest fold
(LPT).  With one dominant component perfect balance is impossible -- the report
prints the real sizes so the imbalance is visible rather than assumed away.

Nothing is written outside data/cv/.  This script does NOT train anything.
"""
import argparse, csv, json, os, sys, collections, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--thr', type=float, default=0.90)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-ligand-union', action='store_true')
    ap.add_argument('--assay-union', action='store_true',
                    help='also force whole assays into one fold. OFF by default: assay_id is a\n'
                         'paper DOI and papers span several receptors, so this bridges unrelated\n'
                         'receptor families into one 2,487-complex blob (see --help notes).')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(f'{ROOT}/data/cv/pool.csv')))
    J = json.load(open(f'{ROOT}/data/cv/receptor_components.json'))
    ids = [r['id'] for r in rows]
    pos = {i: k for k, i in enumerate(ids)}
    n = len(rows)

    par = list(range(n))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    def union(x, y):
        a_, b_ = find(x), find(y)
        if a_ != b_:
            par[a_] = b_
            return True
        return False

    # --- 1. receptor identity ------------------------------------------------
    chain_ids, cx_chains = {}, {}
    for r in rows:
        idxs = []
        for s in r['rec_seqs'].split(';'):
            chain_ids.setdefault(s, len(chain_ids))
            idxs.append(chain_ids[s])
        cx_chains[r['id']] = sorted(set(idxs))
    by_chain = collections.defaultdict(list)
    for cid, idxs in cx_chains.items():
        for i in idxs:
            by_chain[i].append(pos[cid])
    # complexes sharing a chain are joined outright
    n_rec = 0
    for i, members in by_chain.items():
        for m in members[1:]:
            n_rec += union(members[0], m)
    # ...and chains linked at >= thr join their complex sets
    for i, j, v in J['edges']:
        if v >= a.thr:
            for x in by_chain.get(i, []):
                for y in by_chain.get(j, []):
                    n_rec += union(x, y)
                    break                      # one link merges the components
                break

    # --- 2. assay ------------------------------------------------------------
    n_assay = 0
    by_assay = collections.defaultdict(list)
    for k, r in enumerate(rows):
        by_assay[r['assay_id']].append(k)
    if a.assay_union:
        for _, members in by_assay.items():
            for m in members[1:]:
                n_assay += union(members[0], m)

    # --- 3. identical ligand -------------------------------------------------
    n_lig = 0
    if not a.no_ligand_union:
        by_smi = collections.defaultdict(list)
        for k, r in enumerate(rows):
            if r['lig_smiles']:
                by_smi[r['lig_smiles']].append(k)
        for _, members in by_smi.items():
            for m in members[1:]:
                n_lig += union(members[0], m)

    comps = collections.defaultdict(list)
    for k in range(n):
        comps[find(k)].append(k)
    comps = sorted(comps.values(), key=lambda c: (-len(c), ids[c[0]]))
    print(f'threshold {a.thr:.2f}: {len(comps)} indivisible groups '
          f'(merges: receptor {n_rec}, assay {n_assay}, ligand {n_lig})')
    print(f'  largest groups: {[len(c) for c in comps[:6]]}')

    # --- LPT assignment ------------------------------------------------------
    rnd = random.Random(a.seed)
    fold_of = [None] * n
    sizes = [0] * a.folds
    for c in comps:
        smallest = min(range(a.folds), key=lambda f: (sizes[f], rnd.random()))
        for k in c:
            fold_of[k] = smallest
        sizes[smallest] += len(c)

    # --- verification --------------------------------------------------------
    print(f'\n{"fold":>5} {"n":>6} {"assays":>7} {"receptors":>10} '
          f'{"pAff mean":>10} {"sd":>6} {"IC50%":>6} {"origin train/val/test"}')
    ok = True
    for f in range(a.folds):
        mem = [k for k in range(n) if fold_of[k] == f]
        p = [float(rows[k]['pAff']) for k in mem]
        mu = sum(p) / len(p)
        sd = (sum((x - mu) ** 2 for x in p) / len(p)) ** 0.5
        ic = sum(1 for k in mem if rows[k]['measurement_type'] == 'IC50') / len(mem)
        org = collections.Counter(rows[k]['origin_split'] for k in mem)
        print(f'{f:>5} {len(mem):>6} {len({rows[k]["assay_id"] for k in mem}):>7} '
              f'{len({rows[k]["rec_key"] for k in mem}):>10} {mu:>10.3f} {sd:>6.3f} '
              f'{ic:>6.1%} {org["train"]}/{org["val"]}/{org["test"]}')

    # leakage re-check, independent of the union-find above
    fold_chains = collections.defaultdict(set)
    for k in range(n):
        for i in cx_chains[ids[k]]:
            fold_chains[fold_of[k]].add(i)
    chain_folds = collections.defaultdict(set)
    for k in range(n):
        for i in cx_chains[ids[k]]:
            chain_folds[i].add(fold_of[k])
    worst = 0.0
    for i, j, v in J['edges']:
        fi, fj = chain_folds.get(i), chain_folds.get(j)
        if fi and fj and (fi | fj) - (fi & fj):     # they live in different folds
            worst = max(worst, v)
    shared = sum(1 for i in fold_chains for j in fold_chains
                 if i < j and fold_chains[i] & fold_chains[j])
    print(f'\nVERIFY  chains shared between fold pairs: {shared} (must be 0)')
    print(f'VERIFY  max receptor identity across folds: {worst:.4f} '
          f'(must be < {a.thr:.2f})')
    astr = sum(1 for _, m in by_assay.items() if len({fold_of[k] for k in m}) > 1)
    arow = sum(len(m) for _, m in by_assay.items() if len({fold_of[k] for k in m}) > 1)
    tag = '(must be 0)' if a.assay_union else '(informational: --assay-union is off)'
    print(f'VERIFY  assays straddling folds: {astr} of {len(by_assay)}, '
          f'{arow} rows {tag}')
    if shared or worst >= a.thr or (astr and a.assay_union):
        ok = False
        print('\n*** VERIFICATION FAILED ***')

    out = a.out or f'{ROOT}/data/cv/folds_thr{int(a.thr*100):03d}.json'
    json.dump({ids[k]: fold_of[k] for k in range(n)}, open(out, 'w'), indent=0)
    print(f'\nwrote {out}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
