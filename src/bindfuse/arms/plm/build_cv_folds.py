#!/usr/bin/env python3
"""build_cv_folds.py -- 5-fold cross-validation over the ENTIRE canonical pool.

WHAT THIS REPLACES AND WHY
--------------------------
Every number in this project so far rests on one 617/446 val/test draw. That draw
is small enough that its composition matters: the v1 test half had a 2nd-
percentile draw on corr(MW, affinity), which is why it was re-partitioned into
v2 at all. Cross-validation removes the dependence on any single draw -- every
one of the 2805 canonical rows is predicted exactly once, by a model that never
saw it -- and the fold-to-fold spread is a direct, honest measurement of how much
the earlier single-split numbers were at the mercy of the partition.

HOW A FOLD IS MADE DISJOINT
---------------------------
The requirement is that a model is never tested on a receptor it has seen. A 90%
receptor-identity clustering (data/receptor_clusters_90.json, 783 clusters over
this pool) is the unit that enforces it: whole clusters move together, so no
fold can contain a receptor 90% identical to one in its own training set.

Clusters alone are not sufficient. 137 of the 1242 assays span more than one
receptor cluster (up to 9). If clusters were assigned independently, an assay
could be split across the train/test boundary and the model could recover the
assay's offset from the training half -- which is precisely the shortcut this
project has repeatedly caught models taking. So the blocking unit is the
CONNECTED COMPONENT of the bipartite (receptor cluster, assay) graph: two
clusters that share an assay, and two assays that share a cluster, are welded
into one block. 667 blocks result; the largest holds 289 rows (10.3% of the
pool), which still fits inside a fold.

The guarantee is therefore stronger than asked for: across the train/test
boundary of every fold, neither a 90%-identical receptor NOR an assay is shared.

The inner dev split used for early stopping is carved from the training blocks by
the same rule, so the stopping epoch is never chosen on a receptor cluster or
assay that appears in that fold's training data either.

WHAT IS NOT RE-DERIVED PER FOLD
-------------------------------
The stage-1 PPI head and the learning rate are held FIXED across all folds.

  * The PPI set was leak-filtered (strict2) against our train, val AND test --
    the whole pool -- so the same pretrained head is leak-free with respect to
    every fold. Nothing needs re-filtering. This was luck, not planning, and it
    is verified rather than assumed: tools/verify_cv_folds.py re-checks it.

  * The learning rate (2e-4) was selected on the v2 train_dev split, whose rows
    are inside this pool. Re-screening it per fold would be more defensible in
    principle but would multiply the run count fivefold and, worse, would make
    each fold's result depend on a 300-row inner search. Holding it fixed is the
    lesser evil; it is recorded as a limitation, not hidden.

EMBEDDINGS
----------
A fold mixes rows drawn from the train, val and test memmaps, and an index view
can only address ONE .npy. So the three are concatenated once into a single
`pool_*.npy` in a fixed row order, and every fold is a zero-copy index view into
that. The backbone is never re-run: these are the same fp16 tensors, relocated.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CACHE = HERE / "cache"
DATA = HERE / "data"
CVDIR = DATA / "cv"
SOURCES = ("train", "val", "test")
K = 5
DEV_FRAC = 0.15
SEED = 20260830          # fixed: fold assignment must be reproducible


def load_pool():
    rows, index = [], []
    for s in SOURCES:
        jl = [json.loads(l) for l in (DATA / f"{s}.jsonl").read_text().splitlines() if l.strip()]
        idx = json.loads((CACHE / f"{s}_index.json").read_text())
        assert [r["id"] for r in jl] == [e["id"] for e in idx], \
            f"{s}: jsonl and cache index disagree on row order"
        for r, e in zip(jl, idx):
            r["_src"] = s
            rows.append(r)
            index.append(dict(e, _src=s))
    return rows, index


def blocks_of(rows, clusters, min_pep=8):
    """Connected components of the (receptor cluster, assay, peptide) graph.

    Peptides are a third node type, added after an audit of the cluster+assay
    partition found 123 test peptides IDENTICAL to a training peptide and 40 more
    that were substrings of one (median length 12). Receptor and assay
    disjointness were already exact; peptide reuse is a separate axis, because the
    same peptide is frequently assayed against several unrelated receptors.

    Whether that constitutes leakage is arguable -- the model still faces an
    unseen receptor -- but it costs almost nothing to exclude: welding peptides
    into the blocks takes the partition from 667 to 596 blocks and leaves the
    largest block at 324 rows (11.6% of the pool), which still fits a 561-row
    fold. Given a free choice between "arguably fine" and "certainly clean", take
    the second.

    Containment edges (a peptide occurring verbatim inside a longer one, both at
    least `min_pep` residues) are included and turn out to be free: they merge a
    further 26 blocks without changing the largest. The floor exists because
    short peptides are substrings of unrelated longer ones by chance, and welding
    on those would chain the pool into one useless component.
    """
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for r in rows:
        union(("c", clusters[r["receptor"]]), ("a", r["assay_id"]))
        union(("c", clusters[r["receptor"]]), ("p", r["ligand"]))
    longs = sorted({r["ligand"] for r in rows if len(r["ligand"]) >= min_pep}, key=len)
    for i, p in enumerate(longs):
        for q in longs[i + 1:]:
            if len(q) > len(p) and p in q:
                union(("p", p), ("p", q))
    members = defaultdict(list)
    for i, r in enumerate(rows):
        members[find(("c", clusters[r["receptor"]]))].append(i)
    return list(members.values())


def balanced_assign(blocks, k, key):
    """Greedy largest-first bin packing: each block goes to the emptiest fold.

    Deterministic, and good enough -- with 667 blocks and a largest block of 10%
    of the pool the folds land within a few percent of each other, which is
    checked and printed rather than trusted.
    """
    order = sorted(range(len(blocks)), key=lambda b: (-len(blocks[b]), key(b)))
    load = [0] * k
    assign = {}
    for b in order:
        f = min(range(k), key=lambda j: (load[j], j))
        assign[b] = f
        load[f] += len(blocks[b])
    return assign


def describe(name, rows, clusters):
    aff = np.array([r["affinity"] for r in rows], float)
    nas = len({r["assay_id"] for r in rows})
    ncl = len({clusters[r["receptor"]] for r in rows})
    multi = sum(c for c in Counter(r["assay_id"] for r in rows).values() if c > 1)
    return (f"  {name:<14s} n={len(rows):<5d} assays={nas:<5d} clusters={ncl:<4d} "
            f"pAff {aff.mean():.2f}+-{aff.std():.2f}  in-multi-row-assay {multi/len(rows):.0%}")


def main() -> int:
    rows, index = load_pool()
    clusters = json.loads((DATA / "receptor_clusters_90.json").read_text())
    missing = [r["id"] for r in rows if r["receptor"] not in clusters]
    assert not missing, f"{len(missing)} rows have no 90% receptor cluster"
    print(f"pool: {len(rows)} rows  "
          f"{len({clusters[r['receptor']] for r in rows})} receptor clusters  "
          f"{len({r['assay_id'] for r in rows})} assays")

    blocks = blocks_of(rows, clusters)
    sizes = sorted((len(b) for b in blocks), reverse=True)
    print(f"blocks (receptor-cluster + assay + peptide components): {len(blocks)}  "
          f"largest {sizes[0]} rows ({sizes[0]/len(rows):.1%})  median {sizes[len(sizes)//2]}")

    # Block identity is the sorted tuple of row ids: stable across reruns and
    # independent of dict iteration order, so the folds are reproducible.
    bkey = {i: min(rows[j]["id"] for j in b) for i, b in enumerate(blocks)}
    assign = balanced_assign(blocks, K, lambda b: bkey[b])

    fold_of_row = {}
    for bi, b in enumerate(blocks):
        for j in b:
            fold_of_row[j] = assign[bi]

    CVDIR.mkdir(parents=True, exist_ok=True)
    # ---- one packed pool cache; folds are views into it
    pool_index = []
    for side in ("ligand", "receptor"):
        arrs = [np.load(CACHE / f"{s}_{side}.npy", mmap_mode="r") for s in SOURCES]
        total = sum(a.shape[0] for a in arrs)
        out = np.lib.format.open_memmap(CACHE / f"pool_{side}.npy", mode="w+",
                                        dtype=arrs[0].dtype, shape=(total, arrs[0].shape[1]))
        base, off = {}, 0
        for s, a in zip(SOURCES, arrs):
            out[off:off + a.shape[0]] = a
            base[s] = off
            off += a.shape[0]
        out.flush()
        del out
        if side == "ligand":
            lig_base = base
        else:
            rec_base = base
        print(f"  packed pool_{side}.npy  {total} vectors")
    for e in index:
        pool_index.append(dict(id=e["id"], assay_id=e["assay_id"], affinity=e["affinity"],
                               lo=e["lo"] + lig_base[e["_src"]], ll=e["ll"],
                               ro=e["ro"] + rec_base[e["_src"]], rl=e["rl"]))
    (CACHE / "pool_index.json").write_text(json.dumps(pool_index))

    rng = np.random.default_rng(SEED)
    manifest = {"k": K, "seed": SEED, "dev_frac": DEV_FRAC, "n_pool": len(rows), "folds": []}
    print()
    for f in range(K):
        te = [j for j in range(len(rows)) if fold_of_row[j] == f]
        tr_blocks = [bi for bi in range(len(blocks)) if assign[bi] != f]
        # carve dev from the TRAINING blocks, by block, to the target fraction
        order = rng.permutation(len(tr_blocks))
        want = DEV_FRAC * (len(rows) - len(te))
        dev_blocks, got = set(), 0
        for o in order:
            if got >= want:
                break
            bi = tr_blocks[o]
            dev_blocks.add(bi)
            got += len(blocks[bi])
        dev = [j for bi in dev_blocks for j in blocks[bi]]
        core = [j for bi in tr_blocks if bi not in dev_blocks for j in blocks[bi]]
        assert not (set(core) & set(dev) | set(core) & set(te) | set(dev) & set(te))
        assert len(core) + len(dev) + len(te) == len(rows)
        for nm, sel in (("core", core), ("dev", dev), ("test", te)):
            split = f"cv{f}_{nm}"
            sel = sorted(sel)
            (CVDIR / f"{split}.jsonl").write_text(
                "".join(json.dumps({k: v for k, v in rows[j].items() if k != "_src"}) + "\n"
                        for j in sel))
            (CACHE / f"{split}_index.json").write_text(
                json.dumps([pool_index[j] for j in sel]))
            for side in ("ligand", "receptor"):
                link = CACHE / f"{split}_{side}.npy"
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(f"pool_{side}.npy")
        print(f"fold {f}")
        for nm, sel in (("cv%d_core" % f, core), ("cv%d_dev" % f, dev), ("cv%d_test" % f, te)):
            print(describe(nm, [rows[j] for j in sorted(sel)], clusters))
        manifest["folds"].append(dict(fold=f, n_core=len(core), n_dev=len(dev), n_test=len(te)))

    (CVDIR / "manifest.json").write_text(json.dumps(manifest, indent=1))
    covered = Counter(fold_of_row[j] for j in range(len(rows)))
    print(f"\nevery row predicted exactly once: {sum(covered.values())} == {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
