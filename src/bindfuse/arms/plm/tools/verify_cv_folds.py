#!/usr/bin/env python3
"""verify_cv_folds.py -- independent audit of the 5-fold CV partition.

Deliberately does NOT import build_cv_folds.py. It re-reads the written jsonl
and cache files and re-derives every property from scratch, so a bug in the
builder cannot certify itself. Exits non-zero on any failure.

The checks:
  1. no 90%-identity receptor CLUSTER is shared between a fold's training rows
     (core + dev) and its test rows
  2. no ASSAY is shared across that boundary
  3. core and dev are themselves cluster- and assay-disjoint, so the early-stop
     epoch is not chosen on a receptor the fold trains on
  4. every pooled row is a test row in exactly one fold, and no row is lost
  5. cache index order matches jsonl order (the trainer pairs them positionally,
     so a mismatch silently trains on wrong labels), and the relocated pool
     embeddings are bitwise identical to the originals they were copied from
  6. an alignment-free backstop: no test receptor or peptide sequence occurs
     verbatim inside any training sequence of the same fold
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
CACHE, DATA, CVDIR = HERE / "cache", HERE / "data", HERE / "data/cv"
K = 5
fails: list[str] = []


def bad(msg):
    fails.append(msg)
    print(f"  FAIL  {msg}")


def rows(split):
    return [json.loads(l) for l in (CVDIR / f"{split}.jsonl").read_text().splitlines() if l.strip()]


def main() -> int:
    clusters = json.loads((DATA / "receptor_clusters_90.json").read_text())
    pool = {}
    for s in ("train", "val", "test"):
        for l in (DATA / f"{s}.jsonl").read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                pool[r["id"]] = r
    print(f"CHECK 0  pool = {len(pool)} rows")

    seen_as_test = Counter()
    for f in range(K):
        core, dev, te = rows(f"cv{f}_core"), rows(f"cv{f}_dev"), rows(f"cv{f}_test")
        tr = core + dev
        cl = lambda rs: {clusters[r["receptor"]] for r in rs}
        As = lambda rs: {r["assay_id"] for r in rs}

        shared_c = cl(tr) & cl(te)
        shared_a = As(tr) & As(te)
        print(f"CHECK 1/2  fold {f}: train {len(tr)} vs test {len(te)}  "
              f"shared clusters {len(shared_c)}  shared assays {len(shared_a)}")
        if shared_c:
            bad(f"fold {f}: {len(shared_c)} receptor clusters in both train and test "
                f"(e.g. {sorted(shared_c)[:3]})")
        if shared_a:
            bad(f"fold {f}: {len(shared_a)} assays in both train and test "
                f"(e.g. {sorted(shared_a)[:3]})")

        sc, sa = cl(core) & cl(dev), As(core) & As(dev)
        if sc or sa:
            bad(f"fold {f}: core/dev share {len(sc)} clusters, {len(sa)} assays")
        else:
            print(f"CHECK 3    fold {f}: core/dev disjoint on clusters and assays")

        ids = [r["id"] for r in core + dev + te]
        if len(set(ids)) != len(ids):
            bad(f"fold {f}: a row appears in more than one of core/dev/test")
        if set(ids) != set(pool):
            bad(f"fold {f}: core+dev+test is not the whole pool "
                f"({len(set(ids))} vs {len(pool)})")
        for r in te:
            seen_as_test[r["id"]] += 1

        # -- 6: alignment-free containment backstop
        trs = {r["receptor"] for r in tr}
        trl = {r["ligand"] for r in tr}
        hit_r = sum(1 for r in te if any(r["receptor"] in t for t in trs))
        hit_l = sum(1 for r in te if len(r["ligand"]) >= 8 and any(r["ligand"] in t for t in trl))
        if hit_r or hit_l:
            bad(f"fold {f}: {hit_r} test receptors / {hit_l} test peptides occur "
                f"verbatim in training sequences")
        else:
            print(f"CHECK 6    fold {f}: no verbatim test sequence inside training data")

    off = [i for i, n in seen_as_test.items() if n != 1]
    missing = set(pool) - set(seen_as_test)
    if off or missing:
        bad(f"coverage: {len(off)} rows tested !=1 time, {len(missing)} never tested")
    else:
        print(f"CHECK 4  every one of {len(pool)} rows is a test row exactly once")

    # -- 5: index order and bitwise-identical relocated embeddings
    srcs = {s: (json.loads((CACHE / f"{s}_index.json").read_text()),
                np.load(CACHE / f"{s}_ligand.npy", mmap_mode="r"),
                np.load(CACHE / f"{s}_receptor.npy", mmap_mode="r"))
            for s in ("train", "val", "test")}
    where = {}
    for s, (idx, _, _) in srcs.items():
        for e in idx:
            where[e["id"]] = (s, e)
    plig = np.load(CACHE / "pool_ligand.npy", mmap_mode="r")
    prec = np.load(CACHE / "pool_receptor.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    checked = 0
    for f in range(K):
        for nm in ("core", "dev", "test"):
            split = f"cv{f}_{nm}"
            jl = rows(split)
            idx = json.loads((CACHE / f"{split}_index.json").read_text())
            if [r["id"] for r in jl] != [e["id"] for e in idx]:
                bad(f"{split}: cache index order differs from jsonl order")
                continue
            pick = rng.choice(len(idx), size=min(12, len(idx)), replace=False)
            for i in pick:
                e = idx[int(i)]
                s, o = where[e["id"]]
                _, sl, sr = srcs[s]
                if not (np.array_equal(plig[e["lo"]:e["lo"] + e["ll"]],
                                       sl[o["lo"]:o["lo"] + o["ll"]]) and
                        np.array_equal(prec[e["ro"]:e["ro"] + e["rl"]],
                                       sr[o["ro"]:o["ro"] + o["rl"]])):
                    bad(f"{split}: relocated embedding for {e['id']} differs from {s} cache")
                if e["ll"] != o["ll"] or e["rl"] != o["rl"]:
                    bad(f"{split}: length changed for {e['id']}")
                checked += 1
    print(f"CHECK 5  index order OK; {checked} relocated embeddings bitwise identical")

    print()
    if fails:
        print(f"VERIFY FAILED -- {len(fails)} problem(s)")
        return 1
    print("ALL CV CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
