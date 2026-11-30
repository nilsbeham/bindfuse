#!/usr/bin/env python3
"""ppb_overlap_strict.py -- remove every ppb_affinity row that leaks into ANY of
our splits: train, val or test, by receptor OR by peptide.

Supersedes tools/ppb_overlap.py, which had two limits:

  * it queried only our RECEPTORS -- our peptides were never searched for, so a
    ppb chain near-identical to one of our peptides was kept;
  * it queried only val/test, leaving train uncontrolled.

Both are fixed here. What is NOT changed: the search space is still both sides of
every ppb pair (`Receptor Sequences` + `Ligand Sequences`) across all three ppb
splits, because the receptor/ligand roles are not consistent between datasets
and because ppb's own val chose the Phase-1 checkpoint and its test is the
quoted benchmark.

THE SHORT-PEPTIDE PROBLEM, which is the whole design.

Our peptides run from 2 to 49 residues (median 14): 255 are under 8 aa, 473 under
10. "90% identity" on a tripeptide matches nearly every protein in the database,
so an unguarded identity rule would delete all of ppb_affinity and report itself
a success. A floor on the number of identical residues is therefore mandatory,
and it has a consequence that must be stated rather than hidden: **peptides
shorter than the floor cannot be flagged by rule R2 at all.** That is defensible
on its own terms -- a 3-mer shared with some ppb protein carries no information
about our peptide-receptor affinity, so there is nothing for the model to have
memorised -- but it is an exemption, and rule R3 exists to cover the case where
it would actually matter.

THREE RULES, reported separately so the cost of each is visible:

  R1  a ppb chain is >=IDENT identical to one of OUR RECEPTORS
  R2  a ppb chain is >=IDENT identical to one of OUR PEPTIDES, with at least
      MIN_MATCH identical residues
  R3  a single ppb row carries a chain matching our receptor AND a chain
      matching our peptide FROM THE SAME ROW OF OURS -- the pair is reproduced.
      No length floor here: a short peptide next to its own receptor IS the
      thing we are protecting against, and the pair constraint makes a chance
      match vanishingly unlikely.

Alignment is LOCAL (Smith-Waterman), not global. The case that matters most is a
15-mer epitope sitting inside a 300-residue ppb protein, and a global alignment
pays ~285 gap penalties to find it. Identity is matches / len(shorter), the
mmseqs/cd-hit convention, so full containment of a short peptide scores 1.0.

Writes a threshold sweep, the per-hit table, and the drop list for the chosen
setting. It does NOT rebuild any dataset -- that is build_ppb_dataset.py's job.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ISO = Path("/home/nilsbeham/ppiseq_iso_2026-08-05")
os.environ.setdefault("HF_HOME", str(ISO / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(ISO / "ppiseq_src"))

import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices
from datasets import load_dataset

HERE = Path(__file__).parent.parent
K = 5             # k-mer size for the containment prefilter
PREFILTER = 0.30  # min shared-kmer fraction to bother aligning; recall audited separately


def chains(s):
    return [c.strip() for c in str(s).split(",") if c.strip()]


def load_ours():
    """Every distinct sequence we hold, tagged with which of our splits it is in
    and, for the pair rule, which of our rows it came from."""
    rec, pep, pairs = {}, {}, []
    for sp in ("train", "val", "test"):
        for line in (HERE / f"data/{sp}.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rec.setdefault(r["receptor"], set()).add(sp)
            pep.setdefault(r["ligand"], set()).add(sp)
            pairs.append((r["receptor"], r["ligand"], sp, r["id"]))
    return rec, pep, pairs


def build_index(uniq):
    inv = defaultdict(set)
    for j, c in enumerate(uniq):
        for i in range(len(c) - K + 1):
            inv[c[i:i + K]].add(j)
    kmc = [len({c[i:i + K] for i in range(len(c) - K + 1)}) for c in uniq]
    return inv, kmc


def search(queries, uniq, inv, kmc, aligner, prefilter, label):
    """Return {query_index: {(uniq_index, identity, n_identical)}} for every pair
    that survives the prefilter, WITHOUT applying a threshold -- thresholds are
    swept afterwards so one alignment pass serves every setting."""
    hits = defaultdict(list)
    for n, q in enumerate(queries):
        kq = {q[i:i + K] for i in range(len(q) - K + 1)}
        if not kq:
            continue  # shorter than K; only reachable by the pair rule
        cnt = defaultdict(int)
        for km in kq:
            for j in inv.get(km, ()):
                cnt[j] += 1
        for j, shared in cnt.items():
            if shared / min(len(kq), kmc[j]) < prefilter:
                continue
            s = uniq[j]
            aln = aligner.align(q, s)[0]
            m = sum(1 for x, y in zip(aln[0], aln[1]) if x == y and x != "-")
            hits[n].append((j, m / min(len(q), len(s)), m))
        if (n + 1) % 250 == 0:
            print(f"  {label} {n+1}/{len(queries)}  "
                  f"{sum(len(v) for v in hits.values())} candidate pairs", flush=True)
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ident", type=float, default=0.90)
    ap.add_argument("--min-match", type=int, default=10,
                    help="minimum identical residues for the PEPTIDE rule (R2)")
    ap.add_argument("--prefilter", type=float, default=PREFILTER)
    ap.add_argument("--out", type=Path, default=HERE / "data")
    ap.add_argument("--tag", default="strict")
    a = ap.parse_args()

    rec, pep, pairs = load_ours()
    print(f"ours: {len(rec)} distinct receptors, {len(pep)} distinct peptides, "
          f"{len(pairs)} rows", flush=True)
    short = sum(1 for p in pep if len(p) < a.min_match)
    print(f"  {short} of {len(pep)} peptides are shorter than --min-match "
          f"{a.min_match}: EXEMPT from R2 by construction, covered only by R3",
          flush=True)

    tr, va, te = load_dataset("proteinea/ppb_affinity", "filtered",
                              split=["train", "validation", "test"],
                              trust_remote_code=True)
    ppb_rows = []
    for name, ds in (("train", tr), ("validation", va), ("test", te)):
        for i in range(len(ds)):
            ppb_rows.append((name, i,
                             chains(ds[i]["Receptor Sequences"]) + chains(ds[i]["Ligand Sequences"])))
    uniq = sorted({c for _, _, cs in ppb_rows for c in cs if len(c) >= K})
    print(f"ppb: {len(ppb_rows)} rows, {len(uniq)} distinct chains", flush=True)

    inv, kmc = build_index(uniq)
    aligner = Align.PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score, aligner.extend_gap_score = -11, -1
    aligner.mode = "local"

    recs, peps = sorted(rec), sorted(pep)
    print("aligning receptors...", flush=True)
    rhits = search(recs, uniq, inv, kmc, aligner, a.prefilter, "recept")
    print("aligning peptides...", flush=True)
    phits = search(peps, uniq, inv, kmc, aligner, a.prefilter, "peptid")

    # ---- threshold sweep, from the single alignment pass above
    print(f"\n{'ident':>6s} {'minmatch':>9s} {'R1 chains':>10s} {'R2 chains':>10s} "
          f"{'rows dropped (train/val/test of ppb)':>40s}")
    sweep = []
    for ident in (1.00, 0.95, 0.90, 0.80, 0.70):
        for mm in (6, 8, 10, 12, 15):
            r1 = {j for v in rhits.values() for j, idn, m in v if idn >= ident}
            r2 = {j for v in phits.values() for j, idn, m in v if idn >= ident and m >= mm}
            flagged = r1 | r2
            fseq = {uniq[j] for j in flagged}
            drop = defaultdict(int)
            for name, i, cs in ppb_rows:
                if any(c in fseq for c in cs):
                    drop[name] += 1
            sweep.append(dict(ident=ident, min_match=mm, r1_chains=len(r1),
                              r2_chains=len(r2), **{f"drop_{k}": v for k, v in drop.items()}))
            if mm in (8, 10) or ident == a.ident:
                print(f"{ident:6.2f} {mm:9d} {len(r1):10d} {len(r2):10d} "
                      f"{drop['train']:>12d} /{drop['validation']:>6d} /{drop['test']:>6d}")
    pd.DataFrame(sweep).to_csv(a.out / f"ppb_overlap_sweep_{a.tag}.csv", index=False)

    # ---- chosen setting, plus the pair rule
    r1 = {j for v in rhits.values() for j, idn, m in v if idn >= a.ident}
    r2 = {j for v in phits.values() for j, idn, m in v if idn >= a.ident and m >= a.min_match}
    r1_by_seq = defaultdict(set)   # our receptor -> ppb chain indices
    for n, v in rhits.items():
        for j, idn, m in v:
            if idn >= a.ident:
                r1_by_seq[recs[n]].add(j)
    chain_of = {c: j for j, c in enumerate(uniq)}
    # R3 uses NO length floor and NO min-match: the pair constraint is the guard.
    #
    # Peptides shorter than K never enter the k-mer index at all, so alignment
    # hits alone would make the shortest peptides -- exactly the ones R2 already
    # exempts -- invisible here too. An exact substring scan closes that: it is
    # cheap, needs no prefilter, and is exact rather than heuristic.
    p_any = defaultdict(set)
    for n, v in phits.items():
        for j_, idn, m in v:
            if idn >= a.ident:
                p_any[peps[n]].add(j_)
    n_sub = 0
    for pseq in peps:
        for j_, c in enumerate(uniq):
            if pseq in c:
                if j_ not in p_any[pseq]:
                    n_sub += 1
                p_any[pseq].add(j_)
    print(f"  exact substring scan added {n_sub} peptide-chain containments the "
          f"aligner had not already flagged", flush=True)

    # Invert once: chain index -> ppb rows carrying it. The naive form of this
    # loop is 2805 of our pairs x 8207 ppb rows and does not finish.
    rows_of_chain = defaultdict(set)
    for k_, (name, i_, cs) in enumerate(ppb_rows):
        for c in cs:
            if c in chain_of:
                rows_of_chain[chain_of[c]].add(k_)

    r3_rows, r3_pairs = set(), []
    for rseq, pseq, sp, rid in pairs:
        rj, pj = r1_by_seq.get(rseq), p_any.get(pseq)
        if not rj or not pj:
            continue
        rows_r = set().union(*(rows_of_chain[x] for x in rj)) if rj else set()
        rows_p = set().union(*(rows_of_chain[x] for x in pj)) if pj else set()
        for k_ in rows_r & rows_p:
            name, i_, _ = ppb_rows[k_]
            r3_rows.add((name, i_))
            r3_pairs.append(dict(our_id=rid, our_split=sp, ppb_split=name, ppb_row=i_,
                                 our_pep=pseq, our_pep_len=len(pseq)))

    fseq = {uniq[j] for j in (r1 | r2)}
    drop = defaultdict(list)
    for name, i, cs in ppb_rows:
        if any(c in fseq for c in cs) or (name, i) in r3_rows:
            drop[name].append(i)
    tot = {"train": len(tr), "validation": len(va), "test": len(te)}
    print(f"\nCHOSEN: identity >= {a.ident:.2f}, R2 min identical residues >= {a.min_match}")
    print(f"  R1 receptor-matched ppb chains : {len(r1)}")
    print(f"  R2 peptide-matched ppb chains  : {len(r2)}  ({len(r1 & r2)} also matched R1)")
    print(f"  R3 whole-pair reproductions    : {len(r3_rows)} ppb rows")
    for k in ("train", "validation", "test"):
        print(f"  ppb {k:11s}: drop {len(drop[k]):5d} of {tot[k]:5d} rows "
              f"({len(drop[k])/tot[k]:6.1%})  -> {tot[k]-len(drop[k])} kept")
    (a.out / f"ppb_leak_rows_{a.tag}.json").write_text(
        json.dumps({k: sorted(v) for k, v in drop.items()}))
    (a.out / f"ppb_overlap_r3_pairs_{a.tag}.json").write_text(json.dumps(r3_pairs, indent=1))

    # per-hit table, for the audit passes
    rows = []
    for n, v in rhits.items():
        for j, idn, m in v:
            if idn >= a.ident:
                rows.append(dict(kind="receptor", ours=recs[n], our_len=len(recs[n]),
                                 ppb_chain_idx=j, ppb_len=len(uniq[j]),
                                 identity=idn, n_identical=m,
                                 our_splits=",".join(sorted(rec[recs[n]]))))
    for n, v in phits.items():
        for j, idn, m in v:
            if idn >= a.ident and m >= a.min_match:
                rows.append(dict(kind="peptide", ours=peps[n], our_len=len(peps[n]),
                                 ppb_chain_idx=j, ppb_len=len(uniq[j]),
                                 identity=idn, n_identical=m,
                                 our_splits=",".join(sorted(pep[peps[n]]))))
    pd.DataFrame(rows).to_csv(a.out / f"ppb_overlap_hits_{a.tag}.csv", index=False)
    print(f"\nwrote ppb_leak_rows_{a.tag}.json, ppb_overlap_hits_{a.tag}.csv, "
          f"ppb_overlap_sweep_{a.tag}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
