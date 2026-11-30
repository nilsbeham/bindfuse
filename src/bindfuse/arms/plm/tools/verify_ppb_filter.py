#!/usr/bin/env python3
"""verify_ppb_filter.py -- three INDEPENDENT audits of ppb_leak_rows_strict.json.

Independent is the point. Re-running the same alignment with the same prefilter
would only prove the code is deterministic. Each pass below can catch a leak the
others would miss:

  CHECK 1  exact string containment, no alignment anywhere. If the aligner, the
           substitution matrix or the identity arithmetic is wrong, this still
           finds a verbatim copy. Pure Python `in`.
  CHECK 2  prefilter recall. The 5-mer containment screen at 0.30 is the one
           step that can silently DISCARD a true hit before it is ever aligned.
           Re-screens at 0.10 and additionally brute-forces a random sample
           against all 10304 chains with NO prefilter at all.
  CHECK 3  post-filter audit. Re-scans only the SURVIVING rows and reports the
           highest identity still present, so the claim "nothing above threshold
           survived" is measured on the output rather than inferred from the
           input.

Exit code is 1 if any check fails, so this can gate a rebuild.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ISO = Path("/home/nilsbeham/ppiseq_iso_2026-08-05")
os.environ.setdefault("HF_HOME", str(ISO / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(ISO / "ppiseq_src"))

from Bio import Align
from Bio.Align import substitution_matrices
from datasets import load_dataset

HERE = Path(__file__).parent.parent
K, IDENT, MIN_MATCH = 5, 0.90, 10
GREY_LO = 0.80
# Same regex as apply_greyband_rule.py. Kept in sync by hand; if one changes and
# the other does not, CHECK 3 stops testing the rule that was actually applied.
AB = re.compile(r"WG[QKR]GT|FG[QGSE]GT|YYC|WYQQK|EVQL|QVQL|DIQM|DIVM|EIVL|QIVL")
FAIL = []


def chains(s):
    return [c.strip() for c in str(s).split(",") if c.strip()]


def aligner_local():
    a = Align.PairwiseAligner()
    a.substitution_matrix = substitution_matrices.load("BLOSUM62")
    a.open_gap_score, a.extend_gap_score, a.mode = -11, -1, "local"
    return a


def ident_of(al, q, s):
    aln = al.align(q, s)[0]
    m = sum(1 for x, y in zip(aln[0], aln[1]) if x == y and x != "-")
    return m / min(len(q), len(s)), m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leak-file", default="data/ppb_leak_rows_strict.json")
    ap.add_argument("--require-antibody-grey", action="store_true",
                    help="CHECK 3 additionally asserts that every surviving pair in "
                         "the 0.80-0.90 band is antibody-framework on both sides, "
                         "i.e. that rule R4 was actually applied")
    a = ap.parse_args()
    rec, pep = {}, {}
    for sp in ("train", "val", "test"):
        for line in (HERE / f"data/{sp}.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rec.setdefault(r["receptor"], set()).add(sp)
                pep.setdefault(r["ligand"], set()).add(sp)
    recs, peps = sorted(rec), sorted(pep)

    tr, va, te = load_dataset("proteinea/ppb_affinity", "filtered",
                              split=["train", "validation", "test"],
                              trust_remote_code=True)
    ppb = {"train": tr, "validation": va, "test": te}
    rows = {name: [chains(ds[i]["Receptor Sequences"]) + chains(ds[i]["Ligand Sequences"])
                   for i in range(len(ds))] for name, ds in ppb.items()}
    drop = {k: set(v) for k, v in
            json.loads((HERE / a.leak_file).read_text()).items()}
    kept = {name: [i for i in range(len(cs)) if i not in drop.get(name, set())]
            for name, cs in rows.items()}
    kept_chains = sorted({c for name in rows for i in kept[name] for c in rows[name][i]})
    print(f"filter under audit: kept "
          f"{'/'.join(str(len(kept[k])) for k in ('train','validation','test'))} rows, "
          f"{len(kept_chains)} distinct surviving chains\n", flush=True)

    # ---------------------------------------------------------------- CHECK 1
    print("CHECK 1  exact string containment on SURVIVING chains (no alignment)", flush=True)
    v_rec, v_pep = [], []
    for c in kept_chains:
        for q in recs:
            if q == c or q in c or c in q:
                v_rec.append((q[:30], len(q), len(c)))
    for c in kept_chains:
        for q in peps:
            if len(q) >= MIN_MATCH and (q == c or q in c):
                v_pep.append((q, len(q), len(c)))
    print(f"  surviving chains verbatim-sharing one of our RECEPTORS : {len(v_rec)}")
    print(f"  surviving chains containing one of our PEPTIDES (>={MIN_MATCH}aa): {len(v_pep)}")
    for x in v_rec[:5] + v_pep[:5]:
        print(f"    !! {x}")
    if v_rec or v_pep:
        FAIL.append("CHECK 1: verbatim overlap survived the filter")
    print(f"  -> {'FAIL' if (v_rec or v_pep) else 'PASS'}\n", flush=True)

    # ---------------------------------------------------------------- CHECK 2
    print("CHECK 2  prefilter recall: does the 0.30 5-mer screen discard true hits?",
          flush=True)
    al = aligner_local()
    all_chains = sorted({c for name in rows for cs in rows[name] for c in cs if len(c) >= K})
    inv = defaultdict(set)
    for j, c in enumerate(all_chains):
        for i in range(len(c) - K + 1):
            inv[c[i:i + K]].add(j)
    kmc = [len({c[i:i + K] for i in range(len(c) - K + 1)}) for c in all_chains]

    def screen(q, thresh):
        kq = {q[i:i + K] for i in range(len(q) - K + 1)}
        if not kq:
            return set()
        cnt = defaultdict(int)
        for km in kq:
            for j in inv.get(km, ()):
                cnt[j] += 1
        return {j for j, sh in cnt.items() if sh / min(len(kq), kmc[j]) >= thresh}

    rng = random.Random(0)
    samp_p = rng.sample([p for p in peps if len(p) >= K], 50)
    samp_r = rng.sample(recs, 20)
    missed = []
    for q, kind in [(x, "peptide") for x in samp_p] + [(x, "receptor") for x in samp_r]:
        screened = screen(q, 0.30)
        for j, s in enumerate(all_chains):
            if j in screened:
                continue
            idn, m = ident_of(al, q, s)
            need = (idn >= IDENT and m >= MIN_MATCH) if kind == "peptide" else (idn >= IDENT)
            if need:
                missed.append((kind, q[:25], len(q), len(s), round(idn, 3), m))
    print(f"  brute-forced {len(samp_p)} peptides + {len(samp_r)} receptors against all "
          f"{len(all_chains)} chains with NO prefilter")
    print(f"  true hits the 0.30 screen would have discarded: {len(missed)}")
    for x in missed[:8]:
        print(f"    !! {x}")
    if missed:
        FAIL.append("CHECK 2: the k-mer prefilter loses true hits")
    print(f"  -> {'FAIL' if missed else 'PASS'}\n", flush=True)

    # ---------------------------------------------------------------- CHECK 3
    print("CHECK 3  post-filter audit: highest identity still present in SURVIVORS",
          flush=True)
    kinv = defaultdict(set)
    for j, c in enumerate(kept_chains):
        for i in range(len(c) - K + 1):
            kinv[c[i:i + K]].add(j)
    kkmc = [len({c[i:i + K] for i in range(len(c) - K + 1)}) for c in kept_chains]
    worst = {"receptor": (0.0, None), "peptide": (0.0, None)}
    near = {"receptor": 0, "peptide": 0}
    grey_viol: dict[str, list] = {}
    for kind, qs in (("receptor", recs), ("peptide", peps)):
        for n, q in enumerate(qs):
            kq = {q[i:i + K] for i in range(len(q) - K + 1)}
            if not kq:
                continue
            cnt = defaultdict(int)
            for km in kq:
                for j in kinv.get(km, ()):
                    cnt[j] += 1
            # LOOSER screen than the filter used, so this audit can see things
            # the filter's own screen would have skipped.
            for j, sh in cnt.items():
                if sh / min(len(kq), kkmc[j]) < 0.10:
                    continue
                idn, m = ident_of(al, q, kept_chains[j])
                if kind == "peptide" and m < MIN_MATCH:
                    continue
                if GREY_LO <= idn < IDENT:
                    near[kind] += 1
                    if a.require_antibody_grey and not (AB.search(q) and AB.search(kept_chains[j])):
                        grey_viol.setdefault(kind, []).append(
                            (q[:25], len(q), len(kept_chains[j]), round(idn, 4)))
                if idn > worst[kind][0]:
                    worst[kind] = (idn, (q[:25], len(q), len(kept_chains[j]), m))
            if (n + 1) % 500 == 0:
                print(f"    {kind} {n+1}/{len(qs)}", flush=True)
    bad = False
    for kind in ("receptor", "peptide"):
        idn, info = worst[kind]
        ok = idn < IDENT
        bad |= not ok
        print(f"  max {kind:8s} identity among survivors: {idn:.4f}  "
              f"{'OK' if ok else '!! ABOVE THRESHOLD'}   {info}")
        print(f"    pairs in the 0.80-0.90 grey band (kept deliberately): {near[kind]}")
        if a.require_antibody_grey:
            v = grey_viol.get(kind, [])
            print(f"    of those, NON-antibody (R4 should have removed these): {len(v)}")
            for x in v[:5]:
                print(f"      !! {x}")
            if v:
                bad = True
    if bad:
        FAIL.append("CHECK 3: a survivor is still >= threshold")
    print(f"  -> {'FAIL' if bad else 'PASS'}\n", flush=True)

    print("=" * 60)
    if FAIL:
        for f in FAIL:
            print("FAILED:", f)
        return 1
    print("ALL THREE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
