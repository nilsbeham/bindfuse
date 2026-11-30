#!/usr/bin/env python3
"""apply_greyband_rule.py -- rule R4: drop the NON-ANTIBODY grey band.

The identity filter is a cliff at 0.90 and 2983 pairs sit just under it, the top
one at 0.8995. Lowering the global threshold to 0.80 is the wrong fix: 90.6% of
that band is immunoglobulin framework on BOTH sides, and two different
antibodies share 85-95% framework while differing only in the CDRs that actually
bind. Flat 0.80 would delete 776 ppb train rows to catch a few hundred, most of
them not leaks at all.

R4 is the targeted version: drop a surviving ppb row if one of its chains sits at
0.80 <= identity < 0.90 against one of OUR sequences AND the pair is NOT
antibody-framework on both sides. ~209 train rows, versus 776 for flat 0.80.

    !! The antibody test is a crude motif regex. !!

It is deliberately used only to KEEP data, never to delete it -- a false negative
here means we drop a row we could have kept, which is the safe direction. Note
that a large share of what R4 removes is TCR V-domain and MHC allele pairs, which
are the same conserved-family situation as antibodies; the regex does not know
about them, so R4 is more conservative than its own rationale requires. That is
intentional and was the instruction.

OUR train/val/test are NOT touched by any of this. Only ppb rows are dropped.
"""
from __future__ import annotations

import json
import os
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
K, LO, HI, MIN_MATCH = 5, 0.80, 0.90, 10
# identical to the regex that produced the 209-row figure -- do not "improve" it
# without recomputing that number, or the two stop describing the same thing.
AB = re.compile(r"WG[QKR]GT|FG[QGSE]GT|YYC|WYQQK|EVQL|QVQL|DIQM|DIVM|EIVL|QIVL")


def chains(s):
    return [c.strip() for c in str(s).split(",") if c.strip()]


def main() -> int:
    ours = {"receptor": {}, "peptide": {}}
    for sp in ("train", "val", "test"):
        for line in (HERE / f"data/{sp}.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                ours["receptor"].setdefault(r["receptor"], set()).add(sp)
                ours["peptide"].setdefault(r["ligand"], set()).add(sp)

    tr, va, te = load_dataset("proteinea/ppb_affinity", "filtered",
                              split=["train", "validation", "test"],
                              trust_remote_code=True)
    rows = {n: [chains(d[i]["Receptor Sequences"]) + chains(d[i]["Ligand Sequences"])
                for i in range(len(d))]
            for n, d in (("train", tr), ("validation", va), ("test", te))}
    base = {k: set(v) for k, v in
            json.loads((HERE / "data/ppb_leak_rows_strict.json").read_text()).items()}
    kept = {n: [i for i in range(len(cs)) if i not in base.get(n, set())]
            for n, cs in rows.items()}
    kc = sorted({c for n in rows for i in kept[n] for c in rows[n][i]})
    rows_of = defaultdict(set)
    for n in rows:
        for i in kept[n]:
            for c in rows[n][i]:
                rows_of[c].add((n, i))

    inv = defaultdict(set)
    for j, c in enumerate(kc):
        for i in range(len(c) - K + 1):
            inv[c[i:i + K]].add(j)
    kmc = [len({c[i:i + K] for i in range(len(c) - K + 1)}) for c in kc]
    al = Align.PairwiseAligner()
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score, al.extend_gap_score, al.mode = -11, -1, "local"

    grey, nonab = 0, []
    for kind in ("receptor", "peptide"):
        for n, q in enumerate(sorted(ours[kind])):
            kq = {q[i:i + K] for i in range(len(q) - K + 1)}
            if not kq:
                continue
            cnt = defaultdict(int)
            for km in kq:
                for j in inv.get(km, ()):
                    cnt[j] += 1
            for j, sh in cnt.items():
                if sh / min(len(kq), kmc[j]) < 0.10:
                    continue
                a = al.align(q, kc[j])[0]
                m = sum(1 for x, y in zip(a[0], a[1]) if x == y and x != "-")
                idn = m / min(len(q), len(kc[j]))
                if kind == "peptide" and m < MIN_MATCH:
                    continue
                if not (LO <= idn < HI):
                    continue
                grey += 1
                if not (AB.search(q) and AB.search(kc[j])):
                    nonab.append((kind, q, kc[j], idn))
            if (n + 1) % 500 == 0:
                print(f"  {kind} {n+1}/{len(ours[kind])}", flush=True)

    extra = set()
    for kind, q, c, idn in nonab:
        extra |= rows_of[c]
    print(f"\ngrey-band pairs among survivors : {grey}")
    print(f"  non-antibody (R4 targets)      : {len(nonab)}")
    print(f"  surviving ppb rows they touch  : {len(extra)}")

    out = {k: sorted(set(base.get(k, set())) | {i for n, i in extra if n == k})
           for k in ("train", "validation", "test")}
    tot = {"train": len(tr), "validation": len(va), "test": len(te)}
    print(f"\n{'split':<12s} {'before':>8s} {'R4 adds':>8s} {'dropped':>8s} {'kept':>8s}")
    for k in ("train", "validation", "test"):
        add = len(out[k]) - len(base.get(k, set()))
        print(f"{k:<12s} {len(base.get(k, set())):>8d} {add:>8d} {len(out[k]):>8d} "
              f"{tot[k]-len(out[k]):>8d}")
    (HERE / "data/ppb_leak_rows_strict2.json").write_text(json.dumps(out))
    (HERE / "data/ppb_greyband_r4_dropped.json").write_text(json.dumps(
        [dict(kind=k, ours=q[:60], ppb=c[:60], identity=round(i, 4)) for k, q, c, i in nonab],
        indent=1))
    print("\nwrote data/ppb_leak_rows_strict2.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
