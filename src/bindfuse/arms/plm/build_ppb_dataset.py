#!/usr/bin/env python3
"""build_ppb_dataset.py -- ppb_affinity with our evaluation receptors removed.

Stage 1 of the clean rebuild. The Phase-1 head cannot be used as a starting
point, because 12.8 % of ppb_affinity's training rows carry a receptor >= 90 %
identical to one of OUR val/test receptors (`tools/ppb_overlap.py`). Fine-tuning
from that head launders those rows into every number downstream.

All three ppb splits are filtered, not just train:

  * train      -- obvious; those rows would be learned directly.
  * validation -- less obvious and easy to miss. Phase 1 early-stopped on ppb's
                  validation split, so leaked rows there chose WHICH checkpoint
                  we kept. That is model-selection leakage.
  * test       -- so the reported ppb benchmark number is not itself inflated by
                  our evaluation targets.

Matching is on receptor AND ligand chains. The roles are not consistent across
datasets -- our "receptor" is sometimes their "ligand" -- and matching only
receptor-to-receptor misses a large slice.

Labels: ppb ships KD in molar. ppiseq's own transform is pKd = |log10(KD+1e-10)|,
which is the scale our pAff already lives on, so it is applied here once and the
trainer stays label-agnostic. NOTE the eps floor caps pKd at 10; ppb has ~20 rows
below 1e-10 M that get compressed. Reproduced as-is rather than silently changed,
because Phase 1 trained on exactly this.

`assay_id` is set to the row id: ppb has no assay grouping, so every row is its
own group. That makes the within-assay metrics vacuous for this stage (correct --
there is nothing to rank within) and means training here must use random batches,
not assay batches.
"""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path

ISO = Path("/home/nilsbeham/ppiseq_iso_2026-08-05")
os.environ.setdefault("HF_HOME", str(ISO / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(ISO / "ppiseq_src"))

from datasets import load_dataset

HERE = Path(__file__).parent
EPS, BASE = 1e-10, 10


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--leak-file", default="data/ppb_leak_rows.json",
                    help="which drop list to apply; ppb_leak_rows_strict2.json is the "
                         "audited one (receptors AND peptides, all three of our splits, "
                         "plus the non-antibody grey band)")
    a = ap.parse_args()
    leak = json.loads((HERE / a.leak_file).read_text())
    print(f"applying {a.leak_file}", flush=True)
    tr, va, te = load_dataset("proteinea/ppb_affinity", "filtered",
                              split=["train", "validation", "test"],
                              trust_remote_code=True)
    out = HERE / "data"
    for name, ds, key in (("train", tr, "train"), ("val", va, "validation"),
                          ("test", te, "test")):
        drop = set(leak.get(key, []))
        recs, skipped = [], 0
        for i in range(len(ds)):
            if i in drop:
                continue
            kd = ds[i]["KD(M)"]
            try:
                kd = float(kd)
            except (TypeError, ValueError):
                skipped += 1
                continue
            if not (kd == kd) or kd < 0:
                skipped += 1
                continue
            lig, rec = str(ds[i]["Ligand Sequences"]), str(ds[i]["Receptor Sequences"])
            if not lig.strip() or not rec.strip():
                skipped += 1
                continue
            rid = f"ppb_{key}_{i}"
            recs.append(dict(id=rid, ligand=lig, receptor=rec,
                             affinity=abs(math.log(kd + EPS, BASE)),
                             assay_id=rid))
        p = out / f"ppb_{name}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in recs))
        L = [len(r["ligand"]) + len(r["receptor"]) for r in recs]
        print(f"ppb {name:5s}: {len(ds)} -> {len(recs)} rows "
              f"(dropped {len(drop)} for identity, {skipped} unusable)   "
              f"chars med {sorted(L)[len(L)//2]} max {max(L)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
