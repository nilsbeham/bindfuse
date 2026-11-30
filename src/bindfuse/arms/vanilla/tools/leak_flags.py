#!/usr/bin/env python3
"""
Per-row leakage flags for the held-out splits, measured from MSA query sequences.

  receptor_in_train   exact receptor (MD5 of query sequence) also occurs in train
  assay_in_train      assay_id also occurs in train
  near_train          max 5-mer containment of this receptor in ANY train receptor
                      (1.0 = every 5-mer present in some train receptor)

Writes results/run2/{test,val}_v2_leakage_flags.csv
"""
import json, hashlib, os
from pathlib import Path
import numpy as np, pandas as pd

R = Path(__file__).resolve().parents[1]
C = R / "data/vanilla/consolidated"

man = json.loads((C / "manifest.json").read_text())["records"]
val_old = set((C / "val_split.txt").read_text().split())
train_ids = [r["id"] for r in man if r["id"] not in val_old]

amap = {}
for mf in ("manifest.json", "manifest_test.json"):
    for r in json.loads((C / mf).read_text())["records"]:
        amap[r["id"]] = (r.get("affinity") or {}).get("assay_id")


def seq_bytes(sid):
    z = np.load(C / "msa" / f"{sid}_0.npz", allow_pickle=True)
    s = z["sequences"][0]
    return z["residues"]["res_type"][s["res_start"]:s["res_end"]].astype(np.uint8).tobytes()


def rec_of(ids):
    out = {}
    for i in ids:
        try:
            b = seq_bytes(i)
            out[i] = (hashlib.md5(b).hexdigest()[:12], b)
        except Exception:
            out[i] = (None, None)
    return out


def kmers(b, k=5):
    return set(b[i:i + k] for i in range(len(b) - k + 1))


TR = rec_of(train_ids)
tr_rec = {h: b for h, b in TR.values() if h}
tr_assay = set(amap.get(i) for i in train_ids)
TRK = {h: kmers(b) for h, b in tr_rec.items()}
print(f"train: {len(train_ids)} rows, {len(tr_rec)} receptors, {len(tr_assay)} assays")

for split, f in (("test", "test_split_v2.txt"), ("val", "val_split_v2.txt")):
    ids = sorted(set((C / f).read_text().split()))
    RC = rec_of(ids)
    near = {}
    for h, b in set((v[0], v[1]) for v in RC.values() if v[0]):
        ks = kmers(b)
        near[h] = max((len(ks & v) / len(ks)) for v in TRK.values()) if ks else np.nan
    d = pd.DataFrame({
        "sample_id": ids,
        "receptor": [RC[i][0] for i in ids],
        "receptor_in_train": [RC[i][0] in tr_rec for i in ids],
        "assay": [amap.get(i) for i in ids],
        "assay_in_train": [amap.get(i) in tr_assay for i in ids],
        "near_train": [near.get(RC[i][0], np.nan) for i in ids],
    })
    out = R / "results/run2" / f"{split}_v2_leakage_flags.csv"
    d.to_csv(out, index=False)
    print(f"{split}: n={len(d)}  receptor_in_train={d.receptor_in_train.sum()}  "
          f"assay_in_train={d.assay_in_train.sum()}  "
          f"near_train max={d.near_train.max():.3f} median={d.near_train.median():.3f}  "
          f">0.5: {(d.near_train > 0.5).sum()}  >0.4: {(d.near_train > 0.4).sum()}")
    print(f"  -> {out}")
