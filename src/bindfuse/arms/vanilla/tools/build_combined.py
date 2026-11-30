#!/usr/bin/env python3
"""
build_combined.py -- one dataset directory holding TRAIN (the delivered 3,312-row
Pose-A set) and VAL (the `split == val` rows of eval1 + eval2), so the trainer's
single-manifest + split-file mechanism can address both.

Why combine rather than point at two directories
------------------------------------------------
`trainingv3` splits train from val *within* one manifest using a flat file of val
ids. Two DatasetConfigs would work only if the second contributed zero training
records, which makes its sampling probability meaningless. Merging is simpler and
keeps one source of truth.

Disk
----
Everything except the rebuilt structures is SYMLINKED. Embeddings are ~100 MB a
row; copying 1,142 val rows would cost ~100 GB for no benefit. The train side is
symlinked wholesale.

Val rows
--------
The eval sets were folded structure-only, so boltz never wrote their
`pre_affinity_<id>.npz`. Those are rebuilt from the `_model_0.cif` beside them --
the same rebuild verified byte-exact against boltz's own output
(worst delta 7.6e-06 A, see tools/verify_rebuild.py).

Rows whose ligand alone exceeds --max-tokens are excluded: an empty crop is
skippable in training but fatal in validation.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .build_dataset import build_structure, ligand_mw, TIER_WEIGHT, DEFAULT_WEIGHT
from dataclasses import asdict

NONPOLYMER = 3


def link(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    dst.symlink_to(src.resolve())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data", required=True, type=Path)
    ap.add_argument("--train-manifest", default="manifest_ft256.json")
    ap.add_argument("--eval-runs", nargs="+", required=True,
                    help="pairs of <run_dir>:<csv> for the eval sets")
    ap.add_argument("--split", default="val", help="which split column value to take")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    C = args.out / "consolidated"
    for d in ("structures", "embeddings", "mols", "msa"):
        (C / d).mkdir(parents=True, exist_ok=True)

    # ---------- TRAIN side: symlink the delivered set ----------
    TD = args.train_data / "consolidated"
    train_recs = json.loads((TD / args.train_manifest).read_text())["records"]
    for r in train_recs:
        rid = r["id"]
        link(TD / "structures" / f"pre_affinity_{rid}.npz", C / "structures" / f"pre_affinity_{rid}.npz")
        link(TD / "embeddings" / f"embeddings_{rid}.npz", C / "embeddings" / f"embeddings_{rid}.npz")
        link(TD / "mols" / f"{rid}.pkl", C / "mols" / f"{rid}.pkl")
        for c in r["chains"]:
            mid = c.get("msa_id")
            if mid not in (-1, "", None):
                link(TD / "msa" / f"{mid}.npz", C / "msa" / f"{mid}.npz")
    print(f"train: {len(train_recs)} records symlinked from {args.train_data.name}")

    # ---------- VAL side: rebuild from the eval Pose-A runs ----------
    val_recs, skipped, oversized = [], [], 0
    for spec in args.eval_runs:
        run_s, csv_s = spec.rsplit(":", 1)
        run, csv = Path(run_s), Path(csv_s)
        df = pd.read_csv(csv)
        want = {r["dataset_row_id"]: r for _, r in df.iterrows()
                if str(r["split"]) == args.split}
        preds = {p.name: p for p in run.glob("boltz_results_*/predictions/*") if p.is_dir()}
        took = 0
        for rid, row in want.items():
            pdir = preds.get(rid)
            if pdir is None:
                skipped.append((rid, "not folded")); continue
            proc = pdir.parent.parent / "processed"
            try:
                if pd.isna(row["pAff"]):
                    raise ValueError("pAff null")
                mp = proc / "mols" / f"{rid}.pkl"
                with mp.open("rb") as f:
                    mols = pickle.load(f)  # noqa: S301
                lg = [k for k in mols if k.startswith("LIG")]
                if len(lg) != 1:
                    raise ValueError(f"{len(lg)} LIG entries")
                n_lig = mols[lg[0]].GetNumAtoms()
                if n_lig > args.max_tokens:
                    oversized += 1
                    continue
                rec = json.loads((proc / "records" / f"{rid}.json").read_text())
                st = build_structure(proc / "structures" / f"{rid}.npz",
                                    pdir / f"{rid}_model_0.cif")
                np.savez_compressed(C / "structures" / f"pre_affinity_{rid}.npz", **asdict(st))
                link(pdir / f"embeddings_{rid}.npz", C / "embeddings" / f"embeddings_{rid}.npz")
                link(mp, C / "mols" / f"{rid}.pkl")
                for c in rec["chains"]:
                    mid = c.get("msa_id")
                    if mid not in (-1, "", None):
                        link(proc / "msa" / f"{mid}.npz", C / "msa" / f"{mid}.npz")
                lig = [c for c in rec["chains"] if c["mol_type"] == NONPOLYMER]
                if len(lig) != 1:
                    raise ValueError(f"{len(lig)} ligand chains")
                mw = ligand_mw(mp)
                assay = row["assay_id"]
                rec["affinity"] = {
                    "chain_id": int(lig[0]["chain_id"]),
                    "mw": mw,
                    "value": float(6.0 - row["pAff"]),
                    # None, not True: featurizerv2 masks the binary focal loss off
                    # when is_binder is None. True would enable it on an
                    # all-positive label set.
                    "is_binder": None,
                    "assay_id": None if pd.isna(assay) else str(assay),
                    "measurement_type": str(row["measurement_type"]),
                    "confidence": TIER_WEIGHT.get(str(row["confidence"]), DEFAULT_WEIGHT),
                }
                val_recs.append(rec); took += 1
            except Exception as exc:  # noqa: BLE001
                skipped.append((rid, f"{type(exc).__name__}: {exc}"))
        print(f"val: {took}/{len(want)} taken from {run.name} (split={args.split})")

    ids = {r["id"] for r in train_recs}
    dupes = [r["id"] for r in val_recs if r["id"] in ids]
    if dupes:
        print(f"!! {len(dupes)} val ids also appear in train -- LEAKAGE: {dupes[:5]}")
        return 1

    (C / "manifest.json").write_text(json.dumps({"records": train_recs + val_recs}, indent=1))
    (C / "val_split.txt").write_text("".join(f"{r['id']}\n" for r in sorted(val_recs, key=lambda x: x["id"])))
    print(f"\nmanifest: {len(train_recs)} train + {len(val_recs)} val = {len(train_recs)+len(val_recs)}")
    print(f"excluded {oversized} val row(s) with a ligand > {args.max_tokens} tokens")
    if skipped:
        from collections import Counter
        print(f"skipped {len(skipped)}: {Counter(s.split(':')[0] for _, s in skipped).most_common()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
