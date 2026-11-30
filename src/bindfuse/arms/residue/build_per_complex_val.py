#!/usr/bin/env python3
"""build_per_complex_val.py -- per-row VALIDATION table for the residue arm.

Same column layout as results/per_complex_test.csv, so the two halves can be
read by the same code. One row per v2 validation complex (997), joining the
four scored models to the manifest metadata and the two chain sequences.

  --half val    997 rows, manifest_v2.json      (default)
  --half test   683 rows, manifest_test_v2.json (regenerates the existing file;
                used to prove this script reproduces it byte-for-byte)

The only column whose MEANING flips between halves is the cluster-overlap flag:
on the test half it marks rows sharing a >=90% receptor cluster with validation,
on the val half rows sharing one with test. It is named for what it points at.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent
C = R / "data/residue/consolidated"

AA3to1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "SEC": "U", "PYL": "O",
}

HALVES = {
    "val": dict(
        manifest="manifest_v2.json",
        split="val_split_v2.txt",
        flag=("test_cluster_shared", "valtest_shared_cluster_val_rows.txt"),
        preds={
            "stock": "results/preds_baseline_stock.csv",
            "shrinkinit": "results/preds_baseline_shrinkinit.csv",
            "epoch13": "ckpt_residue/boltz2-affinity-residue/res20260824_153242"
                       "/validation_predictions/val_predictions_epoch_12.csv",
            "epoch50": "ckpt_residue/boltz2-affinity-residue/res20260824_153242"
                       "/validation_predictions/val_predictions_epoch_49.csv",
        },
    ),
    "test": dict(
        manifest="manifest_test_v2.json",
        split="test_split_v2.txt",
        flag=("val_cluster_shared", "valtest_shared_cluster_test_rows.txt"),
        preds={
            "stock": "results/preds_test_stock.csv",
            "shrinkinit": "results/preds_test_shrinkinit.csv",
            "epoch13": "results/preds_test_epoch13.csv",
            "epoch50": "results/preds_test_epoch50.csv",
        },
    ),
}

MODELS = ["stock", "shrinkinit", "epoch13", "epoch50"]


def sequences(sample_id: str) -> tuple[str, str]:
    """(receptor, binder) one-letter sequences, in chain order. X = non-standard."""
    z = np.load(C / "structures" / f"pre_affinity_{sample_id}.npz", allow_pickle=True)
    residues, chains = z["residues"], z["chains"]
    out = []
    for ch in chains:
        lo = int(ch["res_idx"])
        names = residues["name"][lo:lo + int(ch["res_num"])]
        out.append("".join(AA3to1.get(str(n), "X") for n in names))
    return out[0], out[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--half", choices=HALVES, default="val")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    H = HALVES[a.half]

    ids = sorted((C / H["split"]).read_text().split())
    flag_col, flag_file = H["flag"]
    flagged = set((C / flag_file).read_text().split())

    meta = {r["id"]: r for r in
            json.loads((C / H["manifest"]).read_text())["records"]}

    preds, target = {}, {}
    for m, rel in H["preds"].items():
        preds[m] = {}
        for row in csv.DictReader(open(R / rel)):
            preds[m][row["sample_id"]] = float(row["affinity_pred"])
            t = float(row["affinity_target"])
            if row["sample_id"] in target:
                assert abs(target[row["sample_id"]] - t) < 1e-4, row["sample_id"]
            target[row["sample_id"]] = t

    missing = [i for i in ids if any(i not in preds[m] for m in MODELS)]
    assert not missing, f"{len(missing)} ids not scored by every model: {missing[:5]}"

    cols = (["sample_id", "receptor_name", "receptor_res", "binder_name",
             "binder_res", "mw", "assay_id", "measurement_type", "confidence",
             flag_col, "target"]
            + [f"pred_{m}" for m in MODELS] + [f"err_{m}" for m in MODELS]
            + ["receptor_seq", "peptide_seq"])

    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i in ids:
            rec = meta[i]
            aff = rec["affinity"]
            binder = next(c for c in rec["chains"]
                          if c["chain_id"] == aff["chain_id"])
            receptor = next(c for c in rec["chains"]
                            if c["chain_id"] != aff["chain_id"])
            rseq, pseq = sequences(i)
            if receptor["chain_id"] != 0:            # binder is chain 0
                rseq, pseq = pseq, rseq
            t = target[i]
            w.writerow(
                [i, receptor["chain_name"], receptor["num_residues"],
                 binder["chain_name"], binder["num_residues"], aff["mw"],
                 aff["assay_id"], aff["measurement_type"], aff["confidence"],
                 int(i in flagged), f"{t:.6f}"]
                + [f"{preds[m][i]:.6f}" for m in MODELS]
                + [f"{preds[m][i] - t:+.6f}" for m in MODELS]
                + [rseq, pseq])
    print(f"{a.out}: {len(ids)} rows, {len(cols)} columns")


if __name__ == "__main__":
    main()
