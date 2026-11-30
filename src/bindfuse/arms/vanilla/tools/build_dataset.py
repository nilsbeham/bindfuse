#!/usr/bin/env python3
"""
build_dataset.py -- turn a finished Pose-A `boltz predict` run into the
consolidated dataset that `boltz.data.module.trainingv3` expects.

Why this exists instead of scripts/process/data_collector.py
------------------------------------------------------------
The upstream collector assumes (a) the run requested affinity, so boltz itself
wrote `pre_affinity_<id>.npz`, and (b) the whole run is one `boltz_results_*`
directory.  Neither holds here:

  * Our Pose-A run is STRUCTURE-ONLY (no `properties: affinity` in the YAML), so
    writer.py:178 never wrote a single `pre_affinity_*.npz`.
  * The run was chunked into 24 + 17 `boltz_results_chunk_NNNN` directories.
    data_collector.py copies `processed/*.json` with a "skip if destination
    exists" rule, so it would keep ONLY the first chunk's manifest.json and
    silently drop 97% of the records.

`pre_affinity_<id>.npz` is not a special object: writer.py writes
`asdict(new_structure)` where `new_structure` is the processed StructureV2 with
predicted coordinates substituted in.  So we rebuild it exactly:

    processed/structures/<id>.npz  ->  remove_invalid_chains()
                                   ->  coords := coords parsed from <id>_model_0.cif
                                   ->  atoms.is_present = residues.is_present = True
                                   ->  interfaces = []

The CIF is written by to_mmcif() straight from that same object, one row per
atom in atom-table order at 5 decimal places, so the round trip is exact to
float32.  `--verify-against` checks this claim against a native pre_affinity
npz produced by a real affinity run.

Labels
------
Boltz-2 defines `affinity_pred_value` as log10(IC50) with IC50 in MICROMOLAR --
lower is stronger (docs/prediction.md:244).  Our CSVs carry pAff = -log10(M).
Therefore

    value = 6 - pAff

Note the reference dataset in ~/Desktop/finetune_100_consolidated stores
`pAff - 6`, i.e. the NEGATION of the convention the pretrained head was trained
on.  See REPORT.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit.Chem import Descriptors

from boltz.data.types import Coords, Interface, StructureV2

# Provenance tier -> sample_weight fed to the affinity loss.  The CSV column
# named "confidence" is a provenance STRING, not a number; passing it through
# unchanged would either crash the loss or silently weight nothing.
TIER_WEIGHT = {
    "MAIN-tier-A": 1.0,
    "MAIN-tier-B-x": 1.0,
    "PDBbind-v2020R1": 1.0,
    "raw.csv-clean": 1.0,
    "BindingDB-cyclic-plm-safe": 1.0,
    "ChEMBL-tierC": 1.0,
}
DEFAULT_WEIGHT = 1.0


def cif_coords(path: Path) -> tuple[np.ndarray, list[str]]:
    """Coordinates + atom names from a boltz-written mmCIF, in atom-table order.

    Column positions are read from the `_atom_site.*` loop header rather than
    hardcoded: modelcif emits 19 columns and several of them ('.', '?') are not
    numeric, so a fixed offset silently reads the wrong field or raises on a
    placeholder.
    """
    cols: dict[str, int] = {}
    xyz, names = [], []
    in_loop = False
    for line in path.read_text().splitlines():
        if line.startswith("_atom_site."):
            cols[line.strip()[len("_atom_site."):]] = len(cols)
            in_loop = True
            continue
        if in_loop and line.startswith(("ATOM ", "HETATM")):
            f = line.split()
            names.append(f[cols["label_atom_id"]])
            xyz.append((float(f[cols["Cartn_x"]]),
                        float(f[cols["Cartn_y"]]),
                        float(f[cols["Cartn_z"]])))
        elif in_loop and xyz and not line.startswith(("ATOM ", "HETATM")):
            break   # end of the atom_site loop
    for need in ("label_atom_id", "Cartn_x", "Cartn_y", "Cartn_z"):
        if need not in cols:
            raise ValueError(f"{path.name}: no _atom_site.{need} column")
    return np.asarray(xyz, dtype=np.float32), names


def build_structure(proc_npz: Path, cif: Path) -> StructureV2:
    """Reproduce exactly what writer.py would have dumped as pre_affinity_*.npz."""
    st = StructureV2.load(proc_npz).remove_invalid_chains()
    xyz, names = cif_coords(cif)

    if len(xyz) != len(st.atoms):
        raise ValueError(f"atom count {len(xyz)} (cif) != {len(st.atoms)} (structure)")
    struct_names = [a["name"] for a in st.atoms]
    if names != struct_names:
        bad = next(i for i, (a, b) in enumerate(zip(names, struct_names)) if a != b)
        raise ValueError(f"atom name mismatch at index {bad}: {names[bad]!r} vs {struct_names[bad]!r}")

    atoms = st.atoms.copy()
    atoms["coords"] = xyz
    atoms["is_present"] = True
    residues = st.residues.copy()
    residues["is_present"] = True
    coords = np.array([(x,) for x in xyz], dtype=Coords)
    return replace(
        st,
        atoms=atoms,
        residues=residues,
        interfaces=np.array([], dtype=Interface),
        coords=coords,
    )


def ligand_mw(mols_pkl: Path) -> float | None:
    """Molecular weight exactly as schema.py computes it (Descriptors.MolWt on
    the same `mol_no_h` object boltz pickled into processed/mols/)."""
    if not mols_pkl.exists():
        return None
    with mols_pkl.open("rb") as f:
        mols = pickle.load(f)  # noqa: S301
    lig = [k for k in mols if k.startswith("LIG")]
    if len(lig) != 1:
        return None
    return float(Descriptors.MolWt(mols[lig[0]]))


def ligand_atoms(mols_pkl: Path) -> int:
    """Heavy-atom count of the SMILES ligand == its token count after tokenization."""
    with mols_pkl.open("rb") as f:
        mols = pickle.load(f)  # noqa: S301
    lig = [k for k in mols if k.startswith("LIG")]
    return mols[lig[0]].GetNumAtoms() if len(lig) == 1 else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path,
                    help="e.g. runs/pose_a_eval1 (contains boltz_results_*/)")
    ap.add_argument("--csv", required=True, type=Path, help="label CSV")
    ap.add_argument("--out", required=True, type=Path, help="dataset root; consolidated/ is created inside")
    ap.add_argument("--limit", type=int, default=None,
                    help="convert a deterministic random sample of N ids (smoke tests)")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=512,
                    help="training max_tokens. Rows whose ligand alone exceeds this "
                         "are kept out of the VAL split: an empty crop is skippable "
                         "in training but fatal in validation, which is index-addressed.")
    ap.add_argument("--drop-oversized", action="store_true",
                    help="drop rows whose ligand exceeds --max-tokens entirely, instead "
                         "of keeping them in train to be skipped every epoch. Recommended "
                         "with AssayGroupSampler: a skipped row consumes a slot from the "
                         "sampler stream and shifts the assay-run alignment, so the batch "
                         "silently ends up mixing assays and the pairwise term drops to 0 "
                         "(measured: 26 skips over 40 batches -> 15%% of steps had no pairs).")
    ap.add_argument("--assay-min", type=int, default=0,
                    help="keep only rows whose assay_id has at least this many rows; "
                         "use 2+ to build a set that can actually exercise the "
                         "pairwise ranking loss")
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--verify-against", type=Path, default=None,
                    help="directory of native pre_affinity_*.npz to byte-check the rebuild")
    args = ap.parse_args()

    cons = args.out / "consolidated"
    for d in ("structures", "embeddings", "mols", "msa"):
        (cons / d).mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    lab = {r["dataset_row_id"]: r for _, r in df.iterrows()}

    # id -> the chunk directory that produced it
    preds: dict[str, Path] = {}
    for p in sorted(args.run_dir.glob("boltz_results_*/predictions/*")):
        if p.is_dir():
            preds[p.name] = p
    ids = sorted(preds)
    if args.assay_min > 1:
        from collections import Counter
        counts = Counter(df["assay_id"].dropna())
        keep = {r["dataset_row_id"] for _, r in df.iterrows()
                if not pd.isna(r["assay_id"]) and counts[r["assay_id"]] >= args.assay_min}
        before = len(ids)
        ids = [i for i in ids if i in keep]
        print(f"assay-min {args.assay_min}: {before} -> {len(ids)} rows")
    if args.limit and args.limit < len(ids):
        # sample rather than head: ids are hex hashes but the chunking followed
        # sorted order, so ids[:N] would come from the first few chunks only.
        sel = np.random.default_rng(args.seed).choice(len(ids), args.limit, replace=False)
        ids = [ids[i] for i in sorted(sel)]
    print(f"{len(preds)} predictions found; converting {len(ids)}")

    records, skipped, verified = [], [], 0
    lig_atoms: dict[str, int] = {}
    for n, rid in enumerate(ids, 1):
        pdir = preds[rid]
        chunk = pdir.parent.parent               # boltz_results_chunk_NNNN
        proc = chunk / "processed"
        try:
            if rid not in lab:
                raise ValueError("no label row in CSV")
            row = lab[rid]
            if pd.isna(row["pAff"]):
                raise ValueError("pAff is null")

            rec = json.loads((proc / "records" / f"{rid}.json").read_text())

            st = build_structure(proc / "structures" / f"{rid}.npz",
                                 pdir / f"{rid}_model_0.cif")
            out_npz = cons / "structures" / f"pre_affinity_{rid}.npz"
            np.savez_compressed(out_npz, **asdict(st))

            if args.verify_against is not None:
                native = args.verify_against / f"pre_affinity_{rid}.npz"
                if native.exists():
                    a = dict(np.load(native, allow_pickle=True))
                    b = dict(np.load(out_npz, allow_pickle=True))
                    assert a.keys() == b.keys(), (a.keys(), b.keys())
                    for k in a:
                        if not np.array_equal(a[k], b[k]):
                            if a[k].dtype.names and "coords" in (a[k].dtype.names or ()):
                                d = np.abs(a[k]["coords"] - b[k]["coords"]).max()
                                raise ValueError(f"{k}: max coord delta {d:.3e}")
                            raise ValueError(f"{k}: mismatch")
                    verified += 1

            emb = pdir / f"embeddings_{rid}.npz"
            if not emb.exists():
                raise ValueError("no embeddings npz")
            shutil.copy2(emb, cons / "embeddings" / f"embeddings_{rid}.npz")

            mp = proc / "mols" / f"{rid}.pkl"
            if mp.exists():
                shutil.copy2(mp, cons / "mols" / f"{rid}.pkl")
            mw = ligand_mw(mp)
            if mw is None:
                raise ValueError("could not determine ligand MW")
            lig_atoms[rid] = ligand_atoms(mp)

            for ch in rec["chains"]:
                mid = ch["msa_id"]
                if mid != -1 and mid != "":
                    src = proc / "msa" / f"{mid}.npz"
                    if src.exists():
                        shutil.copy2(src, cons / "msa" / f"{mid}.npz")

            lig = [c for c in rec["chains"] if c["mol_type"] == 3]
            if len(lig) != 1:
                raise ValueError(f"expected exactly 1 ligand chain, got {len(lig)}")

            assay = row["assay_id"]
            rec["affinity"] = {
                "chain_id": int(lig[0]["chain_id"]),
                "mw": mw,
                # Boltz-2 convention: log10(IC50 [uM]); lower = stronger.
                "value": float(6.0 - row["pAff"]),
                "is_binder": True,
                "assay_id": None if pd.isna(assay) else str(assay),
                "measurement_type": str(row["measurement_type"]),
                "confidence": TIER_WEIGHT.get(str(row["confidence"]), DEFAULT_WEIGHT),
            }
            rec["_split"] = str(row["split"])
            rec["_pAff"] = float(row["pAff"])
            records.append(rec)
        except Exception as exc:  # noqa: BLE001
            skipped.append((rid, f"{type(exc).__name__}: {exc}"))
        if n % 200 == 0:
            print(f"  {n}/{len(ids)} ...", flush=True)

    # deterministic val split, excluding rows the cropper cannot keep.
    # A ligand is one token per atom; if it alone exceeds max_tokens the
    # AffinityCropper returns an empty crop. Training skips such a row, but
    # validation is index-addressed and raises, killing the run at the first
    # val epoch -- so they must never land in val.
    rng = np.random.default_rng(args.seed)
    lig_tokens = {r["id"]: lig_atoms[r["id"]] for r in records}
    eligible = [r["id"] for r in records if lig_tokens[r["id"]] <= args.max_tokens]
    oversized = [r["id"] for r in records if lig_tokens[r["id"]] > args.max_tokens]
    order = sorted(eligible)
    rng.shuffle(order)
    n_val = max(2, int(len(records) * args.val_frac))
    n_val = min(n_val, len(order))
    val = set(order[:n_val])
    if oversized and args.drop_oversized:
        keep = set(eligible)
        records = [r for r in records if r["id"] in keep]
        print(f"dropped {len(oversized)} row(s) with a ligand > max_tokens="
              f"{args.max_tokens} (--drop-oversized)")
    elif oversized:
        print(f"{len(oversized)} row(s) have a ligand > max_tokens={args.max_tokens}; "
              f"kept in train (skipped every epoch), excluded from val. "
              f"Consider --drop-oversized: with an assay-grouped sampler a skipped "
              f"row shifts the run alignment and silently zeroes the pairwise term.")

    meta = {r["id"]: {"split": r.pop("_split"), "pAff": r.pop("_pAff")} for r in records}
    (cons / "manifest.json").write_text(json.dumps({"records": records}, indent=1))
    (cons / "val_split.txt").write_text("".join(f"{i}\n" for i in sorted(val)))

    with (args.out / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "pAff", "value_log10_IC50_uM", "measurement_type",
                    "assay_id", "sample_weight", "mw", "orig_split", "role"])
        for r in records:
            a = r["affinity"]
            w.writerow([r["id"], meta[r["id"]]["pAff"], a["value"], a["measurement_type"],
                        a["assay_id"], a["confidence"], a["mw"],
                        meta[r["id"]]["split"], "val" if r["id"] in val else "train"])

    print(f"\nwrote {len(records)} records  ({len(order)-n_val} train / {n_val} val)")
    if args.verify_against is not None:
        print(f"byte-verified against native pre_affinity npz: {verified}")
    if skipped:
        print(f"SKIPPED {len(skipped)}:")
        for rid, why in skipped[:15]:
            print(f"  {rid}: {why}")
        from collections import Counter
        print("  reasons:", Counter(w.split(":")[0] + ":" + w.split(":")[1][:40] for _, w in skipped).most_common())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
