#!/usr/bin/env python3
"""Build the residue-encoded affinity fine-tuning dataset.

    input  = Pose-B trunk pair representation (z), residue-tokenised
    coords  = Pose-B predicted coordinates (the SAME structure that produced z)
    label  = 6 - pAff   (log10 affinity in uM, lower = stronger)

This is the residue counterpart of the vanilla arm. The vanilla arm pairs Pose-A
z (peptide as SMILES, one token per heavy atom) with Pose-B coordinates, and
needs a graph-matching transplant to move coordinates between two different
atom orderings. Here z and the coordinates come from the SAME run, so no
transplant is involved: preprocessing the residue YAML reproduces the predicted
CIF's atom list exactly (verified: identical count AND name order), and building
`pre_affinity` is a straight coordinate copy.

Why the pieces come from where they come from
---------------------------------------------
z            already on disk. The Pose-B runs passed --write_embeddings, so the
             residue-tokenised trunk output was never thrown away. 3314 train,
             1200 eval1, 850 eval2. NOT regenerated -- regenerating it would be
             ~215 GB of GPU time for a byte-identical result.

pre_affinity NOT on disk, and cannot be: those runs were structure-only, so
             `record.affinity` was None and boltz's writer never emitted them
             (writer.py:178-180 gates on exactly that). Rebuilt here.

msa          the residue YAMLs name an msa_cache CSV for train (3314/3314) but
             not for eval (14/1200), because the eval runs used --use_msa_server.
             Those server MSAs were not kept. They are recovered from the
             content-addressed msa_cache, which covers 100% of eval receptors.
             This is exact, not approximate: an MSA rebuilt from the cache CSV is
             bit-identical to the one the Pose-A run stored for the same row
             (verified on sampled rows, all three arrays equal).

             This matters because s_inputs is recomputed at training time from
             the MSA profile (input_embedder(feats, affinity=True) ->
             profile_affinity) and feeds the affinity module through
             s_to_z_prod_in1/in2. A wrong MSA would silently degrade it.

splits       the FROZEN val/test id lists from the vanilla arm, reused verbatim.
             Re-deriving them from the CSV `split` column would NOT reproduce
             them -- the vanilla builder redistributes `buffer` rows between val
             and test by connected component. Comparing the two arms requires
             the identical rows, so the lists are copied, not recomputed.

Stages (each is resumable; re-running skips finished work)
----------------------------------------------------------
    stage     write affinity-augmented YAMLs with a resolved msa path
    prep      run boltz preprocessing -> records / msa / mols / constraints
    coords    build pre_affinity_<id>.npz from the Pose-B CIFs
    assemble  link everything into consolidated/ and write the manifests

Usage
-----
    python build_residue_dataset.py --out data/residue --stage all
    python build_residue_dataset.py --out data/residue --stage prep --shard 0 --nshards 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

P = Path("/home/nilsbeham/boltz2_project")
RESIDUE = P / "residue_trainset_2026-08-12"
EVALROOT = P / "eval_from_trex"
CSVDIR = Path("/home/nilsbeham/Desktop/Training Data/sprint/final")
MOLDIR = Path("/home/nilsbeham/.boltz/mols")
CCD = Path("/home/nilsbeham/.boltz/ccd.pkl")
HERE = Path(__file__).resolve().parent

# (yaml dir, cif dir, label csv) per source set
SETS = {
    "train": (RESIDUE / "yaml", RESIDUE / "runs/full/structures", CSVDIR / "train_residue.csv"),
    "eval1": (RESIDUE / "yaml_eval1", EVALROOT / "eval1/structures", CSVDIR / "eval1_canonical.csv"),
    "eval2": (RESIDUE / "yaml_eval2", EVALROOT / "eval2/structures", CSVDIR / "eval2_ncaa.csv"),
}
MSA_CACHES = [P / "msa_cache", EVALROOT / "msa_cache"]


def link(src: Path, dst: Path) -> None:
    if not dst.exists() and not dst.is_symlink():
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src.resolve())


# ---------------------------------------------------------------- stage ----
def stage(out: Path, limit: int | None) -> int:
    sys.path.insert(0, str(P))
    from ...core import msa_cache as mc

    caches = [mc.get_cache(d) for d in MSA_CACHES]
    indir = out / "staging" / "in"
    indir.mkdir(parents=True, exist_ok=True)
    counts = Counter()

    for setname, (ydir, _, _) in SETS.items():
        files = sorted(ydir.glob("*.yaml"))
        if limit:
            files = files[:limit]
        for f in files:
            rid = f.stem
            dst = indir / f"{rid}.yaml"
            if dst.exists():
                counts[f"{setname}: already staged"] += 1
                continue
            d = yaml.safe_load(f.read_text())

            # affinity binder = the peptide chain. Assert the layout rather than
            # assume it: 72 of 5364 rows are receptor + TWO peptide chains
            # (A/B/C). Those are dropped on purpose. boltz requires a
            # single-chain binder, and with two peptides present, naming B as
            # the binder silently demotes C to receptor context -- which is not
            # what the label measured. Cost is 1 frozen-val row and 34
            # frozen-test rows; compare the test arm on the intersection.
            ids = [s["protein"]["id"] for s in d["sequences"] if "protein" in s]
            if ids != ["A", "B"]:
                counts[f"{setname}: DROPPED, {len(ids)} protein chains {ids}"] += 1
                continue
            d["properties"] = [{"affinity": {"binder": "B"}}]

            # resolve chain A's MSA. `msa: empty` on the peptide is correct and
            # left alone -- a 5-mer has no meaningful alignment.
            rec = next(s["protein"] for s in d["sequences"] if s["protein"]["id"] == "A")
            if not str(rec.get("msa", "")).startswith("/"):
                seq = rec["sequence"].strip()
                hit = None
                for c in caches:
                    hit = c.lookup(seq)
                    if hit:
                        break
                if hit is None:
                    counts[f"{setname}: NO MSA in cache"] += 1
                    continue
                rec["msa"] = str(hit)
            elif not Path(rec["msa"]).exists():
                counts[f"{setname}: named msa csv missing on disk"] += 1
                continue

            dst.write_text(yaml.dump(d, sort_keys=False, width=100000))
            counts[f"{setname}: staged"] += 1

    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
    return 0


# ----------------------------------------------------------------- prep ----
def prep(out: Path, shard: int, nshards: int, chunk: int) -> int:
    from boltz.main import process_inputs

    indir = out / "staging" / "in"
    proc = out / "staging" / "processed"
    done = {p.stem for p in (proc / "records").glob("*.json")} if (proc / "records").is_dir() else set()
    todo = [p for p in sorted(indir.glob("*.yaml")) if p.stem not in done]
    todo = [p for i, p in enumerate(todo) if i % nshards == shard]
    print(f"  {len(done)} already processed; {len(todo)} to do in this shard")

    # Batched: process_inputs holds every parsed structure in memory, and one
    # call over thousands of inputs is also all-or-nothing on a crash.
    # preprocessing_threads stays 1 -- >1 raises KeyError: 'name' when CCD Mols
    # fail to pickle across processes.
    for i in range(0, len(todo), chunk):
        batch = todo[i : i + chunk]
        try:
            process_inputs(
                data=batch, out_dir=out / "staging", ccd_path=CCD, mol_dir=MOLDIR,
                msa_server_url="", msa_pairing_strategy="greedy",
                max_msa_seqs=128, boltz2=True, preprocessing_threads=1,
            )
        except Exception:  # noqa: BLE001
            print(f"  batch {i // chunk} raised; continuing", file=sys.stderr)
            traceback.print_exc(limit=3)
        n = len(list((proc / "records").glob("*.json"))) if (proc / "records").is_dir() else 0
        print(f"  [{i // chunk:04d}] {len(batch)} in -> {n} records total", flush=True)
    return 0


# --------------------------------------------------------------- coords ----
def coords(out: Path, shard: int, nshards: int) -> int:
    from boltz.data.parse.mmcif import parse_mmcif
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")

    cif_for = {}
    for setname, (ydir, cdir, _) in SETS.items():
        for f in ydir.glob("*.yaml"):
            cif_for[f.stem] = cdir / f.stem / f"{f.stem}.cif"

    proc = out / "staging" / "processed"
    dst_dir = out / "staging" / "pre_affinity"
    dst_dir.mkdir(parents=True, exist_ok=True)
    recs = sorted((proc / "records").glob("*.json"))
    recs = [r for i, r in enumerate(recs) if i % nshards == shard]
    counts = Counter()

    for rj in recs:
        rid = rj.stem
        dst = dst_dir / f"pre_affinity_{rid}.npz"
        if dst.exists():
            counts["already built"] += 1
            continue
        cif = cif_for.get(rid)
        if cif is None or not cif.exists():
            counts["no Pose-B cif"] += 1
            continue
        try:
            s = dict(np.load(proc / "structures" / f"{rid}.npz", allow_pickle=True))
            t = parse_mmcif(str(cif), mols={}, moldir=str(MOLDIR),
                            use_assembly=False, compute_interfaces=False).data
        except Exception as e:  # noqa: BLE001
            counts[f"parse failed: {type(e).__name__}"] += 1
            continue

        atoms = s["atoms"]
        if len(atoms) != len(t.atoms):
            counts["atom count mismatch"] += 1
            continue
        # Fail closed. The coordinate copy is only valid if the two atom lists
        # are the same atoms in the same order; a silent misalignment here would
        # train the head on scrambled geometry with no error anywhere.
        if not np.array_equal(atoms["name"], t.atoms["name"]):
            counts["atom name order mismatch"] += 1
            continue

        atoms = atoms.copy()
        atoms["coords"] = t.atoms["coords"]
        atoms["is_present"] = t.atoms["is_present"]
        s["atoms"] = atoms
        s["coords"] = np.array([(tuple(c),) for c in t.atoms["coords"]], dtype=s["coords"].dtype)
        np.savez_compressed(dst, **s)
        counts["built"] += 1

    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
    return 0


# ------------------------------------------------------------- assemble ----
def assemble(out: Path, splits_dir: Path) -> int:
    proc = out / "staging" / "processed"
    pre = out / "staging" / "pre_affinity"
    C = out / "consolidated"
    # NOTE the absence of "yamls". Shipping one is actively destructive:
    # trainingv3.load_input re-parses target_dir/yamls/<id>.yaml and then does
    #
    #     if yaml_target.record.affinity is not None:
    #         record = dataclasses.replace(record, affinity=yaml_target.record.affinity)
    #
    # which REPLACES the manifest record's affinity -- the one carrying
    # `value`, i.e. the label -- with a YAML-derived AffinityInfo whose value is
    # None. Every label would be silently zeroed and every row would contribute
    # no loss, with nothing in the logs to say so. The vanilla arm omits the
    # directory for the same reason. Do not "helpfully" add it back.
    for d in ("structures", "embeddings", "mols", "msa", "records", "constraints"):
        (C / d).mkdir(parents=True, exist_ok=True)

    val_ids = {x.strip() for x in (splits_dir / "val_split.txt").read_text().split() if x.strip()}
    test_ids = {x.strip() for x in (splits_dir / "test_split.txt").read_text().split() if x.strip()}

    labels = {}
    for setname, (_, _, csv) in SETS.items():
        df = pd.read_csv(csv)
        for _, row in df.iterrows():
            labels[str(row["dataset_row_id"])] = row

    emb_for = {}
    for setname, (ydir, cdir, _) in SETS.items():
        for f in ydir.glob("*.yaml"):
            emb_for[f.stem] = cdir / f.stem / f"embeddings_{f.stem}.npz"

    train, val, test = [], [], []
    counts = Counter()

    for rj in sorted((proc / "records").glob("*.json")):
        rid = rj.stem
        s = pre / f"pre_affinity_{rid}.npz"
        e = emb_for.get(rid)
        if not s.exists():
            counts["no pre_affinity"] += 1
            continue
        if e is None or not e.exists():
            counts["no embeddings"] += 1
            continue
        row = labels.get(rid)
        if row is None or pd.isna(row.get("pAff")):
            counts["no label"] += 1
            continue

        rec = json.loads(rj.read_text())
        aff = rec.get("affinity")
        if not aff:
            counts["record has no affinity block"] += 1
            continue
        assay = row.get("assay_id")
        rec["affinity"] = {
            "chain_id": int(aff["chain_id"]),
            "mw": float(aff["mw"]),          # computed by P1 from the peptide
            "value": float(6.0 - row["pAff"]),
            "is_binder": None,               # keeps the binary focal loss masked off
            "assay_id": None if pd.isna(assay) else str(assay),
            "measurement_type": str(row.get("measurement_type", "")),
            "confidence": 1.0,
        }

        link(s, C / "structures" / f"pre_affinity_{rid}.npz")
        link(e, C / "embeddings" / f"embeddings_{rid}.npz")
        for sub, name in (("mols", f"{rid}.pkl"), ("constraints", f"{rid}.npz")):
            src = proc / sub / name
            if src.exists():
                link(src, C / sub / name)
        for ch in rec["chains"]:
            mid = ch.get("msa_id")
            if mid not in (-1, "", None):
                src = proc / "msa" / f"{mid}.npz"
                if src.exists():
                    link(src, C / "msa" / f"{mid}.npz")
        if rid in val_ids:
            val.append(rec)
        elif rid in test_ids:
            test.append(rec)
        else:
            train.append(rec)
        counts["kept"] += 1

    (C / "manifest.json").write_text(json.dumps({"records": train + val}, indent=1))
    (C / "val_split.txt").write_text("".join(f"{r['id']}\n" for r in sorted(val, key=lambda x: x["id"])))
    (C / "manifest_test.json").write_text(json.dumps({"records": test}, indent=1))
    (C / "test_split.txt").write_text("".join(f"{r['id']}\n" for r in sorted(test, key=lambda x: x["id"])))

    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")
    print(f"\n  train {len(train)}   val {len(val)}   test {len(test)}")
    print(f"  frozen lists say val {len(val_ids)} test {len(test_ids)} "
          f"-> recovered {len(val)}/{len(val_ids)} val, {len(test)}/{len(test_ids)} test")

    # Fail loudly rather than train on silently unlabelled data.
    # "assembled 0 rows" must not be a success exit -- an empty or half-built
    # staging dir would otherwise look identical to a finished dataset.
    if not train:
        print("  FATAL: 0 training records assembled -- staging is empty or incomplete",
              file=sys.stderr)
        return 1
    if len(val) < 0.9 * len(val_ids):
        print(f"  FATAL: only {len(val)}/{len(val_ids)} frozen val rows recovered; "
              f"the arms would not be scored on comparable sets", file=sys.stderr)
        return 1
    if (C / "yamls").exists():
        print("  FATAL: consolidated/yamls exists -- load_input would overwrite every "
              "label with a value=None AffinityInfo. Remove it.", file=sys.stderr)
        return 1
    nolabel = [r["id"] for r in (train + val + test) if r["affinity"].get("value") is None]
    if nolabel:
        print(f"  FATAL: {len(nolabel)} records have affinity.value=None, "
              f"e.g. {nolabel[:3]}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--stage", required=True,
                    choices=("stage", "prep", "coords", "assemble", "all"))
    ap.add_argument("--splits", type=Path, default=HERE / "splits")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    order = ("stage", "prep", "coords", "assemble") if a.stage == "all" else (a.stage,)
    for st in order:
        print(f"=== {st} ===", flush=True)
        if st == "stage":
            rc = stage(a.out, a.limit)
        elif st == "prep":
            rc = prep(a.out, a.shard, a.nshards, a.chunk)
        elif st == "coords":
            rc = coords(a.out, a.shard, a.nshards)
        else:
            rc = assemble(a.out, a.splits)
        # Propagate, and stop: running a later stage on a failed earlier one
        # builds a dataset that looks complete and is not.
        if rc:
            print(f"=== {st} FAILED (rc={rc}) ===", file=sys.stderr)
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
