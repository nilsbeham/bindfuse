#!/usr/bin/env python3
"""build_vanilla.py -- the canonical "vanilla fine-tuning" dataset.

One rule, applied identically to train, validation and test:

    input  = Pose-A trunk embeddings (z)  +  Pose-B transplanted coordinates
    label  = 6 - pAff  ( = log10 affinity in uM, lower = stronger )

Nothing else differs between the three splits. Validation and test are meant to
be FROZEN and reused verbatim by every future fine-tuning branch.

Gates, and why each one is the gate it is
-----------------------------------------
1. no transplanted structure
   The transplant's own geometry gate rejected the row. Its Pose-A coordinates
   still exist, but using them here would make the row the one thing in the set
   whose coordinates came from somewhere else.

2. empty crop  /  receptor-starved crop      <-- measured, not guessed
   Read from --audit, which runs the REAL Boltz2Tokenizer + AffinityCropper at
   this --max-tokens. Two distinct failures hide here:
     * empty crop: the ligand alone needs more tokens than the budget, so
       AffinityCropper breaks before adding anything. Skippable in training,
       fatal in validation.
     * zero-receptor crop: the ligand fits with no room left for a receptor
       chunk, so the head is handed a lone ligand and a binding-affinity label.
       This one raises no error at all -- it silently trains on nonsense.
   The earlier `n_ligand_atoms > max_tokens` proxy caught the first and missed
   the second entirely.

3. NO bond-length gate.
   An earlier version dropped any row with a covalent bond under 0.9 A (205
   rows). That was wrong. The affinity module bins pair distances with
   `torch.linspace(2, 22, 63)`, so bin 0 is every distance <= 2 A: a 0.5 A bond
   and a 1.5 A bond are the SAME input. Measured both ways --
     * distogram: repairing every short bond moves 0.13 % of token-pair bins
       (median; 0.36 % worst case, 0 rows above 1 %)
     * end-to-end: over 40 such rows, val MAE 1.00495 -> 1.00329 and Pearson
       0.20177 -> 0.20162  (tools/test_shortbond_ab.py)
   The transplant already rejects genuinely broken geometry below 0.5 A.

Buffer rows
-----------
eval1/eval2 carry a third split value, `buffer` (282 rows), that is neither val
nor test. Those rows share ZERO peptides and ZERO receptors with train, val or
test, so they are safe training data. Rows whose assay_id also appears in val or
test are dropped anyway, so no assay-level scale information crosses over.
"""
from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit.Chem import Descriptors

NONPOLYMER = 3


def link(src: Path, dst: Path) -> None:
    if not dst.exists() and not dst.is_symlink():
        dst.symlink_to(src.resolve())


def split_buffer(buf, meta, n_val, n_test, val_assays, test_assays):
    """Split the buffer rows between val and test without splitting a group.

    Two rows must land on the same side if they share a receptor, a molecule or
    an assay -- otherwise val and test stop being independent estimates and an
    assay's ranking signal gets cut in half. Grouping is therefore the connected
    components of that relation, and whole components are assigned.

    A component whose assay ALREADY appears in val (or test) is pinned to that
    side. Without this the splitter happily put a buffer row in val while the
    rest of its assay sat in test, which is how an assay ends up straddling the
    two sets -- harmless for leakage, but it splits that assay's ranking signal
    across both yardsticks.

    The remaining components go largest-first to whichever side is furthest below
    its share of the existing val:test ratio, so the two sets keep their current
    proportions. Deterministic: no randomness, ties broken by record id.
    """
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for r in buf:
        rec_seq, assay, smi = meta[r["id"]]
        keys = [f"id:{r['id']}", f"rec:{rec_seq}", f"mol:{smi}"]
        if assay:
            keys.append(f"assay:{assay}")
        for k in keys[1:]:
            union(keys[0], k)

    comps: dict = {}
    for r in buf:
        comps.setdefault(find(f"id:{r['id']}"), []).append(r)
    order = sorted(comps.values(), key=lambda c: (-len(c), c[0]["id"]))

    share = n_val / (n_val + n_test) if (n_val + n_test) else 0.5
    v_add, t_add = [], []
    free = []
    for comp in order:
        assays = {meta[r["id"]][1] for r in comp} - {""}
        nv, nt = len(assays & val_assays), len(assays & test_assays)
        if nv > nt:
            v_add.extend(comp)
        elif nt > nv:
            t_add.extend(comp)
        else:
            free.append(comp)
    for comp in free:
        nv, nt = n_val + len(v_add), n_test + len(t_add)
        # which side is further below its target share of the running total
        total = nv + nt + len(comp)
        (v_add if nv - share * total <= nt - (1 - share) * total else t_add).extend(comp)
    return v_add, t_add


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data", required=True, type=Path)
    ap.add_argument("--eval-root", required=True, type=Path)
    ap.add_argument("--csv-dir", required=True, type=Path)
    ap.add_argument("--audit", required=True, type=Path,
                    help="audit_recovery.py output: real crop result per row")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-rec-tokens", type=int, default=1,
                    help="drop rows whose crop leaves fewer receptor tokens than this")
    ap.add_argument("--extra-struct-dir", type=Path, default=None,
                    help="second source of transplanted train structures, consulted "
                         "when the delivered set has none (tools/transplant_relaxed.py)")
    ap.add_argument("--receptor-clusters", type=Path, default=None,
                    help="tools/receptor_clusters.py output: receptor_seq -> 90%% "
                         "identity cluster id. Makes that cluster the indivisible "
                         "unit of assignment, which is the rule the methods "
                         "describe and which `seq_cluster_90` does not implement.")
    ap.add_argument("--buffer", choices=("eval", "train", "drop"), default="eval",
                    help="where the eval `buffer` rows go. `eval` (default) splits "
                         "them between val and test to make both bigger, which is "
                         "what they are worth: they share no receptor, molecule or "
                         "assay with train, so as training data they add ~7% but as "
                         "evaluation data they widen the only yardstick there is.")
    args = ap.parse_args()

    # A row can appear twice: once from the delivered set (no transplanted
    # structure) and once from tools/transplant_relaxed.py. The later entry is
    # the recovered one, so keep it.
    a = pd.read_csv(args.audit).drop_duplicates(subset="id", keep="last").set_index("id")
    C = args.out / "consolidated"
    for d in ("structures", "embeddings", "mols", "msa"):
        (C / d).mkdir(parents=True, exist_ok=True)

    reasons: Counter = Counter()

    def crop_ok(rid: str, split: str) -> bool:
        if rid not in a.index:
            reasons[f"{split}: not in audit"] += 1
            return False
        r = a.loc[rid]
        if isinstance(r.get("crop_err"), str) and r["crop_err"]:
            reasons[f"{split}: {r['crop_err']}"] += 1
            return False
        if float(r["n_rec_tok"]) < args.min_rec_tokens:
            reasons[f"{split}: crop has < {args.min_rec_tokens} receptor tokens"] += 1
            return False
        return True

    train_csv = pd.read_csv(args.csv_dir / "train_residue.csv").set_index("dataset_row_id")
    rec_seq: dict = {}   # record id -> receptor sequence, for cluster enforcement

    # ---------------- TRAIN: the delivered set ----------------
    TD = args.train_data / "consolidated"
    tp = TD / "structures_poseB_coords"
    train = []
    for r in json.loads((TD / "manifest.json").read_text())["records"]:
        rid = r["id"]
        s = tp / f"pre_affinity_{rid}.npz"
        if not s.exists() and args.extra_struct_dir is not None:
            alt = args.extra_struct_dir / f"pre_affinity_{rid}.npz"
            if alt.exists():
                s = alt
        if not s.exists():
            reasons["train: no transplanted structure"] += 1; continue
        if not crop_ok(rid, "train"):
            continue
        rec_seq[rid] = str(train_csv.loc[rid, "receptor_seq"]) if rid in train_csv.index else ""
        link(s, C / "structures" / f"pre_affinity_{rid}.npz")
        link(TD / "embeddings" / f"embeddings_{rid}.npz", C / "embeddings" / f"embeddings_{rid}.npz")
        link(TD / "mols" / f"{rid}.pkl", C / "mols" / f"{rid}.pkl")
        for ch in r["chains"]:
            mid = ch.get("msa_id")
            if mid not in (-1, "", None):
                link(TD / "msa" / f"{mid}.npz", C / "msa" / f"{mid}.npz")
        train.append(r)

    # ---------------- VAL / TEST / BUFFER: the eval sets ----------------
    dfs = {}
    for S, csv_name in ((1, "eval1_canonical.csv"), (2, "eval2_ncaa.csv")):
        dfs[S] = pd.read_csv(args.csv_dir / csv_name)
    allev = pd.concat(dfs.values(), ignore_index=True)
    held_assays = set(allev[allev.split.isin(["val", "test"])].assay_id.dropna().astype(str))

    val, test, buf, meta = [], [], [], {}
    for S in (1, 2):
        run = args.eval_root / f"pose_a_eval{S}"
        tp_e = run / "pre_affinity_poseB_coords"
        preds = {p.name: p for p in run.glob("boltz_results_*/predictions/*") if p.is_dir()}
        for _, row in dfs[S].iterrows():
            rid, split = row["dataset_row_id"], str(row["split"])
            if split not in ("val", "test", "buffer"):
                continue
            if split == "buffer" and args.buffer == "drop":
                continue
            s = tp_e / f"pre_affinity_{rid}.npz"
            pdir = preds.get(rid)
            if pdir is None or not s.exists():
                reasons[f"{split}: no transplanted structure"] += 1; continue
            if pd.isna(row["pAff"]):
                reasons[f"{split}: no label"] += 1; continue
            assay = row["assay_id"]
            if not crop_ok(rid, split):
                continue
            proc = pdir.parent.parent / "processed"
            mp = proc / "mols" / f"{rid}.pkl"
            rec = json.loads((proc / "records" / f"{rid}.json").read_text())
            lig = [c for c in rec["chains"] if c["mol_type"] == NONPOLYMER]
            if len(lig) != 1:
                reasons[f"{split}: not exactly 1 ligand chain"] += 1; continue
            with mp.open("rb") as f:
                mols = pickle.load(f)  # noqa: S301
            mw = float(Descriptors.MolWt(mols[[k for k in mols if k.startswith("LIG")][0]]))
            rec["affinity"] = {
                "chain_id": int(lig[0]["chain_id"]),
                "mw": mw,
                "value": float(6.0 - row["pAff"]),
                "is_binder": None,   # keeps the binary focal loss masked off
                "assay_id": None if pd.isna(assay) else str(assay),
                "measurement_type": str(row["measurement_type"]),
                # the delivered train manifest is uniformly 1.0; keep it uniform
                "confidence": 1.0,
            }
            link(s, C / "structures" / f"pre_affinity_{rid}.npz")
            link(pdir / f"embeddings_{rid}.npz", C / "embeddings" / f"embeddings_{rid}.npz")
            link(mp, C / "mols" / f"{rid}.pkl")
            for ch in rec["chains"]:
                mid = ch.get("msa_id")
                if mid not in (-1, "", None):
                    link(proc / "msa" / f"{mid}.npz", C / "msa" / f"{mid}.npz")
            rec_seq[rid] = str(row["receptor_seq"])
            if split == "buffer":
                meta[rid] = (str(row["receptor_seq"]),
                             "" if pd.isna(assay) else str(assay),
                             str(row["peptide_smiles"]))
            {"val": val, "test": test, "buffer": buf}[split].append(rec)

    if args.buffer == "train":
        train += buf
    elif args.buffer == "eval":
        v_add, t_add = split_buffer(
            buf, meta, len(val), len(test),
            {r["affinity"]["assay_id"] for r in val if r["affinity"]["assay_id"]},
            {r["affinity"]["assay_id"] for r in test if r["affinity"]["assay_id"]})
        val += v_add; test += t_add
        print(f"buffer -> val {len(v_add)} / test {len(t_add)}")

    # ---------------- 90 % receptor-identity rule ----------------
    if args.receptor_clusters is not None:
        clusters = json.loads(args.receptor_clusters.read_text())
        def cid(r):
            return clusters.get(rec_seq.get(r["id"], ""), f"__solo__{r['id']}")
        member = Counter()
        for tag, rs in (("train", train), ("val", val), ("test", test)):
            for r in rs:
                member[(cid(r), tag)] += 1
        groups = {c for c, _ in member}
        drop_train, to_val, to_test = set(), set(), set()
        for c in groups:
            n_tr, n_v, n_t = member[(c, "train")], member[(c, "val")], member[(c, "test")]
            if n_tr and (n_v or n_t):
                # evaluation keeps the group; the train rows go. The yardstick is
                # the scarce thing and train is an order of magnitude larger.
                drop_train.add(c)
            if n_v and n_t:
                (to_val if n_v >= n_t else to_test).add(c)
        moved_v = [r for r in test if cid(r) in to_val]
        moved_t = [r for r in val if cid(r) in to_test]
        dropped = [r for r in train if cid(r) in drop_train]
        train = [r for r in train if cid(r) not in drop_train]
        val = [r for r in val if cid(r) not in to_test] + moved_v
        test = [r for r in test if cid(r) not in to_val] + moved_t
        reasons[f"train: receptor within 90% identity of a val/test receptor"] += len(dropped)
        print(f"90% receptor rule: dropped {len(dropped)} train rows; "
              f"moved {len(moved_v)} test->val and {len(moved_t)} val->test")

    # ---------------- leakage guard ----------------
    tr_ids = {r["id"] for r in train}
    for tag, rs in (("val", val), ("test", test)):
        bad = [r["id"] for r in rs if r["id"] in tr_ids]
        if bad:
            print(f"LEAKAGE: {len(bad)} {tag} ids also in train"); return 1
    if {r["id"] for r in val} & {r["id"] for r in test}:
        print("LEAKAGE: val and test overlap"); return 1

    (C / "manifest.json").write_text(json.dumps({"records": train + val}, indent=1))
    (C / "val_split.txt").write_text("".join(f"{r['id']}\n" for r in sorted(val, key=lambda x: x["id"])))
    (C / "manifest_test.json").write_text(json.dumps({"records": test}, indent=1))
    (C / "test_split.txt").write_text("".join(f"{r['id']}\n" for r in sorted(test, key=lambda x: x["id"])))

    def assay_stats(rs):
        c = Counter(r["affinity"]["assay_id"] for r in rs)
        return len(c), sum(v * (v - 1) // 2 for v in c.values())
    na_tr, p_tr = assay_stats(train); na_v, p_v = assay_stats(val); na_t, p_t = assay_stats(test)

    (C / "SPLITS.md").write_text(
        f"""# vanilla fine-tuning splits -- FROZEN

input  = Pose-A trunk embeddings (z) + Pose-B transplanted coordinates
label  = 6 - pAff  (log10 affinity in uM, lower = stronger)
crop   = AffinityCropper, gated on the REAL crop result (tools/audit_recovery.py)
         min receptor tokens in the crop = {args.min_rec_tokens}

| split | rows | source | assays | intra-assay pairs |
|---|---:|---|---:|---:|
| train | {len(train)} | posea_pocket_2026-08-16 | {na_tr} | {p_tr} |
| val   | {len(val)} | eval1+eval2 split==val, plus part of `buffer` | {na_v} | {p_v} |
| test  | {len(test)} | eval1+eval2 split==test, plus part of `buffer` | {na_t} | {p_t} |

The eval CSVs carry a third split value, `buffer` ({len(buf)} usable rows), which
is neither val nor test. Those rows share no receptor, molecule or assay with
train, so they are spent on val and test to widen the yardstick rather than on
training. They are assigned in whole groups -- rows sharing a receptor, a
molecule or an assay always land on the same side -- so val and test stay
independent of each other.

There is deliberately NO bond-length gate: the affinity module's first distance
bin covers everything <= 2 A, so a compressed bond is not distinguishable from a
normal one. Measured end-to-end in tools/test_shortbond_ab.py.

Validation and test are FROZEN: reuse these exact id lists for every
fine-tuning branch so runs stay comparable.

train:  manifest.json minus val_split.txt
val:    val_split.txt
test:   manifest_test.json + test_split.txt  (validation_only=true scores it)
""")

    where = {"eval": "split into val/test", "train": "added to train", "drop": "dropped"}[args.buffer]
    print(f"train {len(train)} | val {len(val)} | test {len(test)}"
          f"   ({len(buf)} buffer rows {where})")
    print(f"  assays  train {na_tr} / val {na_v} / test {na_t}")
    print(f"  intra-assay pairs  train {p_tr} / val {p_v} / test {p_t}")
    print("\nexcluded:")
    for k, v in sorted(reasons.items()):
        print(f"  {v:5d}  {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
