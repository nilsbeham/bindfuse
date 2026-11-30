#!/usr/bin/env python3
"""build_plm_dataset_v2.py -- PLM dataset on trex's v2 evaluation split, canonical only.

Supersedes `build_plm_dataset.py` from ppiseq_phase2_2026-08-21. Three things
changed and each one changes a number, so none of the v1 PLM results transfer.

1. THE SPLIT IS trex's v2 LISTS, TAKEN WHOLE.
   v1 read the CSV `split` column and patched it against the Boltz lists, but
   deliberately left the 151 `buffer` rows out of evaluation. v2 re-partitioned
   the entire held-out pool (old val 1098 + old test 631 = 1729 rows, the same
   1729) and promotes most of `buffer` into it, so the CSV column can no longer
   be repaired -- it has to be ignored. The id lists are authoritative:

       incoming/handoff_split_v2/{val,test}_split_v2.txt   1003 / 726 ids

   Why v2 exists at all: the v1 boundary dealt test a 2nd-percentile draw on
   corr(MW, affinity), the axis a size-reading model scores on, and the two
   halves disagreed by 0.30 on the same model. v2 matches that correlation to
   three decimals across both halves.

2. CANONICAL ONLY, and it costs nothing here.
   The tokenizers have no symbol for a non-canonical residue, so an eval2 row
   would silently degrade to a wrong sequence rather than fail. Intersecting the
   v2 lists with eval1_canonical gives val 617 / test 446.

   Worth stating because it was NOT true under v1: those 1063 rows are exactly
   the canonical rows in the residue arm's own v2 lists -- 0 difference on both
   halves. The 49 rows the Boltz build cannot produce are all flag_ncaa=1, so
   they were never candidates here. **Every PLM evaluation row is scorable by
   the Boltz arms**, which means the v1 `--move-plm-only` machinery (118 dead
   rows moved into training) is a no-op under v2 and is gone.

3. THE >=90% RECEPTOR-CLUSTER LEAK ROWS ARE DROPPED, where v1 kept them.
   23 of the 1765 train rows share a receptor cluster with a v2 eval row.
   v1 kept its 34 equivalents on the argument that our peptide data is scarce.
   That argument is weaker now: 1.3% is a smaller price, the Boltz arms drop
   theirs under the same policy (7 rows, dropped_identity_leak_v2.txt), and the
   three arms get fused by an MLP trained on val -- so a receptor-familiarity
   tilt that exists in one arm and not the others biases the fusion weights,
   not just one column of the table. Pass --keep-leak to reproduce v1 behaviour.

   Clustering comes from tools/receptor_clusters_plm.py, NOT the shipped
   `seq_cluster_90` column -- that column clusters PEPTIDES, and using it would
   remove the wrong rows and leave the real leak in place.

Writes train/val/test JSONL, each row {id, ligand, receptor, affinity, assay_id,
n_tok}. `affinity` is pAff, already on PPISeq's pKd scale -- do NOT run their
label transform over it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

CSVDIR = Path("/home/nilsbeham/Desktop/Training Data/sprint/final")
SPLITDIR = Path("/home/nilsbeham/boltz_residue_finetune_2026-08-20/incoming/handoff_split_v2")
BOLTZDIR = Path("/home/nilsbeham/boltz_residue_finetune_2026-08-20/data/residue/consolidated")
HERE = Path(__file__).parent
MAXLEN = 2000   # ppiseq `max_length`; longer receptors get truncated by the tokenizer


def _ids(p: Path) -> set[str]:
    return {x.strip() for x in p.read_text().split() if x.strip()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters", type=Path, default=HERE / "data/receptor_clusters_90.json")
    ap.add_argument("--out", type=Path, default=HERE / "data")
    ap.add_argument("--keep-leak", action="store_true",
                    help="reproduce v1: keep the 23 train rows that share a >=90%% "
                         "receptor cluster with a v2 evaluation row")
    a = ap.parse_args()

    v2val, v2test = _ids(SPLITDIR / "val_split_v2.txt"), _ids(SPLITDIR / "test_split_v2.txt")
    assert not (v2val & v2test), "trex v2 lists straddle"
    print(f"trex v2 lists: val {len(v2val)}  test {len(v2test)}")

    e1 = pd.read_csv(CSVDIR / "eval1_canonical.csv")
    tr = pd.read_csv(CSVDIR / "train_canonical_plm.csv")
    assert (e1.is_canonical == 1).all() and (tr.is_canonical == 1).all()

    val = e1[e1.dataset_row_id.isin(v2val)].copy()
    test = e1[e1.dataset_row_id.isin(v2test)].copy()
    print(f"canonical slice: val {len(val)}  test {len(test)}   "
          f"(non-canonical v2 rows dropped: {len(v2val)-len(val)} val, "
          f"{len(v2test)-len(test)} test)")

    # The residue arm's own v2 lists must agree row-for-row on the canonical rows,
    # or the two arms are not scoring the same evaluation set and cannot be stacked.
    bv, bt = _ids(BOLTZDIR / "val_split_v2.txt"), _ids(BOLTZDIR / "test_split_v2.txt")
    assert set(val.dataset_row_id) == bv & set(e1.dataset_row_id), "val disagrees with residue arm"
    assert set(test.dataset_row_id) == bt & set(e1.dataset_row_id), "test disagrees with residue arm"
    print("  verified: identical to the residue arm's canonical v2 val/test")

    clusters: dict[str, str] = json.loads(a.clusters.read_text())
    unmapped_eval = sum(1 for s in set(val.receptor_seq) | set(test.receptor_seq)
                        if s not in clusters)
    eval_clusters = {clusters[s] for s in set(val.receptor_seq) | set(test.receptor_seq)
                     if s in clusters}
    tr["cluster"] = tr.receptor_seq.map(clusters.get)
    unmapped_train = int(tr.cluster.isna().sum())
    leak = tr.cluster.isin(eval_clusters)

    print(f"train pool {len(tr)}   eval receptor clusters {len(eval_clusters)}")
    print(f"  >=90% receptor-cluster leak: {int(leak.sum())} rows across "
          f"{tr[leak].cluster.nunique()} clusters -- "
          f"{'KEPT (--keep-leak)' if a.keep_leak else 'DROPPED'}")
    if unmapped_eval or unmapped_train:
        # An unmapped receptor is KEPT and could still be >=90% identical to an
        # eval receptor. Loud, not silent.
        print(f"  WARNING unmapped receptors: eval {unmapped_eval}, train "
              f"{unmapped_train} -- re-run tools/receptor_clusters_plm.py")
    kept = tr.copy() if a.keep_leak else tr[~leak].copy()
    if not a.keep_leak:
        (a.out / "dropped_identity_leak_v2.txt").write_text(
            "".join(f"{i}\n" for i in sorted(tr[leak].dataset_row_id)))
    print(f"  train {len(tr)} -> {len(kept)}")

    ev_ids = set(val.dataset_row_id) | set(test.dataset_row_id)
    assert not (set(kept.dataset_row_id) & ev_ids), "row-id leak"
    shared = set(kept.receptor_seq) & (set(val.receptor_seq) | set(test.receptor_seq))
    if a.keep_leak:
        print(f"  note: {len(shared)} receptor sequences appear in both train and eval")
    else:
        assert not shared, "exact receptor-seq leak survived the cluster drop"
    assert not (set(val.receptor_seq) & set(test.receptor_seq)), "val/test share a receptor"

    a.out.mkdir(parents=True, exist_ok=True)
    for name, df in (("train", kept), ("val", val), ("test", test)):
        recs = []
        for r in df.itertuples():
            pep, rec = str(r.peptide_seq).strip(), str(r.receptor_seq).strip()
            if not pep or not rec or pd.isna(r.pAff):
                continue
            recs.append(dict(id=r.dataset_row_id, ligand=pep, receptor=rec,
                             affinity=float(r.pAff), assay_id=str(r.assay_id),
                             n_tok=len(pep) + min(len(rec), MAXLEN)))
        p = a.out / f"{name}.jsonl"
        p.write_text("".join(json.dumps(x) + "\n" for x in recs))
        L = pd.Series([x["n_tok"] for x in recs])
        over = sum(1 for x in recs if len(x["receptor"]) > MAXLEN)
        n_multi = sum(v for v in pd.Series([x["assay_id"] for x in recs]
                                           ).value_counts().values if v > 1)
        print(f"  {name:5s} {len(recs):5d} rows -> {p.name}   "
              f"assays {len({x['assay_id'] for x in recs})}   "
              f"{n_multi} rows in multi-row assays   "
              f"tokens med {int(L.median())} max {int(L.max())}   "
              f"{over} receptors truncated at {MAXLEN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
