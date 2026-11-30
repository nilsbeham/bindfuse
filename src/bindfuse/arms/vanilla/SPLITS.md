# vanilla fine-tuning splits

input  = Pose-A trunk embeddings (z) + Pose-B transplanted coordinates
label  = 6 - pAff  (log10 affinity in uM, lower = stronger)
crop   = AffinityCropper, gated on the REAL crop result (tools/audit_recovery.py)
         min receptor tokens in the crop = 1

## Current: v2, rebuilt 2026-08-24  (the split in use)

| split | rows | assays | receptors | file |
|---|---:|---:|---:|---|
| train | 3156 | 430 | 286 | manifest_v2.json minus val_split_v2.txt |
| val   | 1003 | 473 | -   | val_split_v2.txt  + manifest_val_v2.json |
| test  |  726 | 323 | -   | test_split_v2.txt + manifest_test_v2.json |

Train is unchanged from v1: the same 3156 rows. Only the held-out pool
(old val + old test = 1729 rows) was re-partitioned. 38.7% of pool rows
changed side.

Path configs: `paths=vanilla_v2` (train), `paths=vanilla_val_v2`,
`paths=vanilla_test_v2` (both with `+validation_only=true`),
`paths=vanilla_trainasval_v2` (score the training set).

`manifest_v2.json` = 3156 train + 1003 new val. It is required for training:
287 of the new val rows live in manifest_test.json, so plain manifest.json
cannot express the new boundary.

### Why v1 was replaced

The frozen v1 boundary dealt test a **2nd-percentile draw** on
corr(molecular weight, affinity). Re-dealing the boundary 2000 times over the
796 pooled assays: mean -0.209, sd 0.088, 95% range [-0.374, -0.029]; the
actual v1 test draw was **-0.379**.

That axis is what the untuned Boltz-2 affinity head reads (corr(prediction, MW)
= -0.86), so the two v1 halves disagreed on vanilla by 0.30: test r 0.409 vs
val r 0.110, same model, same pipeline. Neither was representative.

### How v2 was built: tools/rebuild_eval_split.py, seed 20260824

* TRAIN never touched; only already-held-out rows re-partitioned.
* Objective uses only dataset properties: corr(MW, affinity), MW and affinity
  moments, eval1/eval2 mix, measurement-type mix, group size. Model predictions
  are never read by that script, so the split cannot have been tuned toward a
  result.
* Rows sharing an assay OR a receptor stay together. The halves are
  receptor-disjoint (0 of 808 shared) and assay-disjoint (0 of 796 shared).

Balance (pool / new val / new test):

    corr(MW, affinity)   -0.211 / -0.211 / -0.211    (v1: -0.107 / -0.379)
    mean MW              1468.7 / 1468.7 / 1468.8
    sd affinity           1.578 /  1.578 /  1.580
    eval1 : eval2       61.5/38.5 / 61.5/38.5 / 61.4/38.6  (v1: 65/35 vs 55/45)

eval1 (canonical) and eval2 (non-canonical) are both present in both halves at
matched proportions, so canonical and non-canonical can be reported separately
from either half.

Known imbalance, to be disclosed when reporting: EC50 rows (73 in the pool, heavily
group-clustered) came out 6.6% val vs 0.8% test. Every other axis matches to
three decimals.

## Superseded: v1, frozen 2026-08  (kept for reproducibility only)

| split | rows | source | assays | intra-assay pairs |
|---|---:|---|---:|---:|
| train | 3156 | posea_pocket_2026-08-16 | 430 | 46488 |
| val   | 1098 | eval1+eval2 split==val, plus part of `buffer` | 588 | 3006 |
| test  |  631 | eval1+eval2 split==test, plus part of `buffer` | 216 | 3646 |

Files: val_split.txt, test_split.txt, manifest.json, manifest_test.json.
Path configs paths=vanilla / paths=vanilla_test are marked SUPERSEDED in their
headers. Run 1 (W&B y21jzssi) used these; do not reuse them for new work.

The eval CSVs carry a third split value, `buffer` (251 usable rows), which is
neither val nor test. Those rows share no receptor, molecule or assay with
train, so they are spent on val and test to widen the yardstick rather than on
training.

There is deliberately no bond-length gate: the affinity module's first distance
bin covers everything <= 2 A, so a compressed bond is not distinguishable from
a normal one. Measured end-to-end in tools/test_shortbond_ab.py.
