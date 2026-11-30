# v2 evaluation split: applying it to a machine that already has the run_003 dataset

## Summary

    python3 apply_split_v2.py --consolidated /YOUR/data/vanilla/consolidated
    # verifies only; then, if it reports OK:
    python3 apply_split_v2.py --consolidated /YOUR/data/vanilla/consolidated \
                              --paths-dir /YOUR/boltz_src/scripts/train/config_aff/paths --write

Then train with `paths=vanilla_v2` instead of `paths=vanilla`.

## What changed, and what did not

**Training data is unchanged.** The same 3156 rows, byte-identical. Only the
held-out pool (old val 1098 + old test 631 = 1729 rows) was re-partitioned:

    old:  val 1098 / test 631
    new:  val 1003 / test 726        38.7% of pool rows changed side

Nothing needs retraining because of the split itself, but any *reported*
correlation must be recomputed, and the vanilla baseline must be re-measured on
the new val half (see "baselines" below).

## Why

The old val/test boundary dealt the test half a **2nd-percentile draw** on
corr(molecular weight, affinity). Re-dealing the boundary 2000 times over the
796 pooled assays: mean -0.209, sd 0.088, 95% range [-0.374, -0.029]; the actual
old test draw was **-0.379**.

That matters because stock Boltz-2's affinity output is largely a molecular-size
readout: corr(prediction, MW) = -0.86 here, and -0.67 against peptide length in
independent end-to-end PPIKB runs. So the untuned baseline's apparent performance
tracks how well size predicts affinity in whichever subset is scored. The two old
halves disagreed on vanilla by 0.30 (test r 0.409 vs val r 0.110): same model,
same pipeline, a different deal. Neither number was representative.

## How v2 was built (rebuild_eval_split.py, seed 20260824)

  * TRAIN never touched; only already-held-out rows re-partitioned.
  * The objective reads only dataset properties: corr(MW, affinity), MW and
    affinity moments, eval1/eval2 mix, measurement-type mix, group size.
    Model predictions are never read by that script, so the split cannot have
    been tuned toward a result; the script is included for inspection.
  * Rows sharing an assay OR a receptor stay together, so the halves are
    receptor-disjoint (0 of 808) and assay-disjoint (0 of 796).

Balance achieved (pool / new val / new test):

    corr(MW, affinity)   -0.211 / -0.211 / -0.211    (old: -0.107 / -0.379)
    mean MW              1468.7 / 1468.7 / 1468.8
    sd affinity           1.578 /  1.578 /  1.580
    eval1 : eval2       61.5/38.5 / 61.5/38.5 / 61.4/38.6  (old: 65/35 vs 55/45)

eval1 (canonical) and eval2 (non-canonical) are both present in both halves at
matched proportions, so they can be reported separately from either half.

Known imbalance, to be disclosed when reporting: EC50 rows (73 in the pool, heavily group-clustered)
came out 6.6% val vs 0.8% test. Every other axis matches to three decimals.

## Baselines requiring recomputation

Any hardcoded vanilla reference tied to the old val half is now wrong. On the
source machine they moved:

    BOLTZ_BASELINE_MAE       1.8729  ->  1.7346
    BOLTZ_BASELINE_R         0.1100  ->  0.2161
    BOLTZ_BASELINE_WITHIN_R  0.169   ->  0.2231

These should be re-measured locally rather than copied, unless the dataset has
been verified identical (see CHECKSUMS.md5 and the pool check that
apply_split_v2.py performs).

## Reference numbers from the source machine

Pose-A trunk z + Pose-B transplanted coordinates (not end-to-end boltzina),
affinity head fine-tuned 50 epochs, checkpoint epoch 38:

                        overall r   size-controlled r     MAE
    NEW TEST  (n=726)
      vanilla               0.257               0.198   1.780
      fine-tuned            0.430               0.453   1.284
      delta                +0.170 CI[+0.061,+0.294]
    NEW VAL   (n=1003)
      vanilla               0.216               0.054   1.735
      fine-tuned            0.386               0.329   1.288
      delta                +0.169 CI[+0.081,+0.255]

The two halves agreeing on the delta to three decimals is the evidence the
split is no longer driving the result. Bootstraps resample assays, not rows.

## Files

    val_split_v2.txt     1003 ids
    test_split_v2.txt     726 ids
    apply_split_v2.py    verifies the local data, then rebuilds the three v2
                         manifests and the four path configs LOCALLY
    rebuild_eval_split.py  the original split builder, for provenance
    SPLITS.md            full documentation, v2 and superseded v1
    CHECKSUMS.md5        md5 of the two id lists
