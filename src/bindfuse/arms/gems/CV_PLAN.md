# Merged CV: prepared, not started

> **Superseded design note (see "Why not a balanced 5-fold partition" below):**
> a balanced 951x5 partition is achievable but NOT comparable to the v2 test
> set. The recommended design is now repeated grouped 80/20 hold-outs
> (`tools/make_holdout_draws.py`).

Purpose: estimate the correlation actually reachable on this peptide data, using
all 4,755 complexes instead of the 3,036-row train split. This is a *ceiling
estimate*, not a replacement for the v2 split result.

## Why merging is safe with respect to pretraining
The de-leak filter that built the pretraining set was run against **all** of our
receptors at once: train, val and test together, at <30% Smith-Waterman
identity. So no rearrangement of our own rows can reintroduce pretraining
leakage. Only fold-vs-fold leakage had to be solved here.

## Grouping (an indivisible group lands wholly in one fold)
1. **Receptor**: exact chain sharing, plus any chain pair reaching the identity
   threshold under the de-leak guards (identity = matches/min(len), MIN_LEN 50,
   or >=0.80 over >=10 aligned columns).
2. **Ligand**: identical canonical SMILES.
3. **Assay**: *deliberately NOT used as a grouping key.* `assay_id` is a paper
   DOI and papers span several unrelated receptors, so unioning by assay bridges
   distinct receptor families into one 2,487-complex group. Straddling assays are
   reported instead (10 of 1,212 assays, 52 rows at thr 0.30).

## The structural finding that shapes the design
The pool does not divide into five comparable parts, at any threshold:

| grouping                         | groups | largest group |
|----------------------------------|--------|---------------|
| exact receptor only              | 1094   | 460           |
| + identity >= 0.90               | 730    | 703           |
| + identity >= 0.70               | 617    | 1423          |
| + identity >= 0.30               | 363    | 2816          |

Our training half is a dense congeneric core: ~2,300 rows over ~45 receptor
identities, all interlinked. It is indivisible, so one fold is always ~60% of
the data. That is a property of the data rather than a defect, and it is the same fact
behind the earlier observation that train is 72% within-receptor SAR while
val/test are 80-86% between-receptor.

**Consequence:** report pooled out-of-fold r *and* per-fold r. Fold 3 measures
generalisation to the congeneric core; folds 0/1/2/4 measure generalisation to
diverse receptors. The pooled number alone hides the difference.

## Chosen configuration (thr 0.30, matching the pretrain de-leak)
```
 fold      n  assays  receptors  pAff mean     sd  IC50%  origin train/val/test
    0    459     238        279      5.836  1.387  29.0%  90/206/163
    1    459     217        232      6.250  1.525  29.2%  97/231/131
    2    459     246        289      6.181  1.520  12.9%  118/200/141
    3   2919     356        112      7.412  1.419  48.4%  2616/172/131
    4    459     165        182      5.926  1.393  42.7%  115/192/152
```
Verified: 0 chains shared between folds, max cross-fold receptor identity
**0.0000**, 0 assays straddling under the 0.30 grouping's own union.

Alternative already built: `data/cv/folds_thr070.json` and `folds_thr090.json`
(max cross-fold identity 0.695 / 0.896, folds 617x4 + 2286). For reference the
existing v2 split is separated at **0.88 train-vs-val / 0.89 train-vs-test**, so
thr 0.30 is far stricter than the boundary the split result is measured on.

## Inner validation
train.py early-stops on a validation Pearson. Early-stopping on the held-out
fold would leak it into model selection, so each fold carves ~10% out of its
*training* folds, group-aware (`cv_f<f>_innerval.pt`). Held-out data never
touches training or selection.

| fold | train | inner val | held out |
|------|-------|-----------|----------|
| 0 | 3862 | 434 | 459 |
| 1 | 3866 | 430 | 459 |
| 2 | 3823 | 473 | 459 |
| 3 | 1648 | 188 | 2919 |
| 4 | 3850 | 446 | 459 |

## Model copies
`models/` holds 7 bit-identical copies of the de-leaked fold-2 checkpoint
(sha256 `b006c77a37e34ece...`): five for the CV folds, one for the final
split-based fine-tune, one kept pristine as `pretrained_f2_ORIGINAL.pt`.

## To run (not yet started)
```
for f in 0 1 2 3 4; do ./run_cv.sh $f; done      # ~5 min/fold on the 5090
python tools/cv_collect.py                       # pooled + per-fold OOF r
```


---

# Why not a balanced 5-fold partition

A proper 80/20 partition **is** reachable: `tools/partition_cv_folds.py` produces
951 x 5 with no receptor split across folds. It is still the wrong instrument,
and the reason is arithmetic rather than tuning.

The obstruction: one indivisible congeneric group holds 2,919 rows (61% of the
pool), one receptor family measured across many papers. A balanced fold is 951
rows, so that group must span at least four of the five folds, putting its rows
on both sides of every boundary. Measured consequence:

| held out | shares an exact ligand with its training set | shares an assay |
|---|---|---|
| **v2 test set (what we report on)** | **2.6%** | **0.3%** |
| balanced 951x5, receptor-separated @0.90 | 45 to 64% | 47 to 70% |
| balanced 951x5, min-cut partition | 1.8 to 52.7% | 3.2 to 51.4% |
| repeated grouped 80/20 hold-outs | **0.0%** | **0.4 to 1.6%** |

A balanced partition would score *higher* than the test set for a reason that has
nothing to do with the model, the opposite of the argument it is meant to support.

## Recommended: repeated grouped 80/20 hold-outs
`tools/make_holdout_draws.py --draws 10` → `data/cv/holdout_draws.json`

Each draw holds out 947 to 950 rows (20%) assembled from whole indivisible groups
drawn from the 1,836-row periphery; the congeneric core stays in training, which
is where it also sits in the v2 split (the v2 test set is 82% periphery). Every
draw has the same size and the same difficulty as the real test set, so the
spread across draws answers directly whether the v2 boundary was a favourable one.

This is the same instrument that identified the original v2 problem: the boundary
is re-dealt many times and the actual draw located within the resulting spread.

**Limitation:** the draws are not mutually disjoint; each uses about half
of the 1,836-row periphery, so the estimates are correlated and their spread is a
fair picture of boundary-to-boundary variation but not of ten independent
experiments. Disjoint 20% hold-outs at this difficulty are impossible: five of
them would tile the whole pool, which is the partition that was just ruled out.

The strict grouped 5-fold partition (`folds_thr030.json`, folds 459x4 + 2919,
0% ligand overlap) remains available as a secondary number, at the cost of
unequal folds and unequal training-set sizes.

---

# Final design: disjoint 5-fold over the periphery

`tools/build_periphery_folds.py` → `data/cv/folds_periphery5.json`

A genuine 5-fold cross-validation, grouped by receptor similarity **and** ligand,
folds disjoint and equal, every held-out row evaluated exactly once.

| fold | held out | train | receptors | assays | ligand in train | assay in train |
|------|----------|-------|-----------|--------|-----------------|----------------|
| 0 | 368 | 4387 | 233 | 199 | **0.0%** | 2.7% |
| 1 | 367 | 4388 | 166 | 150 | **0.0%** | 0.8% |
| 2 | 367 | 4388 | 235 | 208 | **0.0%** | 1.1% |
| 3 | 367 | 4388 | 161 | 155 | **0.0%** | 1.6% |
| 4 | 367 | 4388 | 187 | 154 | **0.0%** | 1.6% |

Verified independently on the materialised datasets: 0 receptor chains shared
between folds, max cross-fold receptor identity **0.0000**, 0 exact-ligand
overlap. Pooled out-of-fold evaluation set: **1,836 rows**, 2.5x the v2 test
set, and cleaner than it (v2 test: 2.6% ligand, 0.3% assay).

## Why the core is pinned to training
One group holds 2,919 rows (61%): one receptor family across many papers, welded
together by peptides recurring across its members (60% of all rows share a ligand
with a different receptor unit). Forcing it into balanced folds was implemented
and measured, not assumed: `tools/partition_cv_folds.py`, a balanced k-way
min-cut with ligand as the cut cost, 8 restarts with move and swap refinement:

| fold | n | receptors | ligand also in training |
|------|-----|-----------|-------------------------|
| 0 | 951 | 15 | 87.6% |
| 2 | 951 | 17 | 75.4% |
| 3 | 951 | 344 | 38.0% |
| 1 | 951 | 362 | 14.0% |
| 4 | 951 | 356 | 0.0% |
| **pooled** | 4755 | | **43.0%** |

Folds 0 and 2 hold 951 rows across 15 and 17 receptors: the core sliced up, its
slices mutually contaminated by construction. That is the ceiling for a balanced
partition, so the core is pinned instead.

**Cost:** the core is never evaluated. It is a redundant block
that cannot be held out without leaking into itself. The v2 test set is 82%
periphery, so what this CV measures is what the reported test number measures.

## To run (not yet started)
```
for f in 0 1 2 3 4; do ./run_cv.sh $f; done      # ~5 min/fold
python tools/cv_collect.py                        # pooled + per-fold OOF r
```

---

# Ready to run: size-matched 5-fold CV

Purpose: show the v2 test result is not an artefact of one favourable
train/test boundary, by varying **both** the training data and the held-out data.

## Per fold

| fold | train | = core | + periphery | inner val | held out | rotating |
|------|-------|--------|-------------|-----------|----------|----------|
| 0 | 3036 | 1878 | 1158 | 310 | 368 | 38% |
| 1 | 3036 | 1872 | 1164 | 305 | 367 | 38% |
| 2 | 3036 | 1873 | 1163 | 306 | 367 | 38% |
| 3 | 3036 | 1871 | 1165 | 304 | 367 | 38% |
| 4 | 3036 | 1900 | 1136 | 333 | 367 | 37% |

Training is **exactly 3,036 every fold** (the size of the v2 train split), so
the CV numbers and the reported test number describe models trained on equal
amounts of data. About 38% of the training set rotates between folds, against
14% for a strictly composition-matched design: both training and held-out data
change, so the result speaks to generalisation and not only to the choice of
boundary.

The core block is drawn once from a seeded permutation and reused, so it is a
stable baseline rather than a fifth source of variance. Roughly half of the
2,919-row core is used per fold.

## Pre-flight (gates the launcher, shares no code with the builders)
```
 fold  train  inner  held  chains   maxID   ligand   assay
    0   3036    310   368       0  0.0000        0      10
    1   3036    305   367       0  0.0000        0       3
    2   3036    306   367       0  0.0000        0       4
    3   3036    304   367       0  0.0000        0       6
    4   3036    333   367       0  0.0000        0       6
pooled out-of-fold set: 1836 complexes, disjoint     PRE-FLIGHT: PASS
```
No receptor chain of a held-out fold appears in its training set, nothing
reaches 30% identity to it, and no held-out complex shares an exact ligand with
training. Residual assay overlap 0.8-2.7%, against 0.3% for the v2 test set.

## Pipeline verified
2-epoch smoke test on fold 0: explicit validation set honoured (internal
StratifiedKFold bypassed), 3,036 train / 310 val loaded, pretrained checkpoint
`models/pretrain_copy_cv0.pt` loaded, checkpoints written. The pretrained model's
zero-shot Pearson before any fine-tuning was 0.233 (train) / 0.298 (inner val).

## Run
```
./run_all_cv.sh          # pre-flight, then 5 folds, then scoring (~30 min)
```
W&B project `gems-peptide-cv5` (credentials present in ~/.netrc), one run per
fold named `GEMS18d_cv_f<0-4>`. Scoring: `tools/cv_collect.py` writes
`data/cv/oof_predictions.csv` and reports pooled + per-fold out-of-fold r.

## What the result will and will not license
Supports: "the reported test performance holds across the non-redundant portion
of our dataset and is not an artefact of the particular train/test boundary."
Does not support: generalisation to peptides beyond this pool: that needs an
external set. The CV also trains at a 61:39 core:periphery mix against the v2
split's 86:14, so it corroborates the *result*, not the exact *model*.
