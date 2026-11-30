# Every count in the thesis, and where it comes from

The thesis quotes several different row counts for what is, underneath, one dataset. They
are not inconsistent: each arm drops the rows it cannot represent under its own input
format. This page maps each printed number to the file that produces it.

`reproduce/check_splits.py` asserts the §3.6 split, every arm's test *n*, the PLM's
validation *n* and the fusion arena (995 / 675); `reproduce/check_thesis.py` asserts the
CPSet, PPIKB and Table 4.2 counts and runs the table scripts, most of which assert their
own *n*. Files
marked *(not released)* are run-side files on the machine that produced the number; they
are named so the number can be traced, not because a reader can open them.

## The split

One canonical evaluation split, in `data/splits/dataset.csv` (built by
`tools/build_dataset_table.py`): one row per validation or test datapoint, 1,729 in all,
keyed by `id`. Training rows are not in it. Membership is four 0/1 columns, not four
separate files:

```python
df[(df.in_vanilla == 1) & (df.split == "val")]    # 1,003
df[(df.in_residue == 1) & (df.split == "test")]   #   683
df[(df.in_gems == 1)    & (df.split == "val")]    # 1,001
df[(df.in_plm == 1)     & (df.split == "test")]   #   446
```

## Training rows: 3,314 vs 3,234 vs 3,156

Three stages of one pipeline, not three datasets.

| n | stage | source |
|---:|---|---|
| 3,314 | the shared split as built (§3.6) | `sprint/final/train_residue.csv` *(not released)* |
| 3,312 | after Pose A folding, 2 rows lost | `posea_pocket/consolidated/README_DATA_PREP.md` *(not released)* |
| 3,234 | the residue arm's own train half (Table A.3) | `src/bindfuse/arms/residue/SPLIT_V2.md` |
| 3,156 | the vanilla arm's manifest (Table A.3) | `manifest_v2.json` (4,159 records) − `val_split_v2.txt` (1,003) *(neither released)* |

## Test rows: 726 / 744 / 718 / 683 / 675 / 446 / 613 / 605

| n | who | why it differs |
|---:|---|---|
| 726 | the shared split (§3.6) | the starting point |
| 744 | vanilla arm | 4,903 embeddings − 4,159 manifest records |
| 718 | GEMS (§3.10) | rows whose Pose B geometry gave unphysical bond lengths are dropped |
| 683 | residue arm (Table 4.3) | `test_split_v2.txt` *(not released)* |
| 675 | the fusion arena (§3.11, §4.8, Table 4.5) | rows GEMS *and* both Boltz-2 arms could predict; also §3.9's denominator for the PLM's 446 |
| 446 | PLM arm (§3.9, Table 4.4) | only canonical sequences; NCAA rows have no representable input |
| 613 | Table 4.3, filtered | 683 − 70 rows with `val_cluster_shared == 1` in `data/predictions/residue/per_complex_test.csv` |
| 605 | Figure 4.7 (d to f), filtered fusion | 675 − 70: the fusion arena restricted to `val_cluster_shared == 0`; not asserted |

## Validation rows: 1,003 / 1,001 / 997 / 995 / 617

| n | who |
|---:|---|
| 1,003 | shared split, and the vanilla arm |
| 1,001 | GEMS |
| 997 | residue arm (`src/bindfuse/arms/residue/SPLIT_V2.md`) |
| 995 | the fusion: §3.11 defines it as the rows GEMS *and* both Boltz-2 arms could predict |
| 617 | PLM arm, canonical only |

## `train_canonical_plm.csv` has 1,765 rows, but §3.6 says 1,742

1,765 is the **pool**. The PLM arm's own split file, `data/train.jsonl`, holds exactly
1,742, matching §3.6 and Table 4.4. The 23-row difference is the arm's own filter.
Neither file is released.

Table A.6's 2,805 is the whole canonical pool under 5-fold cross-validation:
`data/predictions/plm/cv_pooled_predictions.csv` holds exactly 2,805 out-of-fold rows,
561 per fold.

## PPIKB Pose C: 577

Table A.2's bins sum to 577 twice over (90 + 246 + 174 + 67; 52 + 525). That is
`ppikb_affinity_predictions.csv` filtered to `status == 'OK'`. The full file carries the
chain-selection reject codes `CHAIN_SOURCE_CONFLICT` (81 rows) and `NO_PEPTIDE_MATCH`
(191), which are excluded.

## CPSet: 147 / 136 / 116 / 86 / 85 / 99

| n | what |
|---:|---|
| 147 | rows in `poseA_cpset_results_147.csv` *(not released)*; also `data/cpset/smiles_results.csv` rows with `status == "OK"` |
| 136 | scored; 11 failed, listed in `poseA_failures_11.csv` *(not released)*. Table A.1's Pose A track |
| 116 | Table A.1's Pose B track |
| 86 / 86 / 85 | Table 4.1: the subset with a deposited structure to compare against, under the three folding conditions |
| 99 | Table A.1's CPSet Pose C crystal-pose track |

Table 4.1's plain Pose A column is not reproducible from a released file: it needs the
`np_*` columns, and that condition's results table was not retained. The surviving input
to it is `data/cpset/nopocket_input.csv` (130 rows).

## Table 4.2 strata: 1,524 / 1,119 / 595 / 466 / 425 / 343 / 115

All seven strata reproduce exactly, and all 35 Spearman values with them
(`reproduce/table_4_2.py`). The sweep runs on `centroid_distance_paired_A`; see
`docs/table_4_2.md` for why the raw column gives 427 instead of 466.

## "Size-controlled r" is defined differently in different tables

Both definitions residualise the prediction and the label on a size variable, then
correlate what is left. They do not use the same variable:

| table | control | verified |
|---|---|---|
| Table 4.3 (residue arm) | raw `mw` | 4/4 values exact |
| Table 4.4 (PLM arm) | `log10(mw)` | 6/6 values exact |

Using raw `mw` for Table 4.4 gives values about 0.02 low across every row; using
`log10(mw)` reproduces all six. The difference is real, not rounding.

`bindfuse.stats` exposes both as `size_controlled` and `size_controlled_log`.

## Table 4.4 rows are prediction-averaged ensembles, not metric averages

Where a configuration was run with three seeds, the published value is the metric of the
**averaged prediction**: average `pred_s0`, `pred_s1`, `pred_s2` per row first, then
correlate. That is not the same as averaging the three seeds' correlations, and the
difference is large enough to matter.

For ConvBERT-PAD, PPI-only, from the pipeline's own `scores_convbert_ppi_only.json`:

| quantity | json key | val | test |
|---|---|---|---|
| **published (Table 4.4)** | `seed_mean_pred` | **0.3288 → +0.329** | **0.1815 → +0.182** |
| mean of the per-seed metrics | `seed_mean` | 0.3106 → +0.311 | 0.1696 → +0.170 |
| seed 0 alone | `per_seed[0]` | 0.3304 → +0.330 | 0.1780 → +0.178 |

The misleading key is `seed_mean`, not seed 0: a key with that name exists in the same files and is
wrong by 0.018 / 0.012.

**Which rows have seeds is not an architecture split.** All three ConvBERT rows do, and so
do two of the three Ankh2 rows, including `pep_only`, the selected configuration that
feeds the fusion. Only `ankh_ppi_only` is single-seed. `bindfuse`'s `predictions()` helper
detects `pred_*_s{0,1,2}` columns rather than branching on architecture, so it is correct
for all six rows.

The two architectures' score files also name the same quantity differently: Ankh2 files use
`ensemble`, ConvBERT files use `seed_mean_pred` and have no `ensemble` key.

## Independent confirmation of the log10 size control

`scores_ankh_*.json` records `size_ctrl_r` for the `ensemble` prediction as
0.12309 / 0.23386 / 0.30856 across ppi_only / ppi_ft / pep_only, which is Table 4.4's
size-controlled column exactly. The original pipeline's own output confirms the
`log10(mw)` definition independently of the reimplementation here.
