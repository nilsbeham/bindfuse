# Verification coverage

What `reproduce/check_thesis.py` actually asserts, table by table, and what it
does not. Gaps in coverage are listed below, each with its reason.

Run `python3 reproduce/check_thesis.py` from the repository root. It needs the
standard library and nothing else, and exits non-zero on any mismatch.

## Two tiers of claim

**Tier 1: arithmetic from released predictions.** Every check in `reproduce/`
recomputes a published statistic from the prediction CSVs in `data/`. This rules
out arithmetic errors, wrong filters, mis-stated *n*, and selection on the test
set. It is what the checks prove.

**Tier 2: the predictions came from the released weights.** Not checked by
anything in `reproduce/`: no checkpoint is loaded and no forward pass is run, which
is why the checks need only a laptop. It has now been done separately, on the
machines that hold the weights; see **`docs/RESCORE.md`**. Three of the four arms
re-score from their checkpoints and match the shipped CSVs, the residue arm
bit-exactly across all 683 rows. The vanilla arm reproduces only within its own
run-to-run variance: two fresh passes differ from each other by as much as either
differs from the shipped file, and every published statistic survives. That page also
records which weight set the released predictions used (EMA, not raw; the raw path
misses by 0.586) and what happens when the neighbouring checkpoint is scored instead
(a plausible-looking wrong answer).

## Asserted

| Thesis object | Script | What is compared |
| --- | --- | --- |
| Section 3.6 split sizes (1,003 / 726) | `check_splits.py` | union of the four arms' evaluated rows, plus each arm's own *n* and the fusion arena |
| Table 4.1 | `table_4_1.py` | CPSet centroid distance and RMSD per folding condition |
| Table 4.2 | `table_4_2.py` | Spearman ρ, structural confidence vs experimental ΔG |
| Table 4.3 | `table_4_3.py` | residue arm, four checkpoints, n = 683 and the n = 613 filtered subset |
| Table 4.4 | `table_4_4.py` | PLM arm, two architectures × three pretraining strategies, validation and test |
| Table 4.5 (headline) | `table_4_5.py` | four-model de-biased-mean fusion, r = +0.573, MAE 1.46 kcal/mol, and each arm alone |
| Figure 4.7 (a), (b) | `figure_4_7.py` | the de-biased mean's Spearman rho and both statistics of the two-least-squares combiner, via `fusion/peptide_ensemble.py` |
| Table 4.5, last row | `table_4_5_interface.py` | the interface-and-size-controlled correlation, +0.147 untuned and +0.375 fine-tuned, against a **reconstructed** interface-residue count (see below) |
| Table 4.5 (both columns) | `table_4_5_untuned.py` | untuned and fine-tuned fusion: test r, MAE, R², spread ratio, MW-controlled r (10 of 12 printed values; the ligand-count + interface-controlled row is not asserted, see below) |
| Table A.2 | `table_a2.py` | PPIKB Pose C stratified by peptide length and topology |
| Table A.10 | `table_a10.py` | all five GEMS fine-tuning seeds, validation and test, plus the caption's own rank-agreement claim |
| Table A.11 | `table_a11.py` | all six pairwise correlations between the fused models |
| Table A.13 | `table_a13.py` | all nine untuned baselines on the fusion arena |
| Section 4.5 / 4.7 checkpoint choice | `check_selection.py` | that the reported GEMS seed, residue epoch and vanilla epoch are each the validation arg-max |
| `provenance/` divergence | `check_provenance.py` | that the frozen import closure still differs from `src/` only where documented |
| Row counts | `check_thesis.py` | the dataset sizes quoted in Chapter 3 |

## Not asserted, and why

| Thesis object | Why not |
| --- | --- |
| Tables A.12, A.14 | Both split on a **cyclic flag** over the fusion arena and partial out the interface-residue count. The cyclic flag is now released (`cyclic_flag` in `dataset.csv`) and the interface count is reconstructed (see the asserted table), so these are no longer blocked on missing columns; the per-stratum values themselves are simply not yet scripted. |
| Tables A.7, A.8, A.9 | Per-fold GEMS pretraining and strategy-comparison results. The per-fold prediction files were not retained; only the pooled outputs in `data/predictions/gems/` survive. |
| Table A.5 | PPISeq reproduction. The comparison table ships as `src/bindfuse/arms/plm/ppiseq_repro/`, but the published side of the comparison is a third party's number, not ours to recompute. |
| Table A.6 | PLM 5-fold cross-validation. `data/predictions/plm/CV_SUMMARY.txt` and the pooled predictions ship, and `arms/plm/tools/summarize_cv.py` regenerates them, but its bootstrap CI does not match the interval printed in the thesis: pooled raw *r* [+0.3702, +0.6310] in `CV_SUMMARY.txt` against a printed [+0.368, +0.632]. |
| Tables A.1, A.3, A.4 | Presentational re-cuts of data already asserted elsewhere (A.1 of Table 4.2's arena, A.3 of the split sizes, A.4 of Tables 4.3 and 4.5). Adding checks here would restate passing assertions rather than add coverage. |
| Figures 4.1 to 4.6; Figure 4.7 (c) to (f) | Scatter and curve plots of series that are themselves asserted. `data/selection/*_val_by_epoch.csv` is the series behind Figure 4.6 and is checked by `check_selection.py`. Of Figure 4.7, panels (a) and (b) are now asserted by `figure_4_7.py`; panel (c) is the MLP combiner, which trains with Adam and selects hyperparameters by cross-validation, so a fixed expected value would assert the environment rather than the method; panels (d) to (f) use the filtered subset (n = 605) whose membership is in no released file. No figure is checked pixel-wise. |

## What a failure means

Every script exits 1 if any value mismatches, and prints both numbers for each
one. A failure means the released file and the thesis disagree, not that a
tolerance is tight. Correlations are compared at 5e-4 or 6e-4, the fused MAE and
Table A.10's rank-agreement claim at 5e-3, and Tables 4.1 and 4.2 and all counts
exactly.

## The one reconstructed covariate

`table_4_5_interface.py` is the only check that does not recompute from a released file
alone. The thesis's interface-residue count was not retained anywhere, so
`tools/interface_counts.py` rebuilds it from the 675 predicted evaluation structures: a
receptor residue counts as interfacial when any heavy atom lies within the cutoff of any
peptide heavy atom.

Two things follow from that, and both matter when reading the result.

**The original definition is unknown.** Cutoff, atom selection and hydrogen handling were
never recorded, so this is a reconstruction and the check asserts a tolerance of 0.025 rather
than equality. At 5 A it lands within 0.011 of both published values, and at 4 A within
0.011; at 8 A the untuned row drifts to +0.176 and fails, which is expected, since an 8 A
shell describes a neighbourhood rather than a contact surface. The conclusion the row carries,
that the fine-tuned fusion keeps a clear positive correlation once size is removed while the
untuned fusion mostly does not, holds at every cutoff tried.

**The structures it derives from are released.** The main data release holds the 3,314
*training* Pose B structures; the 675 *evaluation* structures this column is computed on are
published separately at
[`poses_eval/`](https://huggingface.co/datasets/nilsbeham/bindfuse-data/tree/main/poses_eval),
144 MB, with per-file checksums. So `interface_counts_test.csv` can be regenerated from
public files by anyone:

```bash
tar xf poseB_eval_cifs.tar -C eval_cifs/
python tools/interface_counts.py --cif-dir eval_cifs --out data/structure/interface_counts_test.csv
python reproduce/table_4_5_interface.py
```

That makes this check as self-contained as the rest, with the one difference that it needs a
144 MB download where the others need none.
