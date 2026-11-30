# CV results: 30% identity threshold, ligand-disjoint, core pinned (superseded arm)

Design: `data/cv/folds_periphery5.json`
- 2,919 rows (congeneric core, one indivisible 30%-identity group) pinned to training in every fold
- 1,836 rows cross-validated in 5 disjoint folds of ~367
- training pinned to exactly 3,036 rows (matches the v2 train split size)
- 0 shared chains between folds, 0 exact-ligand overlap, inner-val split by 30% components

Model weights for this arm were deleted on 2026-08-30.
Predictions are preserved in `data/cv/oof_predictions.csv` and
`data/cv/oof_predictions_scratch.csv`; training logs in `runs_cv/*.log`.

## Pooled out-of-fold (same 1,836 held-out complexes for every arm)

| arm | Pearson r |
|---|---|
| zero-shot de-leaked pretrain (no fine-tune) | 0.256 |
| molecular weight alone (control) | 0.219 |
| fine-tuned from de-leaked pretrain | **0.211**  (Spearman 0.191, RMSE 1.521, 95% CI [0.120, 0.290]) |
| trained from scratch (no pretrain) | 0.136  (Spearman 0.111, RMSE 1.607) |

Pretraining helps (0.136 -> 0.211). The fine-tuning step itself degrades the
zero-shot model (0.256 -> 0.211).

## Per fold

| fold | n | r (fine-tuned) | r (from scratch) |
|---|---|---|---|
| 0 | 368 |  0.230 | 0.248 |
| 1 | 367 |  0.274 | 0.023 |
| 2 | 367 |  0.189 | 0.141 |
| 3 | 367 | -0.008 | 0.056 |
| 4 | 367 |  0.291 | 0.254 |

## Size dependence (GlobalModel uses global_add_pool = SUM over nodes)

r(prediction, node count): zero-shot +0.264, fine-tuned +0.351.
Fine-tuning increases the model's dependence on graph size.

## Why the v2 test set scores higher (0.375)

Decomposes to 0.205 within the core and 0.209 within the periphery; 19.5% of
the v2 test set's affinity variance is explained by core-vs-periphery group
membership alone (Simpson-style between-group inflation). The CV's 0.211
matches the test periphery's 0.209 exactly.
