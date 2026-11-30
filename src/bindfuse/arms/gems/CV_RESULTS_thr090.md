# CV results: 90% identity threshold, ligand-disjoint, core pinned ("Option A")

Design: `data/cv/folds_periphery5_thr090.json`, datasets `data/cv/datasets_thr090/`
- 2,286 rows (congeneric core at 90%) pinned to training in every fold
- 2,469 rows cross-validated in 5 disjoint folds of ~493, ~200 receptors each
- training pinned to exactly 3,036 rows (v2 train split size); 55% rotates per fold
- 0 shared chains, max cross-fold identity 0.8958, 0 exact-ligand overlap
- inner-val split by the SAME 90% components (max innerID 0.8958)
- Boltz-2 uses a 90% threshold; this arm is reported alongside the strict 30%
  arm (`CV_RESULTS_thr030.md`), never instead of it.

## Pooled out-of-fold (same 2,469 complexes for every arm)

| arm | Pearson r |
|---|---|
| molecular weight alone (control) | 0.143 |
| zero-shot de-leaked pretrain (no fine-tune) | 0.292 |
| **fine-tuned from de-leaked pretrain** | **0.402**  (Spearman 0.409, RMSE 1.511) |
| trained from scratch (no pretrain) | 0.385  (Spearman 0.394, RMSE 1.506) |
| shrink-perturb init (lam=0.5, sigma=0.02*std) | 0.308  (Spearman 0.319, RMSE 1.619) |

Assay-clustered bootstrap (2,000 resamples, paired):
  fine-tuned   0.4024  95% CI [0.342, 0.460]
  from scratch 0.3854  95% CI [0.322, 0.445]
  DIFFERENCE   +0.017  95% CI [-0.031, +0.064]   P(finetuned > scratch) = 0.76

**The de-leaked PDBbind pretrain contributes nothing measurable at the 90%
threshold.** At 30% it did (0.136 -> 0.211). Interpretation: when held-out
receptors are wholly unrelated to training (cv30), the PDBbind prior is the only
source of signal and it helps; at 90% there is enough related in-domain peptide
data that the model learns the same thing from our data alone, and the prior is
redundant. Within-family, from-scratch is marginally better (0.175 vs 0.166).


## Per fold (fine-tuned)

| fold | n | r | r by origin split (train / val / test) |
|---|---|---|---|
| 0 | 493 | 0.432 | 0.426(263)  0.221(147)  0.188(83) |
| 1 | 494 | 0.515 | 0.710(150)  0.435(217)  0.198(127) |
| 2 | 494 | 0.379 | 0.084(144)  0.445(168)  0.488(182) |
| 3 | 494 | 0.406 | -0.054(80)  0.237(247)  0.659(167) |
| 4 | 494 | 0.245 | 0.361(113)  0.248(222)  0.294(159) |

## What the 0.402 measures

The gain over the 30% arm is not receptor familiarity. Splitting the held-out
rows by their best identity to their own fold's training set:

| held-out subset | n | fine-tuned | zero-shot |
|---|---|---|---|
| has a >=30% relative in train | 1,362 | 0.401 | 0.257 |
| NO relative >=30% in train | 1,107 | 0.376 | 0.327 |
| best id 0.30-0.50 | 941 | 0.437 | 0.280 |
| best id 0.50-0.70 | 162 | 0.396 | 0.344 |
| best id 0.70-0.90 | 259 | 0.117 | 0.037 |

Rows with a close relative in training do no better than rows with none, and the
most-familiar bucket is the worst. The model is not memorising receptors.

Between/within decomposition over 30%-identity receptor groups:

| | cv30 fine-tuned (0.211) | cv90 fine-tuned (0.402) | cv90 from scratch (0.385) |
|---|---|---|---|
| between-family r | 0.280 | **0.606** | 0.549 |
| within-family r | 0.109 | **0.166** | 0.175 |
| share of y variance from family membership | 55.3% | 48.7% | 48.7% |

The entire gain is between-family: the model predicts a receptor family's typical
affinity level, and generalises that to families it has seen nothing similar to.
Within-family ligand ranking (the number that matters for lead optimisation) is
only 0.166. Reported without the split, 0.402 reads as ligand discrimination the
model does not have.

Size dependence (`global_add_pool` is a SUM over nodes): r(pred, node count)
+0.309 zero-shot -> +0.241 fine-tuned. At the 30% threshold fine-tuning made
this worse (+0.264 -> +0.351); here it improves it.

## Leakage relative to the v2 split (measured, not asserted)

Fraction of held-out rows with a related receptor in their own TRAINING set:

| held-out set | >=90% | >=70% | >=30% | exact ligand |
|---|---|---|---|---|
| cv30 (1,836) | 0% | 0% | 0% | 0.0% |
| v2 test vs v2 train (718) | 0% | 5% | 25% | 0.0% |
| cv90 (2,469) | 0% | - | 55% | 0.0% |

The v2 test set sits between the two arms, so cv30 and cv90 bracket it.
cv90 is a permissive proxy for the v2 test set, not a conservative one.

Separately: the v2 TEST<->VAL boundary leaks (max identity 1.0000, 10% of test
rows have a >=90% receptor match in val, 19 share an exact ligand). Val drives
early stopping, so this inflates the v2 test number through model selection.
The v2 TRAIN<->TEST boundary is clean (max 0.8909, 0 shared ligands).


## Shrink-and-perturb arm (Ash & Adams, NeurIPS 2020, arXiv:1910.08475)

theta <- 0.5*theta + N(0,(0.02*per-tensor std)^2), seed 0, applied to the
de-leaked pretrain; everything else identical to the warm-start arm.
Checkpoint `models/sp_l050_r002.pt` (sha256 657098f4d889728e...), scripts
`run_cv90_sp.sh` / `run_all_cv90_sp.sh`, W&B group `cv90-shrinkperturb-3036`.

The paper's absolute sigma=0.01 is unusable here: this network's weights have
pooled std 0.0399 (~25x smaller than the ResNet the paper used), so 0.01 erases
the learned function: zero-shot r -0.185 with r(pred, node count) -0.99, i.e.
a pure graph-size readout. Anything >=5% of per-tensor std does the same. 2% of
per-tensor std is the largest perturbation under which the function survives
(zero-shot r 0.322 vs 0.292 unperturbed).

| arm | pooled r | between | within | block-centred | RMSE |
|---|---|---|---|---|---|
| warm start | 0.4024 | 0.606 | 0.166 | 0.286 | 1.511 |
| from scratch | 0.3854 | 0.549 | 0.175 | 0.273 | 1.506 |
| **shrink-perturb** | **0.3082** | 0.474 | 0.120 | 0.218 | 1.619 |

Paired assay-clustered bootstrap (2,000 resamples), shrink-perturb minus:
  vs warm start   -0.0933  95% CI [-0.155, -0.032]  P(SP better) = 0.00
  vs from scratch -0.0765  95% CI [-0.154, -0.008]  P(SP better) = 0.02

**Shrink-perturb is significantly worse than both arms.** It loses on every
measure: pooled, between-family, within-family, block-centred and RMSE.

Not an epoch-budget artefact: every arm early-stopped (patience 100) far below
its cap. Last epoch reached was <=255 against caps of 600/2000/600. Shrink-perturb
does take longer to reach its best checkpoint (epoch 81-153, vs 6-45 warm start),
consistent with starting from a damaged model, but it converges to a worse one.

**Why it fails here.** The paper's premise is a warm-start pathology: a warm-started
model generalises worse than a randomly initialised one, and shrink-perturb
recovers the gap. That pathology is absent in our setting: warm start (0.402)
is already >= scratch (0.385). With no warm-start damage to repair, the method
only pays its costs: the linear regression head means shrinking fc1/fc2 biases
predictions toward pK=0 (zero-shot RMSE 1.64 -> 4.14), which the fine-tune must
spend capacity undoing, and the 753k-parameter network is fragile enough that
even 2% noise is not free.
