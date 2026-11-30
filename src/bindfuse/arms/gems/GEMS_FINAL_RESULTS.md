# GEMS on the peptide affinity set: final results

All numbers on the **v2 test split (n=718)** unless stated. Every arm is paired
across the **same five de-leaked PDBbind pretrain folds**, so ensembles are
diversity-matched and differences are not an artefact of ensemble size.

## Headline

| arm | n | mean r | ensemble r | within-family | within-assay | RMSE |
|---|---|---|---|---|---|---|
| zero-shot pretrain (no fine-tune) | 5 | 0.339 ± 0.070 | **0.4272** | 0.183 | 0.029 | 1.454 |
| full fine-tune (RMSE loss) | 5 | 0.353 ± 0.045 | 0.4208 | 0.133 | 0.044 | **1.445** |
| frozen backbone (RMSE loss) | 1* | 0.379 | 0.379 | 0.139 | 0.096 | 1.527 |
| frozen backbone (Boltz loss) | 3* | 0.277 ± 0.070 | 0.360 | 0.186 | **0.108** | 1.500 |
| full fine-tune (Boltz loss) | 4* | 0.327 ± 0.067 | 0.396 | **0.198** | 0.054 | 1.454 |
| **molecular weight alone** | n/a | 0.205 | 0.205 | **0.206** | 0.066 | n/a |

\* fewer than 5 checkpoints: val RMSE never improved on the missing folds, so
nothing was saved. Those ensembles are not size-matched to the others.

**The best GEMS number on this data is the pretrain alone, never having seen it.**
Fine-tuning on 3,036 peptide complexes changes nothing: paired difference
+0.014 (means) / −0.006 (ensembles), both CIs spanning zero.

## Mechanism

Controlling for size removes the apparent signal:

```
r(pred, affinity)                        0.4272
r(pred, total graph nodes)              +0.4292    <- nearly identical
PARTIAL r(pred, affinity | MW)           0.3947
PARTIAL r(pred, affinity | MW + nodes)   0.0745    <- collapses
```

The cause is an input-representation imbalance, not a training failure:

| | PDBbind (training) | our peptides | shift |
|---|---|---|---|
| ligand atom nodes | 24 | 107 | 4.4× |
| receptor residue nodes | 20 | 26 | 1.3× |
| ligand : receptor ratio | 1.23 : 1 | 4.12 : 1 | |
| **ligand share of all nodes** | **55%** | **79%** | |

Receptor nodes carry only a 20-dim amino-acid one-hot (all 40 atom-feature slots
are zero), placed at a single CA point per residue. `GlobalModel` pools with
`global_add_pool` (a sum), so the graph vector is dominated by whichever side
has more nodes. In training that was balanced (55/45); on peptides the receptor
falls to 21% of the sum. Specificity lives in the receptor, so the model is left
reading mostly peptide size.

This explains every observation:
- predictions track node count as strongly as they track affinity
- within-family ranking is worst (receptor ~fixed, so only the size readout
  remains) and MW exceeds every model arm there
- no training scheme helps, because the imbalance is architectural

## Training diagnostics

- Validation r is flat from epoch 0: starts 0.300 (= the pretrain), ends 0.276,
  never trends. Train r climbs 0.066 → 0.802. The gap opens by epoch 4.
- Fine-tuning regresses to the mean: worst pretrain +0.163, best pretrain −0.144;
  sd 0.070 → 0.045. It overwrites the pretrain rather than adding to it.
- Frozen backbone (753,601 → 24,705 trainable, BatchNorms held in eval): in 4 of
  5 folds validation RMSE never once beat the starting value across 121 to 160
  epochs. Cutting capacity 30× does not help ⇒ the bottleneck is the
  representation, not overfitting.
- Weights move only 7% (cosine 0.998) yet predictions correlate just 0.68 to 0.74
  with zero-shot: it rearranges answers without improving them.

## Negative results, all controlled

1. Fine-tuning ≈ no fine-tuning (above).
2. Warm start ≈ from scratch (90% CV: 0.402 vs 0.385, CI [−0.031, +0.064]).
3. Shrink-and-perturb (arXiv:1910.08475) is significantly worse: 0.308,
   CI vs warm [−0.155, −0.032]. Its premise (warm start generalises worse than
   random init) does not hold here. The paper's absolute sigma=0.01 also destroys
   this network (zero-shot r −0.185) because its weights are ~25× smaller than a
   ResNet's; sigma had to be re-expressed relative to per-tensor std.
4. Receptor identity does not predict accuracy: held-out rows with a ≥30%
   relative in training score 0.401 vs 0.376 for rows with none; the most
   similar bucket (0.70 to 0.90) is worst at 0.117.
5. Validation cannot rank the arms: best-val arm won 0/5 folds, val-vs-heldout
   r = +0.19. Only the held-out CV folds can.
6. From scratch + Boltz loss did not converge: 4/5 seeds collapsed to a constant
   (= mean pAff 6.8) via dead ReLU. Caused by the port scaling the loss to pK
   units so a random-init model faces a ~6.8 offset. Fixable by initialising
   fc2.bias to the training mean; not pursued, as from-scratch has strictly less
   information than pretrained. Recorded as non-convergence, not as a result.

## Effect of the Boltz-2 loss

Ported from `boltz/model/loss/affinity.py`:
`1.0·Huber(pred,target) + 2.0·Huber(pred_i−pred_j, y_i−y_j)` over within-assay
pairs, δ=0.5 pK, ≤50 pairs/assay; focal binary term omitted (no decoys).

It is the only change that improved ranking metrics (within-assay
r 0.029 → 0.108 frozen, within-family 0.183 → 0.198 full), and the only arm
to exceed the MW control on within-assay (0.108 vs 0.066). It trades pooled r
(0.427 → 0.360) for ordering, which is the intended trade. It does not lift the
model past MW on within-family, consistent with the representation argument.

Known inconsistency: the loss optimises ranking but early stopping still selects
on val RMSE. A correlation-based selection criterion would match the loss.

## Cross-validation context

| | r |
|---|---|
| 5-fold CV, 30% identity threshold | 0.211 |
| v2 test (this document) | 0.385 to 0.427 |
| 5-fold CV, 90% identity threshold | 0.402 |

The CV predicted the v2 result (0.402 against 0.385 to 0.427), so the test number
is not a favourable-boundary artefact. The 30/90 gap is not a
"novel vs familiar targets" effect (see `CV_RESULTS_thr030.md` and
`CV_RESULTS_thr090.md`): the gap is training diversity plus pool composition, and
identity does not predict per-row accuracy.

## Split leakage, measured

v2 TRAIN↔TEST is clean (max SW identity 0.8909, 0 shared ligands).
v2 TEST↔VAL leaks: max identity 1.0000, 10% of test rows have a ≥90% receptor
match in val, 19 share an exact ligand. Val drives early stopping, so this
inflates the test number through model selection, which must be stated alongside
the test number.

## Framing

Not a null result but a characterisation. The work establishes, with controls at
every step, that a graph neural network built for small-molecule affinity does
not transfer to peptide binders, and identifies the reason: an input
representation in which the receptor contributes 21% of the graph and carries
only residue identity, so the sum-pooled embedding encodes size rather than
specificity. The natural follow-up (`global_mean_pool` instead of
`global_add_pool`) would demonstrate the cause by ablation; it removes the size
dominance but not the receptor's representational weakness.
