# Pre-registered analysis protocol: PLM affinity arm, v2 split

**Written 2026-08-30, before the v2d grid was run.** Nothing below was chosen
after seeing a val or test number. Deviations, if any, are recorded in
`RESULTS_v2d.md` under "Protocol deviations".

## 1. Question

Does pretraining a ConvBERT-PAD affinity head on protein-protein interaction
(PPI) data improve prediction of protein-peptide binding affinity, relative to
training the same head on the peptide data alone?

## 2. Model

Frozen ProtT5-XL backbone (1208.1 M parameters, never updated) + trainable
`AttnPoolAddConvBERTModel` head (11.04 M parameters, 32 tensors). This is the
frozen-backbone / trainable-head configuration of the PPISeq architecture, not
the end-to-end fine-tune. Backbone embeddings are precomputed once to fp16
memmaps; the backbone is deterministic in eval mode, so this is exact and not an
approximation.

## 3. Data

| split | n | role |
|---|---|---|
| `ppb2_train` | 4379 | PPI pretraining (stage 1) |
| `ppb2_val` | 693 | stage-1 monitor |
| `train_core` | 1441 | peptide training |
| `train_dev` | 301 | peptide monitor (carved from train by receptor cluster) |
| `val` | 617 | held out |
| `test` | 446 | held out |

`val` and `test` are the canonical slice of the trex v2 evaluation split and are
byte-identical to those used by the Boltz residue arm (`data/OUR_SPLITS.md5`).

The PPI set is leak-filtered against **all** of our data (train, val and test)
by the `strict2` rule: ≥90 % local-alignment identity to any of our receptors;
≥90 % identity to any of our peptides with ≥10 matched residues; any single PPI
row pairing a receptor-match with a peptide-match from the same row of ours; and
non-antibody rows in the 0.80 to 0.90 grey band. Audited by three independent
passes (`tools/verify_ppb_filter.py`). Our splits are never modified.

## 4. Arms

Both arms train the identical head with the identical loss (MSE, `rank_weight
0`), batching (assay-grouped), and monitor split (`train_dev`).

* **PPI→FT**: head initialised from the stage-1 PPI head, then fine-tuned on
  `train_core`.
* **Peptide-only**: head initialised from scratch, trained on `train_core`.

A third row, **PPI-only**, reports the stage-1 head evaluated on our data with
no peptide training at all. It is a reference floor, not a competing arm.

## 5. Selection rule

**Model selection uses Pearson *r* on the arm's monitor split, and nothing
else.** Within-assay *r* and Spearman ρ are computed and reported but are never
selected on. This is a change from earlier runs, in which two monitors were
reported side by side; that practice is abandoned because it produced two
numbers for one method (test *r* +0.21 vs +0.32) differing only in the epoch a
noisy monitor happened to save.

Learning rate is selected per arm by the following rule, applied to the monitor
split only:

1. For each candidate lr, train seeds 7, 11 and 23.
2. An lr is **eligible** iff **all three** seeds are usable: none diverged and
   none produced an unstable epoch (prediction sd > 3× label sd). An lr that
   fails on one seed in three is not a configuration that can be reported as
   reliable, and discarding the diverged seed post hoc would bias the estimate
   upward by conditioning on success.
3. Among eligible lrs, take the highest **mean** best-monitor Pearson *r* across
   the three seeds.
4. Ties (< 0.005) break toward the **lower** lr.
5. If no lr is eligible, the arm is reported as unstable and no point estimate
   is quoted.

Both arms are screened over the same procedure so that neither is advantaged by
tuning. Candidate grids differ because the arms start from different
initialisations: a warm head tolerates a far smaller step than a fresh one.

* PPI→FT: 3e-5, 1e-4, 2e-4, 5e-4
* Peptide-only: 3e-5, 1e-4, 2e-4, 5e-4, 1e-3

Epoch selection is early stopping on the monitor with patience 10, maximum 40
epochs, restoring the best-monitor checkpoint.

## 6. Reporting

For each arm we report, on `val` and `test`:

* the **seed ensemble** (predictions averaged over the three seeds), the
  headline figure, and
* the **per-seed mean ± sd**, so that ensembling is not mistaken for a property
  of the method.

Metrics: Pearson *r*, Spearman ρ, within-assay *r* (assay-mean-centred),
between-assay *r*, size-controlled *r* (log molecular weight partialled out),
*r*(prediction, log MW), MAE, RMSE, fraction of within-assay pairs correctly
ordered, and the ratio of predicted to observed spread.

Uncertainty is estimated by **assay-clustered bootstrap** (4000 draws,
resampling assays rather than rows, because rows within an assay are not
independent). Arm-versus-arm comparisons use the **paired** variant, in which a
single draw of assays is applied to both arms, since the arms are evaluated on
identical rows.

## 7. Pre-specified comparisons

1. PPI→FT vs peptide-only, on `test` (primary).
2. PPI→FT vs the PPI-only floor, on `test`.
3. PPI→FT vs the Boltz-2 residue arm, on the 446 identical test rows.

## 8. Stated limitations

* `test` has been read before, by earlier iterations of this arm. It is
  therefore no longer a naive held-out set, and figures on it should be read as
  the optimistic end of the range. `val` and `test` were never used to select
  anything within a run.
* Within-assay *r* is underpowered on this split: high-spread assays are
  concentrated in `train`, leaving `val` and `test` nearly flat within assay. We
  therefore do not treat within-assay figures as evidence either way.
* Training is not bitwise reproducible. Non-deterministic GPU kernels mean that
  an identical (lr, seed) pair can diverge in one execution and not in another;
  this was observed directly and is the reason stability is defined across
  seeds rather than asserted from a single run.
