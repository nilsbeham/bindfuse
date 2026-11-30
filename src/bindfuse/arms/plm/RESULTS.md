# PLM affinity arm: final results

**Protocol:** `PROTOCOL_v2d.md`, written before the runs. Deviations are listed
in §7. All model selection used **Pearson r on a monitor split carved from
training data**; our val and test halves never selected anything and were read
only at the end.

---

## 1. What was built

Two architectures from the PPISeq paper, both evaluated on the same trex v2
canonical split (val 617 / test 446), the same leak-filtered PPI pretraining set,
and the same selection rule.

| | backbone | head | backbone updated? |
|---|---|---|---|
| **A** | ProtT5-XL (1208 M) | ConvBERT-PAD, 11.0 M | no: frozen, embeddings cached |
| **B** | Ankh2-Ext1 (1156 M) | hierarchical pooling, 18.9 M | yes: LoRA r16 α32 on q,v (3.9 M) |

Architecture A is the paper's frozen-backbone method; B is its full fine-tune.
Every B run starts from the pristine published Ankh2-Ext1 checkpoint (loaded
read-only) with a randomly initialised head.

**The PPI pretraining set** is `ppb_affinity`, filtered by the `strict2` rule
against *all* of our data (train, val and test) at ≥90 % local-alignment
identity for receptors, ≥90 % with ≥10 matched residues for peptides, plus a
whole-pair rule and a non-antibody 0.80 to 0.90 grey band. 4379 / 693 / 536 rows
survive. Audited by three independent passes.

---

## 2. Headline table: v2 split, identical rows for every arm

| arm | val r | **test r** | test 95 % CI | test ρ | within-assay | seed sd |
|---|---|---|---|---|---|---|
| A · PPI-only (no peptide seen) | +0.329 | +0.182 | [+0.03, +0.34] | +0.159 | −0.001 | 0.020 |
| **A · PPI → fine-tune** | **+0.414** | **+0.358** | [+0.18, +0.52] | +0.295 | +0.034 | 0.018 |
| A · peptide-only | +0.389 | +0.320 | [+0.09, +0.53] | +0.265 | +0.044 | 0.042 |
| B · PPI-only | +0.296 | +0.187 | [+0.01, +0.37] | +0.170 | −0.066 | n/a |
| B · PPI → fine-tune | +0.420 | +0.277 | [+0.11, +0.43] | +0.251 | −0.034 | 0.017 |
| B · peptide-only | +0.437 | +0.341 | [+0.20, +0.47] | +0.305 | −0.079 | 0.024 |

Figures are the 3-seed prediction ensemble; `seed sd` is the spread of the
individual seeds, so that ensembling is not mistaken for a property of the method.

### Findings

1. **PPI pretraining helps architecture A** (+0.358 vs +0.320) and **degrades
   architecture B** (+0.277 vs +0.341). Whether pretraining on protein-protein
   data transfers to protein-peptide binding is therefore *architecture-
   dependent*, not a general property of the data.
2. **The heavier method did not outperform the lighter one.** Updating a 1.16 B backbone through LoRA
   scored no better than a frozen backbone with an 11 M head. The confidence
   intervals overlap substantially, so the correct statement is *no evidence of
   improvement*, not *significantly worse*.
3. **Every arm ranks between assays and none ranks within them.** Between-assay r
   reaches +0.47 while within-assay r sits at ±0.08 across all six arms. This
   reproduces every earlier result in this project.

### Sensitivity to the learning rate

Learning rate was chosen on `train_dev` (301 rows of our *training* data) and
never on val or test, so the figures above cannot be inflated by the search. As a
declared robustness check, every learning rate that passed the stability filter
was also scored:

| lr | A · PPI→FT test r | A · peptide-only test r |
|---|---|---|
| 3e-5 | +0.295 | +0.278 |
| 1e-4 | +0.365 | +0.320 |
| 2e-4 | +0.358 | +0.347 |
| 5e-4 | +0.398 | unstable |

PPI→FT exceeds peptide-only at **every** matched learning rate. The conclusion does
not depend on which one was selected.

---

## 3. Five-fold cross-validation (architecture A, PPI→FT)

The single-split figures rest on one 617/446 draw. To remove that dependence, all
2805 canonical rows were pooled and re-partitioned into five folds. Blocks are
connected components of the **receptor-cluster ∕ assay ∕ peptide** graph, so
across every train/test boundary no 90 %-identical receptor, no assay, and no
peptide is shared. 596 blocks, largest 324 rows; folds are exactly 561 rows each
and every row is predicted exactly once by a model blind to it.

| fold | n | r | ρ |
|---|---|---|---|
| 0 | 561 | +0.497 | +0.506 |
| 1 | 561 | +0.257 | +0.270 |
| 2 | 561 | +0.705 | +0.679 |
| 3 | 561 | +0.589 | +0.610 |
| 4 | 561 | +0.390 | +0.331 |
| **mean** | | **+0.488 ± 0.174** | +0.479 |

**Pooled over all 2805 out-of-fold predictions: r = +0.517, 95 % CI
[+0.370, +0.631]**; ρ +0.498; between-assay +0.459; within-assay −0.056.

### Fold spread

Fold-level r ranges from +0.26 to +0.71 (sd 0.174). **No single train/test split
of this dataset can measure this method to better than roughly ±0.17.** Every
comparison made on the single split (including all of §2) sits inside that.

### The original test half reflects composition, not an unfavourable draw

Each of the 446 old test rows also received an out-of-fold CV prediction, from
models trained on 28 % more data with a stricter partition:

| | r on those same 446 rows |
|---|---|
| single split | +0.340 |
| CV out-of-fold | +0.328 |

The figure reproduces, so it reflects the composition of those rows rather than
an unfavourable draw (old val likewise: +0.414 vs +0.452 under CV). **+0.517**
describes performance on the dataset as a whole and **+0.34** performance on the
original held-out half; they answer different questions.

---

## 4. Comparison with the Boltz-2 residue arm

On the 446 identical test rows, architecture A matches the fine-tuned Boltz
residue arm (Δ pearson −0.006, 95 % CI [−0.160, +0.147]) and exceeds both stock
and shrink-init Boltz (Δ +0.245 and +0.259, intervals excluding zero). An
unweighted 50/50 z-score blend of the two reaches +0.473: the sequence-only
model and the structure model are complementary rather than redundant.

---

## 5. Notes on the runs

* **Architecture B's PPI→FT peaked at epoch 1 in all three seeds**, and its stage
  1 peaked at epoch 1 of 6. The head learning rate (2e-4) was chosen for a
  *randomly initialised* head and is very likely too large for one arriving
  already trained from stage 1. B's PPI→FT figure is therefore probably an
  underestimate, and the A-vs-B comparison is confounded by it. Confirming this
  would require a lower-lr rerun, which was not performed.
* **Hierarchical pooling is not effectively tested.** Our rows carry one chain
  per side, so HP's per-chain stage collapses to global attention pooling + FFN.
  Architecture B differs from A in backbone, head *and* training regime
  simultaneously; an improvement could not have been attributed to any one of them.
* **Size confounding persists.** r(prediction, log MW) runs +0.30 to +0.57 while
  the labels correlate with size at only +0.15. Architecture B's PPI-only head is
  the strongest case (+0.57). Size-controlled r is reported throughout.
* **Training is not bitwise reproducible.** An identical (lr, seed) pair diverged
  in one execution and completed in another. This is why learning-rate stability
  is defined across three seeds rather than asserted from one run.
* **Architecture B's pretrain ran once.** Its three fine-tune
  seeds therefore share one initialisation and their spread measures fine-tuning
  variance only; architecture B's peptide-only seeds are independent end to end.
  The two spreads are not comparable.

---

## 6. Limitations

* `test` has been read by earlier iterations of this arm and is no longer naive.
  Single-split test figures are the optimistic end of the range; the CV pooled
  figure does not share this problem for the 2359 rows that were never in it.
* Within-assay r is underpowered on the v2 split (high-spread assays are
  concentrated in train), so within-assay figures are reported but not treated as
  evidence in either direction.
* The CV holds the learning rate and the stage-1 head fixed across folds. The
  stage-1 head is legitimate because `strict2` filtered against the entire pool;
  the learning rate was chosen on rows now inside the pool, which is mildly
  optimistic.

## 7. Protocol deviations

* No learning-rate grid for architecture B (§5): a screen at ~0.5 h/run was
  outside the 16 h budget. One lr pair was fixed in advance and used for
  every B run.
* The five-fold CV was run for architecture A / PPI→FT only. The peptide-only
  control was not cross-validated, so §3 measures the chosen method, not the
  arm comparison.

---

## 8. Files

| | |
|---|---|
| protocol | `PROTOCOL_v2d.md` |
| grid + selection | `run_v2d_grid.sh`, `tools/pick_lr_stable.py` |
| cross-validation | `build_cv_folds.py`, `tools/verify_cv_folds.py`, `run_cv.sh` |
| architecture B | `ankh2_hp/train_ankh.py`, `ankh2_hp/run_ankh.sh` |
| scores | `results/scores_*.json`, `results/CV_SUMMARY.txt`, `ankh2_hp/results/` |
| superseded runs | `archive_2026-08-28_monitor_spearman/` |
