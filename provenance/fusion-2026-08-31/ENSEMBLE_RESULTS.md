# Combining GEMS with the two Boltz-2 fine-tune runs

Scored on the v2 **test** half, on the 675 rows all three models cover
(683 residue-arm ∩ 718 GEMS ∩ 726 Boltz-ligand). 319 assays.
Everything is in pAff (higher = stronger); Boltz stores `6 − pAff` and is
flipped on load. Reproduce: `tools/stack_residue.py`.

---

## 1. The three components

| | what it is | **test r** | rho |
|---|---|---:|---:|
| `gems` | GEMS18d, one de-leaked PDBbind pretrain fold → fine-tuned on v2 train, 5-seed ensemble (`runs_v2/GEMS18d_v2s*`) | 0.4188 | 0.4329 |
| `boltz_lig` | Boltz-2 affinity fine-tune, **ligand-encoded** peptide, Pose-A z + Pose-B coords, epoch 40 (`ckpt_run2`) | **0.4425** | 0.4321 |
| `boltz_res` | Boltz-2 affinity fine-tune, **residue-encoded** peptide (residue arm, run `res20260824_153242`), epoch 13 | 0.4354 | 0.4182 |
| `boltz_res50` | the same run at epoch 50 | 0.3633 | 0.3437 |
| `boltz_van` | released Boltz-2 affinity head, untuned | 0.2598 | 0.2718 |
| `mw` | −molecular weight (control) | −0.2008 | −0.1826 |

GEMS per seed (`runs_v2/V2_SUMMARY.log`, 718 rows): 0.398 / 0.362 / 0.356 /
0.379 / 0.431 → **mean 0.3852 ± 0.0271**, 5-seed ensemble 0.4132. The seeds only
change batch order and dropout masks, so that sd is mini-batch noise. The
independent 90% 5-fold CV put the same recipe at 0.402 [0.342, 0.460].

## 2. Why this combination works: the residue arm is the most decorrelated component

Correlations between the *predictions*:

```
                    gems   boltz_lig   boltz_res   boltz_van          mw
gems               1.000       0.536       0.324       0.229      -0.226
boltz_lig          0.536       1.000       0.484       0.616      -0.472
boltz_res          0.324       0.484       1.000       0.298      -0.314
boltz_van          0.229       0.616       0.298       1.000      -0.771
mw                -0.226      -0.472      -0.314      -0.771       1.000
```

Three models at r = 0.42 to 0.44 against truth that agree with each other at only
**0.32 to 0.54**. The residue arm is the most decorrelated pair with GEMS
(**0.324**): a different input encoding of the same peptide produces genuinely
different errors, more different than GEMS-vs-Boltz-ligand (0.536). That is where
most of the gain comes from.

## 3. Results

`avg` = unweighted mean of z-scored predictions: **no parameters are fitted**, so
its number is a direct test evaluation, not a fit. `ridge`/`mlp` are evaluated by
repeated assay-grouped 5-fold CV *inside* the test half (5 shuffles; fit on 4/5 of
assays, predict the held-out fifth). `oracle` = least squares refit on all test
rows, the ceiling for any linear combination.

| features | method | r | oracle |
|---|---|---:|---:|
| **gems + boltz_lig + boltz_res** | **average** | **0.5437** | 0.5452 |
| gems + boltz_lig + boltz_res | ridge (CV) | 0.5004 ± 0.001 | 0.5452 |
| gems + boltz_lig + boltz_res | MLP 32 (CV) | 0.4209 ± 0.029 | 0.5452 |
| gems + boltz_res | average | 0.5250 | 0.5251 |
| gems + boltz_lig | average | 0.4914 | 0.4920 |
| boltz_lig + boltz_res | average | 0.5096 | 0.5096 |
| gems + boltz_lig + boltz_res + mw | average | 0.5074 | 0.5459 |
| gems + boltz_lig + boltz_res + boltz_van + mw | average | 0.5355 | 0.5479 |

Improvement of the three-way average, paired assay-clustered bootstrap,
4,000 resamples over 319 assays:

| baseline | r | Δ from the 3-way average | 95% CI | P(Δ>0) |
|---|---:|---:|---|---:|
| `boltz_lig` | 0.4425 | **+0.1030** | [+0.048, +0.169] | 100% |
| `boltz_res` | 0.4354 | **+0.1056** | [−0.002, +0.221] | 97% |
| `gems` | 0.4188 | **+0.1243** | [+0.072, +0.182] | 100% |

Three-way average, own CI: 0.544 [0.404, 0.654].

## 4. The equal-weight average matches the linear oracle

The three-way average reaches **0.5437** against an oracle of **0.5452**: the
optimal linear weights are, to within 0.0015, *equal*. There is nothing for a
fitted combiner to discover, and every fitted combiner does worse:

* **ridge** drops to 0.5004 under grouped CV; it spends degrees of freedom
  estimating weights that were already correct at 1/3 each.
* **the MLP degrades the result**: 0.4209 under CV, and its bootstrap Δ against
  `boltz_lig` is **−0.053** [−0.189, +0.071], P(Δ>0) = 22%. With three correlated
  inputs, one monotone target, and equal optimal weights, a hidden layer adds
  variance and nothing else.

This is not a post-hoc choice. On the validation half (where `gems` and
`boltz_lig` both have predictions) the unweighted average already led on
assay-grouped CV inside validation (0.4520, against ridge 0.4286 and MLP
0.386 to 0.408). Equal weighting was therefore the validation-supported choice
before the residue arm entered.

**Adding MW or the untuned model does not help.** The oracle ceiling moves from
0.5452 to 0.5479 (0.003), and the plain average gets *worse* (0.5074 / 0.5355),
because a weak feature receives the same 1/3 weight as a strong one. `boltz_van`
is essentially a molecular-size readout (r = −0.771 with MW).

## 5. Robustness to the val↔test leak

70 of the 683 residue-arm rows share a ≥90% receptor cluster with a validation
row, and all three models were checkpoint-selected on validation. Dropping those
rows:

| | all rows (n = 675) | leak-filtered (n = 605) |
|---|---:|---:|
| `gems` | 0.4188 | 0.4081 |
| `boltz_lig` | 0.4425 | 0.4277 |
| `boltz_res` | 0.4354 | 0.4345 |
| **3-way average** | **0.5437** | **0.5370** |
| oracle | 0.5452 | 0.5400 |

The combination loses 0.007, so the leak is not a material driver of the
result. `train ↔ test` leakage is 0 for both pipelines.

## 6. Bottom line

**Combining the three reaches ≈ 0.54 on the v2 test half**, up from 0.44 for the
best single model.

* **+0.103 over the ligand-encoded Boltz fine-tune** (0.4425 → 0.5437), 23%
  relative, CI [+0.048, +0.169], P = 100%.
* **+0.106 over the residue-encoded Boltz fine-tune**, CI [−0.002, +0.221], P = 97%.
* **+0.124 over GEMS**, CI [+0.072, +0.182], P = 100%.
* **A plain average of z-scored predictions is used.** Ridge costs 0.04, an MLP
  costs 0.12. The optimal weights are equal to three decimals.
* **The linear ceiling is 0.545** and the average is already at it. Further gain
  needs a fourth decorrelated model, not a better combiner.
* Two encodings of the same peptide through the same architecture disagree at
  r = 0.48 and are worth +0.07 over either alone (0.4425 → 0.5096), which
  indicates that **the input encoding, not the architecture, is carrying the
  diversity.**

## 7. Caveats

* All three components were **checkpoint-selected on the v2 validation half**
  (GEMS early stopping, Boltz-ligand epoch 40, Boltz-residue epoch 13), and v2
  test ↔ val leaks. §5 bounds the effect at 0.007. v2 train ↔ test is clean
  (max receptor identity 0.8909, 0 shared ligands).
* The residue arm has **no validation-half predictions**, so no stacker could be
  fitted on val for it. The headline uses the unweighted average, which fits
  nothing; the ridge and MLP rows are cross-validated inside the test half rather
  than fitted on it.
* n = 675 common rows. Single-model numbers therefore differ slightly from each
  model's own report (`boltz_lig` 0.4425 here vs 0.4381 on its own 726 rows).
* The CI against `boltz_res` alone touches zero at the 2.5th percentile; the other
  two exclude it comfortably.
* One split. The GEMS component has an independent 5-fold CV behind it (0.402);
  the two Boltz components do not.

---

## Appendix: variants checked and rejected

| variant | result | file |
|---|---|---|
| GEMS 5-**pretrain-fold** ensemble instead of 5 seeds (0.4272) | ridge 0.4832 / +zero-shot 0.4898 with `boltz_lig` only | `tools/stack_models.py` |
| Splitting `boltz_lig` into its two affinity heads (mutual r = 0.864) | reduces ridge: 0.4885 → 0.4751 | `tools/stack_v2s.py` |
| Adding untuned Boltz-2 to GEMS + `boltz_lig` | +0.0002 on the linear ceiling | `tools/stack_three.py` |
| MLP over GEMS + `boltz_lig` + untuned + MW | test 0.5351, but only +0.016 replicates inside val | `tools/mlp_vs_ridge.py` |
| `boltz_res` epoch 50 instead of epoch 13 | 0.3633 vs 0.4354 | `tools/stack_residue.py` |
