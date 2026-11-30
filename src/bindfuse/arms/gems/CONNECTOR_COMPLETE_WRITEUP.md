# Combining four affinity predictors: the complete record

*Companion to `GEMS_COMPLETE_WRITEUP.md`. That document covers one component;
this one covers the layer that joins all four: unit conversion, row matching,
the combiners (de-biased mean, grouped least squares, MLP), the selection
protocol, every result, and every alternative that was tried and dropped.*

Every number below was **re-derived from the artefacts on disk** for this
document rather than copied out of an earlier file. Where a re-derivation
disagreed with an earlier document, the disagreement is recorded in §15 and the
re-derived value is used everywhere else. Nothing is marked *quoted* in this
write-up: unlike the GEMS strand, every input the connector needs is still
present on this machine, and all ten external files match the SHA-256 digests
recorded in `data/external/CHECKSUMS.txt`.

---

## Table of contents

0. [Summary in one paragraph](#0)
1. [What the connector is, and what it is not](#1)
2. [The four components](#2)
3. [The conversion layer](#3)
4. [Building the arena](#4)
5. [The subsets](#5)
6. [Method 1: the de-biased mean](#6)
7. [Method 2: grouped least squares](#7)
8. [Method 3: an MLP per group](#8)
9. [Combiners tried and rejected](#9)
10. [The selection protocol](#10)
11. [Results](#11)
12. [Calibration, compression and the disclosures](#12)
13. [Correctness testing](#13)
14. [Limitations](#14)
15. [Corrections to earlier documents](#15)
16. [Reproduction](#16)

---

<a name="0"></a>
## 0. Summary in one paragraph

Four independently trained affinity predictors (GEMS18d on an interaction
graph, Boltz-2 fine-tuned with the peptide encoded as a ligand, Boltz-2
fine-tuned with the peptide encoded as residues, and an Ankh-2 protein language
model) each reach Pearson **r ≈ 0.34 to 0.44** on the v2 test half. They are
converted to a single physical scale (pAff) by arithmetic that fits nothing, the
conversion is proved correct by the fact that all four pipelines' independently
carried copies of the experimental label agree to 5 × 10⁻⁵, and they are then
combined by subtracting one offset per model (measured once on validation) and
averaging over whichever models cover each row. That combination reaches
**r = 0.5730** on 675 test rows, **+0.1319** over the best single model
(assay-clustered 95 % CI **[+0.071, +0.204]**, P(Δ>0) = 100 %). Every fitted
combiner tried (grouped least squares, a shared-slope variant, an MLP per
group, ridge, gated ridge, rank-mean, median, r-weighting) scores *lower*, both
on the test half and under assay-grouped cross-validation inside validation,
which is where the choice was actually made. With 472 validation assays and
four correlated inputs whose optimal weights are already equal, there is nothing
for a learned combiner to add.

---

<a name="1"></a>
## 1. What the connector is, and what it is not

**It is** a post-hoc combination layer. It reads per-row predictions that four
already-trained models wrote to disk, puts them on one scale, and produces one
number per row. It retrains nothing, sees no structures, and touches no model
weights. The entire fitted content of the headline method is **three or four
scalars**: one additive offset per model.

**It is not** an ensemble in the sense forbidden elsewhere in this project. The
standing rule is that final scoring uses a *single checkpoint per architecture*,
never a multi-seed ensemble of the same architecture; multi-seed ensembles are
reported only as a run-to-run-noise diagnostic. That rule is respected here:
each of the four components enters as one checkpoint, selected on validation
(§2). Combining *different architectures* is the object of study, not a way of
smoothing seed noise within one.

**Why a combination is worth doing at all.** The four models see genuinely
different inputs: an interaction graph over heavy atoms and Cα-placed interface
residues; a small-molecule token stream; a residue token stream; a sequence
embedding with no structure at all. Their predictions correlate with each other
at only **0.32 to 0.55** while each correlates with the truth at 0.34 to 0.44. Errors
that decorrelated cancel when averaged, and the closed-form prediction of how
much they cancel (§6.5) matches the observed result to four decimal places.

**Code.** Two files produce every reported number:

| file | role |
|---|---|
| `tools/peptide_ensemble.py` | library: conversions, data loading, combiners, metrics, bootstrap, ceilings |
| `tools/run_analysis.py` | CLI: one subcommand per results table |
| `tools/mlp_combiner.py` | method 3, in three deliberately separate stages |
| `tools/test_methods.py` | correctness tests on synthetic data with known answers |

`tools/superseded/` holds the twenty-one one-off scripts these replaced:
seventeen from this strand, four de-leak split builders belonging to the GEMS
strand. They are kept for provenance and are not quoted as sources.

---

<a name="2"></a>
## 2. The four components

### 2.1 What each one is

| key | architecture | input encoding | selected checkpoint |
|---|---|---|---|
| `gems` | GEMS18d, 753,601 params | interaction graph: ligand heavy atoms + interface residues at Cα | pretrain fold 2 → v2 fine-tune, **seed 4** |
| `boltz_lig` | Boltz-2 affinity head, fine-tuned | peptide encoded as a **ligand** (SMILES-like), Pose-A z + Pose-B coordinates | `ckpt_run2`, **epoch 40** |
| `boltz_res` | Boltz-2 affinity head, fine-tuned | peptide encoded as **residues** | run `res20260824_153242`, **epoch 13** |
| `plm` | Ankh-2-Ext1 with LoRA | receptor + peptide **sequence only**, no structure | arm **`B_peptide_only`**, 3-seed averaging that is part of the arm as trained |

The PLM covers **canonical peptides only**, peptides made entirely of the
twenty standard L-amino acids, for which a sequence is well defined. It has no
prediction for the non-canonical half.

### 2.2 Every checkpoint was selected on validation

This is the first place the selection rule has a visible effect.

**Boltz-2 ligand arm**: every epoch's validation predictions are on disk;
ranked by validation r:

```
epoch 40   val r +0.4018   <== best on val
epoch 42   val r +0.4011
epoch 43   val r +0.4000
epoch 41   val r +0.3988
epoch 49   val r +0.3981
```

Epoch 40 was chosen, and it is one of only two epochs (4 and 40) with a test
scoring on disk; the test set was scored *after* the choice, not before it.

**Boltz-2 residue arm**, from `val_metrics_by_epoch.csv`:

```
epoch 13   val r +0.3914   <== best on val
epoch 12   val r +0.3863
epoch 11   val r +0.3826
epoch 15   val r +0.3776
epoch 14   val r +0.3759
```

Epochs 13 and 50 have test scorings on disk; epoch 13 is both the validation
winner and one of the two scored. On the 683 rows it covers, epoch 13 gives
0.4311 and epoch 50 gives 0.3591, so the rule selected correctly here.

**PLM**: thirteen arms were trained. Ranked on validation:

| arm | val r | test r |
|---|---:|---:|
| **`B_peptide_only`** | **0.4365** | **0.3405** |
| `A_ft_lr1e-4` | 0.4277 | 0.3649 |
| `A_ft_lr5e-4` | 0.4263 | 0.3975 |
| `A_ft_lr3e-5` | 0.4239 | 0.2949 |
| `B_ppi_ft` | 0.4195 | 0.2772 |
| `A_ft_lr2e-4` | 0.4139 | 0.3582 |
| `A_ppi_ft` | 0.4139 | 0.3582 |
| `A_pep_lr2e-4` | 0.3920 | 0.3474 |
| `A_peptide_only` | 0.3888 | 0.3201 |
| `A_pep_lr1e-4` | 0.3888 | 0.3201 |
| `A_ppi_only` | 0.3288 | 0.1815 |
| `A_pep_lr3e-5` | 0.2969 | 0.2781 |
| `B_ppi_only` | 0.2958 | 0.1873 |

The validation winner is **not** the test winner: `A_ft_lr5e-4` would have given
0.3975 on test against `B_peptide_only`'s 0.3405. The rule cost 0.057 of
single-model test r here. It was followed anyway, and §11.6 shows what it cost
the combination: essentially nothing.

**GEMS**: five fine-tuning seeds, ranked on validation:

| column | val r | test r (arena) |
|---|---:|---:|
| 5-seed ensemble | 0.3921 | 0.4188 |
| **`seed4`** | **0.3824** | **0.4404** |
| `seed1` | 0.3759 | 0.3724 |
| `seed0` | 0.3664 | 0.3937 |
| `seed3` | 0.3561 | 0.3891 |
| `seed2` | 0.3362 | 0.3630 |

The 5-seed ensemble has the higher validation r, and it is **not** used: the
project rule is that an ensemble of seeds of one architecture is never a
candidate for selection. The arm is `seed4`, the best *single* seed on
validation.

### 2.3 The components' own performance, on the shared arena

Measured on the 675 rows all three structure models cover (§4):

| model | test r | test MAE (pAff) | RMSE | bias | spread σ̂/σ_y |
|---|---:|---:|---:|---:|---:|
| `gems` | 0.4404 | 1.222 | 1.499 | −0.153 | 0.691 |
| `boltz_lig` | 0.4425 | 1.265 | 1.541 | +0.482 | 0.623 |
| `boltz_res` | 0.4354 | 1.238 | 1.504 | +0.331 | 0.610 |
| `plm` (446 rows) | 0.3405 | n/a | n/a | n/a | n/a |
| −MW (control) | −0.2017 | n/a | n/a | n/a | n/a |

Three points worth carrying forward. First, the three structure models are
within 0.007 of each other, so there is no clear best. Second, every one of them
has a substantial **bias**: `boltz_lig` predicts 0.48 pAff too strong on
average, `boltz_res` 0.33 too strong, `gems` 0.15 too weak. Third, every one has
**spread below 1**: they all compress the dynamic range, predicting a narrower
range than the data spans. Both facts drive design decisions in §6.

### 2.4 Zero-shot, on the same rows

The like-for-like "before fine-tuning" comparison, on identical rows:

| model | val r | test r | test MAE | test spread |
|---|---:|---:|---:|---:|
| `gems` zero-shot (de-leaked pretrain fold 2) | 0.2991 | 0.3741 | 1.249 | 1.110 |
| `boltz_lig` zero-shot (released Boltz-2 head) | 0.2137 | 0.2598 | 1.803 | 1.035 |
| `boltz_res` zero-shot (released head, residue input) | 0.0798 | 0.0626 | 1.376 | 0.616 |
| `gems` fine-tuned | 0.3846 | 0.4404 | 1.222 | 1.105 |
| `boltz_lig` fine-tuned | 0.4020 | 0.4425 | 1.265 | 0.996 |
| `boltz_res` fine-tuned | 0.3907 | 0.4354 | 1.238 | 0.976 |
| **3-model average, zero-shot** | 0.3050 | 0.3733 | | |
| **3-model average, fine-tuned** | 0.4770 | 0.5511 | | |

The GEMS zero-shot column deserves a note. `data/cv/v2_*_zeroshot_ensemble.csv`
has columns named `seed0 … seed4`, but they are **not** seeds: they are the five
de-leaked PDBbind pretrain folds (`run_pretrain_folds.sh` calls `score_v2.py`
with `--label fold`, and the CSV writer hard-codes the `seed{s}` header
regardless). The loader reads column `seed2`, which is pretrain fold 2, the
exact checkpoint the fine-tuned arm warm-started from. Verified:
`models/pretrain_copy_final_split.pt`, `models/pretrain_fold2.pt` and
`models/pretrained_f2_ORIGINAL.pt` all have md5 `a59ba2827b3cd3979c06669e3ba87f8f`.
So the GEMS before/after pair is genuinely the same model before and after
fine-tuning, not two different pretrains.

Also note that the two "3-model average" rows in this table are standardised on
the half being scored rather than on validation. That uses no labels, so it
leaks nothing, but it is not identical to the protocol used everywhere else; on
the fine-tuned test row it makes the difference between 0.5511 (own-half stats)
and 0.5508 (validation stats).

---

<a name="3"></a>
## 3. The conversion layer

This is the part that has to be exactly right and that nothing downstream can
repair. Four pipelines, built by different people at different times, print
their predictions in three different conventions. If any conversion is wrong by
a sign or an offset, every combination is invalid, and it would still *look*
plausible, because a sign error preserves |r|.

### 3.1 The common scale

All four models predict the same physical quantity: binding affinity on a
negative-log₁₀ concentration scale.

```
pAff = -log10( K / 1 M )        K is Kd, Ki, IC50 or EC50 in molar
                                higher pAff = stronger binding
                                +1.0 pAff   = 10x tighter

1 pM = 1e-12 M -> pAff 12       1 nM = 1e-9 M -> pAff 9
1 uM = 1e-06 M -> pAff  6       1 mM = 1e-3 M -> pAff 3
```

### 3.2 The three native conventions

| model | what it prints | conversion | source |
|---|---|---|---|
| GEMS18d | `pK / 16` (it trains on the label divided by 16 and multiplies back at inference) | `pAff = raw × 16` | `gems_src/inference.py` |
| Boltz-2, both arms | `affinity_pred_value = log10(IC50 in µM)` | `pAff = 6 − value` | `docs/prediction.md` |
| PLM | pAff directly | none | `PROTOCOL_v2d.md` |

**The 16** is a training-time rescaling inside GEMS's `Dataset.py`: labels are
stored as `pAff / 16` so the regression target sits near zero; the inference
path multiplies back. It is exact, not fitted.

**The 6 is exact and is not fitted.** A micromolar is 10⁻⁶ M, so changing the
unit shifts the logarithm by exactly six:

```
log10( K / 1 uM ) = log10( K / 1 M ) + 6 = -pAff + 6
   =>  pAff = 6 - log10( K / 1 uM )
```

**The sign matters and is easy to get wrong.** Boltz's convention is *lower =
stronger*; pAff is *higher = stronger*. A 10 nM binder is pAff 8 and Boltz value
−2. `tools/test_methods.py` pins this with a hand-computed case: a 10 nM binder
must print Boltz value exactly −2.0, and Boltz −2.0 must convert to pAff exactly
8.0.

### 3.3 The proof that the conversions are right

Each of the four pipelines built its own dataset from the same upstream source
and carried **its own copy of the experimental label** through to its output
file. Those four copies never passed through the connector. After conversion,
they must agree, and they do:

```
label agreement, val  (n=617):  gems vs boltz_lig 5.0e-05
                                gems vs boltz_res 5.0e-05
                                gems vs plm       5.0e-05
label agreement, test (n=446):  gems vs boltz_lig 5.0e-05
                                gems vs boltz_res 5.0e-05
                                gems vs plm       5.0e-05
```

5 × 10⁻⁵ is the PLM files' rounding of pAff to four decimal places. A wrong
conversion would disagree by whole units, not by the fifth decimal. This is the
single most important check in the connector, and it is the reason the
conversions can be asserted rather than argued.

(The check runs on the rows where all four pipelines have a prediction, the
canonical rows at 617 val / 446 test, because that is where all four label copies
exist to compare.)

### 3.4 Free energy

For an equilibrium dissociation constant at standard state 1 M:

```
dG = R T ln( Kd / 1 M ) = -R T ln(10) * pAff

at T = 298.15 K:   1 pAff unit = 1.3642 kcal/mol = 5.7080 kJ/mol
```

with `R = 1.987204258640545e-3 kcal/(mol K)` and `8.31446261815324e-3 kJ/(mol K)`.
The ratio of the two constants is 4.184 exactly, the thermochemical calorie,
which is itself a test in `test_methods.py`.

Ladder, as printed by `run_analysis.py units`:

```
1 pM  = 1e-12 M -> pAff 12.0 -> dG -16.37 kcal/mol   -68.50 kJ/mol
1 nM  = 1e-09 M -> pAff  9.0 -> dG -12.28 kcal/mol   -51.37 kJ/mol
1 uM  = 1e-06 M -> pAff  6.0 -> dG  -8.19 kcal/mol   -34.25 kJ/mol
1 mM  = 1e-03 M -> pAff  3.0 -> dG  -4.09 kcal/mol   -17.12 kJ/mol
```

**Where this is not valid.** The conversion to ΔG is rigorous only for a Kd. It
is close for a Ki under competitive-inhibition assumptions. It is **not**
thermodynamic for an IC50, which depends on substrate concentration through
Cheng-Prusoff, `Ki = IC50 / (1 + [S]/Km)`, and an EC50 is a cellular functional
readout, not an equilibrium constant at all. The constant also assumes 298.15 K;
assays run at 300 to 310 K shift it by 2 to 4 %.

The test half's composition:

| measurement type | n | share |
|---|---:|---:|
| Kd | 354 | 52.4 % |
| IC50 | 230 | 34.1 % |
| Ki | 85 | 12.6 % |
| EC50 | 6 | 0.9 % |

So about two thirds of the test half is interpretable as ΔG without further
assumptions, and any statement in kcal/mol should say so.

### 3.5 The conversion functions

All of them are one-liners in `peptide_ensemble.py`, and all of them have a
round-trip test:

```
molar_to_paff, paff_to_molar, nanomolar_to_paff, micromolar_to_paff
boltz_to_paff, paff_to_boltz
gems_head_to_paff
paff_to_dg, dg_to_paff
ic50_to_ki          (Cheng-Prusoff; same unit in, same unit out)
```

---

<a name="4"></a>
## 4. Building the arena

### 4.1 Row matching

The four pipelines do not cover the same rows. Each row carries a
`dataset_row_id` (`v1_…` or `v1avg_…`) that is stable across all of them, so
matching is by identifier, not by any fuzzy join.

| half | GEMS | `boltz_lig` | `boltz_res` | PLM | **arena** |
|---|---:|---:|---:|---:|---:|
| val | 1,001 | 1,003 | 997 | 617 | **995** |
| test | 718 | 726 | 683 | 446 | **675** |

The arena is the intersection of the three *structure* models:
`ids = sorted(set(gems) & set(boltz_lig) & set(boltz_res))`. The PLM is not part
of the intersection; it enters as a column that is `NaN` where it does not
exist (§6.3), so no row is dropped for lacking a PLM prediction.

### 4.2 Where the missing rows go

The residue arm is a strict subset of the ligand arm (`boltz_res − boltz_lig = 0`
on both halves) so the binding constraint is the residue arm plus GEMS.

- **`boltz_lig` − `boltz_res`**: 6 rows on val, 43 on test. These are rows the
  residue encoding could not build.
- **(`boltz_lig` ∩ `boltz_res`) − GEMS**: 2 rows on val, 8 on test. These are
  absent from GEMS's `pool.csv` entirely; they never entered the GEMS pipeline.
  On test they are:

  ```
  v1_2a50b7643b4a0156      v1_801e712e2bcf8062      v1avg_b49d934df6657f92
  v1_3ed39893869280cf      v1_da48d11d9e2d1d56      v1avg_d887053446493366
  v1_4c100200a0bcf307      v1avg_3cd07df65ee6a868
  ```

  Three carry the `v1avg_` prefix (rows built by averaging replicate
  measurements). Dropping GEMS from the arena would recover the full 683.

- Every arena id is present in `pool.csv`, and every PLM id is inside the arena
  (0 PLM rows fall outside it).

### 4.3 Consequences

Single-model numbers on the arena are **not** the same as each model's own
report on its own rows, and the difference is not negligible:

| model | on its own rows | on the arena |
|---|---:|---:|
| `boltz_lig` | 0.4378 (726 rows) | 0.4425 (675 rows) |
| `boltz_res` | 0.4311 (683 rows) | 0.4354 (675 rows) |

Whenever a single-model number is quoted next to a combination number, both must
be on the arena. Earlier documents mix the two (§15, C8).

### 4.4 What the arena looks like

| | val | test |
|---|---:|---:|
| rows | 995 | 675 |
| distinct assay strings | 472 | 319 |
| truth mean (pAff) | 6.243 | 6.253 |
| truth sd | 1.580 | 1.600 |
| truth range | 2.70 to 11.00 | 2.62 to 10.57 |
| mean MW | 1,569 | 1,615 |
| mean peptide length | 13.8 | 14.4 |
| canonical (PLM covered) | 617 | 446 |
| non-canonical | 378 | 229 |
| cyclic | 124 | 53 |
| linear | 871 | 622 |
| receptor-cluster leak flag | 139 | 70 |

---

<a name="5"></a>
## 5. The subsets

Five named row masks are used throughout. They are **not** invented by the
connector: they come from the upstream evaluation-set annotation.

| subset | definition | test n |
|---|---|---:|
| `all` | everything in the arena | 675 |
| `canonical` | the row is in `eval1_canonical.csv` | 446 |
| `non-canonical` | the row is in `eval2_ncaa.csv` | 229 |
| `linear` | `cyclic_flag == 'Linear'` | 622 |
| `cyclic` | `cyclic_flag == 'Cyclic'` | 53 |

**`canonical` and `has_plm` are the same mask.** Verified: on the 675 test rows,
446 come from `eval1_canonical.csv` and 229 from `eval2_ncaa.csv`, and there are
**zero** rows where PLM coverage disagrees with eval1 membership. So the
"availability group" the combiners partition on is not an artefact of which
model happened to run: it is the canonical/non-canonical biological split, and
the PLM's coverage exactly tracks it. Every arena row is found in one of the two
annotation files (`cyc_type == '?'` count is 0 on both halves).

The two axes are not independent:

| | canonical | non-canonical |
|---|---:|---:|
| linear | 398 | 224 |
| cyclic | 48 | 5 |

Nearly all cyclic peptides are canonical. Cyclisation types among the 53 cyclic
test rows: 35 `SMILES_PROVEN_EXACT`, 17 `HELM_VERIFIED`, 1 `HELM_CAP_OFFSET`.

### 5.1 Why the subsets have to be shown separately

The pooled number is a mixture of two very different regimes:

| model | canonical (446) | non-canonical (229) |
|---|---:|---:|
| `gems` | 0.2638 | **0.6823** |
| `boltz_lig` | 0.2990 | 0.5587 |
| `boltz_res` | 0.3811 | 0.3994 |
| `plm` | 0.3405 | n/a |
| **method 1** | 0.4287 | **0.7037** |

Canonical rows are the hard half (r ≈ 0.26 to 0.43) and non-canonical the easy one
(0.40 to 0.70). Any pooled figure is a weighted blend of the two, and quoting it
alone hides a factor-of-two difference in difficulty. Note also that `boltz_res` is the only model whose performance barely changes
between the halves (0.3811 vs 0.3994, a gap of 0.018, against 0.42 for `gems`
and 0.26 for `boltz_lig`): the residue encoding is the one that most needs a
well-defined residue sequence, and it gains least from the rows where one is
easy to write down.

The linear/cyclic split behaves differently again:

| model | linear (622) | cyclic (53) |
|---|---:|---:|
| `gems` | 0.4561 | 0.3530 |
| `boltz_lig` | 0.4465 | 0.4154 |
| `boltz_res` | 0.4469 | **0.2937** |
| `plm` | 0.3377 | 0.4064 |
| **method 1** | 0.5943 | 0.4346 |
| −MW control | −0.1760 | **−0.4332** |

Two things to state whenever a cyclic number is quoted. **(a)** The residue
encoding degrades on cyclic peptides (0.2937 vs 0.4469) because Boltz does not
enforce intra-chain bond constraints, so the macrocycle never closes and the model
sees a linear peptide with the wrong ends. Its zero-shot cyclic r is negative.
This is representational, not data scarcity: training was 40 % cyclic. **(b)**
Molecular weight is **2.5× more predictive on the cyclic subset** (−0.433) than
on the linear one (−0.176), so a good cyclic number is partly a good size
readout. **(c)** n = 53 over 28 assays: no cyclic difference is individually
significant, and the assay-clustered CI on the cyclic point estimate spans
almost 0.6 (§11.4).

### 5.2 The leak flag

`per_complex_val.csv` carries `test_cluster_shared` and `per_complex_test.csv`
carries `val_cluster_shared`: the row shares a ≥ 90 % receptor-sequence cluster
with a row in the other half. 139 val rows and 70 test rows are flagged.

This matters because **all four components were checkpoint-selected on the
validation half**, so a test row sharing a receptor cluster with validation is
partially compromised by the selection, not only by training. Every result is
therefore reported in two variants:

- **AS-IS**: 995 val → 675 test.
- **LEAK-FREE**: drop the flagged validation rows from the *fit* and the
  flagged test rows from the *score*: 856 val → 605 test.

### 5.3 The leak audit

Cyclic vs linear, on the 683 test rows for which the annotation joins (54 cyclic
/ 629 linear, slightly more than the arena's 53/622, because the audit runs
before the GEMS intersection):

| channel | cyclic | linear |
|---|---|---|
| row id in TRAIN | 0 / 54 (0.0 %) | 0 / 629 (0.0 %) |
| `peptide_seq` in TRAIN | 0 / 54 (0.0 %) | 1 / 629 (0.2 %) |
| `peptide_smiles` in TRAIN | 0 / 54 (0.0 %) | 0 / 629 (0.0 %) |
| `receptor_id` in TRAIN | 0 / 54 (0.0 %) | 0 / 629 (0.0 %) |
| `seq_cluster_90` in TRAIN | 13 / 54 (24.1 %) | 148 / 629 (23.5 %) |
| `assay_id` in TRAIN | 2 / 54 (3.7 %) | 2 / 629 (0.3 %) |
| `peptide_seq` in VAL | 0 / 54 (0.0 %) | 20 / 629 (3.2 %) |
| `seq_cluster_90` in VAL | 7 / 54 (13.0 %) | 134 / 629 (21.3 %) |
| receptor-cluster leak flag | 1 / 54 (1.9 %) | 69 / 629 (11.0 %) |

Cyclic: 28 assays, 26 receptors, 45 distinct peptides.
Linear: 299 assays, 353 receptors, 506 distinct peptides.

**The cyclic subset is cleaner than the linear one on every channel that
matters**: 0 % exact peptide, SMILES and receptor overlap with training, and
1.9 % receptor-cluster flag against 11.0 %. So the cyclic result is not inflated
by leakage; if anything the linear result is. Exact-identity leakage into
training is essentially zero for both.

---

<a name="6"></a>
## 6. Method 1: the de-biased mean

### 6.1 Definition

Two steps, three or four fitted numbers in total.

**Step 1, one offset per model, measured once on validation:**

```
offset_k = mean over the validation rows WHERE MODEL k EXISTS of ( p_ik - y_i )
```

**Step 2, average over whichever models cover the row:**

```
yhat_i = mean over the models available on row i of ( p_ik - offset_k )
```

Output is in **pAff**, directly comparable with an experimental value. No
calibration step, no ranking score, no rescaling.

Measured offsets (AS-IS variant, fitted on all 995 validation rows):

| model | offset (pAff) |
|---|---:|
| `gems` | −0.0242 |
| `boltz_lig` | +0.3897 |
| `boltz_res` | +0.4149 |
| `plm` | −0.3144 |

Under LEAK-FREE (856 validation rows) they move to +0.0469, +0.4626, +0.4700,
−0.2512. The two Boltz arms both predict roughly 0.4 pAff too strong; GEMS is
almost unbiased; the PLM predicts 0.31 too weak.

Coverage on test: 446 rows are averaged over four models, 229 over three.

### 6.2 Why offsets, and not z-scores

The obvious alternative is to standardise each model on validation and average
the z-scores. It is nearly equivalent here (0.5724 vs 0.5730 on test) but it is
worse in three specific ways:

1. **z-scoring divides by σ̂_k, so it changes the model's *scale* as well as its
   level.** The three structure models already have very similar validation
   spreads (σ̂ = 0.999, 0.992, 1.029), so the division buys almost nothing.
2. **A z-scored combination is a ranking score, not an affinity**: mean 0,
   unit variance. Pearson and Spearman are defined on it; MAE, RMSE and bias are
   not. Reporting a z-average in kcal/mol requires a further calibration step
   fitted on validation (§12), i.e. two more parameters.
3. **The offset formulation extends cleanly to partial coverage.** Subtracting
   an additive offset puts all models on the same absolute pAff scale, so a row
   averaged over four models sits on the same scale as one averaged over three.
   A z-average has the same property, but only once the meaning of the z-scores
   with one column absent has been settled.

### 6.3 Missing predictions are `NaN`, never zero

The PLM has no prediction on 229 of the 675 test rows. Those entries are stored
as `NaN` and the reductions (`np.nanmean`) skip them.

Filling them with 0 instead is a natural-looking mistake with a large cost,
because **0 is a legitimate value on the pAff scale**: it means a
1-molar binder. Measured on the real data:

| handling | test r | MAE | bias |
|---|---:|---:|---:|
| `NaN`, skipped (method 1) | **0.5730** | 1.070 | −0.029 |
| zero-filled, averaged over 4 | **0.2256** | 1.374 | −0.440 |
| filled with the model's validation mean, averaged over 4 | 0.5474 | 1.112 | +0.054 |

Zero-filling costs **0.347 of Pearson r**. Even the more defensible mean-fill
costs 0.026, because it dilutes the three real predictions with a constant on a
third of the rows. `test_methods.py` pins the arithmetic of this on synthetic
data: with a partial model covering 60 % of rows and a planted offset of +0.7,
`fit_offsets` recovers 0.683 from the rows where it exists, while a zero-filled
offset is displaced by `(1 − coverage) × mean(y)`, about −2.0 instead of +0.7.

### 6.4 What the de-biasing itself is worth

Subtracting the offsets changes the pooled correlation, because it changes the
*relative level* of the 4-model rows and the 3-model rows:

| | canonical mean | non-canonical mean | gap |
|---|---:|---:|---:|
| truth (test) | 5.920 | 6.900 | **+0.980** |
| raw mean, no offsets | 6.177 | 6.802 | +0.625 |
| de-biased mean | 6.061 | 6.542 | +0.481 |

Within either group the two are **identical**: subtracting a constant from each
column then averaging is the same as averaging then subtracting a constant, so
Pearson r inside a group cannot change. Verified to 1.1 × 10⁻¹⁶ on the
non-canonical rows (both 0.703724) and exactly on the canonical rows (both
0.428676). Pooled, they differ:

| half | raw mean | de-biased mean | Δ |
|---|---:|---:|---:|
| val | 0.5070 (bias +0.185) | **0.5139** (bias +0.014) | **+0.0069** |
| test | **0.5817** (bias +0.137) | 0.5730 (bias −0.029) | **−0.0087** |

Paired assay-clustered bootstrap of the difference on test: **−0.0081, 95 % CI
[−0.021, +0.004], P(Δ>0) = 10 %.**

So: **the de-biasing helps on validation and costs slightly on test, and the
difference is inside the noise.** It is kept for two reasons that have nothing
to do with test r. First, it is what the validation half supported, and the
protocol forbids revisiting a choice on test evidence. Second, it removes the
bias (+0.137 → −0.029), which is what makes MAE, RMSE and a kcal/mol figure
meaningful at all. The raw mean's apparent advantage comes entirely from it
happening to preserve a slightly larger canonical/non-canonical gap on this
particular test half, and the truth's gap (+0.980) is larger than either.

This is recorded because it was never written down anywhere before (§15, C9).

### 6.5 Why averaging gains, in closed form

Model each standardised prediction as signal plus error:

```
z_ik = a * y_i + e_ik ,   Var(e_k) = s^2 ,   Corr(e_j, e_k) = rho  (j != k)
```

with the errors independent of `y`. The averaged error has variance

```
Var[ (1/K) sum_k e_k ] = (s^2 / K^2) * ( K + K(K-1) rho )
                       = s^2 * f ,      f = ( 1 + (K-1) rho ) / K
```

Writing `A = a^2 sigma_y^2` and `B = s^2`, the single-model correlation is
`r1^2 = A / (A + B)` and the average's is `A / (A + f B)`, so

```
r_avg = r1 / sqrt( r1^2 + f (1 - r1^2) ) ,    f = (1 + (K-1) rho) / K
```

`f = 1/K` for independent errors, `f = 1` for identical ones. The formula is
verified against Monte Carlo at six `(K, rho)` settings in `test_methods.py`,
agreeing to better than 3 × 10⁻³ every time.

**Estimating ρ correctly.** ρ is the *error* correlation, and it is not the
correlation between predictions. Under the same model,

```
Corr(z_j, z_k) = r1^2 + rho ( 1 - r1^2 )      =>      rho = ( Corr(z_j,z_k) - r1^2 ) / ( 1 - r1^2 )
```

Plugging the raw prediction correlation into the formula in place of ρ
overstates it and makes the formula conservative. `run_analysis.py math` does
exactly that; the correction is worth recording because with the right estimator
the formula stops being approximate and becomes essentially exact:

| half, arena | K | r₁ | corr(pred) | **ρ (correct)** | f | predicted r_avg with corr(pred) | **predicted with ρ** | **observed** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| val, 3 core, n=995 | 3 | 0.3924 | 0.5154 | **0.4272** | 0.6181 | 0.4604 | **0.4770** | **0.4770** |
| val, 4 models, canonical, n=617 | 4 | 0.3405 | 0.4270 | 0.3518 | 0.5138 | 0.4325 | **0.4510** | **0.4510** |
| test, 3 core, n=675 | 3 | 0.4394 | 0.4536 | 0.3229 | 0.5486 | 0.5229 | **0.5511** | **0.5511** |
| test, 4 models, canonical, n=446 | 4 | 0.3211 | 0.4219 | 0.3554 | 0.5166 | 0.4108 | **0.4267** | **0.4267** |

The corrected prediction matches the observed value to four decimal places in
all four cases. An independent estimate, the correlation between the residuals
of each z-scored prediction after regressing out the truth, gives 0.4274 on the
val/3-core case against the derived 0.4272, confirming the algebra.

**What this says.** The gain is not mysterious and does not need a learned
combiner to extract. It follows from two measured quantities: how good the
models are individually (r₁ = 0.32 to 0.44) and how correlated their errors are
(ρ = 0.32 to 0.43). The error sd falls by √f = 0.72 to 0.79, and everything else is
arithmetic. It also says exactly where further gain would come from: a **fifth
model with lower ρ**, not a cleverer weighting of these four.

---

<a name="7"></a>
## 7. Method 2: grouped least squares

### 7.1 Definition

Rows are grouped by *which models cover them*, here two groups, and each group
gets its own ordinary least-squares fit, fitted on the validation rows of that
group and applied to the test rows of that group:

```
canonical      y = a0 + a1*gems + a2*boltz_lig + a3*boltz_res + a4*plm
non-canonical  y = c0 + c1*gems + c2*boltz_lig + c3*boltz_res
```

9 fitted parameters. Both regressions predict raw pAff and each carries its own
intercept, so the pooled predictions share one absolute scale and the fitted
intercepts carry each group's mean level. Solved with `lstsq` (SVD), so a
rank-deficient design returns the minimum-norm solution. A group with fewer than
`min_rows = 40` validation rows falls back to fitting on all validation rows
carrying the same columns; that fallback never triggers here.

Fitted on validation (AS-IS):

| | intercept | `gems` | `boltz_lig` | `boltz_res` | `plm` | Σ weights |
|---|---:|---:|---:|---:|---:|---:|
| canonical (617 → 446) | +0.7712 | +0.1560 | +0.1868 | +0.1096 | +0.4322 | +0.8846 |
| non-canonical (378 → 229) | −1.5019 | +0.3409 | +0.2536 | +0.5625 | n/a | +1.1570 |

### 7.2 The shared-slope variant

A middle ground between one global fit and two independent ones. The missing
prediction is filled with the validation mean of its own model and an
availability indicator is added:

```
covered      y = (b0 + b_d) + b1*gems + b2*boltz_lig + b3*boltz_res + b4*plm
not covered  y = (b0 + b4*c) + b1*gems + b2*boltz_lig + b3*boltz_res
```

The fill value is a constant on exactly the rows the indicator marks, so the fit
absorbs it into the intercept and the result is **invariant to its choice**.
Verified numerically: replacing the fill with 0.0, 100.0 or −50.0 moves the
predictions by at most 1.7 × 10⁻¹³ and leaves test r at 0.529339 in all three
cases. 6 parameters against grouped_ols's 9, with the three core weights
constrained equal across the two groups.

### 7.3 Both score lower

| combiner | test r (AS-IS) | test r (LEAK-FREE) |
|---|---:|---:|
| method 1, de-biased mean | **0.5730** | **0.5697** |
| method 2, grouped OLS | 0.5381 | 0.5293 |
| method 2b, shared-slope OLS | 0.5293 | n/a |

Paired assay-clustered bootstrap, grouped OLS minus method 1:
**−0.0344, 95 % CI [−0.070, −0.001], P(Δ>0) = 2 %** (AS-IS, 319 assays), and
**−0.0391, [−0.076, −0.003], P = 2 %** (LEAK-FREE, 271 assays). The interval
excludes zero.

### 7.4 Why it scores lower: four diagnostics

**(a) Least squares performs better only where it is fitted.**

| | val (in-sample) | test |
|---|---:|---:|
| de-biased mean | 0.5139 | **0.5730** |
| grouped OLS | **0.5345** | 0.5381 |
| refit on test (post-hoc ceiling, informs nothing) | | 0.6173 |

Least squares exceeds the mean by 0.021 on the rows it was fitted on and falls
short by 0.035 on rows it was not. The gap is the definition of overfitting, measured
directly.

**(b) The group intercepts copy a validation/test difference that does not hold.**

| | canonical | non-canonical | gap |
|---|---:|---:|---:|
| truth, **test** | 5.920 | 6.900 | **+0.980** |
| truth, **val** | 6.148 | 6.397 | **+0.249** |
| de-biased mean | 6.061 | 6.542 | +0.481 |
| grouped OLS | 6.129 | 6.359 | +0.230 |

The gap between the two groups' mean affinity is +0.249 on validation and +0.980
on test, so the halves genuinely differ. Grouped OLS fits a separate intercept per
group and therefore *copies the validation gap* (+0.230), while the de-biased
mean, having no per-group intercept, lands nearer the truth by accident (+0.481).
Setting both group levels to the truth post-hoc: de-biased 0.5879, grouped OLS
0.5807, so the ordering survives and the intercepts are not the whole story, but
they are a large part of it.

**(c) The weights are not identified.** Assay-clustered bootstrap of the
validation fit (1,000 resamples):

*canonical (n = 617, 382 assays)*

```
intercept   +0.7431 +- 0.8736   <-- overlaps 0
gems        +0.1611 +- 0.1122   <-- overlaps 0
boltz_lig   +0.1845 +- 0.0918
boltz_res   +0.1108 +- 0.1048   <-- overlaps 0
plm         +0.4334 +- 0.0848
```

*non-canonical (n = 378, 91 assays)*

```
intercept   -1.4209 +- 0.9978   <-- overlaps 0
gems        +0.3407 +- 0.1552
boltz_lig   +0.2552 +- 0.2051   <-- overlaps 0
boltz_res   +0.5506 +- 0.1437
```

Six of the nine coefficients have a bootstrap sd larger than half their own
value. The fit is estimating numbers it does not have the data to estimate; the
equal-weight combiner assumes them instead, and the held-out results support
that.

**(d) Per-model quality shifts between the halves**, so any weighting learned on
validation is learned on the wrong ordering:

| model | val r | test r | shift |
|---|---:|---:|---:|
| `gems` | 0.3846 | 0.4404 | +0.0557 |
| `boltz_lig` | 0.4020 | 0.4425 | +0.0405 |
| `boltz_res` | 0.3907 | 0.4354 | +0.0447 |
| `plm` | **0.4365** | **0.3405** | **−0.0961** |

The PLM is the *best* model on validation and the *worst* on test. Any fitted
combiner will over-weight it (grouped OLS gives it +0.4322, by far the largest
weight in the canonical group) and pay for it on test. The equal-weight
combiner caps that exposure at 1/K by construction.

---

<a name="8"></a>
## 8. Method 3: an MLP per group

### 8.1 What it is

The same two groups and the same inputs as method 2, with the linear fit
replaced by a one-hidden-layer network, so the comparison isolates exactly the
linear-to-nonlinear step:

```
canonical rows      MLP_A( gems, boltz_lig, boltz_res, plm ) -> pAff
non-canonical rows  MLP_B( gems, boltz_lig, boltz_res )      -> pAff
```

ReLU, Adam, L2 penalty `alpha`, `max_iter = 2000`, sklearn's own early stopping
on a 10 % random inner split with `n_iter_no_change = 20`, and the final
prediction averaged over 5 independently initialised nets.

### 8.2 The centring step, and why it is not cosmetic

Inputs **and the target** are centred on their training means, and the target
mean is added back afterwards, so the net only has to learn deviations from the
group's mean pAff.

Without this, the output level has to come out of the net's own output bias.
Strong weight decay and a low learning rate can prevent it from ever getting
there. The predictions then keep their ordering (Pearson r *inside* each group
is unaffected) but sit at the wrong absolute level, and pooling the two groups
destroys the pooled correlation. This is the same failure mode as method 2's
group intercepts (§7.4b), reached by a different route, and it is invisible when only
within-group metrics are examined.

The level check is printed at every fit and reproduces:

```
AS-IS   canonical      val truth 6.148, val fit 6.139, test pred 6.110
        non_canonical  val truth 6.397, val fit 6.400, test pred 6.444
```

### 8.3 Hyperparameter search: random, not grid

Hyperparameters are drawn at random, log-uniform on every axis, following
Bergstra & Bengio, *JMLR* 13 (2012) 281 to 305: neural-net hyperparameter surfaces
have low effective dimensionality, so at equal budget random draws cover the axes
that matter better than a grid does. Learning rate is inside the search space
for the same reason, and is not a fixed default.

```
SPACE = units (2, 32),  alpha (1e-4, 1e1),  lr (1e-4, 1e-2)
20 draws per net, each scored by 5-fold assay-grouped CV inside validation
```

**Three stages, in deliberately separate files and commands, so the search cannot
read test:**

| stage | what it does | reads test? |
|---|---|---|
| `mlp_combiner.py search` | random search on validation; writes `data/mlp_configs.json` | **no** |
| `mlp_combiner.py score` | refits the saved configs, reads test **once** | yes, once |
| `mlp_combiner.py diagnose` | why method 3 scores as it does | **no** |

The search stage ends by printing `test has not been read`. The chosen configs
are frozen on disk:

| variant / group | units | alpha | lr | val CV r | n val |
|---|---:|---:|---:|---:|---:|
| AS-IS / canonical | 30 | 0.26774 | 0.00200 | 0.4270 | 617 |
| AS-IS / non-canonical | 26 | 6.91243 | 0.00011 | 0.5609 | 378 |
| LEAK-FREE / canonical | 30 | 0.26774 | 0.00200 | 0.4312 | 509 |
| LEAK-FREE / non-canonical | 10 | 0.00312 | 0.00221 | 0.6182 | 347 |

Note the non-canonical group's chosen `alpha` of **6.91** in the AS-IS variant,
near the top of the search range. With 378 rows over 91 assays the search is
asking for as much regularisation as it can get, which is itself evidence about
how much capacity the problem supports.

### 8.4 It also scores lower

| combiner | AS-IS test r | LEAK-FREE test r | in-sample on val (AS-IS) |
|---|---:|---:|---:|
| method 1, de-biased mean | **0.5730** | **0.5697** | 0.5139 |
| method 2, grouped OLS | 0.5381 | 0.5293 | 0.5345 |
| method 3, two MLPs | 0.5418 | 0.5027 | **0.5819** |

Paired assay-clustered bootstrap, method 3 minus method 1:
**−0.0316, 95 % CI [−0.061, −0.003], P(Δ>0) = 2 %** (AS-IS) and
**−0.0657, [−0.117, −0.015], P = 0 %** (LEAK-FREE). The MLP has the *highest*
in-sample score (0.5819) and the *lowest* held-out score under the harder
variant. Per subset (AS-IS):

| combiner | all | linear | cyclic | canonical | non-canonical |
|---|---:|---:|---:|---:|---:|
| method 1 | **0.5730** | **0.5943** | **0.4346** | **0.4287** | **0.7037** |
| method 2 | 0.5381 | 0.5594 | 0.4212 | 0.4140 | 0.6805 |
| method 3 | 0.5418 | 0.5576 | 0.4334 | 0.4163 | 0.6589 |

Method 1 is highest in every subset in every variant.

### 8.5 Diagnostics, answered on validation only

**1. Is the MLP already behind on validation CV, or only on test?**
Pooled assay-grouped 5-fold CV inside validation, identical folds for all three:

```
method 1  de-biased mean      0.5090
method 2  two regressions     0.5005
method 3  two MLPs            0.4801
```

Already behind; the test result is not an artefact of one draw.

**2. Does sklearn's random early-stopping split explain the gap?** sklearn holds
out a *random* fraction, so rows from one assay can sit on both sides of it,
which would leak within-assay information into the stopping decision and could
in principle *flatter* the MLP:

```
random inner split (used by method 3)     0.4801
no early stopping, alpha only             0.4723
assay-grouped inner split                 0.4713
```

Fixing the split makes the MLP slightly *worse*, not better. The random
split was mildly optimistic and the gap is not an artefact of it.

**3. How nonlinear is the MLP output at all?** Regress the MLP's own output on
its own inputs, linearly:

```
canonical:      R2 of a linear map of its inputs onto the MLP output  0.9052
non_canonical:  R2                                                    0.9840
r(MLP, two regressions) 0.9658     r(MLP, de-biased mean) 0.9479
```

90 to 98 % of what the network does is reproducible by a linear function of its own
inputs. The nonlinearity it has learned is a few per cent of its output, and it
does not pay for the variance it costs.

**4. Would nested hyperparameter selection change the result?** The search above picks
hyperparameters once on the whole validation half, which is mildly optimistic
for a number reported on validation. A fully nested run, with outer 5-fold
assay-grouped CV, with 10 random draws re-searched by an inner 5-fold inside
each outer training fold, so no hyperparameter ever sees the rows it is scored
on, and all four combiners on identical outer folds:

```
de-biased mean                                    0.5090
grouped OLS                                       0.5005
MLP, hyperparameters chosen inside each outer fold 0.4912
ridge on the three core models                    0.4576
```

Nesting recovers about half the MLP's deficit (0.4801 → 0.4912) and still leaves
it behind. The conclusion does not depend on how the hyperparameters were
chosen.

### 8.6 Why a bigger net is not the answer

Three reasons, all measurable rather than asserted:

1. **The effective sample size is assays, not rows.** 995 validation rows sit in
   472 assays (mean 2.11 rows per assay, median 1, max 29). A 9-parameter fit
   has ~52 independent units per parameter; a 200-parameter MLP has ~2.
2. **The optimal linear weights are already equal.** The post-hoc linear oracle
   on validation (3 models) is 0.4775 against the de-biased mean's 0.5139 on the
   same rows, so the mean is already *at* the linear ceiling and there is nothing
   for the linear part of a network to find.
3. **The inputs are one monotone signal each.** Three or four correlated
   predictors of one scalar target, all monotone in it, with near-equal optimal
   weights. A hidden layer can only add variance.

---

<a name="9"></a>
## 9. Combiners tried and rejected

Everything in this section was fitted on the 995 validation rows and scored once
on the 675 test rows, exactly like the three implemented methods. **None of them
is a candidate**; they are recorded because they were tried, and because the
pattern across them is the result.

| combiner | fitted params | test r |
|---|---:|---:|
| **de-biased mean (method 1)** | 3 to 4 | **0.5730** |
| weights proportional to each model's validation r | 4 (read off val) | 0.5727 |
| z-average on validation statistics | 0 | 0.5724 |
| rank mean (within-half ranks) | 0 | 0.5667 |
| median of z-scores | 0 | 0.5530 |
| ridge on the 3 core models, α by CV | 4 | 0.5510 |
| gated ridge (separate weights per group) | 8 | 0.5339 |
| grouped OLS (method 2) | 9 | 0.5381 |
| shared-slope OLS (method 2b) | 6 | 0.5293 |
| two MLPs (method 3) | ~200 | 0.5418 |

**The pattern is monotone in fitted capacity.** Everything with zero or three
fitted parameters lands in 0.553 to 0.573; everything that fits weights lands in
0.529 to 0.551. The three parameter-free variants of "average them" (equal weights,
val-r weights, z-average) are within 0.0006 of each other, because the weighting scheme
does not matter, because the optimal weights are equal.

### 9.1 Ridge in detail

Ridge deserves its own note because it is the textbook stacker and because it
demonstrates the equal-weights claim quantitatively. Fitted on the 995
z-scored validation rows, with the design Gram matrix

```
Z^T Z = [[995.00, 582.41, 465.18],
         [582.41, 995.00, 490.96],
         [465.18, 490.96, 995.00]]
```

a 200-point log grid over α ∈ [10⁻², 10³] selects **α = 55.43**, giving

```
w = (0.2630, 0.3031, 0.3266)      b = 6.2429
```

The weights are close to 1/K = 0.3333, which is why ridge and the plain average
agree to 0.0002 on test (0.5510 vs 0.5508). **Sweeping α from 0 to 100 moves
test r by 6.5 × 10⁻⁵.** There is no ridge hyperparameter that matters.

The gated variant, one ridge per group:

| group | n | `gems` | `boltz_lig` | `boltz_res` | b | α |
|---|---:|---:|---:|---:|---:|---:|
| canonical | 617 | 0.2379 | 0.2904 | 0.2244 | 6.2853 | 58.7 |
| non-canonical | 378 | 0.3311 | 0.2621 | 0.5420 | 6.0564 | 23.3 |

The gate finds a *genuine* difference (the residue arm is weighted 0.542 on
non-canonical rows against 0.224 on canonical ones) and is still the worst of
the three linear options on held-out data (0.5339 vs 0.5510 global ridge and
0.5508 for the average). Finding a real pattern and profiting from it are
different things.

### 9.2 The perfect gate, as a ceiling

A gate is a linear model allowed to change its weights according to a property
of the row. The *upper bound* for any such scheme is to refit within each group
on the rows being scored, which is post-hoc, uses the labels it is judged on and
informs nothing:

| | validation | test |
|---|---:|---:|
| linear oracle, 3 models (no gate) | 0.4775 | 0.5525 |
| perfect gate on canonical/non-canonical | 0.4933 | 0.6010 |
| **gain from perfect gating** | **+0.0157** | **+0.0486** |
| perfect gate on cyclic/linear | 0.5089 | 0.5608 |

**This demonstrates why the selection rule exists.**
A perfect canonical gate is worth +0.049 on test and only +0.016 on validation.
A recommendation built on the test number, that gating on the canonical flag is
worth five points, would have been built on a quantity that is three times
smaller on the half where decisions are allowed to be made, and every *actual*
gated combiner (grouped OLS, gated ridge, two MLPs) loses on held-out data
anyway.

### 9.3 Historical variants, from the earlier three-model era

Recorded from the superseded scripts, for provenance. These predate the PLM and
predate the current arm selection, so their absolute numbers are not comparable
to §11:

| variant | outcome |
|---|---|
| GEMS 5-pretrain-fold ensemble instead of 5 seeds | ridge 0.4832 with `boltz_lig` only |
| splitting `boltz_lig` into its two affinity heads (mutual r = 0.864) | reduces ridge: 0.4885 → 0.4751 |
| adding untuned Boltz-2 to GEMS + `boltz_lig` | +0.0002 on the linear ceiling |
| MLP over GEMS + `boltz_lig` + untuned + MW | test 0.5351, but only +0.016 replicates inside validation |
| adding −MW as a fourth averaged feature | *worse* (0.5074 vs 0.5437): a weak feature gets the same 1/K weight as a strong one |
| adding the untuned Boltz head as a feature | oracle ceiling moves 0.5452 → 0.5479, i.e. +0.003 |

Two of these are worth keeping as statements. **A weak feature averaged in at
equal weight is harmful**: this is the one real cost of equal
weighting, and it is why the feature set has to be curated even though the
combiner is not fitted. And **the untuned Boltz-2 affinity head is essentially a
molecular-size readout** (r = −0.771 with MW), so it adds size, not information.

### 9.4 A degenerate arm, and why `spread` is reported

`per_complex_test.csv` carries a `pred_shrinkinit` column from a shrink-and-
perturb initialisation experiment on the residue arm:

| column | test r | sd of predictions | spread σ̂/σ_y |
|---|---:|---:|---:|
| `pred_stock` (zero-shot) | 0.0587 | 0.6147 | 0.3849 |
| **`pred_shrinkinit`** | **0.0993** | **0.0011** | **0.00066** |
| `pred_epoch13` (selected) | 0.4311 | 0.9809 | 0.6142 |
| `pred_epoch50` | 0.3591 | 0.8667 | 0.5427 |

The shrink-init arm predicts a **constant**, spread 6.6 × 10⁻⁴, and still
posts r = 0.099 and a plausible MAE, because a constant near the mean
of a 1.6-sd distribution is not far from anything. This is why every table in
this document reports the spread ratio alongside r and MAE: it is the guard
against a degenerate predictor scoring well on metrics that cannot detect it.

---

<a name="10"></a>
## 10. The selection protocol

Two rules, both enforced in code rather than by convention.

### 10.1 Selection happens on validation

Every choice (which checkpoint, which arm, which combiner, which arena, which
subset gets reported) is made on the validation half. The test half is read
once, at the end.

`select_on_validation()` implements the ranking: assay-grouped 5-fold
cross-validation *inside* the validation half, repeated over 5 shuffles of the
assay ordering, folds split on **assays** and never on rows (rows sharing an
assay share a receptor, a protocol and an experimental batch, and are not
independent observations).

Result, the ranking that selected method 1:

| combiner | val CV r | sd over 5 shuffles |
|---|---:|---:|
| **`debiased_mean`** | **0.5043** | 0.0023 |
| `grouped_ols` | 0.4917 | 0.0128 |
| `shared_ols` | 0.4688 | 0.0109 |

Note the sd column as well as the mean: the equal-weight combiner is not only
the best, it is **five times more stable across shuffles** (0.0023 against
0.0109 to 0.0128), because it has nothing to re-estimate when the folds move.

The corresponding ranking from `mlp_combiner.py diagnose`, on identical pooled
folds including method 3, gives 0.5090 / 0.5005 / 0.4801, the same order.

### 10.2 Anything refit on the rows it is scored on is labelled post-hoc

`linear_ceiling()` and `perfect_gate()` both use the labels they are evaluated
against. They are upper bounds, not held-out estimates, and they are labelled
`post-hoc, informs nothing` at every point of use. §9.2 shows why this labelling
matters.

### 10.3 A z-scored combination is a ranking score, not an affinity

Pearson and Spearman are valid on it; MAE and RMSE are not. Method 1, method 2
and method 3 all output pAff directly and need no calibration. The
`IN_PAFF` set in `peptide_ensemble.py` records which combiners have this
property, and `calibrate()` / `variance_match()` (§12) exist for the ones that
do not.

### 10.4 The combiner list is closed

`combine()` raises on an unrecognised method name with the message

```
'<name>' is not implemented. Agreed combiners: ['debiased_mean', 'grouped_ols',
'shared_ols']; add further ones deliberately, not by default.
```

This is deliberate. New combiners are added by decision, not by an analysis
script quietly acquiring one.

---

<a name="11"></a>
## 11. Results

### 11.1 Headline

**Method 1, the de-biased mean, fitted on 995 validation rows, scored once on
675 test rows:**

| | AS-IS | LEAK-FREE |
|---|---:|---:|
| rows fitted / scored | 995 → 675 | 856 → 605 |
| **Pearson r** | **0.5730** | **0.5697** |
| best single model | 0.4425 (`boltz_lig`) | 0.4395 (`gems`) |
| **Δ over best single model** | **+0.1319** | **+0.1316** |
| **95 % CI (paired, assay-clustered)** | **[+0.071, +0.204]** | **[+0.071, +0.197]** |
| P(Δ > 0) | 100 % | 100 % |
| assays resampled | 319 | 271 |
| MAE | 1.070 pAff = 1.460 kcal/mol | 1.076 pAff = 1.467 kcal/mol |
| RMSE | 1.316 | 1.330 |
| bias | −0.029 | −0.134 |
| spread σ̂/σ_y | 0.500 | 0.500 |

**Removing the leak costs 0.0033 of r**, so the leak is not a material driver of
the result.

### 11.2 Per subset

AS-IS, everything fitted on validation:

| | all | linear | cyclic | canonical | non-canonical |
|---|---:|---:|---:|---:|---:|
| n | 675 | 622 | 53 | 446 | 229 |
| `gems` | 0.4404 | 0.4561 | 0.3530 | 0.2638 | 0.6823 |
| `boltz_lig` | 0.4425 | 0.4465 | 0.4154 | 0.2990 | 0.5587 |
| `boltz_res` | 0.4354 | 0.4469 | 0.2937 | 0.3811 | 0.3994 |
| `plm` | 0.3405 | 0.3377 | 0.4064 | 0.3405 | n/a |
| **method 1** | **0.5730** | **0.5943** | **0.4346** | **0.4287** | **0.7037** |
| method 2 | 0.5381 | 0.5594 | 0.4212 | 0.4140 | 0.6805 |
| −MW control | −0.2017 | −0.1760 | −0.4332 | −0.1971 | −0.2611 |

LEAK-FREE:

| | all | linear | cyclic | canonical | non-canonical |
|---|---:|---:|---:|---:|---:|
| n | 605 | 553 | 52 | 380 | 225 |
| `gems` | 0.4395 | 0.4588 | 0.3526 | 0.2379 | 0.6835 |
| `boltz_lig` | 0.4277 | 0.4311 | 0.4151 | 0.2676 | 0.5759 |
| `boltz_res` | 0.4345 | 0.4478 | 0.2949 | 0.3849 | 0.3984 |
| `plm` | 0.3491 | 0.3528 | 0.4093 | 0.3491 | n/a |
| **method 1** | **0.5697** | **0.5942** | **0.4352** | **0.4118** | **0.7081** |
| method 2 | 0.5293 | 0.5568 | 0.4075 | 0.3967 | 0.6768 |
| −MW control | −0.2126 | −0.1862 | −0.4331 | −0.1982 | −0.2735 |

The combination improves on the best single model in **every** subset of **both**
variants.

### 11.3 What each component contributes

**Leave one out** (method 1, fitted on val, scored once on test):

| models | n | test r | Δ from all four |
|---|---:|---:|---:|
| all four | 675 | **0.5730** | |
| drop `gems` | 675 | 0.5363 | **−0.0367** |
| drop `boltz_res` | 675 | 0.5424 | −0.0306 |
| drop `plm` | 675 | 0.5511 | −0.0219 |
| drop `boltz_lig` | 675 | 0.5582 | −0.0148 |

Every model earns its place, and **GEMS contributes the most** (−0.037 if
removed) despite not being the best single model. Splitting the leave-one-out by
subset shows why:

| drop | all | canonical | non-canonical |
|---|---:|---:|---:|
| none dropped (all four) | 0.5730 | 0.4287 | 0.7037 |
| `gems` | 0.5363 | **0.4447** | **0.5524** |
| `boltz_lig` | 0.5582 | 0.4283 | 0.7034 |
| `boltz_res` | 0.5424 | **0.3805** | 0.6932 |
| `plm` | 0.5511 | 0.3929 | 0.7037 |

GEMS's value is concentrated entirely in the **non-canonical** half, where only
three models exist and GEMS is by far the best of them (0.6823 against 0.5587
and 0.3994): removing it costs **0.151** there. On the canonical half, where the
PLM is also present, removing GEMS actually *helps* by 0.016. `boltz_res` is the
mirror image: it is the best canonical model (0.3811) and removing it costs
0.048 there while costing 0.010 on the non-canonical half. `boltz_lig` is the
one component that is close to redundant: removing it changes the non-canonical
figure by 0.0003, because `boltz_res` covers the same ground.

A direct redundancy measure agrees. Regressing each model on the other three
(canonical rows, n = 446) gives R² = 0.388 (`gems`), 0.366 (`boltz_lig`),
0.242 (`boltz_res`), 0.227 (`plm`), so the PLM and the residue arm are the least
reproducible from the rest, which is why they survive the leave-one-out on the
subset where they exist.

**The full lattice**, all fifteen non-empty subsets of the four models:

| models | n | test r |
|---|---:|---:|
| `gems` + `boltz_lig` + `boltz_res` + `plm` | 675 | **0.5730** |
| `gems` + `boltz_res` + `plm` | 675 | 0.5582 |
| `gems` + `boltz_lig` + `boltz_res` | 675 | 0.5511 |
| `gems` + `boltz_lig` + `plm` | 675 | 0.5424 |
| `boltz_lig` + `boltz_res` + `plm` | 675 | 0.5363 |
| `gems` + `boltz_res` | 675 | 0.5327 |
| `boltz_lig` + `boltz_res` | 675 | 0.5096 |
| `gems` + `boltz_lig` | 675 | 0.5050 |
| `boltz_lig` + `plm` | 675 | 0.5040 |
| `gems` + `plm` | 675 | 0.4918 |
| `boltz_res` + `plm` | 675 | 0.4698 |
| `boltz_lig` | 675 | 0.4425 |
| `gems` | 675 | 0.4404 |
| `boltz_res` | 675 | 0.4354 |
| `plm` | 446 | 0.3405 |

**Strictly monotone in the number of models**: every 4-subset (0.5730) exceeds
every 3-subset (0.5363 to 0.5582), which exceeds every 2-subset (0.4698 to
0.5327), which exceeds every 1-subset (0.3405 to 0.4425). No exceptions.

The best *pair* is `gems` + `boltz_res` (0.5327), which exceeds
`gems` + `boltz_lig` (0.5050) even though `boltz_lig` is marginally the better
single model (0.4425 vs 0.4354), because GEMS agrees with `boltz_lig` at 0.554
and with `boltz_res` at only 0.425. At this level of individual accuracy,
**disagreement is worth more than accuracy**.

**Paired bootstrap against each component, on the rows that component covers:**

| baseline | n | Δ | 95 % CI | P(Δ>0) |
|---|---:|---:|---|---:|
| `boltz_res` | 675 | +0.1345 | [+0.028, +0.257] | 99 % |
| `boltz_lig` | 675 | +0.1319 | [+0.071, +0.204] | 100 % |
| `gems` | 675 | +0.1316 | [+0.077, +0.190] | 100 % |
| `plm` | 446 | +0.0929 | [−0.019, +0.217] | 95 % |

### 11.4 Uncertainty, per subset

Absolute assay-clustered 95 % intervals for method 1 (4,000 resamples; empty
`assay_id` rows given their own cluster, §15 C1):

| subset | n | clusters | r | 95 % CI |
|---|---:|---:|---:|---|
| all | 675 | 320 | 0.5730 | [0.442, 0.679] |
| linear | 622 | 297 | 0.5943 | [0.460, 0.699] |
| cyclic | 53 | 28 | 0.4346 | [0.080, 0.674] |
| canonical | 446 | 289 | 0.4287 | [0.254, 0.569] |
| non-canonical | 229 | 32 | 0.7037 | [0.379, 0.846] |

The intervals are wide, and deliberately so. Resampling rows instead of assays
would give intervals several times too narrow. The cyclic interval spans almost
0.6 on 53 rows over 28 assays, and the non-canonical interval spans 0.47 on 229
rows over only **32** assays, so that subset has many rows but very few
independent units.

Comparisons between combiners always use the *paired* bootstrap, in which both
methods are evaluated on the same resample, so the shared variation in the test
draw cancels. That is why the difference intervals (§11.1, ±0.07) are much
tighter than the two separate absolute intervals (±0.12) would suggest.

### 11.5 Inter-model correlations: the source of the gain

On the canonical rows, where all four exist:

*validation (n = 617)*

| | `gems` | `boltz_lig` | `boltz_res` | `plm` |
|---|---:|---:|---:|---:|
| `gems` | 1.0000 | 0.5026 | 0.4091 | 0.3979 |
| `boltz_lig` | 0.5026 | 1.0000 | 0.4073 | 0.4308 |
| `boltz_res` | 0.4091 | 0.4073 | 1.0000 | 0.4140 |
| `plm` | 0.3979 | 0.4308 | 0.4140 | 1.0000 |

*test (n = 446)*

| | `gems` | `boltz_lig` | `boltz_res` | `plm` |
|---|---:|---:|---:|---:|
| `gems` | 1.0000 | 0.5535 | 0.4253 | 0.4244 |
| `boltz_lig` | 0.5535 | 1.0000 | 0.4179 | 0.3886 |
| `boltz_res` | 0.4253 | 0.4179 | 1.0000 | 0.3217 |
| `plm` | 0.4244 | 0.3886 | 0.3217 | 1.0000 |

Four models each correlating 0.34 to 0.44 with the truth, agreeing with each other
at only 0.32 to 0.55. **The two Boltz arms are the same architecture fine-tuned on the same training
split, differing in how the peptide is tokenised, and they agree at only 0.42.** That is less than GEMS agrees
with `boltz_lig` (0.55). The input encoding, not the architecture, is carrying
most of the diversity, and the PLM, which sees no structure at all, is the most
decorrelated from the residue arm (0.32).

For completeness, how far apart the three combiners' outputs are on test:

| | method 1 | method 2 | method 2b |
|---|---:|---:|---:|
| method 1 (de-biased) | 1.0000 | 0.9535 | 0.9811 |
| method 2 (two regr.) | 0.9535 | 1.0000 | 0.9428 |
| method 2b (shared) | 0.9811 | 0.9428 | 1.0000 |

They are all producing nearly the same ranking. The 0.03 to 0.04 of r that
separates them lives in the last 5 % of disagreement.

### 11.6 How much the arm choices matter

Refitting the whole combination with each of the thirteen PLM arms in turn
(post-hoc; the arm was already fixed on validation r):

| PLM arm | plm val r | plm test r | 4-model test r |
|---|---:|---:|---:|
| `A_ft_lr5e-4` | 0.4263 | 0.3975 | 0.5751 |
| `A_ft_lr2e-4` / `A_ppi_ft` | 0.4139 | 0.3582 | 0.5746 |
| **`B_peptide_only`** (selected on val) | **0.4365** | **0.3405** | **0.5730** |
| `A_ft_lr1e-4` | 0.4277 | 0.3649 | 0.5728 |
| `A_pep_lr2e-4` | 0.3920 | 0.3474 | 0.5713 |
| `A_pep_lr3e-5` | 0.2969 | 0.2781 | 0.5685 |
| `A_ppi_only` | 0.3288 | 0.1815 | 0.5658 |
| `A_ft_lr3e-5` | 0.4239 | 0.2949 | 0.5644 |
| `A_peptide_only` / `A_pep_lr1e-4` | 0.3888 | 0.3201 | 0.5628 |
| `B_ppi_ft` | 0.4195 | 0.2772 | 0.5614 |
| `B_ppi_only` | 0.2958 | 0.1873 | 0.5576 |

The whole range is **0.5576 to 0.5751**, a span of 0.0175, while the underlying
PLM arm's own test r ranges over 0.18 to 0.40, a span of 0.22. Averaging absorbs
more than 90 % of the variation in one component's quality. The
validation-selected arm lands third of thirteen; the best possible post-hoc
choice would have bought +0.0021. **The selection rule cost the combination
essentially nothing, even though it cost the PLM 0.057 on its own.** This is a
strong argument for equal weighting: it makes the pipeline robust to
exactly the decision that the selection rule is least able to get right.

### 11.7 What the fine-tuning was worth, at the combination level

| | val | test |
|---|---:|---:|
| 3-model average, zero-shot | 0.3050 | 0.3733 |
| 3-model average, fine-tuned | 0.4770 | 0.5511 |
| 4-model de-biased mean, fine-tuned | 0.5139 | **0.5730** |

Fine-tuning the three structure models is worth +0.178 at the combination level
on test; adding the PLM is worth a further +0.022 overall and **+0.0358 on the
canonical rows where it actually exists** (0.3929 → 0.4287; paired bootstrap
+0.0362, 95 % CI [+0.000, +0.073], P = 98 %).

---

<a name="12"></a>
## 12. Calibration, compression and the disclosures

### 12.1 The two calibration maps

For a combiner whose output is *not* already in pAff (a z-average, a rank mean),
two maps back to the physical scale, both fitted on validation:

**Least squares**, minimising squared error:

```
(a, b) = argmin sum_val ( y - a*score - b )^2      ->   a = 0.9159,  b = 6.2429
```

**Variance matching**, matching the label spread instead:

```
a = sd(y_val) / sd(score_val),   b = mean(y_val) - a*mean(score_val)
                                                  ->   a = 1.9203,  b = 6.2429
```

Pearson r is invariant under `score -> a*score + b` for `a > 0`, so the two
differ only in the error metrics and the dynamic range:

| calibration | r | MAE | RMSE | spread σ̂/σ_y |
|---|---:|---:|---:|---:|
| least squares | 0.5508 | 1.101 | 1.343 | 0.466 |
| variance matched | 0.5508 | 1.202 | 1.500 | 0.977 |

Least squares minimises error by shrinking toward the mean; variance matching
preserves the true spread at the cost of a 9 % larger MAE. **Neither is needed
for the reported result** (method 1 outputs pAff directly) but the pair is
what makes the trade-off explicit, and `test_methods.py` pins both: calibration
must not move Pearson r (verified to 1e-12), and variance matching must give
spread 1.

### 12.2 The compression disclosure

The reported prediction correlates with the experimental value but spans a
narrower range than the data:

| | test |
|---|---:|
| sd of the experimental labels | 1.600 pAff |
| sd of the method 1 predictions | 0.801 pAff |
| **spread ratio** | **0.500** |
| slope of truth regressed on prediction | 1.145 |
| MAE | 1.070 pAff = 1.460 kcal/mol |

The predictions pull toward the middle of the distribution. Regressing
prediction on truth gives slope 0.287 and intercept 4.431, so **a complex whose
true pAff is 9 is predicted at about 7.0, and one at 4 is predicted at about
5.6.** Ordering is preserved (which is what the reported Pearson and Spearman
coefficients measure) but the absolute values understate how strong the
strongest binders are and how weak the weakest are.

This is expected and is not a defect of the combination: averaging several
imperfect predictors cancels their independent errors and, with them, part of the
true signal, so the average is necessarily less variable than the quantity it
estimates. But it means **the reported MAE of 1.46 kcal/mol must not be read as
a calibrated error on an individual complex.** Any downstream use requiring
absolute affinities rather than a ranking would need an explicit
variance-matching step (§12.1), fitted on validation, which restores the dynamic
range at the cost of a larger mean absolute error.

Note that every individual component compresses too (spreads 0.61 to 0.69, §2.3)
so the compression is inherited, not created by averaging. Averaging takes it
from ~0.65 to 0.50.

### 12.3 The effective-sample-size disclosure

Measurements are grouped into assays, and measurements from one assay share a
target, a protocol and an experimental batch, so they are not independent
observations. The test rows are distributed very unevenly:

| | test | val |
|---|---:|---:|
| rows | 675 | 995 |
| distinct assay clusters | 320 | 472 |
| clusters contributing exactly one row | 222 | 314 |
| rows in the ten largest assays | 228 (33.8 %) | n/a |
| largest single assay | 41 rows | 29 rows |
| mean rows per assay | 2.11 | 2.11 |

The information content is closer to the 320 assays than to the 675 rows, and a
confidence interval computed by resampling rows would be too narrow. Every
interval in this document comes from an assay-clustered bootstrap: assays, not
rows, are resampled with replacement, so the within-assay correlation survives
into the resample.

---

<a name="13"></a>
## 13. Correctness testing

`tools/test_methods.py` runs 55 checks on data with **known answers**: 49
explicit assertions plus six Monte-Carlo agreement checks. No project data is
involved. All pass. It takes 11 seconds.

**1. Unit conversions**, against textbook values computed by hand: 1 nM → pAff 9
exactly; 500 nM → 6.301029995664; the Boltz sign convention (a 10 nM binder must
print exactly −2.0, and −2.0 must convert back to 8.0); GEMS raw 0.5 → 8.0; every
round trip to 1e-12 or better.

**2. Free energy**, against standard values at 25 °C: ΔG for Kd = 1 nM must equal
`R T ln(1e-9)` = −12.278 kcal/mol; ΔG for 1 µM must be ≈ −8.185 (literature
−8.2); the kJ/kcal ratio must be exactly 4.184; Cheng-Prusoff at [S] = Km must
halve the IC50.

**3. Metrics**, against scipy and numpy reference implementations: Pearson,
Spearman, MAE, RMSE, bias to 1e-12; a perfect predictor scores r = 1 and MAE = 0.

**4. The combiner's exact properties**, on 4,000 synthetic rows with **planted
offsets** (0.0, +0.40, −0.25):

- `fit_offsets` recovers all three planted offsets to within noise (0.035, 0.409,
  −0.264);
- the de-biased mean and the raw mean have **identical** Pearson r to 1e-12
  (shifting each column then averaging is the same as averaging then shifting);
- de-biasing removes the bias; the raw mean keeps it, at exactly `mean(offsets)`;
- calibration and variance matching preserve r to 1e-12;
- variance matching gives spread 1.

**5. Partial coverage**, with a fourth model present on only 60 % of rows and a
planted offset of +0.7:

- the offset is recovered from its own rows (0.683), since `nanmean` skips the rest;
- the other three offsets are **bit-identical** with and without the partial
  model present;
- no `NaN` leaks into the output;
- rows *without* the fourth model are bit-identical to the 3-model result;
- adding the partial model improves r;
- zero-filling displaces the offset by exactly `(1 − coverage) × mean(y)`.

**6. The averaging formula against Monte Carlo**, at six (K, ρ, σ_e) settings
with 400,000 samples each and errors constructed to have exact equicorrelation:

| K | ρ | σ_e | f | r₁ (sim) | formula | simulated |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0.0 | 1.0 | 0.3333 | 0.7074 | 0.8662 | 0.8663 |
| 3 | 0.5 | 1.0 | 0.6667 | 0.7066 | 0.7741 | 0.7740 |
| 3 | 0.9 | 1.0 | 0.9333 | 0.7060 | 0.7181 | 0.7181 |
| 5 | 0.3 | 2.0 | 0.4400 | 0.4479 | 0.6026 | 0.6026 |
| 2 | 0.6 | 0.5 | 0.8000 | 0.8941 | 0.9126 | 0.9126 |
| 10 | 0.2 | 1.5 | 0.2800 | 0.5558 | 0.7841 | 0.7843 |

**7. Ridge**, closed form against sklearn at four α values (agree to 1e-10), and
the α → 0 limit recovering OLS.

**8. Bootstrap calibration**, on synthetic data with a *known* true correlation:
300 assays × 4 rows, population r = 0.5, 200 independent trials. The 95 %
assay-clustered interval covered the true value in **190/200 trials (95 %)**:
nominal coverage, empirically confirmed.

---

<a name="14"></a>
## 14. Limitations

1. **One split.** Everything rests on one validation/test partition. Nothing in
   the connector is cross-validated across splits, and no confidence interval
   here accounts for split-to-split variation.

2. **All four components were checkpoint-selected on validation**, and 70 test
   rows share a ≥ 90 % receptor cluster with a validation row. The LEAK-FREE
   variant bounds the effect at **0.0033 of r**, but it removes only the receptor
   channel; it cannot remove selection pressure transmitted through anything
   else.

3. **The PLM covers 66 % of rows.** Every conclusion about the fourth model rests
   on the canonical half, where the models are collectively *weaker* (r ≈ 0.43)
   than on the non-canonical half (0.70).

4. **The non-canonical subset has 229 rows over only 32 assays.** Its 0.7037 has
   an interval of [0.379, 0.846]. It is the smallest effective sample
   in the analysis despite having the second-largest row count.

5. **The cyclic subset has 53 rows over 28 assays**, and MW alone reaches −0.433
   on it. No cyclic comparison in this document is individually significant, and
   the size confound has to be quoted with any cyclic number.

6. **The residue arm cannot represent macrocycles.** Boltz does not enforce
   intra-chain bond constraints, so disulfides and head-to-tail cycles never
   close. `boltz_res` therefore contributes least exactly where the chemistry is
   most distinctive.

7. **The reported prediction is compressed** (spread 0.500). MAE in kcal/mol is
   not a calibrated per-complex error (§12.2).

8. **`assay_id` is not perfectly clean.** Two test rows carry an empty
   `assay_id`; the shipped `assay_bootstrap` pools them into one cluster while
   other scripts treat them as separate singletons (§15, C1). The effect is
   ≤ 0.007 on an interval bound and zero on any point estimate.

9. **The `all` figure is a mixture.** 66 % canonical at r ≈ 0.43 and 34 %
   non-canonical at 0.70. Quoting 0.5730 alone overstates performance on the
   harder half and understates it on the easier one.

10. **Equal weighting is only safe with a curated feature set.** A weak feature
    averaged in at 1/K is harmful: adding −MW as a fourth feature cost
    0.036 in the historical three-model configuration (§9.3). The combiner is
    parameter-free; the decision about *what* to combine is not.

11. **Nothing here is calibrated for a prospective screen.** The offsets are
    measured on this validation half, against this mix of measurement types
    (52 % Kd), on peptides of this size. A different assay mix would need them
    re-measured.

---

<a name="15"></a>
## 15. Corrections to earlier documents

Ten discrepancies were found by re-deriving. **None changes a headline result.**

**C1: the bootstrap's assay clustering is inconsistent between two files.**
`peptide_ensemble.assay_bootstrap` keys clusters on the raw `assay_id`, so the
two test rows with an *empty* `assay_id` are pooled into one cluster: 319
clusters. `tools/score_v2.py` and the table in `THESIS_DISCLOSURES.md` give each
such row its own cluster: 320 clusters, 222 singletons. Both conventions
reproduce exactly; they differ only in the interval bounds:

| subset | disclosure table (320 clusters) | shipped `assay_bootstrap` (319) |
|---|---|---|
| all | [0.442, 0.679] | [0.436, 0.681] |
| linear | [0.460, 0.699] | [0.462, 0.697] |
| canonical | [0.254, 0.569] | [0.261, 0.573] |
| cyclic | [0.080, 0.674] | identical |
| non-canonical | [0.379, 0.846] | identical |

Maximum difference on any bound: 0.007. Point estimates are unaffected. This
document uses the 320-cluster convention in §11.4, matching the disclosures.

**C2: the averaging formula's ρ was estimated with the wrong quantity.**
`run_analysis.py math` and `ENSEMBLE_METHODS.md` §4 estimate ρ as the
correlation between *predictions* (0.5154 on validation), but the formula wants
the correlation between *errors*. The correct estimator is
`rho = (corr_pred − r1²)/(1 − r1²)` = **0.4272**, giving f = 0.6181 and a
predicted `r_avg` of **0.4770** against the observed 0.4770, exact to four
decimals, in all four half × arena combinations (§6.5), where the old estimator
predicted 0.4604 against an observed 0.4770. `ENSEMBLE_METHODS.md`'s
parenthetical that the estimate "upper-bounds the error correlation, so the
formula is mildly conservative" is correct in direction; the conservatism is
removable exactly.

**C3: `ENSEMBLE_RESULTS.md` is two generations stale and should not be
quoted.** It predates the PLM and predates the current GEMS arm. Its GEMS
component is the **5-seed ensemble** (arena r 0.4188), which the project rule
forbids as a final arm; its headline is the 3-model z-average at 0.5437; and its
`ridge`/`mlp` rows are cross-validated *inside the test half*, which the current
protocol forbids. Superseded by §11 of this document.

**C4: `ENSEMBLE_METHODS.md`'s headline is the 3-model z-average, not method 1.**
Its "r = 0.5508 (leak-free 0.5477) … +0.110, 95 % CI [+0.053, +0.178]"
reproduces exactly (0.5508; +0.1095, CI [+0.053, +0.178]) but is the
three-model, z-scored, no-PLM combination. The current headline is **0.5730,
+0.1319, [+0.071, +0.204]**. The mathematics in that document is otherwise
sound and remains the reference for the derivations.

**C5: `ENSEMBLE_METHODS.md`'s ridge constants are grid-dependent.** It quotes
α = 56.23 and, for the gated variant, weights (0.2476, 0.3087, 0.2322) /
(0.3363, 0.2568, 0.5622) with gated test r = 0.5332. Re-derived on a 200-point
log grid over [10⁻², 10³]: α = **55.43**, global w = (0.2630, 0.3031, 0.3266),
gated w = (0.2379, 0.2904, 0.2244) / (0.3311, 0.2621, 0.5420), gated test r =
**0.5339**. The Gram matrix, the intercept 6.2429 and both calibration constants
(0.9159, 1.9203) reproduce exactly. Since sweeping α over [0, 100] moves test r
by 6.5 × 10⁻⁵, none of this matters, but the quoted digits are grid artefacts,
not properties of the data.

**C6: the zero-shot CSVs have misleading column names.** `score_v2.py` writes
headers `seed{s}` regardless of its `--label` argument, so
`data/cv/v2_*_zeroshot_ensemble.csv` has columns `seed0 … seed4` that are
actually pretrain **folds** 0 to 4. `peptide_ensemble.load` reads `seed2`, which is
correct (fold 2 is the warm start of the fine-tuned arm, md5
`a59ba2827b3cd3979c06669e3ba87f8f`), but it reads like a seed index and is not
one.

**C7: the arena also loses two rows on the validation side.**
`COMBINATION_PLAN.md` records the eight test rows absent from GEMS's `pool.csv`
(correct, and verified absent from both `pool.csv` and the GEMS prediction file)
but does not mention that validation loses two the same way
(`v1_048b4b2f778a943c`, `v1_899598d442dd4734`), which is why the validation
arena is 995 and not 997.

**C8: single-model numbers are quoted on inconsistent row sets.**
`COMBINATION_PLAN.md`'s component table gives `boltz_lig` test r = 0.4378 and
`boltz_res` = 0.4311; those are each model's own row set (726 and 683). On the
shared 675-row arena they are 0.4425 and 0.4354. Both are right; they are not
comparable to each other or to any combination number.

**C9: the de-biasing costs a little test r, and this was never recorded.**
The plain mean with no offsets scores **0.5817** on test against method 1's
0.5730 (§6.4). It scores *lower* on validation (0.5070 vs 0.5139), the paired
bootstrap of the difference is −0.0081 with CI [−0.021, +0.004], and the raw
mean carries a +0.137 pAff bias that makes its MAE and any kcal/mol figure
misleading. The choice is validation-supported and defensible, but the test-side
cost should be stated rather than discovered.

**C10: "320 distinct assays" is 319 distinct assay *strings*.**
`THESIS_DISCLOSURES.md` reports 320 assays and 222 singletons in the test half.
There are 319 distinct `assay_id` values, one of which is the empty string
covering 2 rows; splitting those gives 320 clusters and 222 singletons. Same
convention question as C1, self-consistent within that document.

### 15.1 What was re-derived and matched exactly

For completeness, the following reproduced to every printed digit: all label
agreements (5.0e-05, both halves); the measurement-type mix (52.4/34.1/12.6/0.9 %);
every component's val and test r; the full 13-arm PLM ranking; the GEMS seed
ranking and the `seed4` selection; row counts 995/675/617/446/139/70; all
offsets in both variants; method 1 at 0.5730/0.5697; method 2 at 0.5381/0.5293;
method 3 at 0.5418/0.5027; all four `WHY IT LOSES` diagnostic blocks including
the bootstrap coefficient sds; the full leak audit table; the val-CV ranking
0.5043/0.4917/0.4688; the perfect-gate values +0.0157 val / +0.0486 test; the
disclosure compression table (spread 0.500, slope 1.145, MAE 1.070); the assay
structure (222 singletons, 228 rows in the ten largest, largest 41); the
shrink-init spread of 6.6e-4; and all 55 checks in `test_methods.py`.

### 15.2 New results derived for this document

Not present in any earlier file: the leave-one-model-out table and the full
15-subset ablation lattice (§11.3); the paired bootstrap of method 1 against
each individual component (§11.3); the PLM value on canonical rows with its
interval (§11.7); the 13-arm PLM sensitivity of the whole combination (§11.6);
the nested-CV MLP number (§8.5.4); the correct ρ estimator and its four-way
verification (§6.5); the raw-versus-de-biased comparison and its bootstrap
(§6.4); the zero-fill and mean-fill costs measured on real data (§6.3); the
numerical verification of `shared_ols`'s fill invariance (§7.2); the
canonical/non-canonical × linear/cyclic cross-tab (§5); and the inter-combiner
correlation matrix (§11.5).

These are now reproducible from the shipped tool: `run_analysis.py crosscheck`
was added for the leave-one-out, ablation lattice, per-component bootstrap and
correlation tables.

---

<a name="16"></a>
## 16. Reproduction

### 16.1 Environment

```
python 3.12.13     numpy 2.5.2     scipy 1.18.1     scikit-learn 1.9.0
(torch 2.7.0+cu128 is present but the connector does not use it)
```

The connector is CPU-only and needs no GPU. `run_analysis.py all` takes 3.4 s;
`mlp_combiner.py score` 5.8 s; `mlp_combiner.py diagnose` 8.0 s;
`test_methods.py` 10.7 s.

### 16.2 Commands

```bash
cd /home/nilsbeham/boltz_finetune/gems_retrain

./.venv/bin/python tools/test_methods.py            # 55 checks, synthetic data

./.venv/bin/python tools/run_analysis.py units      # conversions + label agreement
./.venv/bin/python tools/run_analysis.py inventory  # rank + select every arm ON VAL
./.venv/bin/python tools/run_analysis.py zeroshot   # pre- vs post-fine-tuning
./.venv/bin/python tools/run_analysis.py subsets    # headline + per-subset breakdown
./.venv/bin/python tools/run_analysis.py leastsq    # method 2 and why it loses
./.venv/bin/python tools/run_analysis.py leaks      # leak audit, cyclic vs linear
./.venv/bin/python tools/run_analysis.py math       # the averaging arithmetic
./.venv/bin/python tools/run_analysis.py crosscheck # LOMO, ablation, correlations
./.venv/bin/python tools/run_analysis.py all

./.venv/bin/python tools/mlp_combiner.py search     # writes data/mlp_configs.json
./.venv/bin/python tools/mlp_combiner.py score      # reads test ONCE
./.venv/bin/python tools/mlp_combiner.py diagnose   # validation only
```

`search` must be re-run before `score` only if the search space or the data
changes; the chosen configs are frozen in `data/mlp_configs.json` so that
`score` cannot silently re-select.

### 16.3 Inputs

Predictions, read but never written by the connector:

| model | half | path |
|---|---|---|
| `gems` | val | `data/cv/v2_val_predictions.csv` (col `seed4`) |
| `gems` | test | `data/cv/v2_test_predictions.csv` (col `seed4`) |
| `gems` zero-shot | both | `data/cv/v2_{half}_zeroshot_ensemble.csv` (col `seed2` = pretrain fold 2) |
| `boltz_lig` | val | `run_003_arch_verify/ckpt_run2/validation_predictions/val_predictions_epoch_40.csv` |
| `boltz_lig` | test | `run_003_arch_verify/ckpt_score_run2_ep40_test/validation_predictions/val_predictions_epoch_0.csv` |
| `boltz_lig` zero-shot | val | `ckpt_diag_zs_val/…` + `ckpt_test_eval/…` |
| `boltz_lig` zero-shot | test | `ckpt_score_vanilla_test/validation_predictions/test_v2_vanilla.csv` |
| `boltz_res` | val | `~/Downloads/residue_val_v2_2026-08-31/per_complex_val.csv` (col `pred_epoch13`) |
| `boltz_res` | test | `~/Downloads/per_complex_test.csv` (col `pred_epoch13`) |
| `boltz_res` zero-shot | both | same files, col `pred_stock` |
| `plm` | both | `~/Downloads/plm_affinity_v2_2026-08-31/plm_{half}_all_arms.csv` (col `B_peptide_only`) |

Annotation and metadata:

| file | supplies |
|---|---|
| `data/cv/pool.csv` | `measurement_type` |
| `per_complex_{val,test}.csv` | `assay_id`, `mw`, `binder_res`, the leak flags, the label copy |
| `~/Desktop/Training Data/sprint/final/eval1_canonical.csv` | canonical rows, `cyclic_flag`, `cyclization_type` |
| `~/Desktop/Training Data/sprint/final/eval2_ncaa.csv` | non-canonical rows, same fields |
| `train_{residue,smiles,canonical_plm}.csv` | the leak audit's training-side sets |
| `val_metrics_by_epoch.csv` | the residue arm's per-epoch validation r |

**All ten external files are mirrored in `data/external/` with SHA-256 digests
in `data/external/CHECKSUMS.txt`, and all ten currently match.** If the
`~/Downloads` or `~/Desktop` copies ever disappear, repoint `RES_VAL`,
`RES_TEST`, `PLM_DIR` and `EVAL_DIR` at the top of `peptide_ensemble.py` to
`data/external/`.

### 16.4 Outputs

Nothing in this document is written to disk except `data/mlp_configs.json`
(by `mlp_combiner.py search`). Every table is printed to stdout and is
regenerable in under a minute.

---

## Appendix: the whole method, in fifteen lines

```python
# 1. read four models' predictions, matched by dataset_row_id
# 2. convert to one scale: arithmetic, nothing fitted
gems      = raw * 16
boltz_lig = 6 - value        # both Boltz arms
boltz_res = 6 - value
plm       = value            # already pAff

# 3. verify: each pipeline's own copy of the label must now agree  -> 5e-5

# 4. one offset per model, measured once on the validation half
offset_k = nanmean( pred_k[val] - truth[val] )

# 5. average over whichever models cover the row; missing = NaN, never 0
prediction = nanmean( pred[test] - offset )

# -> test r 0.5730 on 675 rows, +0.1319 over the best single model,
#    95% CI [+0.071, +0.204], P(delta>0) = 100%
```

Four fitted numbers. Everything else in this document is the evidence that
nothing more elaborate does better.
