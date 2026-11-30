# Boltz-2 vanilla affinity fine-tuning: SMILES ligand input + Pose-B coordinates

Complete technical and results record of the **vanilla** fine-tuning branch: the
Boltz-2 affinity head trained on protein-peptide binding affinity, where every row
is presented to the model as

* **ligand = the peptide as a SMILES-derived non-polymer ligand** (one token per heavy atom), and
* **structure = Pose-B coordinates transplanted into the Pose-A token/atom layout**, with
* **pair representation `z` = the cached Pose-A trunk output** (the trunk never runs).

"Vanilla" is used in two senses in this project and both appear below:
1. **vanilla fine-tuning**: this branch, the unmodified shipped affinity head and shipped
   loss, no architectural changes, no auxiliary features. It is the baseline branch that later
   branches (GEMS/GNN, fused MLP, etc.) are compared against.
2. **vanilla model / vanilla zero-shot**: the released, untuned `boltz2_aff.ckpt` scored
   through the same pipeline. This is the reference the fine-tune is measured against.

**Everything in this document was re-derived from the raw artefacts** (manifests, prediction
CSVs, checkpoint tensors, training logs, source CSVs) rather than copied from the existing
`REPORT.md` / `RUN2.md` / `results/THESIS_*.md`. Where a re-derivation disagreed with those
documents, the disagreement is stated explicitly in §16.

Verified: **2026-09-01**. Host `trex`.

---

## 1. Headline

Reported checkpoint: **run 2, epoch 40** (W&B `6z4emh9t`, file
`ckpt_run2/boltz2-affinity-posea/6z4emh9t/checkpoints/epoch=40-step=32349.ckpt`),
selected on the validation half only; the test half was scored once, afterwards.

| held-out set | n | assays | model | overall r | size-controlled r | MAE (log10 µM) |
|---|---:|---:|---|---:|---:|---:|
| **Test** | 726 | 323 | untuned Boltz-2 | 0.2571 | 0.1983 | 1.7804 |
| | | | **fine-tuned** | **0.4378** | **0.4512** | **1.2651** |
| **Validation** | 1003 | 473 | untuned Boltz-2 | 0.2161 | 0.0541 | 1.7346 |
| | | | **fine-tuned** | **0.4018** | **0.3488** | **1.2585** |
| **Pooled** | 1729 | 796 | untuned Boltz-2 | 0.2308 | 0.1159 | 1.7538 |
| | | | **fine-tuned** | **0.4161** | **0.3859** | **1.2613** |

Paired bootstrap over **assays** (4,000 resamples, both models on the same resample):

| set | Δ overall r | 95 % CI | Δ size-controlled r | 95 % CI |
|---|---:|---|---:|---|
| Test | **+0.177** | [+0.066, +0.312] | **+0.236** | [+0.116, +0.356] |
| Validation | **+0.185** | [+0.097, +0.273] | **+0.281** | [+0.165, +0.394] |
| Pooled | **+0.186** | [+0.115, +0.263] | **+0.267** | [+0.178, +0.352] |

All six intervals exclude zero, P(improvement) = 100 % in each. Test and validation share
**no receptor and no assay**, and they agree on the improvement to within 0.008.

**Three things this result is not**, stated up front because each is measurable and each
qualifies the headline:

* It is almost entirely a **between-assay** gain. Within-assay ranking ("which of these
  peptides binds this target best") does **not** improve and mildly degrades (§13).
* The predictions remain badly **miscalibrated in scale**: test R² = **+0.058**, prediction
  spread 0.62× the label spread, mean bias −0.505 log units (§14).
* The whole evaluation runs on **cached Pose-A `z` + transplanted coordinates**, never through
  the full Boltz-2 inference pipeline. End-to-end validation has never been done (§17).

---

## 2. Environment and provenance

| | |
|---|---|
| Host | `trex`, Linux 6.14.0-34-generic, 20 CPU, 64 GiB RAM |
| GPU | 1 × NVIDIA GeForce RTX 5090, 32,607 MiB, Blackwell, driver 570.195.03 |
| Python | 3.12.13 (isolated venv at `run_003_arch_verify/.venv`) |
| torch | 2.7.0+cu128 (CUDA 12.8, cuDNN 9.7.1) |
| PyTorch Lightning | 2.5.0 |
| boltz source | `run_003_arch_verify/boltz_src`, installed editable into the venv |
| Starting weights | `/home/nilsbeham/.boltz/boltz2_aff.ckpt`, SHA-256 `dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e`, **re-verified 2026-09-01, still matches, file still mode 444** |
| W&B | project `boltz2-affinity-posea`, run 2 = `6z4emh9t`, run 1 = `y21jzssi` |

`boltz_src` is a copy of `~/boltz_finetune/boltz_patched`, which is upstream
`jwohlwend/boltz` @ 2.2.1 plus the affinity-training additions from
`molecularinformatics/Boltz2_affinity` plus local fixes. The delta of `boltz_src` against
`boltz_patched` is listed in §15.

Two environment variables are mandatory and are baked into `train.sh`:

* `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: without it the affinity backward pass
  fragments the allocator and fails with `Tried to allocate 2.00 GiB` on a 32 GB card.
* the launcher must `cd boltz_src/scripts/train`, because `trainv2.py` imports `callbacks.*`
  relative to its own directory.

---

## 3. What trains and what is frozen, verified at tensor level

Lightning's own model summary at run start:

```
17 | confidence_module      | ConfidenceModule | 25.0 M | eval
18 | affinity_module1       | AffinityModule   |  5.5 M | train
19 | affinity_module2       | AffinityModule   |  3.3 M | train
8.7 M     Trainable params
506 M     Non-trainable params
515 M     Total params
```

The epoch-40 checkpoint and the pristine checkpoint were compared tensor by tensor:

| comparison | identical | differing | max abs diff |
|---|---:|---:|---:|
| pristine vs epoch-40 raw `state_dict` | **5,037** | **502** | 8.50e-02 |
| pristine vs epoch-40 EMA weights | 5,037 | 502 | 8.33e-02 |
| epoch-40 raw vs epoch-40 EMA | 5,037 | 502 | 2.17e-03 |

**All 502 differing tensors are in `affinity_module1` (325) and `affinity_module2` (177).**
Nothing else in the 5,539-tensor state dict moved. Parameter counts from the state dict:

| module | parameters |
|---|---:|
| `structure_module` | 293,896,448 |
| `pairformer_module` | 196,534,272 |
| `confidence_module` | 25,026,367 |
| **`affinity_module1`** | **5,490,755** |
| **`affinity_module2`** | **3,251,267** |
| `msa_module` | 3,207,424 |
| `input_embedder` | 1,123,248 |
| everything else | < 0.5 M each |
| **trainable total** | **8,742,022 (1.65 % of the 529.4 M-entry state dict; 1.70 % of the 515 M parameters Lightning counts)** |

The training log confirms this at every logged step. Across all **394** step-report lines of
the 50-epoch run, the printed trunk drift is `trunk moved 0.000e+00` on **every line,
without exception**.

The affinity head architecture (both members of the ensemble):

| | module 1 | module 2 |
|---|---|---|
| pairformer blocks | 8 | 4 |
| pairformer dropout | 0.25 | 0.25 |
| token transformer blocks | 12 | 12 |
| transformer heads | 8 | 8 |
| distance bins / max dist | 64 / 22 Å | 64 / 22 Å |

Prediction = **ensemble mean** `(affinity_pred_value1 + affinity_pred_value2) / 2`. Verified
numerically on the shipped prediction CSVs: `max |affinity_pred − mean(model1, model2)| =
2.4e-07` on the untuned run and `1.2e-07` at epoch 40, i.e. the reported number is the plain
mean and **no molecular-weight correction is applied** (§10).

---

## 4. The input representation: what "SMILES input + Pose-B coordinates" means

### 4.1 The peptide is a ligand, not a chain

Every complex was folded as **receptor protein + peptide-as-SMILES-ligand**. The peptide has
to be a non-polymer ligand: `schema.py:1073` rejects a polymer binder outright, so the
affinity head would have nothing to mask. In the manifest records the ligand chain is

```json
{"chain_id": 1, "chain_name": "B", "mol_type": 3, "msa_id": -1, "num_residues": 1}
```

`mol_type: 3` = NONPOLYMER, one "residue". Boltz tokenises a non-polymer ligand at
**one token per heavy atom**, which is why ligand token counts run to 245 for these peptides
where a residue-encoded chain would be ~20 tokens.

Cross-check, run over all 4,877 final-split rows that carry a parseable SMILES: RDKit heavy
atom count of `peptide_smiles` equals the ligand token count in **4,853 rows**. The 24
exceptions are discussed in §16.

### 4.2 Coordinates: Pose B transplanted into the Pose-A layout

Two structure predictions exist per complex:

* **Pose A**: the peptide-as-SMILES-ligand fold, pocket-hinted, run with
  `--override --use_potentials --no_kernels --use_msa_server --max_msa_seqs 128
  --subsample_msa --num_subsampled_msa 128 --diffusion_samples 1 --seed 1 --write_embeddings`.
  Pocket hints came from a prior residue-encoded fold of the same complex: receptor residues
  within 6 Å of the peptide, passed as a pocket constraint with **`force: true`** (without
  `force`, `featurizerv2.py:2067` silently drops the pocket from the steering potential).
  Measured on a 150-row sample: mean pocket recovery **0.787** vs the hinting structure
  (0.725 with no pocket), median ligand-centroid offset **2.91 Å**.
* **Pose B**: the earlier Stage-1 pose, which is the better geometry.

`transplant_coords.py` rewrites the **coordinate arrays only** of each Pose-A
`pre_affinity_<id>.npz` with the Pose-B pose. Tokenisation, atoms, bonds, residues, chains and
masks stay exactly as Pose A produced them, because the cached `z` is indexed by those tokens.
Design points, all in the script's own header and confirmed against the boltz source:

* The affinity head consumes coordinates **only** as a distogram added to `z`
  (`model/modules/affinity.py:95-110`: `x_pred → cdist → dist_bin_pairwise_embed`), so the
  global frame is irrelevant, but receptor and ligand must share one frame, so the **whole
  complex is transplanted together**, never just the peptide.
* Receptor atoms map 1:1 by order, asserted name-for-name.
* Ligand atoms map by **graph match against the same CCD templates boltz used to parse the
  CIF**, with bond orders and aromaticity flattened (bond orders are irrelevant for moving
  coordinates and are exactly what disagrees between a CCD-assembled peptide and a
  SMILES-derived ligand). Reassembling via `smiles_gen` instead scores 7/40; this scores 40/40.
* `mols/<id>.pkl` is **not** touched. It carries an independent ETKDG reference conformer
  feeding `ref_pos`/`s_inputs`; overwriting it with the bound pose inflates predicted affinity
  by ~2.5 kcal/mol.
* Rows failing a geometry gate are skipped and listed, never shipped.

Transplant yield on the training set: **3,212 of 3,312** Pose-A structures got a Pose-B
transplant. The 100 skips break down as *too many unassigned ligand atoms*, *degenerate source
geometry (bonded atoms 0.19 to 0.50 Å apart)*, *scrambled map (>2.5 Å bonds)*, *no ligand map*,
*ligand clashes with receptor*. A further 16 train rows were recovered by
`tools/transplant_relaxed.py` into `data/recovered_poseB/`.

On the evaluation side: 1,192 of 1,200 eval1 rows and 813 of 850 eval2 rows have a Pose-B
transplant.

### 4.3 The pair representation `z` is cached, and the trunk never runs

`run_trunk_and_structure: false`, `skip_run_structure: true`. `boltz2.py:633` then requires
`precomputed_z`, which is supplied from `consolidated/embeddings/embeddings_<id>.npz`, the
trunk `s` and `z` written by the Pose-A run with `--write_embeddings`. This is why the
delivered dataset is 278 GB, 275 GB of which is embeddings.

Consequence: **the trunk is frozen by construction, not just by an optimiser flag**: it is
not executed at all during training or during any evaluation reported here.

### 4.4 Symlink provenance, counted

`data/vanilla/consolidated/` is entirely symlinks. Resolving every one:

| target directory | files |
|---|---:|
| **structures** | |
| `posea_pocket_2026-08-16/consolidated/structures_poseB_coords` | 3,158 |
| `residue_trainset_2026-08-12/runs/pose_a_eval1/pre_affinity_poseB_coords` | 1,063 |
| `residue_trainset_2026-08-12/runs/pose_a_eval2/pre_affinity_poseB_coords` | 666 |
| `run_003_arch_verify/data/recovered_poseB` | 16 |
| **total** | **4,903** |
| **embeddings** | |
| `posea_pocket_2026-08-16/consolidated/embeddings` | 3,174 |
| `pose_a_eval1/boltz_results_chunk_NNNN/.../predictions/<id>` | 1,063 |
| `pose_a_eval2/boltz_results_chunk_NNNN/.../predictions/<id>` | 666 |

Every structure file is from a `*poseB*` directory. Every embedding file is from a Pose-A run.
That is the input rule, checked file by file rather than assumed.

4,903 files are linked; 4,885 rows survive into the final manifests (3,156 + 1,003 + 726). The
18-file difference is exactly the 18 train rows dropped by the 90 %-receptor-identity rule
(§7.3) after the links were made.

---

## 5. The label

```
pAff  = -log10(affinity in molar)                  # source CSV column
value =  6 - pAff  =  log10(affinity in µM)        # what the model is trained on
```

**Lower = stronger binding.** This is Boltz-2's own convention (`docs/prediction.md:244-247`:
1 nM → −3, 1 µM → 0, 100 µM → +2). `featurizerv2.py:2320` reads `value` verbatim; no transform
is applied anywhere downstream.

Verified across all 4,885 records in the final manifests: `value == 6 − pAff` with
**max |diff| = 5.0e-07** (float32 round-trip; zero real mismatches). `measurement_type` and
`assay_id` also match the source CSVs on every row (0 mismatches).

The sign matters more than it looks. A flipped label trains to a healthy-looking loss curve and
yields a model that is backwards versus every downstream boltz consumer. The pre-existing
reference dataset `~/Desktop/finetune_100_consolidated` stores `pAff − 6`, i.e. the negation;
this project does not use it.

Two other fields in the affinity block:

* `confidence` is hardcoded **1.0** on every row. The source CSV has a column of that name but
  it holds provenance strings (`ChEMBL-tierC`, `PDBbind-v2020R1`, …), and the featurizer feeds
  `affinity_info.confidence` straight into the loss as `sample_weight`, so passing it through
  unchanged would break the loss. Verified: all 4,885 records carry `confidence: 1.0`.
* `is_binder` is **`null`** on every row (verified: 4,885/4,885), which makes the fork mask the
  binary focal loss off (`loss/affinity.py:391`). The binary head is out of scope and its weight
  is 0.

`mw` in the manifest is `Descriptors.MolWt` of the **boltz-processed ligand mol**, which
carries no hydrogens, so it is a heavy-atom mass, on average ~6 % below true molecular weight
(mean 1,222 vs 1,301 over 120 sampled rows; the difference correlates 0.992 with hydrogen
count). It is nevertheless a near-perfect monotone proxy: Pearson r 0.99989 and Spearman
0.99954 against true RDKit MolWt, so nothing in the size-controlled analysis changes. Stated
because "MW" throughout this project means this quantity, not the textbook one.

---

## 6. Data

### 6.1 Sources

Peptide-protein affinity curated from ChEMBL, PDBbind, BindingDB and internal sets.
Delivered as three CSVs under `~/Desktop/Training Data/sprint/final/`:
`train_residue.csv` (3,314 rows), `eval1_canonical.csv` (1,200), `eval2_ncaa.csv` (850).

* **eval1** = canonical peptides.
* **eval2** = non-canonical peptides containing NCAAs / modifications.

### 6.2 Final composition, recomputed from the manifests

| | train | validation | test | pool (val+test) |
|---|---:|---:|---:|---:|
| rows | **3,156** | **1,003** | **726** | **1,729** |
| named assays | 430 | 473 | 323 (+2 rows with no assay id) | 796 |
| distinct receptor sequences | 286 | 473 | 335 | 808 |
| intra-assay pairs | 46,488 | 2,667 | 4,018 | 6,685 |
| eval1 : eval2 | n/a | 617 : 386 (61.5/38.5) | 446 : 280 (61.4/38.6) | 1,063 : 666 (61.5/38.5) |
| IC50 | 1,428 | 310 | 270 | 580 |
| Ki | 1,248 | 140 | 93 | 233 |
| Kd | 395 | 487 | 357 | 844 |
| EC50 | 85 | 66 | 6 | 72 |
| cyclic : linear | 1,208 : 1,948 | 125 : 878 | 88 : 638 | 213 : 1,516 |
| MW mean (heavy-atom) | 1,034.8 | 1,468.7 | 1,468.8 | 1,468.7 |
| label `value` mean / sd | −1.2424 / 1.4610 | −0.2372 / 1.5778 | −0.2376 / 1.5800 | −0.2373 / 1.5783 |
| label range (`value`) | −5.29 … +3.53 | −5.00 … +3.30 | −4.57 … +3.38 | −5.00 … +3.38 |
| corr(MW, `value`) | **−0.0681** | **−0.2113** | **−0.2113** | **−0.2112** |

Train source breakdown: ChEMBL 2,757, PDBbind 175, `raw.csv` 139, BindingDB 77, MAIN 8.
Pool source breakdown: ChEMBL 831, PDBbind 673, `raw.csv` 100, BindingDB 108, MAIN 17.

Note the **train set is markedly smaller in ligand mass** (mean 1,035 vs 1,469) and has
essentially **no MW-affinity relationship** (−0.068) where the held-out pool has −0.211. Both
halves of the pool were balanced *to* −0.211 deliberately (§7.2).

### 6.3 Exclusion funnel

**Train**

```
3,314  rows in train_residue.csv
3,312  folded as Pose A                (2 rejected: atom name > 4 chars, e.g. "CL113")
3,212  Pose-B transplant succeeded     (100 geometry-gate skips)
  +16  recovered by transplant_relaxed.py
3,174  linked into data/vanilla/consolidated
3,156  final train                     (18 dropped by the 90% receptor-identity rule)
```

**Held-out**

```
2,050  rows across eval1 + eval2   (val 1,147 / test 621 / buffer 282)
2,005  Pose-B transplant succeeded (eval1 1,192/1,200, eval2 813/850)
       minus rows with no transplant, no label, not exactly one ligand chain,
       and rows whose real crop fails (see below)
1,729  final pool -> v1 val 1,098 + test 631 -> v2 val 1,003 + test 726
```

The crop gate is measured, not estimated. `tools/audit_recovery.py` runs the **real**
`Boltz2Tokenizer` + `AffinityCropper` at `max_tokens=256` on every row and records the outcome.
Over the 5,362 audited rows: **5,053 OK, 297 empty crop, 12 not folded**. By original split:

| split | audited | OK | empty crop | not folded |
|---|---:|---:|---:|---:|
| train | 3,312 | 3,268 | 44 | 0 |
| val | 1,147 | 966 | 176 | 5 |
| test | 621 | 562 | 59 | 0 |
| buffer | 282 | 257 | 18 | 7 |

Two distinct failures hide under "empty crop":
* the ligand alone needs more tokens than the budget, so `AffinityCropper` breaks before adding
  anything, which is skippable in training but fatal in validation;
* the ligand fits with **no room left for a receptor chunk**, so the head is handed a lone
  ligand and a binding-affinity label. That one raises **no error at all**, so it silently trains
  on nonsense. The build gate is `--min-rec-tokens 1`, so it is caught.

There is deliberately **no bond-length gate**. An earlier version dropped 205 rows with a
covalent bond under 0.9 Å; that was wrong, because the affinity module bins pair distances with
`torch.linspace(2, 22, 63)`: bin 0 is every distance ≤ 2 Å, so a 0.5 Å bond and a 1.5 Å bond
are the *same input*. Measured both ways: repairing every short bond moves 0.13 % of
token-pair bins (median, 0.36 % worst case), and end-to-end over 40 such rows val MAE moved
1.00495 → 1.00329, Pearson 0.20177 → 0.20162. The transplant already rejects geometry below
0.5 Å. Final splits still contain 178 train / 16 val / 15 test rows with a sub-0.9 Å bond.

### 6.4 Token budget in practice

At `max_tokens=256`, `max_atoms=2048`, `pad_to_max_tokens=true`:

| | train | val | test |
|---|---|---|---|
| ligand tokens (= heavy atoms) min/median/max | 23 / 71 / 243 | 22 / 97 / 245 | 23 / 106 / 245 |
| receptor tokens in the crop min/median/max | 10 / 181 / 200 | 10 / 143 / 200 | 11 / 134 / 200 |
| total tokens median / max | 253 / 256 | 253 / 256 | 253 / 256 |
| rows where the ligand alone exceeds 256 | 0 | 0 | 0 |

`AffinityCropper` caps receptor context at **200 tokens**. Held-out ligands are systematically
larger than training ligands (median 97 to 106 vs 71 heavy atoms), so held-out rows get **less
receptor context** (median 134 to 143 tokens vs 181). That asymmetry is a property of the data,
not of the code.

**Everything here is out of distribution for the pretrained head, by design.** Boltz-2's own
affinity training discarded every ligand over 50 heavy atoms; 56 is a soft warning threshold
and 128 a hard reject upstream. The median peptide here is 71 to 106 heavy atoms.

---

## 7. Splits

### 7.1 The v1 split and why it was replaced

The original frozen boundary (val 1,098 / test 631) dealt the **test half a 2nd-percentile
draw** on corr(MW, affinity). Re-dealing the boundary 2,000 times at assay level over the 796
pooled assays gives mean −0.209, sd 0.088, 95 % range [−0.374, −0.029]; the v1 test draw sat at
**−0.379**.

Because the untuned affinity head is largely a size readout (§13), the two v1 halves disagreed
on the *untuned* model by 0.30: test r 0.409 vs val r 0.110, same model, same pipeline.
Neither half was representative.

### 7.2 The v2 rebuild

`tools/rebuild_eval_split.py`, seed `20260824`, under three constraints:

1. **Train was never touched**, verified: the v1 and v2 train id sets are *identical*
   (both 3,156 ids, set equality `True`). Only already-held-out rows moved.
2. The objective read **only dataset properties**: corr(MW, affinity), MW and affinity moments,
   eval1/eval2 mix, measurement-type mix, group size. **Model predictions are never read by
   that script**, so the split cannot have been tuned toward a result.
3. Rows sharing an assay **or** a receptor stay on the same side (union-find grouping).

Result, recomputed today:

```
                     pool      val      test
corr(MW, value)    -0.2112  -0.2113  -0.2113     (v1 was -0.107 / -0.379)
mean MW             1468.7   1468.7   1468.8
sd of label          1.578    1.578    1.580
eval1 : eval2      61.5/38.5 61.5/38.5 61.4/38.6 (v1 was 65/35 vs 55/45)
```

**669 of 1,729 rows (38.7 %) changed side.** Composition of the pool by original label:
936 were `val`, 542 were `test`, 251 were `buffer`.

The `buffer` rows are a third split value in the eval CSVs (282 raw, 251 usable) that is
neither val nor test. They share no receptor, molecule or assay with train, so they were spent
on val and test to widen the yardstick rather than added to training (~7 % more training data
vs a materially larger evaluation set). They are assigned in whole connected components of the
"shares a receptor, molecule or assay" relation, so val and test stay independent of each other.

### 7.3 Leakage: audited, not assumed

Measured from the **MSA query sequences** in the shipped `msa/*.npz`, i.e. the receptor exactly
as the model saw it.

**Exact identity (MD5 of query sequence):**

| | val (n=1,003) | test (n=726) |
|---|---:|---:|
| rows whose receptor also occurs in train | **0** | **0** |
| rows whose assay also occurs in train | **26** | **2** |
| distinct receptors | 473 | 335 |
| max 5-mer containment in any train receptor | 0.684 | 0.701 |
| median 5-mer containment | 0.009 | 0.008 |
| rows above 0.9 containment | 0 | 0 |

Receptor overlap **val ∩ test = 0** and assay overlap **val ∩ test = 0**, confirmed
independently.

The 9 assays that straddle train and held-out (8 train↔val, 1 train↔test) touch 56 train rows,
26 val rows and 2 test rows. Dropping the 2 affected test rows moves test overall r from
0.438 to 0.435, a negligible change.

**Near identity (global pairwise alignment, identity = matches / length of the shorter
sequence, so a short construct fully contained in a long one scores 1.0):**

| comparison | pairs ≥ 90 % identity | max identity |
|---|---:|---:|
| train vs val | **0** | 0.884 |
| train vs test | **0** | 0.891 |
| **val vs test** | **90** (53 distinct test receptors, **70 test rows**) | **1.000** |

This is the one real caveat in the split. Train is cleanly separated from both held-out halves
even at the near-identity level. But **val and test are only *exactly* disjoint, not
near-identity disjoint**: 70 of 726 test rows carry a receptor that is ≥ 90 % identical to a
validation receptor. Since the checkpoint was selected on val and reported on test, that makes
the test number slightly optimistic. Quantified:

| test subset | n | untuned r | epoch-40 r | Δ |
|---|---:|---:|---:|---:|
| all rows | 726 | 0.2571 | 0.4378 | +0.1807 |
| **minus the 70 val-similar rows** | **656** | 0.2651 | **0.4235** | **+0.1584** |

So the val/test near-identity is worth roughly **+0.014 r** on the headline and **+0.022** on
the delta. The conclusion survives it (bootstrap on the filtered set: Δ overall r +0.156,
95 % CI [+0.033, +0.313], P 99.7 %), and the filtered number is the one to quote where split
independence is at issue.

> A note on `seq_cluster_90`. The `AB_README.md` in `results/run2/` says the train/held-out
> boundary "was cut on seq_cluster_90". That column exists in all three source CSVs, but its
> values are **integer ids assigned independently per file**: cluster 514 in `train_residue.csv`
> and cluster 514 in `eval1_canonical.csv` are unrelated sequences (checked: 0 of 20 sampled
> shared ids correspond to a shared sequence). So the boundary cannot have been enforced by
> comparing that column across files. The separation nevertheless **holds empirically**, by the
> alignment audit above; it just is not guaranteed by the construction the README describes.

---

## 8. Training configuration: resolved values, read back from the run

Launched by `run2.sh`, which refuses to start unless four gates pass: pristine SHA-256 matches,
the output tree holds no checkpoints, ≥ 260 GiB free disk, and no other python process holds
the GPU. Snapshot of the resolved config was written **before** the run started
(`results/run2/config_snapshot_20260824_164927.txt`) and the launcher script was copied to
`results/run2/run2.sh.snapshot`.

Command line as recorded by W&B:

```
trainv2.py config_aff/config.yaml paths=vanilla_v2
  data.max_tokens=256 data.max_atoms=2048 data.batch_size=4
  trainer.accumulate_grad_batches=1 trainer.max_epochs=50 trainer.val_check_interval=1.0
  model.training_args.max_lr=3e-5 model.training_args.weight_decay=0.1
  save_top_k=-1 +select_on=val/affinity_pearson +early_stop_patience=9999
  paths.output_dir=.../ckpt_run2
```

| group | setting | value |
|---|---|---|
| **optimiser** | AdamW β1 / β2 / eps | 0.9 / 0.95 / 1e-8 |
| | max learning rate | **3e-5** |
| | weight decay (decoupled) | **0.1** |
| | LR schedule | `af3`: linear warmup 200 steps, then ×0.95 every 2,000 steps after step 2,000 |
| | measured LR | 1.49e-05 @ step 100 → 3.00e-05 @ step 300 → **1.13e-05** at the end |
| | gradient clip | 10.0 (global norm) |
| **batching** | batch size | 4 |
| | accumulate_grad_batches | 1 |
| | samples per epoch | 3,156 → **789 optimiser steps/epoch**, 39,450 total |
| | sampler | `AssayGroupSampler(group_size=4, iqr_weighted=True)` |
| | `num_workers` | **0** (mandatory; see §9) |
| | random seed | 43 |
| **cropping** | `max_tokens` / `max_atoms` / `max_seqs` | 256 / 2,048 / 2,048 |
| | `pad_to_max_*` | all true |
| | affinity cropper receptor cap | 200 tokens |
| | `crop_validation` | false |
| **precision** | | bf16-mixed, `matmul_precision: high` |
| **EMA** | | on, decay 0.999, `eval_with_ema=True` |
| **model flags** | `affinity_ensemble` | true |
| | `affinity_mw_correction` | **false** |
| | `run_trunk_and_structure` / `skip_run_structure` | false / true |
| | `structure_prediction_training` | false |
| | `affinity_only_finetuning` | true |
| **pocket conditioning** | `train_binder_pocket_conditioned_prop` | 0.3 |
| | `val_binder_pocket_conditioned_prop` | 0.3 |
| | cutoff min / max, geometric p | 4.0 / 20.0 Å, 0.3 |
| **checkpointing** | `save_top_k` | **−1** (every epoch kept forever) |
| | `val_check_interval` | 1.0 (exactly one validation per epoch) |
| | `select_on` | `val/affinity_pearson` |
| | early stopping | disabled (`patience=9999`) |
| **loss weights** | `affinity_loss_weight` | 1.0 |
| | `affinity_absolute_weight` | 0.5 |
| | `affinity_pairwise_weight` | 2.0 |
| | `affinity_binary_weight` | 0.0 |
| | `affinity_huber_delta` | 0.5 |
| | `affinity_pairwise_mode` | `huber` |
| | `affinity_pairwise_min_gap` | 0.0 |
| | `affinity_max_pairs` | 50 |
| | `affinity_center_by_assay` | false |
| | `affinity_freeze_modules` | null |
| | confidence / diffusion / distogram / bfactor weights | all **0.0** |

Split checksums recorded at launch, **re-verified 2026-09-01, all three still match**:

```
fbb35a762964ff9ae7b2593b5168d047  val_split_v2.txt
df552734f4da81226bfb0f244192a6d8  test_split_v2.txt
1b9237d63db1f3d5f540d2f3900a0d24  manifest_v2.json
```

---

## 9. The loss, and why batching had to change

```
L  =  0.5 · Huber_absolute(pred, target; δ=0.5)  +  2.0 · Huber_pairwise(Δpred, Δtarget; δ=0.5)
```

The pairwise term operates on **differences between two rows of the same assay inside one
batch**. The Boltz-2 paper (§4, "Affinity training") specifies exactly this shape: Huber on
absolute values and, *with stronger weight*, on the pairwise intra-assay differences.

Three things had to be true for that term to exist at all, and none of them were true in the
shipped fork:

1. **`batch_size > 1`.** The fork ships `batch_size: 1`, and gradient accumulation does not
   help, because a pair needs two labelled samples *in one forward pass*. Raised to 4.
2. **Per-sample indexing in the affinity branch.** At batch > 1 the affinity branch of
   `boltz2.py` read the crop indices, `token_pad_mask`, `mol_type` and `affinity_token_mask`
   from batch element `[0]` and broadcast them across the batch. Measured with
   `tools/test_batch_gt1.py` on two real records: record B scored −3.1671 alone and −1.1131 in
   a batch of 2, **2.05 log units of silent error**, since every shape broadcasts cleanly.
   Fixed: every per-sample lookup is now genuinely per-sample; after the fix both deltas are
   `0.000000`.
3. **An assay-aware sampler.** With ~450 assays the chance that two randomly drawn rows share
   one is ~0.2 %. Control test, identical config, only the sampler changed:
   stock `RandomSampler` → pairwise term **0.0000**; `AssayGroupSampler` → 0.0371 at batch 2
   and **0.1526** at batch 4. `boltz/data/sample/assay_group.py` implements Boltz-2's
   Algorithm 4 ("Activity Cliff Sampler", appendix C.2.4): draw a whole batch from one assay,
   choosing the assay with probability proportional to the IQR of its affinity values.
   It requires `num_workers: 0`, because the grouping lives in iterator order and each
   DataLoader worker would run its own stream.

**In run 2 the pairwise term was genuinely live throughout.** Over the 394 logged step reports:
mean **5.68 comparisons per step** (maximum possible is 6 at batch 4), and **zero steps with
zero pairs**.

A reduction bug was also found and fixed in `PairwiseDifferenceLoss`: `torch.stack` produced
`[N,1]` losses against `[N]` weights, so the multiply broadcast to an `[N,N]` outer product and
the `"mean"` reduction returned the **sum**, scaling the pairwise term by the pair count
(1 to 6 at batch 4) and making its effective weight depend on batch composition. Present in every
copy of the file, i.e. inherited rather than introduced. Fixed and unit-tested
(`tools/test_loss_modes.py`); measured downstream impact: none detectable, because Adam
normalises per-parameter gradient scale.

**The weights do not mean what they look like.** Measured over 20 logged steps at
`max_tokens=256`, batch 4:

| term | median value | × weight | contribution |
|---|---:|---:|---:|
| absolute (Huber) | 0.885 | 0.5 | 0.442 |
| pairwise (Huber) | 0.118 | 2.0 | 0.235 |

`pairwise 2.0` against `absolute 0.5` does **not** make ranking dominate 4:1: the pairwise
Huber runs on *differences*, which are much smaller, so it lands at about **0.5× the absolute
term**. These weights are set from measured contributions, not from the nominal ratio.

`boltz_src` also adds four alternative pairwise modes (`ranknet`, `ranknet_w`, `hinge`,
`listwise`), a `min_gap` pair filter, an anti-collapse variance hinge and an
`affinity_center_by_assay` option. **None were used in this run**: the run is the shipped
`huber` shape at the shipped weights.

---

## 10. The MW correction: disabled, and why that matters

Boltz-2's ensemble path applies a post-hoc affine calibration
`1.035·pred − 0.600·MW^0.3 + 2.833` in `forward()`, gated by `affinity_mw_correction`. The
config shipped it as `true`. Meanwhile:

* the **training loss** hardcodes `apply_mw_correction=False` (`boltz2.py:1058`, `:1072`);
* **`boltz predict`** leaves it off by default (`--affinity_mw_correction` defaults to `False`).

So `true` affected exactly one thing: `validation_step`, which reads
`out["affinity_pred_value"]`, and therefore `val/affinity_mae`, `val/affinity_rmse` and
`val/affinity_pearson`, **the metric `ModelCheckpoint` selects on**.

Measured on 800 real eval rows, what a *perfect* model (raw prediction exactly equal to the
label) would have scored under the correction:

| | true value | as reported |
|---|---:|---:|
| Pearson | 1.000 | **0.891** |
| MAE | 0.000 | **2.768** |

MW^0.3 spans 5.9 to 13.3 over these peptides, injecting a spurious 4.46-log-unit per-sample term
against a 7.35-unit label range. It does not merely offset the metric; it decorrelates it.
Set to **`false`**, so loss, validation and default inference all speak about the same number.
Also note `Boltz2.__init__` defaults it to `True` (`boltz2.py:69`), so instantiating the model
directly turns it on silently.

Confirmed numerically in §3: the shipped `affinity_pred` is the exact raw mean of the two heads.
Any MW dependence seen in the results is **learned**, not this hardcoded term.

---

## 11. Hyperparameter selection

A six-arm screen, each arm 2 epochs from the pristine checkpoint, on the **v1 validation set
(n = 1,098)**, `max_tokens=256`, batch 4, `val_check_interval=0.5`. All arms carried
`weight_decay=0.001` unless overridden. Scores recomputed today from the saved prediction CSVs:

| arm | overrides | best overall r | within-assay r at that point | MAE |
|---|---|---:|---:|---:|
| **02_wd0.1** | **lr 3e-5, wd 0.1** | **0.3033** | 0.0472 | **1.394** |
| 01_lr3e-6 | lr 3e-6 | 0.2307 | 0.1734 | 1.522 |
| 06_freeze_mod2 | lr 3e-5, `affinity_module2` frozen | 0.1993 | 0.1669 | 1.680 |
| 04_center_lr3e-6 | lr 3e-6, assay-centred targets | 0.1966 | 0.1553 | 1.519 |
| 03_lr1e-6 | lr 1e-6 | 0.1823 | 0.1869 | 1.805 |
| 05_combo | lr 3e-6, wd 0.05, centred, dropout 0.5 | 0.1667 | 0.1864 | 1.640 |

A seventh arm (`03_dropout0.5`: lr 3e-5, dropout 0.5) was killed by SIGTERM before completing
and is not in the table.

Two readings, both real:

* **On overall r, a higher learning rate performs better and regularisation worse.** 3e-5 +
  wd 0.1 exceeds 3e-6 by 0.07 and 1e-6 by 0.12; halving the head's capacity (freeze module 2) or adding
  dropout 0.5 makes things worse.
* **The ranking inverts completely on within-assay r.** The chosen arm is **last** of the six
  on within-assay ranking (0.047) while the slowest arm (`01_lr3e-6`, 0.196 at its first
  validation) is first. The two objectives genuinely disagree. Overall correlation was declared
  the target metric and the settings were picked on it; the cost of that decision is §13.

One inconsistency is recorded here: the screen itself ran with
`+select_on=val/affinity_within_r`, the *other* objective, even though the table above ranks
on overall r.

---

## 12. The run

| | |
|---|---|
| W&B run | `6z4emh9t`, name `run2_poseA-z_poseB-coords_splitv2_lr3e-5_bs4` |
| Start | 2026-08-24 16:49:58 +02:00 |
| End | 2026-08-26 18:24:49 +02:00 |
| Wall clock | **178,495 s ≈ 49 h 35 m** (~59.5 min/epoch) |
| Epochs | 50 (a ceiling; early stopping deliberately off) |
| Optimiser steps | 39,450 (789/epoch) |
| Validations | **50**, one per epoch, all 50 prediction CSVs on disk |
| Checkpoints | **50 + `last.ckpt` = 51 files**, none deleted, **210 GiB** (4.25 GB each) |

Run 1 (`y21jzssi`, 2026-08-21 → 2026-08-24, ~72 h) used identical hyperparameters on the same
train rows but `save_top_k=3` and `val_check_interval=0.5`. Consequence: 96 of its 100
validations were deleted, and, because the per-epoch CSV is named
`val_predictions_epoch_N.csv`, the second validation of each epoch silently overwrote the
first, so half its prediction CSVs are gone too. Run 2 exists to record the trajectory that run
1 threw away, and to score on the rebuilt v2 split. **Run 2 is not a re-tune.**

`save_top_k=-1` was verified at source level rather than assumed: in PL 2.5.0's
`ModelCheckpoint._update_best_and_save`, `k = len(best_k_models) + 1` when `save_top_k == -1`,
so the branch that sets `del_filepath` is never entered and `_remove_checkpoint` is never
reached. Filenames `epoch=N-step=M.ckpt` are unique per epoch, so nothing overwrites anything
either.

### 12.1 EMA weights and raw weights in the saved checkpoints

The model trains with EMA (`ema: true`, decay 0.999, `eval_with_ema=True`). The EMA callback
swaps the shadow weights in at `on_validation_start` and swaps them back at
`on_validation_end`. Lightning runs `ModelCheckpoint` **after** that restore. Therefore in
every saved checkpoint:

```
checkpoint["state_dict"]          = the RAW weights
checkpoint["ema"]["ema_weights"]  = the EMA weights
```

Confirmed on the epoch-40 file: 502 of 5,539 tensors differ between the two, max |diff|
2.17e-03, all inside the affinity modules.

**Every validation Pearson this project reports was computed with the EMA weights.** Loading
`state_dict` directly, which is what `boltz predict` and `load_from_checkpoint` both do,
gives the *other* weights and a number that will not match the run. Two safe routes only:

1. `resume=<ckpt> +validation_only=true` (what `tools/score_ckpt.sh` uses). Lightning restores
   the EMA callback state and the callback swaps the shadow in. **All held-out numbers in this
   document went through this path.**
2. `tools/export_inference_ckpt.py`, which writes the EMA weights into `state_dict` and drops
   optimiser/scheduler/loop state (3.96 GiB → 1.97 GiB). The source is never modified.

### 12.2 Training loss

Sampled from the 394 logged step reports (8 per epoch, so noisy; the full per-step series is
in W&B, not in the console log):

| epoch | mean total loss | mean absolute term | mean pairwise term | mean pairs/step |
|---:|---:|---:|---:|---:|
| 1 | 1.816 | 0.777 | 0.714 | 5.57 |
| 2 | 1.413 | 0.535 | 0.573 | 5.62 |
| 3 | 1.121 | 0.545 | 0.424 | 5.25 |
| 5 | 1.171 | 0.485 | 0.464 | 5.62 |
| 10 | 0.406 | 0.197 | 0.154 | 4.71 |
| 20 | 0.137 | 0.110 | 0.041 | 5.62 |
| 30 | 0.398 | 0.145 | 0.163 | 5.62 |
| 41 | 0.127 | 0.050 | 0.051 | 6.00 |
| 50 | 0.056 | 0.026 | 0.022 | 6.00 |

Training loss falls roughly **32-fold** across the run (epoch-1 mean 1.816 → epoch-50 mean
0.056) while validation r improves from 0.287 to 0.402 and is essentially flat after epoch 4.
The model never stops learning; what stops is the *transfer*. Direct evidence from an earlier
diagnostic: training-set within-assay ranking reached **0.860** while validation sat at
**0.072**, which is memorisation of the 286 training receptors.

---

## 13. Learning curve and what the model actually learned

All 50 epochs, recomputed from the raw per-epoch prediction CSVs
(`tools/epoch_index.py` → `results/run2/epoch_index.csv`), validation half n = 1,003:

| epoch | overall r | size-controlled r | within-assay r | MAE |
|---:|---:|---:|---:|---:|
| 0 | 0.2871 | 0.1997 | +0.0393 | 1.6926 |
| 1 | 0.3632 | 0.3040 | −0.0136 | 1.3317 |
| 2 | 0.3553 | 0.2970 | +0.0521 | 1.4310 |
| 3 | 0.3893 | 0.3390 | +0.0740 | 1.3537 |
| **4** | **0.3910** | 0.3371 | +0.0207 | 1.3068 |
| 10 | 0.3662 | 0.3062 | +0.0263 | 1.3442 |
| 20 | 0.3868 | 0.3317 | +0.0120 | 1.3089 |
| 30 | 0.3834 | 0.3275 | −0.0085 | 1.2958 |
| **40** | **0.4018** | **0.3497** | −0.0231 | **1.2585** |
| 45 | 0.3941 | 0.3405 | −0.0375 | 1.2701 |
| 49 | 0.3981 | 0.3451 | −0.0449 | 1.2621 |

Across all 50 epochs: mean 0.3854, sd 0.0186, range 0.2871 to 0.4018. Epoch 40 is the argmax.

**Most of the gain arrives in the first epoch** (untuned 0.216 → epoch 0 0.287 → epoch 1
0.363). The remaining 49 epochs add ~0.04. Expected: only an output head trains on top of
frozen features, which is close to a convex fit and is largely solved in one pass.

**Within-assay ranking moves the other way for the entire run**, from +0.039 at epoch 0 to
−0.045 at epoch 49. Same-assay pair concordance on the validation half, printed every epoch:

```
untuned  54.6%  ->  epoch 0: 51.5%  ->  epoch 40: 48.8%  ->  epoch 49: 48.2%
                                          (2,630 same-assay comparisons; 50% = coin flip)
```

Recomputed independently on the test half: untuned **50.7 %** → epoch 40 **49.3 %** over 3,958
pairs.

### Decomposition: the gain is between-assay

| set | model | between-assay r | within-assay r (assay-centred, pooled) |
|---|---|---:|---:|
| validation | untuned | +0.1442 | **+0.2231** |
| validation | epoch 40 | **+0.3641** | **+0.0888** |
| test | untuned | +0.2222 | +0.0394 |
| test | epoch 40 | **+0.4475** | +0.0186 |

The model learns to place a complex in the right affinity **range** given its assay context
(measurement type, receptor family, ligand size). Its ability to **order peptides inside one
assay does not improve and mildly degrades.** Bootstrap on the test half, epoch 40 vs untuned:
Δ within-assay r = **−0.023, 95 % CI [−0.162, +0.133]**, indistinguishable from zero, and
certainly not an improvement. Between-assay r: **+0.226, 95 % CI [+0.156, +0.294]**.

**If the downstream use is "pick the best peptide for one target", this model is not better
than the untouched one.**

### The untuned model is largely a molecular-size readout

| quantity | value |
|---|---:|
| corr(untuned prediction, MW), test | **−0.7771** |
| corr(untuned prediction, MW), validation | −0.8508 |
| corr(untuned prediction, MW), pooled | −0.8179 |
| corr(MW, affinity) in the test half | −0.2113 |
| **r of an MW-only model on test** | **0.2113** |
| untuned Boltz-2 overall r, test | 0.2571 |
| untuned Boltz-2 size-controlled r, test | 0.1983 |

A model that sees nothing but molecular weight reaches r = 0.211; the untuned affinity module
reaches 0.257. Its apparent performance therefore tracks how strongly size happens to predict
affinity in whichever subset is scored, which is why the v1 split's two halves disagreed by
0.30 on the same model. Size-controlled it collapses: **0.116 pooled**, 0.058 on canonical
peptides, and 0.065 on the earlier PPIKB end-to-end evaluation.

### The gain is not the size signal being re-expressed

| quantity | untuned | epoch 40 |
|---|---:|---:|
| corr(prediction, MW), test | −0.7771 | **−0.4453** |
| overall r, test | 0.2571 | 0.4378 |
| size-controlled r, test | 0.1983 | 0.4512 |

Fine-tuning improves the **size-controlled** metric *more* than the raw one (+0.267 vs +0.186
pooled) while the prediction's dependence on molecular weight drops from −0.78 to −0.45. The
model is relying on size substantially **less** while predicting better.

Independent confirmation from run 1: removing MW linearly from the untuned predictions
(3-parameter fit on train, applied to val) moves r only 0.110 → 0.112, so MW removal is not
itself the mechanism.

**Two definitions of "size-controlled" are in use in this project and they differ.** The
reported one bins rows into **molecular-weight octiles**, mean-centres prediction and target
inside each bin, and pools. `tools/epoch_index.py` instead uses a **linear partial
correlation**. Both are quoted below where they were used; they agree to ~0.01 to 0.06:

| set | octile method | partial method |
|---|---:|---:|
| untuned test | 0.1983 | 0.1511 |
| epoch-40 test | 0.4512 | 0.3927 |
| untuned val | 0.0541 | 0.0706 |
| epoch-40 val | 0.3488 | 0.3497 |

---

## 14. Full results

### 14.1 Untuned baseline (released `boltz2_aff.ckpt`, zero-shot through this pipeline)

| set | n | assays | overall r | Spearman | size-ctrl r | within-assay r | MAE | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 1,003 | 473 | 0.2161 | 0.1972 | 0.0541 | +0.1017 | 1.7346 | 2.0877 |
| Test | 726 | 323 | 0.2571 | 0.2632 | 0.1983 | +0.1688 | 1.7804 | 2.1533 |
| Pooled | 1,729 | 796 | 0.2308 | 0.2218 | 0.1159 | +0.1273 | 1.7538 | 2.1155 |
| eval1 canonical (pooled) | 1,063 | 669 | 0.0975 | n/a | 0.0582 | n/a | 1.9092 | n/a |
| eval2 non-canonical (pooled) | 666 | 129 | 0.3974 | n/a | 0.1187 | n/a | 1.5058 | n/a |

Individual heads on test: model1 r = 0.2647, model2 r = 0.1954, ensemble 0.2571.

> The `within-assay r` column in §14.1 and §14.2 is the **mean of the per-assay Pearson r over
> assays with ≥ 3 rows** (78 assays in validation, 48 in test). The §13 decomposition table and
> the training console instead report the **pooled assay-centred** correlation over every assay
> with ≥ 2 rows. Both appear in the project's artefacts; they measure the same thing differently
> and are not interchangeable.

### 14.2 Fine-tuned, epoch 40

| set | n | assays | overall r | Spearman | size-ctrl r | within-assay r | MAE | RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 1,003 | 473 | 0.4018 | 0.3898 | 0.3488 | −0.0231 | 1.2585 | 1.5384 |
| Test | 726 | 323 | 0.4378 | 0.4243 | 0.4512 | +0.0186 | 1.2651 | 1.5327 |
| Pooled | 1,729 | 796 | 0.4161 | 0.4000 | 0.3859 | −0.0120 | 1.2613 | 1.5361 |
| eval1 canonical (pooled) | 1,063 | 669 | 0.3154 | n/a | 0.3388 | n/a | 1.2811 | n/a |
| eval2 non-canonical (pooled) | 666 | 129 | 0.5119 | n/a | 0.3571 | n/a | 1.2297 | n/a |

Individual heads on test: model1 r = 0.4174, model2 r = 0.4279.

**Mean absolute error falls from 1.75 to 1.26 log10 units, a 28 % reduction.**

### 14.3 Improvements with assay-level paired bootstrap (4,000 resamples)

| set | Δ overall r | 95 % CI | Δ size-controlled r | 95 % CI |
|---|---:|---|---:|---|
| Test | +0.1774 | [+0.0655, +0.3123] | +0.2361 | [+0.1157, +0.3556] |
| Validation | +0.1850 | [+0.0970, +0.2732] | +0.2807 | [+0.1645, +0.3937] |
| Pooled | +0.1862 | [+0.1154, +0.2629] | +0.2668 | [+0.1784, +0.3518] |

P(improvement) = 100.0 % in all six. Bootstrap resamples **assays**, not rows: rows sharing an
assay share a receptor and a measurement protocol and are not independent. Both models see the
same resample each iteration, so shared sampling noise cancels.

### 14.4 Canonical vs non-canonical

| set | class | n | assays | untuned | epoch 40 | Δ overall r | 95 % CI |
|---|---|---:|---:|---:|---:|---:|---|
| Pooled | eval1 canonical | 1,063 | 669 | 0.0975 | **0.3154** | **+0.2178** | [+0.1360, +0.3029] |
| Pooled | eval2 non-canonical | 666 | 129 | 0.3974 | **0.5119** | +0.1097 | [−0.0303, +0.2886] |
| Test | eval1 canonical | 446 | 287 | 0.1842 | 0.2990 | +0.1201 | [+0.0163, +0.2209] |
| Test | eval2 non-canonical | 280 | 37 | 0.3049 | 0.5594 | +0.2295 | [−0.1080, +0.6403] |
| Validation | eval1 canonical | 617 | 382 | 0.0429 | 0.3279 | +0.2818 | [+0.1689, +0.3961] |
| Validation | eval2 non-canonical | 386 | 92 | 0.4335 | 0.4843 | +0.0495 | [−0.0598, +0.1605] |

Size-controlled, pooled: eval1 0.0582 → 0.3388 (Δ +0.285, CI [+0.167, +0.399]);
eval2 0.1187 → 0.3571 (Δ +0.179, CI [+0.016, +0.350]).

The untuned model is far weaker on canonical peptides (0.098) than on non-canonical ones
(0.397); fine-tuning largely closes that gap and helps canonical most.

**Under-powered, and to be disclosed when quoting:** eval2 spans only 129 assays pooled (37 in the test
half). Its **overall-r** improvement is not distinguishable from zero in any single split
(P 75 to 91 %). Its *size-controlled* pooled improvement is (CI excludes zero). The eval1 and
pooled results are unambiguous.

### 14.5 Calibration: the part the correlation hides

| set | r | **R²** | MAE | RMSE | mean bias | slope of y on pred | intercept | sd(pred) | sd(y) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| untuned test | +0.257 | **−0.860** | 1.780 | 2.153 | −1.380 | 0.390 | +0.393 | 1.041 | 1.579 |
| epoch-40 test | +0.438 | **+0.058** | 1.265 | 1.533 | −0.505 | 0.711 | +0.290 | 0.973 | 1.579 |
| untuned val | +0.216 | −0.753 | 1.735 | 2.088 | −1.152 | 0.296 | +0.173 | 1.153 | 1.577 |
| epoch-40 val | +0.402 | **+0.048** | 1.259 | 1.538 | −0.394 | 0.641 | +0.167 | 0.989 | 1.577 |

The untuned model has **negative R²**: it is worse than predicting the
mean label. Fine-tuning fixes the gross offset (bias −1.38 → −0.51) and roughly doubles the
regression slope (0.39 → 0.71), but **R² is still only +0.058 on test**: the fine-tuned model
explains ~6 % of label variance in absolute terms. Prediction spread stays at 0.62× the label
spread. The model is a useful *ranker across assays* and a poor *absolute predictor*. Any claim
phrased as "predicts binding affinity to within X log units" is not supported; "correlates with
binding affinity at r ≈ 0.44 across assays" is.

### 14.6 Reproducibility across independent runs

Run 1 (`y21jzssi`) and run 2 (`6z4emh9t`) share hyperparameters and training rows and differ
only in the split version, checkpointing policy and output directory.

| model | test overall r | test size-ctrl r | test MAE |
|---|---:|---:|---:|
| untuned Boltz-2 | 0.2571 | 0.1983 | 1.7804 |
| run 1, epoch 38 | 0.4300 | 0.4526 | 1.2841 |
| run 2, epoch 40 | **0.4378** | **0.4512** | **1.2651** |

Two runs agreeing to 0.008 on a held-out set indicates the result is not a seed artefact.
Run 1's bootstrap deltas recomputed: test +0.169 [+0.062, +0.292], val +0.169 [+0.081, +0.255],
pooled +0.173 [+0.105, +0.243].

**One caveat on run 1 that the summary documents make explicit:** epoch 38 was chosen by
maximising r on the **old v1 validation set**, whose rows are now spread across both v2 halves.
Run 1's test number is therefore mildly selection-contaminated with respect to the v2 boundary.
Run 2 was selected on the v2 validation half only and is the number to report.

### 14.7 Stopping-point sensitivity (a robustness check, not a selection)

Epoch 4 (the first local peak on validation, 4 GPU-hours) vs epoch 40 (the global max, 40
GPU-hours), both scored on test:

| metric | untuned | epoch 4 | epoch 40 |
|---|---:|---:|---:|
| overall r | 0.257 | 0.436 | 0.438 |
| Spearman ρ | 0.263 | 0.436 | 0.424 |
| size-controlled r | 0.198 | 0.440 | 0.451 |
| between-assay r | 0.222 | 0.471 | 0.448 |
| within-assay r | 0.039 | −0.005 | 0.019 |
| pairs ordered | 50.7 % | 48.4 % | 49.3 % |
| MAE | 1.780 | 1.334 | 1.265 |

Paired bootstrap, **epoch 4 − epoch 40**: Δ overall r **+0.000, CI [−0.052, +0.043]**;
Δ size-controlled **+0.001, CI [−0.041, +0.045]**; Δ MAE **+0.067, CI [+0.004, +0.147]**
(epoch 40 is genuinely better on error, not on correlation).

**The correct statement is: the correlation result is insensitive to stopping point, and an
epoch-4 model (one tenth of the compute) is within noise of the reported one on r, while
epoch 40 is measurably better on MAE.** It is *not* "epoch 4 is as good"; and epoch 40 stays
the reported checkpoint regardless, because it was the one selected on validation.

### 14.8 Leak-filtered test numbers

| filter | n | untuned r | ep40 r | Δ overall r (CI) |
|---|---:|---:|---:|---|
| none | 726 | 0.257 | 0.438 | +0.178 [+0.065, +0.316] |
| drop 2 rows with an assay also in train | 724 | 0.254 | 0.435 | +0.179 [+0.067, +0.314] |
| drop 70 rows with a receptor ≥ 90 % identical to a **val** receptor | 656 | 0.265 | 0.423 | +0.156 [+0.033, +0.313] |

The conclusion holds under every filter; the strictest one costs ~0.02 of the delta.

---

## 15. What was changed in the boltz source

`boltz_src` vs `~/boltz_finetune/boltz_patched`:

| file | changed lines | purpose |
|---|---:|---|
| `src/boltz/model/models/boltz2.py` | 206 | per-sample `precomputed_z` reconciliation at batch > 1 (the 2.05-log-unit silent bug); per-sample crop indices / pad mask / mol_type / affinity mask; `affinity_freeze_modules` support |
| `src/boltz/model/loss/affinity.py` | 146 | `[N,1]×[N]` reduction fix; `mode` (huber/ranknet/ranknet_w/hinge/listwise); `min_gap`, `margin`, `weight_clamp`; `center_by_assay` |
| `src/boltz/data/module/trainingv3.py` | 48 | empty crop **skips** the row in training instead of raising outside the try/except; validation still raises but now names the record and cause; `__getitem__` retry recursion bounded at 64 |
| `scripts/train/callbacks/progress_printer.py` | 35 | metrics hook moved from `on_validation_epoch_end` (callback hooks run *before* the LightningModule's) to `on_validation_end`; LR printed in scientific notation |
| `scripts/process/data_collector.py` | 23 | merge `manifest.json` across all chunk directories; the skip-if-exists rule kept only the first chunk's, silently truncating a 2,038-row dataset to 50 rows |
| `src/boltz/main.py` | 11 | restore the three inference hparam overrides (`run_trunk_and_structure=True`, `skip_run_structure=False`, `confidence_prediction=True`) without which a fine-tuned checkpoint **cannot be used for inference at all** |
| `scripts/train/callbacks/param_monitor.py` | 7 | guard `trainer.logger is None` |
| `src/boltz/data/module/inferencev2.py` | 2 | `assay_id` added to the collate exclusions (it is a string) |
| `scripts/train/config_aff/model/boltz2_affinity.yaml` | n/a | `affinity_mw_correction: false`; pairwise-mode knobs |
| `scripts/train/config_aff/data/default.yaml` | n/a | `AssayGroupSampler`, `num_workers: 0`, `embeddings_dir` |
| new: `src/boltz/data/sample/assay_group.py` | n/a | the activity-cliff / assay-group sampler |
| new: `scripts/train/config_aff/paths/vanilla*.yaml` | n/a | the vanilla path configs (v1, v2, val, test, trainasval) |

Every change carries an inline comment saying what breaks without it, so a future rebase does
not drop them.

### Deliberately *not* adopted

Upstream `Boltz2_affinity` patches `data/mol.py` to swallow missing CCD components
(`continue` instead of `raise`). For canonical-residue work that is harmless; here it is not, because
these NCAA peptides depend on hand-installed CCD pkls (A1APM, A1AT6, A1BZO, A1C3V, A1CH8,
A1EJL, A1EQM, A1L7N, M70), and a missing one would silently drop that residue's chemistry
instead of failing loudly. `boltz_src` keeps upstream's `raise`.

---

## 16. Discrepancies found while re-verifying this document

Every number in the existing `results/THESIS_RESULTS_affinity_finetune.md` reproduced from raw
data: the metric tables, the bootstrap CIs, the six-arm screen, the split balance, the trunk
freeze, the parameter counts. Five things did **not** reproduce exactly:

1. **`corr(MW, affinity)` in the training manifest.** THESIS_RESULTS §2 states **−0.020**.
   Recomputed over the 3,156 train rows it is **−0.0681**. −0.020 is the correlation over
   *all* 4,159 records in `manifest_v2.json` (3,156 train + 1,003 val), and coincidentally also
   over the delivered 3,312-row set (−0.0201). The train-only figure is −0.068. The conclusion
   ("train carries almost no MW-affinity signal") is unaffected.

2. **`corr(untuned prediction, MW) = −0.86`.** This figure appears in `SPLITS.md`,
   `run2.sh` and THESIS_SUMMARY as "this dataset". Recomputed: **−0.8508** on validation,
   −0.7771 on test, **−0.8179** pooled. −0.86 is not reproducible from the current prediction
   CSVs; −0.82 pooled is the right number to quote.

3. **Training loss "falls roughly six-fold".** Measured on run 2's logged step reports the drop
   is **~32-fold** (epoch-1 mean 1.816 → epoch-50 mean 0.056). Six-fold appears to come from
   run 1's differently-sampled log. Either way the point stands and is stronger, not weaker.

4. **32 of 3,156 train rows cannot be reconciled with the delivered SMILES columns.** For 24
   rows the RDKit heavy-atom count of `peptide_smiles` exceeds the ligand token count of the
   built structure by 1 to 7 atoms (e.g. `v1_163da173dcb2d827`: 46 vs 39); all 24 are flagged
   `flag_ncaa=1`, and `train_smiles.csv` gives the identical mismatch, so it is not a
   wrong-column problem. A further 8 train rows have no `peptide_smiles` string at all. The
   data-prep README's check "SMILES heavy atoms == folded ligand atoms, **3,312/3,312 exact**"
   does **not** reproduce against these CSVs. It is 1.0 % of train and no held-out row is
   affected, so it does not touch any reported number, but the provenance claim should be
   softened, or the check re-run against whatever SMILES source it originally used.

5. **`AB_README.md`'s "the boundary was cut on seq_cluster_90"** is not supportable as written:
   the cluster ids are assigned per-CSV and are not comparable across files (§7.3). The
   separation is real but is established by the alignment audit, not by that column.

Two further inconsistencies, cosmetic but confusing when reading the logs:

* The console printer labels the **within-assay ranking** line `<-- THE OBJECTIVE` in every
  validation block of run 2. It is not; run 2's declared and configured objective is
  `val/affinity_pearson`, overall correlation. The label is left over from the screen, which
  did select on within-assay r.
* `tools/screen_report.py` crashes (`TypeError`: the column is named `between`, which shadows
  `pandas.Series.between`). The screen numbers in §11 were recomputed with a standalone script.

Finally, one incomplete artefact: `ckpt_score_run2_ep23_test/` exists but holds no predictions;
its log stops after 29 lines. That scoring run was launched and never completed. Epoch 23 has
never been scored on test.

---

## 17. Limitations

1. **No end-to-end validation.** Every number here uses cached Pose-A pair representations and
   Pose-B transplanted coordinates. The trunk does not run at evaluation time and the
   coordinates are near-native rather than freshly Boltz-predicted. **The fine-tuned gain has
   not been shown to survive full-pipeline inference.** Scoring PPIKB / CPSet end-to-end with
   the fine-tuned head is the outstanding external check and has never been run.

2. **Within-assay ranking is not improved and mildly degrades** (§13). For per-target peptide
   selection this model offers nothing over the untouched one.

3. **Absolute prediction remains poor**: test R² +0.058, spread ratio 0.62, bias −0.51 (§14.5).

4. **Small, narrow training set.** 3,156 rows over 286 receptors and 430 assays. Training loss
   falls ~32× while validation r improves ~0.04 after epoch 1: later epochs overwhelmingly fit
   the training rows.

5. **Heterogeneous labels.** IC50, Ki, Kd and EC50 are pooled under one log-scale convention.
   Boltz-2 pools them too and justifies it by the pairwise intra-assay loss cancelling the
   inter-assay offset, but that only works to the extent the pairwise term dominates, and here
   it contributes about half of what the absolute term does (§9). The measurement mix also
   differs sharply between train (IC50-heavy: 45 % IC50, 40 % Ki, 13 % Kd) and held-out
   (Kd-heavy: 49 % Kd, 34 % IC50, 13 % Ki).

6. **EC50 imbalance between the halves**, disclosed: 66 of 1,003 validation rows (6.6 %) vs
   6 of 726 test rows (0.8 %). EC50 rows are heavily group-clustered so the splitter could not
   balance them without breaking a group. Every other balance axis matches to three decimals.

7. **val/test near-identity.** 70 of 726 test rows share a ≥ 90 %-identical receptor with the
   validation half (§7.3). Filtering them costs ~0.02 of the reported delta.

8. **eval2 is under-powered**: 129 assays pooled, 37 in test. Its overall-r improvement is not
   distinguishable from zero in any single split.

9. **The evaluation ligands are systematically larger than the training ligands** (median 97 to 106
   vs 71 heavy atoms), so held-out rows receive less receptor context inside the 256-token
   budget (median 134 to 143 vs 181 receptor tokens).

10. **6 eval2 rows are permanently unusable** in this parser: boltz names ligand atoms
    `<ELEMENT><index>` and rejects names over 4 characters (`schema.py:1256`), so any chlorine
    past atom 99 yields `CL144`. Same cause as the 2 missing train rows.

---

## 18. Reproducing this

```bash
cd ~/boltz_finetune/run_003_arch_verify

# ---- dataset (already built; this is the recipe) ----
.venv/bin/python tools/build_vanilla.py \
    --train-data ~/boltz2_project/posea_pocket_2026-08-16 \
    --eval-root  ~/boltz2_project/residue_trainset_2026-08-12/runs \
    --csv-dir   "~/Desktop/Training Data/sprint/final" \
    --audit      data/audit_full.csv \
    --extra-struct-dir data/recovered_poseB \
    --min-rec-tokens 1 --buffer eval \
    --out data/vanilla
.venv/bin/python tools/rebuild_eval_split.py          # v2 boundary, seed 20260824
.venv/bin/python tools/preflight.py --data data/vanilla --tokenize

# ---- train ----
./tools/preflight_run2.sh --full     # ~5 min, read-only, must print PREFLIGHT OK
./run2.sh                            # ~50 h, 50 epochs, 210 GiB of checkpoints

# ---- index every epoch from its raw predictions ----
tools/epoch_index.py --root ckpt_run2 --csv results/run2/epoch_index.csv

# ---- score (EMA-correct path; forward passes only, no weights written) ----
tools/score_ckpt.sh vanilla test
tools/score_ckpt.sh ckpt_run2/boltz2-affinity-posea/6z4emh9t/checkpoints/epoch=40-step=32349.ckpt test
tools/compare_ckpts.py ckpt_score_vanilla_test ckpt_score_run2_ep40_test

# ---- audits ----
tools/leak_flags.py          # exact receptor / assay overlap, 5-mer containment
tools/identity_audit.py      # pairwise alignment identity across all three splits
tools/ab_table.py            # the full metric table + assay-level bootstrap

# ---- make a checkpoint safe outside train.sh ----
tools/export_inference_ckpt.py <epoch.ckpt> <out.ckpt>   # EMA -> state_dict, 3.96 -> 1.97 GiB
```

**Discipline that produced these numbers, and that must be kept:** the test half stays untouched
until the epoch is chosen on validation. Run 1's earlier 0.409 figure was the result of
choosing on test and reporting on test.

---

## 19. File map

```
run_003_arch_verify/
├── run2.sh                              the launcher (4 pre-flight gates)
├── train.sh                             env + cwd wrapper around trainv2.py
├── boltz_src/                           patched boltz, editable-installed
│   └── scripts/train/config_aff/
│       ├── config.yaml  data/default.yaml  model/boltz2_affinity.yaml
│       └── paths/vanilla_v2.yaml  vanilla_val_v2.yaml  vanilla_test_v2.yaml
├── data/vanilla/consolidated/
│   ├── structures/    4,903 symlinks -> *poseB_coords*      (Pose-B coordinates)
│   ├── embeddings/    4,903 symlinks -> Pose-A runs         (cached trunk z)
│   ├── mols/  msa/    4,903 each
│   ├── manifest_v2.json          3,156 train + 1,003 val
│   ├── manifest_val_v2.json      1,003     manifest_test_v2.json   726
│   ├── val_split_v2.txt  test_split_v2.txt
│   └── SPLITS.md                 the split contract
├── ckpt_run2/boltz2-affinity-posea/6z4emh9t/checkpoints/   50 epochs + last.ckpt (210 GiB)
├── ckpt_run2/validation_predictions/    val_predictions_epoch_0..49.csv
├── ckpt_score_vanilla_test/             untuned model on the test half
├── ckpt_score_run2_ep40_test/           reported checkpoint on the test half
├── ckpt_score_run2_ep4_test/            stopping-point A/B
├── ckpt_score_run2_ep23_test/           EMPTY, launched but never completed
├── logs/run2/run2_20260824_164927.log   full console (50 validation blocks)
├── results/run2/
│   ├── config_snapshot_20260824_164927.txt   written BEFORE the run
│   ├── run2.sh.snapshot                      the exact script as launched
│   ├── epoch_index.csv                       50 rows: r, r_size, within_r, MAE, ckpt
│   ├── {val,test}_v2_leakage_flags.csv       per-row exact-overlap flags
│   ├── identity_cross_split.csv              all receptor pairs >= 50% identity
│   ├── leak90_val-test_test_rows.csv         the 70 near-duplicate test rows
│   └── ab/{ab_table,ab_comparisons,ab_table_filtered,ab_table_valtest90}.txt
├── results/run1_final/                  run 1 archive + rebalanced_eval/ (v2 scoring)
├── results/THESIS_RESULTS_affinity_finetune.md
└── VANILLA_FINETUNE.md                  this document
```

Upstream data (not in this tree):

```
~/boltz2_project/posea_pocket_2026-08-16/consolidated/
    structures/                3,312   Pose-A StructureV2
    structures_poseB_coords/   3,212   Pose-B coordinates transplanted in
    embeddings/                3,312   trunk s and z, fp32   (275 of the 278 GB)
    transplant_coords.py       the transplant, with its design rationale in the docstring
    transplant_skipped_{ids,summary}.txt
    README_DATA_PREP.md        how the Pose-A run was configured and what was verified
~/boltz2_project/residue_trainset_2026-08-12/runs/pose_a_eval{1,2}/
    boltz_results_chunk_NNNN/  chunked predictions + embeddings
    pre_affinity_poseB_coords/ 1,192 and 813 transplanted structures
~/Desktop/Training Data/sprint/final/
    train_residue.csv  train_smiles.csv  eval1_canonical.csv  eval2_ncaa.csv  SHA256SUMS
~/.boltz/boltz2_aff.ckpt      pristine, mode 444, sha256 dcc5cd37...2ca9e
```
