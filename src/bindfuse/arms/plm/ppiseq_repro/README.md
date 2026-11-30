# PPISeq sequence-only baseline: Phase 1 reproduction, 2026-08-05 (bronto)

Self-contained bundle of the **Proteinea/ppiseq** Phase-1 reproduction: both best-epoch
checkpoints, all surviving training/eval logs, per-epoch metrics, and the full
environment record. `rsync`-ready as a single unit.

Purpose: establish a **sequence-only (PLM-based) binding-affinity baseline** to compare
against Boltz-2 Model 1 / Model 2. Phase 1 is validation of the pipeline against the
authors' own published numbers: **no CPSet/PPIKB data is involved anywhere in this
bundle.** Phase 2 (swapping in our own peptide data) was deliberately not started.

---

## What was run

Upstream: `Proteinea/ppiseq` @ `f15f4a919e80d6945e84fd5570c5dda7561da322`, **source
unmodified**. Entry point `training/train.py` with hydra overrides; stock
`train_config.yaml` otherwise (30 epochs max, batch 1, grad-accum 32, lr 5e-4, MSE,
attention pooling, seed 7, early stopping patience 5 on `eval_validation_spearman`,
`load_best_model_at_end=True`).

Dataset: `proteinea/ppb_affinity`, config `filtered`: train **6485** / validation **965**
/ test **757**. Loaded through ppiseq's own loader, no custom loader written. Labels are
`pKd = |log10(KD(M) + 1e-10)|`.

| | Run 1 | Run 2 |
|---|---|---|
| PLM backbone | `Rostlab/prot_t5_xl_uniref50` | `ElnaggarLab/ankh2-ext1` |
| Architecture | `pad` (pooled attention addition) | `hp` (hierarchical pooling) |
| ConvBERT head | **enabled** (`convbert_config.enable=true`) | disabled |
| Backbone | **frozen** (`trainable=False`, no-grad) | **full fine-tune**, 1.171 B params |
| Precision | fp32 | bf16 (`accelerate --mixed-precision bf16`) |
| Gradient checkpointing | off | **on** (required; see below) |
| Leaderboard row | "Prot-T5 / ConvBERT-PAD" | "Ankh2-Ext1 / Finetuning-HP" |
| Epochs run | 8 (early-stopped) | 7 (early-stopped) |
| Best epoch | 3 | 2 |
| Wall clock | 69 min | 4.05 h |

Both runs completed cleanly (`train_runtime` emitted, zero tracebacks, zero OOM).

**Gradient checkpointing on run 2 was not optional.** With the repo default (`false`) the
worst-case training complex (train idx 2471, ligand 6 chains x 593 tok) OOMs at 28 GiB of
the 31.35 GiB usable on this RTX 5090; with it on, peak is 21.9 GiB. Cause is T5 upcasting
attention scores to fp32 across 48 layers. Checkpointing is recompute-only and PyTorch's
non-reentrant implementation preserves RNG state, so this does not change results. Full
measurement in `SETUP_NOTES.md`.

---

## Published vs reproduced

Published = authors' README, **mean ± sd over 3 seeds**. Reproduced = **single run, seed 7**
(ppiseq's default). Test metrics are from the epoch that maximised validation Spearman,
i.e. the model `load_best_model_at_end=True` restores.

### Run 1: Prot-T5 + ConvBERT-PAD

| metric | reproduced | published | delta | sigma |
|---|---|---|---|---|
| Spearman (validation) | 0.4680 | 0.48 ± 0.02 | −0.0120 | 0.60 σ ✅ |
| **Spearman (test)** | **0.4650** | **0.48 ± 0.03** | −0.0150 | 0.50 σ ✅ |
| Pearson (test) | 0.4925 | 0.51 ± 0.02 | −0.0175 | 0.88 σ ✅ |
| RMSE (test) | 1.3928 | 1.42 ± 0.10 | −0.0272 | 0.27 σ ✅ |

### Run 2: Ankh2-Ext1 + Finetuning-HP

| metric | reproduced | published | delta | sigma |
|---|---|---|---|---|
| Spearman (validation) | 0.4810 | 0.48 ± 0.01 | +0.0010 | 0.10 σ ✅ |
| **Spearman (test)** | **0.4529** | **0.47 ± 0.01** | −0.0171 | **1.71 σ ⚠️ outside 1 SD** |
| Pearson (test) | 0.4663 | 0.48 ± 0.01 | −0.0137 | **1.37 σ ⚠️ outside 1 SD** |
| RMSE (test) | 1.5860 | 1.45 ± 0.13 | +0.1360 | **1.05 σ ⚠️ outside 1 SD** |

Machine-readable: `metrics/phase1_comparison.csv`.

---

## Accuracy review of the original write-up

> **Provenance of this section.** No third-party or independent audit document for
> this reproduction exists on disk. The only audit document present,
> `boltz2_project/env_audit_bronto.md`, is dated 2026-07-02, concerns the Boltz-2
> environments, and contains **zero** references to ppiseq, Ankh, ProtT5, or ppb_affinity.
> What follows is therefore a **self-review derived from the artifacts in this bundle**,
> not an external audit. Every claim in it is re-derivable by running
> `code/parse_results.py` against `logs/`.

### Verified correct

* **Run 1 is fully verified.** All four metrics fall within one published SD (max 0.88 σ).
  The best-epoch checkpoint self-identifies: `trainer_state.json` reports
  `best_model_checkpoint=checkpoint-609`, `best_metric=0.46797612…`, matching the reported
  validation Spearman of 0.4680 exactly. Same for run 2 (`checkpoint-406`,
  `best_metric=0.48103765…` = 0.4810).
* Early stopping behaved correctly in both runs (best epoch, then exactly 5 non-improving
  epochs, then halt). Neither run hit the 30-epoch ceiling.
* Dataset schema, split sizes, and the no-custom-loader claim are directly checkable from
  `logs/*.clean.log`.

### Corrections to the original write-up

* **Run 2's three test metrics are outside the published ±1 SD**, at 1.71 σ, 1.37 σ and
  1.05 σ. The original `SETUP_NOTES.md` assessment said run 2 "matches on validation and sits
  within one standard error of the test statistic." That sentence is *literally* true (the
  test statistic's own standard error is ±0.030) but it silently switches the yardstick
  from the *published SD* (±0.01) used for run 1 to the *test-set standard error* (±0.03),
  which is 3× wider. Placed next to "run 1 lands inside the published spread," it reads as
  though run 2 cleared the same bar, which it did not.
* The discrepancy was recorded: `parse_results.py` labelled all three run-2 test metrics
  `near-edge` (its label for >1 SD but ≤2 SD). `SETUP_NOTES.md`, the document that travels
  with the results, did not carry that qualifier into its assessment. **This bundle's tables
  now mark the three metrics explicitly.**

### Why run 2 is still an acceptable reproduction

Three independent reasons, all checkable from the data here:

1. **The published ±0.01 SD is narrower than the metric's own noise floor.** With n=757 test
   complexes, the standard error on Spearman's ρ is **±0.030**; ppiseq computes this itself
   and logs it as `eval_test_error_bar` (0.0304 at run 2's best epoch; see
   `metrics/run2_per_epoch.csv`). A 0.017 deviation is **0.56 standard errors** of the
   statistic being measured. No experiment on this test set can resolve a 0.01 difference,
   so a 3-seed SD of ±0.01 understates the true uncertainty of any single number.
2. **Epoch selection alone moves the test figure by more than the gap.** Epoch 2 scored
   val 0.4810 / test 0.4529; epoch 3 scored val 0.4778 / test **0.4807**. A **0.0032**
   validation difference (far below the validation noise floor) decided a **0.0278** test
   difference. Had epoch 3 been selected, the reported test Spearman would have been 0.4807,
   i.e. *above* the published 0.47. Run 2's test Spearman across all 7 epochs spans
   0.4339 to 0.4807 (mean 0.4550), straddling the published value.
3. **Single seed vs. a 3-seed average.** The published 0.47 is a mean; we drew one sample
   from that distribution. A single draw landing 1.7 σ from a 3-seed mean is unremarkable,
   especially given (1).

Corroborating: run 2's **validation** Spearman matches the published value to 0.001
(0.10 σ). A genuinely broken pipeline does not reproduce validation to three decimals and
miss test by 0.017.

**Assessment: pipeline reproduces; suitable as a sequence-only baseline.** Run 1 is
unambiguous. Run 2 reproduces the general finding (Ankh2-Ext1 + HP performs at roughly the
same level as ProtT5 + ConvBERT-PAD, both around ρ ≈ 0.45 to 0.48) while its specific test
numbers sit just outside the authors' quoted spread for the reasons above.

### Unverifiable / not established

These are open; none were tested:

* **We never reproduced the published *mean*.** One seed was run per config. Whether our
  seed-7 draw is typical, or whether a 3-seed average here would land on 0.47, is unknown.
  Resolving the run-2 question properly needs seeds 2 and 3.
* **The published numbers themselves were taken on trust** from the repo README. No
  independent recomputation of the authors' results, and no access to their raw runs.
* **Hardware/precision parity is unknown.** The authors' GPU, precision, and whether they
  used gradient checkpointing are not documented. Run 2 here used bf16 + checkpointing out
  of a 32 GB constraint; if they trained fp32 on 80 GB cards, small numerical divergence is
  expected and unquantified.
* **The four dependency deviations** (torch 2.7.0+cu128, sentencepiece 0.2.0, omitted
  torchtext/torchelastic, `esm` shim) are documented and reasoned in `SETUP_NOTES.md`, but
  their numerical impact was **not** isolated: no A/B against the authors' exact stack was
  possible, since that stack cannot be installed on Blackwell at all.
* **Only 2 of the 10 leaderboard rows were attempted.** Nothing here speaks to the ESM2/ESM3
  or Ankh-Base rows; the `esm` shim means ESM configs cannot run in this environment.
* **No comparison to Boltz-2 has been made.** That is Phase 2 and has not started.

---

## Contents

| Path | What |
|---|---|
| `README.md` | this file: configs, comparison, accuracy review |
| `SETUP_NOTES.md` | **as-is**: env build, all dependency deviations with reasons, VRAM measurements, dataset notes, original results section |
| `env_freeze.txt` | **as-is**: `pip freeze`, 84 packages, exact versions |
| `metrics/phase1_comparison.csv` | published vs reproduced, with delta / sigma / within_1sd per metric |
| `metrics/run1_per_epoch.csv` | 8 epochs × {validation, test}: spearman, pearson, rmse, loss, **error_bar**, n |
| `metrics/run2_per_epoch.csv` | 7 epochs × {validation, test}: same columns; **rows for epoch 2 and 3 are the epoch-selection comparison** |
| `metrics/run{1,2}_parse_output.txt` | `parse_results.py` output, incl. full per-epoch trajectory |
| `logs/run{1,2}.clean.log` | training logs, CR/progress-bar stripped, readable |
| `logs/run{1,2}.raw.log` | untouched stdout as captured |
| `logs/run{1,2}_resolved_config.yaml` | **exact** hydra-resolved config each run executed |
| `logs/run{1,2}_overrides.yaml` | the CLI overrides applied |
| `logs/download_ckpts.log`, `logs/drive_phase1.log` | checkpoint fetch + run orchestration |
| `checkpoints/run1_prott5_convbert-pad_best_epoch3_step609/` | **4.7 GB**: best-epoch checkpoint |
| `checkpoints/run2_ankh2-ext1_ft-hp_best_epoch2_step406/` | **14 GB**: best-epoch checkpoint |
| `code/` | `parse_results.py` (re-derives every metric here), `smoke_test.py`, `vram_probe2.py`, `drive_phase1.sh`, `deps.txt`, `esm_shim/` |

Each checkpoint holds `pytorch_model.bin`, `optimizer.pt`, `scheduler.pt`, `rng_state.pth`,
`trainer_state.json` (full log history), `training_args.bin`, plus `SOURCE_PATH.txt`
recording where it came from. These are `save_safetensors=false` Trainer checkpoints of the
**whole downstream model**, i.e. the PLM backbone weights are included, which is why run 1's
is 4.7 GB despite the backbone being frozen.

> **Size note.** `optimizer.pt` is **9.4 GB of run 2's 14 GB** (AdamW moments for 1.171 B
> params). It is only needed to *resume training*, not for inference or thesis
> reference. Excluding it:
> `rsync -a --exclude 'optimizer.pt' ppiseq_reproduction_2026-08-06/ <dest>/`
> drops the bundle from 19 GB to **9.4 GB**. It is retained by default so that both
> checkpoints are complete.

---

## Deliberately excluded

* **The `ppb_affinity` dataset itself.** Public, ungated, re-downloadable in seconds from
  `proteinea/ppb_affinity` (`filtered.csv`, 5.7 MB). It is **not this project's data**
  but the authors' benchmark, so it is not ours to archive as thesis material. The exact
  split sizes and schema needed to verify a re-download are recorded above and in
  `SETUP_NOTES.md`. Note the `filtered` config is served by a *dataset script*, which
  `datasets>=4.0` removed support for; use the pinned `datasets==3.3.1`, or read
  `filtered.csv` directly (it carries the `split` column).
* **The isolated Python environment** (`ppiseq-env/`, ~9 GB with CUDA wheels). Large and
  fully reconstructable from `env_freeze.txt` + the deviation table in `SETUP_NOTES.md`.
  Note torch must come from the cu128 index (`--index-url https://download.pytorch.org/whl/cu128`)
  because plain PyPI does not provide an sm_120-capable build.
* **The HF checkpoint cache** (`hf_cache/`, 29 GB). Public upstream weights
  (`Rostlab/prot_t5_xl_uniref50`, `ElnaggarLab/ankh2-ext1`), re-downloadable, both ungated.
* **The ppiseq source checkout.** Unmodified upstream; pinned by commit
  `f15f4a919e80d6945e84fd5570c5dda7561da322` above. Clone it rather than archive it.
* **Smoke-test and VRAM-probe run directories.** Short 24-sample runs used only to
  validate the pipeline before committing GPU hours; their stale checkpoints were deleted
  before the real runs so they could not contaminate results. The probe *scripts* are kept
  in `code/`.

---

## Provenance

```
Machine       : bronto (RTX 5090, 32 GB, sm_120 / Blackwell; 28 cores, 62 GB RAM)
Isolation root: /home/nilsbeham/ppiseq_iso_2026-08-05
Venv          : ppiseq-env  (python 3.12.3, torch 2.7.0+cu128, transformers 4.49.0)
Upstream repo : Proteinea/ppiseq @ f15f4a919e80d6945e84fd5570c5dda7561da322 (unmodified)
Dataset       : proteinea/ppb_affinity, config "filtered" (6485 / 965 / 757)
Seed          : 7 (ppiseq default), single seed per config
Run 1         : 2026-08-05 17:33 -> 18:39  (69 min, 8 epochs)
Run 2         : 2026-08-05 18:40 -> 22:43  (4.05 h, 7 epochs)
```

This work is **fully isolated** from `boltzina-env`, `boltz_finetune_iso_2026-08-05`, and
all Pose A/B work: a third independent venv, its own HF cache, nothing shared.

## Caveat to carry into the Boltz-2 comparison

Single-seed test Spearman on this 757-complex test set carries a **±0.03 standard error**,
and epoch selection alone can move it by **~0.03** (demonstrated by run 2's epoch 2 vs 3).
**Differences smaller than ~0.05 between ppiseq and Boltz-2 should not be treated as real
without multiple seeds.** 3 seeds per configuration are required before drawing
a head-to-head conclusion.
