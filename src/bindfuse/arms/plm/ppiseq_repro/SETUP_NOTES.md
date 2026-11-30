# ppiseq isolation: setup notes

Created 2026-08-05 on `bronto`. Fully independent of `boltzina-env` and of
`boltz_finetune_iso_2026-08-05`. Nothing outside this directory was touched.

| | |
|---|---|
| Isolation root | `/home/nilsbeham/ppiseq_iso_2026-08-05` |
| Venv | `ppiseq-env` (python 3.12.3, `python3.12 -m venv`) |
| Repo | `ppiseq_src`: Proteinea/ppiseq @ `f15f4a919e80d6945e84fd5570c5dda7561da322`, **unmodified** |
| HF cache | `hf_cache` (`HF_HOME`), 29 GB, not the user-global `~/.cache/huggingface` |
| GPU | RTX 5090, 32 GB, **sm_120 (Blackwell)** |

Activate with:

```bash
source /home/nilsbeham/ppiseq_iso_2026-08-05/ppiseq-env/bin/activate
export HF_HOME=/home/nilsbeham/ppiseq_iso_2026-08-05/hf_cache
export CUDA_VISIBLE_DEVICES=0
```

## Deviations from ppiseq's declared dependencies

ppiseq's `pyproject.toml` cannot be installed as written on this machine. Each
change below is forced, not cosmetic.

| Declared | Installed | Why |
|---|---|---|
| `torch==2.6.0` | **`torch==2.7.0+cu128`** | 2.6.0 ships no `sm_120` kernels. Blackwell support starts at torch 2.7 + CUDA 12.8. Verified `sm_120` in `torch.cuda.get_arch_list()` plus real fp32/bf16 matmul and autograd. |
| `triton==3.2.0` | `triton==3.3.0` | Pulled by torch 2.7.0; 3.2.0 pairs with torch 2.6. |
| `sentencepiece==0.1.99` | `sentencepiece==0.2.0` | 0.1.99 has **no cp312 wheel** (cp310/311 only) and fails to build from source. Required by `T5Tokenizer` for ProtT5. |
| `torchtext==0.18.0` | **omitted** | Abandoned; pins `torch==2.3.0` and links the 2.3 C++ ABI, unusable with torch 2.7. Never imported by ppiseq. |
| `torchelastic==0.2.2` | **omitted** | Deprecated stub, superseded by `torch.distributed.elastic`. Never imported. |
| `torchvision`, `torchaudio` | **omitted** | Never imported by ppiseq; pinning them would over-constrain torch. |
| `esm` | **shimmed** | Unresolvable; see below. |
| (unpinned) `pandas` | `pandas==2.2.3` | Resolver wanted `pandas 3.0.5`, a major release postdating `datasets==3.3.1` by a year. Pinned to the 2.x line current when ppiseq was written. |

Everything else is at ppiseq's exact declared pin (`transformers==4.49.0`,
`datasets==3.3.1`, `peft==0.14.0`, `accelerate==1.4.0`, `scikit-learn==1.6.1`,
`scipy==1.14.1`, `safetensors==0.4.5`, `torchmetrics==1.5.1`, `einops==0.8.0`,
`hydra-core==1.3.2`, `omegaconf==2.3.0`, `biopython==1.84`, `wandb==0.18.5`).
`pip check` reports no broken requirements. Full list in `env_freeze.txt`.

### The `esm` shim

`ppiseq/models/backbones.py` imports `esm` at module top level (for the ESM3
backbone), so the import must succeed even for ProtT5/Ankh runs. The real
package cannot be installed here, verified by dry-run, not assumed:

* `esm` requires `transformers<4.48.2`, contradicting ppiseq's own
  `transformers==4.49.0` pin; and
* `esm` requires `torchtext`, which is incompatible with torch 2.7 (above).

Neither Phase-1 run uses ESM3, so `esm_shim/` provides a minimal stand-in
registered via `site-packages/_ppiseq_esm_shim.pth`. It satisfies the two
imports and **raises a RuntimeError if the ESM3 path is ever called**, so
nothing degrades silently. This keeps `ppiseq_src` byte-identical to upstream.
Any future ESM2/ESM3 comparison needs its own environment.

## Required config change for run 2

`enable_gradient_checkpointing=true` is **necessary** on this 32 GB card, and
is a knob ppiseq already exposes (repo default `false`). Measured on the
worst-case training complex (train idx 2471, ligand 6 chains x 593 tok):

| | peak VRAM |
|---|---|
| default (`false`) | **OOM** (28 GiB and climbing, of 31.35 GiB usable) |
| `true` | **21.9 GiB, fits** |

Cause: T5 upcasts attention scores to fp32 (`softmax(scores.float())`), so each
of the 48 layers holds a 6x16x593x593 fp32 tensor (~130 MiB). Checkpointing is
recompute-only and mathematically identical; PyTorch's non-reentrant checkpoint
preserves RNG state, so dropout masks are reproduced and results are unaffected.
The hardware behind the published runs is not documented; an 80 GB card would
remove the constraint.

When re-measuring this, note that `from_pretrained` returns the backbone in
**eval** mode, and `training` does not propagate from a parent module unless
`.train()` is called. A standalone probe that omits `model.train()` will show
gradient checkpointing as silently inert, because the T5 branch is
`if self.gradient_checkpointing and self.training`. The real `Trainer` calls
`model.train()`, so checkpointing does engage during actual training.

## Dataset

`load_dataset("proteinea/ppb_affinity", "filtered", trust_remote_code=True)`
works through ppiseq's own loader: **no custom loader needed**. Schema matches
`ColumnNames(ligand="Ligand Sequences", receptor="Receptor Sequences", label="KD(M)")`
exactly; splits are train 6485 / validation 965 / test 757.

Caveat: the `filtered` config is served by a **dataset script** (`ppb_affinity.py`),
which `datasets>=4.0` removed support for. The pinned `datasets==3.3.1` still
supports it. Any future bump past 4.0 breaks this call and would need the CSV
read directly (`filtered.csv` carries a `split` column with the same 6485/965/757).

Label transform is `pKd = |log10(KD + 1e-10)|`. The `eps=1e-10` floor caps pKd at
10.0, which compresses the 20 strongest binders (KD < 1e-10, min 2e-16).
Reproduced as-is.

---

# Phase 1 results (2026-08-05, seed 7, ppiseq's default; published = mean ± sd over 3 seeds)

Both runs used ppiseq's stock `train_config.yaml` (30 epochs max, batch 1,
grad-accum 32, lr 5e-4, early stopping patience 5 on `eval_validation_spearman`).
Test numbers are from the epoch that maximised validation Spearman, i.e. the
model `load_best_model_at_end=True` restores.

## Run 1: Prot-T5 + ConvBERT-PAD (frozen backbone), 8 epochs, 69 min

| metric | ours | published | delta |
|---|---|---|---|
| Spearman (val) | 0.4680 | 0.48 ± 0.02 | −0.0120 |
| Spearman (test) | 0.4650 | 0.48 ± 0.03 | −0.0150 |
| Pearson (test) | 0.4925 | 0.51 ± 0.02 | −0.0175 |
| RMSE (test) | 1.3928 | 1.42 ± 0.10 | −0.0272 |

All four within one published sd. Best epoch 3, then 5 non-improving epochs.

## Run 2: Ankh2-Ext1 + Finetuning-HP (full fine-tune, bf16 + grad ckpt), 7 epochs, 4.05 h

| metric | ours | published | delta |
|---|---|---|---|
| Spearman (val) | 0.4810 | 0.48 ± 0.01 | +0.0010 |
| Spearman (test) | 0.4529 | 0.47 ± 0.01 | −0.0171 |
| Pearson (test) | 0.4663 | 0.48 ± 0.01 | −0.0137 |
| RMSE (test) | 1.5860 | 1.45 ± 0.13 | +0.1360 |

Validation matches closely. The test gap is not evidence of a broken
pipeline:

* The test split has n=757, so Spearman's own standard error is **±0.030**
  (ppiseq computes this itself as `eval_test_error_bar`). A 0.017 difference is
  ~0.5 standard errors, statistically indistinguishable.
* Epoch selection is finely balanced here. Epoch 3 scored val 0.4778 / test 0.4807;
  epoch 2 scored val 0.4810 / test 0.4529. A 0.003 validation difference decided
  a 0.028 test difference. Our test Spearman across epochs was 0.434 to 0.481
  (mean 0.455), straddling the published 0.47.
* We ran one seed; the published figure averages three.

## Assessment

Pipeline reproduces. Run 1 lands inside the published spread on every metric;
run 2 matches on validation and sits within one standard error of the test
statistic. The pipeline is therefore usable as a sequence-only baseline.

One caveat applies to any comparison against Boltz-2: single-seed
test Spearman on this dataset carries a ±0.03 standard error, and epoch
selection can move it by ~0.03 on its own. Differences smaller than ~0.05
between methods should not be treated as real without multiple seeds.
