# Pre-launch audit: residue-encoded affinity fine-tune
Run 2026-08-22, before the first real multi-hour run. Everything below was
executed, not read off a previous report.

## Summary

One blocker, **now fixed (P5)**. Everything else was clean. Re-verified after the
fix: mask is `{0,1}` on a real batch, support unchanged, control arm unaffected,
and a full launch smoke runs clean (`logs/preflight_p5_2026-08-22.log`).

---

## Blocker (fixed 2026-08-22): `cross_pair_mask` took the value **3** under residue encoding

`boltz2.py:746`, `modules/affinity.py:184`, `modules/affinity.py:265` all build

    cross_pair_mask = lig[:,:,None]*rec[:,None,:]
                    + rec[:,:,None]*lig[:,None,:]
                    + lig[:,:,None]*lig[:,None,:]

with `rec_mask = (mol_type == 0) * token_pad_mask`. Both operands are **float32**
(`featurizerv2.py:660,686`), so this is arithmetic addition, not a logical OR.

Upstream the affinity binder is always NONPOLYMER, so `rec` and `lig` are
disjoint and every non-zero entry is exactly 1. **P1 makes the binder a polymer**,
so the binder is inside `rec_mask` too and the binder-binder block scores
1 + 1 + 1 = **3.0**.

Confirmed on a real batch from the real datamodule (batch of 4, max_tokens 256):

    cross_pair_mask unique values: [0.0, 1.0, 3.0]
    each row: 8 binder tokens -> 64 entries == 3.0

Three separate consequences, all silent:

| site | how the mask is used | effect of 3 instead of 1 |
|---|---|---|
| `boltz2.py:751` | `z_affinity = z * cross_pair_mask[...,None]` | binder-binder block of z scaled 3x |
| `affinity.py:191` -> pairformer | `triangular_mult.py:113,201` `x = x * mask.unsqueeze(-1)` | 3x amplification, twice per block, 8 (head 1) / 4 (head 2) blocks |
| `affinity.py:191` -> pairformer | `triangular_attention/attention.py:149` `mask_bias = self.inf * (mask - 1)`, `inf = 1e9` | bias **+2e9** instead of 0, so softmax collapses onto binder-binder keys |
| `affinity.py:276` | `g = sum(z*cpm) / sum(cpm)` | binder-binder pairs get weight 3 in the pooled readout |

Measured on randomly-weighted modules with a 12-token toy pair (8 receptor,
4 binder): TriangleAttention output differs by **14 % L2**, TriangleMultiplication
by **10 %**, per layer, before compounding over the stack.

Why it matters in practice:

1. **The two arms are not comparable.** The SMILES/control arm's mask is `{0,1}`
   (verified). Only the residue arm is distorted, so any residue-vs-control gap
   partly measures this.
2. **It confounds the existing zero-shot result.** `~/boltzina_residue_2026-08-13`
   ships the identical code, so the Pearson −0.05 that established
   "residue encoding is fine-tuning-only" was measured with the mask at 3.
   `logs/zeroshot_residue.log` (within_r +0.069) likewise.
3. **It overlaps P4.** At the readout the 3x is an *upweight of the binder-binder
   block*, exactly what `balanced_pooling` was designed to add. Measured on a
   real row: binder-binder is 192/3392 = **5.7 %** of the pooled weight, not the
   64/3264 = 2.0 % that P4's motivating analysis assumed.

**Fix applied.** `.clamp(max=1)` at all three construction sites:
`boltz2.py:753`, `modules/affinity.py:192`, `modules/affinity.py:280`.
Backups at `*.pre_p5`. Verified afterwards on a real batch:

    BEFORE unique: [0.0, 1.0, 3.0]
    AFTER  unique: [0.0, 1.0]
    non-zero support identical (only magnitudes 3 -> 1 changed)
    SMILES/control-arm mask unchanged by the clamp (exact no-op)

The control tree is deliberately not patched: `harness/train.sh` there does
`unset PYTHONPATH` and uses its own installed boltz, and its binder is
NONPOLYMER so the clamp would change nothing. Its earlier runs stay valid.

Smoke after the fix, identical seed / rows / steps: val MAE 1.318 -> 1.058,
overall r 0.213 -> 0.252, within_r 0.809 -> 0.819 (40 rows, a smoke test, not a
result). P4's rationale has not been re-derived against the fixed mask.

---

## Checked and clean

**Data integrity**
- manifest 4550 = train 3464 + val 1086; test manifest 594, all ids unique.
- train ∩ test = 0, val ∩ test = 0, test-manifest ∩ train-manifest = 0.
- `samples_per_epoch: 3464` matches the actual train count.
- Every label present (0 missing) in both manifests; range −5.29..3.53.
- `consolidated/yamls/` **absent**, so the label-zeroing path is not active.
- Every row has `structures/pre_affinity_<id>.npz`, `embeddings/embeddings_<id>.npz`,
  `mols/<id>.pkl`, and every referenced MSA: 0 missing across all 5144 rows.
  (This matters because `trainingv3.py:450` loads embeddings under
  `if path.exists()`, so a missing file is silent.)
- 12 random rows: embedding z is `(1, N, N, 128)` with N exactly equal to the
  residue count; coords all finite; binder `mol_type = 0` on 200/200 sampled rows.

**Identity leak**
- `drop_identity_leak.py` re-run as a dry run against trex's
  `receptor_clusters_90.json`: **0 residual train rows** share a ≥90 % receptor
  cluster with val or test, in *both* the residue arm (3464) and the control arm
  (3277). No unmapped receptors in either.
- The `eval1_canonical.csv` edit at 10:57 is a no-op here: diffed against
  `.pre_identityswap_bak`, **only the `split` column changed, 6 rows**, exactly
  matching `split_corrections.csv`. `receptor_seq` is untouched, so the leak drop
  is unaffected, and the correction moved the CSV *towards* the boltz split lists.

**Code**
- P1 to P4 all present in `boltz_src` (binder-polymer accept, cropper exemption,
  CA/CB reference atoms, zero-gated P4 with `contact_distogram=False` default).
- `PYTHONPATH` puts `boltz_src/src` ahead of the venv, verified by import.
- env: python 3.12.13, torch 2.7.0+cu128, lightning 2.5.0, CUDA available;
  identical package versions to `~/boltzina-env`.
- Per-sample precomputed-z crop/pad reconciliation (`boltz2.py:687-733`) is
  correct: indexes `original_token_indices` per batch element and scatters back
  into padded positions.
- Seeding: `pl.seed_everything(random_seed, workers=True)` is in `trainv2.py`.
  Verified empirically: the two post-fix seedcheck runs agree to 0.002
  (within_r −0.761 vs −0.763, pairs 16.7 % vs 16.7 %). The pre-fix runs did not.

**Machine**
- GPU: 31.8 GiB free of 32.6, no other compute process.
- Disk: 1168 GiB free; checkpoints are 4.25 GB each, `save_top_k=3` + `last` ≈ 17 GB/run.
- `ckpt_residue/` already holds 56 GB of smoke/aborted-run checkpoints.

**Live launch test** (`logs/preflight_2026-08-22.log`, today, 6 train batches /
40 val rows, `disable_checkpoint=true`)
- launches, trains, validates, exits cleanly;
- `trunk moved 0.000e+00 (frozen, correct)`, 8.74 M of 515 M params training;
- 0 OOM skips, 0 dropped rows, ranking loss had comparisons on every step;
- no checkpoint written.

---

## Open decisions before launching

1. **`val_check_interval` is 1.0 in `config.yaml`** (once per ~866 steps). The two
   multi-epoch residue runs on record used **0.25** via CLI override, and both
   peaked on `within_r` at the *first* validation (step 223, ¼ epoch) and declined
   monotonically afterwards. At 1.0 the first look lands at step 866, past the
   peak. Either keep 0.25 (and raise `PATIENCE` to 8 to 12 checks) or lower the LR.
   Caveat: those two runs predate the seeding fix and disagreed with each other,
   so the shape is suggestive rather than measured.

2. **One seed.** `run_residue.sh` exposes no seed; every arm runs at
   `data.random_seed=43`. Repeats are now reproducible, but arm-vs-arm still needs
   2 to 3 seeds; val carries only 2954 within-assay pairs.

3. **The selection metric is thin.** `within_r` rests on 658 of 1086 val rows;
   the top assay contributes **27.8 %** of the pairs and the top three **48.9 %**.
   Same underpowering as the PLM arm.

4. **Composition shift, train -> val:** IC50 43→31 %, Ki 36→11 %, Kd 15→54 %.

5. **The arms score different rows.** `paths/control.yaml` points at
   `val_split.txt` (1098); the residue arm has 1086. `val_intersect_residue.txt`
   and `test_intersect_residue.txt` exist and are byte-equal to the residue lists,
   so the control arm must be scored on those for a head-to-head comparison.
