# Residue-encoded affinity fine-tuning

Created 2026-08-20 on bronto. Self-contained; nothing outside this directory is modified.

    input  = Pose-B trunk pair representation (z), residue-tokenised
    coords = Pose-B predicted coordinates (the SAME run that produced z)
    label  = 6 - pAff   (log10 affinity in uM, lower = stronger)

## Quick start

    ./run_residue.sh {keep|targeted|shrink|full}

There is no default arm on purpose. The residue input has NO zero-shot floor
(measured Pearson -0.05, vs +0.63 for SMILES on the same complexes), so a single
arm's number answers nothing. The arms are only interpretable against each other.

## Layout

    boltz_src/            trex's run_003 boltz tree + P1-P4 (see "Provenance")
    harness/              trainer, config, callbacks, tools, from trex run_003
    build_residue_dataset.py   stage -> prep -> coords -> assemble
    reinit.py             keep / targeted / shrink / full initialisation
    run_residue.sh        one arm
    splits/               v1 leftovers, superseded; see "Splits" below
    incoming/handoff_split_v2/  trex's v2 id lists, md5-verified
    archive/split_v1_2026-08-22/  the v1 lists and manifests, not loadable
    data/residue/         the built dataset

## Data (built, preflight-clean)

| | rows |
|---|---|
| train | 3566 |
| val | 1086 / 1098 frozen (98.9%) |
| test | 594 / 631 (94.1%) |

Those are the original build counts. The live split is v2; see below.

5292 staged -> 5292 preprocessed (0 failures) -> 5246 pre_affinity built
(46 rejected by the fail-closed atom-name check). `PREFLIGHT OK`, 0 failures,
corr(MW, value) = -0.027 (no molecular-weight shortcut).

Verified on samples: coords `max|d| = 0.00e+00` vs the CIF; tokenised count
EQUALS the embedding's z dimension on every row; binder `mol_type = 0`.

72 rows dropped: receptor + TWO peptide chains, so the binder is ambiguous and
boltz requires a single-chain binder. Costs 1 frozen-val row and 34 frozen-test
rows; compare the test arm on the intersection.

## Splits: v2, adopted 2026-08-24

The three arms get fused by an MLP stacker trained on the validation set, so
they have to score the same rows. Trex re-dealt their val/test boundary (v2)
because the old one gave test a 2nd-percentile draw on corr(MW, affinity), the
exact axis stock Boltz-2's affinity head reads. This arm followed.

| | v1 | v2 |
|---|---|---|
| train | 3241 | **3234** |
| val | 1132 | **997** of trex's 1003 |
| test | 569 | **683** of trex's 726 |
| parked | 282 buffer | **303** `unused_v2.txt` |

Every row we share with trex is on the same side: 0 disagreements. Our lists
are a strict SUBSET of theirs, for two reasons that cannot be fixed:

  * **49 rows trex has, we cannot build.** All ChEMBL, all `flag_ncaa=1`, 35 of
    49 cyclic and 35 of 49 multi-chain: residue encoding needs a single-chain
    binder. Ids in `consolidated/missing_from_build_v2.txt`; drop them on trex's
    side to make the two arms score identical rows.
  * **303 rows we built, trex never did.** v2 assigns them no side. Parked in
    `consolidated/unused_v2.txt`, kept on disk. Scoring rows trex cannot score
    would break the agreement the stacker depends on.

7 training rows were dropped: v2 promotes 251 `buffer` rows into evaluation, and
21 of them share receptor cluster rc0321 with those 7. Trex's policy gives the
receptor to the eval set. `consolidated/dropped_identity_leak_v2.txt`.

Verification, read-only and exiting non-zero on failure:

    env/bin/python harness/tools/check_split_v2.py

Two properties are reported, not asserted, because both are inherited from
trex's v2 unchanged and cannot be fixed without breaking row agreement:

  * val and test are exact-sequence receptor-disjoint but NOT 90%-cluster
    disjoint: 43 clusters span both halves (140 val rows, 70 test rows).
    `rebuild_eval_split.py` groups on an md5 of the receptor residues.
  * 2 test rows carry `assay_id_kind = "none"` upstream (no DOI, no PMID). They
    score on overall r and MAE but sit outside the within-assay ranking.

Our test half also skews canonical (eval1:eval2 65.3/34.7 against trex's
61.4/38.6) because 43 of the 49 unbuildable rows are NCAA rows in test. The
non-canonical test metric rests on 237 rows.

**Nothing from v1 is comparable to a v2 number.** v1 val was 1132 different
rows; that includes the +0.4330 overall-r peak of `res20260822_194028` and every
CSV under `archive/res20260822_194028_validation_predictions/`.

## Initialisation arms

`reinit.py`, selected with `./run_residue.sh <arm>`:

| arm | effect |
|---|---|
| keep | pretrained, unmodified (control) |
| targeted | hard-reset the readout + distance embedding |
| **shrink** | readout + dist-emb reset, shared pairformer blocks `theta <- 0.5*theta + 0.1*theta_fresh` |
| full | reset everything trainable |

`shrink` as of 2026-08-24: **38 reset / 396 shrink-perturbed / 84 protected**,
434 tensors and 8.731 M params altered, all inside `affinity_module*`.

Verification before a run, which loads the real model and the real stock checkpoint:

    PYTHONPATH=boltz_src/src env/bin/python harness/tools/check_init_shrink.py

**Fixed 2026-08-24:** `PROTECTED` matched `\.norm\.` but not `\.layer_norm\.`, so
48 LayerNorm tensors in `tri_att_start` / `tri_att_end` were being shrunk. Worse
than a plain shrink: boltz's `LayerNorm` has no `reset_parameters`, so
`_fresh_params` returned the *pretrained* value and the transform collapsed to
`0.6*theta`, a pure scale-down with no perturbation, which is the exact
distortion the code comments say to avoid. Runs before this date carry it
(`reinit.py.pre_layernorm`). Seed-43 fingerprint moved
`5f283674b65ab4d5` -> `f82d36f704017622`.

## Provenance, and why the tree was rebased

`boltz_src` started as a copy of `~/boltz_finetune/boltz_patched`, which turned
out to be materially older than trex's `run_003_arch_verify/boltz_src`: 8 files
differed and one module was missing entirely. Rebasing gained

  * `data/sample/assay_group.py`   required by the config; its absence caused the initial failure
  * `data/module/trainingv3.py`    retry-depth guard against unbounded __getitem__ recursion
  * `model/loss/affinity.py`       pairwise loss modes, margin, weight_clamp
  * `data/module/inferencev2.py`   assay_id must not go through tensor collation

Rebuild recipe: rsync trex's `boltz_src/src/boltz/`, then
`patch -p4 -i ~/boltzina_residue_2026-08-13/patches/residue_encoding.diff`
(hunk 2 rejects: the `Descriptors` import is already present. The 5th file,
`boltzina/data/parse/mmcif.py`, is not in this tree: boltzina is the
structure-in inference path and is not on the training path.)

## Patches on top

| # | effect |
|---|---|
| P1 | polymer chain accepted as affinity binder; peptide MW computed |
| P2 | `affinity_mask` tokens exempt from the cropper's 200-token protein budget |
| P3 | CA/CB reference atoms for modified residues inside a polymer |
| P4 | `contact_distogram` + `balanced_pooling`, zero-gated, **default off** |
| P5 | `cross_pair_mask` clamped to {0,1}; see below |

**P5 (added 2026-08-22, before the first real run).** `cross_pair_mask` is built
as `lig*rec + rec*lig + lig*lig` on **float32** masks, so the three terms add
rather than OR. Upstream that is safe: the binder is NONPOLYMER, `rec` and `lig`
are disjoint, no entry exceeds 1. **P1 makes the binder a polymer**, so it is
inside `rec_mask` too and every binder-binder pair scored **3.0**. Verified on a
real batch before the fix: unique values `[0.0, 1.0, 3.0]`, 64 entries at 3.0 per
row. Three consumers, all silent:

  * `triangular_attention/attention.py:149`: `mask_bias = self.inf * (mask - 1)`
    with `inf = 1e9`, so a 3 becomes a **+2e9** attention bias instead of 0 and
    softmax collapses onto the binder-binder keys;
  * `triangular_mult.py:113,201`: `x = x * mask`, i.e. a plain 3x, twice per
    block over 8 (head 1) / 4 (head 2) blocks;
  * `affinity.py` pooled readout: `g = sum(z*cpm)/sum(cpm)`, so binder-binder
    pairs carry weight 3 in the weighted mean (5.7 % of the pooled weight rather
    than the 2.0 % a uniform mean gives).

Fixed with `.clamp(max=1)` at all three construction sites
(`boltz2.py:753`, `modules/affinity.py:192`, `modules/affinity.py:280`).
Backups: `*.pre_p5`. Support is unchanged (the non-zero pattern is identical);
only the magnitude on binder-binder entries moves 3 -> 1.

**Consequences to carry forward.** The control arm is untouched and must stay so:
its binder is NONPOLYMER, so its mask was already `{0,1}` and the clamp is an
exact no-op there (verified). But two earlier results were measured WITH the
distortion and are confounded: the zero-shot Pearson -0.05 from
`~/boltzina_residue_2026-08-13` (same code ships there), and
`logs/zeroshot_residue.log` (`within_r +0.069`). Re-measure both before quoting.
P4's balanced-pooling rationale also assumed a uniform mean and should be
re-derived. Smoke after the fix (identical seed, rows and steps): val MAE
1.318 -> 1.058, overall r 0.213 -> 0.252 on 40 rows.

P4 is off deliberately: changing initialisation and architecture at once makes
the result uninterpretable. It is the next axis, not this one. When enabled,
`strict_pretrained` must stay false: it adds two keys the stock checkpoint lacks.

Local fixes made here, not from trex:

  * **OOM retry made idempotent.** `forward()` squeezes `feats["coords"]` in
    place, so the retry re-ran on mutated state and failed with an AssertionError
    that says nothing about memory, while the OOM that caused it was never
    printed. Snapshots and restores the mutated tensors. This bug affects the
    vanilla arm too.
  * **`PYTHONUNBUFFERED=1`** in `harness/train.sh`. Python block-buffers stdout
    at 8 KB when redirected, so a healthy run shows an empty log and appears to
    be hung.
  * **`preflight.py`** made encoding-aware: the binder is identified by
    `affinity_mask`, NOT `mol_type == NONPOLYMER`. The original would have failed
    every residue row while never firing its empty-crop check. Also reads npz
    shapes from the zip header instead of decompressing (~45 min -> minutes).

## Failure modes to avoid

**Never ship `consolidated/yamls/`.** `trainingv3.load_input` re-parses it and
does `record = replace(record, affinity=yaml_target.record.affinity)`, replacing
the manifest affinity (which carries `value`, the label) with one where
value is None. Every label silently zeroed, nothing in the logs. The vanilla arm
omits the directory for the same reason. `assemble` now hard-fails if it exists.

**Keep every epoch; do not select at write time.** (2026-08-24.) Run
`res20260822_194028` used `save_top_k=3` monitored on
`val/affinity_within_r`. Overall Pearson peaked at **+0.4330 on epoch 11** while
`within_r` was falling (0.128 -> 0.022), so epoch 11 never entered the top 3;
the slots stayed pinned to epochs 3/4/5 and `last.ckpt` was overwritten hourly.
**Those weights were not retained.** The 30-hour run therefore kept checkpoints
of the three weakest epochs by overall Pearson.

The remedy is not a better monitor: any monitor is a choice made before the curve
is visible. `SAVE_TOP_K=-1` is now the default: every epoch is written, the best
is chosen afterwards from the metrics. 4.3 GB/epoch, 215 GB for 50 epochs.
`run_residue.sh` derives the disk requirement from EPOCHS x SAVE_TOP_K and
`gpu_guard.sh` enforces it *before* the run starts.

    env/bin/python harness/tools/list_checkpoints.py [run_dir]

joins each checkpoint to the metrics it scored and flags any validated epoch
with no weights on disk. Three numberings are in play and it performs the
conversion: console **epoch 11** = file `epoch=10-step=*.ckpt` =
`val_predictions_epoch_10.csv`.

The earlier reasoning on the selection metric, which no longer has to be settled
in advance: not `val/affinity_pairs_ordered` (zero-shot 54.6%, every fine-tuned
sweep arm came in below it, ~0.9% SE around chance); not
`val/affinity_pearson` either (dominated by between-assay variance: overall r held at 0.247 across
epochs 4-5 while the within-assay part fell 0.202 -> 0.062). `SELECT_ON` now
only labels `best_model_path`; it defaults to `val/affinity_pearson`.

**Reloading a checkpoint.** Validation runs on **EMA shadow weights**
(`ema.py`, `eval_with_ema=True`), so a reported metric belongs to
`ema.ema_weights`, not `state_dict`. Load the whole checkpoint through Lightning:
pulling `state_dict` out by hand gives a different model than the one that
was measured. To score a saved epoch:

    ./run_residue.sh keep +validation_only=true disable_checkpoint=true \
      resume=/abs/path/epoch=10-step=8921.ckpt

Hydra's override grammar rejects the second `=` in that filename
(`mismatched input '=' expecting <EOF>`); `run_residue.sh` quotes `resume=`
accordingly. `last.ckpt` has no `=`, so the issue does not arise there.

**Lightning checkpoints carry no RNG state.** Keys are epoch, global_step,
state_dict, loops, callbacks, optimizer_states, lr_schedulers, hparams, ema.
A resume re-seeds, so it does not retrace the original data order, and RNG
alone has been measured to move this project's results by 6.2 points. Resuming
to "reproduce" a lost epoch is unreliable; rerunning from scratch on the same
seed is the faithful path.

**Validation prediction CSVs used to collide across runs.** They were written to
`default_root_dir/validation_predictions/`, shared by every run in the tree,
named only by epoch. The next run silently overwrote them. Now written under
`<run_dir>/validation_predictions/`. The pre-fix files from
`res20260822_194028` are preserved in `archive/`.

**Memory does not get much easier under residue encoding.** Measured over 400
rows each: median 381 tokens vs 442 for SMILES, only 1.16x, because the count
is dominated by the receptor (~372 residues), not the peptide. The real gain is
at the tail (>512 tokens: 7.0% -> 0.5%). With `pad_to_max_tokens=true`,
per-step memory is set by `max_tokens`, not the actual count, so the reduction
gains nothing unless max_tokens comes down too. Hence max_tokens=256, batch 4,
both matching vanilla.

**The GPU is shared** with another user on this machine. The OOM guard is
therefore required, not precautionary.

## Known scientific caveats

1. **The arms differ in more than tokenisation.** Vanilla is Pose-A z + Pose-B
   coords (deliberately mismatched); residue is Pose-B z + Pose-B coords
   (self-consistent). If residue scores higher, the difference cannot be cleanly
   attributed to tokenisation. The missing control is Pose-A z + Pose-A coords,
   and it is nearly free, since those coordinates already exist in
   `pose_a_eval*/pre_affinity/`.
2. **eval2 is expected to score lower for a non-model reason.** Modified residues
   get `res_type = UNK` (23.3% of binder positions), so NCAA chemistry reaches the
   model only through atom-level reference features, and eval2 is the NCAA set.
3. **No zero-shot floor**, so arms cannot be ranked by "improvement over
   baseline". Track the ensemble split (label-free; separated the two encodings
   10/10 previously) alongside within_r.
