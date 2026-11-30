# Residue fine-tune: checklist against the spec

Every line below was executed today, not read off an earlier report.
Companion documents: `PREFLIGHT_2026-08-22.md` (the full audit), `README.md`
(P1 to P5 and the failure modes).

| # | requirement | state | evidence |
|---|---|---|---|
| 1 | Pose-B input | **OK** | `paths/residue.yaml` → `data/residue`; z and coords both from the Pose-B run |
| 2 | affinity head only | **OK** | 8.74 M of 515 M params train (1.7 %); `trunk moved 0.000e+00` on every logged step |
| 3 | fresh isolated copy | **OK** *(naming caveat)* | own `env/`, own `boltz_src/`, own data and checkpoints; only external reads are the stock ckpt and `~/.boltz/mols`, both read-only |
| 4 | ~50 % weight reset + noise | **OK** | `shrink` arm: λ=0.5, γ=0.1 → "reset 38 tensors, shrink-perturb 444, protected 36; 8.737 M params altered" |
| 5 | pair representation input | **OK** | precomputed z consumed, per-sample crop/pad reconciliation verified |
| 5b | single representation input | **NOT consumed** | see below; this is a genuine gap, not a configuration setting |
| 6 | Pose-B coordinates | **OK** | `pre_affinity_*.npz` coords; `skip_run_structure: true`, so the head scores the supplied coordinates |
| 7 | updated val/test (trex) | **ADOPTED 2026-08-22** | val 1132 / test 569 / train 3241; see below |
| 8 | masking correct | **FIXED (P5)** | mask was 3 on binder-binder; now `{0,1}`, verified on a real batch |
| 8b | token budget under residue encoding | **works, but 50 slots idle** | see below |
| 9 | distogram over CB | **OK** | 21 109 protein tokens checked: **0** residues that have a CB use anything else |
| 10 | console printout | **DONE** | epoch/step/lr/ETA, baseline→now, trend arrows, selection metric, patience bar |
| 11 | Weights & Biases | **BLOCKED** | a key exists in `~/.netrc` but returns HTTP 401 |

---

## 5b: the single representation is loaded but never used

`trainingv3.py:452` puts `precomputed_s` into the feature dict. Nothing reads it.
`boltz2.py:771` does

    s_inputs = self.input_embedder(feats, affinity=True)

so the affinity head gets the **input embedder's** single features, recomputed
from the (Pose-B-derived, cropped) features, not the Pose-B trunk's `s`.

This is upstream behaviour, and for `s_inputs` it is harmless: the input
embedder is frozen and in eval mode, so recomputing is identical to caching, and
it has the advantage of being computed on the *cropped* tokens, which a cached
tensor would need reconciling the way z does.

But the Pose-B **trunk** single representation genuinely never reaches the head.
The stock architecture has no input for it: `AffinityModule.forward` takes
`(s_inputs, z, x_pred, feats)` and folds s in only through
`s_to_z_prod_in1/in2`. Feeding the trunk `s` instead would be an architecture
change on the same footing as P4, and would belong in its own arm rather than
being introduced silently.

## 7: our val/test is not trex's val/test

Trex's current CSVs define **val 1147 / test 621 / buffer 282**. Our frozen lists
(`splits/`, written 2026-08-19 by `enforce_identity.py`) are **val 1098 / test 631**.
They are not the same partition:

    our val   : 936 trex-val   +   0 trex-test  + 162 trex-BUFFER
    our test  :   0 trex-val   + 542 trex-test  +  89 trex-BUFFER
    trex val not in our val : 211      trex test not in our test : 79

Nothing is on the *wrong* side: 0 of our val rows are trex-test and vice versa,
and both partitions are clean on receptor clusters (0 shared val↔test at 90 %).
The difference is that ours reshuffled 251 `buffer` rows into evaluation, which
trex's README explicitly warns against: *"A `buffer` split is a residual, not a
third representative sample. Reshuffling it into val or test shifts composition."*

**The consequence:** our training set contains

    183 rows trex labels 'val'
     30 rows trex labels 'test'

`drop_identity_leak.py` cannot see these: it removes train rows sharing a
receptor cluster with *our* lists, and by our lists those rows are legitimately
train. Against trex's definition they are train-on-eval.

Adopting trex's split is cheap (all 5246 rows are already built; it is a
re-partition of lists plus a re-run of the leak drop, minutes, no re-prediction):

    val  = trex val  ∩ built = 1107 of 1147 (96.5 %)
    test = trex test ∩ built =  535 of  621 (86.2 %)
    train= trex train∩ built = 3244 of 3314, then re-run the 90 % leak drop

Cost: the 258 built `buffer` rows stop being evaluated (251 of them are in our
val/test today). **That is a deletion from the current eval sets, and therefore a
decision about the evaluation protocol rather than a mechanical re-partition.**

## 8b: 50 of 256 token slots go unused

`AffinityCropper(max_tokens_protein=200)` is hardcoded in `trainingv3.py:281`.
Measured over 120 real training rows:

    native tokens          median 380   p10 156   p90 427   max 458
    kept after crop        median 206   p10 156   p90 225   max 247
      receptor             median 199                       max 200  <- the cap
      binder               median   9   p10   5   p90  33   max  47
    rows at the 200-residue receptor cap : 53/120 (44 %)
    rows using all 256 slots             :  0/120
    atoms after crop: median 1594, max 1859 of max_atoms=2048 (0 rows at the cap)

The binder costs ~9 tokens under residue encoding, so the receptor cap (tuned
when a SMILES ligand occupied 79 to 209 tokens) now leaves ~50 slots idle and
truncates the receptor on 44 % of rows. With
`pad_to_max_tokens: true` the per-step cost is fixed by `max_tokens`, so raising
`max_tokens_protein` to ~245 is **free in memory and compute**.

Recommendation: leave it at 200 for the paired residue-vs-control run, because a
larger receptor budget would confound the encoding comparison, and run
"receptor 245" as its own arm. A cheaper receptor is a genuine advantage *of* the
encoding and should be measured separately rather than folded into the comparison.

## 11: W&B

`~/.netrc` has an `api.wandb.ai` entry (86-char key) that returns
**401 Unauthorized**. No other key on the machine. `run_residue.sh` now defaults
to `WANDB_MODE=online`, probes the credential at launch, and falls back to
offline with a printed warning rather than failing mid-run. Offline runs lose
nothing (`wandb sync <dir>` uploads them afterwards), but cannot be monitored live.

To fix: `env/bin/wandb login --relogin <key>`.

## 3: naming

The trainer is **boltz**, not boltzina. `boltzina` is the structure-in inference
path and is not imported anywhere on the training path (grep is empty), though
the package is present in the env. `boltz_src/` is a copy of trex's
`run_003_arch_verify` boltz tree plus P1 to P5. The tree is isolated, but it is a
rebase of trex's rather than a fresh upstream checkout.

## 10: what the console now prints

    epoch 3/50 | step   18 |     6/6 (100.0%) | lr 2.55e-06 |  0.4m elapsed, ~0.0m left in epoch
        loss    4.550  =  value  1.443  +  ranking  1.914   [3 comparisons in batch]
        head moved    19.739   trunk moved 0.000e+00 (frozen, correct)   grad 0.5

    ========================================================================
      VALIDATION   epoch 3/50   step 18   lr 2.55e-06
      1086 rows scored   |   52.1 min this epoch   |   2.61 h into the run
    ========================================================================
        typical error            1.284 ->   1.176   better by 0.108 ^0.000-
        correlation (overall)    0.084 ->   0.113   better by 0.029 v0.002-
          .. telling assays apart   0.145          (49 assays -- NOT the objective)
          .. RANKING within assay  -0.006 ->  -0.603  worse by 0.598 v0.009-  <-- THE OBJECTIVE
          .. ranking spread      0.000  vs   0.678 in the labels   (  0% of real)
        prediction spread        0.001  vs   1.376 in the labels   (  0% of real) <-- COLLAPSING
        pairs ordered right      27.8% ^5.556+  (18 same-assay comparisons, 50% = coin flip)
        --------------------------------------------------------------
        SELECTING ON           val/affinity_within_r
          this epoch           -0.6035   best -0.5884 @ epoch 1
          patience             4 of 6 checks left before early stop  [##....]
        lowest error so far    epoch 1  (1.176)
    ========================================================================

Every validation reads against the zero-shot floor, re-measured today **after**
P5 on all 1086 val rows (`logs/zeroshot_residue_p5.log`):

    MAE 1.2840   pearson 0.0842   within_r -0.0056   pairs 52.4%

The pre-P5 figures (MAE 1.4065, r 0.1115, within_r **+0.0694**) are void. The
corrected number shows that the stock head has **no** within-assay ranking
signal on residue-encoded input: the apparent +0.069 was the 3× mask.
Fine-tuning now has a floor of 0.000 to exceed, which is a cleaner test.


---

# Update: trex's split adopted, 2026-08-22

Applied with `harness/tools/adopt_trex_split.py --apply`, then the 90 %-identity
leak drop re-run against the NEW lists.

    built pool 5246 records (manifest_preidentity + manifest_test)
      train   3263  (trex defines 3314, 98.5 % built)
      val     1132  (trex defines 1147, 98.7 % built)
      test     569  (trex defines  621, 91.6 % built)
      buffer   282  (100 % built, now in NO split -> consolidated/unused_buffer.txt)
      orphan     0
    leak drop vs the new lists: 22 train rows over 4 receptor clusters removed
    FINAL: train 3241   val 1132   test 569

Those 4 clusters are the same train-vs-val overlap trex's own files carry
(`train_residue.csv` shares 4 clusters with trex `val`), so the drop was needed
and is now applied.

Re-verified after the change: train/val/test pairwise disjoint, 0 buffer rows in
any split, 0 missing labels, 0 rows missing a structure or embedding,
`samples_per_epoch: 3241` matches the train count.

Backups: `consolidated/*.pre_trexsplit`, `splits/*.pre_trexsplit`,
`paths/residue.yaml.pre_trexsplit`.

**The shortfall is not a filter we chose.** 15 val and 52 test rows trex defines
were never built, because they carry a receptor plus TWO peptide chains and boltz
requires a single-chain binder. That is the same 72-row limitation the README
records; it is not a quality cut.

**The control arm still uses the old lists.** It must be re-partitioned the same
way before any residue-vs-control comparison, or the two arms are scored on
different rows.

**The zero-shot baseline is now stale again**: it was measured on the old
1086-row val set. `run_residue.sh` has the three `BOLTZ_BASELINE_*` exports
commented out with the re-measure command, so the console prints absolute
numbers rather than a wrong comparison.
