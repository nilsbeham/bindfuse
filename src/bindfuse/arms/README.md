# The four fine-tuning arms

Code for Sections 3.7 to 3.10. Each arm trains a different model on the same split
(Section 3.6) and the same labels, and each contributes one column to the score
fusion of Section 3.11.

This directory is a **source archive**, not an installable package. The files sit
at the paths they occupied on the machines that ran them, with their original
inter-module imports, so that what is published is what ran. `reproduce/` is the
part meant to be executed on a laptop; this part documents provenance.

| Arm | Section | Model | Where it ran |
| --- | --- | --- | --- |
| `vanilla/` | 3.7 | Boltz-2 affinity head, SMILES/atom tokenisation | trex, `run_003_arch_verify` |
| `residue/` | 3.8 | Boltz-2 affinity head, residue tokenisation, shrink-and-perturb init | bronto, `boltz_residue_finetune_2026-08-20` |
| `plm/` | 3.9 | Ankh2-Ext1-HP with LoRA, and ConvBERT-PAD | bronto, `ppiseq_v2split_2026-08-27` |
| `gems/` | 3.10 | GEMS graph neural network | trex, `gems_retrain` |

## The two Boltz-2 arms share a harness, but not the same copy of it

Both arms run `trainv2.py` with the same Lightning callbacks. The copies are not
identical, and both are shipped, under `vanilla/harness/` and `residue/harness/`,
because each produced reported numbers.

`residue/harness/trainv2.py` is a strict superset. It adds:

- `strict_pretrained`, `init_strategy`, `init_lambda`, `init_gamma`: the
  shrink-and-perturb controls of Section 3.8, which the vanilla arm does not use.
  `init_strategy` defaults to `keep`, so the flags' existence does not change
  vanilla behaviour.
- `pl.seed_everything(..., workers=True)`. See below.

`residue/harness/callbacks/affinity_monitor.py` additionally reads the v2 manifest
filenames first, and prints the selection metric it is tracking. `param_monitor.py`
and `progress_printer.py` are byte-identical between the two arms.

## Run-to-run variance

The seeding call in `residue/harness/trainv2.py` carries a comment recording what
prompted it: two runs of the residue `shrink` arm with byte-identical configs
diverged by 6.2 points of `val/affinity_pairs_ordered` at the same step. The
global RNGs had never been seeded: `random_seed` in the data config reached only
the validation dataset's generator, so dropout, the sampler and CUDA all ran
unseeded.

The fix predates the reported runs: `trainv2.py` was last modified 2026-08-21,
and the reported residue run began 2026-08-24 15:32. Both Boltz-2 arms as
reported are seeded.

What the measurement still implies is a caveat on reading Section 4.5: the
vanilla and residue arms are each a single run, so a small difference between them is not resolvable against this variance.
The thesis does not rank them against each other, and reports a different *n* for
each (726 and 683), so no stated claim depends on the difference.

## `reinit.py` and its pre-fix twin

`residue/reinit.py` implements θ ← 0.5·θ + 0.1·θ_fresh over the affinity head,
protecting normalisation and gating parameters from re-initialisation.

`residue/reinit_prelayernorm.py` is the earlier version, shipped deliberately as a
documented negative control. It lacks `\.layer_norm\.` from the protected-name
pattern. Because Boltz's `LayerNorm` has no `reset_parameters`, θ_fresh came back
equal to θ for those tensors, so 48 tensors / 6,144 parameters in `tri_att_start`
and `tri_att_end` collapsed to θ ← 0.6·θ, a pure scale-down with no perturbation.
Measured effect: ‖θ‖ 11.4421 → 6.8653. The fix landed 2026-08-24 15:01, 31 minutes
before the reported run started, so the reported run has it.

## Which checkpoint file is which

Lightning names checkpoints with a **0-indexed** epoch. The thesis counts epochs from
1. So the file holding the *N*-th epoch is named `epoch=N-1`. Both Boltz-2 arms follow
this, by different routes: the residue launcher converts automatically
(`run_test_v2.sh:37`, `TAG=$((EP+1))`), and the vanilla arm was tagged by hand at
packaging. The result is the same convention in both.

Both arms also keep the neighbouring epochs on disk, so the wrong file loads without error
and scores plausibly. The table below names each one explicitly:

| thesis says | actual file | sha256 |
| --- | --- | --- |
| vanilla, epoch 41 (§4.5) | `ckpt_run2/boltz2-affinity-posea/6z4emh9t/checkpoints/epoch=40-step=32349.ckpt` | `bd02cac7692f7359cd1959525540546327ff8a5eb58dfe87163f699e6f707f45` |
| residue, epoch 13 (Table 4.3) | `ckpt_residue/boltz2-affinity-residue/res20260824_153242/checkpoints/epoch=12-step=10517.ckpt` | `f343193cf538c04ebd5fbeea9600ae462b133e3c08d106c499437953eaaedf37` |
| residue, epoch 50 (Table 4.3) | `…/res20260824_153242/checkpoints/epoch=49-step=40450.ckpt` | `b825b35178fd69062cbf71aebc1a9e9840e47a27efec8c9a37176e102f061d39` |
| GEMS, seed 4 (Table A.10) | `runs_v2/GEMS18d_v2s4_f0/GEMS18d_v2s4_f0_best_stdict.pt` | `872c3a06525da06360a3eddc2c4e1d1192382c25989327eed4b61695a93bd74c` |

The other four GEMS seeds, since Table A.10 reports all five:

| seed | sha256 of `runs_v2/GEMS18d_v2s{k}_f0/GEMS18d_v2s{k}_f0_best_stdict.pt` |
| --- | --- |
| 0 | `3f23553f8409ec653352a5542f3b0bb1e1aaa1cb300591701824d29505ddb291` |
| 1 | `c362f434550930af1f8b57528cb9cf2d612d3e847600a60e88b67a09c8ae97ea` |
| 2 | `d27c45eeeecc9faa07027e6b3f8d4d039b8f62e19da80865e60544940a3e5238` |
| 3 | `7897198e0002d93379b0736af23813813ea6f60da0a0bd14c0982b6a1ac765a7` |
| 4 | `872c3a06525da06360a3eddc2c4e1d1192382c25989327eed4b61695a93bd74c` |

Every hash above was computed directly from the file on the machine that holds it, not
copied out of a report. Seeds 0 to 3 were computed on trex and are the one
set not independently recomputed here.

The GEMS provenance is not evident from the filenames: the seed runs warm-start from
`models/pretrain_copy_final_split.pt`, which is bit-identical to `models/pretrain_fold2.pt`;
both are `b006c77a37e34ecee1684f8b23019a2f0f5b74905958d188d0479b655af581eb`, verified here.
Seven files under `models/` are copies of that one checkpoint. So
"seed 4 fine-tuned from pretrain fold 2" is accurate, but cannot be read off the paths.

`reproduce/check_selection.py` proves each of these is the validation arg-max. It does not
name the files, which is why they are named here.

## Why the per-arm *n* differ

Each arm drops complexes for its own reasons: the Boltz-2 arms where the cropper
could not fit the complex, GEMS where the graph could not be built, the PLM arm
where the peptide is non-canonical (Section 3.9). `data/splits/dataset.csv` records
membership per arm per complex, and `reproduce/check_splits.py` shows that the
union reconstructs the Section 3.6 split sizes exactly (1,003 validation, 726 test)
and that every per-arm *n* quoted in Chapter 4 falls out of it.
