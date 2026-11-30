# Tier 2: do the released predictions come from the released checkpoints?

`reproduce/` proves that the published statistics follow arithmetically from the
prediction CSVs in `data/`. It never loads a checkpoint. This page records the
separate exercise that closes the remaining link:

```
thesis number  <-  reproduce/  <-  released CSV  <-  THIS PAGE  <-  checkpoint
                   tier 1                            tier 2
```

Every arm was re-scored from its checkpoint on the machine that trained it, and the
output diffed row by row against the file this repository ships. Numbers below were
recomputed independently from the re-scored CSVs, not copied from the run reports.

## Results

| arm | verdict | rows | max abs diff | r(re-scored, shipped) | test *r* re-scored | published |
| --- | --- | --- | --- | --- | --- | --- |
| residue (§3.8), epoch 13 | **bit-exact** | 683/683 | 0.0 | 1.0000000000 | +0.431074 | +0.431 |
| residue (§3.8), epoch 50 | **bit-exact** | 683/683 | 0.0 | 1.0000000000 | +0.359105 | +0.359 |
| PLM (§3.9) | exact at stored precision | 446/446 | 0.0 | 1.0000000000 | +0.3405 | +0.340 |
| GEMS (§3.10) | reproduces | 718/718 | 2.9e-06 | 1.0000000000 | +0.4309 | +0.4309 |
| vanilla (§3.7) | reproduces within run-to-run variance | 726/726 | 4.5e-02 † | 0.9999430367 | +0.438124 | +0.438 |

No arm had an id present in one file and absent from the other.

† Two fresh vanilla passes differ from *each other* by 4.14e-02, so the shipped file
sits inside the run-to-run envelope rather than outside it. See the section below.

**Residue** is the strongest result available: all 683 predictions match as *strings*
at full 17-digit precision, with no residual to attribute, and this holds for *both*
released checkpoints, epoch 13 and epoch 50, each against its own prediction file.
Two independent checkpoints reproducing exactly is what rules out a coincidental
match on a single file.

**PLM** matches every stored digit, but both files store only 6 decimals, so a
GEMS-sized 4e-6 residual would be invisible. It is exact at the precision released,
which is a weaker claim than the residue arm's and is stated as such.

**GEMS** matches all five seeds and the ensemble to four decimals against Table A.10,
recomputed from the re-scored predictions. The 2.9e-06 residual is float32
reduction-order nondeterminism in the PyG scatter ops. This arm uses no EMA.

## Which weights the released predictions used

EMA, and the distinction is not cosmetic. The two load paths differ:

- `resume=<ckpt>` restores the EMA weights via the callback's `on_load_checkpoint`
- `pretrained=<ckpt>` uses `load_from_checkpoint`, which loads the raw `state_dict`
  and never restores callback state

Scoring the residue arm's selected checkpoint both ways:

| load path | weights | max abs diff | r vs shipped | exact rows | test *r* |
| --- | --- | --- | --- | --- | --- |
| `resume=` | EMA | **0.0** | 1.0000000000 | 683/683 | +0.431074 |
| `pretrained=` | raw | 5.86e-01 | 0.9833220614 | 0/683 | +0.410102 |

The 502 tensors that differ between EMA and raw weights, at a maximum of 2.17e-03,
amplify to 0.586 in prediction space. **Anyone re-scoring from a published checkpoint
must use the EMA path or they will not reproduce these files.**

## Why naming the checkpoint file matters

The neighbouring epoch was scored deliberately, as a decoy. It loads without
complaint and produces an entirely plausible number:

| checkpoint | max abs diff | r vs shipped | exact rows | test *r* |
| --- | --- | --- | --- | --- |
| `epoch=12-step=10517.ckpt` (the 13th epoch) | 0.0 | 1.0000000000 | 683/683 | +0.431074 |
| `epoch=13-step=11326.ckpt` (the 14th) | 3.28e-01 | 0.9946502011 | 0/683 | +0.403620 |
| `epoch=49-step=40450.ckpt` (the 50th) | 1.32e+00 | 0.9348370646 | 0/683 | +0.359105 |

(The epoch-50 row is a decoy only against the *epoch-13* file. Scored against its own
`preds_test_epoch50.csv` it is bit-exact, 683/683; see the results table above.)

A model card written from the thesis's 1-indexed epoch numbers would pick the wrong
file, and nothing about the result would look wrong. `src/bindfuse/arms/README.md`
names every selected file with its sha256 for this reason.

## Environment

Re-scoring used bf16-mixed AMP, `matmul_precision=high`, TF32 matmul off, cuDNN on;
torch 2.7.0+cu128, CUDA 12.8, cuDNN 9.7.1, RTX 5090, batch size 1. Both Boltz-2 arms
read their trunk representations from cache rather than recomputing them. Under these
settings the Boltz-2 forward path is bit-exact across runs, which is why the
residue arm's zero residual is attributable to that configuration rather than to chance.

## The vanilla arm reproduces within its own run-to-run envelope

The vanilla arm does not reproduce bit-wise, and the reason is not the checkpoint or
the weight path: the arm's scoring is nondeterministic. Two passes of the
*same* checkpoint through the *same* `resume=` path with the *same* config, run back
to back, disagree with each other as much as either disagrees with the released file:

| comparison | exact rows | max abs diff | mean abs diff | r |
| --- | --- | --- | --- | --- |
| **pass A vs pass B** | 0/726 | **4.14e-02** | 7.46e-03 | 0.9999461256 |
| pass A vs shipped | 0/726 | 4.46e-02 | 7.85e-03 | 0.9999430367 |
| pass B vs shipped | 0/726 | 3.98e-02 | 7.89e-03 | 0.9999419889 |

Test *r*: pass A +0.438124, pass B +0.438111, shipped +0.437795, all printing as
the published +0.438.

The released predictions are therefore statistically indistinguishable from a fresh
run, which is what reproduction can mean for a pipeline with this much variance. The
shipped file sits inside the envelope, not outside it.

Two candidate explanations are ruled out by these numbers. **It is not EMA:** the raw
`pretrained=` path gives 5.11e-02, inside the same envelope rather than systematically
apart, unlike the residue arm where raw missed by 0.586. **It is not a wrong
checkpoint:** a wrong checkpoint would sit far outside the envelope, as the residue
arm's neighbouring-epoch decoy does at 3.28e-01.

The likely mechanism is batching. This arm scores at `batch_size=4` with
`pad_to_max_tokens`/`pad_to_max_atoms`, so batch composition and padding enter the
numerics; the residue arm scores at batch size 1 and is bit-exact across runs. The
re-score used `max_tokens=256, max_atoms=2048, batch_size=4`, confirmed identical to
the original run's `run.yaml`, so this is variance *within* the configuration rather
than a difference between the runs.

### What this does and does not put at risk

Nothing reported. Refitting the Section 4.8 fusion with the freshly re-scored vanilla
column, offsets still fitted on the shipped validation half:

| | fused *r* | MAE (kcal/mol) | vanilla arm *r* |
| --- | --- | --- | --- |
| shipped vanilla | +0.572981 | 1.4604 | +0.442502 |
| re-scored vanilla | +0.573175 | 1.4600 | +0.442974 |
| published | +0.573 | 1.46 | +0.443 |

Every published figure survives to its printed precision, and the statistic moves by
about 3e-04 across runs against a value printed to three decimals.

What a downloader cannot do is reproduce `test_predictions_epoch41.csv` row for row
from the released checkpoint. Neither can this project. Expect agreement to about 5e-02 per row and to the printed precision on
every statistic.

It also means the residue arm's zero residual is a property of that arm's scoring
configuration, not a general guarantee of the Boltz-2 forward path. Both facts belong
in the model cards.
