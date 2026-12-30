# bindfuse

Code, data and reproduction scripts for **"Fine-Tuning and Fusion: Towards Accurate
Protein-Peptide Binding-Affinity Prediction"**. Bachelor's thesis, Nils Beham,
Chair of Theoretical Biophysics (T38), Technische Universität München, September 2026.

Boltz-2 predicts biomolecular structure well, but its affinity head was trained only on
protein-small-molecule data. This work asks how far that head generalises to peptides,
fine-tunes it under two input encodings, trains a protein language model and a graph
neural network alongside, and combines all four by score fusion.

```
Fine-tuning lifts test Pearson r to ~0.44 for three of four models.
+0.34 for the fourth. A de-biased mean of all four reaches r = +0.573, MAE 1.46 kcal/mol,
better than any single model, and better than an untuned fusion of them.
```

The first finding is negative: **out of the box, Boltz-2's
affinity head is a weak predictor for peptides and largely tracks molecular weight.**
Sections §4.2 to §4.4 document that, and this repository reproduces it.

## Core results

Test set Pearson *r*, each model before and after fine-tuning. The untuned column is the
variant of each model that entered the untuned fusion (Table A.13); *n* differs because the
PLM arm cannot represent every complex.

| model | encoding | *n* | untuned *r* | fine-tuned *r* |
|---|---|---|---|---|
| Boltz-2 affinity head | SMILES tokenisation | 675 | +0.260 | **+0.443** |
| Boltz-2 affinity head | residue tokenisation | 675 | +0.063 | **+0.435** |
| Ankh2-Ext1 with LoRA | sequence pair | 446 | +0.187 | **+0.340** |
| GEMS | interface graph | 675 | +0.374 | **+0.440** |
| **de-biased mean of all four** | score fusion | 675 | +0.435 | **+0.573** |

The fusion is better than every model it combines, and the gain survives controlling for
molecular weight, which is what the untuned head was mostly tracking:

| four-model fusion | *n* | *r* | MAE (kcal/mol) | *R*² | *r* controlled for MW |
|---|---|---|---|---|---|
| untuned | 675 | +0.435 | 1.63 | 0.183 | +0.400 |
| fine-tuned | 675 | **+0.573** | **1.46** | **0.323** | **+0.551** |

Only the two affinity heads are updated: 8.74 M of Boltz-2's 515 M parameters, 1.7 %. The
trunk, structure and confidence modules stay frozen throughout (§3.8).

Every number above is reproduced from released files by `reproduce/table_4_5.py`,
`reproduce/table_4_5_untuned.py` and `reproduce/table_a13.py`, in under a second each, with
no GPU and no network.

## Verify it yourself

No GPU, no downloads, no accounts. The data needed to check every value is in this repo.

```bash
git clone https://github.com/nilsbeham/bindfuse && cd bindfuse
python reproduce/check_thesis.py
```

That asserts 181 values against the released files (16 of them structural checks on the
provenance snapshot and checkpoint selection rather than printed numbers) and exits
non-zero if any of them fails. It uses the standard library only: no numpy, no scipy.
**The headline number is among them**: `reproduce/table_4_5.py` refits the combiner on
validation and recomputes r = +0.573 on the 675-row test set in under a second.

To use the code rather than only check it, `pip install .` gives you an importable
package; `docs/INSTALL.md` has the dependency extras, the exact environments and the two
projects that are not on PyPI.

Currently verified: 181 values across 9 tables and 4 structural checks. Correlations
are compared at a tolerance of 5e-4 or 6e-4; the fused MAE (printed to two decimals) and
Table A.10's caption-level rank agreement at 5e-3; Tables 4.1 and 4.2 and every count
exactly. One cell, Ankh2 peptide-only test *r*, is 0.3405 against a printed +0.341,
which is a rounding-convention difference rather than a mismatch.

| what | values | script |
|---|---:|---|
| Table 4.2: structural confidence vs. ΔG, 7 strata × 5 metrics | 35 | `reproduce/table_4_2.py` |
| Table 4.1: CPSet structure quality, 2 of 3 folding conditions | 8 | `reproduce/table_4_1.py` |
| Table 4.3: residue arm on test, 4 models × 4 metrics | 16 | `reproduce/table_4_3.py` |
| **Table 4.5 / abstract: the four-model fusion, r = +0.573, MAE 1.46** (fine-tuned column), plus each arm's *r* on the fusion arena (§4.8, Table A.12) | **6** | **`reproduce/table_4_5.py`** |
| Table 4.4: PLM arm, 6 configurations × 3 metrics | 18 | `reproduce/table_4_4.py` |
| Table A.2: PPIKB Pose C by peptide length and topology | 22 | `reproduce/table_a2.py` |
| Table A.10: all five GEMS fine-tuning seeds, plus the caption's rank-agreement claim | 20 | `reproduce/table_a10.py` |
| Table A.11: all six pairwise correlations between the fused models | 6 | `reproduce/table_a11.py` |
| Table A.13: all nine untuned baselines on the fusion arena | 18 | `reproduce/table_a13.py` |
| **§3.6 split sizes: the union of the four arms reconstructs 1,003 / 726 exactly** | 9 | `reproduce/check_splits.py` |
| dataset row counts quoted in §3.1, §3.2, §3.5, §4.4 | 7 | `reproduce/check_thesis.py` |
| provenance snapshot integrity: 13 modules, 11 known to differ from `src/` | 13 | `reproduce/check_provenance.py` |
| **checkpoint selection: every reported checkpoint is the validation arg-max** | 3 | `reproduce/check_selection.py` |
| `src/bindfuse/` imports: 169 modules parse, 21 packages, 90 relative and 1,201 absolute imports resolve | 169 | `reproduce/check_imports.py` |

`docs/COVERAGE.md` is the other half of this table: which thesis objects are **not**
asserted, and why each one cannot be. The interface-residue count those appendix tables
partial out was not retained, so it is reconstructed from the predicted evaluation
structures and checked against a stated tolerance rather than asserted exactly; three
further tables need per-fold GEMS predictions that no longer exist. Both groups are listed
there by name.

`ERRATA.md` records where the submitted thesis and this repository do not line up. Seven
entries, none of which changes a conclusion. The one worth reading before comparing the two
Boltz-2 arms is E7: each arm is a single run, and two runs of this setup with identical
configurations differed by 6.2 points on the validation ranking metric, so the +0.438 and
+0.431 should not be read as ranking the encodings.

## Reproducibility ladder

| tier | needs | time | reproduces |
|---|---|---|---|
| 1 | a laptop | seconds | every value in the table above, from files in this repo |
| 2 | 1 GPU | hours | per-arm predictions, from released weights + cached trunk representations; **done for all four arms, see `docs/RESCORE.md`** (the vanilla arm within its run-to-run variance) |
| 3 | 1 GPU | weeks | pose regeneration and retraining from scratch |

Tier 2 artifacts are published on Hugging Face:

| | what |
|---|---|
| [**nilsbeham/bindfuse**](https://huggingface.co/nilsbeham/bindfuse) | the fine-tuned checkpoints for all four arms, 6.2 GB, with their training configs, the validation record each was selected from, and the EMA verification logs |
| [**nilsbeham/bindfuse-data**](https://huggingface.co/datasets/nilsbeham/bindfuse-data) | the measurement index, every split, 3,314 predicted training poses and the per-row predictions of all four models, 1.1 GB |

Not published: the ~730 GB of cached Boltz-2 trunk representations, the raw training
checkpoints with their optimiser state, and the rows whose upstream is PDBbind. This
repository stays small and self-contained: **the headline claims verify with no network access
at all.**

## Layout

```
src/bindfuse/            the pipeline as it was run, as an importable package;
                         most modules need GPU-side dependencies, see below
  stats.py  the correlation helpers reproduce/ imports
  fusion.py the de-biased mean (§3.11), reimplemented for reproduce/
  core/     shared foundation: chain selection (§3.3), MSA alignment and cache
  smiles/   §3.2   SMILES generation, cyclization from atom positions, NCAAs, caps
  poses/    §3.3-3.5   Pose A/B/C prediction, Boltzina drivers, RMSD metrics
  data/     §3.1, §3.6, A.1.1   ChEMBL/BindingDB pulls, cleaning, verification
  arms/     §3.7-3.10   the four fine-tuning arms as they ran -- see arms/README.md
              vanilla/  Boltz-2 affinity head, SMILES tokenisation      (trex)
              residue/  same head, residue tokenisation, shrink-perturb (bronto)
              plm/      Ankh2-Ext1-HP with LoRA, and ConvBERT-PAD       (bronto)
              gems/     GEMS graph neural network                       (trex)
fusion/     §3.11   the three combiners and the cross-arm scale conversion
tools/      build_dataset_table.py -- regenerates data/splits/dataset.csv
reproduce/  one script per numbered table; check_thesis.py runs them all
data/       the tables those scripts read
  splits/dataset.csv   one row per evaluated complex: label, mw, assay, and
                       which of the four arms scored it
analysis/   the §4.4 confidence analysis as it was run
patches/    the two third-party changes, with idempotent appliers, and the residue
            arm's boltz 2.2.1 patch series
envs/       seven pip freezes, one per environment used
ERRATA.md   where the submitted thesis and this repository differ, and why
docs/       INSTALL.md, COVERAGE.md (what is and is not asserted), counts.md,
            RESCORE.md, table_4_2.md
thesis/     thesis.pdf, the submitted document every section and table number here
            refers to
```

Every `§` and table reference in this repository points into `thesis/thesis.pdf`, so the
numbering resolves without leaving the repository.

`docs/counts.md` maps every row count printed
in the thesis to the file that produces it: the four arms have different n because each
drops rows it cannot represent.

`docs/table_4_2.md` records that the placement check computes two centroid distances.
Table 4.2 uses the paired-Cα one; filtering on the other gives 427 rows where the table
says 466.

## What src/ is, and what it needs to run

`src/bindfuse/` holds the pipeline **as it was run**. The modules were written as flat
scripts that imported each other by bare name; grouping them into packages made every one
of those imports a latent failure, so the 35 cross-module imports were rewritten as
explicit relative imports and every directory was given an `__init__.py`. The tree is now
a proper package: `import bindfuse.poses.rmsd` works, with `src/` on the path.

A second class came from the release renames: modules that are still here under a
different name were imported by their pre release name, `smiles_gen` for
`smiles/generate.py` and nine more. Those 55 sites were rewritten too, each keeping the
original bare name as an alias so no call site changed.

`pip install .` therefore works, and `docs/INSTALL.md` covers the dependency extras.
`reproduce/check_imports.py` asserts the tree stays importable and runs in CI. It reads the
source with `ast` and never executes it, so it needs only the standard library: 169 modules
parse, 21 packages, every relative import resolves to a file that exists, and every absolute
import is either the standard library, a dependency declared in `pyproject.toml`, or one of
three documented exceptions. Anything else fails the check, which is what stops a bare name
or a stale pre release name from coming back.

Importing is not running. 35 modules import on the standard library alone; the rest need
PyTorch, Boltz-2, Lightning, hydra, RDKit, Biopython, pandas, SciPy, gemmi, parasail or
`datasets`, and the four arms need a GPU and the fine-tuned weights as well. Four more
imports come from PPISeq and GEMS, which are not on PyPI. The seven `envs/` pip freezes
record the exact environments used. Five tools in `arms/` are top level scripts with no
`__main__` guard, so they parse but do their work on import: `plm/tools/` `pick_lr.py`,
`pick_lr_stable.py`, `pick_stage2.py`, `summarize_runs.py` and `vanilla/apply_split_v2.py`.
Three of those selected published hyperparameters, so their bodies are left exactly as they
ran rather than restructured; run them with `python -m`.

`src/bindfuse/arms/` is otherwise published at the paths the four arms occupied on the
machines that ran them, absolute run paths intact, so the published tree matches what ran.
The `paths_*.yaml` files are the run configs verbatim.

`stats.py` and `fusion.py` are what `reproduce/` uses. `fusion.py` is a reimplementation of
the combiner written for this release; the code that ran is in
`provenance/fusion-2026-08-31/`.

`reproduce/`, `tools/` and the `patches/` appliers need only the standard library
(`reproduce/` adds `src/` to its path for `stats.py` and `fusion.py`), and `reproduce/` and
`tools/` run in CI: `.github/workflows/check.yml`, one ubuntu-latest / Python 3.12 job.

**What tier 1 does not prove.** Nothing in `reproduce/` loads a checkpoint or runs a forward
pass. The checks prove that the published statistics follow from the released predictions,
ruling out arithmetic error, wrong filters, mis-stated *n* and selection on test. They do
not prove that a given checkpoint emits a given prediction file.

That is tier 2, and it has now been run for **all four arms** on the machines holding the
weights. **`docs/RESCORE.md`** has the results: the residue arm reproduces **bit-exactly**
(all 683 predictions identical as strings at 17 digits, on *both* released checkpoints), the
PLM arm matches every stored digit, and GEMS matches to 2.9e-06 with the residual attributed
to float32 reduction order.

The vanilla arm does not reproduce bit-wise.
Two fresh passes of the same checkpoint disagree with each other by 4.14e-02, as much as
either disagrees with the released file, so the arm's scoring is nondeterministic,
almost certainly because of its `batch_size=4` padding, against the residue arm's batch of 1. The
shipped predictions sit inside that envelope, every published statistic survives to its
printed precision, and re-running the whole §4.8 fusion on freshly scored predictions gives
r = +0.573175 against a published +0.573. That one CSV cannot be reproduced row for row, here or anywhere else.

Two things that exercise turned up, both of which would silently break anyone re-scoring from
a published checkpoint. The released predictions used **EMA weights**: the raw `state_dict`
path misses by 0.586 and reproduces none of the 683 rows. And the **neighbouring epoch loads
without complaint and scores a plausible +0.404** against the correct file's +0.431, so a
model card written from the thesis's 1-indexed epoch numbers would ship the wrong weights
with nothing looking wrong. `src/bindfuse/arms/README.md` names every selected checkpoint
with its sha256.

## Data and licences

Code is MIT. Data is CC BY-SA 4.0; share-alike is required because the corpus derives in part from
ChEMBL. **No PDBbind-derived structures are redistributed**; identifiers only. Full
attribution in `LICENSE-DATA`.

Upstream: [Boltz-2](https://github.com/jwohlwend/boltz) (MIT, including weights),
[Boltzina](https://github.com/ohuelab/boltzina), [GEMS](https://github.com/camlab-ethz/GEMS),
p2smi, CPSet, PPIKB, ChEMBL, BindingDB, PPB-Affinity, PDBbind.

## Citation

See `CITATION.cff`.
