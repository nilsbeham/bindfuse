# What `src/bindfuse/` is, and what it needs to run

| module | thesis sections | what it holds |
|---|---|---|
| `stats.py` | n/a | the correlation helpers `reproduce/` imports, standard library only |
| `fusion.py` | §3.11 | the de-biased mean, reimplemented for `reproduce/` |
| `core/` | §3.3 | shared foundation: chain selection, MSA alignment and cache |
| `smiles/` | §3.2 | SMILES generation, cyclization from atom positions, NCAAs, caps |
| `poses/` | §3.3 to 3.5 | Pose A/B/C prediction, Boltzina drivers, RMSD metrics |
| `data/` | §3.1, §3.6, A.1.1 | ChEMBL/BindingDB pulls, cleaning, verification |
| `arms/` | §3.7 to 3.10 | the four fine-tuning arms as they ran; see `arms/README.md` |

The four arms, in the order the thesis numbers them:

| arm | model | machine |
|---|---|---|
| `arms/vanilla/` | Boltz-2 affinity head, SMILES tokenisation | trex |
| `arms/residue/` | the same head, residue tokenisation, shrink-perturb | bronto |
| `arms/plm/` | Ankh2-Ext1-HP with LoRA, and ConvBERT-PAD | bronto |
| `arms/gems/` | the GEMS graph neural network | trex |

Most of these modules need GPU-side dependencies; see below.

## How the tree got here

`src/bindfuse/` holds the pipeline **as it was run**. The modules were written as flat
scripts that imported each other by bare name; grouping them into packages made every one
of those imports a latent failure, so the 35 cross-module imports were rewritten as
explicit relative imports and every directory was given an `__init__.py`. The tree is now
a proper package: `import bindfuse.poses.rmsd` works, with `src/` on the path.

A second class came from the release renames: modules that are still here under a
different name were imported by their pre release name, `smiles_gen` for
`smiles/generate.py` and nine more. Those 55 sites were rewritten too, each keeping the
original bare name as an alias so no call site changed.

`pip install .` therefore works, and [`INSTALL.md`](INSTALL.md) covers the dependency
extras. `reproduce/check_imports.py` asserts the tree stays importable and runs in CI. It
reads the source with `ast` and never executes it, so it needs only the standard library:
169 modules parse, 21 packages, every relative import resolves to a file that exists, and
every absolute import is either the standard library, a dependency declared in
`pyproject.toml`, or one of three documented exceptions. Anything else fails the check,
which is what stops a bare name or a stale pre release name from coming back.

## Importing is not running

35 modules import on the standard library alone; the rest need PyTorch, Boltz-2,
Lightning, hydra, RDKit, Biopython, pandas, SciPy, gemmi, parasail or `datasets`, and the
four arms need a GPU and the fine-tuned weights as well. Four more imports come from
PPISeq and GEMS, which are not on PyPI. The seven `envs/` pip freezes record the exact
environments used.

Five tools in `arms/` are top level scripts with no `__main__` guard, so they parse but do
their work on import: `plm/tools/` `pick_lr.py`, `pick_lr_stable.py`, `pick_stage2.py`,
`summarize_runs.py` and `vanilla/apply_split_v2.py`. Three of those selected published
hyperparameters, so their bodies are left exactly as they ran rather than restructured;
run them with `python -m`.

`src/bindfuse/arms/` is otherwise published at the paths the four arms occupied on the
machines that ran them, absolute run paths intact, so the published tree matches what ran.
The `paths_*.yaml` files are the run configs verbatim.

## The two standard-library modules the checks lean on

`stats.py` and `fusion.py` are what `reproduce/` uses.

| module | holds |
|---|---|
| `bindfuse.stats` | `pearson`, `spearman`, `ols_beta`, `ols_apply`, `residuals`, `size_controlled` |
| `bindfuse.fusion` | `fit_offsets`, `debiased_mean`, `boltz_to_paff`, `KCAL_PER_PAFF` |

`fusion.py` is a reimplementation of the combiner written for this release; the code that
ran is in `provenance/fusion-2026-08-31/`, and `fusion/peptide_ensemble.py` is the numpy
implementation the thesis actually executed.

## What needs nothing installed

`reproduce/`, `tools/build_dataset_table.py`, `tools/update_manifest.py`,
`tools/interface_counts.py` and the `patches/` appliers need only the standard library
(`reproduce/` adds `src/` to its path for `stats.py` and `fusion.py`), and `reproduce/` and
`tools/` run in CI: `.github/workflows/check.yml`, one ubuntu-latest / Python 3.12 job.

The single exception is `tools/figures.py`, which redraws the README plots and needs
matplotlib (`pip install -e ".[figures]"`). Nothing in `reproduce/` calls it and CI never
runs it; the PNGs it writes to `docs/figures/` are committed.
