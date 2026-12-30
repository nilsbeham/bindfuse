# Installing

Three levels, in increasing order of what they need. Only the first is needed to check the
thesis, and only the third needs a GPU.

## 1. Verify the published numbers (standard library only)

```bash
git clone https://github.com/nilsbeham/bindfuse && cd bindfuse
python reproduce/check_thesis.py
```

No install, no dependencies, no network. `reproduce/` and `tools/` import nothing outside
the standard library, which is why this is also what CI runs on every push.

## 2. Install the package

```bash
pip install .            # or: pip install -e .   for a development install
```

The base install declares **no dependencies**, so it always succeeds, and gives you an
importable package:

```python
from bindfuse import stats, fusion          # the correlation helpers and the combiner
import bindfuse.poses.rmsd                  # needs the extras below to run
```

`reproduce/check_imports.py` asserts that the tree stays importable: 169 modules, 21
packages, every relative import resolving to a file that exists, and every absolute import
either standard library, a dependency declared in `pyproject.toml`, or one of three
documented exceptions. It is static, so it needs no dependencies either.

Importing a module is not the same as running it. 35 modules import on the standard library
alone; the rest need the extras below.

## 3. Install the dependencies for the pipeline

Four extras, matching the four parts of `src/bindfuse/`:

```bash
pip install '.[smiles]'   # peptide SMILES generation, capping, cyclisation detection
pip install '.[data]'     # ChEMBL and BindingDB pulls, cleaning, verification
pip install '.[poses]'    # structure prediction and pose preparation (includes smiles)
pip install '.[arms]'     # the four fine-tuning arms
pip install '.[all]'      # everything on PyPI
```

A fifth extra stands apart from the pipeline:

```bash
pip install '.[figures]'  # matplotlib, for tools/figures.py and analysis/confidence/plots.py
```

`tools/figures.py` redraws the README plots into `docs/figures/`. The PNGs are committed, so
nothing in `reproduce/` imports it and CI never runs it; `'.[all]'` deliberately leaves it
out, to keep the promise that the check suite needs no installed package.

Every version floor in `pyproject.toml` is the version that actually ran. The exact pins are
in `envs/`, seven `pip freeze` files, one per environment used:

| freeze | used for |
|---|---|
| `posea_control.freeze.txt` | Pose A structure prediction |
| `boltzina-env.freeze.txt` | Boltzina affinity scoring |
| `p2smi_smilesgen.freeze.txt` | peptide SMILES generation |
| `residue_arm.freeze.txt` | residue arm fine-tuning |
| `plm_arm.freeze.txt` | PLM arm |
| `gems_retrain.freeze.txt` | GEMS arm |
| `run_003_arch_verify.freeze.txt` | architecture verification run |

To reproduce an environment exactly, use the freeze rather than the extra:

```bash
pip install -r envs/residue_arm.freeze.txt
```

### What is not on PyPI

Four imports come from projects installed from their own repositories, so `pip install` will
not fetch them:

| import | project | needed by |
|---|---|---|
| `ppiseq` | PPISeq | `arms/plm/score_plm.py`, `arms/plm/ppiseq_repro/` |
| `gems_compat`, `model`, `Dataset` | GEMS | `arms/gems/tools/` |

`arms/plm/ppiseq_repro/smoke_test.py` additionally imports PPISeq's own `train.py`, so it is
run from inside a PPISeq checkout rather than from here.

`fusion/peptide_ensemble.py` is published at the repository root, not inside the package.
`arms/gems/tools/run_analysis.py` and `test_methods.py` import it by name, so run them with
`fusion/` on `PYTHONPATH`.

### Boltz-2 must be patched

`boltz` and `boltzina` are pinned to exactly `2.2.1` and `1.0.1` because `patches/` applies
to those releases. Install them, then apply the patches with the idempotent appliers in
`patches/`. See `patches/README.md`. Without the patches the residue arm will not train and
the affinity mask will be wrong.

### GPU

`torch>=2.7` installs a CPU build by default. The runs used `torch==2.7.0+cu128`, from the
CUDA 12.8 index:

```bash
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
```

## Running a module

The modules are a package now, so run them as modules, not as files:

```bash
python -m bindfuse.arms.plm.score_v2 --help
```

Five tools in `arms/` are top level scripts with no `__main__` guard and do their work on
import: `plm/tools/pick_lr.py`, `pick_lr_stable.py`, `pick_stage2.py`, `summarize_runs.py`
and `vanilla/apply_split_v2.py`. Three of them selected published hyperparameters, so their
bodies are left exactly as they ran rather than restructured. `python -m` runs them
correctly.

The arms also carry the absolute paths of the machines that ran them, deliberately, so that
the published tree matches what ran. Point them at your own paths with the `paths_*.yaml`
run configs, which are the originals verbatim.

## Weights and cached representations

Not in this repository. Checkpoints, predicted structures and the cached Boltz-2 trunk
representations are published separately on Hugging Face, and `docs/RESCORE.md` records what
re-scoring from them reproduced.
