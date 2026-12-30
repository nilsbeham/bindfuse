# bindfuse

**Protein-peptide binding-affinity prediction by fine-tuning and score fusion.**

Bachelor's thesis, Nils Beham, Chair of Theoretical Biophysics (T38), Technische
Universität München, September 2026.

[![thesis numbers](https://github.com/nilsbeham/bindfuse/actions/workflows/check.yml/badge.svg)](https://github.com/nilsbeham/bindfuse/actions/workflows/check.yml)
[![licence: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![data: CC BY-SA 4.0](https://img.shields.io/badge/data-CC%20BY--SA%204.0-blue.svg)](LICENSE-DATA)

📄 [**thesis.pdf**](thesis.pdf) · 🤗 [weights](https://huggingface.co/nilsbeham/bindfuse) ·
🤗 [data](https://huggingface.co/datasets/nilsbeham/bindfuse-data) ·
✅ [what is verified](docs/VERIFY.md)

---

Four models predict the same thing from different inputs: Boltz-2's affinity head with
SMILES tokenisation, the same head with residue tokenisation, Ankh2-Ext1 + LoRA, and the
GEMS graph network. A four-parameter de-biased mean combines them.

> **Fine-tuned four-model de-biased-mean fusion: r = +0.573, MAE 1.46 kcal/mol, n = 675
> test.** Untuned: r = +0.435, MAE 1.63.

![Fused prediction against the measurement, untuned and fine-tuned, on the 675-row test set](docs/figures/fusion_scatter.png)

The first finding is negative: **out of the box, Boltz-2's affinity head is a weak
predictor for peptides and largely tracks molecular weight.** Sections §4.2 to §4.4
document that, and this repository reproduces it.

## Verify it in one command

No GPU, no downloads, no accounts. The data needed to check every value is in this repo.

```bash
git clone https://github.com/nilsbeham/bindfuse && cd bindfuse
python reproduce/check_thesis.py
```

181 values, 9 tables, 4 structural checks, in a couple of seconds, and **the headline
number is among them.** Standard library only: no numpy, no scipy. See
[**docs/VERIFY.md**](docs/VERIFY.md) for the value-by-value list and the tolerances, and
[docs/COVERAGE.md](docs/COVERAGE.md) for what is deliberately *not* asserted.

## Results

Test-set Pearson *r*, each model before and after fine-tuning. Fine-tuning lifts three of
the four to about +0.44 and the fourth to +0.34; the fusion beats all of them.

![Test r per arm and for the fusion, untuned against fine-tuned](docs/figures/arm_r.png)

| model | encoding | *n* | untuned *r* | fine-tuned *r* |
|---|---|---|---|---|
| Boltz-2 affinity head | SMILES tokenisation | 675 | +0.260 | **+0.443** |
| Boltz-2 affinity head | residue tokenisation | 675 | +0.063 | **+0.435** |
| Ankh2-Ext1 with LoRA | sequence pair | 446 | +0.187 | **+0.340** |
| GEMS | interface graph | 675 | +0.374 | **+0.440** |
| **de-biased mean of all four** | score fusion | 675 | +0.435 | **+0.573** |

*n* differs because the PLM arm cannot represent every complex. The untuned column is the
variant of each model that entered the untuned fusion (Table A.13).

Only the two affinity heads are updated: 8.74 M of Boltz-2's 515 M parameters, 1.7 %. The
trunk, structure and confidence modules stay frozen throughout (§3.8).

### The gain is not molecular weight in disguise

Molecular weight is what the untuned head was mostly tracking. Partial it out of both the
prediction and the label and the fusion keeps almost all of its correlation.

![The fusion's r with and without molecular weight partialled out](docs/figures/mw_control.png)

| four-model fusion | *n* | *r* | MAE (kcal/mol) | *R*² | *r* controlled for MW |
|---|---|---|---|---|---|
| untuned | 675 | +0.435 | 1.63 | 0.183 | +0.400 |
| fine-tuned | 675 | **+0.573** | **1.46** | **0.323** | **+0.551** |

### A bigger combiner does not help

§3.11 fits three combiners on the same validation arena. The simplest wins.

![The three combiners of section 3.11](docs/figures/combiners.png)

Units throughout: 1 pAff = 1.3642 kcal/mol, and the Boltz scale is 6 − pAff.

## Reproducibility ladder

| tier | needs | time | reproduces |
|---|---|---|---|
| 1 | a laptop | seconds | every value in [docs/VERIFY.md](docs/VERIFY.md), from files in this repo |
| 2 | 1 GPU | hours | per-arm predictions, from released weights + cached trunk representations |
| 3 | 1 GPU | weeks | pose regeneration and retraining from scratch |

**Tier 2 has been run for all four arms.** The residue arm reproduces **bit-exactly**, the
PLM arm matches every stored digit, GEMS matches to 2.9e-06, and the vanilla arm's scoring
turns out to be nondeterministic. Every published statistic survives to its printed
precision, but that one CSV cannot be reproduced row for row, here or anywhere else.
[**docs/RESCORE.md**](docs/RESCORE.md) has the numbers, and the two traps that would
silently break anyone re-scoring from a published checkpoint.

## Downloads

| | what |
|---|---|
| 🤗 [**nilsbeham/bindfuse**](https://huggingface.co/nilsbeham/bindfuse) | the fine-tuned checkpoints for all four arms, 6.2 GB, with their training configs, the validation record each was selected from, and the EMA verification logs |
| 🤗 [**nilsbeham/bindfuse-data**](https://huggingface.co/datasets/nilsbeham/bindfuse-data) | the measurement index, every split, 3,314 predicted training poses and the per-row predictions of all four models, 1.1 GB |

Not published: the ~730 GB of cached Boltz-2 trunk representations, the raw training
checkpoints with their optimiser state, and the rows whose upstream is PDBbind. This
repository stays small and self-contained: **the headline claims verify with no network
access at all.**

## Layout

| path | what |
|---|---|
| [`thesis.pdf`](thesis.pdf) | the submitted document; every `§` and table reference here points into it |
| `reproduce/` | one script per numbered table; `check_thesis.py` runs them all |
| `data/` | the tables those scripts read; `splits/dataset.csv` is one row per evaluated complex |
| `src/bindfuse/` | the pipeline as it was run, as an importable package |
| `fusion/` | §3.11, the three combiners and the cross-arm scale conversion |
| `analysis/` | the §4.4 confidence analysis as it was run |
| `patches/` | the two third-party changes, with idempotent appliers, plus the residue arm's boltz 2.2.1 patch series |
| `provenance/` | the code snapshots taken at the time of the runs |
| `envs/` | seven pip freezes, one per environment used |
| `tools/` | `build_dataset_table.py`, `update_manifest.py`, `interface_counts.py`, `figures.py` |
| `docs/` | everything below |

[docs/PACKAGE.md](docs/PACKAGE.md) breaks `src/bindfuse/` down section by section and says
which parts need a GPU.

### docs/

| page | what |
|---|---|
| [VERIFY.md](docs/VERIFY.md) | what the check suite asserts, value by value, and at what tolerance |
| [COVERAGE.md](docs/COVERAGE.md) | what is **not** asserted, and why each one cannot be |
| [ERRATA.md](docs/ERRATA.md) | where the submitted thesis and this repository do not line up: seven entries, none of which changes a conclusion |
| [INSTALL.md](docs/INSTALL.md) | dependency extras, the exact environments, the projects not on PyPI |
| [PACKAGE.md](docs/PACKAGE.md) | what `src/bindfuse/` is, what imports and what needs a GPU |
| [RESCORE.md](docs/RESCORE.md) | tier 2: re-scoring all four arms from the released checkpoints |
| [counts.md](docs/counts.md) | every row count printed in the thesis, mapped to the file that produces it |
| [table_4_2.md](docs/table_4_2.md) | which of the two centroid distances Table 4.2's placement check uses |
| `figures/` | the plots on this page; `tools/figures.py` redraws them |
| `reports/` | the residue arm's per-complex test report |

The entry in [ERRATA.md](docs/ERRATA.md) worth reading before comparing the two Boltz-2 arms
is **E7**: each arm is a single run, and two runs of this setup with identical configurations
differed by 6.2 points on the validation ranking metric, so the +0.438 and +0.431 should not
be read as ranking the encodings.

## Install

`pip install .` gives you an importable package and needs nothing, because the check suite
needs nothing. The extras are per pipeline stage:

```bash
pip install -e .                # reproduce/ and tools/ -- standard library only
pip install -e ".[figures]"     # tools/figures.py, to redraw the plots above
pip install -e ".[all]"         # everything the four arms need, GPU side
```

[docs/INSTALL.md](docs/INSTALL.md) has the exact environments and the two projects that are
not on PyPI.

## Data and licences

Code is MIT. Data is CC BY-SA 4.0; share-alike is required because the corpus derives in
part from ChEMBL. **No PDBbind-derived structures are redistributed**; identifiers only.
Full attribution in [`LICENSE-DATA`](LICENSE-DATA).

Upstream: [Boltz-2](https://github.com/jwohlwend/boltz) (MIT, including weights),
[Boltzina](https://github.com/ohuelab/boltzina), [GEMS](https://github.com/camlab-ethz/GEMS),
p2smi, CPSet, PPIKB, ChEMBL, BindingDB, PPB-Affinity, PDBbind.

## Citation

See [`CITATION.cff`](CITATION.cff). The thesis is the primary reference; the data and the
weights each carry their own DOI, so they can be cited on their own:

| what | identifier |
|---|---|
| code | https://github.com/nilsbeham/bindfuse |
| data | [10.57967/hf/12914](https://doi.org/10.57967/hf/12914) |
| model weights | [10.57967/hf/12913](https://doi.org/10.57967/hf/12913) |

To cite the thesis directly:

```bibtex
@thesis{beham2026bindfuse,
  author      = {Beham, Nils},
  title       = {Fine-Tuning and Fusion: Towards Accurate Protein-Peptide
                 Binding-Affinity Prediction},
  type        = {Bachelor's thesis},
  institution = {Technische Universit\"at M\"unchen},
  address     = {Munich, Germany},
  year        = {2026},
  month       = {9},
  note        = {Chair of Theoretical Biophysics (T38)},
  url         = {https://github.com/nilsbeham/bindfuse}
}
```

```bibtex
@dataset{beham2026bindfusedata,
  author    = {Beham, Nils},
  title     = {bindfuse-data},
  year      = {2026},
  publisher = {Hugging Face},
  doi       = {10.57967/hf/12914},
  url       = {https://huggingface.co/datasets/nilsbeham/bindfuse-data}
}

@software{beham2026bindfusemodels,
  author    = {Beham, Nils},
  title     = {bindfuse: fine-tuned model weights},
  year      = {2026},
  publisher = {Hugging Face},
  doi       = {10.57967/hf/12913},
  url       = {https://huggingface.co/nilsbeham/bindfuse}
}
```
