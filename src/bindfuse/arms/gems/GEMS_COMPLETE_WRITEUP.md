# GEMS on the peptide binding-affinity set: complete technical and results write-up

Written 2026-09-01. Every headline number in this document was **re-derived
from the artefacts on disk** for this write-up (checkpoints, `.pt` datasets,
prediction CSVs, training logs), not copied from earlier notes. Where an earlier
document disagrees with the re-derivation, the earlier document is corrected in
§12 and the re-derived value is used everywhere here.

A minority of numbers could not be re-derived, because the run that produced
them wrote no preserved artefact (a few audit counts, the cv30 zero-shot score)
or because an external input is no longer on this machine (`pdb_seqres.txt.gz`,
needed for the 6-mer leakage measurement of the *published* model). Those are
marked **quoted** at the point of use; everything unmarked was recomputed.

Environment for all re-derivations: `gems_retrain/.venv`, Python 3.12.13,
torch 2.7.0+cu128, torch-geometric 2.8.0.post1, RDKit 2026.03.5, numpy 2.5.2,
parasail; GPU NVIDIA RTX 5090 (sm_120).

---

## 0. One-paragraph summary

GEMS18d is a graph neural network published for small-molecule binding-affinity
prediction on PDBbind. It cannot be used off the shelf as a baseline on our
peptide set, because a quarter of its training complexes contain a protein chain
that is ≥90 % identical to one of our evaluation receptors. We therefore rebuilt
it end to end: we converted our 4,755 Boltz-2-predicted peptide-protein
complexes into GEMS interaction graphs (including a restrained-minimisation
repair of unphysical ligand bond geometry), re-pretrained the network from
random initialisation on a PDBbind CleanSplit training set de-leaked at 30 %
sequence identity against **all** of our receptors, and then fine-tuned it on our
peptide affinity data. The result is a model that reaches **r = 0.43** on our
718-complex test split against a molecular-weight control of 0.21. Fine-tuning
adds essentially nothing over the de-leaked pretrain itself (0.427), and a
battery of controls (frozen backbone, five pretrain folds, five seeds, a ported
Boltz-2 ranking loss, shrink-and-perturb, two independent 5-fold
cross-validations, and a size-decomposition analysis) localises the ceiling in
the **input representation**, not in optimisation or data volume. The model
tracks how large the ligand is and how many receptor residues line the pocket;
once both are controlled for, the correlation with affinity falls from 0.43 to
0.10.

---

## 1. Why the published model could not be used as-is

`GEMS18d_00AEPL_kikdic_d0200` ships as a 5-model ensemble trained on the PDBbind
**CleanSplit** training set (16,908 PDB codes). Scored on our test complexes it
looks strong:

| model | n | Pearson r | Spearman | RMSE (pAff) |
|---|---:|---:|---:|---:|
| shipped GEMS18d, 5-model ensemble | 726 | **0.5206** | 0.5064 | 1.383 |
| the same on the 718 rows of the v2 test split | 718 | **0.5207** | n/a | n/a |
| molecular weight alone, same 718 rows | 718 | 0.2052 | n/a | n/a |

*(re-derived from `gems_work/00AEPL_test_v2_dataset_predictions.csv`)*

That number is not a zero-shot number. Measuring every unique protein chain of
every CleanSplit training complex against all 1,094 receptor chains in our
train + val + test (exhaustive parasail Smith-Waterman, BLOSUM62, gap 11/1,
identity = matches / min(len); `data/deleak_report_v6.json`, 16,902 of 16,908
codes resolvable in wwPDB `pdb_seqres`):

| max identity of a CleanSplit-train code to **any** of our receptors | codes | share |
|---|---:|---:|
| ≥ 0.99 | 3,254 | 19.3 % |
| ≥ 0.95 | 4,051 | 24.0 % |
| ≥ 0.90 | 4,402 | 26.0 % |
| ≥ 0.80 | 4,811 | 28.5 % |
| ≥ 0.30 | 9,279 | 54.9 % |

From the other direction (measured 2026-08-28 on the pre-v2b 726-row test set by
6-mer containment against the same training set; **quoted, not re-derived here**;
`pdb_seqres.txt.gz` is no longer on this machine): **247 of 335 unique test
receptors, 359 / 726 rows or 49.4 %, have a chain ≥ 90 % contained in a GEMS
training protein, and 293 rows match a training chain at 100 % identity.** On
the exactly matched rows, the correlation between our experimental label and the
PDBbind entry's own `log_kd_ki` is 0.829, i.e. they are largely the same binding
systems. GEMS's training set is also 14.6 % peptide complexes (2,476 `N-mer`
ligands, lengths 2 to 20), our exact ligand class.

Consequence measured at the time: the single statistically significant
"GEMS beats a Boltz arm" result in the whole study sat entirely inside the
contaminated half (leaked subset: GEMS − boltz_lig = +0.217, 95 % CI
[+0.036, +0.377]; strict-clean subset: −0.025 and +0.036, both n.s.).

**Therefore:** GEMS had to be retrained on a training set from which everything
resembling our receptors had been removed. That is the work described below.

A second, structural reason for retraining: we needed a model whose *training
half* is our own peptide data, so that it is comparable to the Boltz-2 arms
(which are fine-tuned on the same 3,036 rows) and so that its predictions can
enter the score-combination stage on the same footing.

---

## 2. The input data and what GEMS expects

### 2.1 Our data

4,755 peptide-protein complexes with an experimental affinity label. Structures
are **Boltz-2 predictions**, not crystal structures: for each complex the bound
pose comes from the consolidated Boltz run
(`run_003_arch_verify/data/vanilla/consolidated/structures/pre_affinity_<id>.npz`)
and the ligand chemistry from the paired RDKit pickle
(`.../mols/<id>.pkl`). Labels are on the Boltz convention
`value = log10(IC50 in µM) = 6 − pAff`.

The v2 evaluation split (`data/cv/pool.csv`, `origin_split` column), re-derived:

| split | rows | unique receptor chains | effective receptors (exp-Shannon) | top-6 receptor share | assays | pAff mean ± sd | range |
|---|---:|---:|---:|---:|---:|---:|---|
| train | 3,036 | 286 | 45.5 | 45.8 % | 427 | 7.255 ± 1.463 | 2.47 to 11.29 |
| val | 1,001 | 473 | 254.8 | 14.2 % | 473 | 6.237 ± 1.577 | 2.70 to 11.00 |
| test | 718 | 335 | 143.5 | 30.2 % | 321 | 6.230 ± 1.581 | 2.62 to 10.57 |

Two properties of this split matter for everything that follows and are not
artefacts of our processing:

* **Train is a different task from val/test.** Train is dense congeneric-series
  SAR: 286 receptors but an effective diversity of 45.5, with the top 6
  receptors holding 46 % of the rows. Val and test are between-receptor ranking
  problems. Train also sits about **+1.0 pAff higher** than val/test (7.26 vs
  6.23); this offset holds within every MW sextile and every measurement type,
  so it is a property of the split, not of composition.
* Measurement types in test: Kd 354, IC50 267, Ki 91, EC50 6.

### 2.2 What a GEMS interaction graph is

Verified by reading `gems_src/dataprep/graph_construction.py` and by inspecting
the materialised graphs.

**Nodes.** Two kinds in one graph.

* *Ligand nodes*: one per heavy atom, 40 features: element one-hot over
  `[B, C, N, O, P, S, Se, metal, halogen]`, in-ring flag, hybridisation one-hot
  (8), formal charge, aromaticity, mass/100, total-H one-hot (5), degree one-hot
  (10), chirality tag one-hot (4). The last 20 slots (the amino-acid block) are
  zero.
* *Receptor nodes*: one per **residue whose any heavy atom is within 5 Å of any
  ligand heavy atom** (`max_len = 4`, `close = d <= max_len + 1`). The node is
  placed at that residue's **Cα coordinate** and carries **only a 20-dim
  amino-acid one-hot**; all 40 atom-feature slots are zero. Verified directly on
  a graph: `x[protein_rows, :40]` is identically zero.

So `x` has 60 columns. Only the interface is represented; the rest of the
receptor is discarded.

**Edges** (20 features each).

* Ligand-ligand covalent bonds: `[1,0,0]` type flag, bond length/10 repeated
  four times, bond-order one-hot (5), conjugation, in-ring, stereo one-hot (6).
* Ligand-atom ↔ receptor-residue: `[0,0,1]`, then the four distances
  atom→{Cα, N, C, Cβ}/10 (Cβ reconstructed geometrically from N, Cα, C, so
  glycine gets a virtual Cβ), then zeros.
* Self-loops on every node, `[0,1,0]`.
* **There are no receptor-receptor edges at all.** Verified on a graph:
  protein-protein edge count = 0. Residues never exchange messages with each
  other; the only path between two pocket residues runs through a ligand atom.

**Global feature `u`.** Initialised with a 384-dim **ChemBERTa-77M-MLM**
embedding of the ligand SMILES (mean-pooled last hidden state,
`DeepChem/ChemBERTa-77M-MLM`), then updated in each of the two message-passing
layers by `GlobalModel`, which concatenates `u` with `global_add_pool(x)`, a
**sum** over all node embeddings, and pushes it through a 2-layer MLP. The
regression head reads only `u`.

**The variant we used is `00AEPL`**, i.e. ChemBERTa ligand embeddings and
**no protein language-model embeddings**. GEMS also ships `B0AEPL`
(+ ankh_base) and `06AEPL` (+ ESM2-T6) variants, which attach a per-residue
protein-LM vector to each receptor node. We did not test those (see §11).
`--masternode False`; verified that `--masternode False` + ChemBERTa-only
reproduces the previous build bit-for-bit, and that the PDBbind reference
dataset likewise carries no masternode.

### 2.3 Architecture, exactly

`GEMS18d` (`gems_src/model/GEMS18.py`):

```
x  (60)  -> FeatureTransformMLP: Linear(60,256) ReLU Linear(256,64) Dropout
u  (384) <- ChemBERTa embedding
layer1 = MetaLayer(
    EdgeModel   : Linear(2*64+20, 64) ReLU Linear(64,64)
    NodeModel   : GATv2Conv(64 -> 4 heads x 16, edge_dim=64)  + ReLU
    GlobalModel : Linear(64+384, 384) ReLU Linear(384,384)  over [u, SUM(x)]
)
BatchNorm1d on x (64), edge_attr (64), u (384)
layer2 = same shapes, edge_dim=64
Dropout -> fc1: Linear(384,64) -> ReLU -> fc2: Linear(64,1)
```

Verified parameter count: **753,601 total**, of which **24,705** (3.28 %) are
`fc1` + `fc2`. No residual connections. Labels are scaled `y = pAff / 16` inside
the dataset class and multiplied back by 16 at inference.

---

## 3. The technical adaptation: making our data fit

Four steps, in order. All verification numbers below were re-derived for this
document unless marked otherwise.

### 3.1 npz → PDB + SDF (`run_003_arch_verify/tools/gnn/npz_to_pdbsdf.py`)

GEMS's dataprep expects one `<id>.pdb` (protein) and one `<id>.sdf` (ligand) per
complex. Our data lives in a Boltz structure npz plus an RDKit pickle.

The non-obvious part: **the RDKit pickle's conformer is not the bound pose.** It
is an idealised reference conformer centred on the origin: the ligand centroid
sits at ≈ [0,0,0] while the npz ligand centroid is 10 to 30 Å away, 2.1 to 2.7 Å from
the protein. Exporting the ligand straight from the pickle would have produced a
complex with zero protein contacts and silent noise as a label.

So the converter takes **chemistry** (elements, bonds, formal charges,
stereo perception) from the pickle and **overwrites the conformer coordinates**
with the npz pose. Atom order corresponds 1:1; verified over 60 random test
complexes with 0 element mismatches and a post-transplant mean bond length of
1.422 Å (a wrong ordering would give roughly random interatomic distances).

Protein file: chains with `mol_type == 0`, heavy atoms only, atoms flagged
absent skipped, standard 3-letter residue names, `TER` per chain. Ligand file:
the single non-protein chain, always one residue named `LIG1`. Complexes with
< 10 protein atoms or < 5 ligand atoms are rejected (GEMS itself skips ligands
below 5 heavy atoms).

Yield: **3,156 / 3,156 train, 1,003 / 1,003 val, 726 / 726 test, 0 failures**
(`data/finetune/convert.log`).

### 3.2 Ligand bond-geometry repair (`tools/fix_bond_geometry.py`)

**The problem.** Boltz does not enforce intra-chain bond constraints, so
disulfides and macrocycle amide ring-closures in our predicted poses never
close. Measured on the pre-repair graphs: **914 bonds across 760 of the 4,885
complexes** fall outside 0.9 to 2.2 Å, lengths running 0.19 to 7.13 Å, 62 % of them
ring closures. Re-derived on the old train file: **716 of 3,156 train molecules
(22.69 %) carry at least one such bond, maximum 7.13 Å**, against 6.2 % of test,
a 3.7× over-representation in exactly the half used for training.

**Why it had to be fixed for GEMS specifically.** The upstream Boltz pipeline
deliberately has no bond-length gate, and that was justified there: Boltz bins
every distance ≤ 2 Å into a single bin, so a 0.19 Å bond and a 1.5 Å bond are the
same input. **GEMS does not bin**: `graph_construction` writes the raw
`length / 10` into `edge_attr[3:7]` as a continuous feature. The pathology would
be fed straight into the network, and disproportionately into training.

**The repair.** Restrained MMFF94 minimisation: harmonic position restraints
hold every atom near its predicted coordinate while the force field repairs local
geometry. Six tiers are tried from least to most perturbing:
`(freeze_radius, maxDispl, forceConstant)` =
`(1, 0.5, 10) → (2, 0.5, 10) → (4, 0.5, 10) → (None, 0.15, 100) →
(None, 0.3, 50) → (None, 0.5, 10)`, where an integer freeze radius hard-freezes
every atom more than *r* bonds from a broken bond so distant stereocentres
physically cannot move. The first fully acceptable candidate wins. Acceptance
requires **all three**:

1. no bond outside 0.9 to 2.2 Å;
2. no protein clash (< 1.8 Å) that the original did not already have, since the
   protein is not in the force field, so every candidate is scored against the
   real protein coordinates;
3. **stereochemistry unchanged**, re-perceived from 3D with
   `AssignStereochemistryFrom3D` exactly as a downstream reader would, and
   compared tag by tag.

Condition (3) is not cosmetic: a first pass without it inverted **442 chiral
centres**, and for a peptide an inverted centre is a D↔L swap, i.e. a different
molecule.

Molecules with no acceptable tier are **excluded and listed**, never shipped:
**130 exclusions: 120 train, 2 val, 8 test** (`data/finetune_fixed/*/EXCLUDED.txt`).
Atom order, bonding and stereo are untouched; only coordinates move.

This is what turns 3,156 / 1,003 / 726 into the final **3,036 / 1,001 / 718**.

**Verified outcome** (re-derived from the shipped `.pt` files by reading
`edge_attr[:,3] * 10` on every covalent edge):

| dataset | complexes | covalent edge entries | out of 0.9 to 2.2 Å | complexes affected | longest bond |
|---|---:|---:|---:|---:|---:|
| v2 train (repaired) | 3,036 | 493,134 | **0** | **0 (0.00 %)** | 2.20 Å |
| v2 val (repaired) | 1,001 | 225,614 | **0** | **0 (0.00 %)** | 2.16 Å |
| v2 test (repaired) | 718 | 162,906 | **0** | **0 (0.00 %)** | 2.19 Å |
| old train (pre-repair) | 3,156 | 509,948 | 1,734 | 716 (22.69 %) | 7.13 Å |

### 3.3 Labels (`tools/make_labels.py`)

GEMS wants `log_kd_ki = pAff` (higher = tighter). Our manifests store the Boltz
convention `value = log10(IC50 / µM) = 6 − pAff`, so the label is inverted:

```
log_kd_ki = round(6.0 - manifest.affinity.value, 4)
```

Rounded to 4 dp because the source pAff is given at 3 to 4 dp; the unrounded
inversion produces e.g. 4.69037 for a source value of 4.6904. Verified against
the previously built label files: 0 mismatches. The dataset class then stores
`y = log_kd_ki / 16` and inference multiplies by 16.

The `6` is exact: µM is 1e-6 M, so the unit change shifts the base-10 logarithm
by exactly 6. Nothing is fitted. Independent proof that the conversion is right:
each of the four model pipelines (GEMS, two Boltz arms, PLM) built its own
dataset and carried its own copy of the experimental label; after conversion to
pAff they agree to **5.0e-5** on both halves (val n=617, test n=446), which is
the 4-dp rounding of the PLM files. A wrong conversion would disagree by whole
units.

### 3.4 Graph construction and dataset assembly (`tools/build_finetune_datasets.sh`)

Per split, run inside `gems_src`:

```
python -m dataprep.chemberta_features  --data_dir <dir>
python -m dataprep.graph_construction  --data_dir <dir> --replace False \
                                       --ligand_embeddings ChemBERTa_77M
python -m dataprep.construct_dataset   --data_dir <dir> \
        --save_path data/finetune_v2b/00AEPL_<split>_v2.pt \
        --ligand_embeddings ChemBERTa_77M --data_dict <dir>/labels.json \
        --masternode False
```

Re-derived properties of the three output files:

| file | n | `x` | `edge_attr` | `lig_emb` | y range | mean pAff | mean nodes | ligand | receptor | ligand share |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|
| `00AEPL_train_v2.pt` | 3,036 | 60 | 20 | (1, 384) | 0.1543 to 0.7058 | 7.255 | 109.8 | 78.1 | 31.7 | 71.1 % |
| `00AEPL_val_v2.pt` | 1,001 | 60 | 20 | (1, 384) | 0.1687 to 0.6875 | 6.237 | 138.3 | 110.3 | 27.9 | 79.8 % |
| `00AEPL_test_v2.pt` | 718 | 60 | 20 | (1, 384) | 0.1637 to 0.6605 | 6.230 | 140.0 | 110.5 | 29.5 | 78.9 % |

Dimensions are identical to the PDBbind pretraining file (`x` 60,
`edge_attr` 20, `lig_emb` 384), so all pretrained checkpoints load with
`strict=True`.

### 3.5 Independent verification of the conversion

Three adversarial audits were run before any fine-tuning (`FINDINGS.md`), all
passing:

* **Fidelity.** SDF coordinates equal npz coordinates to 5e-5 Å (the pose, not
  the pickle's origin-centred conformer; centroid gap 16 to 18 Å). Atom ordering
  1:1, 0 element mismatches over 4,885 files, mean bond length 1.420 Å.
  0 complexes with zero protein contacts. 0 parse / sanitisation / SMILES
  failures. 0 silent drops. The PDB files contain only the 20 standard residues,
  no HETATM, no residue-number collisions, and the ligand never leaks into the
  protein file.
* **Labels.** `log_kd_ki == 6 − manifest.value` and `y * 16 == log_kd_ki` for all
  4,885 graphs. Orientation proven independently (a pM-extreme complex maps to
  pAff 11.3; corr(MW, pAff) is positive in all splits). The `Dataset.py`
  `id[:-17]` fallback path never fired.
* **Compatibility.** Dims identical across pretrain / train / val / test; all
  five de-leaked checkpoints load `strict=True`.

---

## 4. The de-leaked PDBbind pretrain

### 4.1 Data source

GEMS ships precomputed interaction graphs on Zenodo
(10.5281/zenodo.15482796, 10.6 GB), so PDBbind itself is not needed, which
would otherwise mean registration plus ~100 GB of preprocessing. Note that the
precomputed `00AEPL_train_cleansplit.pt` holds **16,491 graphs**, not the 16,908
codes listed in `PDBbind_data_split_cleansplit.json`.

### 4.2 The de-leaking rule

`tools/build_deleaked_split_v6.py`. Exhaustive parasail Smith-Waterman
(BLOSUM62, gap open 11, extend 1) of **every** unique CleanSplit-train protein
chain against **every** one of our 1,094 receptor chains, roughly 11 M
alignments, no k-mer prefilter, so no sensitivity loss. Nucleic-acid chains are
skipped (BLOSUM62 does not apply). `identity = matches / min(len)`.

A PDBbind entry is excluded if **any chain × receptor pair** satisfies

```
(min(len) >= 50 and identity >= 0.30)     or     (identity >= 0.80 and alnlen >= 10)
```

Both clauses are tracked **independently across all pairs**.

Rationale for each constant:

* **0.30** is the random-protein floor for full-length pairs (a
  composition-shuffled null fires there 0.4 % of the time) so the cut is
  maximally conservative and is the literal reading of "≥ 70 % different".
* **min(len) ≥ 50.** Without a length guard, ~1,610 entries were dropped on
  chance alignments against short chains, a regime where the shuffled null fires
  9.8 % against 11.2 % for real data, i.e. no signal; 501 of those were killed by
  a co-crystallised *peptide ligand* chain rather than by any receptor. The guard
  started at 60 and was lowered to 50 after an audit found two survivors: a
  59-residue chromodomain (3fdt) at **0.763** identity to a val receptor and a
  58-residue SH3 (1bbz) at 0.483 to a test receptor, both carrying peptide
  ligands.
* **0.80 / 10 aligned columns** for the short near-identical clause, tightened
  from 0.90 / 25. Our own *ligands* are peptides and cannot be screened by
  sequence, so short near-exact hits are cheap to exclude; the tightening costs
  10 codes and catches a 53-residue / 0.815 match that 0.90/25 missed.

### 4.3 Superseded versions, and what each showed

Kept in `data/superseded/` with an explanation. **They are not suitable for
training.**

| version | rule | kept codes | assessment |
|---|---|---:|---|
| v1 | 6-mer containment ≥ 0.70 | 12,606 | **Broken.** Blind to point mutations: scattered substitutions destroy ~6 exact 6-mers each, so a 99-residue HIV-1 protease differing at 6 residues scored 0.691 and survived. 145 kept entries were ≥ 90 % truly identical, including 72 HIV-1 protease codes. |
| v2 | SW identity ≥ 0.30, no length guard | 7,620 | Not leaky, but over-excluded (see above), and scored 51 nucleic-acid chains with BLOSUM62. |
| v3 | identity ≥ 0.30 with guards, applied to the **argmax pair** | 9,362 | **Broken, and self-confirming.** The rule is "exclude if ANY pair qualifies"; v3 first collapsed to the highest-identity pair per chain and applied the guards only to that one. A high-identity hit against a *short* receptor (where both guards correctly decline to fire) masked a longer, lower-identity hit that should have excluded the entry. 168 of 9,134 graphs leaked at up to 0.893 identity, including 39 HSP90-α codes matching a full-length HSP90 in our **val** split. In addition, the script's own assertion filtered to codes whose *reported* best hit was long, i.e. exactly the non-leaking ones. |
| v4 | correct all-pairs rule, near clause 0.90 / 25 | 9,188 | Not leaky, superseded: the near clause let a 53-residue 81 %-identity match survive. |
| v5 | near clause tightened to 0.80 / 10 | 9,176 | Superseded by the MIN_LEN 60 → 50 change. |
| **v6** | **MIN_LEN 50, near 0.80 / 10** | **9,056** | **In use.** |

The transferable lessons: never collapse to a best-scoring pair before applying
guards; and never gate on the builder's own assertions, which recompute from the
same intermediate the exclusion list came from and are therefore theorems of it,
so a bug inside the alignment scan passes them silently.

### 4.4 What was built, and the audit that gates it

* `data/deleaked_split_v6.json`: **9,056 of 16,908** CleanSplit train codes
  kept (53.6 %); 7,846 excluded, 6 unresolvable in `pdb_seqres`.
* `data/00AEPL_train_cleansplit_DELEAKED.pt`: **8,841 graphs** (53.6 % of the
  16,491 available). Re-verified for this write-up: all 8,841 codes lie inside
  the v6 keep-list and **none** of them is one of the 120 codes that v5 kept and
  v6 dropped.
* Maximum identity among kept entries over all pairs with min(len) ≥ 50:
  **0.29964**.

The real gate is `tools/audit_training_file.py`, which re-derives everything
from the built `.pt` file with **no shared code** with the builder and therefore
*can* fail: 0 violations, 8,841 / 8,841 codes screened, max 0.2996. An
independent Biopython local alignment put the maximum at 0.3085.

Also checked: every previously leaking family (HSP90, Chk1, HIV-1 protease, HLA,
JNK3, streptavidin, LTA4H) is absent from our data or represented only by
excluded codes. **Ligand-side:** 0 of 6,498 PDBbind small-molecule InChIKeys
overlap our 2,648; on the peptide side 5 ligands are shared (angiotensin II,
Leu-enkephalin, histone H3 1-15, H3 1-7, DSGFSFGSK) hitting 43 rows: **all 43
in our TRAIN, 0 in val, 0 in test**. Caveat: only 232 of 697
PDBbind peptide ligands were testable, because modified and cyclic peptides
cannot be compared this way. That is not proof of absence.

Re-derived composition of the de-leaked pretraining set, for comparison with our
data (mean nodes per graph):

| | de-leaked PDBbind (n = 8,841) | our v2 test (n = 718) | shift |
|---|---:|---:|---|
| ligand atom nodes | 27.8 | 110.5 | **4.0×** |
| receptor residue nodes | 20.4 | 29.5 | 1.4× |
| ligand : receptor | 1.36 : 1 | 3.75 : 1 | |
| **ligand share of all nodes** | **57.7 %** | **78.9 %** | |
| label mean (pAff) | 6.05 ± 1.81 | 6.23 ± 1.58 | |

### 4.5 Training the pretrain

`./train_deleaked.sh <fold 0-4>`, five folds. Deliberate deviations from the
published recipe, all three intentional:

1. **the de-leaked dataset**, which is the purpose of the retrain;
2. **weights are reset**: `--pretrained` is never passed, so training starts
   from a fresh `torch.manual_seed(init_seed)` initialisation. `train.py` calls
   `load_state_dict` only inside `if pretrained:`. Verified three ways by
   `tools/verify_fresh_init.py`: (a) the launcher never passes `--pretrained`;
   (b) `load_state_dict` appears in `train.py` only under that guard; (c) the
   weights a real run started from reproduce a fresh seeded init and match none
   of the five shipped checkpoints. The live signal is the "Before Train"
   Pearson, which is **−0.256** on fold 0; a trained model would start near
   +0.6.
3. **`--init_seed <fold>`.** Upstream hardcodes `torch.manual_seed(0)` at module
   level, so every fold of its "5-fold ensemble" starts from **bit-identical
   weights** and `--random_seed` only controls the StratifiedKFold split. Our
   patched `train.py` exposes `--init_seed` and the launcher passes the fold
   index, so the ensemble has genuine weight diversity. Passing `--init_seed 0`
   everywhere reproduces upstream exactly.

Hyperparameters (upstream defaults except where noted): GEMS18d, dropout 0.2,
conv-dropout 0.0, SGD (momentum 0.9) lr 1e-3, weight decay 1e-3, batch 256,
RMSE loss, up to 2,000 epochs, early-stopping patience 100 on validation RMSE.
The internal StratifiedKFold (5 folds, stratified on the rounded label) splits
the 8,841 graphs into 7,072 to 7,073 train / 1,768 to 1,769 validation.

Re-derived outcome per fold:

| fold | "Before Train" val Pearson | best epoch | last epoch | best val Pearson (PDBbind) | best val RMSE | wall time |
|---|---:|---:|---:|---:|---:|---:|
| 0 | −0.262 | 376 | 491 | 0.686 | 1.295 | 3.1 min |
| 1 | −0.334 | 573 | 682 | 0.662 | 1.396 | 4.2 min |
| 2 | −0.162 | 562 | 678 | 0.691 | 1.313 | 4.2 min |
| 3 | +0.046 | 445 | 563 | 0.687 | 1.299 | 3.5 min |
| 4 | +0.304 | 382 | 525 | 0.694 | 1.323 | 3.3 min |

So the de-leaked pretrain reaches Pearson 0.66 to 0.69 on a random held-out slice
of its own (halved) PDBbind training pool, at RMSE ≈ 1.3 pK. That is the
reference point for "the pretrain is a working model".

Checkpoints: `runs/GEMS18d_00AEPL_deleaked_id30_f<fold>/..._best_stdict.pt`.
`models/` holds hash-verified copies: `pretrain_fold0..4.pt` are bit-identical
to the five run checkpoints, and `pretrain_copy_final_split.pt`,
`pretrain_copy_cv0..4.pt`, `pretrained_f2_ORIGINAL.pt` and `pf_frozen2.pt` are
all bit-identical copies of **fold 2** (sha256 `b006c77a37e34ece…`), which is
the checkpoint every single-pretrain arm warm-starts from.

---

## 5. Code changes to `gems_src/train.py`

`gems_src/` is a local copy of the GEMS repository so the shared checkout is
never touched. Every change is marked `PATCHED` in the source. Five changes:

| flag | what it does | why it was necessary |
|---|---|---|
| `--val_dataset_path` | when given, the internal StratifiedKFold is **bypassed**: `--dataset_path` is used whole for training and this file whole for validation | Upstream `train.py` (lines 253 to 277) loads only `--dataset_path`, runs its own StratifiedKFold and trains on `fold_to_train`. There is **no** way to supply a validation set. Fine-tuning without this patch would early-stop and select `best_stdict` on a random 632-row slice of *our training data* and never open the real validation file, and that slice is leaky: 2,658 of 3,156 train rows share a ligand with another train row, and the most common ligand appears 39 times. |
| `--init_seed` | seeds `torch.manual_seed` for weight initialisation and loader shuffling | upstream hardcodes 0 at module level; see §4.5 |
| `--freeze_backbone` | sets `requires_grad = False` on everything except `fc1`/`fc2` **before** the optimizer is constructed, and holds every other child module in `eval()` during training | needed for the capacity-vs-representation experiment. Constructing the optimizer only over trainable parameters matters because weight decay is otherwise still applied to frozen weights on any optimizer that does not skip `grad=None`. Holding the modules in `eval()` matters because the three BatchNorm layers would otherwise keep updating `running_mean` / `running_var`, so the "frozen" representation would drift anyway. |
| `--loss_func boltz` (+ `--assay_map`, `--pairwise_weight`, `--huber_delta`) | ports the Boltz-2 affinity loss | see §7.3 |
| `--save_every N` | additionally writes `{run}_ep{N:04d}_stdict.pt` every N epochs | lets a checkpoint be chosen after the fact rather than only at best-val-RMSE |

Two upstream behaviours we left alone but must be recorded:

* **Checkpoint selection is on validation RMSE**, not on validation Pearson
  (`if val_rmse < best_epoch: save`). This is upstream's choice and it is
  incoherent with a ranking loss (§7.3).
* `--start_epoch >= num_epochs` runs zero epochs and writes no checkpoint while
  exiting 0. Left at 0 everywhere.
* `train.py` imports `wandb` unconditionally, so it must be installed even with
  `--wandb False`.

---

## 6. Fine-tuning on the v2 split

### 6.1 The split, and its measured leakage

Independently re-verified for this write-up with parasail (all 335 test × 286
train and 335 test × 473 val receptor chains, `identity = matches / min(len)`):

| boundary | max identity | test rows with a ≥ 0.90 match | ≥ 0.70 | ≥ 0.30 | shared exact ligands |
|---|---:|---:|---:|---:|---:|
| test ↔ **train** | **0.8909** | 0 (0.0 %) | 33 (4.6 %) | 177 (24.7 %) | **0 rows** |
| test ↔ **val** | **1.0000** | **70 (9.7 %)** | 134 (18.7 %) | 466 (64.9 %) | **19 rows** (15 SMILES) |

Assay overlap: 1 assay shared train ↔ test; 0 shared val ↔ test.

**The train ↔ test boundary is clean. The test ↔ val boundary is not.**
Validation drives early stopping and checkpoint selection, so this inflates the
test number through model *selection*. This must be disclosed whenever the v2
test number is reported. It is a property of the split we inherited, and the
same caveat applies to every arm equally, so it does not affect the *comparison*
between arms.

### 6.2 Arms

Every arm uses the same hyperparameters (GEMS18d, dropout 0.2, conv-dropout
0.0, SGD (momentum 0.9) lr 1e-3, weight decay 1e-3, **batch 64**, early-stopping
patience 100 on validation RMSE, 600 epochs, 2,000 for from-scratch) and the
same three datasets. They differ only in the axis named:

| tag | arm | warm start | loss | trainable | varying axis |
|---|---|---|---|---|---|
| `v2s0..4` | full fine-tune, 5 seeds | pretrain fold 2 | RMSE | all 753,601 | `--init_seed` (batch order + dropout masks only, since `--pretrained` overwrites the init) |
| `v2pf0..4` | full fine-tune, 5 pretrain folds | pretrain folds 0 to 4 | RMSE | all | the pretrain |
| `v2fz0..4` | frozen backbone | pretrain folds 0 to 4 | RMSE | 24,705 (`fc1`+`fc2`) | the pretrain |
| `v2bz0..4` | full fine-tune, Boltz loss | pretrain folds 0 to 4 | boltz | all | the pretrain |
| `v2fzb0..4` | frozen backbone, Boltz loss | pretrain folds 0 to 4 | boltz | 24,705 | the pretrain |
| `v2scbz0..4` | from scratch, Boltz loss | none | boltz | all | `--init_seed` (real, no pretrain) |

Note on the seed arm: because `--pretrained` overwrites the seeded
initialisation, `--init_seed` there changes only mini-batch order and dropout
masks. Its spread is therefore a measure of optimisation noise, not of
independent runs.

### 6.3 Headline results, v2 test (n = 718)

All re-derived from the saved prediction CSVs in `data/cv/`.
*within-family* = correlation after centring both truth and prediction inside
each 30 %-identity receptor component (152 components in the test set);
*between-family* = correlation of the group means expanded back over rows (the
size-weighted convention, so it composes with within-family);
*within-assay* = the same centring by assay (322 clusters, rows with an empty
`assay_id` given their own cluster).

| arm | ckpts | mean r ± sd | **ensemble r** | Spearman | RMSE | within-family | between-family | within-assay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zero-shot de-leaked pretrain, no fine-tune | 5 | 0.3386 ± 0.0702 | **0.4272** | 0.4212 | 1.4543 | 0.1831 | 0.5714 | 0.0262 |
| full fine-tune, RMSE, 5 pretrain folds | 5 | 0.3525 ± 0.0451 | 0.4208 | 0.4161 | **1.4445** | 0.1328 | n/a | 0.0437 |
| full fine-tune, RMSE, 5 seeds (fold 2) | 5 | 0.3852 ± 0.0271 | 0.4132 | 0.4209 | 1.4664 | 0.1444 | n/a | 0.0368 |
| **↳ seed 4 alone, the arm used downstream** | 1 | n/a | **0.4309** | 0.4430 | 1.5000 | 0.1694 | n/a | 0.0534 |
| frozen backbone, RMSE | 1\* | 0.3789 | 0.3789 | 0.3579 | 1.5265 | 0.1388 | n/a | 0.0975 |
| full fine-tune, Boltz loss | 4\* | 0.3268 ± 0.0668 | 0.3956 | 0.3818 | 1.4541 | **0.1979** | n/a | 0.0541 |
| frozen backbone, Boltz loss | 3\* | 0.2766 ± 0.0701 | 0.3602 | 0.3528 | 1.4995 | 0.1858 | n/a | **0.1088** |
| from scratch, Boltz loss | 5 | n/a | −0.041 | −0.077 | 1.6911 | n/a | n/a | n/a |
| **molecular weight alone (control)** | n/a | 0.2052 | 0.2052 | 0.1818 | n/a | **0.2058** | n/a | 0.0622 |
| graph node count (control) | n/a | 0.3049 | 0.3049 | 0.2837 | n/a | 0.2468 | n/a | 0.0728 |

\* fewer than 5 checkpoints because validation RMSE never improved on the
missing folds, so nothing was ever saved. Those ensembles are not size-matched
to the others and their ensemble rows should be read with that in mind.

Assay-clustered bootstrap 95 % CIs on the ensembles (2,000 resamples of the 322
assay clusters): zero-shot [0.256, 0.548]; seed ensemble [0.260, 0.535];
pretrain-fold ensemble [0.278, 0.535]; frozen [0.209, 0.515]; Boltz-loss
[0.224, 0.529]; frozen + Boltz [0.168, 0.508].

**Reading of this table.**

1. **The best GEMS number on this data is the de-leaked pretrain itself, which
   has never seen a peptide from our set.** Fine-tuning on 3,036 peptide
   complexes changes nothing: the paired difference is +0.014 on single-model
   means and −0.006 on ensembles, and both bootstrap CIs span zero.
2. Every arm exceeds the MW control on pooled r, and every arm **falls below** it
   within receptor families (0.13 to 0.20 against 0.206) except the two
   Boltz-loss arms, which draw with it.
3. Within a single assay, the regime that matters for lead optimisation, the
   only arm that exceeds MW is the frozen backbone trained with the Boltz ranking
   loss (0.109 vs 0.062), and it does so by giving up pooled r (0.360).
4. Single-model spread is large: the five pretrain folds span 0.21 to 0.42.

### 6.4 Training diagnostics (re-derived from the logs)

* **Validation correlation is essentially flat from epoch 0.** All five seed
  runs start at val Pearson **0.300**, the zero-shot pretrain (fold 2)
  on our validation set, peak at 0.374 to 0.387 somewhere before epoch 60, and
  decay to between 0.229 and 0.280 by the last epoch. Meanwhile train Pearson
  climbs from 0.066 to between 0.82 and 0.83. The train/validation gap opens by epoch 4.
* **Best checkpoints are found very early**: epochs 51, 34, 28, 28, 31 for seeds
  0 to 4, out of 129 to 151 epochs actually run before patience triggered.
* **Fine-tuning regresses models to the mean.** Comparing each pretrain fold's
  zero-shot test r with the same fold fine-tuned: fold 0 (the worst pretrain,
  0.2105) gains **+0.163**; fold 3 (the best pretrain, 0.4217) loses **−0.144**.
  Standard deviation across folds collapses from 0.070 to 0.045. Fine-tuning
  overwrites the pretrain rather than adding to it.
* **The weights barely move, but the outputs are rearranged.** Re-derived
  against `models/pretrain_copy_final_split.pt` over the 753,601 learnable
  scalars: cosine similarity **0.9998 to 0.9999**, relative weight change
  ‖ΔW‖ / ‖W‖ = **1.9 to 3.1 %**. Yet the fine-tuned predictions correlate only
  **0.68 to 0.74** with the zero-shot predictions on the same test rows. A tiny
  displacement reshuffles the outputs without improving them.
* **Runtime**: 0.6 to 1.4 minutes per fine-tuning run on the RTX 5090
  (3,036 graphs, batch 64, ~130 epochs). The pretrain is 3 to 4 minutes per fold.

### 6.5 The frozen-backbone control

`--freeze_backbone True` cuts the trainable parameter count from **753,601 to
24,705** (only `fc1` and `fc2`, 3.28 %) and holds the three BatchNorm layers in
`eval()` so the representation cannot drift.

Re-derived from the logs: **in 4 of 5 pretrain folds validation RMSE never once
beat the starting value across 121 to 160 epochs**, so no checkpoint was ever
written. Only fold 0 improved, and fold 0 is the *worst* starting model
(zero-shot 0.2105). Its single checkpoint scores 0.3789 on test, essentially the
same as the full fine-tune's per-model mean.

Cutting capacity by 30× does not help. If the fine-tune were failing through
overfitting, a 24,705-parameter head on a fixed representation would have been
the fix. It is not. **The bottleneck is the representation, not the capacity.**

---

## 7. Alternative training schemes, all controlled

### 7.1 Warm start vs from scratch vs shrink-and-perturb (via cross-validation)

Measured inside the 90 %-threshold cross-validation (§8), because validation
could not rank arms on the v2 split (best-val arm won 0 of 5 folds; val-vs-heldout
r = +0.19).

| arm | pooled out-of-fold r | Spearman | RMSE | between-family | within-family |
|---|---:|---:|---:|---:|---:|
| **warm start from the de-leaked pretrain** | **0.4024** | 0.4088 | 1.5106 | 0.6057 | 0.1658 |
| trained from scratch (no pretrain) | 0.3854 | 0.3943 | 1.5057 | 0.5489 | 0.1748 |
| shrink-and-perturb init (λ = 0.5, σ = 2 % of per-tensor std) | 0.3082 | 0.3186 | 1.6185 | 0.4743 | 0.1204 |
| zero-shot de-leaked pretrain, no fine-tune | 0.2918 | n/a | n/a | n/a | n/a |
| molecular weight alone | 0.1426 | n/a | n/a | n/a | n/a |

Paired assay-clustered bootstrap (2,000 resamples):
warm − scratch **+0.017, 95 % CI [−0.031, +0.064]**, P(warm better) = 0.76;
shrink-perturb − warm **−0.093, CI [−0.155, −0.032]**, P = 0.00;
shrink-perturb − scratch **−0.077, CI [−0.154, −0.008]**, P = 0.02.

So: **the de-leaked PDBbind pretrain contributes nothing measurable at the 90 %
threshold.** At the 30 % threshold it does (0.136 → 0.211). The reading is that
when the held-out receptors are wholly unrelated to training, the PDBbind prior
is the only source of signal and it helps; at 90 % there is enough related
in-domain peptide data that the model learns the same thing from our data alone
and the prior is redundant. The warm start is never worse, so it is the arm we
kept.

### 7.2 Shrink-and-perturb, in detail

Ash & Adams, *On Warm-Starting Neural Network Training*, NeurIPS 2020
(arXiv:1910.08475): `θ ← λ·θ + p`, `p ~ N(0, σ²)`. Implemented in
`tools/shrink_perturb.py`, applied only to learnable parameters; BatchNorm
`running_mean` / `running_var` / `num_batches_tracked` are buffers, and
shrinking a variance estimate toward zero corrupts the normalisation rather than
regularising it.

The paper's **absolute** σ = 0.01 is unusable here: this network's weights have
pooled std 0.0399, about 25× smaller than the ResNet the paper used, so σ = 0.01
erases the learned function: zero-shot r **−0.185** with r(pred, node count)
**−0.99**, i.e. a pure graph-size readout. Anything ≥ 5 % of per-tensor std does
the same. σ had to be re-expressed **relative to each tensor's own std**; 2 % is
the largest perturbation under which the function survives (zero-shot r 0.322 vs
0.292 unperturbed). Checkpoint `models/sp_l050_r002.pt`, sha256 `657098f4d889728e…`.

It still loses, significantly, on every measure. **Why it fails here:** the
paper's premise is a warm-start *pathology*: a warm-started model generalises
worse than a randomly initialised one, and shrink-perturb recovers the gap. That
pathology is absent in our setting: warm start (0.402) is already ≥ scratch
(0.385). With no damage to repair, the method only pays its costs. There is also
a regression-specific cost the paper does not face: the head is linear, so
shrinking `fc1`/`fc2` scales predictions toward pK = 0 (zero-shot RMSE goes
1.64 → 4.14) and the fine-tune must spend capacity undoing that.

Not an epoch-budget artefact: every arm early-stopped far below its cap (last
epoch ≤ 255 against caps of 600 / 2,000 / 600). Shrink-perturb does take longer
to reach its best checkpoint (epochs 81 to 153 vs 6 to 45 for warm start), consistent
with starting from a damaged model, but it converges to a worse one.

### 7.3 The Boltz-2 affinity loss, ported into GEMS

Ported from `boltz/model/loss/affinity.py` into `train.py` as
`class BoltzAffinityLoss`:

```
L = 1.0 * Huber(pred, target) + 2.0 * Huber(pred_i - pred_j,  y_i - y_j)
```

The pairwise term runs over pairs **within the same assay**, capped at 50
randomly chosen pairs per assay per batch, δ = 0.5 pK. Boltz-2 weights it twice
the absolute term: relative ranking inside an assay is the primary objective,
absolute value secondary. The original's binary binder/decoy focal term is
omitted, since we have no decoys.

Scale detail that matters: GEMS stores `y = pK/16`, but δ = 0.5 is in pK units,
so both arguments are multiplied by 16 and the loss is computed in pK. Early
stopping is unaffected, because `train.py` computes validation RMSE separately
from the criterion, so it stays comparable across loss functions. Assay ids are
supplied through `--assay_map data/cv/assay_map.json` (4,755 ids over 1,212
assays).

**Result.** It is the only change in the whole study that improved *ranking*
metrics: within-assay r 0.026 → **0.109** (frozen backbone) and within-family
0.183 → **0.198** (full fine-tune), and the frozen + Boltz arm is the only one
that beats the MW control within an assay (0.109 vs 0.062). It trades pooled r
(0.427 → 0.360) for ordering, which is exactly the intended trade. It does not
lift the model past MW within a family, consistent with the representation
argument in §9.

**Known inconsistency:** the loss optimises ranking but upstream
early stopping still selects on validation RMSE. That mismatch is the likely
cause of the missing checkpoints in the Boltz-loss arms (1 of 5 and 2 of 5 folds
never saved). It was not changed, so the arms stay comparable to the RMSE arms.

### 7.4 From scratch + Boltz loss: recorded as non-convergence, not as a result

**4 of 5 seeds collapsed to a constant output.** Re-derived from
`data/cv/v2_test_scratch_boltz_ensemble.csv`: seeds 1 to 4 have prediction standard
deviation **exactly 0.000000** (constant values 6.79 to 6.87 pAff, i.e. roughly
the training mean); seed 0 has sd 0.0086 and r = −0.041. Validation Pearson is
`nan` in the logs for the collapsed seeds.

Cause: dead ReLU. The port scales the loss to pK units, so a randomly
initialised model, whose output starts near 0, faces a ~6.8 pK offset on the
absolute term from step one. It is fixable by initialising `fc2.bias` to the
training mean. We did not pursue it, because from-scratch has strictly less
information available than the pretrained arm and the pretrained arm already
plateaus. **This is a failed run, not a negative result about the loss**, and it
is recorded here so it is not mistaken for one.

---

## 8. Cross-validation

### 8.1 Why a cross-validation was needed, and why the balanced design is unsuitable

The v2 test number rests on one train/test boundary. To show it is not an
artefact of a favourable draw, both the training data and the held-out data have
to vary.

A balanced 5-fold partition of the merged 4,755-complex pool **is** reachable:
`tools/partition_cv_folds.py` produces 951 × 5 with no receptor split across
folds. It is still the wrong instrument, for an arithmetic reason. One
indivisible congeneric group holds **2,919 rows (61 % of the pool)**: a single
receptor family measured across many papers, welded together by peptides that
recur across its members. A balanced fold is 951 rows, so that group must span at
least four of the five folds, putting its rows on both sides of every boundary.
Measured, not assumed:

| held-out set | shares an exact ligand with its own training set | shares an assay |
|---|---:|---:|
| **v2 test set (what we report on)** | **2.6 %** | **0.3 %** |
| balanced 951 × 5, receptor-separated @ 0.90 | 45 to 64 % | 47 to 70 % |
| balanced 951 × 5, min-cut partition (8 restarts, ligand as cut cost) | 1.8 to 52.7 % | 3.2 to 51.4 % |
| **periphery 5-fold, core pinned (chosen)** | **0.0 %** | 0.8 to 2.7 % |

A balanced partition would have scored *higher* than the test set for reasons
that have nothing to do with the model, the opposite of the argument it is
meant to support. So the congeneric core is **pinned to training in every fold**,
and the folds are drawn from the periphery.

**The cost:** the core is never evaluated. It is a redundant
block that cannot be held out without leaking into itself. The v2 test set is
82 % periphery, so what the CV measures is what the reported test number
measures.

### 8.2 The two designs actually run

Both fix the training-set size at **exactly 3,036 rows**, the size of the v2
train split, so the CV numbers and the reported test number describe models
trained on equal amounts of data. About 38 % (thr 0.30) to 55 % (thr 0.90) of
the training set rotates between folds. Each fold carves a group-aware ~10 %
inner validation set out of its *training* folds, so the held-out fold never
touches training or model selection.

| design | grouping | core pinned | held-out per fold | pooled evaluated | pre-flight |
|---|---|---:|---:|---:|---|
| **cv30** (`folds_periphery5.json`) | receptor identity < 0.30, ligand-disjoint | 2,919 | 367 to 368 | **1,836** | 0 shared chains, max cross-fold identity **0.0000**, 0 exact-ligand overlap, assay overlap 0.8 to 2.7 % |
| **cv90** (`folds_periphery5_thr090.json`) | receptor identity < 0.90, ligand-disjoint | 2,286 | ~493 | **2,469** | 0 shared chains, max cross-fold identity 0.8958, 0 exact-ligand overlap |

The pre-flight gate shares no code with the fold builders.

Where the v2 test set sits relative to the two arms, as the fraction of held-out rows
with a related receptor in their **own** training set:

| held-out set | ≥ 90 % | ≥ 70 % | ≥ 30 % | exact ligand |
|---|---:|---:|---:|---:|
| cv30 (1,836) | 0 % | 0 % | 0 % | 0.0 % |
| **v2 test vs v2 train (718)** | **0 %** | **4.6 %** | **24.7 %** | **0.0 %** |
| cv90 (2,469) | 0 % | n/a | 55 % | 0.0 % |

The v2 test set sits **between** the two arms: cv30 and cv90 bracket it, and
cv90 is a permissive proxy, not a conservative one.

### 8.3 Results

Re-derived from the out-of-fold prediction CSVs, except the two zero-shot rows
and the per-fold lists, which are quoted from `CV_RESULTS_thr0*.md` (cv90
zero-shot 0.2918 *was* re-derived from `data/cv/zeroshot_thr090.csv`; the cv30
zero-shot number has no preserved prediction file and is quoted as recorded).

| arm | n | r | Spearman | RMSE | within-family | between-family |
|---|---:|---:|---:|---:|---:|---:|
| **cv90** warm start | 2,469 | **0.4024** | 0.4088 | 1.5106 | 0.1658 | 0.6057 |
| cv90 from scratch | 2,469 | 0.3854 | 0.3943 | 1.5057 | 0.1748 | 0.5489 |
| cv90 shrink-perturb | 2,469 | 0.3082 | 0.3186 | 1.6185 | 0.1204 | 0.4743 |
| cv90 zero-shot pretrain | 2,469 | 0.2918 | n/a | n/a | n/a | n/a |
| cv90 MW control | 2,469 | 0.1426 | n/a | n/a | n/a | n/a |
| **cv30** warm start | 1,836 | **0.2109** | 0.1907 | 1.5214 | 0.1090 | 0.2801 |
| cv30 from scratch | 1,836 | 0.1358 | 0.1110 | 1.6069 | 0.0670 | 0.1800 |
| cv30 zero-shot pretrain *(quoted, not re-derived)* | 1,836 | 0.256 | n/a | n/a | n/a | n/a |
| cv30 MW control | 1,836 | 0.2191 | n/a | n/a | n/a | n/a |

Per-fold cv90 warm start: 0.432, 0.515, 0.379, 0.406, 0.245.
Per-fold cv30 warm start: 0.230, 0.274, 0.189, −0.008, 0.291.

**The CV predicted the v2 test result** (cv90 at 0.402 against the v2 test's
0.385 to 0.431), so the reported test number is not a favourable-boundary
artefact.

### 8.4 What the 30 % / 90 % gap is not

Reporting 0.21 as "novel targets" and 0.40 as "familiar targets" would be
incorrect, and this was tested directly. Inside cv90, splitting the
held-out rows by their best identity to their own fold's training set:

| held-out subset | n | fine-tuned r | zero-shot r |
|---|---:|---:|---:|
| has a ≥ 30 % relative in training | 1,362 | 0.401 | 0.257 |
| **no** relative ≥ 30 % in training | 1,107 | 0.376 | 0.327 |
| best identity 0.30 to 0.50 | 941 | 0.437 | 0.280 |
| best identity 0.50 to 0.70 | 162 | 0.396 | 0.344 |
| best identity 0.70 to 0.90 | 259 | **0.117** | 0.037 |

Rows with a close relative in training do no better than rows with none, and the
**most familiar bucket is the worst**. The model is not memorising receptors.

The gap decomposes into two roughly equal halves instead:

1. **Training composition.** Scored on the identical 1,836 cv30 rows: the cv30
   model gets 0.211, the cv90 model gets 0.316. The 30 % rule forces 62 % of
   every training set into one fixed congeneric block (45 % at 90 %), starving it
   of diversity.
2. **Pool composition.** cv90 evaluates 633 extra rows whose mean pAff is 7.48
   against 6.05 for the rest; pooling two populations with different means lifts
   r from 0.316 to 0.402. Block-centred r is 0.286. The model is actually
   **worse** on those 633 rows (0.199).

### 8.5 Training diversity is not the bottleneck either

This addresses the possibility that the training data was simply too thin. At an
identical n = 3,036:

| training set | receptors | effective (exp-Shannon) | top-6 share | resulting r |
|---|---:|---:|---:|---|
| v2 train | 286 | 45.5 | 45.8 % | test 0.385 to 0.431 |
| cv90 fold *(quoted)* | ~750 | 170.1 | 27.6 % | pooled OOF 0.402 |
| cv30 fold *(quoted)* | ~745 | 160.0 | 29.9 % | pooled OOF 0.211 |

**3.7× the effective receptor diversity at the same row count moves nothing.**
It extends upward too: the de-leaked PDBbind pretrain (8,841 complexes) scores
0.427 zero-shot on the v2 test set, better than any fine-tuned arm.

Caveat when quoting this: the CV held-out sets are not the v2 test set (2,469
rows / 1,049 receptors vs 718 / 335), so the precise phrasing is "at fixed n,
quadrupling effective receptor diversity did not improve pooled r."

---

## 9. Why it plateaus: the mechanism

Two independent lines of evidence.

### 9.1 The predictions are a size readout

Re-derived on the v2 test set, splitting graph nodes into ligand atoms and
interface residues:

| arm | r(pred, truth) | r(pred, ligand nodes) | r(pred, receptor nodes) | partial r given ligand nodes | **partial r given ligand + receptor nodes** |
|---|---:|---:|---:|---:|---:|
| zero-shot ensemble | 0.4272 | 0.2738 | **0.7756** | 0.3924 | **0.1009** |
| full FT, pretrain-fold ensemble | 0.4208 | 0.2194 | **0.7952** | 0.3923 | **0.0818** |
| full FT, seed ensemble | 0.4132 | 0.2480 | **0.7182** | 0.3806 | **0.1141** |
| full FT, seed 4 | 0.4309 | 0.2933 | **0.7141** | 0.3942 | **0.1418** |
| frozen backbone, RMSE | 0.3789 | 0.0279 | **0.7779** | 0.3819 | **0.0384** |
| full FT, Boltz loss | 0.3956 | 0.2556 | **0.7322** | 0.3610 | **0.0756** |
| frozen + Boltz loss | 0.3602 | 0.0341 | **0.6722** | 0.3615 | **0.0787** |
| *the true affinity itself* | n/a | 0.2139 | 0.4788 | n/a | n/a |

Reference correlations among the covariates: r(MW, ligand nodes) = **0.9996**
(MW and ligand-atom count are the same variable), r(MW, total nodes) = 0.9729,
r(ligand nodes, receptor nodes) = 0.3516. Using MW + total node count as the
control pair instead gives the same collapse (0.4272 → 0.0745), because that
pair spans the same two-dimensional space.

**Statement of the finding, precisely.** Every arm's prediction correlates
0.67 to 0.80 with the number of receptor residues lining the pocket, far more than
it correlates with the affinity it is supposed to predict. Once both size
channels (ligand heavy-atom count and interface residue count) are partialled
out, the correlation with affinity falls from the 0.36 to 0.43 range down to
**0.04 to 0.14**.
This is true of the pretrain, of every fine-tuning scheme, and of both losses.

Two qualifications:

* Interface size is not a nuisance variable in the way MW is: a larger buried
  interface really does tend to bind more tightly, and the truth itself
  correlates 0.479 with receptor node count. So part of what the model reads is
  real physics. The point is that **almost nothing survives beyond it**.
* Removing the protein entirely from the graph is not a clean identity ablation,
  but it is informative: the *shipped* GEMS drops from r = 0.5206 to **0.1278**
  (RMSE 1.38 → 2.62) when protein nodes are deleted
  (`gems_work/00AEPL_test_v2_NOPROT_predictions.csv`). The receptor side is being
  used; it is just being used mostly for its size.

### 9.2 The architectural reason

Three facts about the representation, all verified directly in the code and on
the graphs:

1. **Receptor nodes carry only a 20-dim amino-acid one-hot.** All 40
   atom-feature slots are zero, and the whole residue is collapsed to a single Cα
   point. In the `00AEPL` variant we used there is no protein language-model
   embedding either. A receptor residue is therefore "there is a leucine roughly
   here", nothing more.
2. **There are no receptor-receptor edges.** Verified: protein-protein edge
   count is exactly 0. Two pocket residues can only communicate through a ligand
   atom, so the network cannot build any representation of the pocket's own
   geometry or chemistry.
3. **`GlobalModel` pools with `global_add_pool`, a sum.** The graph vector is
   therefore dominated by whichever side contributes more nodes. In PDBbind
   training that was near-balanced (ligand share **57.7 %**, ligand:receptor
   1.36:1). On our peptides the ligand share rises to **78.9 %** (3.75:1), so the
   receptor's contribution to the sum falls to about a fifth. Specificity lives
   in the receptor.

This explains every observation: predictions track node count as
strongly as they track affinity; within-family ranking is the worst metric
(the receptor is approximately fixed, so only the size readout remains, and MW
exceeds every arm there); and no training scheme helps, because the imbalance is
architectural rather than statistical.

The frozen-backbone result (§6.5) is the control that closes the argument: a
30× capacity cut does not help, so this is not overfitting. A different loss
cannot add information the graph never encoded.

### 9.3 An ablation not run

`global_mean_pool` instead of `global_add_pool` would demonstrate the size
dominance by ablation. It removes the size dominance but not the receptor's
representational weakness, so it is a diagnostic rather than a fix. The actual
fix would be the `B0AEPL` / `06AEPL` variants, which attach ankh_base or ESM2-T6
per-residue embeddings to receptor nodes; see §11.

---

## 10. What GEMS contributes downstream

GEMS enters the four-model score combination as **a single checkpoint, seed 4**,
selected as the best single seed on validation. (Final scoring never uses an
ensemble; multi-seed ensembles are reported here only as a diagnostic of
run-to-run spread.)

On the 675-row / 995-row intersection arena where all four models have
predictions:

| | val r | test r |
|---|---:|---:|
| GEMS zero-shot (pretrain fold 2, before any fine-tuning) | 0.2991 | 0.3741 |
| **GEMS fine-tuned (seed 4)** | **0.3846** | **0.4404** |
| Boltz-2 ligand-encoded, fine-tuned, epoch 40 | 0.4020 | 0.4425 |
| Boltz-2 residue-encoded, fine-tuned, epoch 13 | 0.3907 | 0.4354 |
| MW control | n/a | 0.2052 |

Selection ranking on validation across the five seeds (full 1,001-row val set):
seed 4 = 0.3824, seed 1 = 0.3759, seed 0 = 0.3664, seed 3 = 0.3561,
seed 2 = 0.3362. Seed 4's test r on the full 718-row test set is **0.4309**; on
the 675-row arena it is 0.4404.

GEMS is the encoding-diverse member of the ensemble (a 3D interaction graph
with a sum-pooled global vector, against two transformer arms and a protein
language model) and that diversity is what makes the plain de-biased average of
the four reach r = 0.573 on test, well above any single arm. The de-biased mean
is the combiner; the details of that stage belong to the combination write-up,
not here.

---

## 11. Limitations, and what was deliberately not tried

1. **`00AEPL` only.** We never tested the `B0AEPL` (ankh_base) or `06AEPL`
   (ESM2-T6) variants, which attach a per-residue protein language-model vector
   to every receptor node. Those are the variants that directly address the
   weakness identified in §9.2, and they ship with trained checkpoints. This is
   the most direct follow-up.
2. **`global_mean_pool` ablation not run** (§9.3).
3. **Poses are Boltz-2 predictions, not crystal structures.** Every graph is
   built on a predicted pose. GEMS was trained on crystallographic PDBbind poses.
   Pose error therefore contributes an unmeasured amount to the ceiling, and it
   is confounded with the representation argument. The bond-geometry repair
   (§3.2) removes the grossest artefact but not the underlying pose uncertainty.
4. **The v2 test ↔ val boundary leaks** (§6.1): max receptor identity 1.0000,
   9.7 % of test rows have a ≥ 90 % receptor match in val, 19 share an exact
   ligand. Validation drives early stopping, so this inflates the test number
   through selection. Disclose alongside every v2 test number.
5. **The congeneric core is never cross-validated** (§8.1). What the CV supports
   is "the reported test performance holds across the non-redundant portion of
   our dataset and is not an artefact of the particular boundary". It does not
   support generalisation to peptides beyond this pool: that needs an external
   set. The CV also trains at a 61:39 core:periphery mix against the v2 split's
   86:14, so it corroborates the *result*, not the exact *model*.
6. **Peptide ligand-side leakage against PDBbind could not be fully excluded**
   (§4.4): only 232 of 697 PDBbind peptide ligands were comparable, since
   modified and cyclic peptides have no comparable representation.
7. **From-scratch + Boltz loss did not converge** and is recorded as such
   (§7.4), not as evidence about the loss.
8. **The Boltz-loss arms early-stop on RMSE**, which is incoherent with a
   ranking objective (§7.3), and probably costs those arms their missing
   checkpoints.
9. `tools/build_cv_folds.py` treats rows with an empty `assay_id` as sharing one
   assay. This was left unfixed deliberately, because changing it would break
   byte-for-byte regeneration of the existing folds; the effect is conservative
   (it merges groups that should be separate, i.e. it can only make the folds
   stricter). The same bug **was** fixed in `tools/score_v2.py`, which is why the
   ensemble bootstrap CI is quoted over 322 clusters rather than 321.

---

## 12. Corrections to earlier documents

Found while re-deriving everything for this write-up. In each case the value
below is the one measured on the artefacts that actually exist on disk.

| document | claim | correction |
|---|---|---|
| `README.md` | "split `data/deleaked_split_v5.json`, 9,176 of 16,908 codes; dataset 8,956 of 16,491 graphs" | The shipped training file is the **v6** split: **9,056 codes**, **8,841 graphs**. Verified: all 8,841 codes are in the v6 keep-list and none is among the 120 codes v5 kept and v6 dropped. The v5 numbers are pre-`MIN_LEN 50`. |
| `README.md` | audit reported as "8,956 / 8,956 codes screened" | 8,841 / 8,841, max identity 0.2996. |
| earlier setup notes | "keeps 9,188 codes / 8,966 graphs" | Those are the **v4** numbers. Current: 9,056 / 8,841. |
| `GEMS_FINAL_RESULTS.md` | node composition "PDBbind 24 ligand / 20 receptor nodes, ligand share 55 %, ratio 1.23:1" | Measured on the actual de-leaked file: **27.8 / 20.4, share 57.7 %, ratio 1.36:1**. Our test set: 110.5 / 29.5, share 78.9 %, ratio 3.75:1 (the document said 107 / 26 / 79 %). The qualitative claim is unchanged and if anything understated. |
| `GEMS_FINAL_RESULTS.md` | "weights move only 7 % (cosine 0.998)" | Re-derived over all 753,601 learnable scalars: cosine **0.9998 to 0.9999**, ‖ΔW‖/‖W‖ = **1.9 to 3.1 %**. The prediction-rearrangement figure (0.68 to 0.74) is confirmed. |
| `GEMS_FINAL_RESULTS.md` | "val r starts 0.300, ends 0.276; train r climbs 0.066 → 0.802" | Start 0.300 confirmed. Final val Pearson is **0.229 to 0.280** across the five seeds and final train Pearson **0.820 to 0.828**. The claim holds; the exact endpoints depend on the seed. |
| `GEMS_FINAL_RESULTS.md` | within-assay figures (zero-shot 0.029, MW 0.066) | **0.0262** and **0.0622** after giving each empty `assay_id` its own cluster. Same conclusion. |
| `GEMS_FINAL_RESULTS.md` | "between-family" figures quoted without a definition (0.571 / 0.578) | Those use the **row-expanded (size-weighted)** convention. Correlating 152 unweighted group means instead gives 0.226 / 0.302. Both are defensible; they must not be mixed. This document uses row-expanded throughout and says so. |
| `GEMS_FINAL_RESULTS.md` headline table | the row labelled "full fine-tune (RMSE loss), 5, 0.353 ± 0.045, ensemble 0.4208" | That is the **pretrain-fold** arm (`v2pf`). The **seed** arm (`v2s`, five seeds off pretrain fold 2, the arm the downstream model comes from) is **0.3852 ± 0.0271, ensemble 0.4132, seed 4 = 0.4309**. Both are now listed separately. |
| `ENSEMBLE_RESULTS.md`, `ENSEMBLE_METHODS.md`, `COMBINATION_PLAN.md` | n/a | Stale (they still say "319 assays" and document combiners that were removed). Not used as a source here. |

Everything else in `CV_RESULTS_thr030.md`, `CV_RESULTS_thr090.md`, `FINDINGS.md`
and `runs_v2/V2_*.log` reproduced exactly.

---

## 13. Reproduction

### Environment

```
gems_retrain/.venv        isolated (include-system-site-packages = false)
                          bootstrapped from /home/nilsbeham/boltzina-env/bin/python
                          (python3 -m venv fails on this box: no python3.12-venv)
python 3.12.13 | torch 2.7.0+cu128 | torch-geometric 2.8.0.post1
rdkit 2026.03.5 | numpy 2.5.2 | scipy 1.18.1 | parasail
GPU: NVIDIA RTX 5090 (sm_120), cu128 is required
gems_src/                 local copy of the GEMS repo, patched (§5)
```

### Pipeline, in order

```bash
# 1. our complexes -> PDB + SDF  (run from run_003_arch_verify/)
tools/gnn/npz_to_pdbsdf.py <split_file> <out_dir>

# 2. repair unphysical ligand bond geometry -> data/finetune_fixed/{train,val,test}
./.venv/bin/python tools/fix_bond_geometry.py ...

# 3. labels + ChemBERTa + graphs + datasets -> data/finetune_v2b/*.pt
./tools/build_finetune_datasets.sh

# 4. de-leak PDBbind CleanSplit train
./.venv/bin/python tools/build_deleaked_split_v6.py --seqres <pdb_seqres.txt.gz>
./.venv/bin/python tools/filter_dataset.py            # -> 00AEPL_train_cleansplit_DELEAKED.pt
./.venv/bin/python tools/audit_training_file.py \
        data/00AEPL_train_cleansplit_DELEAKED.pt <pdb_seqres.txt.gz>   # independent gate

# 5. pretrain from random init, 5 folds  (~3-4 min each on the 5090)
./train_deleaked.sh 0   # ... 1 2 3 4
./.venv/bin/python tools/verify_fresh_init.py runs/GEMS18d_00AEPL_deleaked_id30_f0

# 6. fine-tune on the v2 split
./run_all_v2.sh              # 5 seeds,        full fine-tune, RMSE loss
./run_all_v2_pf.sh           # 5 pretrain folds, full fine-tune, RMSE loss
./run_all_v2_frozen.sh       # frozen backbone, RMSE loss
./run_all_v2_boltz.sh        # full fine-tune,  Boltz loss
./run_all_v2_frozen_boltz.sh # frozen backbone, Boltz loss
./run_all_v2_scratch_boltz.sh# from scratch,    Boltz loss

# 7. score
./.venv/bin/python tools/score_v2.py --prefix GEMS18d_v2s --split test

# 8. cross-validation
./run_all_cv.sh          # thr 0.30
./run_all_cv90.sh        # thr 0.90, warm start
./run_all_cv90_scratch.sh
./run_all_cv90_sp.sh     # shrink-perturb
./.venv/bin/python tools/cv_collect.py
```

### Key artefacts

```
data/00AEPL_train_cleansplit_DELEAKED.pt   8,841 de-leaked PDBbind graphs
data/deleaked_split_v6.json                9,056 kept codes
data/deleak_report_v6.json                 per-code identity report
data/finetune_v2b/00AEPL_{train,val,test}_v2.pt   3,036 / 1,001 / 718
data/finetune_fixed/*/EXCLUDED.txt         130 unrepairable molecules
data/cv/pool.csv                           4,755 rows with labels + metadata
data/cv/assay_map.json                     4,755 ids -> 1,212 assays
data/cv/folds_periphery5{,_thr090}.json    the two CV designs
data/cv/oof_predictions*.csv               all CV out-of-fold predictions
data/cv/v2_{val,test}_predictions.csv      fine-tuned seed predictions
data/cv/v2_{val,test}_zeroshot_ensemble.csv  pretrain predictions
runs/                                      5 pretrain folds + logs
runs_v2/                                   30 fine-tuning runs + logs + V2_*.log
runs_cv/                                   15 CV runs + logs
models/pretrain_fold{0..4}.pt              hash-verified pretrain copies
models/sp_l050_r002.pt                     shrink-perturb init (657098f4d889728e...)
```

Weights for the cv30 arm were deleted on 2026-08-30;
its predictions (`data/cv/oof_predictions*.csv`) and logs (`runs_cv/*.log`)
are preserved.

---

## 14. Framing

This is not a null result but a characterisation, with a control at every
step.

The work establishes that a graph neural network designed for small-molecule
binding affinity does **not** transfer to peptide binders, and identifies the
reason rather than asserting it: an input representation in which the receptor
contributes about a fifth of a sum-pooled graph vector and carries only residue
identity at a single Cα point, with no receptor-internal edges, so the pooled
embedding encodes *size* rather than *specificity*.

The claim is supported, not merely illustrated, because the alternatives were
eliminated one at a time:

* not contamination: the pretrain was rebuilt from a training set de-leaked at
  30 % identity against every one of our receptors, and audited by independent
  code;
* not overfitting: a 30× capacity cut (frozen backbone) does not help, and in
  4 of 5 folds never improves validation at all;
* not data volume or diversity: 3.7× the effective receptor diversity at fixed
  n moves nothing, and the 8,841-complex pretrain beats every fine-tuned arm;
* not the optimiser or the initialisation: warm start, from scratch and
  shrink-and-perturb were all run and bootstrapped against each other;
* not the objective: a ported Boltz-2 pairwise ranking loss improves ranking
  metrics exactly as intended, and still does not lift the model past molecular
  weight within a receptor family;
* not a single favourable boundary: two independent grouped cross-validations bracket the
  test split and predict its result.

What remains is measurable and specific: control for ligand size and interface
size and the correlation falls from 0.43 to 0.10.
