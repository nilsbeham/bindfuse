# Triple-check findings, 2026-08-28

Three independent adversarial audits of the converted fine-tuning data.
**Conversion is sound. Fine-tuning is blocked until the issues below are resolved.**

## Verified clean

- **Conversion fidelity.** SDF coords == npz coords to 5e-5 A (the pose, not the
  pkl's origin-centred conformer; centroid gap 16-18 A). Atom ordering 1:1,
  0 element mismatches over 4,885 files, mean bond 1.420 A. 0 complexes with
  zero protein contacts. 0 parse/sanitisation/SMILES failures. 0 silent drops.
  PDB: 20 standard residues only, no HETATM, no resseq collisions, ligand never
  leaks into the protein file.
- **Labels.** log_kd_ki == 6 - manifest.value and y*16 == log_kd_ki for all
  4,885. Orientation proven independently (pM extreme = pAff 11.3; corr(MW,pAff)
  positive in all splits). The Dataset.py `id[:-17]` fallback never fired.
- **Compatibility.** x=60, edge_attr=20, lig_emb=384 identical across pretrain /
  train / val / test. All 5 de-leaked checkpoints load strict=True.
- **Pretrain leakage.** 0 violations vs our train/val/test. Max identity
  0.2996 / 0.2985 / 0.2989 (parasail), 0.3085 under an independent Biopython
  local alignment. Every previously-leaking family (HSP90, Chk1, HIV-1 protease,
  HLA, JNK3, streptavidin, LTA4H) is absent from our data or represented only by
  excluded codes.
- **Ligand-side leakage.** Small molecules: 0 of 6,498 PDBbind ligand InChIKeys
  overlap our 2,648. Peptides: 5 shared (angiotensin II, Leu-enkephalin, H3 1-15,
  H3 1-7, DSGFSFGSK) hitting 43 rows: **all 43 in TRAIN, 0 in val, 0 in test**.
  Caveat: only 232 of 697 PDBbind peptide ligands were testable; modified/cyclic
  peptides could not be compared. Not proof of absence.

## Open issues

**1. train.py cannot use our val set.** Lines 253-277 load only --dataset_path,
run StratifiedKFold over it and take fold_to_train. There is no
--val_dataset_path. Fine-tuning on the train file would select best_stdict and
early-stop on a random 632-row slice of train, and never open
00AEPL_val_v2.pt. That slice is leaky: 2,658 of 3,156 train rows share a ligand
with another train row (top ligand appears 39x). train.py requires patching
before fine-tuning.

**2. Train is a different task from val/test.**

| | train | val | test |
|---|---|---|---|
| zero-shot r (de-leaked ensemble) | **-0.0008** | 0.381 | 0.457 |
| variance that is between-receptor | **28%** | 86% | 80% |
| ligand heavy atoms | 77.7 | 110.2 | 110.4 |
| MW | 1035 | 1469 | 1469 |
| label mean (pAff) | **7.24** | 6.24 | 6.24 |
| aromatic atom fraction | 0.228 | 0.112 | 0.111 |

Train is congeneric-series SAR (72% within-receptor); val/test are
between-receptor ranking. Top 6 receptors hold 46% of train rows, top 20 hold
74%, and 143 receptors contribute 1 row each: effective n is nearer 286 than
3,156. The +1.0 pK offset holds within every MW sextile and every measurement
type, so it is a real split property, not composition. SPLITS.md confirms train
was never balanced against the eval pool.

**3. Our val and test are not independent.** 48 of 335 test receptors have a
>=0.90 identity counterpart in val (max 1.0000); 8.7% of test rows at >=0.90,
17.2% at >=0.70. Once selection runs on val, that fraction of the test score is
self-selected. train->test is clean (0/726 rows at >=0.90).

**4. Physically impossible bonds, 3.7x over-represented in train.** 716 of 3,156
train molecules (22.7%) carry a bond outside 0.9-2.2 A, vs 6.2% of test; lengths
run 0.19-7.13 A. Mostly unclosed disulfides (391) and macrocycle amides (364),
the known Boltz intra-chain-bond failure. The upstream decision to skip a
bond-length gate was justified by Boltz binning all distances <=2 A into one
bin. **GEMS does not bin**: it writes raw length/10 into edge_attr[3:7] as a
continuous feature. That rationale does not transfer.

**5. Two residual pretrain leaks under the min_len>=60 guard.** A 59-aa
chromodomain (3fdt) at **0.763** identity to a val receptor, and a 58-aa SH3
(1bbz) at 0.483 to a test receptor. Both carry peptide ligands. Lowering the
guard to 50 closes both at a cost of 115 codes.

**6. Assays are not fully disjoint.** 8 assays shared train<->val (26 val rows),
1 shared train<->test (2 test rows). 2 test rows have assay_id = null.

## Smaller notes

- `verify_fresh_init.py` check C cannot audit a FINE-TUNE run:
  model_configuration.pt is written at train.py:367, before load_state_dict at
  :556. Only check A (grep the launcher) guards, and it inverts for fine-tuning.
- The 25 shipped `kikdic` checkpoints are still in gems_src/model/ with matching
  shapes, so `--pretrained gems_src/model/...kikdic...` would load silently.
- `--start_epoch >= num_epochs` runs zero epochs and writes no checkpoint,
  exit 0; it is left at 0.
- batch_size 256 on 3,156 rows = ~10-13 steps/epoch. Defaults (SGD 1e-3,
  dropout 0.2, wd 1e-3) were tuned for 16k graphs.
- Covariate shift: mean nodes pretrain [48.3, 27.9, 20.4] vs our
  [109-139, 78-110, 29-32]. Our ligands are 3-4x larger than PDBbind's.
- tools/build_deleaked_split_v5.py:32 still reads gems_work/GEMS/PDBbind_data
  (md5-identical to the local copy, but a live external dependency).
