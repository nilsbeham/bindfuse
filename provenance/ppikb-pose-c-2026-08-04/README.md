# Source code for the PPIKB Pose C run

The complete local-module import closure for `ppikb_boltzina_pipeline.py`, computed by
AST walk over module-level *and* function-level imports. 13 modules, 680 KB.

## Provenance

Every module here has an mtime **earlier than the run start** (2026-08-04 17:34),
verified: nothing was edited after the run began. This is the code that produced
`ppikb_affinity_predictions.csv`.

The project is not a git repository, so there is no commit hash to pin against;
mtime ordering is the strongest available guarantee.

## Dependency tree

```
ppikb_boltzina_pipeline.py          entry point
├── affinity_experimental_driver.py  cleaning, mol assembly, injection, CIF, scoring
│   ├── pose_inputs.py               self-contained manifest (removes Pose A precondition)
│   ├── Boltz2_predictor.py          boltz_to_delta_g = -(6 - y) * 1.364
│   │   ├── calculate_rmsd.py
│   │   └── msa_cache.py
│   ├── calculate_rmsd.py            get_ca_residues / find_ca_indices
│   ├── smiles_gen.py                residue tokens, ring bonds, NCAA injection
│   │   ├── detect_cyclization.py
│   │   ├── extend_p2smi.py
│   │   └── peptide_caps.py
│   ├── detect_cyclization.py ──┐
│   ├── peptide_caps.py ────────┤ all → peptide_chain_select.py
│   ├── peptide_completion.py ──┘
│   ├── peptide_chain_select.py
│   └── msa_align.py                 the one MSA policy
│       └── msa_cache.py             (msa_align ↔ msa_cache is a deliberate cycle,
│                                     resolved by a function-level import)
└── (same set, imported directly)
```

The six modules originally specified (`ppikb_boltzina_pipeline`,
`affinity_experimental_driver`, `pose_inputs`, `smiles_gen`, `detect_cyclization`,
`msa_align`) do **not** import-close on their own. Seven more were required:

| Added module | Pulled in by |
|---|---|
| `peptide_chain_select.py` | pipeline, driver, detect_cyclization, peptide_caps, peptide_completion |
| `peptide_completion.py` | pipeline, driver (function-level) |
| `peptide_caps.py` | pipeline, driver, smiles_gen |
| `Boltz2_predictor.py` | pipeline, driver (`boltz_to_delta_g`) |
| `calculate_rmsd.py` | driver, Boltz2_predictor |
| `extend_p2smi.py` | smiles_gen (NCAA injection) |
| `msa_cache.py` | msa_align, Boltz2_predictor |

Without these the entry point raises `ImportError` before doing any work.

## Not included, but required to re-run

This subfolder is the *project* code only. A working re-run additionally needs:

- **The boltzina environment**: `/home/nilsbeham/boltzina-env` (Python 3.12), providing
  `boltz`, `boltzina`, PyTorch Lightning 2.5.0, and the Boltz-2 checkpoint. Not vendored;
  it is a multi-GB virtualenv.
- **Third-party packages**: `p2smi` (imported as `p2smi.utilities.smilesgen` by
  `smiles_gen`), `gemmi`, `openpyxl`, `rdkit`, `numpy`, `biopython`, `requests`.
- **The input workbook**: `Affinity_Dataset_branch_.xlsx`, sheet `ppi_research`
  (838 KB, in the project root). Flagged but not included; it is an input, not a result.
- **Runtime caches**: `ncaa_cache.json`, `msa_cache/`, `cif_cache/` in the project root.
  Not required for correctness (all are re-derivable: NCAAs re-fetched from RCSB,
  alignments recomputed, mmCIFs re-downloaded) but their absence means a cold re-run
  hits the network for all 1,692 entries and will take substantially longer.
- **A GPU note**: the run used an RTX 5090 (sm_120), whose triton kernels are
  unsupported, hence `--no-kernels`. On supported hardware that flag can be dropped,
  but doing so changes the numeric path and results may not reproduce bit-for-bit.

## Invocation

```
python ppikb_boltzina_pipeline.py --no-kernels --out-dir <run-dir> ...
```

Only the first two flags survive in the log; a PyTorch Lightning SLURM warning
truncates the command line at `--out-dir /h ...`. The remaining flags are not
recoverable from the artifacts in this package.
