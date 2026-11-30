# Provenance snapshots

`src/bindfuse/` holds the **current** version of each module. This directory holds the
**exact code that produced a published result**, frozen at the time of the run.

They are not always the same file, and where they differ the difference is recorded rather
than resolved. Silently shipping only the current tree would mean a reader who reruns the
pipeline gets numbers that do not match the thesis, with nothing to explain why.

## `ppikb-pose-c-2026-08-04/`

The PPIKB Pose C run that produces **Figure 4.2, Figure 4.3 and Table A.2**.

- `ppikb_boltzina_run_20260804_1734.log`: the run log (1.75 MB)
- `RUN_SUMMARY.md`: what was run, and how
- `README.md`: the bundle's own provenance note, written at the time
- 13 `.py` modules: the complete AST-computed import closure of the run

The published predictions are `data/predictions/ppikb_posec_2026-08-04.csv`
(sha256 `58b84cf4…`, 1,692 rows, 577 with `status == OK`); the full hash is in
`MANIFEST.tsv`, which `reproduce/check_manifest.py` verifies.
`reproduce/table_a2.py` asserts all 22 of Table A.2's values from it.

### Seven modules differ from `src/`

The run finished 2026-08-04 21:08. Seven of its thirteen modules were edited afterwards, so
`src/bindfuse/` carries later versions:

| module | this snapshot | `src/bindfuse/` |
|---|---|---|
| `Boltz2_predictor.py` | `9ec807e5…` | `7ac031ff…` |
| `affinity_experimental_driver.py` | `d6e2bd31…` | `b672d51a…` |
| `peptide_completion.py` | `b8919c6a…` | `b87aacd8…` |
| `ppikb_boltzina_pipeline.py` | `40898e57…` | `8f73f5cb…` |
| `smiles_gen.py` | `8366f2f2…` | `9134f3f5…` |
| `pose_inputs.py` | `d4bd7df2…` | `b7ca2231…` |
| `calculate_rmsd.py` | `3a483648…` | `5c1aca44…` (edited for release) |

`calculate_rmsd.py` is the one deliberate divergence. Upstream of this repository it
defaulted its results directory to a hardcoded `~/Desktop/…` path on one machine and called
`os.makedirs` at **import** time, so merely importing the module created a folder on the
user's Desktop. `src/bindfuse/poses/rmsd.py` reads `BINDFUSE_RESULTS_DIR` (or `--results-dir`)
instead and creates nothing at import. The computation is untouched; the snapshot preserves
exactly what ran.

The other six (`detect_cyclization`, `extend_p2smi`, `msa_align`,
`msa_cache`, `peptide_caps`, `peptide_chain_select`) are byte-identical to `src/`.

`pose_inputs.py` at `d4bd7df2…` (10,863 B) exists **only** in this snapshot. There is no
`.bak` of it anywhere else.

**To reproduce Figure 4.2 / 4.3 / Table A.2 exactly, run this snapshot, not `src/`.**
`reproduce/check_provenance.py` verifies the snapshot is intact, that the seven-way
divergence is still exactly as recorded above, and that each `src/` hash in the table
is still the one printed.

### Why the project has no commit hashes

The working tree was never a git repository. The bundle's own README states the rule it
used instead: every module in it has an mtime earlier than the run start (2026-08-04 17:34),
verified, so nothing was edited mid-run. mtime ordering was the strongest guarantee
available at the time. This repository is where that stops being true; from here on,
commits do the job.

## `fusion-2026-08-31/`

The original score-fusion code (§3.11, Appendix A.1.3): `peptide_ensemble.py` (unit
conversions, data loading, combiners, metrics) and `mlp_combiner.py`, with the notes
written alongside them: `ENSEMBLE_METHODS.md`, `ENSEMBLE_RESULTS.md`,
`THESIS_DISCLOSURES.md`. Absolute run paths are left as they were. `fusion/` carries
byte-identical copies of the two scripts.

`reproduce/table_4_5.py` does not run this code. It imports `src/bindfuse/fusion.py`, a
standard-library reimplementation of the de-biased mean written for this release; the
snapshot is here so the reimplementation can be read against what ran.
