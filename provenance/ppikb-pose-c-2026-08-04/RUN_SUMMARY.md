# PPIKB Pose C run summary

**Packaged:** 2026-08-05
**Run completed:** 2026-08-04 21:08 (log timestamp `20260804_1734`)

## What this run was

Pose C track, PPIKB variant: score the **experimental deposited pose**, no structure
prediction. Deposited receptor + peptide coordinates are injected as the peptide mol's
conformer and fed straight into the Boltz-2 affinity head via boltzina's
`predict_affinity(skip_run_structure=True, use_kernels=False)`.

| | |
|---|---|
| Pipeline | `ppikb_boltzina_pipeline.py` |
| Invocation | `python ppikb_boltzina_pipeline.py --no-kernels --out-dir …` (truncated in log by a PyTorch Lightning warning; only the first two flags are recoverable) |
| Input | `Affinity_Dataset_branch_.xlsx`, sheet `ppi_research` |
| Input scope | 1,692 unique PDB IDs over 3,180 workbook rows |
| Output CSV | `ppikb_affinity_predictions.csv`: 1,692 data rows + header |
| GPU | NVIDIA RTX 5090 (sm_120 → `--no-kernels`), bfloat16 AMP |

One row per unique PDB ID. Every input entry is represented: failures are retained
as rows with a status code rather than dropped.

## Status breakdown (all 1,692 rows)

| Status | Count | % |
|---|---:|---:|
| OK | 577 | 34.1% |
| TOO_MUCH_MISSING | 402 | 23.8% |
| NO_PEPTIDE_MATCH | 191 | 11.3% |
| COMPLETION_FAILED | 157 | 9.3% |
| CHAIN_SOURCE_CONFLICT | 81 | 4.8% |
| CYCLIC_COMPLETION_DEFERRED | 49 | 2.9% |
| AMBIGUOUS_ROW | 44 | 2.6% |
| ERROR | 44 | 2.6% |
| REFERENCE_UNINFORMATIVE | 34 | 2.0% |
| UNIDENTIFIED_RESIDUE | 31 | 1.8% |
| NO_SMILES | 25 | 1.5% |
| RECEPTOR_CLASH | 25 | 1.5% |
| FAILED_CHEMISTRY | 9 | 0.5% |
| NO_RECEPTOR | 8 | 0.5% |
| LOW_CONFIDENCE_MATCH | 8 | 0.5% |
| NO_STRUCT | 3 | 0.2% |
| INCOMPLETE_CAP | 2 | 0.1% |
| NO_RECEPTOR_CONTACT | 1 | 0.1% |
| CAP_ANCHOR_GENERATED | 1 | 0.1% |
| **Total** | **1,692** | **100%** |

Counts were recomputed independently from the CSV and agree exactly with the
`=== Summary ===` block the pipeline wrote at the end of the log.

## Final usable count

**577 entries (34.1% of 1,692).**

These are the `status == OK` rows. All 577 have a real `ensemble_dg`, all 577 have an
`experimental_dg` to compare against, and all 577 are distinct PDB IDs.

- `ensemble_dg` range: −11.51 to −4.33 kcal/mol (mean −8.89)
- Linear 525 / Cyclic 52
- Build method: assembled 423, from_structure 99, completed 55
- MSA source: real 428, mixed 63, fallback 86 (fallback = single-sequence, no
  alignment found; Boltz-2 warns predictions are suboptimal without an MSA)
- 104 of the 577 are flagged `duplicate_measurement` (the workbook held more than one
  affinity measurement for that PDB ID; one row was selected per ID)

### Caveat on the ΔG column: ΔG presence is not a usable filter

663 rows carry a non-empty `ensemble_dg`, but only 577 are `OK`. The extra 86 are:

| Status | Count |
|---|---:|
| AMBIGUOUS_ROW | 44 |
| REFERENCE_UNINFORMATIVE | 34 |
| LOW_CONFIDENCE_MATCH | 8 |

These scored successfully but their **experimental** side is unreliable: the workbook
row could not be resolved unambiguously, the reference was uninformative, or the
peptide-to-row match was low confidence. The prediction is fine; the label is not.
Filtering on `status == 'OK'` rather than on ΔG presence excludes these 86 rows
with questionable experimental anchors.

## Finding: coordinate injection is unreliable at scale

**1,115 of 1,692 entries (65.9%) produced no usable number.** The dominant failure
modes are all consequences of requiring the deposited coordinates to be complete and
chemically self-consistent:

- **TOO_MUCH_MISSING, 402 (23.8%)** is the single largest bucket. Crystal structures
  routinely omit disordered residues; the pipeline rejects an entry above a
  3-residue threshold because completion would be inventing the pose it is meant to
  measure.
- **COMPLETION_FAILED, 157 (9.3%)**: "no conformer satisfies the deposited atom
  positions", geometry that RDKit cannot reconcile with a valid conformer.
- **NO_PEPTIDE_MATCH, 191 (11.3%)** and **CHAIN_SOURCE_CONFLICT, 81 (4.8%)**:
  the deposited asymmetric unit could not be mapped onto the workbook's peptide.
- **CYCLIC_COMPLETION_DEFERRED, 49 (2.9%)**: macrocycle completion is deliberately
  not attempted. Cyclics survive at 52/151 (34.4%), close to the overall rate, so
  cyclisation is not the main driver.
- **RECEPTOR_CLASH, 25 (1.5%)**: completion placed generated atoms inside the
  receptor (closest contact 0.56 Å). Such poses are physically impossible and
  would have been scored had the check not been present.

Together **TOO_MUCH_MISSING + COMPLETION_FAILED + CYCLIC_COMPLETION_DEFERRED +
RECEPTOR_CLASH = 633 entries (37.4%)** fail specifically at the coordinate-injection
step, i.e. the peptide was identified correctly and the structure was present, but the
deposited coordinates could not be turned into a scorable conformer.

The remaining ~28% fail earlier (no match, no structure, no SMILES, ambiguous
workbook rows), which are dataset/curation problems rather than injection problems.

**Implication:** on a 1,692-entry benchmark, injecting experimental coordinates yields
a ~1/3 usable rate, and the loss is structural (incomplete deposits), not fixable by
retrying. A benchmark that needs coverage across the full PPIKB set cannot rely on
deposited-pose scoring alone.

## Files in this package

| File | Description |
|---|---|
| `ppikb_affinity_predictions.csv` | Primary deliverable. All 1,692 rows, 30 columns, OK + excluded/failed with status codes. |
| `RUN_SUMMARY.md` | This file. |
| `ppikb_boltzina_run_20260804_1734.log` | Full run log (1.7 MB): per-entry trace, MSA fallback notices, GPU/env details, pipeline's own summary block and failed-ID list. |
| `code/` | The 13-module import closure for the pipeline, plus `code/README.md` documenting the dependency tree, provenance, and what else a re-run needs. |

Deliberately excluded: `.npz`/embedding intermediates and the
`boltz_outputs/` and `cif/` working directories (both under
`/home/nilsbeham/boltz2_project/ppikb_boltzina_run/`, still intact if needed).

### CSV columns

`pdb_id`, `peptide_length`, `linear_cyclic`, `experimental_affinity_raw`,
`experimental_dg`, `ensemble_dg`, `ensemble_confidence`, `model1_dg`,
`model1_confidence`, `model2_dg`, `model2_confidence`, `status`, `build_method`,
`peptide_chain`, `peptide_sequence`, `chain_identity`, `chain_coverage`,
`sheet_row_id`, `sheet_row_used`, `n_sheet_rows`, `duplicate_measurement`,
`match_reason`, `residues_generated`, `generated_fraction`, `receptor_contact_a`,
`generated_receptor_a`, `covalent_link`, `msa_source`, `msa_detail`,
`receptor_identity`

For non-OK rows the ΔG/confidence columns are empty and `match_reason` carries the
human-readable explanation for the status.
