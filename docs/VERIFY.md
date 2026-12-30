# What the check suite asserts

`reproduce/check_thesis.py` asserts **181 values** against the released files (16 of them
structural checks on the provenance snapshot and checkpoint selection rather than printed
numbers) and exits non-zero if any of them fails. It uses the standard library only: no
numpy, no scipy, no GPU, no network.

```bash
python reproduce/check_thesis.py
```

**The headline number is among them**: `reproduce/table_4_5.py` refits the combiner on
validation and recomputes r = +0.573 on the 675-row test set in under a second.

## Value by value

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

## Tolerances

Correlations are compared at a tolerance of 5e-4 or 6e-4; the fused MAE (printed to two
decimals) and Table A.10's caption-level rank agreement at 5e-3; Tables 4.1 and 4.2 and
every count exactly. One cell, Ankh2 peptide-only test *r*, is 0.3405 against a printed
+0.341, which is a rounding-convention difference rather than a mismatch.

## What tier 1 does not prove

Nothing in `reproduce/` loads a checkpoint or runs a forward pass. The checks prove that the
published statistics follow from the released predictions, ruling out arithmetic error,
wrong filters, mis-stated *n* and selection on test. They do not prove that a given
checkpoint emits a given prediction file. That is tier 2, and
[`RESCORE.md`](RESCORE.md) records what happened when it was run for all four arms.

## The other half of this page

[`COVERAGE.md`](COVERAGE.md) lists which thesis objects are **not** asserted, and why each
one cannot be. The interface-residue count those appendix tables partial out was not
retained, so it is reconstructed from the predicted evaluation structures and checked
against a stated tolerance rather than asserted exactly; three further tables need per-fold
GEMS predictions that no longer exist. Both groups are listed there by name.

## The other checks

Two further scripts run outside `check_thesis.py`'s value count but inside the same suite:

| script | what it holds to |
|---|---|
| `reproduce/check_manifest.py` | every git-tracked file matches its sha256 in `MANIFEST.tsv`, and nothing in the tree is unlisted |
| `tools/build_dataset_table.py` | `data/splits/dataset.csv` is exactly what its builder produces; CI rebuilds it and diffs |

`tools/update_manifest.py` is what regenerates `MANIFEST.tsv` after a file changes. It reads
`git ls-files`, so stage first, regenerate, then stage `MANIFEST.tsv` again.
