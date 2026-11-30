# Table 4.2: how it is computed, and the two distance columns

`reproduce/table_4_2.py` regenerates Table 4.2 in full: all seven strata, all 35 Spearman
values, every significance mark. It needs three files, 745 KB total, and no network.

```
data/confidence/joined_data.csv           1,524 rows   the five metrics + experimental_dg
data/confidence/joined_data_reduced.csv   1,119 rows   after the chain-identity audit
data/confidence/pocket_check_v2.csv       1,119 rows   placement status + two distances
```

The structures behind these metrics come from the Stage 1 (Pose B) run,
`ppikb_stage1_run`, which is the run Section 4.4 describes.

Join `joined_data*.PDB` to `pocket_check_v2.pdb_id`, then:

| stratum | predicate | n |
|---|---|---:|
| Pre-cleaning | all of `joined_data.csv` | 1,524 |
| After identity audit | all of `joined_data_reduced.csv` | 1,119 |
| Evaluable for placement | `status == 'OK'` | 595 |
| Pocket-verified < 5 Å | `status == 'OK'` and `centroid_distance_paired_A < 5` | 466 |
| < 2.5 Å | … `< 2.5` | 425 |
| < 1.5 Å | … `< 1.5` | 343 |
| < 0.5 Å | … `< 0.5` | 115 |

`status` over the 1,119: `OK` 595, `NO_VALID_FRAME` 323, `NO_MATCHING_RECEPTOR` 162,
`NO_CANDIDATE_CHAINS` 37, `ERROR` 2. Exactly the 595 `OK` rows carry a numeric
`centroid_distance_paired_A`, which is why the sweep base is 595.

## The two distance columns

`pocket_check_v2.csv` computes **two** centroid distances:

- `centroid_distance_A`: raw, in the receptor frame.
- `centroid_distance_paired_A`: over **paired Cα atoms** (`pep_paired_ca` sits beside it).

**Table 4.2 uses the paired column.** Both are defensible measurements; only one is in the
table.

This matters because a separate downstream stage in the original working tree filtered on
the *raw* column at 5 Å and then stratified by cyclicity and receptor-match quality,
producing 427 / 394 / 367 / 336. Those files still exist. If you find a
`pocket_verified_entries.csv` with 427 rows and a maximum distance of 4.885 Å, you are
looking at the raw-column stratification, not at Table 4.2's.

Both are shipped. The raw-column files live under `data/confidence/superseded/` and are
labelled there, so the 427 and the 466 cannot be mistaken for each other.

## Provenance

Strata 4 to 7 require `pocket_check/pocket_check_v2.csv`, which sits outside the
`analysis/` directory. They cannot be reconstructed from the raw column or from partial
data: attempts to do so yield a different four-tuple.
