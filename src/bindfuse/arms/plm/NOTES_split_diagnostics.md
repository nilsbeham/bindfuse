# v2 split diagnostics: measured from labels only, no model involved

`comparable pairs` = ordered pairs inside one assay whose labels differ, i.e. the
number of comparisons the within-assay ranking metric is actually computed over.

| split | rows | assays | multi-row assays | rows in them | pairs | median within-assay range |
|---|---:|---:|---:|---:|---:|---:|
| v2 train (all) | 1742 | 578 | 274 | 1438 | 24463 | 0.72 |
| v2 train_core  | 1441 | 459 | 209 | 1191 | 23598 | 0.80 |
| **v2 train_dev**   | **301** | 165 | 64 | 200 | **308** | **0.30** |
| v2 val         | 617 | 382 | 109 | 344 | 672 | 0.43 |
| v2 test        | 446 | 288 | 76 | 234 | 996 | 0.63 |
| v1 train_dev   | 300 | 140 | 63 | 223 | 443 | 0.49 |
| v1 val         | 636 | 431 | 79 | 284 | 1372 | 0.40 |
| v1 test        | 350 | 178 | 78 | 250 | 343 | 0.64 |

## The problem this exposes

`build_inner_split.py` draws dev clusters at random. On the v2 train pool that
draw came out pair-poor: 308 comparable pairs against train_core's 23598, with a
median within-assay label range of 0.30 log units. **Selecting a stage-2
checkpoint on `within_r` over 308 pairs is close to selecting on noise**, and it
is worse than the v1 carve it replaces (443 pairs, range 0.49).

Note also that `build_inner_split.py`'s own docstring claims the dev carve gives
"5009 comparable pairs". That number does not describe the v1 dev set that
shipped (443 pairs) and must come from an earlier carve.

## What follows from it

Grid A (monitor = within_r) is expected to show a large seed spread; this
expectation was recorded before the runs finished. Grid B (monitor = spearman)
reads 301 independent rows rather than 308 clustered pairs and should be the
better-conditioned instrument.

If Grid A does prove erratic, the remedy is not to select on val, which is the
training set for the stacking MLP, but to re-carve dev to be pair-rich using
labels only (never model predictions, the same discipline applied to the v2
split itself), trading a few percent of train_core's pairs for a dev set that
can resolve a ranking difference.
