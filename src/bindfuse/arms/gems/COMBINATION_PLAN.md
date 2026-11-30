# Plan: combining the four architectures

## Selection rule

**Every choice is made on the validation half.** Test is read once, at the end,
and never informs which combiner, which checkpoint, which arena or which subset
is reported. Where a test-side quantity is shown (e.g. a refit-on-test oracle),
it is labelled post-hoc and explicitly did not inform any decision.

This rule already changed one conclusion. The perfect gate on the canonical flag
is worth +0.049 on test but only **+0.016 on validation**, and under
assay-grouped CV inside validation every fitted combiner *loses* to the plain
average. A recommendation built on the test number would not have held on
validation.

## Components (selected on validation, `tools/inventory.py`)

| architecture | selected | val r | test r |
|---|---|---:|---:|
| Boltz-2 vanilla head, fine-tuned (`ckpt_run2`) | epoch 40 | 0.4018 | 0.4378 |
| Boltz-2 residue-residue, fine-tuned (`res20260824_153242`) | epoch 13 | 0.3914 | 0.4311 |
| PLM, Ankh2-Ext1 LoRA peptide-only (`B_peptide_only`) | 3-seed ens. | 0.4365 | 0.3405 |
| GEMS18d, pretrain fold 2 -> v2 fine-tune | seed 4 | 0.3824 | 0.4309 |

`pretrain_copy_final_split.pt` is byte-identical to `pretrain_fold2.pt` (md5
`a59ba282…`), so the matching GEMS zero-shot is fold 2.

## Combiners

| # | combiner | params | note |
|---|---|---:|---|
| 1 | equal-weight mean of z-scored predictions | 0 | **headline**, ranks first on val-CV |
| 2 | ridge (L2, alpha by CV) | 4 to 5 | standard stacker |
| 3 | group-wise ridge on `has_plm`, and `cyclic x has_plm` | 8 to 20 | tests the gating idea |
| 4 | MLP (32, alpha=10), model predictions only | ~200 | capacity check |
| 5 | MLP + covariates: MW, pep_len, `cyclic_flag`, `has_plm` | ~350 | gating, learned |

All five are reported. Only #1 is recommended, on val-CV evidence.

## Protocol

* Fit on the v2 **validation** half; score the v2 **test** half once.
* Rank combiners by assay-grouped 5-fold CV **inside validation**, 5 shuffles.
* Arenas: **full** (995 val / 675 test, three structure models) and
  **canonical** (617 / 446, all four; the PLM covers canonical peptides only).
* Variants: **as-is** and **leak-free** (drop val rows sharing a >=90% receptor
  cluster with test from the fit; drop test rows sharing one with val from the
  score).
* Report per subset: linear / cyclic / canonical / non-canonical.
* Uncertainty: assay-clustered bootstrap, 4,000 resamples, paired against the
  best single model.
* Ceilings quoted from validation: global linear oracle, perfect gate.

Runtime is seconds: ~1,000 rows and at most 10 features.

## Known facts that shape the reading

* **The arena is 675, not 683.** Eight rows are absent from GEMS's `pool.csv`
  (three carry the `v1avg_` prefix); `boltz_res - boltz_lig = 0`. Dropping GEMS
  recovers the full 683.
* **Canonical rows are the hard subset** (r ~0.39) and non-canonical the easy one
  (~0.70). Any pooled number is a mixture, and the split is reported alongside it.
* **Cyclic peptides break the residue encoding.** boltz_res scores 0.294 on
  cyclic vs 0.447 on linear, and its zero-shot cyclic r is **negative** (-0.106).
  Boltz does not enforce intra-chain bonds, so the macrocycle never closes.
  Training was 40% cyclic, so this is representational, not data scarcity.
* **The cyclic subset is cleaner than the linear one** on every leak channel
  (`tools/cyclic_leak_audit.py`): 0% exact peptide / SMILES / receptor overlap
  with training, 1.9% receptor-cluster flag vs 11.0% for linear.
* **MW is 2.5x more predictive on cyclic peptides** (-0.430) than linear
  (-0.175), a confound to state when quoting any cyclic number.
* **n = 53 cyclic over 28 assays.** No cyclic difference is individually
  significant. The pattern and the mechanism carry the result, not the point
  estimates.

## Scripts

    tools/inventory.py            locate + select every architecture on val
    tools/fuse4b.py               fusion, as-is and leak-free, PLM indicator
    tools/combiners_by_subset.py  every combiner x every subset
    tools/cyclic_and_plm.py       scale-safe PLM residual; cyclic breakdown
    tools/cyclic_leak_audit.py    leak audit, cyclic vs linear
    tools/zeroshot_table.py       pre-fine-tuning numbers, same rows
