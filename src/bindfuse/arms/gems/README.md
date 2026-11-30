# GEMS de-leaked retrain

Retrain GEMS18d **from scratch** on PDBbind CleanSplit with every entry removed
whose receptor is >=30% identical to anything in our train/val/test, so the
resulting model can be evaluated on our data as a genuine zero-shot baseline,
and afterwards fine-tuned on our data.

**Why:** the shipped `GEMS18d_00AEPL_kikdic_d0200` is not zero-shot on our test
set. 247 of our 335 unique test receptors (359/726 rows, 49.4%) appear in its
training data, 293 rows at 100% identity. Its only statistically significant advantage
over our Boltz arms sat entirely inside that contaminated half.

## Invocation

    ./train_deleaked.sh 0     # ... and 1,2,3,4 for the 5-fold ensemble

~0.6 s/epoch, 2000 epochs => ~20 min per fold, ~1.7 h for all five.
Checkpoints land in `runs/GEMS18d_00AEPL_deleaked_id30_f<fold>/`.

## What was built

| | |
|---|---|
| env | `.venv`: isolated (`include-system-site-packages=false`), torch 2.7.0+cu128 for sm_120 |
| source | `gems_src/`: local copy of the GEMS repo, one patch (see below) |
| split | `data/deleaked_split_v5.json`: 9,176 of 16,908 CleanSplit train codes |
| dataset | `data/00AEPL_train_cleansplit_DELEAKED.pt`: 8,956 of 16,491 graphs (54.3%) |

## De-leaking

`tools/build_deleaked_split_v5.py`. Exhaustive Smith-Waterman (parasail,
BLOSUM62, gap 11/1) of all 10,031 unique PDBbind CleanSplit-train protein chains
against all 1,094 receptor chains in our train+val+test: ~11M alignments, no
k-mer prefilter, so no sensitivity loss. `identity = matches / min(len)`.

Exclude an entry if **any chain x receptor pair** satisfies

    (min(len) >= 60 and identity >= 0.30)   or   (identity >= 0.80 and alnlen >= 10)

Both clauses are evaluated across **all** pairs. Collapsing to the best-scoring
pair first is the defect in v3: a high-identity hit against a short receptor, where
both guards correctly decline to fire, masked a longer lower-identity hit that
should have excluded the entry.

0.30 is the random-protein floor for full-length pairs (a composition-shuffled
null fires 0.4% of the time there), so the cut is maximally conservative and is
the literal reading of ">=70% different". The length guards exist because
without them ~1,610 entries were dropped on chance alignments against short
chains, a regime where the shuffled null fires 9.8% vs 11.2% for real data,
i.e. no signal. Nucleic-acid chains are skipped (BLOSUM62 does not apply).

Max identity among kept entries, over all pairs with min_len >= 60: **0.2996**.

Verified independently of the builder, on the actual training file:

    ./.venv/bin/python tools/audit_training_file.py \
        data/00AEPL_train_cleansplit_DELEAKED.pt <pdb_seqres.txt.gz>
    # -> 0 violations, 8,956/8,956 codes screened, max 0.2996

Four earlier attempts are in `data/superseded/` with an explanation of how each
failed. **They are not suitable for training.**

## Deliberate deviations from the published recipe

1. the de-leaked dataset, which is the purpose of the retrain;
2. **weights reset**: `--pretrained` is never passed, so training starts from a
   fresh `torch.manual_seed(init_seed)` init. Verified: the smoke run's
   `model_configuration.pt` matches `manual_seed(0)` exactly and matches none of
   the five shipped checkpoints; "Before Train" Pearson is **-0.256**;
3. **`--init_seed <fold>`**: upstream hardcodes `torch.manual_seed(0)` at module
   level, so every fold of its "5-fold ensemble" starts from bit-identical
   weights. `gems_src/train.py` exposes `--init_seed`; the launcher passes the
   fold index. Pass `--init_seed 0` everywhere to reproduce upstream exactly.

## Verification

    ./.venv/bin/python tools/verify_fresh_init.py runs/SMOKE

Checks that the launcher never passes `--pretrained`, that `load_state_dict` in
train.py exists only under `if pretrained:`, and that the weights a real run
started from reproduce a fresh seeded init and match no shipped checkpoint.

## Fine-tuning data (converted, verified, NOT yet trained)

    data/finetune/00AEPL_train_v2.pt   3,156 graphs
    data/finetune/00AEPL_val_v2.pt     1,003 graphs
    data/00AEPL_test_v2_dataset.pt       726 graphs

Verified: pose transplant exact to 5e-5 A, atom ordering 1:1 (mean bond 1.420 A),
0 parse/sanitisation failures, 0 silent drops, dims identical to test
(x=60, edge_attr=20, lig_emb=384), y = pAff/16 confirmed for all 4,885 graphs,
splits pairwise disjoint, all 5 de-leaked checkpoints load with strict=True.

## Open issues before fine-tuning (see FINDINGS.md)

Fine-tuning is blocked until these are resolved. In particular train.py has no
--val_dataset_path: it re-splits the train file with its own StratifiedKFold and
would never open 00AEPL_val_v2.pt.
