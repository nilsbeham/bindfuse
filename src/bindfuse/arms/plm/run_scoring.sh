#!/usr/bin/env bash
# run_scoring.sh -- score the v2 val and test halves. ONE pass, pre-declared arms.
#
# THE ARMS ARE FIXED HERE BEFORE ANY val OR test NUMBER HAS BEEN LOOKED AT.
# That is the whole point of the file existing separately from the grid: the
# grid ran on train_dev, this reads the two halves that everything is judged by,
# and if the choice of arm were made after seeing them the numbers would be a
# maximum over arms rather than an estimate.
#
# Two stage-2 arms, not one, chosen on train_dev by two different rules:
#
#   sel_spearman  batch=assay rank=0 monitor=spearman  -- best dev spearman
#                 (+0.6336 +- 0.0020, the tightest seed sd in the grid)
#   sel_withinr   batch=mixed rank=0 monitor=within_r  -- best dev within_r
#                 (+0.4770 +- 0.0033)
#
# Both are reported. Reporting both is what makes "does selecting on within_r
# transfer?" answerable at all -- picking the winner after the fact would
# destroy the very comparison. v1 found the within_r gain did NOT survive to
# test; this is the v2 re-test of that, and it is a real prediction, not a
# retrospective one.
#
# Baseline: the clean stage-1 head, which has never seen a peptide. Everything
# above it is what our peptide data bought.
set -eu
H=/home/nilsbeham/ppiseq_v2split_2026-08-27
PY=/home/nilsbeham/ppiseq_iso_2026-08-05/ppiseq-env/bin/python
cd "$H"

echo "=== baseline: clean stage-1 head (never saw a peptide) $(date +%H:%M:%S) ==="
"$PY" score_v2.py --name stage1_clean --arm scratch \
    --head out/stage1_ppbclean_lr0.0002_s7/head_best.pt \
    --head out/stage1_ppbclean_lr0.0002_s11/head_best.pt \
    --head out/stage1_ppbclean_lr0.0002_s23/head_best.pt

echo
echo "=== arm 1: sel_spearman  $(date +%H:%M:%S) ==="
"$PY" score_v2.py --name sel_spearman --arm warm \
    --head out/stage2_assay_rank0_monsp_s7/head_best.pt \
    --head out/stage2_assay_rank0_monsp_s11/head_best.pt \
    --head out/stage2_assay_rank0_monsp_s23/head_best.pt

echo
echo "=== arm 2: sel_withinr  $(date +%H:%M:%S) ==="
"$PY" score_v2.py --name sel_withinr --arm warm \
    --head out/stage2_mixed_rank0_s7/head_best.pt \
    --head out/stage2_mixed_rank0_s11/head_best.pt \
    --head out/stage2_mixed_rank0_s23/head_best.pt

echo
echo "SCORING DONE $(date +%H:%M:%S)"
