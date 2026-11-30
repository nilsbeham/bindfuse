#!/usr/bin/env bash
# The peptide-only arm at lr 3e-5 -- the SAME learning rate the PPI-pretrained
# fine-tuning arms were given, unscreened. The 2e-4 comparison is confounded:
# peptide-only had 5 learning rates screened and the fine-tuned arms had none,
# which tilts it toward peptide-only. This removes that tilt.
# Seed 7 already exists from the screen; only 11 and 23 are missing.
set -eu
H=/home/nilsbeham/ppiseq_v2split_2026-08-27
PY=/home/nilsbeham/ppiseq_iso_2026-08-05/ppiseq-env/bin/python
cd "$H"
COMMON=(--arm scratch --train-split train_core --val-split train_dev
        --batch-mode assay --rank-weight 0 --monitor spearman
        --accum-samples 32 --epochs 60 --patience 15 --lr 3e-5)
for S in 11 23; do
  TAG="peponly_lr3e-5_s$S"
  [ -f "out/$TAG/summary.json" ] && { echo "skip $TAG"; continue; }
  "$PY" train_head.py "${COMMON[@]}" --seed "$S" --tag "$TAG" \
      > "logs/$TAG.log" 2>&1 || echo "  FAILED rc=$?"
  printf '%-26s %s\n' "$TAG" "$(tail -1 "logs/$TAG.log")"
done
"$PY" score_v2.py --name peptide_only_lr3e5 --arm scratch --splits val,test \
    --head out/peponly_screen_lr3e-5/head_best.pt \
    --head out/peponly_lr3e-5_s11/head_best.pt \
    --head out/peponly_lr3e-5_s23/head_best.pt \
    2>&1 | grep -vE "^Using the latest|legacy|fresh head"
md5sum -c data/OUR_SPLITS.md5
echo "MATCHED-LR DONE $(date +%H:%M:%S)"
