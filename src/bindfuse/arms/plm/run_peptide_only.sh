#!/usr/bin/env bash
# run_peptide_only.sh -- the leak-proof floor: OUR peptides only, no PPI data ever.
#
# A fresh random head trained on train_core (1441 rows) and nothing else. No
# ppb_affinity, so no filtering argument can be made against it -- whatever it
# scores is uncontaminated by construction. (The ProtT5 backbone is still
# UniRef50-pretrained, but that is sequence modelling, not affinity, so it is not
# the leak channel anyone is worried about.)
#
# THE LEARNING RATE IS SCREENED, not inherited. Stage 2 uses 3e-5 because it
# fine-tunes an already-trained head; handing a randomly-initialised head the
# same value would handicap the arm and rig the comparison it exists to make.
#
# Interpretation set out in advance:
#   floor MUCH lower  -> PPI pretraining is doing real work, keep the two stages
#   floor comparable  -> the PPI stage is not earning its complexity, and the
#                        whole leakage question becomes moot
set -eu
H=/home/nilsbeham/ppiseq_v2split_2026-08-27
PY=/home/nilsbeham/ppiseq_iso_2026-08-05/ppiseq-env/bin/python
cd "$H"
md5sum -c data/OUR_SPLITS.md5 || { echo "ABORT: our splits changed"; exit 1; }

COMMON=(--arm scratch --train-split train_core --val-split train_dev
        --batch-mode assay --rank-weight 0 --monitor spearman
        --accum-samples 32 --epochs 60 --patience 15)

echo "=== lr screen $(date +%H:%M:%S) ==="
for LR in 1e-3 5e-4 2e-4 1e-4 3e-5; do
  TAG="peponly_screen_lr$LR"
  [ -f "out/$TAG/summary.json" ] && { echo "skip $TAG"; continue; }
  "$PY" train_head.py "${COMMON[@]}" --lr "$LR" --seed 7 --tag "$TAG" \
      > "logs/$TAG.log" 2>&1 || echo "  FAILED rc=$?"
  printf '%-28s %s\n' "$TAG" "$(tail -1 "logs/$TAG.log")"
done
LR=$("$PY" tools/pick_lr.py --glob 'out/peponly_screen_lr*/summary.json') \
    || { echo "ABORT: no stable lr"; exit 1; }
echo "chosen lr = $LR"

echo "=== 3 seeds at lr $LR $(date +%H:%M:%S) ==="
for S in 7 11 23; do
  TAG="peponly_lr${LR}_s$S"
  [ -f "out/$TAG/summary.json" ] && { echo "skip $TAG"; continue; }
  "$PY" train_head.py "${COMMON[@]}" --lr "$LR" --seed "$S" --tag "$TAG" \
      > "logs/$TAG.log" 2>&1 || echo "  FAILED rc=$?"
  printf '%-28s %s\n' "$TAG" "$(tail -1 "logs/$TAG.log")"
done

echo "=== score on val + test $(date +%H:%M:%S) ==="
HEADS=$(ls -d out/peponly_lr${LR}_s*/ | sed 's|$|head_best.pt|' | sed 's|^|--head |' | tr '\n' ' ')
"$PY" score_v2.py --name peptide_only --arm scratch --splits val,test $HEADS \
    2>&1 | grep -vE "^Using the latest|legacy|fresh head"
md5sum -c data/OUR_SPLITS.md5
echo "PEPTIDE-ONLY DONE $(date +%H:%M:%S)"
