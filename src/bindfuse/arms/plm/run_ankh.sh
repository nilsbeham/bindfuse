#!/usr/bin/env bash
# run_ankh.sh -- Ankh2-Ext1 + hierarchical pooling (LoRA), both arms, v2 split.
#
# BUDGETED TO FINISH IN 16 h. Every run carries a hard wall-clock stop that ends
# training cleanly and keeps the best-monitor checkpoint, so an overrun costs
# epochs rather than the whole schedule:
#
#   stage 1  PPI pretrain, 1 seed            5.0 h
#   stage 2  PPI->FT on our peptides, 3 seeds  1.6 h each   4.8 h
#   arm B    our peptides only, 3 seeds        1.6 h each   4.8 h
#   scoring                                                  ~0.4 h
#                                                    total  ~15.0 h
#
# The pretrain runs ONCE, by instruction. That means the three stage-2 seeds share
# one initialisation, so their spread measures fine-tuning variance only, NOT the
# variance of the whole pipeline. Arm B's three seeds are independent end to end.
# The two spreads are therefore not directly comparable and must not be presented
# as if they were.
#
# Fresh pristine Ankh2-Ext1 + randomly initialised head on every run; the HF cache
# is read-only and nothing from the ProtT5 arms is inherited.
set -u
H=/home/nilsbeham/ppiseq_v2split_2026-08-27/ankh2_hp
PY=/home/nilsbeham/ppiseq_iso_2026-08-05/ppiseq-env/bin/python
cd "$H"
die() { echo "ABORT: $*" >&2; exit 1; }
step() { echo; echo "=== $* $(date +%H:%M:%S) ==="; }

step "[0/4] our splits must be untouched"
(cd .. && md5sum -c data/OUR_SPLITS.md5) || die "our train/val/test changed"

step "[1/4] STAGE 1 -- PPI pretrain on the leak-free set (1 seed, <=5.0 h)"
if [ ! -f out/s1_s7/summary.json ]; then
  "$PY" train_ankh.py --train-split ppb2_train --val-split ppb2_val \
      --batch-mode random --epochs 30 --patience 5 --max-hours 5.0 \
      --seed 7 --tag s1_s7 > logs/s1_s7.log 2>&1
fi
tail -3 logs/s1_s7.log
[ -f out/s1_s7/best.pt ] || die "stage 1 produced no checkpoint"

step "[2/4] STAGE 2 -- fine-tune on OUR peptides (3 seeds, <=1.6 h each)"
for S in 7 11 23; do
  [ -f "out/ft_s$S/summary.json" ] && { echo "  skip ft_s$S"; continue; }
  "$PY" train_ankh.py --train-split train_core --val-split train_dev \
      --init out/s1_s7/best.pt --batch-mode assay \
      --epochs 40 --patience 6 --max-hours 1.6 --seed "$S" --tag "ft_s$S" \
      > "logs/ft_s$S.log" 2>&1
  printf '  %-10s %s\n' "ft_s$S" "$(grep -o 'stopped_reason=.*' "logs/ft_s$S.log" | tail -1)"
done

step "[3/4] ARM B -- our peptides only, no PPI stage (3 seeds, <=1.6 h each)"
for S in 7 11 23; do
  [ -f "out/pep_s$S/summary.json" ] && { echo "  skip pep_s$S"; continue; }
  "$PY" train_ankh.py --train-split train_core --val-split train_dev \
      --batch-mode assay --epochs 40 --patience 6 --max-hours 1.6 \
      --seed "$S" --tag "pep_s$S" > "logs/pep_s$S.log" 2>&1
  printf '  %-10s %s\n' "pep_s$S" "$(grep -o 'stopped_reason=.*' "logs/pep_s$S.log" | tail -1)"
done

step "[4/4] SCORING -- val and test, read once"
"$PY" score_ankh.py --name ankh_ppi_ft      $(ls -d out/ft_s*/  | sed 's|$|best.pt|;s|^|--head |') || echo "  FAILED"
"$PY" score_ankh.py --name ankh_pep_only    $(ls -d out/pep_s*/ | sed 's|$|best.pt|;s|^|--head |') || echo "  FAILED"
"$PY" score_ankh.py --name ankh_ppi_only    --head out/s1_s7/best.pt || echo "  FAILED"

(cd .. && md5sum -c data/OUR_SPLITS.md5) || die "our splits changed DURING the run"
echo "ANKH RUN DONE $(date +%H:%M:%S)"
