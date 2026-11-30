#!/usr/bin/env bash
# run_cv.sh -- 5-fold cross-validation of the PPI->FT track over the whole
# canonical pool (2805 rows). Track is IDENTICAL to the v2d PPI->FT arm:
#
#   warm start   out/v2d_s1_lr2e-4_s7/head_best.pt   (stage-1 PPI head)
#   lr           2e-4        chosen by PROTOCOL_v2d.md section 5
#   loss         MSE, rank-weight 0
#   batching     assay-grouped
#   monitor      Pearson r on that fold's OWN dev split
#   stopping     patience 10, max 40 epochs, best-monitor checkpoint restored
#
# Nothing is re-tuned per fold. The learning rate is held fixed on purpose: a
# per-fold search would make each fold's number depend on its own ~340-row inner
# search, which is a worse trade than carrying one fixed value. Recorded as a
# limitation, not hidden.
#
# The stage-1 head is reused unchanged across all five folds. This is sound only
# because the strict2 leak filter was applied against our train, val AND test --
# the entire pool -- so that head is leak-free with respect to every fold. That
# was luck rather than foresight and it is re-verified, not assumed.
set -u
H=/home/nilsbeham/ppiseq_v2split_2026-08-27
PY=/home/nilsbeham/ppiseq_iso_2026-08-05/ppiseq-env/bin/python
cd "$H"
die() { echo "ABORT: $*" >&2; exit 1; }
step() { echo; echo "=== $* $(date +%H:%M:%S) ==="; }
INIT=out/v2d_s1_lr2e-4_s7/head_best.pt
LR=2e-4
SEEDS="7 11 23"

step "[0/3] audit the partition before training on it"
"$PY" tools/verify_cv_folds.py || die "CV fold verification failed"
[ -f "$INIT" ] || die "missing stage-1 head $INIT"
"$PY" tools/verify_cache.py $(for f in 0 1 2 3 4; do echo cv${f}_core cv${f}_dev cv${f}_test; done) \
    > logs/cv_verify_cache.log 2>&1 || die "cv cache verification failed"
tail -1 logs/cv_verify_cache.log

step "[1/3] train: 5 folds x 3 seeds"
for F in 0 1 2 3 4; do
  for S in $SEEDS; do
    TAG="cv${F}_ft_s${S}"
    [ -f "out/$TAG/summary.json" ] && { echo "  skip $TAG"; continue; }
    "$PY" train_head.py --arm warm --init-head "$INIT" \
        --train-split "cv${F}_core" --val-split "cv${F}_dev" \
        --batch-mode assay --rank-weight 0 --monitor pearson \
        --accum-samples 32 --lr "$LR" --epochs 40 --patience 10 \
        --seed "$S" --tag "$TAG" > "logs/$TAG.log" 2>&1
    printf '  %-16s %s\n' "$TAG" "$(grep -o 'stopped_reason=.*' "logs/$TAG.log" | tail -1)"
  done
done

step "[2/3] score each fold on its own held-out third"
for F in 0 1 2 3 4; do
  HEADS=$(ls -d out/cv${F}_ft_s[0-9]*/ 2>/dev/null | sed 's|$|head_best.pt|;s|^|--head |' | tr '\n' ' ')
  [ -n "$HEADS" ] || { echo "  no heads for fold $F"; continue; }
  "$PY" score_v2.py --name "cv${F}" --arm scratch --splits "cv${F}_test" $HEADS 2>&1 \
      | grep -vE "^Using the latest|legacy|warm start|fresh head"
done

step "[3/3] pooled result across all 2805 rows"
"$PY" tools/summarize_cv.py 2>&1 | tee results/CV_SUMMARY.txt
echo "CV DONE $(date +%H:%M:%S)"
