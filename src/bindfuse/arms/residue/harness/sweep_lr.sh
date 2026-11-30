#!/bin/bash
# sweep_lr.sh -- screen the learning rate, the one setting inherited from
# full-model training that does not obviously transfer to tuning an 8.7M-parameter
# head on 3,156 rows. Two epochs each, scored on the frozen validation set.
set -u
R="$(cd "$(dirname "$0")" && pwd)"
export BOLTZ_PRINT_EVERY=100
export BOLTZ_BASELINE_MAE=1.8729 BOLTZ_BASELINE_R=0.1100
for LR in 3e-5 1e-4 3e-4; do
  echo "############ learning rate $LR ############"
  "$R/train.sh" paths=vanilla \
    data.max_tokens=256 data.max_atoms=2048 data.batch_size=3 \
    trainer.accumulate_grad_batches=1 trainer.max_epochs=2 \
    model.training_args.max_lr=$LR model.training_args.weight_decay=0.001 \
    paths.output_dir="$R/ckpt_sweep_lr$LR" \
    > "$R/logs/sweep_lr$LR.log" 2>&1
  echo "---- lr $LR done ----"
  grep -A7 "VALIDATION after epoch" "$R/logs/sweep_lr$LR.log" | tail -20
done
echo "SWEEPDONE"
