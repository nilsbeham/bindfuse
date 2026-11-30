#!/bin/bash
# run_finetune.sh -- the vanilla fine-tuning run.
#
#   input  = Pose-A trunk pair representation (z) + Pose-B transplanted coordinates
#   label  = 6 - pAff   (log10 affinity in uM, lower = stronger)
#   weights= continued from the stock boltz2_aff.ckpt; only the affinity head trains
#
# Settings below are the ones screened in logs/sweep_lr*.log, not defaults.
#
# Weights & Biases
# ----------------
# Offline by default. For live dashboards and Slack/email alerts:
#     wandb login                      # once, needs your API key
#     WANDB_MODE=online ./run_finetune.sh
# and switch on "Scriptable run alerts" in W&B user settings -> Alerts.
# An offline run can be uploaded afterwards with:
#     wandb sync ckpt_vanilla/wandb/offline-run-*
set -u
R="$(cd "$(dirname "$0")" && pwd)"

export WANDB_MODE="${WANDB_MODE:-offline}"
export BOLTZ_PRINT_EVERY="${BOLTZ_PRINT_EVERY:-100}"
# vanilla zero-shot on the frozen validation set, so the console reads as progress
export BOLTZ_BASELINE_MAE=1.8729
export BOLTZ_BASELINE_R=0.1100

# Memory measured on this 32 GB card at max_tokens=256:
#   BATCH=4 -> ~27.6 GB used, ~5 GB spare   (best signal: 5.65 comparisons/batch)
#   BATCH=3 -> ~23.3 GB used, ~9 GB spare   (3.00 comparisons/batch)
#   BATCH=2 -> ~18.4 GB used               (1.00 comparisons/batch)
# Batch size is not just speed here: the ranking loss only compares rows inside
# one batch, so a smaller batch means fewer comparisons per step. Use 4 on a
# free GPU, 3 if you intend to run anything else (an AMBER job alone needs ~6 GB).
BATCH="${BATCH:-4}"
LR="${LR:-3e-5}"             # screened: 1e-4 and 3e-4 both collapse the spread
EPOCHS="${EPOCHS:-50}"       # early stopping ends it sooner if val plateaus
PATIENCE="${PATIENCE:-6}"
# WandbLogger takes project/name from the config, NOT from WANDB_PROJECT, so
# these have to be passed as overrides or the run lands in the fork's old
# "Boltz2-ZAP70" project.
PROJECT="${WANDB_PROJECT:-boltz2-affinity-posea}"
RUN_NAME="${WANDB_NAME:-vanilla-01_poseA-z+poseB-coords_lr${LR}_bs${BATCH}}"
# wandb picks these up from the environment; they show on the run page so the
# setup is legible months from now without reading this script.
export WANDB_TAGS="${WANDB_TAGS:-pose-a-embeddings,pose-b-coordinates,affinity-head-only,frozen-trunk}"
export WANDB_NOTES="${WANDB_NOTES:-Boltz-2 affinity head fine-tune. Input: Pose-A trunk pair representation (z) + Pose-B transplanted coordinates. Label 6-pAff (log10 uM, lower = stronger). Continues stock boltz2_aff.ckpt; only affinity_module1/2 train (8.74M of 515M). Train 3156 / val 1098 rows, receptors >=90%% distinct across splits. Test (631) held out. Vanilla baseline: error 1.873, correlation 0.110, within-assay ranking 54.6%%.}"

exec "$R/train.sh" paths=vanilla \
  data.max_tokens=256 data.max_atoms=2048 data.batch_size="$BATCH" \
  trainer.accumulate_grad_batches=1 \
  trainer.max_epochs="$EPOCHS" \
  model.training_args.max_lr="$LR" \
  model.training_args.weight_decay=0.001 \
  +select_on=val/affinity_pairs_ordered \
  +early_stop_patience="$PATIENCE" \
  wandb.project="$PROJECT" wandb.name="$RUN_NAME" \
  "$@"
