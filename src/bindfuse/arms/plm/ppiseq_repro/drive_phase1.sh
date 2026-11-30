#!/usr/bin/env bash
# Waits for Phase-1 run 1 to finish, then launches run 2 sequentially.
# Sequential because run1 (~9 GiB) + run2 (~22 GiB peak) exceeds the 31.35 GiB card.
set -u
ISO=/home/nilsbeham/ppiseq_iso_2026-08-05
cd "$ISO"
source ppiseq-env/bin/activate
export HF_HOME="$ISO/hf_cache"
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1

echo "PHASE1: waiting for run1 to exit..."
while pgrep -f 'train.py.*prot_t5_xl_uniref50' >/dev/null 2>&1; do sleep 60; done

if grep -q "train_runtime" logs/run1.log; then
  echo "PHASE1: run1 FINISHED cleanly"
else
  echo "PHASE1: run1 ENDED WITHOUT train_runtime, possible failure, see logs/run1.log"
fi

echo "PHASE1: launching run2 (Ankh2-Ext1 + Finetuning-HP, bf16, gradient checkpointing ON)"
accelerate launch --mixed-precision bf16 --num_processes 1 ppiseq_src/training/train.py \
  ckpt=ElnaggarLab/ankh2-ext1 \
  architecture=hp \
  convbert_config.enable=false \
  enable_gradient_checkpointing=true \
  hydra.run.dir="$ISO/runs/run2_ankh2ext1_ft_hp" \
  > logs/run2.log 2>&1

echo "PHASE1: run2 exited rc=$?"
if grep -q "train_runtime" logs/run2.log; then
  echo "PHASE1: run2 FINISHED cleanly"
else
  echo "PHASE1: run2 ENDED WITHOUT train_runtime, possible failure, see logs/run2.log"
fi
echo "PHASE1: ALL DONE"
