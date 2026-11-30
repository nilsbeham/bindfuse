#!/bin/bash
# run_test_v2.sh -- score checkpoints on the HELD-OUT TEST half (683 rows).
#
#   ./run_test_v2.sh            score the three defaults below
#   ./run_test_v2.sh <ckpt>...  score specific checkpoints
#
# Uses resume=<ckpt>, NOT pretrained=<ckpt>. That matters: Lightning restores the
# EMA callback state from checkpoint["ema"] only on the resume path, and the
# reported metrics are the EMA shadow weights (eval_with_ema). Loading the same
# file via `pretrained` would score the RAW state_dict and quietly give different
# numbers than the training log.
#
# validation_only + paths=residue_test_v2 means the "val" loader IS the test
# half. Nothing trains, no checkpoint is written.
set -u
R="$(cd "$(dirname "$0")" && pwd)"
cd "$R"
CK="$R/ckpt_residue/boltz2-affinity-residue/res20260824_153242/checkpoints"

if [ "$#" -gt 0 ]; then
  TARGETS=("$@")
else
  TARGETS=(
    "STOCK"                                # vanilla floor on the test half
    "$CK/epoch=12-step=10517.ckpt"         # console epoch 13 -- best val overall r
    "$CK/epoch=49-step=40450.ckpt"         # console epoch 50 -- final
  )
fi

mkdir -p results logs
for T in "${TARGETS[@]}"; do
  if [ "$T" = "STOCK" ]; then
    TAG="stock"; ARGS=(keep)
  else
    [ -f "$T" ] || { echo "missing: $T" >&2; exit 2; }
    EP=$(basename "$T" | sed -E 's/epoch=([0-9]+).*/\1/')
    TAG="epoch$((EP+1))"; ARGS=(keep "resume=$T")
  fi
  LOG="logs/test_v2_${TAG}_$(date +%Y%m%d_%H%M%S).log"
  echo "=== scoring $TAG on the test half -> $LOG"
  ./run_residue.sh "${ARGS[@]}" paths=residue_test_v2 \
      +validation_only=true disable_checkpoint=true > "$LOG" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "  FAILED (exit $rc), see $LOG" >&2; exit $rc; fi
  SRC=$(ls -t ckpt_residue_test_v2/validation_predictions/*.csv 2>/dev/null | head -1)
  if [ -n "$SRC" ]; then
    cp "$SRC" "results/preds_test_${TAG}.csv"
    echo "  -> results/preds_test_${TAG}.csv  ($(( $(wc -l < "$SRC") - 1 )) rows)"
  else
    echo "  WARNING: no prediction CSV found for $TAG" >&2
  fi
done
echo
echo "all done. summarise with:"
echo "  env/bin/python harness/tools/summarise_test.py"
