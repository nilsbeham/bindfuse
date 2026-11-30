#!/bin/bash
# train.sh -- launch the residue-arm fine-tune.
#
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is NOT optional: with
# pad_to_max_tokens=true the affinity pairformer's backward pass peaks near the
# card's limit, and without expandable segments the allocator fragments and dies
# mid-backward with "Tried to allocate ...".
#
# PYTHONPATH puts the PATCHED boltz_src (P1-P4 + the OOM guards) ahead of
# whatever is installed in the venv. Without this the run silently uses stock
# boltz and rejects a peptide binder at parse time.
set -u
R="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$R/.." && pwd)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE="${WANDB_MODE:-offline}"
# Unbuffered stdout. Python block-buffers stdout at 8 KB when it is redirected to
# a file, so a healthy multi-hour run shows an EMPTY log for a long time and looks
# hung. That is not a cosmetic problem: it cost a smoke run here, killed on the
# mistaken belief it had stalled.
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/boltz_src/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$R/train" || exit 1   # trainv2.py imports `callbacks.*` relative to here
exec "$ROOT/env/bin/python" trainv2.py config_aff/config.yaml "$@"
