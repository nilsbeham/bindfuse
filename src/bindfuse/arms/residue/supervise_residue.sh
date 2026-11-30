#!/bin/bash
# supervise_residue.sh -- run the residue fine-tune so it survives the things
# that actually kill long runs on this machine.
#
#   ./supervise_residue.sh <arm>          arm = keep | targeted | shrink | full
#
# What it protects against, and how:
#
#   SSH drops / terminal closes
#       The trainer is started with setsid, so it is the leader of its own
#       session with no controlling terminal. SIGHUP on disconnect never
#       reaches it. Deliberately NOT tmux: on this host a host-level OOM kill
#       inside a tmux pane takes down the whole pane scope (systemd
#       OOMPolicy=stop), so tmux converts "one process died" into "everything
#       died". A plain detached session survives that.
#
#   GPU out-of-memory on a single structure
#       Handled inside the model already: training_step retries the batch once,
#       then skips it, and aborts only after 20 consecutive skips. Validation
#       skips too and reports how much of the val set was lost. Nothing here
#       needs to do anything about a one-off OOM -- but if the streak limit does
#       fire, this script restarts from the last checkpoint rather than leaving
#       the run dead overnight.
#
#   Crashes, host OOM, driver hiccups
#       Restarts from ckpt_residue/<project>/<id>/checkpoints/last.ckpt, which
#       Lightning writes every epoch (save_last=True). Optimiser state, epoch and
#       global_step all resume, so a restart is not a silent reset to epoch 0.
#
#   Someone else grabbing the GPU
#       gpu_guard exits 3 when the card is busy. That is not a failure, it is
#       "not yet", so it is retried on a long timer and does not count toward the
#       crash budget.
#
# It deliberately does NOT protect against a deterministic bug: MAX_FAILS
# consecutive crashes with no new checkpoint in between stops the loop. A script
# that restarts forever turns a five-minute bug into a wasted night.
set -u
R="$(cd "$(dirname "$0")" && pwd)"
cd "$R"

ARM="${1:-}"
case "$ARM" in
  keep|targeted|shrink|full) ;;
  *) echo "usage: $0 {keep|targeted|shrink|full}" >&2; exit 2 ;;
esac

MAX_FAILS="${MAX_FAILS:-5}"          # consecutive crashes with no progress
BUSY_RETRIES="${BUSY_RETRIES:-48}"   # gpu_guard refusals, 10 min apart = 8 h
STAMP="$(date +%Y%m%d_%H%M%S)"
PROJECT="${WANDB_PROJECT:-boltz2-affinity-residue}"
LOG="$R/logs/residue_${ARM}_${STAMP}.log"
STATUS="$R/logs/residue_${ARM}_${STAMP}.status"

# One W&B run id for the whole thing, so a restart CONTINUES the same chart
# instead of scattering the run across several. Without this every crash starts
# a new run and the curve you are watching silently stops.
export WANDB_PROJECT="$PROJECT"
export WANDB_RUN_ID="${WANDB_RUN_ID:-res${STAMP}}"
export WANDB_RESUME=allow
export WANDB_NAME="${WANDB_NAME:-residue-${ARM}-${STAMP}}"

# RESUME=<path to a .ckpt> continues an earlier run instead of starting over.
# Used to extend a run that early-stopped: the trainer restores optimiser state,
# epoch and global_step, so this is a continuation, not a restart from scratch.
SEED_CKPT="${RESUME:-}"
if [ -n "$SEED_CKPT" ] && [ ! -f "$SEED_CKPT" ]; then
  echo "RESUME=$SEED_CKPT does not exist" >&2; exit 2
fi

# Only ever resume from a checkpoint THIS supervisor produced. ckpt_residue also
# holds old smoke and aborted-run checkpoints; resuming from one of those would
# start the "fresh" run from someone else's weights and nothing would say so.
START_MARK="$R/logs/.supervise_${STAMP}.mark"
: > "$START_MARK"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG" "$STATUS" >/dev/null; echo "[$(date +%H:%M:%S)] $*"; }

latest_ckpt() {
  find "$R/ckpt_residue/$PROJECT" -name last.ckpt -newer "$START_MARK" 2>/dev/null \
    | xargs -r ls -t 2>/dev/null | head -1
}

{
  echo "arm            $ARM"
  echo "started        $(date)"
  echo "log            $LOG"
  echo "wandb run id   $WANDB_RUN_ID   (restarts continue the same run)"
  echo "max fails      $MAX_FAILS consecutive, with no new checkpoint"
} > "$STATUS"

fails=0
busy=0
attempt=0
while :; do
  attempt=$((attempt + 1))
  CKPT="$(latest_ckpt)"
  if [ -z "$CKPT" ] && [ -n "$SEED_CKPT" ]; then CKPT="$SEED_CKPT"; fi
  EXTRA=()
  if [ -n "$CKPT" ]; then
    EXTRA=(resume="$CKPT")
    say "attempt $attempt: RESUMING from $CKPT"
  else
    say "attempt $attempt: fresh start (arm=$ARM)"
  fi

  ./run_residue.sh "$ARM" "${EXTRA[@]}" >> "$LOG" 2>&1
  rc=$?

  if [ $rc -eq 0 ]; then
    say "FINISHED cleanly (exit 0) after $attempt attempt(s)"
    say "best checkpoint: $(find "$R/ckpt_residue/$PROJECT" -name '*.ckpt' -newer "$START_MARK" 2>/dev/null | xargs -r ls -t | head -1)"
    break
  fi

  if [ $rc -eq 3 ]; then
    busy=$((busy + 1))
    if [ $busy -ge $BUSY_RETRIES ]; then
      say "GIVING UP: gpu_guard refused $busy times -- the card never freed up"
      break
    fi
    say "gpu_guard refused (busy card or full disk). retry $busy/$BUSY_RETRIES in 10 min"
    sleep 600
    continue
  fi
  busy=0

  NEW="$(latest_ckpt)"
  if [ -n "$NEW" ] && [ "$NEW" != "${CKPT:-}" ]; then
    fails=0                      # it crashed, but it got further first
    say "exit $rc, but a NEW checkpoint exists -- treating as progress, restarting in 60s"
  else
    fails=$((fails + 1))
    say "exit $rc with NO new checkpoint -- consecutive failure $fails/$MAX_FAILS"
  fi

  if [ $fails -ge $MAX_FAILS ]; then
    say "GIVING UP after $fails failures with no progress. Last 40 log lines:"
    tail -40 "$LOG" | tee -a "$STATUS"
    break
  fi
  sleep 60
done

say "supervisor done"
rm -f "$START_MARK"
