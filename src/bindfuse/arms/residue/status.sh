#!/bin/bash
# status.sh -- one command to see where the residue fine-tune is.
#
#   ./status.sh          snapshot
#   ./status.sh -f       refresh every 60s until Ctrl-C
#
# Reads ALL residue_shrink_2*.log files, not just the newest. That matters: a
# continuation opens a NEW log, and for the first ~53 minutes it holds no
# validation block at all, so grepping only the newest file prints nothing and
# looks like something broke.
set -u
R="$(cd "$(dirname "$0")" && pwd)"
cd "$R"

show() {
  printf '\n===== residue fine-tune =====  %s\n\n' "$(date '+%F %H:%M:%S')"

  if pgrep -f trainv2.py >/dev/null; then
    echo "  trainer     RUNNING (pid $(pgrep -f trainv2.py | head -1))"
  else
    echo "  trainer     NOT RUNNING"
  fi
  if pgrep -f supervise_residue.sh >/dev/null; then
    echo "  supervisor  alive -- restarts the trainer if it dies"
  else
    echo "  supervisor  not running"
  fi

  local logs L
  logs=$(ls -t logs/residue_shrink_2*.log 2>/dev/null)
  [ -n "$logs" ] || { echo "  no logs yet"; return; }
  L=$(echo "$logs" | head -1)
  echo "  log         $L"
  echo
  echo "  --- where it is right now ---"
  # $logs is newest-first (ls -t), so `tail -1` on the concatenation would
  # return the OLDEST log's last line. Read the newest file only.
  grep -hE '^epoch ' "$L" 2>/dev/null | tail -1 | sed 's/^/  /'
  grep -hE '^epoch ' "$L" >/dev/null 2>&1 || echo "  (this log has no step lines yet -- just resumed)"
  echo
  echo "  --- validation history + checkpoint for each epoch ---"
  # list_checkpoints.py, not parse_progress.py: the latter globs every log in
  # the tree, so once a second run exists it prints the OTHER run's history
  # under this run's heading. list_checkpoints matches logs to the run by wandb
  # run id, and also shows which epochs have weights on disk.
  env/bin/python harness/tools/list_checkpoints.py
  echo
  echo "  v2 val, 997 rows.  Two reference points, both measured 2026-08-24:"
  echo "    stock weights   overall r +0.0808   within r +0.0828   MAE 1.3430   <- the bar to beat"
  echo "    shrink init     overall r +0.1459   within r +0.2026   MAE 1.2933   <- where THIS run started"
  echo "  The shrink-init row is a NEAR-CONSTANT predictor (spread 0.00065 of the"
  echo "  labels, R2 -0.024) -- its numbers flatter it. Judge within_r against 0.203."
  echo "  primary metric = overall r     (spread <25% would mean the model is collapsing)"
  echo "  per-batch OOM skips: $(grep -hc 'out of memory' $logs 2>/dev/null | paste -sd+ - | bc)"
  echo
}

if [ "${1:-}" = "-f" ]; then
  while :; do clear; show; sleep 60; done
else
  show
fi
