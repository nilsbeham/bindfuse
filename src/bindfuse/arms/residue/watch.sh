#!/bin/bash
# watch.sh -- follow the live training output, from the START of the run.
#
#   ./watch.sh        live stream, noise filtered out   (Ctrl-C to stop)
#   ./watch.sh -a     live stream, absolutely everything
#
# Why not plain `tail -f`: the supervisor opens a NEW log file every time it
# restarts the trainer, and `tail -f` keeps following the old one -- which then
# goes silent forever and looks exactly like a hung run. This re-checks which
# log is newest every 20s and hands over when one appears.
#
# Filtering is a DENYLIST, not an allowlist: multi-line validation blocks pass
# through intact, and an unfamiliar error is never silently dropped.
set -u
R="$(cd "$(dirname "$0")" && pwd)"
cd "$R"

ALL=0
[ "${1:-}" = "-a" ] && ALL=1

NOISE='UserWarning|warnings.warn|^  return fn|^  rank_zero_warn|site-packages/|^wandb: (-|\\|/|Waiting|Using|Currently|Run |Tracking|Syncing|Find logs|WARNING Saving)|^ *$'

follow() {
  if [ "$ALL" -eq 1 ]; then
    tail -n +1 -f "$1"
  else
    tail -n +1 -f "$1" | grep -E --line-buffered -v "$NOISE"
  fi
}

CUR=""; PID=""
cleanup() { [ -n "$PID" ] && { kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null; }; echo; exit 0; }
trap cleanup INT TERM

while :; do
  NEW="$(ls -t logs/residue_*_2*.log 2>/dev/null | head -1)"
  if [ -z "$NEW" ]; then
    echo "  no training log yet -- waiting"; sleep 20; continue
  fi
  if [ "$NEW" != "$CUR" ]; then
    [ -n "$PID" ] && { kill "$PID" 2>/dev/null; wait "$PID" 2>/dev/null; echo; }
    printf '===== following %s =====\n' "$NEW"
    follow "$NEW" & PID=$!
    CUR="$NEW"
  fi
  sleep 20
done
