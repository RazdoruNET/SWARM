#!/usr/bin/env bash
# Wait for the 4-hour training cycle to finish, then record every
# scenario x location training video (one clip per condition variation).
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CYCLE_PID="${1:-}"
OUT="$ROOT/sim/recordings/all"
mkdir -p "$OUT/logs"
LOG="$OUT/batch.log"
echo "[watcher] started $(date '+%Y-%m-%d %H:%M:%S'); waiting for cycle pid=${CYCLE_PID:-none}" >> "$LOG"
if [ -n "$CYCLE_PID" ]; then
  while kill -0 "$CYCLE_PID" 2>/dev/null; do sleep 30; done
fi
echo "[watcher] training cycle stopped $(date '+%Y-%m-%d %H:%M:%S'); starting all-video recording" >> "$LOG"
cd "$ROOT"
"$ROOT/.venv/bin/python" -u tools/record_all_training_videos.py \
  --workers 4 --duration 30 --size 1600x900 --fps 20 --out-dir "$OUT" >> "$LOG" 2>&1
RC=$?
echo "[watcher] recording finished rc=$RC $(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
echo "$RC" > "$OUT/done.rc"
exit "$RC"
