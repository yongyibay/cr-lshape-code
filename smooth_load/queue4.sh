#!/bin/bash
# Stage 6 (optional, added while stage 4 ran): waits for queue3.sh, then the finest level of the p = 3
# supercritical series.  To be stopped if it would exceed the task's wall-time budget.
# Written by an AI agent (Claude, 2026-12-07).
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
G="./guard.sh logs/production.log --"
while kill -0 $(cat logs/queue3.pid) 2>/dev/null; do sleep 10; done
$G $PY run_series.py cmax0 3 super 2 --ns 256 --blk 128
$G $PY run_series.py cmax0 3 super 1 --ns 256 --blk 128
echo "STAGE6 DONE $(date)" >> logs/production.log
