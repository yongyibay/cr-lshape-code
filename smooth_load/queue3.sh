#!/bin/bash
# Stage 5 (added after stage 2 finished early): waits for queue2.sh to exit, then two more finest levels.
# Written by an AI agent (Claude, 2026-12-07).
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
G="./guard.sh logs/production.log --"
while kill -0 $(cat logs/queue2.pid) 2>/dev/null; do sleep 10; done
$G $PY run_series.py c0 2 crit 1 --ns 128 --blk 128
$G $PY run_series.py c0 1 crit 1 --ns 256 --blk 128
echo "STAGE5 DONE $(date)" >> logs/production.log
