#!/bin/bash
# Final stage (replaces the waiting queue3.sh/queue4.sh, which were stopped before they started any run, to fit
# the wall-time budget): waits for queue2.sh, then C0Q2 critical beta_c = 1 at n = 128 and the C2-cubic
# supercritical beta_c = 1 series at n = 256.  Written by an AI agent (Claude, 2026-12-07).
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
G="./guard.sh logs/production.log --"
while kill -0 $(cat logs/queue2.pid) 2>/dev/null; do sleep 10; done
$G $PY run_series.py c0 2 crit 1 --ns 128 --blk 128
$G $PY run_series.py cmax0 3 super 1 --ns 256 --blk 128
echo "STAGE5 DONE $(date)" >> logs/production.log
