#!/bin/bash
# Final stage of the smooth-load production runs, after queue2.sh: C0Q2 critical beta_c = 1 at n = 128 and the
# C2-cubic supercritical beta_c = 1 series at n = 256.
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
G="./guard.sh logs/production.log --"
$G $PY run_series.py c0 2 crit 1 --ns 128 --blk 128
$G $PY run_series.py cmax0 3 super 1 --ns 256 --blk 128
echo "STAGE5 DONE $(date)" >> logs/production.log
