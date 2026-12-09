#!/bin/bash
# Production runs of the smooth-load test, stages 1-4 (see README.md for the commands to run before and after).
# One Python process per series, sequential; run_series.py skips levels already done.
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
G="./guard.sh logs/production.log --"
$G $PY run_series.py cmax0 3 crit 2 --ns 8,16,32,64,128
$G $PY run_series.py cmax0 3 crit 1 --ns 256 --blk 128
$G $PY run_series.py cmax0 3 crit 2 --ns 256 --blk 128
echo "STAGE1 DONE $(date)" >> logs/production.log
$G $PY run_series.py cmax0 2 crit 1 --ns 8,16,32,64,128
$G $PY run_series.py cmax0 2 crit 2 --ns 8,16,32,64,128
$G $PY run_series.py c0 1 uniform 1 --ns 8,16,32,64,128 --assembled_max 64
$G $PY run_series.py cmax0 2 uniform 1 --ns 8,16,32,64,128 --assembled_max 64
$G $PY run_series.py cmax0 2 uniform 2 --ns 8,16,32,64,128 --assembled_max 64
$G $PY run_series.py c0 2 crit 1 --ns 4,8,16,32,64
$G $PY run_series.py c0 2 crit 2 --ns 4,8,16,32,64
$G $PY run_series.py c0 1 crit 1 --ns 8,16,32,64,128
$G $PY run_series.py c0 1 crit 2 --ns 8,16,32,64,128 --assembled_max 8
$G $PY run_series.py cmax0 3 super 1 --ns 8,16,32,64,128
$G $PY run_series.py cmax0 3 super 2 --ns 8,16,32,64,128
$G $PY run_series.py cmax0 2 super 1 --ns 8,16,32,64,128
$G $PY run_series.py cmax0 2 super 2 --ns 8,16,32,64,128
echo "STAGE2 DONE $(date)" >> logs/production.log
$G $PY run_series.py c0 2 super 1 --ns 4,8,16,32,64
$G $PY run_series.py c0 2 super 2 --ns 4,8,16,32,64
$G $PY run_series.py c0 1 super 1 --ns 8,16,32,64,128
$G $PY run_series.py c0 1 super 2 --ns 8,16,32,64,128
$G $PY run_series.py cmax0 3 uniform 1 --ns 8,16,32,64 --assembled_max 32
$G $PY run_series.py c0 2 uniform 1 --ns 4,8,16,32,64 --assembled_max 32
echo "STAGE3 DONE $(date)" >> logs/production.log
$G $PY run_series.py cmax0 2 crit 1 --ns 256 --blk 128
$G $PY run_series.py cmax0 2 crit 2 --ns 256 --blk 128
$G $PY run_series.py c0 2 crit 2 --ns 128 --blk 128
$G $PY run_series.py c0 1 crit 2 --ns 256 --blk 128
echo "STAGE4 DONE $(date)" >> logs/production.log
