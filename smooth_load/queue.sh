#!/bin/bash
# Production queue of the smooth-load test, one Python process per series, sequential (one heavy process at a time).
# Phase 1: all series up to the cheap levels; phase 2: the finest levels in priority order.
# run_series.py resumes: levels already in results/<series>.json are skipped (the pilot levels are kept).
# Written by an AI agent (Claude, 2026-12-07).
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
G="./guard.sh logs/production.log --"
# ---- phase 1
for bc in 1 2; do for lab in crit super; do
  $G $PY run_series.py cmax0 3 $lab $bc --ns 8,16,32,64,128
  $G $PY run_series.py cmax0 2 $lab $bc --ns 8,16,32,64,128
  $G $PY run_series.py c0 2 $lab $bc --ns 4,8,16,32,64
  $G $PY run_series.py c0 1 $lab $bc --ns 8,16,32,64,128 --assembled_max 8
done; done
$G $PY run_series.py cmax0 2 uniform 1 --ns 8,16,32,64,128 --assembled_max 64
$G $PY run_series.py cmax0 2 uniform 2 --ns 8,16,32,64,128 --assembled_max 64
$G $PY run_series.py c0 1 uniform 1 --ns 8,16,32,64,128 --assembled_max 64
$G $PY run_series.py c0 2 uniform 1 --ns 4,8,16,32,64 --assembled_max 32
$G $PY run_series.py cmax0 3 uniform 1 --ns 8,16,32,64,128 --assembled_max 64
echo "PHASE1 DONE $(date)" >> logs/production.log
# ---- phase 2 (finest levels, priority order)
$G $PY run_series.py cmax0 3 crit 1 --ns 256 --blk 128
$G $PY run_series.py cmax0 3 crit 2 --ns 256 --blk 128
$G $PY run_series.py cmax0 2 crit 1 --ns 256 --blk 128
$G $PY run_series.py cmax0 2 crit 2 --ns 256 --blk 128
$G $PY run_series.py c0 2 crit 1 --ns 128 --blk 128
$G $PY run_series.py c0 2 crit 2 --ns 128 --blk 128
$G $PY run_series.py c0 1 crit 1 --ns 256 --blk 128
$G $PY run_series.py cmax0 3 super 1 --ns 256 --blk 128
$G $PY run_series.py cmax0 3 super 2 --ns 256 --blk 128
$G $PY run_series.py c0 1 crit 2 --ns 256 --blk 128
$G $PY run_series.py cmax0 2 super 1 --ns 256 --blk 128
$G $PY run_series.py cmax0 2 super 2 --ns 256 --blk 128
echo "PHASE2 DONE $(date)" >> logs/production.log
