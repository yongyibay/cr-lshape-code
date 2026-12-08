#!/bin/bash
# Rebuild the tables and the audit from the stored results (no omega_h computation). AI agent, 2026-12-07.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p logs
for s in make_convex_table make_supp_table; do
  /usr/bin/time -f "$s: %e s, max RSS %M KB" $PY $s.py > logs/$s.log 2>> logs/time.log
done
