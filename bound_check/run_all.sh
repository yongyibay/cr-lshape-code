#!/bin/bash
# production sequence of bound_run.py; one process at a time; watchdog.sh must be running
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${PYTHON:-python3}
for st in small n128 n256; do
  $PY bound_run.py $st --tail mf --levels 50 >> logs/bound_mf.log 2>&1
done
