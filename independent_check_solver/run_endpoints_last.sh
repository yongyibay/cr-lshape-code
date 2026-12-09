#!/bin/bash
# Last two final entries at supercritical grading (C^0Q_2 n=128, C^0Q_1 n=256), run in parallel.
set -e
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PYTHON:-python3}
cd "$(dirname "$0")"
run() { echo ">>> $*"; /usr/bin/time -v $PY run_case.py "$@" > "logs/$1.driver.out" 2> >(grep -E "Maximum resident|Elapsed" > "logs/$1.time" ); echo "=== finished $1"; }
run l_c0p2_super_n128 c0 2 128 '1.25*(2+1)/SIGMA' --pert 10 --groups 3 --refine 8 --lowmem &
run m_c0p1_super_n256 c0 1 256 '1.25*(1+1)/SIGMA' --pert 10 --groups 3 --refine 8 --lowmem &
wait
