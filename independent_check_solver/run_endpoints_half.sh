#!/bin/bash
# The e_{n/2} entries of the Table 2 rates at strong grading not covered by the earlier cases
# (C^0Q_1 supercritical n=128, C^0Q_2 supercritical n=64, C^0Q_3 critical and supercritical n=32).
set -e
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${PYTHON:-python3}
cd "$(dirname "$0")"
run() { echo ">>> $*"; /usr/bin/time -v $PY run_case.py "$@" > "logs/$1.driver.out" 2> >(grep -E "Maximum resident|Elapsed" > "logs/$1.time" ); echo "=== finished $1"; }
run n_c0p1_super_n128 c0 1 128 '1.25*(1+1)/SIGMA' --pert 10 --groups 3 --refine 8 --lowmem &
run o_c0p2_super_n64  c0 2 64  '1.25*(2+1)/SIGMA' --pert 10 --groups 3 --refine 8 --lowmem &
run q_c0p3_crit_n32   c0 3 32  '(3+1)/SIGMA'      --pert 10 --groups 3 --refine 8 --lowmem &
run r_c0p3_super_n32  c0 3 32  '1.25*(3+1)/SIGMA' --pert 10 --groups 3 --refine 8 --lowmem &
wait
