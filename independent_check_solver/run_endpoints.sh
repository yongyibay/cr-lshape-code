#!/bin/bash
# Recomputation of the final Table 2 entries at strong grading (largest n of each series):
# C^0Q_1 n=256, C^0Q_2 n=128, C^0Q_3 n=64, critical and supercritical grading.
# Memory per run up to about 14 GB (n = 128, 256); four runs at a time, four threads each.
set -e
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PY=${PYTHON:-python3}
cd "$(dirname "$0")"
run() { echo ">>> $*"; /usr/bin/time -v $PY run_case.py "$@" > "logs/$1.driver.out" 2> >(grep -E "Maximum resident|Elapsed" > "logs/$1.time" ); echo "=== finished $1"; }
run h_c0p2_crit_n128  c0 2 128 '(2+1)/SIGMA'      --pert 10 --groups 3 --refine 8 --lowmem &
run i_c0p3_super_n64  c0 3 64  '1.25*(3+1)/SIGMA' --pert 10 --groups 3 --refine 8 --lowmem &
run j_c0p3_crit_n64   c0 3 64  '(3+1)/SIGMA'      --pert 10 --groups 3 --refine 8 --lowmem &
run k_c0p1_crit_n256  c0 1 256 '(1+1)/SIGMA'      --pert 10 --groups 3 --refine 8 --lowmem &
wait
run l_c0p2_super_n128 c0 2 128 '1.25*(2+1)/SIGMA' --pert 10 --groups 3 --refine 8 --lowmem &
run m_c0p1_super_n256 c0 1 256 '1.25*(1+1)/SIGMA' --pert 10 --groups 3 --refine 8 --lowmem &
wait
