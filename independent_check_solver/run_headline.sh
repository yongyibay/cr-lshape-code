#!/bin/bash
# Recomputation of two strongly graded C^0 cases
# that enter the Table 2 rates at the largest n (e_{n/2}): C^0Q_2, beta=3/sigma, n=64 and C^0Q_1, beta=2/sigma, n=128.
# The final entries C^0Q_2 n=128 and C^0Q_3 n=64 need about 6.5 GB and 3.5 GB here, above the 3 GB per-process limit used here.
set -e
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${PYTHON:-python3}
cd "$(dirname "$0")"
run() { echo ">>> $*"; /usr/bin/time -v $PY run_case.py "$@" 2> >(grep -E "Maximum resident|Elapsed" >&2); }
./rss_watchdog.sh 2950 & WD=$!
trap 'kill $WD 2>/dev/null || true' EXIT
run f_c0p2_crit_n64  c0 2 64  '(2+1)/SIGMA' --pert 10 --groups 3 --refine 8 --lowmem
run g_c0p1_crit_n128 c0 1 128 '(1+1)/SIGMA' --pert 10 --groups 3 --refine 8 --lowmem
