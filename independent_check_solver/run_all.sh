#!/bin/bash
# Exact commands used for the reference comparison (sequential, one heavy process at a time).
#   ./run_all.sh        all cases;   ./run_all.sh ad   cases (a)-(d) only;   ./run_all.sh e   case (e) only
set -e
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${PYTHON:-python3}
cd "$(dirname "$0")"
run() { echo ">>> $*"; /usr/bin/time -v $PY run_case.py "$@" 2> >(grep -E "Maximum resident|Elapsed" >&2); }
if [ "$1" != "e" ]; then
run a_c0p2_b2_n16       c0    2 16  '2.0'               --saddle --pert 10 --variants double,f128,pert:1e-26 --quadstudy
run b_c0p2_super_n16    c0    2 16  '1.25*(2+1)/SIGMA'  --saddle --pert 10 --variants double,f128,pert:1e-26,pert:1e-22 --quadstudy
run b_c0p2_super_n32    c0    2 32  '1.25*(2+1)/SIGMA'  --saddle --pert 10 --variants double,f128,pert:1e-26,pert:1e-22 --quadstudy
run c_c0p3_super_n16    c0    3 16  '1.25*(3+1)/SIGMA'  --saddle --pert 10 --variants double,f128,pert:1e-26,pert:1e-22 --quadstudy
run d_cmax0p3_crit_n32  cmax0 3 32  '(3+1)/SIGMA'       --saddle --pert 10 --variants double,pert:1e-26,pert:1e-22
run d_cmax0p3_crit_n64  cmax0 3 64  '(3+1)/SIGMA'       --pert 10 --groups 3 --variants pert:1e-26,pert:1e-22 --quadstudy
run d_cmax0p3_super_n64 cmax0 3 64  '1.25*(3+1)/SIGMA'  --pert 10 --groups 3 --variants pert:1e-26
fi
if [ "$1" != "ad" ]; then
# (e) the 'n.r.' row cmax0 p=3 beta=1.25*4/sigma n=128: low-memory mode, under the RSS watchdog
./rss_watchdog.sh 2950 & WD=$!
run e_cmax0p3_super_n128 cmax0 3 128 '1.25*(3+1)/SIGMA' --pert 10 --groups 3 --refine 8 --lowmem
kill $WD 2>/dev/null || true
fi
