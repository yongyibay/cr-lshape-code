#!/bin/bash
# guard.sh LOG -- CMD...: run CMD with OMP/OPENBLAS/MKL_NUM_THREADS=2, stdout+stderr appended to LOG, poll the RSS
# every 2 s and kill the process above GUARD_MAX_KB kB (default 2900000, which limits a run to 3 GB resident memory;
# the locally graded runs used 3900000 with at most three processes); records the peak RSS.
# (copy of ../smooth_load/guard.sh)
LOG=$1; shift; shift
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
"$@" >> "$LOG" 2>&1 &
PID=$!
PEAK=0
MAXKB=${GUARD_MAX_KB:-2900000}
while kill -0 $PID 2>/dev/null; do
  RSS=$(awk '/VmRSS/{print $2}' /proc/$PID/status 2>/dev/null)
  RSS=${RSS:-0}
  [ "$RSS" -gt "$PEAK" ] && PEAK=$RSS
  if [ "$RSS" -gt "$MAXKB" ]; then kill $PID; echo "GUARD: killed at RSS ${RSS} kB" >> "$LOG"; fi
  sleep 2
done
wait $PID; ST=$?
echo "GUARD: exit status $ST, peak RSS (2 s polling) ${PEAK} kB" >> "$LOG"
