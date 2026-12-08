#!/bin/bash
# kills any of this task's python processes (bound_run.py, quad_study.py, xp_check.py) whose RSS exceeds $1 MB
LIM=${1:-2900}
while true; do
  for pid in $(pgrep -f "bound_run.py|quad_study.py|xp_check.py"); do
    r=$(awk '/VmRSS/{print int($2/1024)}' /proc/$pid/status 2>/dev/null)
    if [ -n "$r" ] && [ "$r" -gt "$LIM" ]; then echo "$(date) watchdog: killing $pid (RSS ${r} MB)"; kill $pid; fi
  done
  sleep 1
done
