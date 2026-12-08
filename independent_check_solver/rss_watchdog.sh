#!/bin/bash
# kills any run_case.py / mode_wrapper.py process whose RSS exceeds $1 MB (project limit 3 GB per process)
LIM=${1:-2950}
while true; do
  for pid in $(pgrep -f "run_case.py|mode_wrapper.py"); do
    r=$(awk '/VmRSS/{print int($2/1024)}' /proc/$pid/status 2>/dev/null)
    if [ -n "$r" ] && [ "$r" -gt "$LIM" ]; then echo "watchdog: killing $pid (RSS ${r} MB)"; kill $pid; fi
  done
  sleep 1
done
