#!/bin/bash
# supplementary stronger gradings (beta = 4 and the critical beta = (p+1)/sigma), n <= 64, started after main finishes
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
while pgrep -f "c1lines.py main --nmax 128" > /dev/null; do sleep 20; done
bash guard.sh logs/supp_p2.log -- $PY c1lines.py main --ps 2 --betas 4,5.509806 --nmax 64 --mode --out supp.json
bash guard.sh logs/supp_p3.log -- $PY c1lines.py main --ps 3 --betas 4,7.346408 --nmax 64 --mode --out supp.json --resume
