"""Recomputation of the 24 cases of the manuscript's bound check (scripts/results_bound.json: C^0 Q_p, p = 1, 2,
beta = 1, 2, 3, n = 4..32) with the corrected quadrature (moment-fitted innermost subcell, 50 levels) and with the
original rule (tail='gauss', 40 levels; reproduces results_bound.json), constant 4 and the intermediate bound.
AI-written (Claude, 2026-12-07); not verified by the authors.
Run: OMP_NUM_THREADS=2 .venv/bin/python bound_old.py -> results/bound_old.json"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bound_lib as bl  # noqa: E402

out = os.path.join(bl.HERE, 'results', 'bound_old.json')
rows = []
print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
for tail, L in (('mf', 50), ('gauss', 40)):
    for p in (1, 2):
        for beta in (1.0, 2.0, 3.0):
            for n in (4, 8, 16, 32):
                o = bl.evaluate('c0', p, n, beta, levels=L, tail=tail, verbose=False)
                o.pop('diag', None)
                rows.append(o)
                print(bl.fmt(o), flush=True)
                bl.dump(out, dict(meta=bl.meta(), rows=rows))
