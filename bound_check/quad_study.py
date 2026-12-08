"""Task (2): quadrature dependence of the identity residual ||P_H(omega + D)|| / ||P_H omega|| and of ||D||, e_x, e_y.
AI-written (Claude, 2026-12-07); not verified by the authors.
Run: OMP_NUM_THREADS=2 .venv/bin/python quad_study.py  -> results/quad_study.json, stdout log"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bound_lib as bl  # noqa: E402

S = bl.SIGMA
out = os.path.join(bl.HERE, 'results', 'quad_study.json')
cases = [('c0', 2, 8, 1.0), ('c0', 2, 32, 2.0), ('c0', 2, 16, 3 / S), ('cmax0', 2, 16, 3.75 / S)]
settings = []
for L in (20, 30, 40, 50, 60, 80):
    settings.append(('gauss', 10, L, 1 / 8))
for L in (20, 30, 40, 60):
    settings.append(('mf', 10, L, 1 / 8))
for q in (6, 14, 20):
    settings += [('gauss', q, 40, 1 / 8), ('mf', q, 40, 1 / 8)]
for hq in (1 / 4, 1 / 16):
    settings += [('gauss', 10, 40, hq), ('mf', 10, 40, hq)]
rows = []
print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
for kind, p, n, beta in cases:
    for tail, q, L, hq in settings:
        o = bl.evaluate(kind, p, n, beta, q=q, levels=L, hq=hq, tail=tail, verbose=False)
        o.pop('diag', None)
        rows.append(o)
        print(f"{kind} p={p} n={n} beta={beta:.4f} tail={tail:5s} q={q:2d} L={L:2d} hq={hq:.4f} nq={o['nq1d']} "
              f"idres={o['identity_rel']:.3e} PHom={o['PH_omega']:.12e} PHD={o['PH_D']:.12e} err={o['err']:.12e} "
              f"best={o['best']:.12e} ex={o['ex']:.10e} |D|={o['norm_D']:.10e} bR={o['bR']:.12e} {o['sec']:.0f}s",
              flush=True)
        bl.dump(out, dict(meta=bl.meta(), rows=rows))
