"""Task (2), algebraic part on strongly graded meshes: repeat selected cases with the 1e-15 perturbation of all
double-precision data (mode solver data, mass matrix, loads of f, omega and D) and record the change of omega_h,
||P_H D|| and of the identity residual ||P_H(omega + D)||.  AI-written (Claude, 2026-12-07); not verified by the authors.
Run: OMP_NUM_THREADS=2 .venv/bin/python pert_check.py -> results/pert_check.json"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bound_lib as bl  # noqa: E402

S = bl.SIGMA
out = os.path.join(bl.HERE, 'results', 'pert_check.json')
rows = []
print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
cases = [('c0', 3, n, f * 4 / S) for n in (8, 16, 32) for f in (1.0, 1.25)]
cases += [('c0', 2, 32, f * 3 / S) for f in (1.0, 1.25)] + [('cmax0', 2, 32, f * 3 / S) for f in (1.0, 1.25)]
for kind, p, n, beta in cases:
    o = bl.evaluate(kind, p, n, beta, levels=50, tail='mf', verbose=False, pert=True)
    o.pop('diag', None)
    rows.append(o)
    print(f"{kind} p={p} n={n} beta={beta:.4f} condG={o['pert_cond_G']:.1e} idres={o['identity_rel']:.2e} "
          f"pert_idres={o['pert_identity_rel']:.2e} unc/err={o['pert_unc_over_err']:.1e} "
          f"PHD rel change={o['pert_PHD_rel_change']:.1e} {o['sec']:.0f}s", flush=True)
    bl.dump(out, dict(meta=bl.meta(), rows=rows))
