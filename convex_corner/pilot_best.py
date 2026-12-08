#!/usr/bin/env python
"""Pilot (used to fix the amplitude A): L2 best approximation in V_h of the two parts of omega separately, the
re-entrant part -Delta(S_1 b) and the convex part -Delta(chi Re(r_c^{1+lam} Phi)) with amplitude 1, on the
(beta, beta_c) meshes of experiment 1.  No CR solve.  AI-written (Claude, 2026-12-06).
Output: results/pilot_best.json, logs/pilot_best.log."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

cr = C.cr
C.install('exp1', A=1.0)
rows = []
plan = [('cmax0', 2, (8, 16, 32, 64, 128)), ('cmax0', 3, (8, 16, 32, 64, 128)), ('c0', 2, (8, 16, 32, 64)),
        ('c0', 3, (8, 16, 32))]
fr = lambda XX, YY: C.ORIG['fields'](XX, YY, ('omega',))['omega']
fc = lambda XX, YY: C.convex_fields(XX, YY, ('omega',))['omega']
for kind, p, ns in plan:
    beta = 1.25 * (p + 1) / C.SIGMA
    for bc in (1.0, 2.0):
        prev = None
        for n in ns:
            t0 = time.time()
            d = cr.Disc2D(kind, p, n, (beta, bc))
            Lp = C.parts_loads(d, ('reent', 'convex'))
            o = dict(kind=kind, p=p, beta=beta, beta_c=bc, n=n, nV=d.nV)
            for k, fn in (('reent', fr), ('convex', fc)):
                e = C.errors3(d, d.mass_solve(Lp[k]), None, part=fn)
                o[k] = e[0]
                o[k + '_diskc'] = e[2]
                o[k + '_disk0'] = e[1]
                o['norm_' + k] = e[3]
            s = ''
            if prev:
                s = (f" rates: reent {np.log2(prev['reent'] / o['reent']):.2f} convex "
                     f"{np.log2(prev['convex'] / o['convex']):.2f}")
            print(f"{kind} p={p} beta={beta:.3f} bc={bc:g} n={n:3d}: best reent {o['reent']:.3e} "
                  f"best convex(A=1) {o['convex']:.3e} (diskc {o['convex_diskc']:.2e}) ratio "
                  f"{o['reent'] / o['convex']:.1f}{s} {time.time() - t0:.0f}s", flush=True)
            prev = o
            rows.append(o)
            json.dump(rows, open(os.path.join(C.HERE, 'results', 'pilot_best.json'), 'w'), indent=1)
