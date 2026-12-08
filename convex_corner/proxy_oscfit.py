#!/usr/bin/env python
"""Local rate at the convex corner with the log-periodic modulation removed (supplement to experiment 1).

Near c the mesh with beta_c = 1 is locally uniform (cell width ~ beta/n), and omega_c = Re(r^{lam-1} Theta_c) for
r_c < 0.3.  Scaling gives, once the singular term dominates the error in B(c, 1/4),
    E(n)^2 = n^{-2 s} (a + b cos(2 tau ln n) + c sin(2 tau ln n)),   s = kappa,
because Re(e^{i alpha} W) depends linearly on (cos alpha, sin alpha), alpha = -tau ln n + const, so the squared
error is a quadratic form in them (period pi in alpha, i.e. 4.05 mesh doublings).  Two-point rates log2(E(n/2)/E(n))
therefore oscillate about s.  We compute the disk error of the tensor L2 best approximation (proxy_tensor.py) at
n = 512 * 2^(k/4), k = 0..8, and fit s, a, b, c (linear least squares in a, b, c for each s on a fine grid).
beta_c = 2 is fitted the same way for comparison (there the singular part is not dominant; the fit gives ~ p+1).
AI-written (Claude, 2026-12-06); not verified by the authors.  Output: results/proxy_oscfit.json, logs/proxy_oscfit.log"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import proxy_tensor as PT  # noqa: E402


def fit(ns, E):
    ln = np.log(np.asarray(ns, float))
    y = np.asarray(E) ** 2
    best = None
    for s in np.arange(1.5, 6.0, 0.0005):
        M = np.stack([np.ones_like(ln), np.cos(2 * C.TAU * ln), np.sin(2 * C.TAU * ln)], 1) * np.exp(-2 * s * ln)[:, None]
        # relative least squares (weights 1/y)
        coef, *_ = np.linalg.lstsq(M / y[:, None], np.ones_like(y), rcond=None)
        res = np.linalg.norm(M @ coef / y - 1)
        if best is None or res < best[0]:
            best = (res, s, coef)
    res, s, coef = best
    return dict(s=float(s), a=float(coef[0]), b=float(coef[1]), c=float(coef[2]), rel_resid=float(res),
                modulation=float(np.hypot(coef[1], coef[2]) / coef[0]))


if __name__ == '__main__':
    print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), 'OMP', os.environ.get('OMP_NUM_THREADS'), flush=True)
    C.install('exp1', A=1.0)
    ns = [int(round(512 * 2 ** (k / 4))) for k in range(9)]
    out = []
    for kind, p, bcs in (('c0', 2, (1.0, 2.0)), ('cmax0', 2, (1.0, 2.0)), ('cmax0', 3, (1.0,)), ('c0', 3, (1.0,))):
        beta = 1.25 * (p + 1) / C.SIGMA
        for bc in bcs:
            nn = [n for n in ns if not (kind == 'c0' and p == 3 and n > 1024)]
            rows = [PT.best_convex(kind, p, n, beta, bc) for n in nn]
            Ed = [r['best_diskc'] for r in rows]
            Eg = [r['best'] for r in rows]
            fd, fg = fit(nn, Ed), fit(nn, Eg)
            two = [float(np.log(Ed[i - 1] / Ed[i]) / np.log(nn[i] / nn[i - 1])) for i in range(1, len(nn))]
            print(f"{kind} p={p} beta={beta:.3f} bc={bc:g} n={nn[0]}..{nn[-1]}: disk B(c,1/4): fitted s={fd['s']:.3f} "
                  f"(modulation {fd['modulation']:.2f}, rel resid {fd['rel_resid']:.1e}); local two-point rates "
                  f"{', '.join(f'{x:.2f}' for x in two)}; global error: fitted s={fg['s']:.3f} "
                  f"(rel resid {fg['rel_resid']:.1e})", flush=True)
            out.append(dict(kind=kind, p=p, beta=beta, beta_c=bc, ns=nn, best_diskc=Ed, best=Eg, fit_disk=fd,
                            fit_global=fg, rates_disk=two))
            json.dump(out, open(os.path.join(C.HERE, 'results', 'proxy_oscfit.json'), 'w'), indent=1)
