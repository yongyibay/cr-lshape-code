#!/usr/bin/env python
"""Best approximation of the convex-corner part alone, to large n (supplement to experiment 1).

w = A omega_c, omega_c = -Delta(chi(r_c) Re(r_c^{1+lam} Phi_lam)) is supported in [-1,-0.4]^2, inside the square
Q = [-1,0]^2 (quadrant of Omega).  The restriction of V_h to Q is S_Q (x) S_Q, S_Q the univariate spline space on
[-1,0] (clamped at both ends: at 0 the space is C^0).  We compute the exact L2(Q) best approximation P w in
S_Q (x) S_Q, c = Gx^{-1} b Gy^{-1}, and
    ||w - P w||_Q^2 = ||w - P w||_D^2 + ||P w||_{Q \\ D}^2,  D = [-1,-0.4]^2,
the first by tensor Gauss quadrature on D (geometric toward -1), the second exactly from univariate Gram matrices
on [-0.4, 0] (no cancellation).  This is a lower bound for inf_{v in V_h} ||w - v||_Omega and equal to it up to the
exponentially small influence of the lines x = 0, y = 0; the comparison with the full computation at n <= 256 is
in REPORT.md.  Cheap: allows n up to 4096.  AI-written (Claude, 2026-12-06); not verified by the authors.
Output: results/proxy_tensor.json, logs/proxy_tensor.log."""
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

cr = C.cr
A = 1.0
XD = -1 + C.R1          # D = [-1, XD]^2


def space(kind, p, n, beta, bc):
    t = C.half_breakpoints(n, beta, bc)
    b = -t[::-1] + 0.0                         # breakpoints of [-1, 0]
    mult = p if kind == 'c0' else 1
    T = np.concatenate([np.full(p + 1, -1.0), np.repeat(b[1:-1], mult), np.full(p + 1, 0.0)])
    return b, T


def gram(b, T, p, lo, hi):
    """exact Gram matrix of the B-splines over [lo, hi] (breakpoints b, lo/hi inserted)"""
    nb = len(T) - p - 1
    g, w = np.polynomial.legendre.leggauss(p + 2)
    pts = np.unique(np.concatenate([b[(b > lo) & (b < hi)], [lo, hi]]))
    X = (pts[:-1, None] + 0.5 * (np.diff(pts))[:, None] * (g + 1)).ravel()
    W = (0.5 * np.diff(pts)[:, None] * w).ravel()
    B, _ = cr.bs_eval(T, p, X)
    return (B.T * W) @ B if nb else None


def rule_D(b, q=8, levels=24, hq=1 / 64):
    """1D rule on [-1, XD]: mesh cells cut at XD, subdivided to width <= hq, the cell at -1 geometrically to -1"""
    g, w = np.polynomial.legendre.leggauss(q)
    pts = np.unique(np.concatenate([b[(b > -1) & (b < XD)], [-1.0, XD]]))
    X, W = [], []
    for k, (a, c) in enumerate(zip(pts[:-1], pts[1:])):
        sub = [a, c]
        if k == 0:
            L = c - a
            sub = [a] + [a + L * 0.5 ** j for j in range(levels, -1, -1)]
        for s0, s1 in zip(sub[:-1], sub[1:]):
            m = max(1, int(np.ceil((s1 - s0) / hq - 1e-12)))
            e = np.linspace(s0, s1, m + 1)
            for e0, e1 in zip(e[:-1], e[1:]):
                X.append(e0 + 0.5 * (e1 - e0) * (g + 1))
                W.append(0.5 * (e1 - e0) * w)
    return np.concatenate(X), np.concatenate(W)


def best_convex(kind, p, n, beta, bc, q=8):
    t0 = time.time()
    b, T = space(kind, p, n, beta, bc)
    G = gram(b, T, p, -1.0, 0.0)
    GD = gram(b, T, p, -1.0, XD)
    GO = gram(b, T, p, XD, 0.0)
    X, W = rule_D(b, q)
    B, _ = cr.bs_eval(T, p, X)
    nq = len(X)
    rows = max(1, int(4e5 // nq))
    # load b_ij = int_D w B_i(x) B_j(y)
    L = np.zeros((B.shape[1], B.shape[1]))
    for i0 in range(0, nq, rows):
        sl = slice(i0, min(i0 + rows, nq))
        XX, YY = np.meshgrid(X[sl], X, indexing='ij')
        F = A * C.convex_fields(XX, YY, ('omega',))['omega']
        L += B[sl].T @ (F * W[sl, None] * W[None, :]) @ B
    dg = 1 / np.sqrt(np.diag(G))
    cho = sla.cho_factor(dg[:, None] * G * dg[None, :])
    solve = lambda R: dg[:, None] * sla.cho_solve(cho, dg[:, None] * R)
    Cc = solve(solve(L).T).T                    # Gx^{-1} L Gy^{-1}  (G symmetric)
    eD = eDisk = nw2 = 0.0
    CB = Cc @ B.T
    for i0 in range(0, nq, rows):
        sl = slice(i0, min(i0 + rows, nq))
        XX, YY = np.meshgrid(X[sl], X, indexing='ij')
        F = A * C.convex_fields(XX, YY, ('omega',))['omega']
        E2 = (F - B[sl] @ CB) ** 2
        Wt = W[sl, None] * W[None, :]
        eD += np.sum(E2 * Wt)
        eDisk += np.sum(E2 * Wt * (np.hypot(XX + 1, YY + 1) < 0.25))
        nw2 += np.sum(F ** 2 * Wt)
    out2 = np.trace(Cc.T @ GO @ Cc @ G) + np.trace(Cc.T @ GD @ Cc @ GO)
    err = np.sqrt(eD + out2)
    return dict(kind=kind, p=p, n=n, beta=beta, beta_c=bc, best=float(err), best_D=float(np.sqrt(eD)),
                best_outside=float(np.sqrt(max(out2, 0))), best_diskc=float(np.sqrt(eDisk)), norm=float(np.sqrt(nw2)),
                nq=nq, sec=time.time() - t0)


if __name__ == '__main__':
    print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), 'OMP', os.environ.get('OMP_NUM_THREADS'), flush=True)
    C.install('exp1', A=A)
    res = dict(meta=C.meta(), series=[])
    for kind, p in (('cmax0', 2), ('cmax0', 3), ('c0', 2), ('c0', 3)):
        ns = [8, 16, 32, 64, 128, 256, 512, 1024] + ([2048] if kind == 'cmax0' else [])
        beta = 1.25 * (p + 1) / C.SIGMA
        for bc in (1.0, (p + 1) / C.KAPPA, 2.0):
            rows = []
            for n in ns:
                o = best_convex(kind, p, n, beta, bc)
                if rows:
                    o['rate'] = float(np.log2(rows[-1]['best'] / o['best']))
                    o['rate_diskc'] = float(np.log2(rows[-1]['best_diskc'] / o['best_diskc']))
                rows.append(o)
                print(f"{kind} p={p} beta={beta:.3f} bc={bc:.4f} n={n:5d}: best={o['best']:.4e} (D {o['best_D']:.3e}, "
                      f"outside {o['best_outside']:.1e}) diskc={o['best_diskc']:.3e} "
                      + (f"rate={o['rate']:.3f} rate_diskc={o['rate_diskc']:.3f}" if 'rate' in o else '')
                      + f" nq={o['nq']} {o['sec']:.1f}s", flush=True)
                res['series'].append(dict(kind=kind, p=p, beta=beta, beta_c=bc, rows=rows)) if n == ns[0] else None
                with open(os.path.join(C.HERE, 'results', 'proxy_tensor.json'), 'w') as fh:
                    json.dump(res, fh, indent=1)
