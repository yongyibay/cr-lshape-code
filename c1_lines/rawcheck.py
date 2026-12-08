#!/usr/bin/env python
"""Second route for the C^{p-1}-across spaces (small n, dense): raw B-spline basis (no rotation), Psi_h as the
numerical null space (SVD) of the boundary-trace sampling matrix, plain dense saddle-point solve.  Compares
omega_h and the error with c1lines.run_case (rotated basis + Disc2D assembled P_H solver).
AI-written (Claude, 2026-12-07); shares the field/quadrature/B-spline helpers of scripts/cr_lshape_numerics.py
but not the dof construction, assembly or solver of c1lines.py.  Not verified by the authors."""
import os
import sys

import numpy as np
from scipy.interpolate import BSpline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c1lines as c1  # noqa: E402
cr = c1.cr


def raw_solve(p, n, beta):
    b = cr.breakpoints(n, beta)
    T = np.concatenate([np.full(p + 1, b[0]), b[1:-1], np.full(p + 1, b[-1])])
    nb = len(T) - p - 1
    lo = T[:nb]
    # 1D matrices per side, Gauss p+2 per cell
    g, wg = np.polynomial.legendre.leggauss(p + 2)
    a, d = b[:-1], b[1:]
    Xg = (a[:, None] + 0.5 * (d - a)[:, None] * (g + 1)).ravel()
    Wg = (0.5 * (d - a)[:, None] * wg).ravel()
    Bg, dBg = cr.bs_eval(T, p, Xg)
    M1, K1 = {}, {}
    for side, msk in (('n', Xg < 0), ('p', Xg > 0)):
        M1[side] = Bg.T @ ((Wg * msk)[:, None] * Bg)
        K1[side] = dBg.T @ ((Wg * msk)[:, None] * dBg)
    rects = [('n', 'n'), ('n', 'p'), ('p', 'n')]
    M = sum(np.kron(M1[s], M1[t]) for s, t in rects)
    A = sum(np.kron(K1[s], M1[t]) + np.kron(M1[s], K1[t]) for s, t in rects)
    ix, iy = np.divmod(np.arange(nb * nb), nb)
    V = np.where(~((lo[ix] >= 0) & (lo[iy] >= 0)))[0]
    M, A = M[np.ix_(V, V)], A[np.ix_(V, V)]
    # trace sampling on the six boundary pieces (Chebyshev-like points per cell edge)
    pts = []
    s01 = np.concatenate([np.linspace(c0, c1_, 2 * p + 3)[1:-1] for c0, c1_ in zip(b[n:-1], b[n + 1:])])
    sm1 = -s01[::-1]
    s11 = np.concatenate([sm1, s01])
    for X, Y in ((-np.ones_like(s11), s11), (s11, -np.ones_like(s11)), (np.ones_like(sm1) * (1 - 1e-15), sm1),
                 (sm1, np.ones_like(sm1) * (1 - 1e-15)), (0 * s01, s01), (s01, 0 * s01)):
        Bx = BSpline.design_matrix(X, T, p).toarray()
        By = BSpline.design_matrix(Y, T, p).toarray()
        pts.append(Bx[:, ix[V]] * By[:, iy[V]])
    Tr = np.vstack(pts)
    U, sv, Vt = np.linalg.svd(Tr)
    rank = int((sv > 1e-10 * sv[0]).sum())
    Z = Vt[rank:].T                                  # orthonormal basis of Psi_h (coefficients over V)
    # loads and errors by the driver's quadrature
    X, W = cr.quad1d(b)
    Bq, _ = cr.bs_eval(T, p, X)
    XX, YY = np.meshgrid(X, X, indexing='ij')
    fl = cr.fields(XX, YY, ('omega', 'f'))
    Wt = W[:, None] * W[None, :] * ~((XX > 0) & (YY > 0))
    F = (Bq.T @ (fl['f'] * Wt) @ Bq).ravel()[V]
    nV, nP = len(V), Z.shape[1]
    K = np.block([[M, -A @ Z], [Z.T @ A, np.zeros((nP, nP))]])
    y = np.linalg.solve(K, np.concatenate([np.zeros(nV), Z.T @ F]))
    w = y[:nV]
    C = np.zeros(nb * nb)
    C[V] = w
    E = fl['omega'] - Bq @ C.reshape(nb, nb) @ Bq.T
    err = float(np.sqrt(np.sum(E ** 2 * Wt)))
    return dict(nV=nV, nP=nP, err=err, w=w, V=V, M=M, nb=nb)


if __name__ == '__main__':
    rows = []
    for p in (2, 3):
        for n, beta in ((4, 1.0), (8, 2.0), (8, 3.0), (16, 3.0)):
            r = raw_solve(p, n, beta)
            d = c1.make_disc('cmax', p, n, beta)
            Fl, Ol, OM = d.grid_pass()
            d.factor()
            d.build_G()
            wh, _ = d.solve_cr(Fl)
            o = dict(err=d.errors(wh, OM)[0])
            # map rotated coefficients to raw: v = sum c~_{kl} B~_k B~_l, B~ = B Ux  =>  raw C = Ux C~ Ux^T
            Ct = np.zeros(d.nb * d.nb)
            Ct[d.V] = wh
            Craw = (d.S.Ux @ Ct.reshape(d.nb, d.nb) @ d.S.Ux.T).ravel()
            dw = Craw[r['V']] - r['w']
            rel = float(np.sqrt(abs(dw @ r['M'] @ dw)) / o['err'])
            rows.append(dict(p=p, n=n, beta=beta, nP_raw=r['nP'], nP_rot=d.nP, err_raw=r['err'], err_rot=o['err'],
                             diff_over_err=rel))
            print(f"p={p} n={n} beta={beta}: dim Psi_h raw(SVD)={r['nP']} rotated={d.nP}; err raw={r['err']:.10e} "
                  f"rotated={o['err']:.10e}; ||w_raw - w_rot||/err={rel:.1e}", flush=True)
    cr.dump(os.path.join(HERE, 'results', 'rawcheck.json'), dict(rows=rows))
