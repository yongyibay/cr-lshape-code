#!/usr/bin/env python
"""Independently written (cross-check of smooth_load/) Ciarlet-Raviart solver for f = 1 on the
L-shaped domain, double precision, saddle-point sparse direct solve.  Shares no code with sl_common.py / cr_lshape_numerics.py
(only numpy/scipy).  Purpose: cross-check the discretization (space, boundary conditions, load, norms) and the
consecutive differences d_n on meshes where double precision is adequate (uniform, mild grading).

CR:  (w, t) - (grad psi, grad t) = 0  for all t in V_h;   (grad w, grad v) = (1, v)  for all v in V_h cap H^1_0.
"""
import json
import os
import resource
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.interpolate import BSpline
from scipy.special import betainc

resource.setrlimit(resource.RLIMIT_AS, (3 * 2 ** 30, 3 * 2 ** 30))
SIGMA = 0.5444837367824639
KAPPA = 2.7395933563


def half_mesh(n, beta, bc):
    j = np.arange(n + 1) / n
    t = betainc(beta, bc, j)
    t[0], t[-1] = 0.0, 1.0
    return t


def full_mesh(N, n, beta, bc):
    """nested: level-n mesh obtained by subsampling the level-N mesh"""
    t = half_mesh(N, beta, bc)[:: N // n]
    return np.concatenate([-t[::-1], t[1:]]) + 0.0


def knotvec(b, p, kind):
    out = [b[0]] * (p + 1)
    for x in b[1:-1]:
        out += [x] * (p if (kind == 'c0' or x == 0.0) else 1)
    out += [b[-1]] * (p + 1)
    return np.array(out)


class Basis1D:
    def __init__(self, b, p, kind):
        self.b, self.p = b, p
        self.T = knotvec(b, p, kind)
        self.nb = len(self.T) - p - 1
        self.spl = BSpline(self.T, np.eye(self.nb), p, extrapolate=True)
        self.dspl = self.spl.derivative()
        g, w = np.polynomial.legendre.leggauss(p + 1)
        a, c = b[:-1], b[1:]
        X = (a[:, None] + 0.5 * (c - a)[:, None] * (g + 1)).ravel()
        W = (0.5 * (c - a)[:, None] * w).ravel()
        V, D = self.spl(X), self.dspl(X)
        self.M, self.K, self.I = {}, {}, {}
        for s, msk in (('n', X < 0), ('p', X > 0)):
            ww = W * msk
            self.M[s] = V.T @ (ww[:, None] * V)
            self.K[s] = D.T @ (ww[:, None] * D)
        self.I['n'] = self.spl.integrate(-1.0, 0.0)
        self.I['p'] = self.spl.integrate(0.0, 1.0)
        self.lo = self.T[:self.nb]


def assemble(b, p, kind):
    B = Basis1D(b, p, kind)
    nb = B.nb
    quads = (('n', 'n'), ('n', 'p'), ('p', 'n'))
    csr = sp.csr_matrix
    M = sum(sp.kron(csr(B.M[a]), csr(B.M[c])) for a, c in quads).tocsr()
    A = sum(sp.kron(csr(B.K[a]), csr(B.M[c])) + sp.kron(csr(B.M[a]), csr(B.K[c])) for a, c in quads).tocsr()
    F = sum(np.outer(B.I[a], B.I[c]) for a, c in quads).ravel()
    I, J = np.divmod(np.arange(nb * nb), nb)
    keep = np.where(~((B.lo[I] >= 0) & (B.lo[J] >= 0)))[0]
    # boundary dofs by evaluation on sample points of the six boundary edges
    g = np.polynomial.legendre.leggauss(3)[0]
    def pts(lo, hi):
        bb = b[(b >= lo) & (b <= hi)]
        return (bb[:-1, None] + 0.5 * np.diff(bb)[:, None] * (g + 1)).ravel()
    edges = [(np.array([-1.0]), pts(-1, 1)), (pts(-1, 1), np.array([-1.0])), (np.array([1.0]), pts(-1, 0)),
             (pts(-1, 0), np.array([1.0])), (np.array([0.0]), pts(0, 1)), (pts(0, 1), np.array([0.0]))]
    onb = np.zeros((nb, nb), bool)
    for xs, ys in edges:
        Vx = np.abs(B.spl(xs)).max(0) > 1e-14
        Vy = np.abs(B.spl(ys)).max(0) > 1e-14
        onb |= np.outer(Vx, Vy)
    onb = onb.ravel()[keep]
    MV = M[keep][:, keep]
    AV = A[keep][:, keep]
    inner = np.where(~onb)[0]
    return B, keep, inner, MV, AV, F[keep]


def solve(b, p, kind):
    B, keep, inner, MV, AV, FV = assemble(b, p, kind)
    nV, nI = len(keep), len(inner)
    AVI = AV[:, inner]
    K = sp.bmat([[MV, -AVI], [-AVI.T, None]]).tocsc()
    rhs = np.concatenate([np.zeros(nV), -FV[inner]])
    lu = sla.splu(K)
    x = lu.solve(rhs)
    for _ in range(2):                       # iterative refinement
        x += lu.solve(rhs - K @ x)
    res = np.linalg.norm(rhs - K @ x) / np.linalg.norm(rhs)
    w = x[:nV]
    C = np.zeros(B.nb * B.nb)
    C[keep] = w
    return dict(C=C.reshape(B.nb, B.nb), T=B.T, norm=float(np.sqrt(w @ (MV @ w))), res=float(res), nV=nV,
                load_sum=float(FV.sum()))


def l2diff_on(bfine, p, sols):
    """exact L2(Omega) norms of differences of piecewise polynomials on the nested fine mesh (Gauss p+2 per cell)"""
    g, w = np.polynomial.legendre.leggauss(p + 2)
    a, c = bfine[:-1], bfine[1:]
    X = (a[:, None] + 0.5 * (c - a)[:, None] * (g + 1)).ravel()
    W = (0.5 * (c - a)[:, None] * w).ravel()
    W2 = np.outer(W, W) * ~np.outer(X > 0, X > 0)
    vals = []
    for s in sols:
        Bx = BSpline.design_matrix(X, s['T'], p).toarray()
        vals.append(Bx @ s['C'] @ Bx.T)
    return vals, W2


if __name__ == '__main__':
    kind, p, beta, bc = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    ns = [int(v) for v in sys.argv[5].split(',')]
    theirs = sys.argv[6] if len(sys.argv) > 6 else None
    N = ns[-1]
    sols = []
    out = dict(kind=kind, p=p, beta=beta, beta_c=bc, rows=[])
    for n in ns:
        b = full_mesh(N, n, beta, bc)
        s = solve(b, p, kind)
        sols.append(s)
        row = dict(n=n, nV=s['nV'], norm=s['norm'], res=s['res'], load_sum=s['load_sum'])
        if theirs:
            z = np.load(f'{theirs}_n{n}.npz')
            row['knot_maxdiff'] = float(np.max(np.abs(z['T'] - s['T']))) if z['T'].shape == s['T'].shape else None
            vals, W2 = l2diff_on(b, p, [s, dict(C=z['C'], T=z['T'])])
            row['diff_to_theirs'] = float(np.sqrt(np.sum((vals[0] - vals[1]) ** 2 * W2)))
            row['rel_diff_to_theirs'] = row['diff_to_theirs'] / s['norm']
        out['rows'].append(row)
        print(row, flush=True)
    bN = full_mesh(N, N, beta, bc)
    vals, W2 = l2diff_on(bN, p, sols)
    out['d'] = []
    for k in range(len(ns) - 1):
        d = float(np.sqrt(np.sum((vals[k] - vals[k + 1]) ** 2 * W2)))
        out['d'].append(dict(n=ns[k], d=d))
    for a_, c_ in zip(out['d'][:-1], out['d'][1:]):
        c_['rate'] = float(np.log2(a_['d'] / c_['d']))
    print(json.dumps(out['d']), flush=True)
    tag = f"{kind}_p{p}_b{beta:.4f}_bc{bc:g}_N{N}"
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     f'cr_double_{tag}.json'), 'w'), indent=1)
