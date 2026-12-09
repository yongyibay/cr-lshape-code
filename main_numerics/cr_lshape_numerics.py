#!/usr/bin/env python
"""Numerical experiments for the SINUM draft: Ciarlet-Raviart (CR) mixed method for the clamped plate on the
L-shaped domain with tensor-product B-spline spaces on power-graded Cartesian meshes.

Setting (orientation of the paper, section 2)
    Omega = (-1,1)^2 minus [0,1)^2 (missing quadrant x>0, y>0), re-entrant vertex at the origin (angle 3 pi/2).
    Delta^2 psi = f in Omega, psi = d_n psi = 0 on dOmega, omega = -Delta psi.
    V_R = S (x) S on R = (-1,1)^2, V_h = V_R|_Omega, Psi_h = {v in V_h : v = 0 on dOmega}.
    CR: (omega_h, tau) - (grad tau, grad psi_h) = 0  (tau in V_h),  (grad omega_h, grad phi) = (f, phi)  (phi in Psi_h).
    Univariate spaces on [-1,1], breakpoints +-(j/n)^beta, j = 0..n:
        kind 'c0'   : C^0 Q_p (all interior knots of multiplicity p),
        kind 'cmax0': degree p, C^{p-1} at interior breakpoints except C^0 at 0 (multiplicity p at 0 only).

Manufactured solution
    psi = S_1(r, theta) b(x, y),  b = (1-x^2)^2 (1-y^2)^2,  S_1 = r^{1+sigma} F(phi),  phi = theta - pi/2 in [0, 3pi/2]
    (clamped edges {x=0, y>0} at phi = 0 and {y=0, x>0} at phi = 3pi/2), sigma = 0.54448373678246...,
    sin(3 pi sigma / 2) = sigma; F from the clamped-wedge null vector, normalized so that the vorticity mode
    -Delta S_1 = r^{sigma-1} Theta(phi) has max |Theta| = 1.  omega = -Delta psi ~ r^{sigma-1}, f = Delta^2 psi ~ r^{sigma-1}.
    Fields are assembled with product-rule formulas from sympy-lambdified derivatives of S_1 (polar form).

Solver (robust on strongly graded meshes)
    omega_h = omega_f - P_H omega_f, omega_f in Psi_h the discrete Dirichlet solution a(omega_f, phi) = (f, phi),
    P_H the L^2(Omega) projection onto H_h = {tau in V_h : a(tau, phi) = 0 for phi in Psi_h}.
    Default (method='mode', mode_solver.py): every stiffness quantity is built from exact 1D mpmath data (generalized
    eigenmodes of the half-interval interior block, (K + lambda M)-harmonic extensions), so no cancellation occurs;
    mass quantities (Gram matrix of the discrete harmonic functions, loads, errors) are formed in double precision in
    the raw B-spline basis.  See the header of mode_solver.py.
    Cross-checks only (method='assembled' / saddle=True): the same P_H formula with assembled sparse matrices
    (SuperLU, scaled Gram matrix, refinement), and the plain saddle-point LU solve.  Both lose all accuracy at strong
    grading in double precision (assembled entries lose the small x- or y-coupling terms once the cell aspect ratio^2
    exceeds 1/eps; crosscheck.log), which is why the mode solver is used.
    Reliability diagnostic per run: all double data (loads, mass entries, rounded stiffness couplings) are perturbed
    relatively by 1e-15 at random and the solve repeated; num_unc_over_err = ||difference|| / ||omega - omega_h||.
    Rows with num_unc_over_err >= 1e-2 are flagged unreliable by make_figures.py.

Quadrature
    Tensor Gauss rules (q points) on the cells, each cell subdivided geometrically toward the notch coordinate 0
    (subcell width <= its distance to 0; 'levels' dyadic levels in the cells touching 0) and uniformly to width <= hq.
    Used for the load, all error norms and the L^2 best approximation.

Parts (first argument)
    verify     : checks of the manufactured solution (boundary conditions, omega = -Delta psi, f = -Delta omega by
                 finite differences, and an independent sympy computation of Delta^2 psi), B-spline/dof checks
    quadcheck  : quadrature convergence on a few cases
    crosscheck : mode solver against the assembled P_H solver and the plain saddle-point LU solve
    main       : convergence study (all spaces, p, beta, n of the plan); results_main.json
    bound      : SUPERSEDED, kept for the record only; not part of the reproduction of the paper.  Checks an earlier,
                 weaker form of the upper bound, with coefficient 5,
                     ||omega-omega_h||^2 <= ||P_H D||^2 + 5(||(I-Pi_x)u||_R^2 + ||(I-Pi_y)u||_R^2),
                 and ||P_H D|| <= ||omega-omega_h|| on C^0 Q_p, p = 1, 2, beta = 1, 2, 3, n <= 32 (24 cases;
                 results_bound.json).  The paper's Theorem 3.7 has coefficient 4.  The authoritative check
                 of Theorem 3.7 (Sect. 5 "Further checks", SM4) is ../bound_check/ (bound_lib.py, coefficient 4); its
                 bound_old.py recomputes these 24 cases with coefficient 4, with this quadrature (agreeing with
                 results_bound.json to 5e-13 relative) and with the corrected quadrature of bound_lib.py.  With
                 coefficient 4 the stored cases also satisfy the upper bound: max ||omega-omega_h|| / (right side)^(1/2)
                 = 0.294 (squared ratio 0.086), attained at p = 2, beta = 3, n = 4.
Run
    OMP_NUM_THREADS=2 python \
        main_numerics/cr_lshape_numerics.py main [--only c0:2] [--nvmax 230000]
    Runs behind the paper's results: verify, quadcheck, crosscheck, main (n <= 128), then
        main --resume --extend --nmax 256 --only c0:1,cmax0:2,cmax0:3   (adds n = 256 to those series)
    Afterwards: analyze.py (tables, critical-case fits) and make_figures.py (PDF figures, LaTeX table).
    The superseded part bound was also run (results_bound.json); for the bound use ../bound_check/.
Outputs go to the directory of this script (results_<part>.json); logs are the redirected stdout.
"""
import argparse
import copy
import json
import os
import resource
import sys
import time

import mpmath as mp
import numpy as np
import scipy
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import sympy as sy
from scipy.interpolate import BSpline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mode_solver import Half1D, ModeSolver  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TWO_PI = 2 * np.pi

# ===================================================================================== corner mode
mp.mp.dps = 40
SIGMA_MP = mp.findroot(lambda s: mp.sin(3 * mp.pi * s / 2) - s, mp.mpf('0.5445'))
SIGMA = float(SIGMA_MP)
WEDGE = 3 * mp.pi / 2


def wedge_coeffs():
    """real null vector (c1..c4) of the clamped wedge problem for F(phi) on [0, 3pi/2], normalized such that the
    vorticity angular factor Theta(phi) = -4 sigma (c3 cos((sigma-1)phi) + c4 sin((sigma-1)phi)) has max|Theta| = 1
    (attained with Theta = +1)."""
    s, w = SIGMA_MP, WEDGE
    m1, m2 = s + 1, s - 1
    c1 = mp.mpf(1)
    c3 = -c1                                             # F(0) = 0
    a = mp.sin(m1 * w) - m1 / m2 * mp.sin(m2 * w)        # F(w) = 0 with c4 = -m1 c2 / m2  (F'(0) = 0)
    c2 = -(c1 * mp.cos(m1 * w) + c3 * mp.cos(m2 * w)) / a
    c4 = -m1 * c2 / m2
    res4 = (-m1 * c1 * mp.sin(m1 * w) + m1 * c2 * mp.cos(m1 * w) - m2 * c3 * mp.sin(m2 * w) + m2 * c4 * mp.cos(m2 * w))
    theta = lambda ph: -4 * s * (c3 * mp.cos(m2 * ph) + c4 * mp.sin(m2 * ph))
    grid = [w * k / 4000 for k in range(4001)]
    vals = [theta(g) for g in grid]
    k = max(range(len(vals)), key=lambda i: abs(vals[i]))
    if 0 < k < len(vals) - 1:   # refine interior extremum
        dth = lambda ph: mp.diff(theta, ph)
        phm = mp.findroot(dth, grid[k])
        vm = theta(phm)
    else:
        phm, vm = grid[k], vals[k]
    c = [c1 / vm, c2 / vm, c3 / vm, c4 / vm]
    return c, float(res4 / max(abs(x) for x in (c1, c2, c3, c4))), float(phm)


COEF_MP, WEDGE_RESID, PHI_MAX = wedge_coeffs()
COEF = [float(x) for x in COEF_MP]


def _build_S_funcs():
    r, ph = sy.symbols('r phi', positive=True)
    sg = sy.Float(str(SIGMA_MP), 35)
    c = [sy.Float(str(x), 35) for x in COEF_MP]
    m1, m2 = sg + 1, sg - 1
    F = c[0] * sy.cos(m1 * ph) + c[1] * sy.sin(m1 * ph) + c[2] * sy.cos(m2 * ph) + c[3] * sy.sin(m2 * ph)
    S = r ** m1 * F
    # x = -r sin(phi), y = r cos(phi)
    Dx = lambda e: -sy.sin(ph) * sy.diff(e, r) - sy.cos(ph) / r * sy.diff(e, ph)
    Dy = lambda e: sy.cos(ph) * sy.diff(e, r) - sy.sin(ph) / r * sy.diff(e, ph)
    Sx, Sy = Dx(S), Dy(S)
    L = r ** m2 * (m1 ** 2 * F + sy.diff(F, ph, 2))      # Delta S (harmonic)
    ex = dict(S=S, Sx=Sx, Sy=Sy, Sxx=Dx(Sx), Sxy=Dy(Sx), Syy=Dy(Sy), L=L, Lx=Dx(L), Ly=Dy(L))
    return {k: sy.lambdify((r, ph), v, 'numpy') for k, v in ex.items()}, (r, ph, S)


SF, _SYM = _build_S_funcs()

_P = [lambda t: (1 - t * t) ** 2, lambda t: -4 * t + 4 * t ** 3, lambda t: -4 + 12 * t * t,
      lambda t: 24 * t, lambda t: 24 + 0 * t]
_NEED = dict(psi={'S'}, px={'S', 'Sx'}, py={'S', 'Sy'}, pxx={'S', 'Sx', 'Sxx'}, pyy={'S', 'Sy', 'Syy'},
             omega={'S', 'Sx', 'Sy', 'L'}, f={'S', 'Sx', 'Sy', 'Sxx', 'Sxy', 'Syy', 'L', 'Lx', 'Ly'})


def fields(X, Y, keys=('omega',)):
    """exact fields at points (X, Y); zero in the missing quadrant (x>0, y>0) (zero extension) and at the origin"""
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    R = np.hypot(X, Y)
    th = np.mod(np.arctan2(Y, X), TWO_PI)
    th = np.where(th < np.pi / 4, th + TWO_PI, th)
    ok = ~((X > 0) & (Y > 0)) & (R > 0)
    Rs = np.where(ok, R, 1.0)
    PH = np.where(ok, th - np.pi / 2, 1.0)
    need = set().union(*(_NEED[k] for k in keys))
    s = {k: SF[k](Rs, PH) for k in need}
    Px = [P(X) for P in _P]
    Py = [P(Y) for P in _P]
    b = Px[0] * Py[0]
    out = {}
    for k in keys:
        if k == 'psi':
            v = s['S'] * b
        elif k == 'px':
            v = s['Sx'] * b + s['S'] * Px[1] * Py[0]
        elif k == 'py':
            v = s['Sy'] * b + s['S'] * Px[0] * Py[1]
        elif k == 'pxx':
            v = s['Sxx'] * b + 2 * s['Sx'] * Px[1] * Py[0] + s['S'] * Px[2] * Py[0]
        elif k == 'pyy':
            v = s['Syy'] * b + 2 * s['Sy'] * Px[0] * Py[1] + s['S'] * Px[0] * Py[2]
        elif k == 'omega':
            lapb = Px[2] * Py[0] + Px[0] * Py[2]
            v = -(s['L'] * b + 2 * (s['Sx'] * Px[1] * Py[0] + s['Sy'] * Px[0] * Py[1]) + s['S'] * lapb)
        elif k == 'f':
            bx, by = Px[1] * Py[0], Px[0] * Py[1]
            bxx, bxy, byy = Px[2] * Py[0], Px[1] * Py[1], Px[0] * Py[2]
            lapb = bxx + byy
            lapb_x = Px[3] * Py[0] + Px[1] * Py[2]
            lapb_y = Px[2] * Py[1] + Px[0] * Py[3]
            bih = Px[4] * Py[0] + 2 * Px[2] * Py[2] + Px[0] * Py[4]
            v = (s['S'] * bih + 2 * s['L'] * lapb + 4 * (bx * s['Lx'] + by * s['Ly'])
                 + 4 * (s['Sx'] * lapb_x + s['Sy'] * lapb_y)
                 + 4 * (s['Sxx'] * bxx + 2 * s['Sxy'] * bxy + s['Syy'] * byy))
        out[k] = np.where(ok, np.real(v), 0.0)
    return out


def u_ext(X, Y):
    """reflection extension of omega to R: omega in Omega, omega(-x,y)+omega(x,-y)-omega(-x,-y) for x,y > 0"""
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    q4 = (X > 0) & (Y > 0)
    out = fields(X, Y)['omega']
    if q4.any():
        x, y = X[q4], Y[q4]
        o = lambda a, c: fields(a, c)['omega']
        out[q4] = o(-x, y) + o(x, -y) - o(-x, -y)
    return out


# ===================================================================================== 1D spaces
def breakpoints(n, beta):
    t = (np.arange(n + 1) / n) ** beta
    return np.concatenate([-t[::-1], t[1:]]) + 0.0


def knots(b, p, kind):
    inner = b[1:-1]
    mult = np.where(inner == 0.0, p, p if kind == 'c0' else 1)
    return np.concatenate([np.full(p + 1, b[0]), np.repeat(inner, mult), np.full(p + 1, b[-1])])


def quad1d(b, q=10, levels=40, hq=1 / 8):
    """Gauss rule (q points) per subcell; cells subdivided geometrically toward 0 (each subcell width <= its distance
    to 0; 'levels' dyadic levels in the cells touching 0) and uniformly to width <= hq."""
    g, w = np.polynomial.legendre.leggauss(q)
    X, W = [], []
    for a, d in zip(b[:-1], b[1:]):
        sgn = 1.0 if a + d > 0 else -1.0
        lo, hi = (a, d) if sgn > 0 else (-d, -a)
        if lo == 0:
            pts = [0.0] + [hi * 0.5 ** k for k in range(levels, -1, -1)]
        else:
            pts = [lo]
            while 2 * pts[-1] < hi:
                pts.append(2 * pts[-1])
            pts.append(hi)
        for s0, s1 in zip(pts[:-1], pts[1:]):
            k = max(1, int(np.ceil((s1 - s0) / hq - 1e-12)))
            e = np.linspace(s0, s1, k + 1)
            for e0, e1 in zip(e[:-1], e[1:]):
                X.append(sgn * (e0 + 0.5 * (e1 - e0) * (g + 1)))
                W.append(0.5 * (e1 - e0) * w)
    X = np.concatenate(X)
    W = np.concatenate(W)
    o = np.argsort(X)
    return X[o], W[o]


def bs_eval(T, p, X):
    nb = len(T) - p - 1
    B = BSpline.design_matrix(X, T, p).toarray()
    Bm = BSpline.design_matrix(X, T, p - 1).toarray()
    d1 = T[p:p + nb] - T[:nb]
    d2 = T[p + 1:p + 1 + nb] - T[1:1 + nb]
    c1 = np.where(d1 > 0, p / np.where(d1 > 0, d1, 1), 0)
    c2 = np.where(d2 > 0, p / np.where(d2 > 0, d2, 1), 0)
    return B, Bm[:, :nb] * c1 - Bm[:, 1:nb + 1] * c2


class Space1D:
    def __init__(self, kind, p, n, beta, q=10, levels=40, hq=1 / 8):
        self.kind, self.p, self.n, self.beta = kind, p, n, beta
        self.b = breakpoints(n, beta)
        self.T = T = knots(self.b, p, kind)
        self.nb = nb = len(T) - p - 1
        self.sup_lo, self.sup_hi = T[:nb], T[p + 1:p + 1 + nb]
        row0 = BSpline.design_matrix(np.array([0.0]), T, p).toarray()[0]
        self.i0 = int(np.argmax(row0))
        assert abs(row0[self.i0] - 1) < 1e-13 and (np.abs(row0) > 1e-14).sum() == 1
        self.X, self.W = quad1d(self.b, q, levels, hq)
        self.Bq, self.dBq = bs_eval(T, p, self.X)
        g, w = np.polynomial.legendre.leggauss(p + 2)
        a, d = self.b[:-1], self.b[1:]
        Xg = (a[:, None] + 0.5 * (d - a)[:, None] * (g + 1)).ravel()
        Wg = (0.5 * (d - a)[:, None] * w).ravel()
        Bg, dBg = bs_eval(T, p, Xg)
        self.M, self.K = {}, {}
        for side, msk in (('n', Xg < 0), ('p', Xg > 0)):
            ww = Wg * msk
            self.M[side] = Bg.T @ (ww[:, None] * Bg)
            self.K[side] = dBg.T @ (ww[:, None] * dBg)


def pi_c0_matrix(b, p, X, W):
    """C^0 Q_p projector Pi (values at breakpoints kept, (Pi g - g, q)_cell = 0 for q in P_{p-2}; equivalently
    Pi g = g(-1) + int Q g', Q the cellwise L^2 projection onto P_{p-1}) as a matrix mapping g at Z = [X, b] to
    Pi g at X."""
    nq, nbk = len(X), len(b)
    PiV = np.zeros((nq, nq + nbk))
    cells = np.clip(np.searchsorted(b, X, side='right') - 1, 0, nbk - 2)
    for c in range(nbk - 1):
        idx = np.where(cells == c)[0]
        a, d = b[c], b[c + 1]
        xi = (2 * X[idx] - a - d) / (d - a)
        w = W[idx]
        N0, N1 = 0.5 * (1 - xi), 0.5 * (1 + xi)
        PiV[idx, nq + c] += N0
        PiV[idx, nq + c + 1] += N1
        if p >= 2:
            Phi = np.stack([(1 - xi ** 2) * xi ** k for k in range(p - 1)], 1)
            Qw = np.stack([xi ** j for j in range(p - 1)], 0) * w
            Gi = np.linalg.inv(Qw @ Phi)
            PiV[np.ix_(idx, idx)] += Phi @ Gi @ Qw
            PiV[idx, nq + c] -= Phi @ (Gi @ (Qw @ N0))
            PiV[idx, nq + c + 1] -= Phi @ (Gi @ (Qw @ N1))
    return PiV


# ===================================================================================== 2D discretization
def maxrss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class Disc2D:
    def __init__(self, kind, p, n, beta, q=10, levels=40, hq=1 / 8):
        t0 = time.time()
        self.kind, self.p, self.n, self.beta = kind, p, n, beta
        self.S = S = Space1D(kind, p, n, beta, q, levels, hq)
        nb = self.nb = S.nb
        cs = sp.csr_matrix
        rects = [('n', 'n'), ('n', 'p'), ('p', 'n')]     # (x<0,y<0), (x<0,y>0), (x>0,y<0)
        M = sum(sp.kron(cs(S.M[a]), cs(S.M[c])) for a, c in rects).tocsr()
        A = sum(sp.kron(cs(S.K[a]), cs(S.M[c])) + sp.kron(cs(S.M[a]), cs(S.K[c])) for a, c in rects).tocsr()
        ix, iy = np.divmod(np.arange(nb * nb), nb)       # global index = ix * nb + iy
        lo, hi, i0 = S.sup_lo, S.sup_hi, S.i0
        keep = ~((lo[ix] >= 0) & (lo[iy] >= 0))
        onb = ((ix == 0) | (iy == 0) | ((ix == nb - 1) & (lo[iy] < 0)) | ((iy == nb - 1) & (lo[ix] < 0))
               | ((ix == i0) & (hi[iy] > 0)) | ((iy == i0) & (hi[ix] > 0)))
        self.V = np.where(keep)[0]
        loc_onb = onb[self.V]
        self.iP = np.where(~loc_onb)[0]
        self.iB = np.where(loc_onb)[0]
        self.nV, self.nP, self.nB = len(self.V), len(self.iP), len(self.iB)
        MVV = M[self.V][:, self.V].tocsr()
        AVV = A[self.V][:, self.V].tocsr()
        del M, A
        self.set_matrices(MVV, AVV)
        self.t_setup = time.time() - t0
        self.diag = {}

    def set_matrices(self, MVV, AVV):
        iP, iB = self.iP, self.iB
        self.MVV, self.AVV = MVV, AVV
        self.App = AVV[iP][:, iP].tocsc()
        self.Apb = AVV[iP][:, iB].tocsc()
        self.Abp = AVV[iB][:, iP].tocsr()
        self.AVP = AVV[:, iP].tocsr()
        self.APV = AVV[iP].tocsr()
        self.dP = np.sqrt(self.App.diagonal())

    def perturbed_clone(self, delta, seed):
        """copy with symmetric random relative perturbations (size delta) of the entries of M and A"""
        rng = np.random.default_rng(seed)
        def pert(Mat):
            U = sp.triu(Mat, format='coo')
            U.data = U.data * (1 + delta * rng.uniform(-1, 1, U.nnz))
            L = sp.triu(U, 1, format='coo').T
            return (U + L).tocsr()
        c = copy.copy(self)
        c.diag = {}
        c.set_matrices(pert(self.MVV), pert(self.AVV))
        return c

    # ---------------------------------------------------------------- linear algebra
    def factor(self):
        t0 = time.time()
        Ds = sp.diags(1 / self.dP)
        Ah = (Ds @ self.App @ Ds).tocsc()
        self.luA = spla.splu(Ah, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0,
                             options=dict(SymmetricMode=True))
        self.diag['nnz_LU'] = int(self.luA.L.nnz + self.luA.U.nnz)
        n = Ah.shape[0]
        inv = spla.LinearOperator((n, n), matvec=self.luA.solve, rmatvec=lambda v: self.luA.solve(v, trans='T'),
                                  dtype=float)
        try:
            self.diag['cond1_App_scaled'] = float(spla.onenormest(inv) * spla.norm(Ah, 1))
        except Exception as e:   # noqa: BLE001
            self.diag['cond1_App_scaled'] = f'failed: {e}'
        self.t_factor = time.time() - t0

    def solveA(self, rhs, refine=2):
        d = self.dP if rhs.ndim == 1 else self.dP[:, None]
        x = self.luA.solve(np.asfortranarray(rhs / d)) / d
        for _ in range(refine):
            r = rhs - self.App @ x
            x = x + self.luA.solve(np.asfortranarray(r / d)) / d
        return x

    def build_G(self, blk=128):
        t0 = time.time()
        iP, iB = self.iP, self.iB
        MVV = self.MVV
        Mpp = MVV[iP][:, iP].tocsr()
        Mpb = MVV[iP][:, iB].tocsc()
        Mbb = MVV[iB][:, iB].tocsc()
        Mbp = MVV[iB][:, iP].tocsr()
        G = np.zeros((self.nB, self.nB))
        for j0 in range(0, self.nB, blk):
            J = slice(j0, min(j0 + blk, self.nB))
            SJ = self.solveA(self.Apb[:, J].toarray(), refine=1)
            TJ = Mpp @ SJ - Mpb[:, J].toarray()
            G[:, J] = Mbb[:, J].toarray() - Mbp @ SJ + self.Abp @ self.solveA(TJ, refine=1)
        asym = np.abs(G - G.T).max() / np.abs(G).max()
        G = 0.5 * (G + G.T)
        dg = 1 / np.sqrt(np.diag(G))
        Gh = dg[:, None] * G * dg[None, :]
        ev, U = np.linalg.eigh(Gh)
        self.diag.update(G_asym=float(asym), G_scaled_eigmin=float(ev[0]), G_scaled_eigmax=float(ev[-1]),
                         cond_G_scaled=float(ev[-1] / ev[0]) if ev[0] > 0 else float('inf'),
                         G_diag_ratio=float(np.diag(G).max() / np.diag(G).min()))
        self.dg = dg
        try:
            self.choG = sla.cho_factor(Gh)
            self.G_eig = None
            self.diag['G_cholesky'] = True
        except np.linalg.LinAlgError:
            # not numerically positive definite: eigen-decomposition with eigenvalues floored at 1e-15 lambda_max
            # (approximate inverse only; the outer refinement on the full system decides whether this suffices)
            self.choG = None
            self.G_eig = (U, np.maximum(ev, 1e-15 * ev[-1]))
            self.diag['G_cholesky'] = False
        self.t_G = time.time() - t0

    def NT(self, y):
        """N^T y for y over V (N = harmonic-extension basis of H_h, coefficients over V)"""
        return y[self.iB] - self.Abp @ self.solveA(y[self.iP])

    def Nmul(self, c):
        v = np.zeros(self.nV)
        v[self.iB] = c
        v[self.iP] = -self.solveA(self.Apb @ c)
        return v

    def G0(self, z):
        if self.choG is not None:
            return self.dg * sla.cho_solve(self.choG, self.dg * z)
        U, ev = self.G_eig
        return self.dg * (U @ ((U.T @ (self.dg * z)) / ev))

    def Gsolve(self, r, refine=2):
        c = self.G0(r)
        res = []
        for _ in range(refine + 1):
            rr = r - self.NT(self.MVV @ self.Nmul(c))
            res.append(float(np.linalg.norm(self.dg * rr) / max(np.linalg.norm(self.dg * r), 1e-300)))
            if len(res) <= refine:
                c = c + self.G0(rr)
        return c, res

    def PH(self, load, refine=2):
        """P_H g from load = ((g, tau_i))_{i in V}: returns coefficients over V, ||P_H g||, refinement residuals"""
        r = self.NT(load)
        c, res = self.Gsolve(r, refine)
        return self.Nmul(c), float(np.sqrt(max(r @ c, 0.0))), res

    # ---------------------------------------------------------------- CR system
    def kkt_apply(self, w, psiP):
        return self.MVV @ w - self.AVP @ psiP, self.APV @ w

    def kkt_correction(self, r1, r2):
        """solve M dw - A_VP dpsi = r1, A_PV dw = r2 via the splitting dw = w0 + N c (P_H solver)"""
        w0 = np.zeros(self.nV)
        w0[self.iP] = self.solveA(r2)
        c = self.G0(self.NT(r1 - self.MVV @ w0))
        dw = w0 + self.Nmul(c)
        dpsi = self.solveA((self.MVV @ dw - r1)[self.iP])
        return dw, dpsi

    def backward_error(self, w, psiP, Fp):
        """componentwise (Oettli-Prager) backward error of the CR system and scaled residual norms"""
        r1, r2 = self.kkt_apply(w, psiP)
        r2 = r2 - Fp
        aw, ap = np.abs(w), np.abs(psiP)
        den1 = abs(self.MVV) @ aw + abs(self.AVP) @ ap
        den2 = abs(self.APV) @ aw + np.abs(Fp)
        cw = max(np.max(np.abs(r1) / np.where(den1 > 0, den1, 1)), np.max(np.abs(r2) / np.where(den2 > 0, den2, 1)))
        return float(cw), r1, r2

    def solve_cr(self, Fload, maxit=6, tol=2e-15):
        """omega_h = omega_f - P_H omega_f, then fixed-precision iterative refinement on the full CR system"""
        t0 = time.time()
        Fp = Fload[self.iP]
        w, psiP = self.kkt_correction(np.zeros(self.nV), Fp)
        hist, corr = [], []
        nrm = lambda v: float(np.sqrt(abs(v @ (self.MVV @ v))))
        for it in range(maxit):
            cw, r1, r2 = self.backward_error(w, psiP, Fp)
            hist.append(cw)
            if cw < tol or (it >= 2 and cw > 0.5 * hist[-2]):
                break
            dw, dpsi = self.kkt_correction(-r1, -r2)
            corr.append(nrm(dw) / nrm(w))
            w, psiP = w + dw, psiP + dpsi
        self.diag['bwd_err_hist'] = hist
        self.diag['bwd_err'] = hist[-1]
        self.diag['refine_corr_hist'] = corr
        Mw = self.MVV @ w
        _, nph, _ = self.PH(Mw, refine=0)
        self.diag['orth_PH_omegah_rel'] = nph / nrm(w)
        self.diag['res_eq2_scaled'] = float(np.linalg.norm((self.APV @ w - Fp) / self.dP) / np.linalg.norm(Fp / self.dP))
        self.t_solve = time.time() - t0
        psi = np.zeros(self.nV)
        psi[self.iP] = psiP
        return w, psi

    def solve_saddle(self, Fload):
        iP = self.iP
        K = sp.bmat([[self.MVV, -self.AVV[:, iP]], [self.AVV[iP], None]]).tocsr()
        rhs = np.concatenate([np.zeros(self.nV), Fload[iP]])
        dg = np.sqrt(np.asarray(abs(K).max(axis=1).todense()).ravel())
        Ds = sp.diags(1.0 / dg)
        y = spla.spsolve((Ds @ K @ Ds).tocsc(), rhs / dg) / dg
        res = float(np.linalg.norm(K @ y - rhs) / np.linalg.norm(rhs))
        return y[:self.nV], y[self.nV:], res

    def mass_solve(self, load):
        dm = np.sqrt(self.MVV.diagonal())
        Ds = sp.diags(1 / dm)
        lu = spla.splu((Ds @ self.MVV @ Ds).tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0,
                       options=dict(SymmetricMode=True))
        x = lu.solve(load / dm) / dm
        for _ in range(2):
            x = x + lu.solve((load - self.MVV @ x) / dm) / dm
        self.diag['res_mass_rel'] = float(np.linalg.norm(load - self.MVV @ x) / np.linalg.norm(load))
        return x

    # ---------------------------------------------------------------- quadrature-grid work
    def _chunks(self):
        nq = len(self.S.X)
        rows = max(1, int(8e5 // nq))
        for i0 in range(0, nq, rows):
            yield slice(i0, min(i0 + rows, nq))

    def grid_pass(self):
        """loads (f, tau), (omega, tau) over V and omega on the quadrature grid"""
        t0 = time.time()
        S = self.S
        X, W, B = S.X, S.W, S.Bq
        nq, nb = len(X), self.nb
        Fl = np.zeros((nb, nb))
        Ol = np.zeros((nb, nb))
        OM = np.empty((nq, nq))
        for sl in self._chunks():
            XX = np.repeat(X[sl, None], nq, 1)
            YY = np.repeat(X[None, :], XX.shape[0], 0)
            fl = fields(XX, YY, ('omega', 'f'))
            Wt = W[sl, None] * W[None, :] * ~((XX > 0) & (YY > 0))
            Fl += B[sl].T @ (fl['f'] * Wt) @ B
            Ol += B[sl].T @ (fl['omega'] * Wt) @ B
            OM[sl] = fl['omega']
        self.t_grid = time.time() - t0
        self.Fraw, self.Oraw = Fl, Ol
        return Fl.ravel()[self.V], Ol.ravel()[self.V], OM

    def errors(self, coefV, OM, rdisk=0.25):
        S = self.S
        X, W, B = S.X, S.W, S.Bq
        nq, nb = len(X), self.nb
        C = np.zeros(nb * nb)
        C[self.V] = coefV
        C = C.reshape(nb, nb)
        CB = C @ B.T
        e = ed = nrm = nrmd = 0.0
        for sl in self._chunks():
            XX = np.repeat(X[sl, None], nq, 1)
            YY = np.repeat(X[None, :], XX.shape[0], 0)
            Wt = W[sl, None] * W[None, :] * ~((XX > 0) & (YY > 0))
            Wd = Wt * (np.hypot(XX, YY) < rdisk)
            E2 = (OM[sl] - B[sl] @ CB) ** 2
            O2 = OM[sl] ** 2
            e += np.sum(E2 * Wt)
            ed += np.sum(E2 * Wd)
            nrm += np.sum(O2 * Wt)
            nrmd += np.sum(O2 * Wd)
        return np.sqrt(e), np.sqrt(ed), np.sqrt(nrm), np.sqrt(nrmd)


# ===================================================================================== experiments
def run_case(kind, p, n, beta, q=10, levels=40, hq=1 / 8, method='mode', assembled_check=False, saddle=False,
             pert=True, delta=1e-15):
    """one discretization: CR vorticity error, best approximation, diagnostics.
    method 'mode': cancellation-free mode solver (mode_solver.py); 'assembled': P_H solver on the assembled
    double-precision B-spline matrices (with refinement).  assembled_check / saddle: extra cross-check solves."""
    t0 = time.time()
    d = Disc2D(kind, p, n, beta, q, levels, hq)
    Fl, Ol, OM = d.grid_pass()
    o = dict(kind=kind, p=p, n=n, beta=beta, q=q, levels=levels, hq=hq, nV=d.nV, nP=d.nP, nB=d.nB,
             nq1d=len(d.S.X), h_min=float(d.S.b[d.n + 1]),
             aspect_max=float((d.S.b[-1] - d.S.b[-2]) / d.S.b[d.n + 1]), method=method)
    if method == 'mode':
        h1 = Half1D(kind, p, n, beta)
        ms = ModeSolver(d, h1)
        ms.setup()
        wh = ms.solve(d.Fraw, extra_loads=[Ol])
        o['diag'] = dict(ms.diag, half1d=dict(m=h1.m, dps=h1.dps, check_orth=h1.check_orth, check_eig=h1.check_eig,
                                               check_harm=h1.check_harm, mu_min=float(h1.mu_d[0]),
                                               mu_max=float(h1.mu_d[-1]), t=h1.time))
        o['PH_omega'] = ms.extra_PH_norms[0]
        o['t_half1d'], o['t_setup_modes'], o['t_U'], o['t_solve'] = h1.time, ms.t_setup, ms.t_U, ms.t_solve
    else:
        d.factor()
        d.build_G()
        wh, _ = d.solve_cr(Fl)
        o['diag'] = d.diag
        o['PH_omega'] = d.PH(Ol)[1]
        o['t_factor'], o['t_G'], o['t_solve'] = d.t_factor, d.t_G, d.t_solve
    o['t_grid'] = d.t_grid
    err, err_d, nrm, nrm_d = d.errors(wh, OM)
    cb = d.mass_solve(Ol)
    best, best_d, _, _ = d.errors(cb, OM)
    o.update(err=err, best=best, ratio=err / best, err_disk=err_d, best_disk=best_d, ratio_disk=err_d / best_d,
             norm_omega=nrm, norm_omega_disk=nrm_d, res_mass_rel=d.diag.get('res_mass_rel'))
    # residual of the second CR equation with the assembled double-precision stiffness (reflects its rounding)
    o['res_eq2_assembled'] = float(np.linalg.norm((d.APV @ wh - Fl[d.iP]) / d.dP) / np.linalg.norm(Fl[d.iP] / d.dP))
    if pert:
        # sensitivity of the computed solution to its double-precision representation: random relative
        # perturbations of size delta of all double-precision data entering the solve, full re-solve
        ts = time.time()
        if method == 'mode':
            ms.release()
            wp = ms.solve(d.Fraw, delta=delta, seed=11)
            o['pert_cond_G'] = ms.diag['cond_G_scaled']
            ms.release()
        else:
            rng = np.random.default_rng(7)
            dp = d.perturbed_clone(delta, 11)
            dp.factor()
            dp.build_G()
            wp, _ = dp.solve_cr(Fl * (1 + delta * rng.uniform(-1, 1, Fl.shape)))
        dw = wp - wh
        o['pert_delta'] = delta
        o['pert_rel_diff'] = float(np.sqrt(dw @ (d.MVV @ dw)) / np.sqrt(wh @ (d.MVV @ wh)))
        o['pert_abs_diff'] = float(np.sqrt(dw @ (d.MVV @ dw)))
        o['num_unc_over_err'] = o['pert_abs_diff'] / err
        o['t_pert'] = time.time() - ts
    if assembled_check and method == 'mode':
        ts = time.time()
        try:  # the assembled double-precision solver is expected to break down at strong grading
            d.factor()
            d.build_G()
            wa, _ = d.solve_cr(Fl)
            dw = wa - wh
            o['assembled_rel_diff'] = float(np.sqrt(dw @ (d.MVV @ dw)) / np.sqrt(wh @ (d.MVV @ wh)))
            o['assembled_err'] = d.errors(wa, OM)[0]
            o['assembled_bwd_err'] = d.diag['bwd_err']
        except (ValueError, np.linalg.LinAlgError, RuntimeError) as e:
            o['assembled_failed'] = f'{type(e).__name__}: {e}'
        o['t_assembled'] = time.time() - ts
    if saddle:
        ts = time.time()
        ws, _, res_s = d.solve_saddle(Fl)
        dw = ws - wh
        o['saddle_res'] = res_s
        o['saddle_rel_diff'] = float(np.sqrt(dw @ (d.MVV @ dw)) / np.sqrt(wh @ (d.MVV @ wh)))
        o['saddle_err'] = d.errors(ws, OM)[0]
        o['t_saddle'] = time.time() - ts
    o['sec'] = time.time() - t0
    o['maxrss_MB'] = maxrss_mb()
    return o


def fmt_row(o):
    dg = o['diag']
    s = (f"{o['kind']:5s} p={o['p']} beta={o['beta']:.4f} n={o['n']:4d} nV={o['nV']:7d} nB={o['nB']:5d} "
         f"err={o['err']:.4e} best={o['best']:.4e} ratio={o['ratio']:.3f} disk={o['err_disk']:.3e} "
         f"(best {o['best_disk']:.3e}) PHom={o['PH_omega']:.2e} | orth={dg['orth_PH_omegah_rel']:.0e} "
         f"condG={dg['cond_G_scaled']:.1e}")
    if o['method'] == 'mode':
        s += f" condAG={dg['cond_AGamma_scaled']:.1e} QGorth={dg['check_QGamma_orth']:.0e}"
    else:
        s += f" bwd={dg['bwd_err']:.0e}"
    s += f" res2asm={o['res_eq2_assembled']:.0e} {o['sec']:.0f}s rss={o['maxrss_MB']:.0f}MB"
    if 'pert_rel_diff' in o:
        s += f" | pert: rel={o['pert_rel_diff']:.1e} unc/err={o['num_unc_over_err']:.1e}"
    if 'assembled_rel_diff' in o:
        s += f" | asm: reldiff={o['assembled_rel_diff']:.1e} err={o['assembled_err']:.4e} bwd={o['assembled_bwd_err']:.0e}"
    if 'assembled_failed' in o:
        s += f" | asm: FAILED ({o['assembled_failed'][:60]})"
    if 'saddle_rel_diff' in o:
        s += f" | saddle: res={o['saddle_res']:.1e} reldiff={o['saddle_rel_diff']:.1e} err={o['saddle_err']:.4e}"
    return s


def add_rates(rows):
    for a, c in zip(rows[:-1], rows[1:]):
        L = np.log(c['n'] / a['n'])
        for k in ('err', 'best', 'err_disk', 'best_disk'):
            c['rate_' + k] = float(np.log(a[k] / c[k]) / L)


def dump(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def meta():
    return dict(sigma=SIGMA, sigma_mp=str(SIGMA_MP), coef=COEF, wedge_resid=WEDGE_RESID, phi_max=PHI_MAX,
                numpy=np.__version__, scipy=scipy.__version__, omp=os.environ.get('OMP_NUM_THREADS'),
                date=time.strftime('%Y-%m-%d %H:%M:%S'))


BETAS = {p: [('uniform', 1.0), ('beta2', 2.0), ('crit', (p + 1) / SIGMA), ('super', 1.25 * (p + 1) / SIGMA)]
         for p in (1, 2, 3)}


def est_nV(kind, p, n):
    nb = 2 * n * p + 1 if kind == 'c0' else 2 * n + 2 * p - 1
    return 0.75 * nb * nb


def part_main(args):
    out = os.path.join(HERE, 'results_main.json')
    res = json.load(open(out)) if (args.resume and os.path.exists(out)) else dict(meta=meta(), series=[])
    done = {(s['kind'], s['p'], s['label']) for s in res['series']}
    plan = []
    for kind, plist in (('c0', (1, 2, 3)), ('cmax0', (2, 3))):
        for p in plist:
            for label, beta in BETAS[p]:
                plan.append((kind, p, label, beta))
    if args.only:
        sel = [tuple(s.split(':')) for s in args.only.split(',')]
        plan = [x for x in plan if any(x[0] == k and str(x[1]) == pp for k, pp in sel)]
    if args.labels:
        plan = [x for x in plan if x[2] in args.labels.split(',')]
    for kind, p, label, beta in plan:
        rows = []
        if (kind, p, label) in done:
            if not args.extend:
                continue
            # --extend: keep the finished rows of this series and add the larger n only
            rows = [s for s in res['series'] if (s['kind'], s['p'], s['label']) == (kind, p, label)][0]['rows']
        nstart = max([r['n'] for r in rows], default=0)
        for n in [x for x in (4, 8, 16, 32, 64, 128, 256) if nstart < x <= args.nmax]:
            if est_nV(kind, p, n) > args.nvmax:
                print(f"  skip {kind} p={p} {label} n={n}: est nV {est_nV(kind, p, n):.0f} > nvmax", flush=True)
                break
            o = run_case(kind, p, n, beta)
            o['label'] = label
            rows.append(o)
            add_rates(rows)
            print(fmt_row(o) + (f"  rate={o['rate_err']:.3f} best_rate={o['rate_best']:.3f} "
                                f"disk_rate={o['rate_err_disk']:.3f}" if len(rows) > 1 else ''), flush=True)
            ser = dict(kind=kind, p=p, label=label, beta=beta, predicted_rate=min(beta * SIGMA, p + 1), rows=rows)
            res['series'] = [s for s in res['series'] if (s['kind'], s['p'], s['label']) != (kind, p, label)] + [ser]
            dump(out, res)


def part_crosscheck(args):
    """mode solver against the assembled-matrix P_H solver and the plain saddle-point LU solve"""
    out = os.path.join(HERE, 'results_crosscheck.json')
    rows = []
    cases = [('c0', 1, n, b) for n in (8, 16, 32) for b in (1.0, 2.0, 2 / SIGMA, 2.5 / SIGMA)]
    cases += [('c0', 2, n, b) for n in (8, 16, 32) for b in (1.0, 2.0, 3 / SIGMA, 3.75 / SIGMA)]
    cases += [('c0', 3, n, b) for n in (8, 16) for b in (1.0, 2.0, 4 / SIGMA, 5 / SIGMA)]
    cases += [('cmax0', p, n, b) for p in (2, 3) for n in (8, 32) for b in (1.0, (p + 1) / SIGMA, 1.25 * (p + 1) / SIGMA)]
    for kind, p, n, beta in cases:
        o = run_case(kind, p, n, beta, assembled_check=True, saddle=True, pert=True)
        rows.append(o)
        print(fmt_row(o), flush=True)
        dump(out, dict(meta=meta(), rows=rows))


def part_quadcheck(args):
    out = os.path.join(HERE, 'results_quadcheck.json')
    rows = []
    settings = [(8, 30, 1 / 8), (10, 40, 1 / 8), (14, 50, 1 / 16), (20, 60, 1 / 16)]
    for kind, p, n, beta in (('c0', 2, 16, 3 / SIGMA), ('c0', 1, 32, 1.0), ('cmax0', 3, 16, 1.25 * 4 / SIGMA)):
        for q, lev, hq in settings:
            o = run_case(kind, p, n, beta, q=q, levels=lev, hq=hq)
            rows.append(o)
            print(f"{kind} p={p} n={n} beta={beta:.4f} q={q} levels={lev} hq={hq:.4f} nq1d={o['nq1d']} "
                  f"err={o['err']:.12e} best={o['best']:.12e} disk={o['err_disk']:.12e} "
                  f"|omega|={o['norm_omega']:.12e}", flush=True)
            dump(out, dict(meta=meta(), rows=rows))


def part_bound(args):
    """Superseded check, kept for the record (see the module docstring; use ../bound_check/ for Theorem 3.7).
    Earlier, weaker form of the upper bound with coefficient 5 (the paper's Theorem 3.7 has 4):
    ||omega-omega_h||^2 <= ||P_H D||^2 + 5 (||(I-Pi_x)u||_R^2 + ||(I-Pi_y)u||_R^2), and
    ||P_H D|| <= ||omega - omega_h||; also the identity P_H omega = -P_H D.  C^0 Q_p only."""
    out = os.path.join(HERE, 'results_bound.json')
    rows = []
    for p in (1, 2):
        for beta in (1.0, 2.0, 3.0):
            for n in (4, 8, 16, 32):
                t0 = time.time()
                d = Disc2D('c0', p, n, beta)
                Fl, Ol, OM = d.grid_pass()
                S = d.S
                X, W = S.X, S.W
                Z = np.concatenate([X, S.b])
                PiV = pi_c0_matrix(S.b, p, X, W)
                XX, YY = np.meshgrid(X, X, indexing='ij')
                inO = ~((XX > 0) & (YY > 0))
                WR = W[:, None] * W[None, :]
                fg = fields(XX, YY, ('pxx', 'pyy'))
                Zx, Yz = np.meshgrid(Z, X, indexing='ij')      # (nZ, nq): x from Z
                Xz, Zy = np.meshgrid(X, Z, indexing='ij')      # (nq, nZ): y from Z
                Pi_y_pxx = fields(Xz, Zy, ('pxx',))['pxx'] @ PiV.T
                Pi_x_pyy = PiV @ fields(Zx, Yz, ('pyy',))['pyy']
                D = (fg['pxx'] - Pi_y_pxx) + (fg['pyy'] - Pi_x_pyy)
                U = u_ext(XX, YY)
                Ex = U - PiV @ u_ext(Zx, Yz)
                Ey = U - u_ext(Xz, Zy) @ PiV.T
                exR2 = float(np.sum(Ex ** 2 * WR))
                eyR2 = float(np.sum(Ey ** 2 * WR))
                Dl = (S.Bq.T @ (D * WR * inO) @ S.Bq).ravel()[d.V]
                normD = float(np.sqrt(np.sum(D ** 2 * WR * inO)))
                h1 = Half1D('c0', p, n, beta, verbose=False)
                ms = ModeSolver(d, h1)
                ms.setup(verbose=False)
                wh = ms.solve(d.Fraw, extra_loads=[Ol, Dl, Ol + Dl])
                nPHom, nPHD, nPHsum = ms.extra_PH_norms
                err = d.errors(wh, OM)[0]
                rhs = nPHD ** 2 + 5 * (exR2 + eyR2)
                o = dict(p=p, beta=beta, n=n, nV=d.nV, err=err, PH_D=nPHD, PH_omega=nPHom,
                         identity_rel=nPHsum / nPHom, norm_D=normD, exR=np.sqrt(exR2), eyR=np.sqrt(eyR2),
                         rhs=rhs, ratio_sq=err ** 2 / rhs, ratio=err / np.sqrt(rhs), lower_ok=bool(nPHD <= err),
                         lower_ratio=nPHD / err, diag=ms.diag, sec=time.time() - t0)
                rows.append(o)
                print(f"p={p} beta={beta} n={n:3d} nV={d.nV:6d} err={err:.4e} |P_H D|={nPHD:.4e} "
                      f"|P_H om|={nPHom:.4e} |P_H(om+D)|/|P_H om|={o['identity_rel']:.1e} |D|={normD:.3e} "
                      f"|(I-Pi_x)u|_R={o['exR']:.3e} |(I-Pi_y)u|_R={o['eyR']:.3e} RHS^0.5={np.sqrt(rhs):.4e} "
                      f"err^2/RHS={o['ratio_sq']:.4f} |P_H D|/err={o['lower_ratio']:.4f} {o['sec']:.0f}s", flush=True)
                dump(out, dict(meta=meta(), rows=rows))


def part_verify(args):
    out = os.path.join(HERE, 'results_verify.json')
    rep = dict(meta=meta())
    print('sigma =', SIGMA_MP, ' sin(3 pi s/2) - s =', mp.sin(3 * mp.pi * SIGMA_MP / 2) - SIGMA_MP)
    print('wedge coefficients c1..c4 =', COEF, ' 4th clamped condition residual =', WEDGE_RESID,
          ' max|Theta| at phi =', PHI_MAX)
    rng = np.random.default_rng(1)
    # boundary conditions
    t = rng.uniform(0, 1, 200)
    s2 = rng.uniform(-1, 1, 200)
    pieces = {'x=-1': (-np.ones(200), s2), 'y=-1': (s2, -np.ones(200)), 'x=1,y<0': (np.ones(200), -t),
              'y=1,x<0': (-t, np.ones(200)), 'x=0,y>0 (notch)': (np.zeros(200), t),
              'y=0,x>0 (notch)': (t, np.zeros(200))}
    bc = {}
    for k, (X, Y) in pieces.items():
        fl = fields(X, Y, ('psi', 'px', 'py'))
        bc[k] = {kk: float(np.abs(v).max()) for kk, v in fl.items()}
        print(f'  boundary {k:18s}: max|psi|={bc[k]["psi"]:.1e} max|psi_x|={bc[k]["px"]:.1e} '
              f'max|psi_y|={bc[k]["py"]:.1e}')
    rep['boundary'] = bc
    # notch edges evaluated from y = 0^- and x = 0^- (-0.0) as well
    fl = fields(t, -0.0 * t, ('psi', 'px', 'py'))
    print('  y = -0.0 side of notch edge: max|psi,grad psi| =', max(float(np.abs(v).max()) for v in fl.values()))
    # finite-difference checks in the interior
    pts = []
    while len(pts) < 40:
        x, y = rng.uniform(-0.98, 0.98, 2)
        if not (x > -0.02 and y > -0.02) and np.hypot(x, y) > 0.02:
            pts.append((x, y))
    pts = np.array(pts)
    X, Y = pts[:, 0], pts[:, 1]
    h = 1e-3
    def lap(key):
        g = lambda a, b: fields(a, b, (key,))[key]
        return (-60 * g(X, Y) + 16 * (g(X + h, Y) + g(X - h, Y) + g(X, Y + h) + g(X, Y - h))
                - (g(X + 2 * h, Y) + g(X - 2 * h, Y) + g(X, Y + 2 * h) + g(X, Y - 2 * h))) / (12 * h * h)
    fl = fields(X, Y, ('psi', 'px', 'py', 'pxx', 'pyy', 'omega', 'f'))
    g = lambda a, b, k: fields(a, b, (k,))[k]
    dx = (g(X - 2 * h, Y, 'psi') - 8 * g(X - h, Y, 'psi') + 8 * g(X + h, Y, 'psi') - g(X + 2 * h, Y, 'psi')) / (12 * h)
    dy = (g(X, Y - 2 * h, 'psi') - 8 * g(X, Y - h, 'psi') + 8 * g(X, Y + h, 'psi') - g(X, Y + 2 * h, 'psi')) / (12 * h)
    rel = lambda a, b: float(np.abs(a - b).max() / np.abs(b).max())
    fd = dict(px=rel(dx, fl['px']), py=rel(dy, fl['py']), omega_vs_minus_lap_psi=rel(-lap('psi'), fl['omega']),
              omega_vs_pxx_pyy=rel(-(fl['pxx'] + fl['pyy']), fl['omega']), f_vs_minus_lap_omega=rel(-lap('omega'), fl['f']))
    print('  finite-difference checks (max rel. deviation, h = 1e-3, 4th order):', fd)
    rep['fd'] = fd
    # independent sympy check of omega and f at 3 points (full polar expression, Delta in polar coordinates)
    r, ph, Ssym = _SYM
    th = ph + sy.pi / 2
    xx, yy = r * sy.cos(th), r * sy.sin(th)
    bsym = (1 - xx ** 2) ** 2 * (1 - yy ** 2) ** 2
    psi = Ssym * bsym
    lapp = lambda e: sy.diff(e, r, 2) + sy.diff(e, r) / r + sy.diff(e, ph, 2) / r ** 2
    om_s = -lapp(psi)
    f_s = -lapp(om_s)
    sp_chk = []
    for (x0, y0) in ((-0.3, 0.4), (0.5, -0.2), (-0.01, -0.02), (-0.7, -0.9)):
        r0 = float(np.hypot(x0, y0))
        t0 = float(np.mod(np.arctan2(y0, x0), TWO_PI))
        t0 = t0 + TWO_PI if t0 < np.pi / 4 else t0
        sub = {r: sy.Float(r0, 30), ph: sy.Float(t0 - np.pi / 2, 30)}
        o_ex, f_ex = float(om_s.evalf(25, subs=sub)), float(f_s.evalf(25, subs=sub))
        fl1 = fields(np.array([x0]), np.array([y0]), ('omega', 'f'))
        sp_chk.append(dict(x=x0, y=y0, omega_sympy=o_ex, omega_code=float(fl1['omega'][0]),
                           f_sympy=f_ex, f_code=float(fl1['f'][0])))
        print(f'  sympy check at ({x0},{y0}): omega {o_ex:.15e} vs {fl1["omega"][0]:.15e};  f {f_ex:.15e} vs {fl1["f"][0]:.15e}')
    rep['sympy'] = sp_chk
    # radial behaviour near the origin
    for rr in (1e-2, 1e-4, 1e-6):
        X1 = np.array([-rr / np.sqrt(2)])
        fl1 = fields(X1, X1, ('omega', 'f'))
        print(f'  r={rr:.0e} (theta=5pi/4): omega r^(1-sigma) = {fl1["omega"][0] * rr ** (1 - SIGMA):.6f}, '
              f'f r^(1-sigma) = {fl1["f"][0] * rr ** (1 - SIGMA):.6f}')
    # dof checks: functions of Psi_h vanish on dOmega
    for kind, p in (('c0', 2), ('cmax0', 3), ('c0', 3)):
        d = Disc2D(kind, p, 4, 2.0)
        cP = np.zeros(d.nb * d.nb)
        cP[d.V[d.iP]] = rng.standard_normal(d.nP)
        C = cP.reshape(d.nb, d.nb)
        vals = []
        for X, Y in pieces.values():
            Bx, _ = bs_eval(d.S.T, p, X)
            By, _ = bs_eval(d.S.T, p, Y)
            vals.append(np.abs(np.einsum('ij,jk,ik->i', Bx, C, By)).max())
        # boundary functions: traces linearly independent -> dim H_h = nB
        print(f'  {kind} p={p} n=4: nV={d.nV} nP={d.nP} nB={d.nB}; max |Psi_h function| on dOmega = {max(vals):.1e}')
        rep[f'dof_{kind}_{p}'] = dict(nV=d.nV, nP=d.nP, nB=d.nB, trace_max=float(max(vals)))
    # 1D projector Pi (C^0 Q_p): reproduces S, keeps breakpoint values, moments vs P_{p-2} on each cell
    for p in (1, 2, 3):
        S = Space1D('c0', p, 4, 2.0)
        Z = np.concatenate([S.X, S.b])
        PiV = pi_c0_matrix(S.b, p, S.X, S.W)
        cS = rng.standard_normal(S.nb)
        BZ, _ = bs_eval(S.T, p, np.clip(Z, -1, 1 - 1e-15))
        BZ[-len(S.b):] = bs_eval(S.T, p, np.clip(S.b, -1, 1 - 1e-15))[0]
        BZ[len(S.X) + len(S.b) - 1] = 0
        BZ[len(S.X) + len(S.b) - 1, -1] = 1.0                    # value at x = 1
        repro = float(np.abs(PiV @ (BZ @ cS) - S.Bq @ cS).max() / np.abs(S.Bq @ cS).max())
        g = lambda x: np.sin(3 * x) + x ** 5 + np.abs(x) ** 1.5
        Pg = PiV @ g(Z)
        cells = np.clip(np.searchsorted(S.b, S.X, side='right') - 1, 0, len(S.b) - 2)
        mom = 0.0
        for c in range(len(S.b) - 1):
            idx = cells == c
            xi = (2 * S.X[idx] - S.b[c] - S.b[c + 1]) / (S.b[c + 1] - S.b[c])
            for j in range(p - 1):
                mom = max(mom, abs(np.sum((Pg[idx] - g(S.X[idx])) * xi ** j * S.W[idx])))
        # breakpoint values: Pi g is linear-interpolation-consistent at the cell ends (evaluate the local polynomial
        # fit at the ends via the vertex columns of PiV)
        print(f'  Pi (C^0 Q_{p}): reproduction of S {repro:.1e}, max cell moment of (Pi g - g) vs P_(p-2) {mom:.1e}')
        rep[f'Pi_p{p}'] = dict(repro=repro, moments=mom)
    dump(out, rep)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['verify', 'quadcheck', 'crosscheck', 'main', 'bound'])
    ap.add_argument('--only', default='')
    ap.add_argument('--labels', default='')
    ap.add_argument('--nvmax', type=float, default=2.3e5)
    ap.add_argument('--saddle_max', type=float, default=2.0e4)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--extend', action='store_true', help='with --resume: add larger n to finished series')
    ap.add_argument('--nmax', type=int, default=128)
    a = ap.parse_args()
    print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), 'sigma =', SIGMA, flush=True)
    dict(verify=part_verify, quadcheck=part_quadcheck, crosscheck=part_crosscheck, main=part_main,
         bound=part_bound)[a.part](a)
