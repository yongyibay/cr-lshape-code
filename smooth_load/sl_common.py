"""Smooth-load test (f = 1) for the CR method on the L-shaped domain: shared code.

Written and run by an AI agent (Claude, 2026-12-07); not verified by the authors.

Imports read-only:
    scripts/cr_lshape_numerics.py           (module cr: Disc2D, knots, bs_eval, SIGMA)
    code/convex_corner/mode_solver_bp.py   (Half1D with arbitrary half-interval breakpoints, ModeSolver)
and redirects one module-level name of cr at run time:
    cr.breakpoints -> breakpoints2 (two-ended graded mesh t_j = I_{j/n}(beta, beta_c), mirrored), a copy of
                      repro/convex/common.py:half_breakpoints/breakpoints2.
Disc2D is then called with beta = (beta, beta_c); it passes beta only to breakpoints.

The load f = 1 enters only through the exact load matrix (1, B_i B_j)_Omega = sum over the three quadrants of
outer products of the 1D integrals of the B-splines over [-1,0] and [0,1] (Gauss rule with p+1 points per cell,
exact for polynomials of degree p).
"""
import os
import sys
import time

import mpmath as mp
import numpy as np
from scipy.interpolate import BSpline

HERE = os.path.dirname(os.path.abspath(__file__))
L2 = os.path.abspath(os.path.join(HERE, '..'))       # package root
SCRIPTS = os.path.join(L2, 'main_numerics')
CONVEX = os.path.join(L2, 'convex_corner')
sys.path.insert(0, SCRIPTS)
sys.path.insert(1, CONVEX)
import cr_lshape_numerics as cr  # noqa: E402
from mode_solver_bp import Half1D, ModeSolver  # noqa: E402

SIGMA = cr.SIGMA
with mp.workdps(40):
    _LAM = mp.findroot(lambda l: mp.sin(l * mp.pi / 2) + l, mp.mpc(2.74, 1.12))
KAPPA = float(_LAM.real)
_GCACHE = {}


def half_breakpoints(n, beta, beta_c):
    """t_j = I_{j/n}(beta, beta_c), j = 0..n (mpmath 50 digits, rounded once); beta_c = 1 gives (j/n)^beta.
    Copy of repro/convex/common.py.  Nested: the levels n and 2n give identical floats at t = j/n = 2j/(2n)."""
    key = (n, float(beta), float(beta_c))
    if key not in _GCACHE:
        with mp.workdps(50):
            a, b = mp.mpf(float(beta)), mp.mpf(float(beta_c))
            t = [0.0] + [float(mp.betainc(a, b, 0, mp.mpf(j) / n, regularized=True)) for j in range(1, n)] + [1.0]
        _GCACHE[key] = np.array(t)
    return _GCACHE[key]


def breakpoints2(n, beta):
    if np.ndim(beta) == 0:
        beta = (float(beta), 1.0)
    t = half_breakpoints(n, *beta)
    return np.concatenate([-t[::-1], t[1:]]) + 0.0


cr.breakpoints = breakpoints2


def load_f1(S):
    """exact raw load matrix (1, B_i B_j)_Omega (nb x nb) for the 1D space S (cr.Space1D)"""
    p, T, b = S.p, S.T, S.b
    g, w = np.polynomial.legendre.leggauss(p + 1)
    a, c = b[:-1], b[1:]
    X = (a[:, None] + 0.5 * (c - a)[:, None] * (g + 1)).ravel()
    W = (0.5 * (c - a)[:, None] * w).ravel()
    B = BSpline.design_matrix(X, T, p).toarray()
    mn = B.T @ (W * (X < 0))
    mpos = B.T @ (W * (X > 0))
    return np.outer(mn, mn) + np.outer(mn, mpos) + np.outer(mpos, mn)


def predicted_rate(p, beta, beta_c):
    return min(SIGMA * beta, KAPPA * beta_c, p + 1)


def run_case(kind, p, n, beta, beta_c, pert=True, delta=1e-15, assembled_check=False, blk=None):
    """one CR solve for f = 1 with the mode solver; returns (diagnostics dict, raw coefficient matrix nb x nb)"""
    t0 = time.time()
    d = cr.Disc2D(kind, p, n, (beta, beta_c), q=2, levels=0, hq=4.0)    # quadrature grid unused (no exact fields)
    Fraw = load_f1(d.S)
    FV = Fraw.ravel()[d.V]
    tb = half_breakpoints(n, beta, beta_c)
    hb = np.diff(tb)
    o = dict(kind=kind, p=p, n=n, beta=beta, beta_c=beta_c, nV=d.nV, nP=d.nP, nB=d.nB, nb=d.nb,
             h_first=float(hb[0]), h_last=float(hb[-1]), h_max=float(hb.max()),
             aspect_max=float(hb.max() / hb.min()), load_sum=float(FV.sum()))
    h1 = Half1D(kind, p, n, (round(beta, 4), beta_c), bp_half=tb)
    ms = ModeSolver(d, h1)
    if blk:
        ms.blk = blk
    o['blk'] = ms.blk
    ms.setup()
    wh = ms.solve(Fraw)
    o['diag'] = dict(ms.diag, half1d=dict(m=h1.m, dps=h1.dps, check_orth=h1.check_orth, check_eig=h1.check_eig,
                                           check_harm=h1.check_harm, mu_min=float(h1.mu_d[0]),
                                           mu_max=float(h1.mu_d[-1]), t=h1.time))
    o['t_half1d'], o['t_setup_modes'], o['t_U'], o['t_solve'] = h1.time, ms.t_setup, ms.t_U, ms.t_solve
    nrm = float(np.sqrt(wh @ (d.MVV @ wh)))
    o['norm_omega_h'] = nrm
    # residual of the second CR equation with the assembled double-precision stiffness (informational only)
    o['res_eq2_assembled'] = float(np.linalg.norm((d.APV @ wh - FV[d.iP]) / d.dP) / np.linalg.norm(FV[d.iP] / d.dP))
    if pert:
        ts = time.time()
        ms.release()
        wp = ms.solve(Fraw, delta=delta, seed=11)
        o['pert_cond_G'] = ms.diag['cond_G_scaled']
        ms.release()
        dw = wp - wh
        o['pert_delta'] = delta
        o['pert_abs_diff'] = float(np.sqrt(dw @ (d.MVV @ dw)))
        o['pert_rel_diff'] = o['pert_abs_diff'] / nrm
        o['t_pert'] = time.time() - ts
    if assembled_check:
        ts = time.time()
        try:
            d.factor()
            d.build_G()
            wa, _ = d.solve_cr(FV)
            dw = wa - wh
            o['assembled_abs_diff'] = float(np.sqrt(dw @ (d.MVV @ dw)))
            o['assembled_rel_diff'] = o['assembled_abs_diff'] / nrm
            o['assembled_bwd_err'] = d.diag['bwd_err']
        except (ValueError, np.linalg.LinAlgError, RuntimeError) as e:
            o['assembled_failed'] = f'{type(e).__name__}: {e}'
        o['t_assembled'] = time.time() - ts
    C = np.zeros(d.nb * d.nb)
    C[d.V] = wh
    o['sec'] = time.time() - t0
    o['maxrss_MB'] = cr.maxrss_mb()
    return o, C.reshape(d.nb, d.nb), d.S.T
