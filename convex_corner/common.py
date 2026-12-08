"""Shared code for the convex-corner and second-mode experiments (SINUM revision 2026-12-06, repro/convex).

AI-written (Claude, 2026-12-06); not verified by the authors.

Imports the original driver scripts/cr_lshape_numerics.py (module `cr`) without editing it and redirects four of its
module-level names at run time (monkeypatching, documented in README.md):
    cr.breakpoints : two-ended graded mesh t_j = G(j/n), G = regularized incomplete beta I_tau(beta, beta_c), mirrored;
                     Space1D/Disc2D are called with beta = (beta, beta_c) (they only pass beta on to breakpoints)
    cr.quad1d      : the original rule plus geometric subdivision toward the outer ends +-1 (convex corners)
    cr.fields      : manufactured fields of experiment 1 (S_1 b + A chi Re(r_c^{1+lam} Phi_lam)) or, via cr.SF, of
                     experiment 2 (S_2 b)
    cr.SF          : (experiment 2 only) the lambdified corner function S_2 instead of S_1
The mode solver is the copy mode_solver_bp.py (Half1D accepts arbitrary half-interval breakpoints).
"""
import os
import sys
import time

import mpmath as mp
import numpy as np
import sympy as sy

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.abspath(os.path.join(HERE, '..', 'main_numerics'))
sys.path.insert(0, HERE)
sys.path.insert(1, SCRIPTS)
import cr_lshape_numerics as cr  # noqa: E402
from mode_solver_bp import Half1D, ModeSolver  # noqa: E402

mp.mp.dps = 40
SIGMA = cr.SIGMA
ORIG = dict(fields=cr.fields, breakpoints=cr.breakpoints, quad1d=cr.quad1d, SF=cr.SF)

# ===================================================================================== convex corner mode
# Right-angle clamped wedge 0 < theta < pi/2, modes r^{1+lam} Phi(theta), Phi = a cos((lam+1)t) + b sin((lam+1)t)
# + c cos((lam-1)t) + d sin((lam-1)t), Phi = Phi' = 0 at theta = 0, pi/2  <=>  sin^2(lam pi/2) = lam^2.
# With vartheta = theta - pi/4 the problem splits into modes even in vartheta (sin(lam pi/2) = -lam) and odd modes
# (sin(lam pi/2) = +lam).  The leading complex root lam = kappa + i tau solves the EVEN equation (checked in verify),
#     Phi(vartheta) = A cos((lam+1) vartheta) + B cos((lam-1) vartheta),  A = -B cos((lam-1)pi/4) / cos((lam+1)pi/4)
# (Phi(pi/4) = 0; Phi'(pi/4) = 0 is then equivalent to sin(lam pi/2) = -lam).  Vorticity:
#     -Delta(r^{1+lam} Phi) = r^{lam-1} Theta_c,  Theta_c(vartheta) = -4 lam B cos((lam-1) vartheta),
# and B is fixed by Theta_c(vartheta) = cos((lam-1) vartheta) / max_vartheta |cos((lam-1) vartheta)|, i.e. max|Theta_c| = 1
# (complex modulus) and Theta_c real positive on the bisector.
LAM = mp.findroot(lambda l: mp.sin(l * mp.pi / 2) + l, mp.mpc(2.74, 1.12))
KAPPA, TAU = float(LAM.real), float(LAM.imag)


def _convex_coeffs():
    lam = LAM
    a4 = mp.pi / 4
    cmax = max(abs(mp.cos((lam - 1) * a4 * k / 200)) for k in range(0, 201))   # |cos| increases away from 0
    B = -1 / (4 * lam * cmax)
    A = -B * mp.cos((lam - 1) * a4) / mp.cos((lam + 1) * a4)
    return A, B, cmax


CA_MP, CB_MP, CMAX_MP = _convex_coeffs()

# cutoff chi(r) = 1 (r <= R0), 0 (r >= R1), C^infinity: chi = g(1-s) / (g(1-s) + g(s)), s = (r-R0)/(R1-R0), g = exp(-1/t)
R0, R1 = 0.3, 0.6
CORNER = (-1.0, -1.0)


def _build_convex():
    r, th = sy.symbols('r theta', positive=True)
    lam = sy.Float(str(LAM.real), 35) + sy.I * sy.Float(str(LAM.imag), 35)
    CA = sy.Float(str(CA_MP.real), 35) + sy.I * sy.Float(str(CA_MP.imag), 35)
    CB = sy.Float(str(CB_MP.real), 35) + sy.I * sy.Float(str(CB_MP.imag), 35)
    vt = th - sy.pi / 4
    Phi = CA * sy.cos((lam + 1) * vt) + CB * sy.cos((lam - 1) * vt)
    V = r ** (1 + lam) * Phi
    chi = sy.Function('chi')(r)
    cs = sy.symbols('c0:5')
    lap = lambda e: sy.diff(e, r, 2) + sy.diff(e, r) / r + sy.diff(e, th, 2) / r ** 2
    Dx = lambda e: sy.cos(th) * sy.diff(e, r) - sy.sin(th) / r * sy.diff(e, th)
    Dy = lambda e: sy.sin(th) * sy.diff(e, r) + sy.cos(th) / r * sy.diff(e, th)
    psi = chi * V
    ex = dict(psi=psi, px=Dx(psi), py=Dy(psi), omega=-lap(psi))
    ex['f'] = lap(lap(psi))

    def sub(e):
        e = sy.expand(e.doit())
        for k in range(4, -1, -1):
            e = e.subs(sy.Derivative(chi, (r, k)) if k > 0 else chi, cs[k])
        return e

    ex = {k: sub(v) for k, v in ex.items()}
    # f: drop the c0 (= chi) coefficient, which is Delta^2 V = 0 exactly (checked numerically in verify)
    f_c0 = ex['f'].coeff(cs[0])
    ex['f'] = sy.expand(ex['f'] - f_c0 * cs[0])
    funcs = {k: sy.lambdify((r, th) + cs, v, 'numpy') for k, v in ex.items()}
    funcs['_bih'] = sy.lambdify((r, th), f_c0, 'numpy')
    # chi and its derivatives on the transition
    s = sy.symbols('s', positive=True)
    g = lambda t: sy.exp(-1 / t)
    chis = g(1 - s) / (g(1 - s) + g(s))
    dch = [sy.lambdify(s, sy.diff(chis, s, k) / (R1 - R0) ** k, 'numpy') for k in range(5)]
    sym = dict(r=r, th=th, V=V, Phi=Phi, lam=lam, chi_s=chis, s=s)
    return funcs, dch, sym


CF, DCHI, CSYM = _build_convex()


def chi_derivs(R):
    """[chi, chi', ..., chi''''] at radii R"""
    R = np.asarray(R, float)
    S = (R - R0) / (R1 - R0)
    mid = (S > 0) & (S < 1)
    Sm = np.where(mid, S, 0.5)
    out = []
    for k in range(5):
        v = np.where(mid, DCHI[k](Sm), 0.0)
        if k == 0:
            v = np.where(S <= 0, 1.0, v)
        out.append(v)
    return out


def convex_fields(X, Y, keys=('omega',)):
    """fields of chi(r_c) Re(r_c^{1+lam} Phi(theta_c)) about c = (-1,-1) (amplitude 1); zero for r_c >= R1"""
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    U, Vv = X - CORNER[0], Y - CORNER[1]
    R = np.hypot(U, Vv)
    m = (R < R1) & (R > 0) & (U >= 0) & (Vv >= 0)
    out = {k: np.zeros(X.shape) for k in keys}
    if not m.any():
        return out
    Rm, Tm = R[m], np.arctan2(Vv[m], U[m])
    ch = chi_derivs(Rm)
    for k in keys:
        out[k][m] = np.real(CF[k](Rm, Tm, *ch))
    return out


# ===================================================================================== second re-entrant mode
def wedge_mode(lam, w=3 * mp.pi / 2):
    """real null vector of the clamped wedge conditions for F(phi) = c1 cos((l+1)phi) + c2 sin((l+1)phi)
    + c3 cos((l-1)phi) + c4 sin((l-1)phi) on [0, w], normalized as in cr.wedge_coeffs (max|Theta| = 1, Theta = +1 at
    the extremum)."""
    m1, m2 = lam + 1, lam - 1
    rows = [[1, 0, 1, 0], [0, m1, 0, m2],
            [mp.cos(m1 * w), mp.sin(m1 * w), mp.cos(m2 * w), mp.sin(m2 * w)],
            [-m1 * mp.sin(m1 * w), m1 * mp.cos(m1 * w), -m2 * mp.sin(m2 * w), m2 * mp.cos(m2 * w)]]
    Mx = mp.matrix(rows)
    U, S, Vh = mp.svd_r(Mx)
    c = [Vh[3, j] for j in range(4)]
    resid = mp.norm(Mx * mp.matrix(c)) / mp.norm(Mx)
    theta = lambda ph: -4 * lam * (c[2] * mp.cos(m2 * ph) + c[3] * mp.sin(m2 * ph))
    grid = [w * k / 4000 for k in range(4001)]
    vals = [theta(g) for g in grid]
    k = max(range(len(vals)), key=lambda i: abs(vals[i]))
    if 0 < k < len(vals) - 1:
        phm = mp.findroot(lambda ph: mp.diff(theta, ph), grid[k])
        vm = theta(phm)
    else:
        phm, vm = grid[k], vals[k]
    return [x / vm for x in c], float(resid), float(S[3] / S[0]), float(phm)


LAM2 = mp.findroot(lambda s: mp.sin(3 * mp.pi * s / 2) + s, mp.mpf('0.9085'))


def build_S_funcs(lam, coef):
    """copy of cr._build_S_funcs for an arbitrary real exponent lam and coefficients coef (same orientation)"""
    r, ph = sy.symbols('r phi', positive=True)
    sg = sy.Float(str(lam), 35)
    c = [sy.Float(str(x), 35) for x in coef]
    m1, m2 = sg + 1, sg - 1
    F = c[0] * sy.cos(m1 * ph) + c[1] * sy.sin(m1 * ph) + c[2] * sy.cos(m2 * ph) + c[3] * sy.sin(m2 * ph)
    S = r ** m1 * F
    Dx = lambda e: -sy.sin(ph) * sy.diff(e, r) - sy.cos(ph) / r * sy.diff(e, ph)
    Dy = lambda e: sy.cos(ph) * sy.diff(e, r) - sy.sin(ph) / r * sy.diff(e, ph)
    Sx, Sy = Dx(S), Dy(S)
    L = r ** m2 * (m1 ** 2 * F + sy.diff(F, ph, 2))
    ex = dict(S=S, Sx=Sx, Sy=Sy, Sxx=Dx(Sx), Sxy=Dy(Sx), Syy=Dy(Sy), L=L, Lx=Dx(L), Ly=Dy(L))
    return {k: sy.lambdify((r, ph), v, 'numpy') for k, v in ex.items()}, (r, ph, S)


# ===================================================================================== meshes
_GCACHE = {}


def half_breakpoints(n, beta, beta_c):
    """t_j = I_{j/n}(beta, beta_c), j = 0..n (mpmath, rounded once); beta_c = 1 gives (j/n)^beta"""
    key = (n, float(beta), float(beta_c))
    if key not in _GCACHE:
        with mp.workdps(50):
            a, b = mp.mpf(float(beta)), mp.mpf(float(beta_c))
            t = [0.0] + [float(mp.betainc(a, b, 0, mp.mpf(j) / n, regularized=True)) for j in range(1, n)] + [1.0]
        _GCACHE[key] = np.array(t)
    return _GCACHE[key]


def breakpoints2(n, beta):
    """replacement for cr.breakpoints: beta = (beta, beta_c) or a float (power mesh)"""
    if np.ndim(beta) == 0:
        beta = (float(beta), 1.0)
    t = half_breakpoints(n, *beta)
    return np.concatenate([-t[::-1], t[1:]]) + 0.0


def mesh_check(beta, beta_c, ns=(8, 16, 32, 64, 128, 256, 512, 1024)):
    """min and max over j and n of h_j n / w_j, w_j = min((j/n)^(beta-1), ((n+1-j)/n)^(beta_c-1))  (Assumption 4.1)"""
    lo, hi = np.inf, 0.0
    for n in ns:
        t = half_breakpoints(n, beta, beta_c)
        h = np.diff(t)
        j = np.arange(1, n + 1)
        w = np.minimum((j / n) ** (beta - 1), ((n + 1 - j) / n) ** (beta_c - 1))
        q = h * n / w
        lo, hi = min(lo, q.min()), max(hi, q.max())
    return float(lo), float(hi)


def quad1d2(b, q=10, levels=40, hq=1 / 8, levels_end=24):
    """cr.quad1d plus geometric subdivision of the two outer cells toward -1 and +1 (levels_end dyadic levels)"""
    X, W = ORIG['quad1d'](b, q, levels, hq)
    g, w = np.polynomial.legendre.leggauss(q)
    out_X, out_W = [X], [W]
    for sgn in (-1.0, 1.0):
        lo_c, hi_c = (b[0], b[1]) if sgn < 0 else (b[-2], b[-1])
        keep = ~((X >= lo_c) & (X <= hi_c))
        out_X[0], out_W[0] = out_X[0][keep], out_W[0][keep]
        X, W = out_X[0], out_W[0]
        L = hi_c - lo_c
        # distances from the end: 0 < d < L, geometric points L 2^-k, then uniform to width <= hq
        pts = [0.0] + [L * 0.5 ** k for k in range(levels_end, -1, -1)]
        for s0, s1 in zip(pts[:-1], pts[1:]):
            k = max(1, int(np.ceil((s1 - s0) / hq - 1e-12)))
            e = np.linspace(s0, s1, k + 1)
            for e0, e1 in zip(e[:-1], e[1:]):
                dd = e0 + 0.5 * (e1 - e0) * (g + 1)
                out_X.append(sgn * (1.0 - dd))
                out_W.append(0.5 * (e1 - e0) * w)
    X = np.concatenate(out_X)
    W = np.concatenate(out_W)
    o = np.argsort(X)
    return X[o], W[o]


# ===================================================================================== experiment setup
class Setup:
    """global state of the manufactured solution: 'exp1' (amplitude A of the convex term) or 'exp2'"""
    mode = 'exp1'
    A = 1.0
    f_convex_on_grid = False     # the convex part of f is integrated by the fine local rule convex_load_fine
    fine_h, fine_q = 1 / 64, 16


def fields_total(X, Y, keys=('omega',)):
    out = ORIG['fields'](X, Y, keys)          # uses cr.SF (S_1 or S_2)
    if Setup.mode == 'exp1' and Setup.A != 0:
        kk = tuple(k for k in keys if k != 'f' or Setup.f_convex_on_grid)
        c = convex_fields(X, Y, kk)
        for k in kk:
            out[k] = out[k] + Setup.A * c[k]
    return out


def convex_load_fine(d, hf=None, qf=None):
    """raw load matrix (A f_c, B_i B_j) of the convex part of f = Delta^2 psi.  f_c is smooth and supported in the
    annulus R0 < r_c < R1, but the C^infinity cutoff has large derivatives, so the global rule (subcells <= 1/8,
    10 points) is not accurate enough there (quadcheck: 1e-4 relative in the CR error).  Local tensor rule on
    [-1, -1+R1]^2: every mesh cell is cut at the mesh breakpoints and subdivided uniformly to width <= hf, qf Gauss
    points per subcell."""
    hf = hf or Setup.fine_h
    qf = qf or Setup.fine_q
    S = d.S
    b = S.b
    g, w = np.polynomial.legendre.leggauss(qf)
    lo, hi = CORNER[0], CORNER[0] + R1
    X, W = [], []
    for a, c in zip(b[:-1], b[1:]):
        a2, c2 = max(a, lo), min(c, hi)
        if c2 <= a2:
            continue
        k = max(1, int(np.ceil((c2 - a2) / hf - 1e-12)))
        e = np.linspace(a2, c2, k + 1)
        for e0, e1 in zip(e[:-1], e[1:]):
            X.append(e0 + 0.5 * (e1 - e0) * (g + 1))
            W.append(0.5 * (e1 - e0) * w)
    X, W = np.concatenate(X), np.concatenate(W)
    B, _ = cr.bs_eval(S.T, S.p, X)
    out = np.zeros((B.shape[1], B.shape[1]))
    rows = max(1, int(4e5 // len(X)))
    for i0 in range(0, len(X), rows):
        sl = slice(i0, min(i0 + rows, len(X)))
        XX, YY = np.meshgrid(X[sl], X, indexing='ij')
        F = Setup.A * convex_fields(XX, YY, ('f',))['f']
        out += B[sl].T @ (F * W[sl, None] * W[None, :]) @ B
    return out, len(X)


def install(mode='exp1', A=1.0, quad_end=True):
    Setup.mode, Setup.A = mode, A
    cr.breakpoints = breakpoints2
    cr.quad1d = quad1d2 if quad_end else ORIG['quad1d']
    cr.fields = fields_total
    if mode == 'exp2':
        coef, _, _, _ = wedge_mode(LAM2)
        cr.SF, _ = build_S_funcs(LAM2, coef)
    else:
        cr.SF = ORIG['SF']


def parts_loads(d, keys):
    """raw load matrices (g, B_i B_j)_Omega over V for the separate parts of omega (re-entrant / convex)"""
    S = d.S
    X, W, B = S.X, S.W, S.Bq
    nq, nb = len(X), d.nb
    Ls = {k: np.zeros((nb, nb)) for k in keys}
    for sl in d._chunks():
        XX = np.repeat(X[sl, None], nq, 1)
        YY = np.repeat(X[None, :], XX.shape[0], 0)
        Wt = W[sl, None] * W[None, :] * ~((XX > 0) & (YY > 0))
        if 'reent' in keys:
            Ls['reent'] += B[sl].T @ (ORIG['fields'](XX, YY, ('omega',))['omega'] * Wt) @ B
        if 'convex' in keys:
            Ls['convex'] += B[sl].T @ (Setup.A * convex_fields(XX, YY, ('omega',))['omega'] * Wt) @ B
    return {k: v.ravel()[d.V] for k, v in Ls.items()}


def errors3(d, coefV, OM, rdisk=0.25, part=None):
    """global error, error in B(0, rdisk), error in B(c, rdisk), c = (-1,-1), and norms; OM = target on the grid
    (or part: callable(XX, YY) giving the target)"""
    S = d.S
    X, W, B = S.X, S.W, S.Bq
    nq, nb = len(X), d.nb
    C = np.zeros(nb * nb)
    C[d.V] = coefV
    C = C.reshape(nb, nb)
    CB = C @ B.T
    acc = np.zeros(6)
    for sl in d._chunks():
        XX = np.repeat(X[sl, None], nq, 1)
        YY = np.repeat(X[None, :], XX.shape[0], 0)
        Wt = W[sl, None] * W[None, :] * ~((XX > 0) & (YY > 0))
        W0 = Wt * (np.hypot(XX, YY) < rdisk)
        Wc = Wt * (np.hypot(XX - CORNER[0], YY - CORNER[1]) < rdisk)
        T = OM[sl] if part is None else part(XX, YY)
        E2 = (T - B[sl] @ CB) ** 2
        O2 = T ** 2
        acc += [np.sum(E2 * Wt), np.sum(E2 * W0), np.sum(E2 * Wc), np.sum(O2 * Wt), np.sum(O2 * W0),
                np.sum(O2 * Wc)]
    return np.sqrt(acc)


def run_case(kind, p, n, beta, beta_c, q=10, levels=40, hq=1 / 8, pert=True, delta=1e-15, parts=True):
    """one discretization on the (beta, beta_c) mesh: CR error, best approximation (total and per part), disks
    about 0 and (-1,-1), mode-solver diagnostics and the perturbation (reliability) test"""
    t0 = time.time()
    d = cr.Disc2D(kind, p, n, (beta, beta_c), q, levels, hq)
    Fl, Ol, OM = d.grid_pass()
    nq_fine = 0
    if Setup.mode == 'exp1' and Setup.A != 0 and not Setup.f_convex_on_grid:
        Fc, nq_fine = convex_load_fine(d)
        d.Fraw = d.Fraw + Fc
        Fl = d.Fraw.ravel()[d.V]
    tb = half_breakpoints(n, beta, beta_c)
    hb = np.diff(tb)
    o = dict(kind=kind, p=p, n=n, beta=beta, beta_c=beta_c, A=Setup.A, mode=Setup.mode, q=q, levels=levels, hq=hq,
             nV=d.nV, nP=d.nP, nB=d.nB, nq1d=len(d.S.X), nq1d_fine_f=nq_fine, fine_h=Setup.fine_h,
             fine_q=Setup.fine_q, h_first=float(hb[0]), h_last=float(hb[-1]),
             h_max=float(hb.max()))
    h1 = Half1D(kind, p, n, (round(beta, 4), beta_c), bp_half=tb)
    ms = ModeSolver(d, h1)
    ms.blk = int(os.environ.get('CONVEX_BLK', ms.blk))   # column block of the low-memory path (memory vs time)
    o['blk'] = ms.blk
    ms.setup()
    wh = ms.solve(d.Fraw, extra_loads=[Ol])
    o['diag'] = dict(ms.diag, half1d=dict(m=h1.m, dps=h1.dps, check_orth=h1.check_orth, check_eig=h1.check_eig,
                                           check_harm=h1.check_harm, mu_min=float(h1.mu_d[0]),
                                           mu_max=float(h1.mu_d[-1]), t=h1.time))
    o['PH_omega'] = ms.extra_PH_norms[0]
    o['t_half1d'], o['t_setup_modes'], o['t_U'], o['t_solve'] = h1.time, ms.t_setup, ms.t_U, ms.t_solve
    e = errors3(d, wh, OM)
    cb = d.mass_solve(Ol)
    b = errors3(d, cb, OM)
    o.update(err=e[0], err_disk0=e[1], err_diskc=e[2], norm_omega=e[3], norm_omega_disk0=e[4],
             norm_omega_diskc=e[5], best=b[0], best_disk0=b[1], best_diskc=b[2], ratio=e[0] / b[0],
             ratio_disk0=e[1] / b[1], ratio_diskc=e[2] / b[2] if b[2] > 0 else float('nan'),
             res_mass_rel=d.diag.get('res_mass_rel'))
    if parts and Setup.mode == 'exp1' and Setup.A != 0:
        # L2 best approximation of the two parts separately (the CR solution is computed for the sum only)
        Lp = parts_loads(d, ('reent', 'convex'))
        for k, fn in (('reent', lambda XX, YY: ORIG['fields'](XX, YY, ('omega',))['omega']),
                      ('convex', lambda XX, YY: Setup.A * convex_fields(XX, YY, ('omega',))['omega'])):
            cbk = d.mass_solve(Lp[k])
            bk = errors3(d, cbk, None, part=fn)
            o[f'best_{k}'], o[f'best_{k}_disk0'], o[f'best_{k}_diskc'] = bk[0], bk[1], bk[2]
            o[f'norm_{k}'], o[f'norm_{k}_disk0'], o[f'norm_{k}_diskc'] = bk[3], bk[4], bk[5]
    o['res_eq2_assembled'] = float(np.linalg.norm((d.APV @ wh - Fl[d.iP]) / d.dP) / np.linalg.norm(Fl[d.iP] / d.dP))
    if pert:
        ts = time.time()
        ms.release()
        wp = ms.solve(d.Fraw, delta=delta, seed=11)
        o['pert_cond_G'] = ms.diag['cond_G_scaled']
        ms.release()
        dw = wp - wh
        o['pert_delta'] = delta
        o['pert_rel_diff'] = float(np.sqrt(dw @ (d.MVV @ dw)) / np.sqrt(wh @ (d.MVV @ wh)))
        o['pert_abs_diff'] = float(np.sqrt(dw @ (d.MVV @ dw)))
        o['num_unc_over_err'] = o['pert_abs_diff'] / e[0]
        o['reliable'] = bool(o['num_unc_over_err'] < 1e-2)
        o['t_pert'] = time.time() - ts
    o['sec'] = time.time() - t0
    o['maxrss_MB'] = cr.maxrss_mb()
    return o


def fmt(o):
    dg = o['diag']
    s = (f"{o['kind']:5s} p={o['p']} beta={o['beta']:.4f} bc={o['beta_c']:g} n={o['n']:4d} nV={o['nV']:7d} "
         f"err={o['err']:.4e} best={o['best']:.4e} ratio={o['ratio']:.3f} d0={o['err_disk0']:.3e} "
         f"dc={o['err_diskc']:.3e} (best {o['best_diskc']:.3e})")
    if 'best_convex' in o:
        s += f" bestR={o['best_reent']:.3e} bestC={o['best_convex']:.3e}"
    s += (f" | condG={dg['cond_G_scaled']:.1e} condAG={dg['cond_AGamma_scaled']:.1e} orth={dg['orth_PH_omegah_rel']:.0e}"
          f" {o['sec']:.0f}s rss={o['maxrss_MB']:.0f}MB")
    if 'num_unc_over_err' in o:
        s += f" | unc/err={o['num_unc_over_err']:.1e}"
    return s


def add_rates(rows):
    keys = ('err', 'best', 'err_disk0', 'best_disk0', 'err_diskc', 'best_diskc', 'best_reent', 'best_convex')
    for a, c in zip(rows[:-1], rows[1:]):
        L = np.log(c['n'] / a['n'])
        for k in keys:
            if k in a and k in c and a[k] > 0 and c[k] > 0:
                c['rate_' + k] = float(np.log(a[k] / c[k]) / L)


def meta():
    import scipy
    return dict(sigma=SIGMA, kappa=KAPPA, tau=TAU, lam_mp=str(LAM), lam2=float(LAM2), A=Setup.A, mode=Setup.mode,
                chi=f'C^inf cutoff, 1 for r_c<{R0}, 0 for r_c>{R1}', numpy=np.__version__, scipy=scipy.__version__,
                omp=os.environ.get('OMP_NUM_THREADS'), openblas=os.environ.get('OPENBLAS_NUM_THREADS'),
                date=time.strftime('%Y-%m-%d %H:%M:%S'))


def est_nV(kind, p, n):
    return cr.est_nV(kind, p, n)
