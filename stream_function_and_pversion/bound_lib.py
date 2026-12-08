"""Two-sided bound of Theorem 3.8 and the identity P_H omega = -P_H D (Theorem 3.2(d)) on strongly graded meshes.

AI-written (Claude, 2026-12-07) for the SINUM revision; not verified by the authors.

Imports the paper's scripts/cr_lshape_numerics.py (fields, Disc2D, u_ext, breakpoints) and scripts/mode_solver.py
(Half1D, ModeSolver) read-only and unchanged.  New here:
  * quad1d_mf: the 1D rule of cr_lshape_numerics.quad1d (q Gauss points per subcell, geometric refinement toward 0
    with `levels` dyadic levels in the cells touching 0, uniform refinement to width <= hq) in which the innermost
    subcell [0, delta], delta = 2^-levels h_1, is optionally integrated by a 6-point moment-fitted rule that is exact
    for s^(2 sigma-2), s^(sigma-1), 1, s^(2 sigma-1), s^sigma, s (s = t/delta).  These are the leading terms of
    line-singular integrands: Pi_y psi~_xx contains psi~_xx(x, 0) ~ |x|^(sigma-1) (a singularity along the whole
    segment x = 0 of a y-cell, not only at the corner), and Pi_x u contains u(0, y) ~ |y|^(sigma-1).
    tail='gauss' reproduces quad1d exactly.
  * Pi1D: the projection Pi of (2.3) for any spline space S (C^0 Q_p or C^{p-1} with C^0 at 0):
    Pi g = g(-1) + int Q g',  Q the L^2 projection onto S' (B-splines of degree p-1 on the same knot vector);
    (g', N_k) is evaluated by parts, (g', N_k) = sum_m g(t_m) [N_k(t_m^-) - N_k(t_m^+)] - int g N_k', so only values of
    g at the breakpoints and integrals of g are needed.  Coefficients of Pi g by cumulative sums, restarted at 0 with
    Pi g(0) = g(0) (Lemma 2.3(b,c)).
  * evaluate(): chunked passes over the tensor quadrature grid for the loads (f, tau), (omega, tau), (D, tau), the
    norms ||D||, e_x, e_y, ||u - P_R u||_R, and afterwards err, ||omega - P_V omega||, gamma = ||P_V omega - P_R u||;
    the mode solver gives omega_h and ||P_H g|| for g = omega, D, omega + D.
"""
import gc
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
from scipy.interpolate import BSpline

SCRIPTS = os.path.dirname(os.path.abspath(__file__))   # [rework 2026-12-07] local copies
sys.path.insert(0, SCRIPTS)
import cr_lshape_numerics as crn  # noqa: E402
from mode_solver import Half1D, ModeSolver  # noqa: E402

SIGMA = crn.SIGMA
HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.environ.get('BOUND_SCRATCH', '/tmp/claude-1000/s/837234823597/scratchpad')


def maxrss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ============================================================================ moment-fitted innermost rule
def _mf_rule(nn=6, dps=60):
    """nodes/weights on (0,1) exact for s^e, e in E (6 exponents); nodes = Gauss-Jacobi nodes for weight s^(2sigma-2)"""
    with mp.workdps(dps):
        s = mp.mpf(crn.SIGMA_MP)
        E = [2 * s - 2, s - 1, mp.mpf(0), 2 * s - 1, s, mp.mpf(1)][:nn]
        from scipy.special import roots_jacobi
        xj, _ = roots_jacobi(nn, 0.0, float(2 * s - 2))       # weight (1-x)^0 (1+x)^(2s-2) on [-1,1]
        nodes = [(mp.mpf(float(x)) + 1) / 2 for x in xj]
        A = mp.matrix([[nd ** e for nd in nodes] for e in E])
        rhs = mp.matrix([1 / (e + 1) for e in E])
        w = mp.lu_solve(A, rhs)
        return np.array([float(x) for x in nodes]), np.array([float(x) for x in w])


MF_NODES, MF_WEIGHTS = _mf_rule()


def quad1d_mf(b, q=10, levels=40, hq=1 / 8, tail='mf'):
    """crn.quad1d with optional moment-fitted innermost subcell (tail='mf'); tail='gauss' equals crn.quad1d"""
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
            if s0 == 0 and tail == 'mf':
                X.append(sgn * s1 * MF_NODES)
                W.append(s1 * MF_WEIGHTS)
                continue
            k = max(1, int(np.ceil((s1 - s0) / hq - 1e-12)))
            e = np.linspace(s0, s1, k + 1)
            for e0, e1 in zip(e[:-1], e[1:]):
                X.append(sgn * (e0 + 0.5 * (e1 - e0) * (g + 1)))
                W.append(0.5 * (e1 - e0) * w)
    X = np.concatenate(X)
    W = np.concatenate(W)
    o = np.argsort(X)
    return X[o], W[o]


# ============================================================================ univariate B-spline helpers
def bspline_vals_ders(T, k, X):
    """values (csr, nX x (len(T)-k-1)) and first derivatives (csr) of all degree-k B-splines on knot vector T"""
    nf = len(T) - k - 1
    B = BSpline.design_matrix(X, T, k).tocsr()
    if k == 0:
        return B, sp.csr_matrix((len(X), nf))
    Bm = BSpline.design_matrix(X, T, k - 1).tocsr()          # nf + 1 functions
    d1 = T[k:k + nf] - T[:nf]
    d2 = T[k + 1:k + 1 + nf] - T[1:1 + nf]
    c1 = np.where(d1 > 0, k / np.where(d1 > 0, d1, 1), 0)
    c2 = np.where(d2 > 0, k / np.where(d2 > 0, d2, 1), 0)
    dB = Bm[:, :nf] @ sp.diags(c1) - Bm[:, 1:nf + 1] @ sp.diags(c2)
    return B, dB.tocsr()


class Pi1D:
    """Pi of (2.3) for the spline space with knot vector T (degree p), breakpoints b, integration rule (X, W)."""

    def __init__(self, T, p, b, X, W):
        self.T, self.p, self.b, self.X, self.W = T, p, b, X, W
        nb = len(T) - p - 1
        self.nb = nb
        self.i0 = int(np.argmin(np.abs(b)))                    # index of breakpoint 0
        assert b[self.i0] == 0.0
        # S' basis: degree p-1 B-splines on T, indices 1..nb-1
        Nall, dNall = bspline_vals_ders(T, p - 1, X)
        self.N = Nall[:, 1:nb].tocsc()
        self.dN = dNall[:, 1:nb].tocsc()
        # exact Gram matrix of the S' basis (Gauss with p points per cell)
        gq, gw = np.polynomial.legendre.leggauss(p + 1)
        a, d = b[:-1], b[1:]
        Xg = (a[:, None] + 0.5 * (d - a)[:, None] * (gq + 1)).ravel()
        Wg = (0.5 * (d - a)[:, None] * gw).ravel()
        Ng = BSpline.design_matrix(Xg, T, p - 1).tocsr()[:, 1:nb]
        Mp = (Ng.T @ sp.diags(Wg) @ Ng).toarray()
        self.dM = 1 / np.sqrt(np.diag(Mp))
        self.choM = sla.cho_factor(self.dM[:, None] * Mp * self.dM[None, :])
        self.condM = float(np.linalg.cond(self.dM[:, None] * Mp * self.dM[None, :]))
        # one-sided values of the S' basis at the breakpoints by Lagrange extrapolation from p points per cell
        nbk = len(b)
        Jm = np.zeros((nbk, nb - 1))
        gl, _ = np.polynomial.legendre.leggauss(p)
        for c in range(nbk - 1):
            xs = 0.5 * (a[c] + d[c]) + 0.5 * (d[c] - a[c]) * gl
            Nv = BSpline.design_matrix(xs, T, p - 1).toarray()[:, 1:nb]    # (p, nb-1)
            for end, sgn, m in ((-1.0, -1.0, c), (1.0, 1.0, c + 1)):
                L = np.array([np.prod([(end - gl[k]) / (gl[j] - gl[k]) for k in range(p) if k != j])
                              for j in range(p)])
                val = L @ Nv                                     # N(t_m^+) for end=-1, N(t_m^-) for end=+1
                # jump N(t^-) - N(t^+): left-end value enters with -, right-end value with +
                Jm[m] += val if end > 0 else -val
        self.J = Jm
        self.h = (T[p + 1:p + nb] - T[1:nb]) / p                # (t_{i+p} - t_i)/p for i = 1..nb-1
        self.Bq = BSpline.design_matrix(X, T, p).tocsr()

    def coefs(self, G, Gb):
        """G: g at X (nX x ncol), Gb: g at the breakpoints (nbk x ncol) -> coefficients of Pi g (nb x ncol)"""
        r = self.J.T @ Gb - self.dN.T @ (self.W[:, None] * G)
        a = self.dM[:, None] * sla.cho_solve(self.choM, self.dM[:, None] * r)
        self.last_a = a
        inc = a * self.h[:, None]                               # c_i - c_{i-1}, i = 1..nb-1
        C = np.empty((self.nb, G.shape[1]))
        i0, nbk = self.i0, len(self.b)
        # left half: c_0 = g(-1), cumulative; right half restarted at c_{j0} = g(0), j0 = index of the B-spline at 0
        j0 = self.j0
        C[0] = Gb[0]
        C[1:j0 + 1] = Gb[0] + np.cumsum(inc[:j0], 0)
        self.last_mismatch0 = float(np.max(np.abs(C[j0] - Gb[i0]) / (np.abs(Gb[i0]) + np.abs(Gb).max(0) + 1e-300)))
        C[j0] = Gb[i0]
        C[j0 + 1:] = Gb[i0] + np.cumsum(inc[j0:], 0)
        self.last_mismatch1 = float(np.max(np.abs(C[-1] - Gb[nbk - 1]) / (np.abs(Gb).max(0) + 1e-300)))
        return C

    def apply(self, G, Gb):
        """Pi g at X, column-wise"""
        return self.Bq @ self.coefs(G, Gb)


def make_pi(S, X, W):
    P = Pi1D(S.T, S.p, S.b, X, W)
    P.j0 = S.i0                                                 # B-spline index with value 1 at 0
    return P


# ============================================================================ main evaluation
def evaluate(kind, p, n, beta, q=10, levels=40, hq=1 / 8, tail='mf', solve=True, chunk_pts=4e5,
             store_loads=None, verbose=True, pi_check=False, pert=False, delta=1e-15):
    t0 = time.time()
    tm = {}
    d = crn.Disc2D(kind, p, n, beta, 10, 2, 1.0)                # cheap default rule; replaced below
    S = d.S
    X, W = quad1d_mf(S.b, q, levels, hq, tail)
    S.X, S.W = X, W
    S.Bq, S.dBq = crn.bs_eval(S.T, p, X)
    B = sp.csr_matrix(S.Bq)
    nq, nb, b = len(X), d.nb, S.b
    nbk = len(b)
    Pi = make_pi(S, X, W)
    o = dict(kind=kind, p=p, n=n, beta=beta, q=q, levels=levels, hq=hq, tail=tail, nV=d.nV, nP=d.nP, nB=d.nB,
             nq1d=nq, h_min=float(b[n + 1]), aspect_max=float((b[-1] - b[-2]) / b[n + 1]),
             condM_Sprime_scaled=Pi.condM)
    if pi_check and kind == 'c0':
        PiV = crn.pi_c0_matrix(b, p, X, W)
        rng = np.random.default_rng(3)
        gtest = lambda x: np.sin(3 * x) + np.abs(x) ** 0.6 * np.cos(x) + (x > 0) * x ** 2
        Z = np.concatenate([X, b])
        old = PiV @ gtest(Z)
        new = Pi.apply(gtest(X)[:, None], gtest(b)[:, None])[:, 0]
        o['pi_vs_pi_c0_matrix'] = float(np.abs(old - new).max() / np.abs(old).max())
    # repro of S
    cS = np.random.default_rng(5).standard_normal(nb)
    Bb = BSpline.design_matrix(np.clip(b, -1, 1), S.T, p).toarray()
    sv = S.Bq @ cS
    o['pi_repro_S'] = float(np.abs(Pi.apply(sv[:, None], (Bb @ cS)[:, None])[:, 0] - sv).max() / np.abs(sv).max())
    inO_x = lambda XX, YY: ~((XX > 0) & (YY > 0))
    os.makedirs(SCRATCH, exist_ok=True)
    tag = f"{kind}_p{p}_n{n}_b{beta:.4f}_{os.getpid()}"
    U_path = os.path.join(SCRATCH, f'U_{tag}.npy')
    U = np.lib.format.open_memmap(U_path, mode='w+', dtype=np.float64, shape=(nq, nq))
    D1 = np.empty((nq, nq))
    Fl = np.zeros((nb, nb))
    Ol = np.zeros((nb, nb))
    Lu = np.zeros((nb, nb))
    Dl = np.zeros((nb, nb))
    ey2 = ex2 = nD2 = nD2_K4 = nU2 = 0.0
    rows = max(1, int(chunk_pts // nq))
    # ---- pass A: rows = x indices; Pi_y acts along axis 1
    ta = time.time()
    for i0 in range(0, nq, rows):
        sl = slice(i0, min(i0 + rows, nq))
        xs = X[sl]
        XX = np.repeat(xs[:, None], nq, 1)
        YY = np.repeat(X[None, :], len(xs), 0)
        fl = crn.fields(XX, YY, ('omega', 'f', 'pxx'))
        XB = np.repeat(xs[:, None], nbk, 1)
        YB = np.repeat(b[None, :], len(xs), 0)
        pxxb = crn.fields(XB, YB, ('pxx',))['pxx']
        Uc = crn.u_ext(XX, YY)
        Ub = crn.u_ext(XB, YB)
        D1c = fl['pxx'] - Pi.apply(fl['pxx'].T, pxxb.T).T
        D1[sl] = D1c
        U[sl] = Uc
        Wr = W[sl, None] * W[None, :]
        Wt = Wr * inO_x(XX, YY)
        Ey = Uc - Pi.apply(Uc.T, Ub.T).T
        ey2 += float(np.sum(Ey ** 2 * Wr))
        nU2 += float(np.sum(Uc ** 2 * Wr))
        Bs = B[sl]
        Fl += (Bs.T @ (fl['f'] * Wt)) @ B
        Ol += (Bs.T @ (fl['omega'] * Wt)) @ B
        Lu += (Bs.T @ (Uc * Wr)) @ B
    tm['passA'] = time.time() - ta
    # ---- pass B: columns = y indices; Pi_x acts along axis 0
    tb = time.time()
    for j0 in range(0, nq, rows):
        sl = slice(j0, min(j0 + rows, nq))
        ys = X[sl]
        XX = np.repeat(X[:, None], len(ys), 1)
        YY = np.repeat(ys[None, :], nq, 0)
        pyy = crn.fields(XX, YY, ('pyy',))['pyy']
        XB = np.repeat(b[:, None], len(ys), 1)
        YB = np.repeat(ys[None, :], nbk, 0)
        pyyb = crn.fields(XB, YB, ('pyy',))['pyy']
        Ub = crn.u_ext(XB, YB)
        Uc = np.asarray(U[:, sl])
        Dc = D1[:, sl] + (pyy - Pi.apply(pyy, pyyb))
        msk = inO_x(XX, YY)
        Wr = W[:, None] * W[None, sl]
        nD2 += float(np.sum(Dc ** 2 * Wr * msk))
        nD2_K4 += float(np.sum(Dc ** 2 * Wr * ~msk))
        Dl += (B.T @ (Dc * Wr * msk)) @ B[sl]
        Ex = Uc - Pi.apply(Uc, Ub)
        ex2 += float(np.sum(Ex ** 2 * Wr))
    tm['passB'] = time.time() - tb
    o['pi_mismatch_at_0'] = Pi.last_mismatch0
    del D1
    U.flush()
    del U
    gc.collect()
    # ---- P_R u (L^2(R) projection onto S x S)
    M1 = S.M['n'] + S.M['p']
    dm = 1 / np.sqrt(np.diag(M1))
    cho1 = sla.cho_factor(dm[:, None] * M1 * dm[None, :])
    Minv = lambda Z: dm[:, None] * sla.cho_solve(cho1, dm[:, None] * Z)
    Cu = Minv(Minv(Lu).T).T
    # loads over V
    V = d.V
    Fv, Ov, Dv = Fl.ravel()[V], Ol.ravel()[V], Dl.ravel()[V]
    if store_loads:
        np.savez(store_loads, Fl=Fl, Ol=Ol, Dl=Dl, X=X, W=W, V=V)
    # ---- P_V omega
    cb = d.mass_solve(Ov)
    Cb = np.zeros(nb * nb)
    Cb[V] = cb
    Cb = Cb.reshape(nb, nb)
    o['res_mass_rel'] = d.diag.get('res_mass_rel')
    # ---- mode solver
    if solve:
        ts = time.time()
        h1 = Half1D(kind, p, n, beta, verbose=verbose)
        ms = ModeSolver(d, h1)
        ms.setup(verbose=verbose)
        wh = ms.solve(Fl, extra_loads=[Ov, Dv, Ov + Dv])
        nPHom, nPHD, nPHsum = ms.extra_PH_norms
        o['diag'] = dict(ms.diag, half1d=dict(m=h1.m, dps=h1.dps, check_orth=h1.check_orth, check_eig=h1.check_eig,
                                               check_harm=h1.check_harm))
        o.update(PH_omega=nPHom, PH_D=nPHD, PH_sum=nPHsum, identity_rel=nPHsum / nPHom)
        tm['solve'] = time.time() - ts
        if pert:
            # reliability test as in cr_lshape_numerics.run_case, extended to the projections: all double data of
            # the solve (mode-solver data, mass matrix, f-load) and the loads of omega and D perturbed by delta
            tp = time.time()
            rng = np.random.default_rng(23)
            pl = lambda v: v * (1 + delta * rng.uniform(-1, 1, v.shape))
            Ovp, Dvp = pl(Ov), pl(Dv)
            ms.release()
            wp = ms.solve(Fl, delta=delta, seed=11, extra_loads=[Ovp, Dvp, Ovp + Dvp])
            dw = wp - wh
            pom, pD, psum = ms.extra_PH_norms
            o.update(pert_delta=delta, pert_unc_over_err=None, pert_PH_omega=pom, pert_PH_D=pD, pert_PH_sum=psum,
                     pert_identity_rel=psum / pom, pert_cond_G=ms.diag['cond_G_scaled'],
                     pert_abs_diff_wh=float(np.sqrt(dw @ (d.MVV @ dw))))
            tm['pert'] = time.time() - tp
        ms.release()
        del ms
        gc.collect()
        Cw = np.zeros(nb * nb)
        Cw[V] = wh
        Cw = Cw.reshape(nb, nb)
    # ---- pass C: errors with U from disk
    tc = time.time()
    Ur = np.load(U_path, mmap_mode='r')
    err2 = alpha2 = gamma2 = b2 = nO2 = 0.0
    CuB = Cu @ B.T.toarray()
    CbB = Cb @ B.T.toarray()
    CwB = Cw @ B.T.toarray() if solve else None
    for i0 in range(0, nq, rows):
        sl = slice(i0, min(i0 + rows, nq))
        Uc = np.asarray(Ur[sl])
        XX = np.repeat(X[sl, None], nq, 1)
        YY = np.repeat(X[None, :], XX.shape[0], 0)
        Wr = W[sl, None] * W[None, :]
        Wt = Wr * inO_x(XX, YY)
        Bs = B[sl]
        PRu = Bs @ CuB
        PVo = Bs @ CbB
        b2 += float(np.sum((Uc - PRu) ** 2 * Wr))
        alpha2 += float(np.sum((Uc - PVo) ** 2 * Wt))
        gamma2 += float(np.sum((PVo - PRu) ** 2 * Wt))
        nO2 += float(np.sum(Uc ** 2 * Wt))
        if solve:
            err2 += float(np.sum((Uc - Bs @ CwB) ** 2 * Wt))
    tm['passC'] = time.time() - tc
    del Ur
    try:
        os.remove(U_path)
    except OSError:
        pass
    ex, ey, bR, alpha, gamma = np.sqrt(ex2), np.sqrt(ey2), np.sqrt(b2), np.sqrt(alpha2), np.sqrt(gamma2)
    e = np.sqrt(ex2 + ey2)
    o.update(ex=ex, ey=ey, e=e, bR=bR, best=alpha, gamma=gamma, norm_D=np.sqrt(nD2), norm_D_K4=np.sqrt(nD2_K4),
             norm_omega=np.sqrt(nO2), norm_u_R=np.sqrt(nU2))
    if solve:
        err = np.sqrt(err2)
        PHD = o['PH_D']
        lower = np.sqrt(PHD ** 2 + alpha2)
        inter = np.sqrt(PHD ** 2 + (bR + e) ** 2)
        upper = np.sqrt(PHD ** 2 + 4 * e ** 2)
        sharp = np.sqrt(PHD ** 2 + alpha2 + (gamma + e) ** 2)       # alpha^2 + (gamma+e)^2 step of the proof
        if pert:
            o['pert_unc_over_err'] = o['pert_abs_diff_wh'] / err
            o['pert_PHD_rel_change'] = abs(o['pert_PH_D'] - PHD) / PHD
        o.update(err=err, ratio_best=err / alpha, lower=lower, inter=inter, upper=upper, sharp=sharp,
                 q_lower=err / lower, q_inter=err / inter, q_upper=err / upper, q_sharp=err / sharp,
                 PHD_over_err=PHD / err, best_over_err=alpha / err,
                 middle2_over_err2=(err2 - alpha2 - o['PH_omega'] ** 2) / err2,
                 lower_ok=bool(lower <= err * (1 + 1e-10)), inter_ok=bool(err <= inter), upper_ok=bool(err <= upper),
                 chain_ok=bool(inter <= upper * (1 + 1e-12)), b_le_e=bool(bR <= e))
    o['times'] = tm
    o['sec'] = time.time() - t0
    o['maxrss_MB'] = maxrss_mb()
    return o


def meta():
    return dict(sigma=SIGMA, numpy=np.__version__, scipy=scipy.__version__, omp=os.environ.get('OMP_NUM_THREADS'),
                mf_nodes=MF_NODES.tolist(), mf_weights=MF_WEIGHTS.tolist(), date=time.strftime('%Y-%m-%d %H:%M:%S'))


def dump(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def fmt(o):
    s = (f"{o['kind']:5s} p={o['p']} beta={o['beta']:.4f} n={o['n']:4d} nV={o['nV']:7d} nq={o['nq1d']} "
         f"tail={o['tail']} L={o['levels']} q={o['q']}")
    if 'err' in o:
        s += (f" err={o['err']:.6e} PHD={o['PH_D']:.4e} PHom={o['PH_omega']:.4e} idres={o['identity_rel']:.1e}"
              f" ex={o['ex']:.4e} ey={o['ey']:.4e} bR={o['bR']:.4e} best={o['best']:.4e}"
              f" qL={o['q_lower']:.4f} qI={o['q_inter']:.4f} qU={o['q_upper']:.4f} qS={o['q_sharp']:.4f}"
              f" PHD/err={o['PHD_over_err']:.4f} best/err={o['best_over_err']:.4f}")
    else:
        s += f" ex={o['ex']:.6e} ey={o['ey']:.6e} |D|={o['norm_D']:.6e} bR={o['bR']:.6e}"
    s += f" asp={o['aspect_max']:.1e} {o['sec']:.0f}s rss={o['maxrss_MB']:.0f}MB"
    return s
