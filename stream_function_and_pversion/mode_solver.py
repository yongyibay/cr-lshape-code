"""Cancellation-free solver for the Ciarlet-Raviart system on the L-shaped domain with tensor B-splines on strongly
graded meshes (used by cr_lshape_numerics.py).

Why: on power-graded tensor meshes the cells along the lines x = 0 and y = 0 far from the origin have aspect ratios
~ beta n^(beta-1), and the 1D hat function at 0 has support n^(-beta).  Assembled stiffness entries then add terms of
very different size (Kx My + Mx Ky), and double-precision rounding destroys the small ones once aspect^2 > 1/eps;
the assembled system is then intrinsically too sensitive (measured), independent of the solver.

How: everything that involves the stiffness form is done in a basis in which no such cancellation occurs:
  * 1D (mpmath, 40-80 digits) on the half interval [0,1] (the mesh is symmetric, [-1,0] is the mirror image):
    exact mass/stiffness of the B-splines of the half (center function c = restriction of the C^0 function at 0,
    interior functions I, outer function o), the generalized eigenpairs (mu_k, phi_k) of (K_II, M_II), and for each
    lambda = mu_l the (K + lambda M)-harmonic extension E_lambda = c + sum_k t_k(lambda) phi_k of c.
  * Psi_h basis: quadrant modes phi_k(x) phi_l(y) in each of the three quadrants (stiffness diagonal, mu_k + mu_l)
    and interface modes g_l = E_{mu_l}(x) phi^-_l(y) (line x = 0, y < 0), h_k = phi^-_k(x) E_{mu_k}(y) (line y = 0,
    x < 0), which are stiffness-orthogonal to all quadrant modes.  A_PP = blockdiag(diagonal, dense 2m x 2m A_Gamma).
  * H_h basis: discrete harmonic extensions u_e = e + p_e of the boundary functions written in edge-mode form
    (outer and notch edges: o(x) phi_l(y), phi_k(x) c(y), ...; 8 corner/junction functions), p_e = -A_PP^{-1} A_P e.
  * All stiffness couplings are sums of products of 1D mpmath numbers, evaluated in mpmath and rounded once.
  * Mass-type quantities (Gram matrix G = U^T M U of the u_e, right-hand sides, errors) are evaluated in the raw
    B-spline basis in double precision; mass entries are nonnegative and the scaled mass matrix is well conditioned.
  * omega_h = omega_f - P_H omega_f with omega_f the discrete Dirichlet solution (block-diagonal solve).
"""
import time

import mpmath as mp
import numpy as np
import scipy.linalg as sla

QUADS = ((-1, -1), (-1, 1), (1, -1))      # quadrants of Omega as (x side, y side): Q2, Q1, Q3


# [rework 2026-12-07] mesh specification: beta is either a float (power mesh t_j = (j/n)^beta) or a tuple
# ('local', beta, tstar): t(s) = kappa s^beta on [0, s*], linear on [s*, 1], C^1 at s*, t(s*) = tstar,
# s* = beta tstar / (1 - tstar + beta tstar), kappa = tstar / s*^beta; breakpoints t_j = t(j/n).
def half_bp(n, beta):
    s = np.arange(n + 1) / n
    if isinstance(beta, (tuple, list)):
        kind, b, ts = beta
        assert kind == 'local'
        ss = b * ts / (1 - ts + b * ts)
        kap = ts / ss ** b
        t = np.where(s <= ss, kap * s ** b, ts + (1 - ts) * (s - ss) / (1 - ss))
        t[0], t[-1] = 0.0, 1.0
        return t
    return s ** beta


def beta_str(beta):
    if isinstance(beta, (tuple, list)):
        return f"local({beta[1]:.4f},t*={beta[2]:g})"
    return f"{beta:.4f}"


# ------------------------------------------------------------------------------------------- 1D in mpmath
def _gauss_mp(q):
    xs, _ = np.polynomial.legendre.leggauss(q)
    nodes, weights = [], []
    for x0 in xs:
        x = mp.mpf(x0)
        for _ in range(200):
            P, P1 = mp.legendre(q, x), mp.legendre(q - 1, x)
            dP = q * (x * P - P1) / (x * x - 1)
            dx = P / dP
            x -= dx
            if abs(dx) < mp.mpf(10) ** (-mp.mp.dps + 3):
                break
        P, P1 = mp.legendre(q, x), mp.legendre(q - 1, x)
        dP = q * (x * P - P1) / (x * x - 1)
        nodes.append(x)
        weights.append(2 / ((1 - x * x) * dP * dP))
    return nodes, weights


def _basis_funs(s, x, p, T):
    N = [mp.mpf(0)] * (p + 1)
    left = [mp.mpf(0)] * (p + 1)
    right = [mp.mpf(0)] * (p + 1)
    N[0] = mp.mpf(1)
    for j in range(1, p + 1):
        left[j] = x - T[s + 1 - j]
        right[j] = T[s + j] - x
        saved = mp.mpf(0)
        for r in range(j):
            tmp = N[r] / (right[r + 1] + left[j - r])
            N[r] = saved + right[r + 1] * tmp
            saved = left[j - r] * tmp
        N[j] = saved
    return N                                   # N_{s-p..s, p}(x)


def half_matrices(bp, p, kind):
    """exact mass/stiffness (mpmath) of the clamped B-spline basis on [0,1] with breakpoints bp (mpf list)"""
    inner = []
    for t in bp[1:-1]:
        inner += [t] * (p if kind == 'c0' else 1)
    T = [bp[0]] * (p + 1) + inner + [bp[-1]] * (p + 1)
    nbas = len(T) - p - 1
    M = mp.zeros(nbas, nbas)
    K = mp.zeros(nbas, nbas)
    gx, gw = _gauss_mp(p + 2)
    for a, b in zip(bp[:-1], bp[1:]):
        s = max(i for i in range(p, nbas) if T[i] <= a)       # span of the cell [a, b)
        for xi, wi in zip(gx, gw):
            x = (a + b) / 2 + (b - a) / 2 * xi
            w = (b - a) / 2 * wi
            N = _basis_funs(s, x, p, T)
            Nm = _basis_funs(s, x, p - 1, T)                  # N_{s-p+1..s, p-1}
            dN = []
            for r in range(p + 1):
                i = s - p + r
                v = mp.mpf(0)
                if r >= 1:
                    v += p / (T[i + p] - T[i]) * Nm[r - 1]
                if r <= p - 1:
                    v -= p / (T[i + p + 1] - T[i + 1]) * Nm[r]
                dN.append(v)
            for r in range(p + 1):
                for c in range(p + 1):
                    M[s - p + r, s - p + c] += w * N[r] * N[c]
                    K[s - p + r, s - p + c] += w * dN[r] * dN[c]
    return M, K


class Half1D:
    """1D data on [0,1] (mirror for [-1,0]); local basis order [c, I_0..I_{m-1}, o]"""

    def __init__(self, kind, p, n, beta, dps=None, verbose=True):
        t0 = time.time()
        bp_d = half_bp(n, beta)                               # identical floats to the double-precision mesh
        hmin = float(bp_d[1])
        self.dps = dps or int(max(40, 2 * np.log10(1 / hmin) + 30))
        with mp.workdps(self.dps):
            bp = [mp.mpf(float(t)) for t in bp_d]
            M, K = half_matrices(bp, p, kind)
            nb = M.rows
            m = nb - 2
            self.m = m
            Mi = M[1:m + 1, 1:m + 1]
            Ki = K[1:m + 1, 1:m + 1]
            L = mp.cholesky(Mi)
            Li = mp.inverse(L)
            C = Li * Ki * Li.T
            C = (C + C.T) / 2
            E, Q = mp.eigsy(C)
            order = sorted(range(m), key=lambda k: E[k])
            mu = [E[k] for k in order]
            Phi = Li.T * Q
            Phi = mp.matrix([[Phi[i, k] for k in order] for i in range(m)])
            # checks of the eigen-decomposition (relative)
            R1 = Phi.T * Mi * Phi
            self.check_orth = float(max(abs(R1[i, j] - (1 if i == j else 0)) for i in range(m) for j in range(m)))
            R2 = Phi.T * Ki * Phi
            self.check_eig = float(max(abs(R2[i, j] - (mu[i] if i == j else 0)) / mu[max(i, j)]
                                       for i in range(m) for j in range(m)))
            col = lambda A, j: mp.matrix([A[i, j] for i in range(1, m + 1)])
            ac = Phi.T * col(M, 0)
            bc = Phi.T * col(K, 0)
            ao = Phi.T * col(M, m + 1)
            bo = Phi.T * col(K, m + 1)
            self.mu = mu
            self.ac, self.bc, self.ao, self.bo = [ac[k] for k in range(m)], [bc[k] for k in range(m)], \
                [ao[k] for k in range(m)], [bo[k] for k in range(m)]
            self.Mcc, self.Kcc, self.Moo, self.Koo, self.Mco, self.Kco = M[0, 0], K[0, 0], M[m + 1, m + 1], \
                K[m + 1, m + 1], M[0, m + 1], K[0, m + 1]
            # E_lambda data, lambda = mu_l
            self.ME, self.KE, self.MEc, self.KEc, self.MEo, self.KEo, self.MEE, self.KEE, self.epsE = \
                [], [], [], [], [], [], [], [], []
            Ecoef = []
            harm = mp.mpf(0)
            for l in range(m):
                lam = mu[l]
                t = [-(self.bc[k] + lam * self.ac[k]) / (mu[k] + lam) for k in range(m)]
                ME = [self.ac[k] + t[k] for k in range(m)]
                KE = [self.bc[k] + mu[k] * t[k] for k in range(m)]
                harm = max(harm, max(abs(KE[k] + lam * ME[k]) / (abs(KE[k]) + abs(lam * ME[k]) + mp.mpf(10) ** -300)
                                     for k in range(m)))
                self.ME.append(ME)
                self.KE.append(KE)
                self.MEc.append(self.Mcc + mp.fsum(t[k] * self.ac[k] for k in range(m)))
                self.KEc.append(self.Kcc + mp.fsum(t[k] * self.bc[k] for k in range(m)))
                self.MEo.append(self.Mco + mp.fsum(t[k] * self.ao[k] for k in range(m)))
                self.KEo.append(self.Kco + mp.fsum(t[k] * self.bo[k] for k in range(m)))
                self.MEE.append(self.Mcc + 2 * mp.fsum(t[k] * self.ac[k] for k in range(m)) + mp.fsum(x * x for x in t))
                self.KEE.append(self.Kcc + 2 * mp.fsum(t[k] * self.bc[k] for k in range(m))
                                + mp.fsum(mu[k] * t[k] ** 2 for k in range(m)))
                self.epsE.append(self.KEE[-1] + lam * self.MEE[-1])
                Ecoef.append(Phi * mp.matrix(t))
            self.check_harm = float(harm)
            self.Phi_d = np.array(Phi.tolist(), dtype=float)                  # (m, m): interior coeffs of phi_k
            self.Ecoef_d = np.array([[float(v[i]) for i in range(m)] for v in Ecoef]).T   # (m, m): column l
            self.mu_d = np.array([float(x) for x in mu])
            self.min_eps = float(min(self.epsE))
        self.time = time.time() - t0
        if verbose:
            print(f"    Half1D {kind} p={p} n={n} beta={beta_str(beta)}: m={m} dps={self.dps} mu=[{self.mu_d[0]:.3e},"
                  f"{self.mu_d[-1]:.3e}] checks orth={self.check_orth:.1e} eig={self.check_eig:.1e} "
                  f"harm={self.check_harm:.1e} {self.time:.0f}s", flush=True)

    # 1D forms on one half between atoms: base atoms ('c',), ('o', side), ('phi', side, k), ('E', l) and the
    # composite atoms ('ct',) = c - P_I^+ c and ('ot',) = o_+ - P_I^+ o_+ (M-orthogonal to the interior functions of
    # the half [0,1]; used for the corner functions at (1,0), (0,1) and the origin)
    def lin(self, a):
        if a[0] == 'ct':
            return [(1, ('c',))] + [(-self.ac[k], ('phi', 1, k)) for k in range(self.m)]
        if a[0] == 'ot':
            return [(1, ('o', 1))] + [(-self.ao[k], ('phi', 1, k)) for k in range(self.m)]
        return [(1, a)]

    def form(self, a, b, side, which):
        if a[0] in ('ct', 'ot') or b[0] in ('ct', 'ot'):
            return mp.fsum(ca * cb * self.form(x, y, side, which) for ca, x in self.lin(a) for cb, y in self.lin(b))
        occ = lambda z: z[0] in ('c', 'E') or z[1] == side
        if not (occ(a) and occ(b)):
            return 0
        ta, tb = a[0], b[0]
        if ta > tb:                                         # canonical order: E < c < o < phi
            a, b, ta, tb = b, a, tb, ta
        Mw = which == 'M'
        if ta == 'E':
            l = a[1]
            if tb == 'E':
                if b[1] != l:
                    raise ValueError('E_l x E_j with l != j not needed')
                return self.MEE[l] if Mw else self.KEE[l]
            if tb == 'c':
                return self.MEc[l] if Mw else self.KEc[l]
            if tb == 'o':
                return self.MEo[l] if Mw else self.KEo[l]
            return self.ME[l][b[2]] if Mw else self.KE[l][b[2]]
        if ta == 'c':
            if tb == 'c':
                return self.Mcc if Mw else self.Kcc
            if tb == 'o':
                return self.Mco if Mw else self.Kco
            return self.ac[b[2]] if Mw else self.bc[b[2]]
        if ta == 'o':
            if tb == 'o':
                return self.Moo if Mw else self.Koo
            return self.ao[b[2]] if Mw else self.bo[b[2]]
        # phi, phi
        if a[2] != b[2]:
            return 0
        return 1 if Mw else self.mu[a[2]]

    def vec(self, X, side, which):
        """vector over k of form(phi_k^side, X), or None if zero"""
        m = self.m
        if X[0] in ('ct', 'ot'):
            out = None
            for c, x in self.lin(X):
                v = self.vec(x, side, which)
                if v is not None:
                    out = [c * vi for vi in v] if out is None else [o + c * vi for o, vi in zip(out, v)]
            return out
        t = X[0]
        if t in ('c', 'E') or X[1] == side:
            if t == 'phi':
                v = [0] * m
                v[X[2]] = 1 if which == 'M' else self.mu[X[2]]
                return v
            if t == 'c':
                return self.ac if which == 'M' else self.bc
            if t == 'o':
                return self.ao if which == 'M' else self.bo
            return self.ME[X[1]] if which == 'M' else self.KE[X[1]]
        return None


class ModeSolver:
    """CR solver on Omega in the mode bases; d is the Disc2D object (raw B-spline index sets, raw mass matrix)"""

    def __init__(self, d, h1d):
        self.d, self.h = d, h1d
        self.nb, self.i0, self.m = d.nb, d.S.i0, h1d.m
        nb, i0, m = self.nb, self.i0, self.m
        assert nb == 2 * i0 + 1 and m == nb - 2 - i0
        # raw (global 1D) coefficient vectors of the atoms
        self.Phip = np.zeros((nb, m))
        self.Phip[i0 + 1:i0 + 1 + m] = h1d.Phi_d
        self.Phim = np.zeros((nb, m))
        self.Phim[i0 - 1 - np.arange(m)] = h1d.Phi_d
        self.XE = np.zeros((nb, m))
        self.XE[i0] = 1.0
        self.XE[i0 + 1:i0 + 1 + m] = h1d.Ecoef_d
        self.XE[i0 - 1 - np.arange(m)] = h1d.Ecoef_d
        mu = h1d.mu_d
        self.DQ = mu[:, None] + mu[None, :]
        self.mem_U, self.blk = 1.5e9, 256
        self.ac_d = np.array([float(x) for x in h1d.ac])
        self.ao_d = np.array([float(x) for x in h1d.ao])
        self.diag = {}

    # ------------------------------------------------------------------ couplings (mpmath)
    def A2(self, f, g):
        h = self.h
        s = mp.mpf(0)
        for (X1, Y1) in f:
            for (X2, Y2) in g:
                for sx, sy in QUADS:
                    kx = h.form(X1, X2, sx, 'K')
                    if kx == 0 and h.form(X1, X2, sx, 'M') == 0:
                        continue
                    s += kx * h.form(Y1, Y2, sy, 'M') + h.form(X1, X2, sx, 'M') * h.form(Y1, Y2, sy, 'K')
        return s

    def gamma_modes(self):
        m = self.m
        return [[(('E', l), ('phi', -1, l))] for l in range(m)] + [[(('phi', -1, k), ('E', k))] for k in range(m)]

    def boundary_functions(self):
        m = self.m
        c, om, op = ('c',), ('o', -1), ('o', 1)
        fam = []
        for l in range(m):
            fam.append(('F1', [(om, ('phi', -1, l))]))
        for l in range(m):
            fam.append(('F2', [(om, ('phi', 1, l))]))
        for l in range(m):
            fam.append(('F3', [(op, ('phi', -1, l))]))
        for k in range(m):
            fam.append(('F4', [(('phi', -1, k), om)]))
        for k in range(m):
            fam.append(('F5', [(('phi', 1, k), om)]))
        for k in range(m):
            fam.append(('F6', [(('phi', -1, k), op)]))
        for l in range(m):
            fam.append(('F7', [(c, ('phi', 1, l))]))
        for k in range(m):
            fam.append(('F8', [(('phi', 1, k), c)]))
        ct, ot = ('ct',), ('ot',)
        for nm, X, Y in (('S1', om, om), ('S2', om, c), ('S3', om, op), ('S4', ot, c), ('S5', op, om),
                         ('S6', c, om), ('S7', c, ot), ('S8', ct, ct)):
            fam.append((nm, [(X, Y)]))
        return fam

    def quad_coupling(self, f, sx, sy):
        """A(phi_k^sx phi_l^sy, f) on its nonzero rows/cols: (rows, cols, block) (mpmath, rounded) or None"""
        h, m = self.h, self.m
        terms = []
        for X, Y in f:
            kx, mx = h.vec(X, sx, 'K'), h.vec(X, sx, 'M')
            ky, my = h.vec(Y, sy, 'K'), h.vec(Y, sy, 'M')
            if kx is None or ky is None:
                continue
            terms.append((kx, mx, ky, my))
        if not terms:
            return None
        rows = sorted({k for kx, mx, _, _ in terms for k in range(m) if kx[k] != 0 or mx[k] != 0})
        cols = sorted({l for _, _, ky, my in terms for l in range(m) if ky[l] != 0 or my[l] != 0})
        blk = np.zeros((len(rows), len(cols)))
        for kx, mx, ky, my in terms:
            for a, k in enumerate(rows):
                for b, l in enumerate(cols):
                    blk[a, b] += float(kx[k] * my[l] + mx[k] * ky[l])
        return np.array(rows), np.array(cols), blk

    def raw_atom(self, X):
        nb, i0 = self.nb, self.i0
        v = np.zeros(nb)
        t = X[0]
        if t == 'c':
            v[i0] = 1
        elif t == 'o':
            v[nb - 1 if X[1] == 1 else 0] = 1
        elif t == 'phi':
            v = (self.Phip if X[1] == 1 else self.Phim)[:, X[2]].copy()
        elif t == 'E':
            v = self.XE[:, X[1]].copy()
        elif t == 'ct':
            v[i0] = 1
            v -= self.Phip @ self.ac_d
        elif t == 'ot':
            v[nb - 1] = 1
            v -= self.Phip @ self.ao_d
        return v

    # ------------------------------------------------------------------ setup
    def setup(self, verbose=True):
        t0 = time.time()
        m = self.m
        GM = self.gamma_modes()
        AG = mp.zeros(2 * m, 2 * m)
        for i in range(2 * m):
            for j in range(i, 2 * m):
                if i < m and j < m and i != j or i >= m and j >= m and i != j:
                    continue                              # zero by orthonormality of the phi
                AG[i, j] = AG[j, i] = self.A2(GM[i], GM[j])
        self.AG_mp = AG
        AGd = np.array(AG.tolist(), dtype=float)
        dg = 1 / np.sqrt(np.diag(AGd))
        AGs = dg[:, None] * AGd * dg[None, :]
        ev = np.linalg.eigvalsh(AGs)
        self.diag['cond_AGamma_scaled'] = float(ev[-1] / ev[0])
        self.AGd, self.dgG = AGd, dg
        self.choAG = sla.cho_factor(AGs)
        # self-test: quadrant modes are stiffness-orthogonal to the interface modes (relative to the scale)
        worst = 0.0
        for j in list(range(0, m, max(1, m // 5))) + [m + k for k in range(0, m, max(1, m // 5))]:
            for sx, sy in QUADS:
                cq = self.quad_coupling(GM[j], sx, sy)
                if cq is not None:
                    worst = max(worst, float(np.abs(cq[2]).max()) / float(abs(AG[j, j])))
        self.diag['check_QGamma_orth'] = worst
        # boundary functions: couplings
        BF = self.boundary_functions()
        self.BF = BF
        nB = len(BF)
        assert nB == self.d.nB, (nB, self.d.nB)
        AGB = np.zeros((2 * m, nB))
        for j, (_, f) in enumerate(BF):
            for i in range(2 * m):
                v = self.A2(GM[i], f)
                if v != 0:
                    AGB[i, j] = float(v)
        self.AGB = AGB
        self.QB = []          # per boundary function: list of (quadrant, m x m coupling)
        for _, f in BF:
            lst = []
            for sx, sy in QUADS:
                cq = self.quad_coupling(f, sx, sy)
                if cq is not None:
                    lst.append(((sx, sy),) + cq)
            self.QB.append(lst)
        self.t_setup = time.time() - t0
        if verbose:
            print(f"    ModeSolver setup: nB={nB} cond(A_Gamma scaled)={self.diag['cond_AGamma_scaled']:.2e} "
                  f"Q-Gamma orth check={worst:.1e} {self.t_setup:.0f}s", flush=True)

    # ------------------------------------------------------------------ solves
    def _pert(self, a):
        if self.rng is None:
            return a
        return a * (1 + self.delta * self.rng.uniform(-1, 1, np.shape(a)))

    def solveAG(self, r):
        AGd = self._AGd
        dg = 1 / np.sqrt(np.diag(AGd))
        return dg[:, None] * sla.cho_solve(self._choAG, dg[:, None] * r) if r.ndim == 2 else \
            dg * sla.cho_solve(self._choAG, dg * r)

    def raw_from_modes(self, quad_coefs, gam):
        """raw nb x nb coefficients of sum_Q sum_{k in rows, l in cols} B_Q[k,l] phi_k phi_l + sum_l gam_l g_l
        + sum_k gam_{m+k} h_k; quad_coefs = list of ((sx, sy), rows, cols, block)"""
        m = self.m
        C = np.zeros((self.nb, self.nb))
        for (sx, sy), rows, cols, blk in quad_coefs:
            Px = self._Phip if sx == 1 else self._Phim
            Py = self._Phip if sy == 1 else self._Phim
            C += Px[:, rows] @ blk @ Py[:, cols].T
        if gam is not None:
            C += (self._XE * gam[:m]) @ self._Phim.T
            C += (self._Phim * gam[m:]) @ self._XE.T
        return C

    def release(self):
        self._Uh = None

    def solve(self, Fraw, delta=None, seed=None, extra_loads=()):
        """CR vorticity from the raw load matrix Fraw (nb x nb, (f, B_i B_j)_Omega); optional perturbation run"""
        t0 = time.time()
        d, m = self.d, self.m
        self.rng = np.random.default_rng(seed) if delta else None
        self.delta = delta
        # (possibly perturbed) double-precision data
        self._Phip, self._Phim, self._XE = self._pert(self.Phip), self._pert(self.Phim), self._pert(self.XE)
        DQ = self._pert(self.DQ)
        AGd = self.AGd
        if self.rng is not None:
            U = np.triu(self._pert(AGd))
            AGd = U + np.triu(U, 1).T
        self._AGd = AGd
        dg = 1 / np.sqrt(np.diag(AGd))
        self._choAG = sla.cho_factor(dg[:, None] * AGd * dg[None, :]) if self.rng is not None else self.choAG
        MVV = d.MVV
        if self.rng is not None:
            import scipy.sparse as sp
            Up = sp.triu(MVV, format='coo')
            Up.data = Up.data * (1 + delta * self.rng.uniform(-1, 1, Up.nnz))
            MVV = (Up + sp.triu(Up, 1, format='coo').T).tocsr()
            Fraw = self._pert(Fraw)
        V = d.V
        # Dirichlet solve for omega_f
        qc = []
        for sx, sy in QUADS:
            Px = self._Phip if sx == 1 else self._Phim
            Py = self._Phip if sy == 1 else self._Phim
            allm = np.arange(m)
            qc.append(((sx, sy), allm, allm, (Px.T @ Fraw @ Py) / DQ))
        FG = np.concatenate([np.einsum('il,ij,jl->l', self._XE, Fraw, self._Phim),
                             np.einsum('il,ij,jl->l', self._Phim, Fraw, self._XE)])
        gam = self.solveAG(FG)
        Cf = self.raw_from_modes(qc, gam)
        mask = np.ones(self.nb * self.nb, bool)
        mask[V] = False
        self.diag['leak_outside_V'] = float(np.abs(Cf.ravel()[mask]).max() / np.abs(Cf).max())
        wf = Cf.ravel()[V]
        # harmonic extensions of the boundary functions: columns of U (nV x nB), raw coefficients
        nB = len(self.BF)
        AGB = self._pert(self.AGB)
        PG = -self.solveAG(AGB)                                   # (2m, nB)
        QBp = [[(q, rows, cols, -self._pert(blk) / DQ[np.ix_(rows, cols)]) for q, rows, cols, blk in lst]
               for lst in self.QB]
        atom = self.raw_atom if self.rng is None else self._raw_atom_p

        def build(J):
            Ub = np.empty((d.nV, len(J)))
            for a, j in enumerate(J):
                C = np.zeros((self.nb, self.nb))
                for X, Y in self.BF[j][1]:
                    C += np.outer(atom(X), atom(Y))
                C += self.raw_from_modes(QBp[j], PG[:, j])
                Ub[:, a] = C.ravel()[V]
            return Ub

        loads = [MVV @ wf] + [np.asarray(x) for x in extra_loads]
        lowmem = d.nV * nB * 8 > self.mem_U
        self.diag['lowmem'] = bool(lowmem)
        G = np.empty((nB, nB))
        R = np.empty((nB, len(loads)))
        if not lowmem:
            Uh = build(range(nB))
            for j0 in range(0, nB, 256):
                J = slice(j0, min(j0 + 256, nB))
                G[:, J] = Uh.T @ (MVV @ Uh[:, J])
            R[:] = Uh.T @ np.stack(loads, 1)
        else:
            blocks = [list(range(j0, min(j0 + self.blk, nB))) for j0 in range(0, nB, self.blk)]
            for bj, J in enumerate(blocks):
                UJ = build(J)
                WJ = MVV @ UJ
                R[J] = UJ.T @ np.stack(loads, 1)
                G[np.ix_(J, J)] = UJ.T @ WJ
                for I in blocks[:bj]:
                    G[np.ix_(I, J)] = build(I).T @ WJ
                    G[np.ix_(J, I)] = G[np.ix_(I, J)].T
                del UJ, WJ
            Uh = None
        self.t_U = time.time() - t0
        G = 0.5 * (G + G.T)
        dgh = 1 / np.sqrt(np.diag(G))
        Gs = dgh[:, None] * G * dgh[None, :]
        ev = np.linalg.eigvalsh(Gs)
        self.diag['cond_G_scaled'] = float(ev[-1] / ev[0]) if ev[0] > 0 else float('inf')
        choG = sla.cho_factor(Gs)
        Gsolve = lambda r: dgh * sla.cho_solve(choG, dgh * r)
        c = Gsolve(R[:, 0])
        if not lowmem:
            wh = wf - Uh @ c
        else:
            wh = wf.copy()
            for J in blocks:
                wh -= build(J) @ c[J]
        nw = np.sqrt(wh @ (MVV @ wh))
        if not lowmem:
            rh = Uh.T @ (MVV @ wh)
            self.diag['orth_PH_omegah_rel'] = float(np.sqrt(abs(rh @ Gsolve(rh))) / nw)
        else:
            self.diag['orth_PH_omegah_rel'] = float('nan')      # not evaluated (needs another pass over U)
        self.diag['omega_f_over_omega_h'] = float(np.sqrt(wf @ (MVV @ wf)) / nw)
        self.extra_PH_norms = [float(np.sqrt(max(R[:, i] @ Gsolve(R[:, i]), 0.0))) for i in range(1, len(loads))]
        self._Uh, self._Gsolve, self._MVV = Uh, Gsolve, MVV
        self.t_solve = time.time() - t0
        return wh

    def _raw_atom_p(self, X):
        t = X[0]
        if t == 'phi':
            return (self._Phip if X[1] == 1 else self._Phim)[:, X[2]].copy()
        if t == 'E':
            return self._XE[:, X[1]].copy()
        return self._pert(self.raw_atom(X))

    def PH_norm(self, load_V):
        """||P_H g|| from load_V = ((g, tau_i))_{i in V} (uses the basis of the last solve)"""
        r = self._Uh.T @ load_V
        return float(np.sqrt(max(r @ self._Gsolve(r), 0.0)))
