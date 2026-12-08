"""Independent extended-precision reference solver for the Ciarlet-Raviart (CR) method on the L-shaped domain
(revision 2026-12-06 of the SINUM draft, task L2).  Shares no solver code with scripts/mode_solver.py.

Discretization (paper, section 2): Omega = (-1,1)^2 minus [0,1)^2, V_R = S (x) S with breakpoints +-(j/n)^beta
(the double-precision breakpoints of the paper's code, taken as exact dyadic rationals), V_h = V_R|Omega,
Psi_h = {v in V_h : v = 0 on dOmega}.  S = C^0 Q_p ('c0') or degree p, C^{p-1} except C^0 at 0 ('cmax0').

Method (paper (2.4)/(2.6)): omega_h = omega_f - P_H omega_f.
  * 1D: B-spline pieces as exact rational polynomials on every cell (Cox-de Boor on polynomials with Fractions),
    exact rational mass/stiffness matrices of the two halves [-1,0], [0,1].
  * 2D: every entry of A = Kx^-(x)My + Mx^-(x)Ky + Kx^+(x)My^- + Mx^+(x)Ky^- and M = Mx^-(x)My + Mx^+(x)My^-
    is evaluated in mpmath (80 digits) from the exact 1D numbers and rounded once to double-double (or to double /
    perturbed, for the precision study).
  * omega_f: banded Cholesky of the SPD Dirichlet block A_PP in double-double (C kernels, xpkern.c).
  * H_h: harmonic extensions u_e = e - A_PP^{-1} A_Pe of the raw boundary B-splines e (nB columns, double-double).
  * P_H: mass-weighted Householder QR of Y = L_M^T U (M = L_M L_M^T banded Cholesky), power-of-two column
    scaling; omega_h = L_M^{-T} (I - Q Q^T) L_M^T omega_f.  No normal equations.
  * Loads and errors: own quadrature (anisotropic quadtree refinement toward the origin with leaf size <= eta *
    distance to 0, tensor Gauss-Legendre on leaves, Duffy transform with power grading on the cells touching 0).
  * Manufactured f, omega: taken from scripts/cr_lshape_numerics.fields (allowed by the task) and cross-checked
    against an independent mpmath implementation (own sigma, own wedge null vector, mp.diff derivatives).
"""
import ctypes
import os
import sys
import time
from fractions import Fraction as Fr

import mpmath as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.abspath(os.path.join(HERE, '..', 'main_numerics'))
SIGMA = 0.5444837367824639
DPS2D = 80


# ===================================================================================== extended-precision kernels
def malloc_trim():
    try:
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except OSError:
        pass


class XP:
    """ctypes wrapper of xpkern.c; scalars of 16 bytes stored in numpy complex128 buffers"""

    def __init__(self, kind='dd'):
        self.kind = kind
        self.lib = lib = ctypes.CDLL(os.path.join(HERE, 'build', f'xpkern_{kind}.so'))
        I, P = ctypes.c_int64, ctypes.c_void_p
        sig = dict(conv_from=[I, P, P, P], conv_to=[I, P, P, P], band_chol=[I, I, P],
                   band_fsolve=[I, I, P, P, I, P], band_bsolve=[I, I, P, P, I, P], band_ltmul=[I, I, P, P, I],
                   csr_mv=[I, P, P, P, P, P], vdot=[I, P, P, P], house_qr=[I, I, P, P, P],
                   qr_qt=[I, I, P, P, P], qr_q=[I, I, P, P, P], tri_solve=[I, P, P, ctypes.c_int],
                   vsub=[I, P, P, P], vneg=[I, P], vpert=[I, P, P], vround=[I, P],
                   tri_mul=[I, P, P, P, ctypes.c_int])
        for k, a in sig.items():
            getattr(lib, k).argtypes = a
        lib.band_chol.restype = I
        lib.house_qr.restype = I
        assert lib.elem_size() == 16

    @staticmethod
    def p(a):
        return None if a is None else a.ctypes.data_as(ctypes.c_void_p)

    def new(self, shape):
        return np.zeros(shape, dtype=np.complex128)

    def from_hilo(self, hi, lo=None):
        hi = np.ascontiguousarray(hi, dtype=float)
        lo = np.zeros_like(hi) if lo is None else np.ascontiguousarray(lo, dtype=float)
        out = self.new(hi.shape)
        self.lib.conv_from(hi.size, self.p(hi), self.p(lo), self.p(out))
        return out

    def to_hilo(self, a):
        a = np.ascontiguousarray(a)
        hi, lo = np.empty(a.shape), np.empty(a.shape)
        self.lib.conv_to(a.size, self.p(a), self.p(hi), self.p(lo))
        return hi, lo

    def to_float(self, a):
        hi, lo = self.to_hilo(a)
        return hi + lo

    def dot(self, x, y):
        out = self.new(1)
        self.lib.vdot(x.size, self.p(x), self.p(y), self.p(out))
        h, l = self.to_hilo(out)
        return h[0], l[0]

    def norm(self, x):
        h, l = self.dot(x, x)
        return float(mp.sqrt(mp.mpf(h) + mp.mpf(l)))

    def sub(self, x, y):
        z = self.new(x.shape)
        self.lib.vsub(x.size, self.p(x), self.p(y), self.p(z))
        return z


def mpf_to_hilo(vals, three=False):
    """object array of mpf -> (hi, lo) doubles (hi = round-to-nearest, lo = round(v - hi)); with three=True also
    a third component (hi + mid + lo carries about 159 bits, used for the high-precision residuals)"""
    hi = np.array([float(v) for v in vals], dtype=float)
    r1 = [v - mp.mpf(h) for v, h in zip(vals, hi)]
    lo = np.array([float(v) for v in r1], dtype=float)
    if not three:
        return hi, lo
    l2 = np.array([float(v - mp.mpf(h)) for v, h in zip(r1, lo)], dtype=float)
    return hi, lo, l2


# ===================================================================================== exact 1D B-splines
def _pmul(a, b):
    out = [Fr(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return out


def _padd(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]


def _pint01(a):
    return sum(c / (k + 1) for k, c in enumerate(a))


def _pder(a):
    return [k * a[k] for k in range(1, len(a))] or [Fr(0)]


class Mesh1D:
    """univariate space on [-1,1]: knots, exact local polynomials per cell, exact half-interval matrices"""

    def __init__(self, kind, p, n, beta):
        self.kind, self.p, self.n, self.beta = kind, p, n, beta
        t = (np.arange(n + 1) / n) ** beta              # the paper's breakpoints (same double operations)
        self.b = np.concatenate([-t[::-1], t[1:]]) + 0.0
        inner = self.b[1:-1]
        mult = [p if (x == 0.0 or kind == 'c0') else 1 for x in inner]
        self.T = np.concatenate([[self.b[0]] * (p + 1), np.repeat(inner, mult), [self.b[-1]] * (p + 1)])
        self.nb = nb = len(self.T) - p - 1
        TF = [Fr(float(x)) for x in self.T]
        self.lo, self.hi = self.T[:nb], self.T[p + 1:p + 1 + nb]
        k0 = int(np.where(self.T == 0.0)[0][0])
        self.i0 = k0 - 1                                   # the function with B(0) = 1
        ncell = len(self.b) - 1
        self.first = np.zeros(ncell, int)
        self.pc = np.zeros((ncell, p + 1, p + 1))          # [cell, local function r, power k] in t = (x-a)/(b-a)
        Mm, Km, Mp, Kp = ({} for _ in range(4))
        self.pu_check = 0.0
        for c in range(ncell):
            a, bb = self.b[c], self.b[c + 1]
            s = max(i for i in range(p, nb) if self.T[i] <= a)
            A, B = Fr(float(a)), Fr(float(bb))
            h = B - A
            N = {s: [Fr(1)]}
            for k in range(1, p + 1):
                Nn = {}
                for i in range(s - k, s + 1):
                    acc = [Fr(0)]
                    if i in N and TF[i + k] != TF[i]:
                        d = TF[i + k] - TF[i]
                        acc = _padd(acc, _pmul([(A - TF[i]) / d, h / d], N[i]))
                    if i + 1 in N and TF[i + k + 1] != TF[i + 1]:
                        d = TF[i + k + 1] - TF[i + 1]
                        acc = _padd(acc, _pmul([(TF[i + k + 1] - A) / d, -h / d], N[i + 1]))
                    Nn[i] = acc
                N = Nn
            polys = [N[s - p + r] + [Fr(0)] * (p + 1 - len(N[s - p + r])) for r in range(p + 1)]
            tot = [sum(P[k] for P in polys) for k in range(p + 1)]
            self.pu_check = max(self.pu_check, float(abs(tot[0] - 1)) + sum(float(abs(x)) for x in tot[1:]))
            self.first[c] = s - p
            self.pc[c] = [[float(x) for x in P] for P in polys]
            dP = [_pder(P) for P in polys]
            Md, Kd = (Mm, Km) if bb <= 0 else (Mp, Kp)
            for r in range(p + 1):
                for q in range(p + 1):
                    key = (s - p + r, s - p + q)
                    Md[key] = Md.get(key, Fr(0)) + h * _pint01(_pmul(polys[r], polys[q]))
                    Kd[key] = Kd.get(key, Fr(0)) + _pint01(_pmul(dP[r], dP[q])) / h
        self.exact = dict(Mm=Mm, Km=Km, Mp=Mp, Kp=Kp)
        # exact checks: row sums of the full mass = int B_r = (T_{r+p+1} - T_r)/(p+1); stiffness annihilates 1
        self.check_mass = max(float(abs(sum(v for (i, j), v in list(Mm.items()) + list(Mp.items()) if i == r)
                                        - (TF[r + p + 1] - TF[r]) / (p + 1))) for r in range(nb))
        self.check_stiff = max(float(abs(sum(v for (i, j), v in D.items() if i == r)))
                               for D in (Km, Kp) for r in range(nb))
        with mp.workdps(DPS2D):
            self.mats = {k: self._obj(D) for k, D in self.exact.items()}
            self.mats['Mf'] = self.mats['Mm'] + self.mats['Mp']
            self.mats['Kf'] = self.mats['Km'] + self.mats['Kp']

    def _obj(self, D):
        O = np.empty((self.nb, self.nb), dtype=object)
        O[:] = mp.mpf(0)
        for (i, j), v in D.items():
            O[i, j] = mp.mpf(v.numerator) / v.denominator
        return O

    def basis_local(self, cells, t):
        """values of the p+1 local functions of the given cells at local coordinates t (Horner)"""
        C = self.pc[cells]                               # (np, p+1, p+1)
        out = C[:, :, self.p].copy()
        for k in range(self.p - 1, -1, -1):
            out = out * t[:, None] + C[:, :, k]
        return out


# ===================================================================================== 2D index sets and matrices
class Space2D:
    def __init__(self, m1):
        self.m = m1
        nb, i0, lo, hi = m1.nb, m1.i0, m1.lo, m1.hi
        self.nb = nb
        g = np.arange(nb * nb)
        ix, iy = np.divmod(g, nb)
        keep = ~((lo[ix] >= 0) & (lo[iy] >= 0))
        onb = ((ix == 0) | (iy == 0) | ((ix == nb - 1) & (lo[iy] < 0)) | ((iy == nb - 1) & (lo[ix] < 0))
               | ((ix == i0) & (hi[iy] > 0)) | ((iy == i0) & (hi[ix] > 0)))
        self.V = np.where(keep)[0]
        self.nV = len(self.V)
        loc = onb[self.V]
        self.iP, self.iB = np.where(~loc)[0], np.where(loc)[0]
        self.nP, self.nB = len(self.iP), len(self.iB)
        self.posV = -np.ones(nb * nb, int)
        self.posV[self.V] = np.arange(self.nV)
        self.posP = -np.ones(self.nV, int)
        self.posP[self.iP] = np.arange(self.nP)

    def pairs(self):
        """all (r, c) local V index pairs with r >= c whose B-splines overlap"""
        p, nb = self.m.p, self.nb
        ix, iy = np.divmod(self.V, nb)
        R, C = [], []
        for dx in range(-p, p + 1):
            for dy in range(-p, p + 1):
                jx, jy = ix + dx, iy + dy
                ok = (jx >= 0) & (jx < nb) & (jy >= 0) & (jy < nb)
                jg = np.where(ok, jx * nb + np.clip(jy, 0, nb - 1), 0)
                pos = np.where(ok, self.posV[np.clip(jg, 0, nb * nb - 1)], -1)
                r = np.arange(self.nV)
                sel = (pos >= 0) & (pos <= r)
                R.append(r[sel])
                C.append(pos[sel])
        R, C = np.concatenate(R), np.concatenate(C)
        o = np.lexsort((C, R))
        return R[o], C[o]

    def assemble(self, rows, cols):
        """mpmath (DPS2D digits) entries of A and M for the given local V pairs -> (hi, lo) doubles"""
        M1 = self.m.mats
        nb = self.nb
        Aout = [np.empty(len(rows)) for _ in range(3)]
        Mout = [np.empty(len(rows)) for _ in range(3)]
        chunk = 100_000                       # bounded number of live mpf objects
        for s0 in range(0, len(rows), chunk):
            sl = slice(s0, min(s0 + chunk, len(rows)))
            gx, gy = np.divmod(self.V[rows[sl]], nb)
            hx, hy = np.divmod(self.V[cols[sl]], nb)
            with mp.workdps(DPS2D):
                Kxm, Mxm, Kxp, Mxp = (M1[k][gx, hx] for k in ('Km', 'Mm', 'Kp', 'Mp'))
                Myf, Kyf, Mym, Kym = (M1[k][gy, hy] for k in ('Mf', 'Kf', 'Mm', 'Km'))
                A = Kxm * Myf + Mxm * Kyf + Kxp * Mym + Mxp * Kym
                M = Mxm * Myf + Mxp * Mym
                for o, v in zip(Aout, mpf_to_hilo(A, True)):
                    o[sl] = v
                for o, v in zip(Mout, mpf_to_hilo(M, True)):
                    o[sl] = v
            del Kxm, Mxm, Kxp, Mxp, Myf, Kyf, Mym, Kym, A, M
        return tuple(Aout), tuple(Mout)


def band_store(xp, n, r, c, vals, w=None):
    """lower band storage L[j*(w+1) + (i-j)] = A[i,j] (i >= j) from local pairs (r >= c)"""
    w = int((r - c).max()) if w is None else w
    L = xp.new(n * (w + 1))
    L[c * (w + 1) + (r - c)] = vals
    return L, w


def csr_full(n, r, c, vals, extra=()):
    """CSR (all entries) from lower pairs; vals complex128 buffer elements; extra arrays reordered alike"""
    off = r != c
    R = np.concatenate([r, c[off]])
    C = np.concatenate([c, r[off]])
    o = np.lexsort((C, R))
    R, C = R[o], C[o]
    Vv = np.concatenate([vals, vals[off]])[o]
    indptr = np.zeros(n + 1, np.int64)
    np.add.at(indptr, R + 1, 1)
    ex = [np.ascontiguousarray(np.concatenate([e, e[off]])[o]) for e in extra]
    return (np.cumsum(indptr).astype(np.int64), C.astype(np.int64), np.ascontiguousarray(Vv)), ex


# ===================================================================================== the reference solver
class RefSolver:
    """omega_h = omega_f - P_H omega_f in extended precision (see module docstring).
    entry_mode: 'xp' (entries rounded once to the working type), 'double' (entries rounded to double first),
    or 'pert' (entries times (1 + delta u), u uniform in [-1,1], symmetric; seed)."""

    def __init__(self, m1, xp='dd', entry_mode='xp', delta=0.0, seed=0, verbose=True, log=print):
        t0 = time.time()
        self.xp = xp = XP(xp) if isinstance(xp, str) else xp
        self.m1 = m1
        self.sp = sp = Space2D(m1)
        self.log = log
        self.timing = {}
        r, c = sp.pairs()
        (Ah, Al, Al2), (Mh, Ml, Ml2) = sp.assemble(r, c)
        self.timing['assemble'] = time.time() - t0
        A, M = xp.from_hilo(Ah, Al), xp.from_hilo(Mh, Ml)
        self.entry_mode = entry_mode
        if entry_mode == 'double':
            xp.lib.vround(A.size, xp.p(A))
            xp.lib.vround(M.size, xp.p(M))
        elif entry_mode == 'pert':
            rng = np.random.default_rng(seed)
            dA = delta * rng.uniform(-1, 1, A.size)
            dM = delta * rng.uniform(-1, 1, M.size)
            xp.lib.vpert(A.size, xp.p(A), xp.p(dA))
            xp.lib.vpert(M.size, xp.p(M), xp.p(dM))
        self.Acsr, _ = csr_full(sp.nV, r, c, A)
        self.Mcsr, _ = csr_full(sp.nV, r, c, M)
        del Ah, Al, Al2, Mh, Ml, Ml2
        self.hp_ok = entry_mode == 'xp'         # high-precision residuals only for the unperturbed solver
        # Dirichlet block in P ordering
        inP = (sp.posP[r] >= 0) & (sp.posP[c] >= 0)
        rp, cp = sp.posP[r[inP]], sp.posP[c[inP]]
        self.LA, self.wA = band_store(xp, sp.nP, rp, cp, A[inP])
        self.LM, self.wM = band_store(xp, sp.nV, r, c, M)
        t1 = time.time()
        info = xp.lib.band_chol(sp.nP, self.wA, xp.p(self.LA))
        assert info == 0, f'A_PP Cholesky failed at {info}'
        info = xp.lib.band_chol(sp.nV, self.wM, xp.p(self.LM))
        assert info == 0, f'M Cholesky failed at {info}'
        self.timing['cholesky'] = time.time() - t1
        # harmonic extensions of the boundary functions
        t1 = time.time()
        nV, nB = sp.nV, sp.nB
        Y = xp.new((nV, nB))
        # rows P: A_{P,B}
        rr = np.repeat(np.arange(nV), np.diff(self.Acsr[0]))
        cc = self.Acsr[1]
        posB = -np.ones(nV, int)
        posB[sp.iB] = np.arange(nB)
        sel = (sp.posP[rr] >= 0) & (posB[cc] >= 0)
        Y[rr[sel], posB[cc[sel]]] = self.Acsr[2][sel]
        rowmap = np.ascontiguousarray(sp.iP, dtype=np.int64)
        xp.lib.band_fsolve(sp.nP, self.wA, xp.p(self.LA), xp.p(Y), nB, xp.p(rowmap))
        xp.lib.band_bsolve(sp.nP, self.wA, xp.p(self.LA), xp.p(Y), nB, xp.p(rowmap))
        xp.lib.vneg(Y.size, xp.p(Y))
        one = xp.from_hilo(np.ones(1))[0]
        Y[sp.iB, np.arange(nB)] = one
        self.timing['harmonic'] = time.time() - t1
        t1 = time.time()
        xp.lib.band_ltmul(nV, self.wM, xp.p(self.LM), xp.p(Y), nB)
        self.tau = xp.new(nB)
        self.colscale = np.zeros(nB)
        xp.lib.house_qr(nV, nB, xp.p(Y), xp.p(self.tau), xp.p(self.colscale))
        self.Y = Y
        self.timing['qr'] = time.time() - t1
        self.timing['setup_total'] = time.time() - t0
        import gc
        gc.collect()
        malloc_trim()
        if verbose:
            log(f"  RefSolver[{xp.kind},{entry_mode}{'' if entry_mode != 'pert' else f' d={delta:.0e} s={seed}'}] "
                f"nV={nV} nP={sp.nP} nB={nB} wA={self.wA} wM={self.wM} times " +
                ' '.join(f'{k}={v:.1f}s' for k, v in self.timing.items()))

    # ------------------------------------------------------------------ helpers
    def vec(self, v):
        """double array or (hi, lo) -> working-type vector"""
        if isinstance(v, tuple):
            return self.xp.from_hilo(v[0], v[1])
        if v.dtype == np.complex128:
            return v.copy()
        return self.xp.from_hilo(v)

    def Amul(self, z):
        y = self.xp.new(self.sp.nV)
        ip, ix, vv = self.Acsr
        self.xp.lib.csr_mv(self.sp.nV, self.xp.p(ip), self.xp.p(ix), self.xp.p(vv), self.xp.p(z), self.xp.p(y))
        return y

    def Mmul(self, z):
        y = self.xp.new(self.sp.nV)
        ip, ix, vv = self.Mcsr
        self.xp.lib.csr_mv(self.sp.nV, self.xp.p(ip), self.xp.p(ix), self.xp.p(vv), self.xp.p(z), self.xp.p(y))
        return y

    def solveA(self, fP):
        x = fP.copy()
        self.xp.lib.band_fsolve(self.sp.nP, self.wA, self.xp.p(self.LA), self.xp.p(x), 1, None)
        self.xp.lib.band_bsolve(self.sp.nP, self.wA, self.xp.p(self.LA), self.xp.p(x), 1, None)
        return x

    def LMt(self, z):
        y = z.copy()
        self.xp.lib.band_ltmul(self.sp.nV, self.wM, self.xp.p(self.LM), self.xp.p(y), 1)
        return y

    def mass_norm(self, z):
        return self.xp.norm(self.LMt(self.vec(z)))

    def mass_solve(self, l):
        x = self.vec(l)
        self.xp.lib.band_fsolve(self.sp.nV, self.wM, self.xp.p(self.LM), self.xp.p(x), 1, None)
        self.xp.lib.band_bsolve(self.sp.nV, self.wM, self.xp.p(self.LM), self.xp.p(x), 1, None)
        return x

    # ------------------------------------------------------------------ CR solve
    def solve(self, F_V):
        """F_V: loads (f, tau_i), i in V (double or (hi,lo)); returns (omega_h, omega_f) in the working type"""
        sp, xp = self.sp, self.xp
        F = self.vec(F_V)
        wf = xp.new(sp.nV)
        wf[sp.iP] = self.solveA(np.ascontiguousarray(F[sp.iP]))
        b = self.LMt(wf)
        xp.lib.qr_qt(sp.nV, sp.nB, xp.p(self.Y), xp.p(self.tau), xp.p(b))
        b[:sp.nB] = 0
        xp.lib.qr_q(sp.nV, sp.nB, xp.p(self.Y), xp.p(self.tau), xp.p(b))
        xp.lib.band_bsolve(sp.nV, self.wM, xp.p(self.LM), xp.p(b), 1, None)
        return b, wf

    # ------------------------------------------------------------------ residuals
    def res_a(self, z):
        """(2.4a) residual: min over psi of the M^{-1}-dual norm of (z, tau) - a(tau, psi), tau in V_h, relative to
        ||z||; equals ||P_H z|| / ||z|| because V_h = H_h (+) ran A_Omega (L^2-orthogonal)."""
        y = self.LMt(self.vec(z))
        nz = self.xp.norm(y)
        self.xp.lib.qr_qt(self.sp.nV, self.sp.nB, self.xp.p(self.Y), self.xp.p(self.tau), self.xp.p(y))
        return self.xp.norm(np.ascontiguousarray(y[:self.sp.nB])) / nz

    def res_b(self, z, F_V):
        """(2.4b) residual: ||A_PV z - F_P||_{A_PP^{-1}} / ||F_P||_{A_PP^{-1}} (dual norm of the residual functional
        on Psi_h in the energy norm |.|_1, relative to that of the load)"""
        sp, xp = self.sp, self.xp
        F = self.vec(F_V)
        r = xp.sub(np.ascontiguousarray(self.Amul(self.vec(z))[sp.iP]), np.ascontiguousarray(F[sp.iP]))
        def dn(v):
            x = np.ascontiguousarray(v).copy()
            xp.lib.band_fsolve(sp.nP, self.wA, xp.p(self.LA), xp.p(x), 1, None)
            return xp.norm(x)
        return dn(r) / dn(F[sp.iP])


    # ------------------------------------------------------------------ high-precision residuals and refinement
    # Vectors are numpy object arrays of mpf; the matrix entries are recomputed chunkwise in mpmath from the exact
    # (80-digit) 1D matrices, i.e. they are NOT the rounded entries used by the dd solver; products and sums in
    # mpmath at HPDPS digits.  Corrections use the double-double solver.
    HPDPS = 60

    def _hp_mv(self, which, x, chunk=100_000):
        assert self.hp_ok
        ip, ix, _ = self.Acsr if which == 'A' else self.Mcsr
        M1, nb, V = self.m1.mats, self.sp.nb, self.sp.V
        n = len(ip) - 1
        y = np.empty(n, dtype=object)
        rows = np.searchsorted(ip, np.arange(0, len(ix) + chunk, chunk))
        with mp.workdps(self.HPDPS):
            for k in range(len(rows) - 1):
                r0, r1 = rows[k], min(rows[k + 1], n)
                if r0 >= r1:
                    continue
                e0, e1 = ip[r0], ip[r1]
                rr = np.repeat(np.arange(r0, r1), np.diff(ip[r0:r1 + 1]))
                gx, gy = np.divmod(V[rr], nb)
                hx, hy = np.divmod(V[ix[e0:e1]], nb)
                if which == 'A':
                    a = (M1['Km'][gx, hx] * M1['Mf'][gy, hy] + M1['Mm'][gx, hx] * M1['Kf'][gy, hy]
                         + M1['Kp'][gx, hx] * M1['Mm'][gy, hy] + M1['Mp'][gx, hx] * M1['Km'][gy, hy])
                else:
                    a = M1['Mm'][gx, hx] * M1['Mf'][gy, hy] + M1['Mp'][gx, hx] * M1['Mm'][gy, hy]
                prod = a * x[ix[e0:e1]]
                y[r0:r1] = np.add.reduceat(prod, ip[r0:r1] - e0)
                del a, prod
        return y

    def to_hp(self, z):
        if isinstance(z, np.ndarray) and z.dtype == object:
            return z
        if isinstance(z, np.ndarray) and z.dtype == np.complex128:
            hi, lo = self.xp.to_hilo(z)
        else:
            hi, lo = np.asarray(z, float), np.zeros(len(z))
        with mp.workdps(self.HPDPS):
            return np.array([mp.mpf(h) + mp.mpf(l) for h, l in zip(hi, lo)], dtype=object)

    def from_hp(self, z):
        with mp.workdps(self.HPDPS):
            hi = np.array([float(v) for v in z])
            lo = np.array([float(v - mp.mpf(h)) for v, h in zip(z, hi)])
        return self.xp.from_hilo(hi, lo)

    def _zero_hp(self, n):
        z = np.empty(n, dtype=object)
        z[:] = mp.mpf(0)
        return z

    def _embedP(self, psiP):
        z = self._zero_hp(self.sp.nV)
        z[self.sp.iP] = psiP
        return z

    def correction(self, s1, s2):
        """dd solve of M dw - A_VP dpsi = s1, A_PV dw = s2 (s1 over V, s2 over P; working-type vectors)"""
        sp, xp = self.sp, self.xp
        w0 = xp.new(sp.nV)
        w0[sp.iP] = self.solveA(np.ascontiguousarray(s2))
        t = xp.sub(s1, self.Mmul(w0))
        xp.lib.band_fsolve(sp.nV, self.wM, xp.p(self.LM), xp.p(t), 1, None)
        xp.lib.qr_qt(sp.nV, sp.nB, xp.p(self.Y), xp.p(self.tau), xp.p(t))
        t[sp.nB:] = 0
        xp.lib.qr_q(sp.nV, sp.nB, xp.p(self.Y), xp.p(self.tau), xp.p(t))
        xp.lib.band_bsolve(sp.nV, self.wM, xp.p(self.LM), xp.p(t), 1, None)
        # dw = w0 + h  (w0 vanishes on B); negation is exact in the dd representation
        h, l = xp.to_hilo(w0)
        dw = xp.sub(t, xp.from_hilo(-h, -l))
        r = xp.sub(self.Mmul(dw), s1)
        dpsi = self.solveA(np.ascontiguousarray(r[sp.iP]))
        return dw, dpsi

    def hp_residuals(self, w, psiP, F_V):
        """s1 = -(M w - A_VP psi) over V, s2 = F_P - A_PV w over P (object arrays)"""
        sp = self.sp
        Mw = self._hp_mv('M', w)
        Ap = self._hp_mv('A', self._embedP(psiP))
        Aw = self._hp_mv('A', w)
        with mp.workdps(self.HPDPS):
            s1 = Ap - Mw
            s2 = F_V[sp.iP] - Aw[sp.iP]
        return s1, s2

    def refine(self, F_V, its=4, w0=None, log=None):
        """iterative refinement of the full CR system with high-precision residuals; returns object arrays
        (omega_h, psi_h over P) and the history"""
        sp, xp = self.sp, self.xp
        FV = self.to_hp(np.asarray(F_V, float))
        if w0 is None:
            w0, _ = self.solve(np.asarray(F_V, float))
        w = self.to_hp(w0)
        psi = self.to_hp(self.solveA(np.ascontiguousarray(self.Mmul(self.vec(w0))[sp.iP])))
        hist = []
        nF = self.xp.norm(self.vec(np.asarray(F_V, float)[sp.iP]))
        it = 0
        while True:
            s1, s2 = self.hp_residuals(w, psi, FV)
            s1d, s2d = self.from_hp(s1), self.from_hp(s2)
            ent = dict(it=it, s1_l2=xp.norm(s1d), s2_l2_rel=xp.norm(s2d) / nF)
            if it >= its:
                hist.append(ent)
                break
            dw, dpsi = self.correction(s1d, s2d)
            ent['dw_rel_mass'] = self.mass_norm(dw) / self.mass_norm(self.from_hp(w))
            hist.append(ent)
            if log:
                log(f"    refine it={it}: {ent}")
            dwh, dph = self.to_hp(dw), self.to_hp(dpsi)
            with mp.workdps(self.HPDPS):
                w = w + dwh
                psi = psi + dph
            it += 1
            if ent['dw_rel_mass'] < 1e-44:
                its = it
        if log:
            log(f"    refine final: {hist[-1]}")
        return w, psi, hist

    def refine_dirichlet(self, F_V, its=3):
        """omega_f (over V, zero on B) with high-precision residual refinement; returns a working-type vector"""
        sp = self.sp
        FV = self.to_hp(np.asarray(F_V, float))
        rhs = FV[sp.iP]
        x = self.to_hp(self.solveA(np.ascontiguousarray(self.vec(np.asarray(F_V, float)[sp.iP]))))
        for _ in range(its):
            Ax = self._hp_mv('A', self._embedP(x))
            with mp.workdps(self.HPDPS):
                r = rhs - Ax[sp.iP]
            dx = self.to_hp(self.solveA(np.ascontiguousarray(self.from_hp(r))))
            with mp.workdps(self.HPDPS):
                x = x + dx
        return self.from_hp(self._embedP(x))

    def hp_res(self, z, F_V, its=3):
        """residuals with the high-precision matrices for a given omega_h (any representation):
        res_a = ||M z - A_VP psi_z||_{M^{-1}} / ||z||_M with psi_z from the interior rows A_PP psi_z = (M z)_P
        (refined; an upper bound for ||P_H z|| / ||z||), res_b = ||A_PV z - F_P||_{A_PP^{-1}} / ||F_P||_{A_PP^{-1}}"""
        sp, xp = self.sp, self.xp
        zh = self.to_hp(z)
        Mz = self._hp_mv('M', zh)
        Az = self._hp_mv('A', zh)
        rhs = Mz[sp.iP]
        psi = self.to_hp(self.solveA(np.ascontiguousarray(self.from_hp(rhs))))
        for _ in range(its):
            Ap = self._hp_mv('A', self._embedP(psi))
            with mp.workdps(self.HPDPS):
                r = rhs - Ap[sp.iP]
            dpsi = self.to_hp(self.solveA(np.ascontiguousarray(self.from_hp(r))))
            with mp.workdps(self.HPDPS):
                psi = psi + dpsi
        Ap = self._hp_mv('A', self._embedP(psi))
        FV = self.to_hp(np.asarray(F_V, float))
        with mp.workdps(self.HPDPS):
            s1 = Mz - Ap
            s2 = Az[sp.iP] - FV[sp.iP]
        t = self.from_hp(s1)
        xp.lib.band_fsolve(sp.nV, self.wM, xp.p(self.LM), xp.p(t), 1, None)
        res_a = xp.norm(t) / self.mass_norm(self.from_hp(zh))
        u = self.from_hp(s2)
        xp.lib.band_fsolve(sp.nP, self.wA, xp.p(self.LA), xp.p(u), 1, None)
        f = self.vec(np.asarray(F_V, float)[sp.iP])
        xp.lib.band_fsolve(sp.nP, self.wA, xp.p(self.LA), xp.p(f), 1, None)
        return dict(res_a=res_a, res_b=xp.norm(u) / xp.norm(f),
                    s1_interior_max=float(max(abs(v) for v in s1[sp.iP])) if sp.nP else 0.0)

    # ------------------------------------------------------------------ conditioning estimates
    def cond_App_scaled(self, its=40, seed=0):
        """estimate of cond(D A_PP D), D = diag(A_PP)^{-1/2}: power iteration (lambda_max) and inverse iteration
        with the extended-precision Cholesky factor (lambda_min)"""
        sp, xp = self.sp, self.xp
        ip, ix, vv = self.Acsr
        hi, _ = xp.to_hilo(vv)
        import scipy.sparse as ssp
        A = ssp.csr_matrix((hi, ix, ip), shape=(sp.nV, sp.nV))[sp.iP][:, sp.iP]
        d = 1 / np.sqrt(A.diagonal())
        As = ssp.diags(d) @ A @ ssp.diags(d)
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(sp.nP)
        for _ in range(its):
            x = As @ x
            x /= np.linalg.norm(x)
        lmax = float(x @ (As @ x))
        y = rng.standard_normal(sp.nP)
        lmin = None
        for _ in range(its):
            v = xp.from_hilo(y * d)
            v = self.solveA(v)
            z = xp.to_float(v) * d
            lmin = float(np.linalg.norm(y) / np.linalg.norm(z)) if np.linalg.norm(z) > 0 else 0.0
            y = z / np.linalg.norm(z)
        return dict(lmax=lmax, lmin=lmin, cond=lmax / lmin)

    def cond_Y(self, its=40, seed=0):
        """2-norm condition of the column-scaled mass-weighted harmonic basis Y (= sqrt of the scaled Gram cond)"""
        nB, xp = self.sp.nB, self.xp
        rng = np.random.default_rng(seed)
        x = xp.from_hilo(rng.standard_normal(nB))
        smax = None
        for _ in range(its):
            y = xp.new(nB)
            xp.lib.tri_mul(nB, xp.p(self.Y), xp.p(x), xp.p(y), 0)
            z = xp.new(nB)
            xp.lib.tri_mul(nB, xp.p(self.Y), xp.p(y), xp.p(z), 1)
            nz = xp.norm(z)
            smax = np.sqrt(nz / xp.norm(x))
            x = xp.from_hilo(xp.to_float(z) / nz)
        x = xp.from_hilo(rng.standard_normal(nB))
        smin = None
        for _ in range(its):
            z = x.copy()
            xp.lib.tri_solve(nB, xp.p(self.Y), xp.p(z), 1)
            xp.lib.tri_solve(nB, xp.p(self.Y), xp.p(z), 0)
            nz = xp.norm(z)
            smin = np.sqrt(xp.norm(x) / nz)
            x = xp.from_hilo(xp.to_float(z) / nz)
        return dict(smax=float(smax), smin=float(smin), cond=float(smax / smin))


# ===================================================================================== quadrature (own design)
def _gl(q):
    x, w = np.polynomial.legendre.leggauss(q)
    return 0.5 * (x + 1), 0.5 * w


class Quad2D:
    """points of all cells of Omega in cell-local coordinates: per cell, anisotropic bisection of leaves until each
    side is <= eta * dist(leaf, 0) and <= hq (in x, y units), q x q Gauss-Legendre per leaf; the three cells with a
    corner at the origin use two Duffy triangles with radial grading u = z^mD and qD x qD Gauss points."""

    def __init__(self, m1, q=10, eta=1.0, hq=0.25, qD=24, mD=6):
        self.m1, self.q, self.eta, self.hq, self.qD, self.mD = m1, q, eta, hq, qD, mD
        b = m1.b
        nc = len(b) - 1
        gx, gw = _gl(q)
        GU, GV = np.meshgrid(gx, gx, indexing='ij')
        GW = np.outer(gw, gw)
        cx_l, cy_l, u_l, v_l, w_l = [], [], [], [], []
        nleaf = 0
        for cx in range(nc):
            for cy in range(nc):
                a, bb, c, d = b[cx], b[cx + 1], b[cy], b[cy + 1]
                if a >= 0 and c >= 0:
                    continue                                   # missing quadrant
                hx, hy = bb - a, d - c
                if (a == 0 or bb == 0) and (c == 0 or d == 0):
                    # Duffy: corner of the cell at the origin, local corner (us, vs)
                    us, vs = (0.0 if a == 0 else 1.0), (0.0 if c == 0 else 1.0)
                    zx, zw = _gl(qD)
                    Z, Vv = np.meshgrid(zx, zx, indexing='ij')
                    Wz = np.outer(zw, zw)
                    U = Z ** mD
                    jac = U * mD * Z ** (mD - 1) * Wz
                    for xi, et in ((U, U * Vv), (U * Vv, U)):
                        uu = np.abs(us - xi)
                        vv = np.abs(vs - et)
                        cx_l.append(np.full(uu.size, cx)); cy_l.append(np.full(uu.size, cy))
                        u_l.append(uu.ravel()); v_l.append(vv.ravel()); w_l.append((jac * hx * hy).ravel())
                    nleaf += 2
                    continue
                stack = [(0.0, 1.0, 0.0, 1.0)]
                while stack:
                    u0, u1, v0, v1 = stack.pop()
                    x0, x1 = a + hx * u0, a + hx * u1
                    y0, y1 = c + hy * v0, c + hy * v1
                    dx = 0.0 if x0 <= 0 <= x1 else min(abs(x0), abs(x1))
                    dy = 0.0 if y0 <= 0 <= y1 else min(abs(y0), abs(y1))
                    dist = np.hypot(dx, dy)
                    Lx, Ly = x1 - x0, y1 - y0
                    sx = Lx > eta * dist or Lx > hq
                    sy = Ly > eta * dist or Ly > hq
                    if not (sx or sy):
                        cx_l.append(np.full(q * q, cx)); cy_l.append(np.full(q * q, cy))
                        u_l.append((u0 + (u1 - u0) * GU).ravel()); v_l.append((v0 + (v1 - v0) * GV).ravel())
                        w_l.append(((u1 - u0) * (v1 - v0) * hx * hy * GW).ravel())
                        nleaf += 1
                        continue
                    us = [u0, 0.5 * (u0 + u1), u1] if sx else [u0, u1]
                    vs = [v0, 0.5 * (v0 + v1), v1] if sy else [v0, v1]
                    for i in range(len(us) - 1):
                        for j in range(len(vs) - 1):
                            stack.append((us[i], us[i + 1], vs[j], vs[j + 1]))
        self.cx = np.concatenate(cx_l).astype(np.int32)
        self.cy = np.concatenate(cy_l).astype(np.int32)
        del cx_l, cy_l
        self.u = np.concatenate(u_l)
        del u_l
        self.v = np.concatenate(v_l)
        del v_l
        self.w = np.concatenate(w_l)
        self.npts, self.nleaf = len(self.w), nleaf

    def XY(self, sl):
        b, cx, cy = self.m1.b, self.cx[sl], self.cy[sl]
        return b[cx] + (b[cx + 1] - b[cx]) * self.u[sl], b[cy] + (b[cy + 1] - b[cy]) * self.v[sl]

    def chunks(self, size=1_500_000):
        for s in range(0, self.npts, size):
            yield slice(s, min(s + size, self.npts))

    def loads(self, funcs):
        """raw (nb x nb) matrices (g, B_i B_j)_Omega for each callable g(X, Y) -> values"""
        m1, p, nb = self.m1, self.m1.p, self.m1.nb
        out = [np.zeros(nb * nb) for _ in funcs]
        for sl in self.chunks():
            Bx = m1.basis_local(self.cx[sl], self.u[sl])
            By = m1.basis_local(self.cy[sl], self.v[sl])
            fx, fy = m1.first[self.cx[sl]], m1.first[self.cy[sl]]
            X, Y = self.XY(sl)
            vals = [g(X, Y) * self.w[sl] for g in funcs]
            for r in range(p + 1):
                for s in range(p + 1):
                    idx = (fx + r) * nb + (fy + s)
                    bb = Bx[:, r] * By[:, s]
                    for o, v in zip(out, vals):
                        o += np.bincount(idx, weights=v * bb, minlength=nb * nb)
        return [o.reshape(nb, nb) for o in out]

    def errors(self, g, coefs):
        """||g - v_k||_{L2(Omega)} for each raw coefficient matrix (nb x nb) in coefs, and ||g||"""
        m1, p = self.m1, self.m1.p
        e2 = np.zeros(len(coefs))
        n2 = 0.0
        for sl in self.chunks():
            Bx = m1.basis_local(self.cx[sl], self.u[sl])
            By = m1.basis_local(self.cy[sl], self.v[sl])
            fx, fy = m1.first[self.cx[sl]], m1.first[self.cy[sl]]
            G = g(*self.XY(sl))
            w = self.w[sl]
            n2 += np.sum(w * G * G)
            for k, C in enumerate(coefs):
                val = np.zeros(len(w))
                for r in range(p + 1):
                    for s in range(p + 1):
                        val += C[fx + r, fy + s] * Bx[:, r] * By[:, s]
                e2[k] += np.sum(w * (G - val) ** 2)
        return np.sqrt(e2), np.sqrt(n2)


# ===================================================================================== manufactured fields
_CRN = None


def crn():
    """the paper's script (for its symbolic fields only); imported lazily"""
    global _CRN
    if _CRN is None:
        sys.path.insert(0, SCRIPTS)
        dps = mp.mp.dps
        import cr_lshape_numerics as m      # noqa: E402  (sets mp.mp.dps = 40 at import)
        mp.mp.dps = dps
        _CRN = m
    return _CRN


def f_field(X, Y):
    return crn().fields(X, Y, ('f',))['f']


def omega_field(X, Y):
    return crn().fields(X, Y, ('omega',))['omega']


def independent_fields_check(points, dps=40):
    """own mpmath construction of S_1 (sigma, clamped-wedge null vector by SVD, normalization max Theta = +1),
    psi = S_1 b, omega = -Delta psi and f = Delta^2 psi by mp.diff; compared with cr_lshape_numerics.fields"""
    out = []
    with mp.workdps(dps):
        s = mp.findroot(lambda z: mp.sin(3 * mp.pi * z / 2) - z, mp.mpf('0.54'))
        a1, a2 = s + 1, s - 1
        W = 3 * mp.pi / 2
        rows = []
        for ph in (mp.mpf(0), W):
            rows.append([mp.cos(a1 * ph), mp.sin(a1 * ph), mp.cos(a2 * ph), mp.sin(a2 * ph)])
            rows.append([-a1 * mp.sin(a1 * ph), a1 * mp.cos(a1 * ph), -a2 * mp.sin(a2 * ph), a2 * mp.cos(a2 * ph)])
        U, S, Vt = mp.svd_r(mp.matrix(rows))
        kmin = min(range(4), key=lambda i: S[i])
        cvec = [Vt[kmin, k] for k in range(4)]
        theta = lambda ph: -4 * s * (cvec[2] * mp.cos(a2 * ph) + cvec[3] * mp.sin(a2 * ph))
        grid = [W * k / 2000 for k in range(2001)]
        k = max(range(2001), key=lambda i: abs(theta(grid[i])))
        phm = mp.findroot(lambda ph: mp.diff(theta, ph), grid[k]) if 0 < k < 2000 else grid[k]
        scale = theta(phm)
        cvec = [x / scale for x in cvec]

        def psi(x, y):
            r = mp.sqrt(x * x + y * y)
            th = mp.atan2(y, x)
            if th < mp.pi / 4:
                th += 2 * mp.pi
            ph = th - mp.pi / 2
            F = cvec[0] * mp.cos(a1 * ph) + cvec[1] * mp.sin(a1 * ph) + cvec[2] * mp.cos(a2 * ph) + cvec[3] * mp.sin(a2 * ph)
            return r ** a1 * F * (1 - x * x) ** 2 * (1 - y * y) ** 2

        X = np.array([q[0] for q in points])
        Yp = np.array([q[1] for q in points])
        code = crn().fields(X, Yp, ('omega', 'f'))
        for i, (x0, y0) in enumerate(points):
            x0m, y0m = mp.mpf(x0), mp.mpf(y0)
            d = lambda a, b: mp.diff(psi, (x0m, y0m), (a, b))
            om = -(d(2, 0) + d(0, 2))
            f = d(4, 0) + 2 * d(2, 2) + d(0, 4)
            out.append(dict(x=x0, y=y0, omega_mp=float(om), omega_code=float(code['omega'][i]),
                            f_mp=float(f), f_code=float(code['f'][i]),
                            rel_omega=float(abs(om - code['omega'][i]) / abs(om)),
                            rel_f=float(abs(f - code['f'][i]) / abs(f))))
        return dict(sigma=float(s), sigma_minus_paper=float(s - mp.mpf(SIGMA)), wedge_svd_smin=float(min(S)), wedge_svd_smax=float(max(S)),
                    points=out)
