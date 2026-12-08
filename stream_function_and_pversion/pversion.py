"""Task (2): p-version of the Ciarlet-Raviart method on the fixed mesh with breakpoints {-1, 0, 1} (three unit
squares), C^0 Q_p, test solution psi = S_1 b.

AI-written (Claude, 2026-12-07); not verified by the authors.

Route A (this file, independent of the mode solver): integrated Legendre basis per half-interval (hat functions at
-1, 0, 1 and bubbles b_k(s) = int_{-1}^s L_{k-1}, k = 2..p, scaled to unit stiffness), assembled 2D mass/stiffness on
the three quadrants, the CR saddle-point system
    [ M_VV  -A_VP ] [omega]   [ 0 ]
    [ A_PV    0   ] [ psi ] = [ F ]
solved by dense LU (a) in double precision for all p, (b) in mpmath (dps 40, matrices and loads converted from double)
for small p, (c) with all double data perturbed by 1e-15 (reliability test of the paper).  The univariate matrices
are formed exactly (Gauss-Legendre with p+2 points on each half, in mpmath, rounded once).
Route B: the paper's mode solver (local copies cr_lshape_numerics.Disc2D with n = 1 (B-spline = Bernstein basis) +
mode_solver.Half1D/ModeSolver), with its own quadrature rule (q = p + 12 Gauss points per subcell).
Quadrature for route A: tensor rule of bound_lib.quad1d_mf with tail='gauss' (geometric toward 0, 40 levels, width
<= 1/8 elsewhere) and q = 40 points per subcell (exact for polynomial factors of degree <= 79 >= 2 p_max + ...);
the exact fields are evaluated once on this grid and reused for all p.

Run: OMP_NUM_THREADS=2 python pversion.py --pmax 24 --pmp 6 --pmode 16
Output: results/pversion.json
"""
import argparse
import json
import os
import sys
import time

import mpmath as mp
import numpy as np
import scipy
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bound_lib as bl  # noqa: E402
import cr_lshape_numerics as crn  # noqa: E402
from mode_solver import Half1D, ModeSolver  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SIGMA = crn.SIGMA


# ------------------------------------------------------------------ univariate integrated Legendre basis
def legendre_vals(s, kmax):
    """L_0..L_kmax at s (array), and derivatives"""
    L = np.zeros((kmax + 1,) + np.shape(s))
    dL = np.zeros_like(L)
    L[0] = 1.0
    if kmax >= 1:
        L[1] = s
        dL[1] = 1.0
    for k in range(1, kmax):
        L[k + 1] = ((2 * k + 1) * s * L[k] - k * L[k - 1]) / (k + 1)
        dL[k + 1] = dL[k - 1] + (2 * k + 1) * L[k]
    return L, dL


class Basis1D:
    """global basis on [-1,1] with breakpoints -1, 0, 1: index 0: hat at -1, 1: hat at 0, 2: hat at 1,
    3..p+1: bubbles on [-1,0] (k = 2..p), p+2..2p: bubbles on [0,1].  Each bubble scaled to unit stiffness."""

    def __init__(self, p):
        self.p = p
        self.nb = 2 * p + 1
        # support of each function: 'L' = [-1,0], 'R' = [0,1], 'B' = both
        self.supp = ['L', 'B', 'R'] + ['L'] * (p - 1) + ['R'] * (p - 1)
        self.scale = np.array([np.sqrt((2 * k - 1) / 4.0) for k in range(2, p + 1)])
        self._mats()

    def local(self, s):
        """values and d/ds of the local functions [N0=(1-s)/2, N1=(1+s)/2, b_2..b_p] at reference points s"""
        p = self.p
        L, dL = legendre_vals(s, p)
        V = [0.5 * (1 - s), 0.5 * (1 + s)]
        D = [-0.5 + 0 * s, 0.5 + 0 * s]
        for k in range(2, p + 1):
            V.append((L[k] - L[k - 2]) / (2 * k - 1))
            D.append(L[k - 1])
        return np.array(V), np.array(D)

    def eval(self, X):
        """values (nX x nb) and x-derivatives of the global basis at points X in [-1,1]"""
        p = self.p
        B = np.zeros((len(X), self.nb))
        dB = np.zeros_like(B)
        for side, msk in (('L', X < 0), ('R', X >= 0)):
            x = X[msk]
            s = 2 * x + 1 if side == 'L' else 2 * x - 1      # reference coordinate, dx = ds / 2
            V, D = self.local(s)
            D = 2 * D
            iv = (0, 1) if side == 'L' else (1, 2)
            ib = list(range(3, p + 2)) if side == 'L' else list(range(p + 2, 2 * p + 1))
            for a, i in enumerate(iv):
                B[msk, i] = V[a]
                dB[msk, i] = D[a]
            for a, i in enumerate(ib):
                B[msk, i] = V[2 + a] * self.scale[a]
                dB[msk, i] = D[2 + a] * self.scale[a]
        return B, dB

    def _mats(self):
        """exact mass/stiffness on each half (mpmath Gauss-Legendre with p+2 points, rounded once)"""
        p = self.p
        with mp.workdps(40):
            xs, ws = mp.gauss_legendre_nodes(p + 2) if hasattr(mp, 'gauss_legendre_nodes') else _gl_mp(p + 2)
            loc_V, loc_D = [], []
            for x in xs:
                Lk = [mp.mpf(1), x]
                for k in range(1, p):
                    Lk.append(((2 * k + 1) * x * Lk[k] - k * Lk[k - 1]) / (k + 1))
                V = [(1 - x) / 2, (1 + x) / 2] + [(Lk[k] - Lk[k - 2]) / (2 * k - 1) for k in range(2, p + 1)]
                D = [mp.mpf(-1) / 2, mp.mpf(1) / 2] + [Lk[k - 1] for k in range(2, p + 1)]
                loc_V.append(V)
                loc_D.append(D)
            nl = p + 1
            Ml = [[mp.fsum(w * v[a] * v[c] / 2 for w, v in zip(ws, loc_V)) for c in range(nl)] for a in range(nl)]
            Kl = [[mp.fsum(w * dd[a] * dd[c] * 2 for w, dd in zip(ws, loc_D)) for c in range(nl)] for a in range(nl)]
        sc = np.concatenate([[1.0, 1.0], self.scale])
        Ml = np.array([[float(v) for v in r] for r in Ml]) * sc[:, None] * sc[None, :]
        Kl = np.array([[float(v) for v in r] for r in Kl]) * sc[:, None] * sc[None, :]
        self.M, self.K = {}, {}
        for side in ('L', 'R'):
            idx = [0, 1] + list(range(3, p + 2)) if side == 'L' else [1, 2] + list(range(p + 2, 2 * p + 1))
            M = np.zeros((self.nb, self.nb))
            K = np.zeros_like(M)
            M[np.ix_(idx, idx)] = Ml
            K[np.ix_(idx, idx)] = Kl
            self.M[side], self.K[side] = M, K


def _gl_mp(q):
    xs, ws = [], []
    for k in range(1, q + 1):
        x = mp.cos(mp.pi * (k - mp.mpf(1) / 4) / (q + mp.mpf(1) / 2))
        for _ in range(100):
            P0, P1 = mp.mpf(1), x
            for j in range(1, q):
                P0, P1 = P1, ((2 * j + 1) * x * P1 - j * P0) / (j + 1)
            dP = q * (x * P1 - P0) / (x * x - 1)
            dx = P1 / dP
            x -= dx
            if abs(dx) < mp.mpf(10) ** (-mp.mp.dps + 5):
                break
        P0, P1 = mp.mpf(1), x
        for j in range(1, q):
            P0, P1 = P1, ((2 * j + 1) * x * P1 - j * P0) / (j + 1)
        dP = q * (x * P1 - P0) / (x * x - 1)
        xs.append(x)
        ws.append(2 / ((1 - x * x) * dP * dP))
    return xs, ws


QUADS = (('L', 'L'), ('L', 'R'), ('R', 'L'))      # (x side, y side) of the three squares of Omega


class Disc:
    def __init__(self, p):
        self.p = p
        b = self.b = Basis1D(p)
        nb = b.nb
        ix, iy = np.divmod(np.arange(nb * nb), nb)
        sx = np.array(b.supp)[ix]
        sy = np.array(b.supp)[iy]
        keep = ~((sx == 'R') & (sy == 'R'))
        V = np.where(keep)[0]
        # Psi_h: vanish on dOmega (x=-1, y=-1, x=1 (y<0), y=1 (x<0), notch edges x=0 (y>0), y=0 (x>0))
        onb = ((ix == 0) | (iy == 0) | (ix == 2) | (iy == 2)
               | ((ix == 1) & np.isin(sy, ['R', 'B'])) | ((iy == 1) & np.isin(sx, ['R', 'B'])))
        self.V = V
        self.iP = np.where(~onb[V])[0]
        self.iB = np.where(onb[V])[0]
        self.nV, self.nP = len(V), len(self.iP)
        M = sum(np.kron(b.M[a], b.M[c]) for a, c in QUADS)
        A = sum(np.kron(b.K[a], b.M[c]) + np.kron(b.M[a], b.K[c]) for a, c in QUADS)
        self.M = M[np.ix_(V, V)]
        self.A = A[np.ix_(V, V)]

    def saddle(self):
        iP = self.iP
        nV, nP = self.nV, self.nP
        K = np.zeros((nV + nP, nV + nP))
        K[:nV, :nV] = self.M
        K[:nV, nV:] = -self.A[:, iP]
        K[nV:, :nV] = self.A[iP]
        return K


def grid(q=40, levels=40, hq=1 / 8):
    X, W = bl.quad1d_mf(np.array([-1.0, 0.0, 1.0]), q, levels, hq, tail='gauss')
    return X, W


def fields_grid(X, keys, chunk=4e5):
    nq = len(X)
    rows = max(1, int(chunk // nq))
    out = {k: np.empty((nq, nq)) for k in keys}
    for i0 in range(0, nq, rows):
        sl = slice(i0, min(i0 + rows, nq))
        XX = np.repeat(X[sl, None], nq, 1)
        YY = np.repeat(X[None, :], XX.shape[0], 0)
        fl = crn.fields(XX, YY, keys)
        for k in keys:
            out[k][sl] = fl[k]
    return out


def route_A(p, X, W, FG, pmp, rng):
    t0 = time.time()
    d = Disc(p)
    nb = d.b.nb
    B, dB = d.b.eval(X)
    inO = ~((X[:, None] > 0) & (X[None, :] > 0))
    Wt = W[:, None] * W[None, :] * inO
    Fraw = (B.T @ (FG['f'] * Wt) @ B).ravel()[d.V]
    Oraw = (B.T @ (FG['omega'] * Wt) @ B).ravel()[d.V]
    K = d.saddle()
    rhs = np.concatenate([np.zeros(d.nV), Fraw[d.iP]])
    y = sla.solve(K, rhs)
    o = dict(p=p, nV=d.nV, nP=d.nP, nsys=len(rhs))
    o['saddle_res_rel'] = float(np.linalg.norm(K @ y - rhs) / np.linalg.norm(rhs))
    if p <= 24:                                   # dense SVDs; skipped for the extension p > 24 (memory/time)
        sv = np.linalg.svd(K, compute_uv=False)
        o['cond2_saddle'] = float(sv[0] / sv[-1])
        o['cond2_M_VV'] = float(np.linalg.cond(d.M))
        App = d.A[np.ix_(d.iP, d.iP)]
        o['cond2_A_PP'] = float(np.linalg.cond(App))
    else:
        o['cond2_saddle'] = o['cond2_M_VV'] = o['cond2_A_PP'] = float('nan')
    w = y[:d.nV]
    psiP = y[d.nV:]
    cb = sla.solve(d.M, Oraw, assume_a='pos')

    def coef(v):
        C = np.zeros(nb * nb)
        C[d.V] = v
        return C.reshape(nb, nb)

    def l2(Cmat, target):
        return float(np.sqrt(np.sum((target - B @ Cmat @ B.T) ** 2 * Wt)))

    Cw, Cb = coef(w), coef(cb)
    psi_full = np.zeros(d.nV)
    psi_full[d.iP] = psiP
    Cp = coef(psi_full)
    o['err'] = l2(Cw, FG['omega'])
    o['best'] = l2(Cb, FG['omega'])
    o['ratio'] = o['err'] / o['best']
    o['psi_err'] = l2(Cp, FG['psi'])
    gx = np.sum((FG['px'] - dB @ Cp @ B.T) ** 2 * Wt)
    gy = np.sum((FG['py'] - B @ Cp @ dB.T) ** 2 * Wt)
    o['grad_psi_err'] = float(np.sqrt(gx + gy))
    # perturbation test (all double data: M, A, loads), relative 1e-15
    pert = lambda a: a * (1 + 1e-15 * rng.uniform(-1, 1, a.shape))
    Mp = np.triu(pert(d.M))
    Mp = Mp + np.triu(Mp, 1).T
    Ap = np.triu(pert(d.A))
    Ap = Ap + np.triu(Ap, 1).T
    Kp = np.zeros_like(K)
    Kp[:d.nV, :d.nV] = Mp
    Kp[:d.nV, d.nV:] = -Ap[:, d.iP]
    Kp[d.nV:, :d.nV] = Ap[d.iP]
    yp = sla.solve(Kp, np.concatenate([np.zeros(d.nV), pert(Fraw)[d.iP]]))
    dw = yp[:d.nV] - w
    o['unc_over_err'] = float(np.sqrt(abs(dw @ d.M @ dw)) / o['err'])
    # extended precision solve of the same (rounded) system
    if p <= pmp:
        tm = time.time()
        with mp.workdps(40):
            Km = mp.matrix(K.tolist())
            ym = mp.lu_solve(Km, mp.matrix(rhs.tolist()))
            ymd = np.array([float(v) for v in ym])
        dw = ymd[:d.nV] - w
        o['mp_vs_double_rel_err'] = float(np.sqrt(abs(dw @ d.M @ dw)) / o['err'])
        o['t_mp'] = time.time() - tm
    o['norm_omega'] = float(np.sqrt(np.sum(FG['omega'] ** 2 * Wt)))
    o['sec'] = time.time() - t0
    o['_w'] = (B, Cw)
    return o


def route_B(p, q_extra=12):
    """mode solver (paper code), its own quadrature; returns err, best, diagnostics and the vorticity evaluator"""
    t0 = time.time()
    o = crn.run_case('c0', p, 1, 1.0, q=p + q_extra, levels=40, hq=1 / 8, method='mode', pert=True)
    keep = ('err', 'best', 'ratio', 'num_unc_over_err', 'nV', 'nq1d')
    r = {k: o[k] for k in keep}
    r['cond_G_scaled'] = o['diag']['cond_G_scaled']
    r['orth_PH_omegah_rel'] = o['diag']['orth_PH_omegah_rel']
    r['sec'] = time.time() - t0
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pmax', type=int, default=24)
    ap.add_argument('--pmp', type=int, default=6)
    ap.add_argument('--pmode', type=int, default=16)
    ap.add_argument('--q', type=int, default=40)
    ap.add_argument('--pmin', type=int, default=2)
    ap.add_argument('--out', default='pversion.json')
    a = ap.parse_args()
    out = os.path.join(HERE, 'results', a.out)
    print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
    t0 = time.time()
    X, W = grid(a.q)
    FG = fields_grid(X, ('omega', 'f', 'psi', 'px', 'py'))
    print(f'grid nq={len(X)} fields {time.time() - t0:.0f}s', flush=True)
    rng = np.random.default_rng(31)
    res = dict(meta=dict(bl.meta(), argv=sys.argv, q=a.q, nq=len(X), scipy=scipy.__version__), rows=[])
    for p in range(a.pmin, a.pmax + 1):          # p = 1: Psi_h = {0} on this mesh, omega_h = 0
        o = route_A(p, X, W, FG, a.pmp, rng)
        B, Cw = o.pop('_w')
        if 2 <= p <= a.pmode:
            try:
                rb = route_B(p)
                o['modesolver'] = rb
                o['modesolver_err_rel_diff'] = abs(rb['err'] - o['err']) / o['err']
            except Exception as e:  # noqa: BLE001
                o['modesolver'] = dict(failed=f'{type(e).__name__}: {e}')
        res['rows'].append(o)
        ms = o.get('modesolver', {})
        print(f"p={p:2d} nV={o['nV']:5d} err={o['err']:.6e} best={o['best']:.6e} ratio={o['ratio']:.4f} "
              f"psi_err={o['psi_err']:.3e} grad_psi_err={o['grad_psi_err']:.3e} res={o['saddle_res_rel']:.1e} "
              f"cond(K)={o['cond2_saddle']:.1e} cond(M)={o['cond2_M_VV']:.1e} cond(A_PP)={o['cond2_A_PP']:.1e} "
              f"unc/err={o['unc_over_err']:.1e} mp={o.get('mp_vs_double_rel_err', float('nan')):.1e} "
              f"| mode: err={ms.get('err', float('nan')):.6e} unc={ms.get('num_unc_over_err', float('nan')):.1e} "
              f"condG={ms.get('cond_G_scaled', float('nan')):.1e} | {o['sec']:.0f}s rss={bl.maxrss_mb():.0f}MB",
              flush=True)
        with open(out + '.tmp', 'w') as fh:
            json.dump(res, fh, indent=1, default=float)
        os.replace(out + '.tmp', out)


if __name__ == '__main__':
    main()
