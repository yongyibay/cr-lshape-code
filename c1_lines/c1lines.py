#!/usr/bin/env python
"""CR method on the L-shaped domain with splines that are C^{p-1} ACROSS the corner lines x = 0, y = 0.

AI-written (Claude, 2026-12-07) for the SINUM revision (referee point: section 6 leaves open whether the method
attains the best-approximation rate when the splines are C^1 across the corner lines).  Not verified by the authors.

Spaces (univariate S on [-1,1], breakpoints +-(j/n)^beta, j = 0..n, degree p):
    'cmax'  : C^{p-1} at ALL interior breakpoints, including 0 (all interior knots simple).          [new]
    'cmax0' : C^{p-1} at interior breakpoints except C^0 at 0 (knot 0 of multiplicity p).            [control]
V_h = (S x S)|_Omega, Psi_h = {v in V_h : v = 0 on the whole boundary of Omega, notch edges included}.

Construction of Psi_h for 'cmax'.  With a simple knot at 0, exactly p B-splines B_i, i in I0, are nonzero at 0, with
values w_i > 0.  Let U = [Q, w/|w|] be a p x p orthogonal matrix (Q an orthonormal basis of w^perp) and replace
{B_i : i in I0} by the rotated functions B~ = B_{I0} U.  The p-1 functions B_{I0} Q vanish at 0 and stay C^{p-1};
only B~_{i0} = B_{I0} w/|w| is nonzero at 0.  The rotated univariate basis spans the same space S, so V_h is
unchanged, and in the tensor basis B~_i(x) B~_j(y) the notch constraint "v(0,y) = 0 for 0 < y < 1" is equivalent to
"coefficient (i0, j) = 0 for every j whose support meets (0,1)" (the B~_j with such supports are linearly independent
on (0,1)), and likewise for y = 0.  This is the per-transverse-index elimination of the notch constraint, and it is
exactly the dof structure of the original driver (one function nonzero at 0), so the original Disc2D (assembly,
assembled P_H solver with iterative refinement, perturbation clone, errors, L^2 projection) is reused unchanged on
the rotated space.  The part 'verify' checks dim Psi_h against the rank of the boundary trace map in the raw
B-spline basis and that random Psi_h functions vanish on all six boundary pieces.

Solver: assembled double-precision P_H solver of the original driver (omega_h = omega_f - P_H omega_f, SuperLU for the
Dirichlet block, dense Cholesky of the scaled Gram matrix of the discrete harmonic extensions, iterative refinement on
the full CR system with componentwise backward error).  The mode solver of scripts/mode_solver.py does not apply to
'cmax' (it needs C^0 at 0).  Reliability per run: perturbation test (all assembled entries and loads perturbed
relatively by 1e-15 at random, two seeds, full re-solve); rows with max ||difference|| / error >= 1e-2 are flagged.
For 'cmax0' the mode solver is run on the same discretization (crosscheck part / --mode) to validate the assembled
solver on the beta = 3 meshes.

Imports scripts/cr_lshape_numerics.py and scripts/mode_solver.py read-only (no monkeypatching).

Parts:  verify | main [--kinds cmax,cmax0] [--ps 2,3] [--betas 1,2,3] [--nmax 128] [--resume] [--out name]
        | crosscheck
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import BSpline

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.abspath(os.path.join(HERE, '..', 'main_numerics'))
sys.path.insert(0, SCRIPTS)
import cr_lshape_numerics as cr  # noqa: E402
from mode_solver import Half1D, ModeSolver  # noqa: E402

RES = os.path.join(HERE, 'results')


# ===================================================================================== smooth-across space
class Space1DS:
    """degree p, C^{p-1} at all interior breakpoints (including 0), with the I0 block rotated (see header)."""

    def __init__(self, p, n, beta, q=10, levels=40, hq=1 / 8):
        self.kind, self.p, self.n, self.beta = 'cmax', p, n, beta
        self.b = b = cr.breakpoints(n, beta)
        self.T = T = np.concatenate([np.full(p + 1, b[0]), b[1:-1], np.full(p + 1, b[-1])])
        self.nb = nb = len(T) - p - 1
        lo, hi = T[:nb].copy(), T[p + 1:p + 1 + nb].copy()
        row0 = BSpline.design_matrix(np.array([0.0]), T, p).toarray()[0]
        I0 = np.where(np.abs(row0) > 1e-15)[0]
        assert len(I0) == p and np.array_equal(I0, np.where((lo < 0) & (hi > 0))[0]), (I0, p)
        w = row0[I0]
        wh = w / np.linalg.norm(w)
        Qf, _ = np.linalg.qr(wh[:, None], mode='complete')
        U = np.column_stack([Qf[:, 1:], wh])               # orthogonal; last column = w/|w|
        assert np.abs(U.T @ U - np.eye(p)).max() < 1e-14 and np.abs(w @ U[:, :-1]).max() < 1e-15
        Ux = np.eye(nb)
        Ux[np.ix_(I0, I0)] = U
        self.Ux, self.I0, self.w0 = Ux, I0, w
        self.i0 = int(I0[-1])
        r0 = row0 @ Ux
        assert abs(r0[self.i0] - np.linalg.norm(w)) < 1e-14 and (np.abs(r0) > 1e-14).sum() == 1
        lo[I0], hi[I0] = lo[I0].min(), hi[I0].max()
        self.sup_lo, self.sup_hi = lo, hi
        self.X, self.W = cr.quad1d(b, q, levels, hq)
        Bq, dBq = cr.bs_eval(T, p, self.X)
        self.Bq, self.dBq = Bq @ Ux, dBq @ Ux
        g, wg = np.polynomial.legendre.leggauss(p + 2)
        a, d = b[:-1], b[1:]
        Xg = (a[:, None] + 0.5 * (d - a)[:, None] * (g + 1)).ravel()
        Wg = (0.5 * (d - a)[:, None] * wg).ravel()
        Bg, dBg = cr.bs_eval(T, p, Xg)
        Bg, dBg = Bg @ Ux, dBg @ Ux
        self.M, self.K = {}, {}
        for side, msk in (('n', Xg < 0), ('p', Xg > 0)):
            ww = Wg * msk
            self.M[side] = Bg.T @ (ww[:, None] * Bg)
            self.K[side] = dBg.T @ (ww[:, None] * dBg)

    def eval(self, X):
        B, dB = cr.bs_eval(self.T, self.p, np.asarray(X, float))
        return B @ self.Ux, dB @ self.Ux


class Disc2DS(cr.Disc2D):
    """cr.Disc2D on a given univariate space object (body of cr.Disc2D.__init__ with Space1D replaced)."""

    def __init__(self, S):
        t0 = time.time()
        self.kind, self.p, self.n, self.beta = S.kind, S.p, S.n, S.beta
        self.S = S
        nb = self.nb = S.nb
        cs = sp.csr_matrix
        rects = [('n', 'n'), ('n', 'p'), ('p', 'n')]
        M = sum(sp.kron(cs(S.M[a]), cs(S.M[c])) for a, c in rects).tocsr()
        A = sum(sp.kron(cs(S.K[a]), cs(S.M[c])) + sp.kron(cs(S.M[a]), cs(S.K[c])) for a, c in rects).tocsr()
        ix, iy = np.divmod(np.arange(nb * nb), nb)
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


def make_disc(kind, p, n, beta):
    if kind == 'cmax':
        return Disc2DS(Space1DS(p, n, beta))
    return cr.Disc2D(kind, p, n, beta)


def space_eval(d, X):
    S = d.S
    if isinstance(S, Space1DS):
        return S.eval(X)
    return cr.bs_eval(S.T, S.p, np.asarray(X, float))


# ===================================================================================== one run
def mnorm(d, v):
    return float(np.sqrt(abs(v @ (d.MVV @ v))))


def run_case(kind, p, n, beta, seeds=(11, 12), delta=1e-15, mode=False, saddle=False):
    t0 = time.time()
    d = make_disc(kind, p, n, beta)
    Fl, Ol, OM = d.grid_pass()
    o = dict(kind=kind, p=p, n=n, beta=beta, nV=d.nV, nP=d.nP, nB=d.nB, nq1d=len(d.S.X),
             h_min=float(d.S.b[d.n + 1]), aspect_max=float((d.S.b[-1] - d.S.b[-2]) / d.S.b[d.n + 1]),
             method='assembled')
    if mode:   # mode solver on the same discretization (cmax0 only), before the assembled factorization
        ts = time.time()
        h1 = Half1D(kind, p, n, beta, verbose=False)
        ms = ModeSolver(d, h1)
        ms.setup(verbose=False)
        wm = ms.solve(d.Fraw)
        ms.release()
        wmp = ms.solve(d.Fraw, delta=delta, seed=11)
        o['mode_pert_unc_over_err'] = mnorm(d, wmp - wm) / d.errors(wm, OM)[0]
        ms.release()
        del ms, h1
        o['t_mode'] = time.time() - ts
    d.factor()
    d.build_G()
    wh, _ = d.solve_cr(Fl)
    o['diag'] = {k: v for k, v in d.diag.items()}
    o['t_solve'] = time.time() - t0
    err, err_d, nrm, nrm_d = d.errors(wh, OM)
    cb = d.mass_solve(Ol)
    best, best_d, _, _ = d.errors(cb, OM)
    o.update(err=err, best=best, ratio=err / best, err_disk=err_d, best_disk=best_d, ratio_disk=err_d / best_d,
             norm_omega=nrm, res_mass_rel=d.diag.get('res_mass_rel'))
    # perturbation (reliability) test: relative perturbations delta of all assembled entries and of the load
    unc = []
    for sd in seeds:
        rng = np.random.default_rng(sd + 100)
        dp = d.perturbed_clone(delta, sd)
        dp.factor()
        dp.build_G()
        wp, _ = dp.solve_cr(Fl * (1 + delta * rng.uniform(-1, 1, Fl.shape)))
        unc.append(mnorm(d, wp - wh) / err)
        del dp
    o['pert_unc_over_err'] = unc
    o['num_unc_over_err'] = max(unc)
    o['reliable'] = bool(max(unc) < 1e-2)
    if mode:
        o['mode_err'] = d.errors(wm, OM)[0]
        o['asm_vs_mode_rel'] = mnorm(d, wh - wm) / err      # relative to the error
    if saddle:
        ws, _, res_s = d.solve_saddle(Fl)
        o['saddle_res'] = res_s
        o['saddle_vs_asm_rel'] = mnorm(d, ws - wh) / err
        o['saddle_err'] = d.errors(ws, OM)[0]
    o['sec'] = time.time() - t0
    o['maxrss_MB'] = cr.maxrss_mb()
    return o


def fmt(o):
    dg = o['diag']
    s = (f"{o['kind']:5s} p={o['p']} beta={o['beta']:.1f} n={o['n']:4d} nV={o['nV']:7d} nP={o['nP']:7d} "
         f"nB={o['nB']:5d} asp={o['aspect_max']:.1e} err={o['err']:.5e} best={o['best']:.5e} ratio={o['ratio']:.4f} "
         f"| bwd={dg['bwd_err']:.0e} condG={dg['cond_G_scaled']:.1e} cond1A={dg.get('cond1_App_scaled', 0):.1e} "
         f"unc/err={o['num_unc_over_err']:.1e}{'' if o['reliable'] else ' UNRELIABLE'}")
    if 'asm_vs_mode_rel' in o:
        s += f" | mode: err={o['mode_err']:.5e} |asm-mode|/err={o['asm_vs_mode_rel']:.1e}"
    if 'saddle_vs_asm_rel' in o:
        s += f" | saddle: |sad-asm|/err={o['saddle_vs_asm_rel']:.1e} res={o['saddle_res']:.0e}"
    s += f" {o['sec']:.0f}s rss={o['maxrss_MB']:.0f}MB"
    return s


def add_rates(rows):
    for a, c in zip(rows[:-1], rows[1:]):
        L = np.log(c['n'] / a['n'])
        for k in ('err', 'best', 'err_disk', 'best_disk'):
            c['rate_' + k] = float(np.log(a[k] / c[k]) / L)


def meta():
    import scipy
    return dict(sigma=cr.SIGMA, numpy=np.__version__, scipy=scipy.__version__,
                omp=os.environ.get('OMP_NUM_THREADS'), date=time.strftime('%Y-%m-%d %H:%M:%S'),
                quadrature='cr.quad1d defaults: q=10 Gauss points, 40 geometric levels toward 0, hq=1/8',
                precision='double (assembled matrices)', solver='cr.Disc2D assembled P_H solver + refinement')


# ===================================================================================== parts
def part_verify(args):
    rng = np.random.default_rng(3)
    rep = dict(meta=meta(), cases=[])
    t = rng.uniform(0, 1, 300)
    s2 = rng.uniform(-1, 1, 300)
    one = np.ones(300)
    pieces = {'x=-1': (-one, s2), 'y=-1': (s2, -one), 'x=1,y<0': (one * (1 - 1e-15), -t), 'y=1,x<0': (-t, one * (1 - 1e-15)),
              'x=0,y>0': (0 * t, t), 'y=0,x>0': (t, 0 * t)}
    for kind in ('cmax', 'cmax0'):
        for p in (2, 3):
            for n, beta in ((4, 1.0), (4, 2.0), (8, 3.0)):
                d = make_disc(kind, p, n, beta)
                nb = d.nb
                ixV, iyV = np.divmod(d.V, nb)
                # (a) Psi_h functions vanish on dOmega (rotated basis)
                cP = np.zeros(nb * nb)
                cP[d.V[d.iP]] = rng.standard_normal(d.nP)
                C = cP.reshape(nb, nb)
                tr = {}
                for k, (X, Y) in pieces.items():
                    Bx, _ = space_eval(d, X)
                    By, _ = space_eval(d, Y)
                    tr[k] = float(np.abs(np.einsum('ij,jk,ik->i', Bx, C, By)).max())
                # (b) dim Psi_h = nV - rank(trace map) computed in the RAW B-spline basis (no rotation)
                rows = []
                T = d.S.T
                for X, Y in pieces.values():
                    Bx = BSpline.design_matrix(np.clip(X, -1, 1 - 1e-15), T, p).toarray()
                    By = BSpline.design_matrix(np.clip(Y, -1, 1 - 1e-15), T, p).toarray()
                    rows.append(Bx[:, ixV] * By[:, iyV])
                Tr = np.vstack(rows)
                sv = np.linalg.svd(Tr, compute_uv=False)
                rank = int((sv > 1e-10 * sv[0]).sum())
                # (c) a function of V_h that is nonzero on the notch: max trace of the boundary functions
                # (d) smoothness: jumps of derivatives 0..p-1 of random S-functions at x = 0
                cS = rng.standard_normal(nb)
                jumps = []
                spl = BSpline(T, cS, p)
                for k in range(p):
                    # left/right limits of D^k at 0 from the polynomial pieces on the two cells at 0
                    # (relative to max|D^k| on those cells); None if scipy refuses (repeated knot)
                    try:
                        dk = spl.derivative(k) if k else spl
                    except ValueError:
                        jumps.append(None)
                        continue
                    hL, hR = -d.S.b[n - 1], d.S.b[n + 1]
                    xl = np.linspace(-hL, 0, 7)[:-1]
                    xr = np.linspace(0, hR, 7)[1:]
                    pl = np.polyfit(xl, dk(xl), p - k)
                    pr = np.polyfit(xr, dk(xr), p - k)
                    scale = max(np.abs(dk(xl)).max(), np.abs(dk(xr)).max())
                    jumps.append(float(abs(np.polyval(pl, 0) - np.polyval(pr, 0)) / scale))
                c = dict(kind=kind, p=p, n=n, beta=beta, nb=nb, nV=d.nV, nP=d.nP, nB=d.nB, trace_rank=rank,
                         dimPsi_from_trace=d.nV - rank, dim_ok=bool(d.nV - rank == d.nP), trace_max=tr,
                         sv_gap=float(sv[rank] / sv[rank - 1]) if rank < len(sv) else 0.0,
                         deriv_jumps_at_0=jumps, mult_at_0=int((T == 0).sum()))
                rep['cases'].append(c)
                print(f"{kind:5s} p={p} n={n} beta={beta}: nb={nb} nV={d.nV} nP={d.nP} nB={d.nB} "
                      f"nV-rank(trace)={d.nV - rank} ({'OK' if c['dim_ok'] else 'MISMATCH'}, sv gap {c['sv_gap']:.1e}) "
                      f"max|Psi_h trace|={max(tr.values()):.1e} knot mult at 0={c['mult_at_0']} "
                      f"rel. jumps of D^k at 0 (k<p)={[('%.0e' % j) if j is not None else 'n/a' for j in jumps]}", flush=True)
    cr.dump(os.path.join(RES, 'verify.json'), rep)


def part_main(args):
    out = os.path.join(RES, args.out)
    res = json.load(open(out)) if (args.resume and os.path.exists(out)) else dict(meta=meta(), series=[])
    ns = [x for x in (4, 8, 16, 32, 64, 128, 256) if args.nmin <= x <= args.nmax]
    for kind in args.kinds.split(','):
        for p in [int(x) for x in args.ps.split(',')]:
            for beta in [float(x) for x in args.betas.split(',')]:
                key = (kind, p, beta)
                old = [s for s in res['series'] if (s['kind'], s['p'], s['beta']) == key]
                rows = old[0]['rows'] if old else []
                have = {r['n'] for r in rows}
                for n in ns:
                    if n in have:
                        continue
                    o = run_case(kind, p, n, beta, mode=args.mode and kind == 'cmax0', saddle=n <= args.saddle_nmax)
                    rows.append(o)
                    rows.sort(key=lambda r: r['n'])
                    add_rates(rows)
                    print(fmt(o) + (f"  rate={o['rate_err']:.3f} best_rate={o['rate_best']:.3f}" if 'rate_err' in o
                                    else ''), flush=True)
                    ser = dict(kind=kind, p=p, beta=beta, predicted_best_rate=min(beta * cr.SIGMA, p + 1), rows=rows)
                    res['series'] = [s for s in res['series'] if (s['kind'], s['p'], s['beta']) != key] + [ser]
                    cr.dump(out, res)


def part_crosscheck(args):
    """cmax0: assembled solver vs mode solver on the same discretization; both kinds: assembled vs saddle-point LU"""
    out = os.path.join(RES, 'crosscheck.json')
    rows = []
    for p in (2, 3):
        for beta in (1.0, 2.0, 3.0):
            for n in (8, 32):
                o = run_case('cmax0', p, n, beta, mode=True, saddle=True)
                rows.append(o)
                print(fmt(o), flush=True)
                cr.dump(out, dict(meta=meta(), rows=rows))
    for p in (2, 3):
        for beta in (1.0, 2.0, 3.0):
            for n in (8, 32):
                o = run_case('cmax', p, n, beta, saddle=True)
                rows.append(o)
                print(fmt(o), flush=True)
                cr.dump(out, dict(meta=meta(), rows=rows))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['verify', 'main', 'crosscheck'])
    ap.add_argument('--kinds', default='cmax,cmax0')
    ap.add_argument('--ps', default='2,3')
    ap.add_argument('--betas', default='1,2,3')
    ap.add_argument('--nmin', type=int, default=4)
    ap.add_argument('--nmax', type=int, default=128)
    ap.add_argument('--saddle_nmax', type=int, default=0)
    ap.add_argument('--mode', action='store_true', help='also run the mode solver for cmax0 rows')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--out', default='main.json')
    a = ap.parse_args()
    print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), 'sigma =', cr.SIGMA, flush=True)
    dict(verify=part_verify, main=part_main, crosscheck=part_crosscheck)[a.part](a)
