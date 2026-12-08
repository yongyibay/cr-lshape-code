"""Stream-function errors of the Ciarlet-Raviart method (rework of 2026-12-07, referee comments M4/M5).

AI-written (Claude, 2026-12-07); not verified by the authors.

Uses the local copies cr_lshape_numerics.py, mode_solver.py, bound_lib.py (copied from scripts/ and
code/bound_check/; changed only to allow locally graded meshes and local import paths).

What is computed for C^0 Q_p (any mesh accepted by mode_solver.half_bp), test solution psi = S_1 b:
  omega_h            : mode solver, omega_h = omega_f - P_H omega_f (eq:omega-f)
  psi_h              : by (eq:CR1) with tau in Psi_h, psi_h in Psi_h solves a(psi_h, phi) = (omega_h, phi) for all phi in
                       Psi_h (discrete Dirichlet problem with load omega_h; (eq:CR1) with tau in H_h then holds since
                       P_H omega_h = 0 and a(tau, psi_h) = 0, and V_h = H_h + Psi_h).  Solved in the mode basis.
  zeta_h = J psi~ - psi_h in Psi_h : by Thm defect(c) and (eq:green-psi), a(zeta_h, phi) = (D + omega - omega_h, phi)
                       for phi in Psi_h; so zeta_h is the discrete Dirichlet solution with load D + omega - omega_h.
  Energies are evaluated as dual norms of loads in the mode basis (no differentiation of computed coefficient
  vectors, no cancellation on thin cells):
     e(F1, F2) = sum_Q sum_kl L1_kl L2_kl / (mu_k + mu_l) + FG1 . A_Gamma^{-1} FG2 ,  L = Phi_x^T F Phi_y ,
  which is a(u1, u2) for the Dirichlet solutions u1, u2 with loads F1, F2.
     ||grad zeta_h||^2           = e(lD + le, lD + le),   lD = (D, .), le = (omega - omega_h, .)
     ||grad(psi - psi_h)||^2     = E_J - e(lD, lD) + e(le, le)     (route 1)
        with E_J = ||grad(psi - J psi~)||^2 by quadrature, d_x J psi~ = Q_x Pi_y psi~_x, d_y J psi~ = Pi_x Q_y psi~_y
        (proof of Thm defect(a): d_x Pi_y psi~ = Pi_y psi~_x; (Pi g)' = Q g'), and a(psi - J psi~, zeta) = -(D, zeta).
        Derivation: psi - psi_h = (psi - psi_D) + (psi_D - psi_h), psi_D the Ritz projection (a-orthogonal split);
        ||grad(psi - psi_D)||^2 = ||grad(psi - J psi~)||^2 - ||grad(J psi~ - psi_D)||^2 and J psi~ - psi_D solves the
        Dirichlet problem with load lD; psi_D - psi_h solves it with load le.
     ||grad(psi - psi_h)||^2     = ||grad psi||^2 - e(lO, lO) + e(le, le)   (route 2, lO = (omega, .); cancellation,
        accurate only while the error is >> 1e-8 ||grad psi||; used as a check of route 1)
  L^2 norms from coefficient vectors on the quadrature grid: ||psi - psi_h||, ||psi - J psi~||, and
  ||zeta_h|| two ways (Dirichlet route vs J psi~ - psi_h evaluated directly) as a check of the D-load.
  Reliability: the perturbation test of cr_lshape_numerics (all double data relatively perturbed by 1e-15), applied to
  the whole chain (omega_h, the Dirichlet solves, the loads of omega and D); relative changes of each quantity stored.
"""
import gc
import os
import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.interpolate import BSpline

import bound_lib as bl
import cr_lshape_numerics as crn
from mode_solver import QUADS, Half1D, ModeSolver, beta_str


def maxrss_mb():
    return bl.maxrss_mb()


class Q1D:
    """cellwise L^2 projection onto S' (degree p-1 B-splines on the knot vector of S), values at the rule points"""

    def __init__(self, Pi):
        self.N, self.W, self.dM, self.choM = Pi.N, Pi.W, Pi.dM, Pi.choM

    def apply(self, G):
        r = self.N.T @ (self.W[:, None] * G)
        a = self.dM[:, None] * sla.cho_solve(self.choM, self.dM[:, None] * r)
        return self.N @ a


# ------------------------------------------------------------------ Dirichlet problems in the mode basis
def dir_modal(ms, Fraw):
    """modal loads of the raw load matrix Fraw ((g, B_i B_j)_Omega, nb x nb) with the solver's current atoms"""
    Ls = []
    for sx, sy in QUADS:
        Px = ms._Phip if sx == 1 else ms._Phim
        Py = ms._Phip if sy == 1 else ms._Phim
        Ls.append(Px.T @ Fraw @ Py)
    FG = np.concatenate([np.einsum('il,ij,jl->l', ms._XE, Fraw, ms._Phim),
                         np.einsum('il,ij,jl->l', ms._Phim, Fraw, ms._XE)])
    return Ls, FG, ms.solveAG(FG)


def energy(m1, m2, DQ):
    return float(sum(np.sum(a * b / DQ) for a, b in zip(m1[0], m2[0])) + m1[1] @ m2[2])


def coefs(ms, md, DQ):
    m = ms.m
    allm = np.arange(m)
    qc = [((sx, sy), allm, allm, L / DQ) for (sx, sy), L in zip(QUADS, md[0])]
    return ms.raw_from_modes(qc, md[2])


def stream_quantities(ms, d, wh, Olraw, Dlraw, DQ):
    """psi_h and zeta_h coefficients (raw nb x nb) and the energies; ms must hold the atoms of the last solve"""
    nb = d.nb
    Mw = np.zeros(nb * nb)
    Mw[d.V] = ms._MVV @ wh
    Mw = Mw.reshape(nb, nb)
    mW = dir_modal(ms, Mw)
    mO = dir_modal(ms, Olraw)
    mD = dir_modal(ms, Dlraw)
    me = dir_modal(ms, Olraw - Mw)
    q = dict(e_DD=energy(mD, mD, DQ), e_ee=energy(me, me, DQ), e_De=energy(mD, me, DQ), e_OO=energy(mO, mO, DQ),
             e_WW=energy(mW, mW, DQ))
    q['grad_zeta2'] = q['e_DD'] + 2 * q['e_De'] + q['e_ee']
    Cpsi = coefs(ms, mW, DQ)
    mz = (tuple(a + b for a, b in zip(mD[0], me[0])), mD[1] + me[1], mD[2] + me[2])
    Czeta = coefs(ms, mz, DQ)
    return q, Cpsi, Czeta


# ------------------------------------------------------------------ main evaluation
def evaluate(kind, p, n, beta, q=10, levels=40, hq=1 / 8, tail='mf', chunk_pts=4e5, pert=True, delta=1e-15,
             verbose=True, h1_dps=None):
    assert kind == 'c0'
    t0 = time.time()
    tm = {}
    d = crn.Disc2D(kind, p, n, beta, 10, 2, 1.0)                 # cheap default rule; replaced below
    S = d.S
    X, W = bl.quad1d_mf(S.b, q, levels, hq, tail)
    S.X, S.W = X, W
    S.Bq, S.dBq = crn.bs_eval(S.T, p, X)
    B = sp.csr_matrix(S.Bq)
    BT = B.T.toarray()
    nq, nb, b = len(X), d.nb, S.b
    nbk = len(b)
    Pi = bl.make_pi(S, X, W)
    Qo = Q1D(Pi)
    hcell = np.diff(b)
    o = dict(kind=kind, p=p, n=n, beta=beta if not isinstance(beta, tuple) else list(beta), beta_str=beta_str(beta),
             q=q, levels=levels, hq=hq, tail=tail, nV=d.nV, nP=d.nP, nB=d.nB, nq1d=nq, h_min=float(hcell.min()),
             h_max=float(hcell.max()), aspect_max=float(hcell.max() / hcell.min()))
    cS = np.random.default_rng(5).standard_normal(nb)
    Bb = BSpline.design_matrix(np.clip(b, -1, 1), S.T, p).toarray()
    sv = S.Bq @ cS
    o['pi_repro_S'] = float(np.abs(Pi.apply(sv[:, None], (Bb @ cS)[:, None])[:, 0] - sv).max() / np.abs(sv).max())
    o['q_repro_Sprime'] = float(np.abs(Qo.apply((S.dBq @ cS)[:, None])[:, 0] - S.dBq @ cS).max()
                                / np.abs(S.dBq @ cS).max())
    inO = lambda XX, YY: ~((XX > 0) & (YY > 0))
    os.makedirs(bl.SCRATCH, exist_ok=True)
    tag = f"st_{p}_{n}_{os.getpid()}_{int(time.time())}"
    # scratch arrays on disk; every access opens and closes the memory map, so that only the pages of the current
    # chunk are resident (keeps the RSS of the n = 256 runs below 3 GB)
    mm = {}
    for k in ('D1', 'A0', 'A1', 'A2'):
        mm[k] = os.path.join(bl.SCRATCH, f'{k}_{tag}.npy')
        np.lib.format.open_memmap(mm[k], mode='w+', dtype=np.float64, shape=(nq, nq)).flush()

    def put_rows(k, sl, val):
        a = np.load(mm[k], mmap_mode='r+')
        a[sl] = val
        a.flush()
        del a

    def put_cols(k, sl, val):
        a = np.load(mm[k], mmap_mode='r+')
        a[:, sl] = val
        a.flush()
        del a

    def get_cols(k, sl):
        a = np.load(mm[k], mmap_mode='r')
        v = np.array(a[:, sl])
        del a
        return v

    def get_rows(k, sl):
        a = np.load(mm[k], mmap_mode='r')
        v = np.array(a[sl])
        del a
        return v
    Fl = np.zeros((nb, nb))
    Ol = np.zeros((nb, nb))
    Dl = np.zeros((nb, nb))
    acc = dict(norm_omega2=0.0, norm_psi2=0.0, grad_psi2=0.0, norm_D2=0.0, norm_D2_K4=0.0, EJ=0.0, psiJ2=0.0)
    rows = max(1, int(chunk_pts // nq))
    # ---- pass A: rows = x indices, operators in y act along axis 1
    ta = time.time()
    for i0 in range(0, nq, rows):
        sl = slice(i0, min(i0 + rows, nq))
        xs = X[sl]
        XX = np.repeat(xs[:, None], nq, 1)
        YY = np.repeat(X[None, :], len(xs), 0)
        fl = crn.fields(XX, YY, ('omega', 'f', 'pxx', 'px', 'py', 'psi'))
        XB = np.repeat(xs[:, None], nbk, 1)
        YB = np.repeat(b[None, :], len(xs), 0)
        fb = crn.fields(XB, YB, ('pxx', 'px', 'psi'))
        put_rows('D1', sl, fl['pxx'] - Pi.apply(fl['pxx'].T, fb['pxx'].T).T)
        put_rows('A0', sl, Pi.apply(fl['psi'].T, fb['psi'].T).T)
        put_rows('A1', sl, Pi.apply(fl['px'].T, fb['px'].T).T)
        put_rows('A2', sl, Qo.apply(fl['py'].T).T)
        Wt = W[sl, None] * W[None, :] * inO(XX, YY)
        Bs = B[sl]
        Fl += (Bs.T @ (fl['f'] * Wt)) @ B
        Ol += (Bs.T @ (fl['omega'] * Wt)) @ B
        acc['norm_omega2'] += float(np.sum(fl['omega'] ** 2 * Wt))
        acc['norm_psi2'] += float(np.sum(fl['psi'] ** 2 * Wt))
        acc['grad_psi2'] += float(np.sum((fl['px'] ** 2 + fl['py'] ** 2) * Wt))
    # values at x = breakpoints (needed by Pi_x): Pi_y psi~ and Q_y psi~_y on the lines x = b_i
    XB = np.repeat(b[:, None], nq, 1)
    YB = np.repeat(X[None, :], nbk, 0)
    fbx = crn.fields(XB, YB, ('psi', 'py'))
    fbb = crn.fields(np.repeat(b[:, None], nbk, 1), np.repeat(b[None, :], nbk, 0), ('psi',))
    A0b = Pi.apply(fbx['psi'].T, fbb['psi'].T).T                     # (nbk, nq)
    A2b = Qo.apply(fbx['py'].T).T
    tm['passA'] = time.time() - ta
    # ---- pass B: columns = y indices, operators in x act along axis 0
    tb = time.time()
    for j0 in range(0, nq, rows):
        sl = slice(j0, min(j0 + rows, nq))
        ys = X[sl]
        XX = np.repeat(X[:, None], len(ys), 1)
        YY = np.repeat(ys[None, :], nq, 0)
        fl = crn.fields(XX, YY, ('pyy', 'px', 'py', 'psi'))
        pyyb = crn.fields(np.repeat(b[:, None], len(ys), 1), np.repeat(ys[None, :], nbk, 0), ('pyy',))['pyy']
        Dc = get_cols('D1', sl) + (fl['pyy'] - Pi.apply(fl['pyy'], pyyb))
        msk = inO(XX, YY)
        Wr = W[:, None] * W[None, sl]
        acc['norm_D2'] += float(np.sum(Dc ** 2 * Wr * msk))
        acc['norm_D2_K4'] += float(np.sum(Dc ** 2 * Wr * ~msk))
        Dl += (B.T @ (Dc * Wr * msk)) @ B[sl]
        J = Pi.apply(get_cols('A0', sl), A0b[:, sl])
        dJx = Qo.apply(get_cols('A1', sl))
        dJy = Pi.apply(get_cols('A2', sl), A2b[:, sl])
        Wt = Wr * msk
        acc['EJ'] += float(np.sum(((fl['px'] - dJx) ** 2 + (fl['py'] - dJy) ** 2) * Wt))
        acc['psiJ2'] += float(np.sum((fl['psi'] - J) ** 2 * Wt))
        o.setdefault('J_on_K4_max', 0.0)
        o['J_on_K4_max'] = max(o['J_on_K4_max'], float(np.abs(J * ~msk).max()))
        put_cols('A0', sl, J)                                        # keep J psi~ on the grid for pass C
    tm['passB'] = time.time() - tb
    for k in ('D1', 'A1', 'A2'):
        os.remove(mm[k])
    gc.collect()
    V = d.V
    Fv, Ov, Dv = Fl.ravel()[V], Ol.ravel()[V], Dl.ravel()[V]
    # ---- best approximation of omega in V_h
    cb = d.mass_solve(Ov)
    Cb = np.zeros(nb * nb)
    Cb[V] = cb
    Cb = Cb.reshape(nb, nb)
    # ---- mode solver
    ts = time.time()
    h1 = Half1D(kind, p, n, beta, dps=h1_dps, verbose=verbose)
    ms = ModeSolver(d, h1)
    ms.setup(verbose=verbose)
    wh = ms.solve(Fl, extra_loads=[Ov, Dv, Ov + Dv])
    nPHom, nPHD, nPHsum = ms.extra_PH_norms
    o['diag'] = dict(ms.diag, half1d=dict(m=h1.m, dps=h1.dps, check_orth=h1.check_orth, check_eig=h1.check_eig,
                                           check_harm=h1.check_harm, mu_min=float(h1.mu_d[0]),
                                           mu_max=float(h1.mu_d[-1]), t=h1.time))
    o.update(PH_omega=nPHom, PH_D=nPHD, identity_rel=nPHsum / nPHom)
    sq, Cpsi, Czeta = stream_quantities(ms, d, wh, Ol, Dl, ms.DQ)
    tm['solve'] = time.time() - ts
    Cw = np.zeros(nb * nb)
    Cw[V] = wh
    Cw = Cw.reshape(nb, nb)
    pq = None
    if pert:
        tp = time.time()
        rng = np.random.default_rng(23)
        plr = lambda v: v * (1 + delta * rng.uniform(-1, 1, v.shape))
        Olp, Dlp = plr(Ol), plr(Dl)
        ms.release()
        whp = ms.solve(Fl, delta=delta, seed=11)
        DQp = ms._pert(ms.DQ)
        pq, Cpsip, Czetap = stream_quantities(ms, d, whp, Olp, Dlp, DQp)
        Cwp = np.zeros(nb * nb)
        Cwp[V] = whp
        Cwp = Cwp.reshape(nb, nb)
        o['pert_cond_G'] = ms.diag['cond_G_scaled']
        tm['pert'] = time.time() - tp
    ms.release()
    del ms
    gc.collect()
    # ---- pass C: L^2 errors on the grid
    tc = time.time()
    e2 = dict(err=0.0, best=0.0, psi_err=0.0, J_minus_psih=0.0, zeta_dir=0.0, zeta_diff=0.0, dwh=0.0, dpsih=0.0,
              dzeta=0.0)
    CwB, CbB, CpB, CzB = Cw @ BT, Cb @ BT, Cpsi @ BT, Czeta @ BT
    if pert:
        dCwB, dCpB, dCzB = (Cwp - Cw) @ BT, (Cpsip - Cpsi) @ BT, (Czetap - Czeta) @ BT
    for i0 in range(0, nq, rows):
        sl = slice(i0, min(i0 + rows, nq))
        XX = np.repeat(X[sl, None], nq, 1)
        YY = np.repeat(X[None, :], XX.shape[0], 0)
        fl = crn.fields(XX, YY, ('omega', 'psi'))
        Wt = W[sl, None] * W[None, :] * inO(XX, YY)
        Bs = B[sl]
        ph = Bs @ CpB
        zd = Bs @ CzB
        Jc = get_rows('A0', sl)
        e2['err'] += float(np.sum((fl['omega'] - Bs @ CwB) ** 2 * Wt))
        e2['best'] += float(np.sum((fl['omega'] - Bs @ CbB) ** 2 * Wt))
        e2['psi_err'] += float(np.sum((fl['psi'] - ph) ** 2 * Wt))
        e2['J_minus_psih'] += float(np.sum((Jc - ph) ** 2 * Wt))
        e2['zeta_dir'] += float(np.sum(zd ** 2 * Wt))
        e2['zeta_diff'] += float(np.sum((zd - (Jc - ph)) ** 2 * Wt))
        if pert:
            e2['dwh'] += float(np.sum((Bs @ dCwB) ** 2 * Wt))
            e2['dpsih'] += float(np.sum((Bs @ dCpB) ** 2 * Wt))
            e2['dzeta'] += float(np.sum((Bs @ dCzB) ** 2 * Wt))
    tm['passC'] = time.time() - tc
    os.remove(mm['A0'])
    e = {k: float(np.sqrt(v)) for k, v in e2.items()}
    err = e['err']
    grad_err2_r1 = acc['EJ'] - sq['e_DD'] + sq['e_ee']
    grad_err2_r2 = acc['grad_psi2'] - sq['e_OO'] + sq['e_ee']
    o.update(err=err, best=e['best'], ratio=err / e['best'],
             norm_omega=np.sqrt(acc['norm_omega2']), norm_psi=np.sqrt(acc['norm_psi2']),
             grad_psi=np.sqrt(acc['grad_psi2']), norm_D=np.sqrt(acc['norm_D2']), norm_D_K4=np.sqrt(acc['norm_D2_K4']),
             grad_psi_minus_J=np.sqrt(acc['EJ']), psi_minus_J=np.sqrt(acc['psiJ2']),
             grad_zeta=np.sqrt(max(sq['grad_zeta2'], 0.0)),
             grad_err=np.sqrt(max(grad_err2_r1, 0.0)), grad_err_route2=np.sqrt(max(grad_err2_r2, 0.0)),
             grad_err2_r1=grad_err2_r1, grad_err2_r2=grad_err2_r2,
             grad_ritz_err=np.sqrt(max(acc['EJ'] - sq['e_DD'], 0.0)), grad_psiD_minus_psih=np.sqrt(sq['e_ee']),
             psi_err=e['psi_err'], zeta_L2_dirichlet=e['zeta_dir'], zeta_L2_direct=e['J_minus_psih'],
             zeta_L2_diff=e['zeta_diff'], energies=sq)
    # Corollary cor:stream bounds
    o['cor_grad_bound'] = np.sqrt(2) / np.pi * (o['norm_D'] + err)
    o['cor_grad_ratio'] = o['grad_zeta'] / o['cor_grad_bound']
    o['cor_L2_bound'] = o['psi_minus_J'] + 2 / np.pi ** 2 * (o['norm_D'] + err)
    o['cor_L2_ratio'] = o['psi_err'] / o['cor_L2_bound']
    if pert:
        gz_p = np.sqrt(max(pq['grad_zeta2'], 0.0))
        ge_p = np.sqrt(max(acc['EJ'] - pq['e_DD'] + pq['e_ee'], 0.0))
        o.update(pert_delta=delta, unc_err=e['dwh'] / err, unc_psi_err=e['dpsih'] / e['psi_err'],
                 unc_zeta_L2=e['dzeta'] / e['zeta_dir'],
                 unc_grad_zeta=abs(gz_p - o['grad_zeta']) / o['grad_zeta'],
                 unc_grad_err=abs(ge_p - o['grad_err']) / o['grad_err'])
        o['unc_max_stream'] = max(o['unc_psi_err'], o['unc_zeta_L2'], o['unc_grad_zeta'], o['unc_grad_err'])
    o['times'] = tm
    o['sec'] = time.time() - t0
    o['maxrss_MB'] = maxrss_mb()
    return o


def fmt(o):
    s = (f"{o['kind']} p={o['p']} beta={o['beta_str']} n={o['n']:4d} nV={o['nV']:7d} err={o['err']:.4e} "
         f"ratio={o['ratio']:.3f} |grad zeta|={o['grad_zeta']:.4e} |grad(psi-psih)|={o['grad_err']:.4e} "
         f"(route2 {o['grad_err_route2']:.4e}) |psi-psih|={o['psi_err']:.4e} |zeta|L2 dir/direct="
         f"{o['zeta_L2_dirichlet']:.4e}/{o['zeta_L2_direct']:.4e} diff={o['zeta_L2_diff']:.1e} "
         f"idres={o['identity_rel']:.1e} corG={o['cor_grad_ratio']:.3f} corL2={o['cor_L2_ratio']:.3f}")
    if 'unc_err' in o:
        s += f" unc: w={o['unc_err']:.1e} stream={o['unc_max_stream']:.1e}"
    s += f" asp={o['aspect_max']:.1e} {o['sec']:.0f}s rss={o['maxrss_MB']:.0f}MB"
    return s
