"""Thin wrapper around the paper's mode solver (../main_numerics/cr_lshape_numerics.py and mode_solver.py, imported
unchanged).  Runs in its own process (called by run_case.py) and stores the omega_h coefficient vectors in the raw
B-spline basis (index set V of the paper's code) in an .npz file.

  * their load (their quadrature, Disc2D.grid_pass) -> omega_h, omega_f (captured), error and best approximation
    with their quadrature (exactly what run_case() of the paper's script computes);
  * optionally the load of the reference code (--myload, an nb x nb .npy) -> omega_h, omega_f;
  * optionally the assembled saddle-point LU solve of the paper's script (--saddle);
  * optionally the perturbation study with the solver's own hook ms.solve(Fraw, delta, seed) (--pert);
  * optionally group-wise perturbations (--groups): only the load, only the mass matrix, only the A_Gamma block,
    only the quadrant eigenvalue sums DQ, only the boundary couplings (AGB, QB), only the atom coefficients.
omega_f is captured by wrapping ModeSolver.raw_from_modes: its first call inside solve() returns the raw
coefficients of omega_f (mode_solver.py, line 471).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as ssp

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.abspath(os.path.join(HERE, '..', 'main_numerics'))
sys.path.insert(0, SCRIPTS)
import cr_lshape_numerics as crn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind')
    ap.add_argument('--p', type=int)
    ap.add_argument('--n', type=int)
    ap.add_argument('--beta', type=float)
    ap.add_argument('--out')
    ap.add_argument('--myload', default='')
    ap.add_argument('--saddle', action='store_true')
    ap.add_argument('--pert', type=int, default=0, help='number of seeds per delta (deltas 1e-15, 1e-13)')
    ap.add_argument('--groups', type=int, default=0, help='seeds per group perturbation (delta 1e-15)')
    a = ap.parse_args()
    t0 = time.time()
    res = {}
    d = crn.Disc2D(a.kind, a.p, a.n, a.beta)
    Fl, Ol, OM = d.grid_pass()
    h1 = crn.Half1D(a.kind, a.p, a.n, a.beta)
    ms = crn.ModeSolver(d, h1)
    ms.setup()
    cap = {'on': False, 'C': None}
    orig = ms.raw_from_modes

    def rfm(qc, gam):
        C = orig(qc, gam)
        if cap['on']:
            cap['C'] = C.copy()
            cap['on'] = False
        return C
    ms.raw_from_modes = rfm

    def solve(F, **kw):
        cap['on'] = True
        wh = ms.solve(F, **kw)
        wf = cap['C'].ravel()[d.V]
        ms.release()
        return wh, wf

    out = dict(V=d.V, Fl_their=Fl)
    wh, wf = solve(d.Fraw)
    out['wh_their'], out['wf_their'] = wh, wf
    res['diag_their'] = {k: v for k, v in ms.diag.items()}
    res['half1d'] = dict(m=h1.m, dps=h1.dps, check_orth=h1.check_orth, check_eig=h1.check_eig, check_harm=h1.check_harm)
    err, err_d, nrm, _ = d.errors(wh, OM)
    cb = d.mass_solve(Ol)
    best = d.errors(cb, OM)[0]
    res.update(err_their_code=err, best_their_code=best, norm_omega_their_code=nrm, nV=d.nV, nB=d.nB,
               aspect_max=float((d.S.b[-1] - d.S.b[-2]) / d.S.b[d.n + 1]), h_min=float(d.S.b[d.n + 1]))
    print(f"mode(their load): err={err:.10e} best={best:.10e} diag={res['diag_their']}", flush=True)
    if a.myload:
        Fm = np.load(a.myload)
        wh2, wf2 = solve(Fm)
        out['wh_my'], out['wf_my'] = wh2, wf2
        res['diag_my'] = {k: v for k, v in ms.diag.items()}
        print(f"mode(ref load): err(their quad)={d.errors(wh2, OM)[0]:.10e}", flush=True)
    if a.saddle:
        ws, _, rs = d.solve_saddle(Fl)
        out['w_saddle'] = ws
        res['saddle_res'] = rs
        res['saddle_err_their_code'] = d.errors(ws, OM)[0]
        print(f"saddle LU: err={res['saddle_err_their_code']:.6e} res={rs:.1e}", flush=True)
    if a.pert:
        deltas = [1e-15, 1e-13]
        W, WF, meta = [], [], []
        for delta in deltas:
            for s in range(a.pert):
                wp, wfp = solve(d.Fraw, delta=delta, seed=1000 + s)
                W.append(wp)
                WF.append(wfp)
                meta.append(dict(delta=delta, seed=1000 + s, cond_G=ms.diag['cond_G_scaled']))
        out['pert_w'], out['pert_wf'] = np.array(W), np.array(WF)
        res['pert_meta'] = meta
        print(f"perturbation runs done ({len(W)})", flush=True)
    if a.groups:
        delta = 1e-15
        save = dict(AGd=ms.AGd, choAG=ms.choAG, DQ=ms.DQ, AGB=ms.AGB, QB=ms.QB, Phip=ms.Phip, Phim=ms.Phim,
                    XE=ms.XE, MVV=d.MVV)
        GW, gmeta = [], []
        for g in ('load', 'mass', 'gamma', 'DQ', 'couplings', 'atoms'):
            for s in range(a.groups):
                rng = np.random.default_rng(5000 + s)
                pert = lambda x: x * (1 + delta * rng.uniform(-1, 1, np.shape(x)))
                F = d.Fraw
                if g == 'load':
                    F = pert(d.Fraw)
                elif g == 'mass':
                    U = ssp.triu(save['MVV'], format='coo')
                    U.data = pert(U.data)
                    d.MVV = (U + ssp.triu(U, 1, format='coo').T).tocsr()
                elif g == 'gamma':
                    U = np.triu(pert(save['AGd']))
                    ms.AGd = U + np.triu(U, 1).T
                    dg = 1 / np.sqrt(np.diag(ms.AGd))
                    ms.choAG = sla.cho_factor(dg[:, None] * ms.AGd * dg[None, :])
                elif g == 'DQ':
                    ms.DQ = pert(save['DQ'])
                elif g == 'couplings':
                    ms.AGB = pert(save['AGB'])
                    ms.QB = [[(q, r, c, pert(b)) for q, r, c, b in lst] for lst in save['QB']]
                elif g == 'atoms':
                    ms.Phip, ms.Phim, ms.XE = pert(save['Phip']), pert(save['Phim']), pert(save['XE'])
                wp, _ = solve(F)
                GW.append(wp)
                gmeta.append(dict(group=g, seed=5000 + s, cond_G=ms.diag['cond_G_scaled']))
                for k in ('AGd', 'choAG', 'DQ', 'AGB', 'QB', 'Phip', 'Phim', 'XE'):
                    setattr(ms, k, save[k])
                d.MVV = save['MVV']
        out['group_w'] = np.array(GW)
        res['group_meta'] = gmeta
        print(f"group perturbation runs done ({len(GW)})", flush=True)
    res['sec'] = time.time() - t0
    import resource
    res['maxrss_MB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    np.savez(a.out, **out)
    with open(a.out.replace('.npz', '.json'), 'w') as fh:
        json.dump(res, fh, indent=1, default=float)
    print(f"mode wrapper done in {res['sec']:.0f}s, maxrss {res['maxrss_MB']:.0f} MB", flush=True)


if __name__ == '__main__':
    main()
