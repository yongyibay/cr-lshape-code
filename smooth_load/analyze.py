#!/usr/bin/env python
"""Differences between the discrete vorticities of one series on nested meshes, computed exactly on the finest mesh.
Written and run by an AI agent (Claude, 2026-12-07); not verified by the authors.

For a series with levels n_1 < ... < n_K = N (each level the double of the previous one) and the meshes nested
(t_j^(n) = t_{2j}^(2n) exactly, see sl_common.half_breakpoints), every omega_h^n is a piecewise polynomial of degree p
in each variable on every cell of the finest mesh.  The L2(Omega) norm of omega_h^n - omega_h^m is therefore computed
exactly (up to rounding) by the tensor Gauss rule with p+2 points per fine cell, restricted to the three quadrants of
Omega (the raw tensor functions do not vanish in the missing quadrant, which is excluded by the weights).
Regions (unions of fine cells, by cell centre, the same for all levels of a series):
    origin box  |x|, |y| < 1/4;   convex boxes  max-distance < 1/4 to one of the five convex corners;  rest;
    the convex boxes split into convex_outer3 ((-1,-1), (1,-1), (-1,1)) and convex_notch2 ((1,0), (0,1)).
Outputs: results/analysis_<series>.json and results/tables.md (all series).
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.interpolate import BSpline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sl_common as S  # noqa: E402

RES = os.path.join(S.HERE, 'results')
CONVEX_CORNERS = ((-1, -1), (1, -1), (1, 0), (0, 1), (-1, 1))


def grid(N, beta, bc, p):
    b = S.breakpoints2(N, (beta, bc))
    g, w = np.polynomial.legendre.leggauss(p + 2)
    a, c = b[:-1], b[1:]
    X = (a[:, None] + 0.5 * (c - a)[:, None] * (g + 1)).ravel()
    W = (0.5 * (c - a)[:, None] * w).ravel()
    XC = np.repeat(0.5 * (a + c), p + 2)
    return X, W, XC


def values(sol, X):
    z = np.load(sol)
    B = BSpline.design_matrix(X, z['T'], int(z['p'])).toarray()
    return B @ z['C'] @ B.T


def analyze(path):
    ser = json.load(open(path))
    name, p, beta, bc = ser['series'], ser['p'], ser['beta'], ser['beta_c']
    rows = {r['n']: r for r in ser['rows']}
    ns = sorted(rows)
    sols = {n: os.path.join(RES, 'sol', f'{name}_n{n}.npz') for n in ns}
    ns = [n for n in ns if os.path.exists(sols[n])]
    N = ns[-1]
    X, W, XC = grid(N, beta, bc, p)
    inO = ~((X[:, None] > 0) & (X[None, :] > 0))
    W2 = W[:, None] * W[None, :] * inO
    box0 = (np.abs(XC) < 0.25)[:, None] & (np.abs(XC) < 0.25)[None, :]
    boxc = np.zeros_like(box0)
    for (a, b) in CONVEX_CORNERS:
        boxc |= (np.abs(XC - a) < 0.25)[:, None] & (np.abs(XC - b) < 0.25)[None, :]
    boxo = np.zeros_like(box0)                      # the three corners on the outer square only
    for (a, b) in CONVEX_CORNERS[:1] + CONVEX_CORNERS[1:2] + CONVEX_CORNERS[4:]:
        boxo |= (np.abs(XC - a) < 0.25)[:, None] & (np.abs(XC - b) < 0.25)[None, :]
    regs = dict(all=W2, origin=W2 * box0, convex=W2 * boxc, rest=W2 * ~(box0 | boxc), convex_outer3=W2 * boxo,
                convex_notch2=W2 * (boxc & ~boxo))
    nrm = lambda E: {k: float(np.sqrt(np.sum(E * E * w))) for k, w in regs.items()}
    VN = values(sols[N], X)
    out = dict(series=name, kind=ser['kind'], p=p, beta=beta, beta_c=bc, predicted_rate=ser['predicted_rate'],
               N=N, levels=ns, nq1d=len(X), norm_check=[], cons=[], ref=[])
    prev = None
    for n in ns:
        Vn = VN if n == N else values(sols[n], X)
        nn = float(np.sqrt(np.sum(Vn * Vn * W2)))
        asym = float(np.sqrt(np.sum((Vn - Vn.T) ** 2 * W2)))      # || omega_h(x,y) - omega_h(y,x) ||, exact
        out['norm_check'].append(dict(n=n, norm_grid=nn, norm_mass=rows[n]['norm_omega_h'],
                                      rel_dev=abs(nn - rows[n]['norm_omega_h']) / rows[n]['norm_omega_h'],
                                      asym_abs=asym, asym_rel=asym / nn))
        unc = rows[n].get('pert_abs_diff', float('nan'))
        if prev is not None:
            m, Vm = prev
            d = nrm(Vm - Vn)
            uncm = rows[m].get('pert_abs_diff', float('nan'))
            out['cons'].append(dict(n=m, n2=n, diff=d, unc=uncm + unc, unc_over_diff=(uncm + unc) / d['all']))
        if n != N:
            d = nrm(Vn - VN)
            out['ref'].append(dict(n=n, diff=d, unc=unc + rows[N].get('pert_abs_diff', float('nan')),
                                   unc_over_diff=(unc + rows[N].get('pert_abs_diff', float('nan'))) / d['all']))
        prev = (n, Vn)
    # rates
    for lst in (out['cons'], out['ref']):
        for a, c in zip(lst[:-1], lst[1:]):
            c['rate'] = {k: float(np.log(a['diff'][k] / c['diff'][k]) / np.log(c['n'] / a['n']))
                         for k in a['diff']}
    # estimate of ||omega - omega_h^N|| from the last consecutive difference d = ||w_{N/2} - w_N||, assuming
    # ||w_n - w_2n|| ~ C n^-r (geometric tail): ||omega - w_N|| <~ d q / (1 - q), q = 2^-r
    est = {}
    if len(out['cons']) >= 1:
        dl = out['cons'][-1]['diff']['all']
        rl = out['cons'][-1].get('rate', {}).get('all')
        for lab, r in (('observed_last', rl), ('predicted', ser['predicted_rate'])):
            if r is not None and r > 0:
                q = 2.0 ** (-r)
                est[lab] = dict(rate=r, est_err_ref=dl * q / (1 - q))
    out['ref_error_estimate'] = est
    # reliability of the differences to the reference: est_err_ref / ||w_n - w_N||
    # (the larger, i.e. more conservative, of the two estimates)
    e_use = max((v['est_err_ref'] for v in est.values()), default=None)
    out['ref_error_estimate_used'] = e_use
    for r in out['ref']:
        if e_use:
            r['ref_contamination'] = e_use / r['diff']['all']
    # diagnostics summary
    out['diag'] = [dict(n=n, nV=rows[n]['nV'], aspect=rows[n]['aspect_max'], pert_rel=rows[n].get('pert_rel_diff'),
                        cond_G=rows[n]['diag']['cond_G_scaled'], dps=rows[n]['diag']['half1d']['dps'],
                        leak=rows[n]['diag']['leak_outside_V'], orth=rows[n]['diag']['orth_PH_omegah_rel'],
                        asm_rel=rows[n].get('assembled_rel_diff'), sec=rows[n]['sec'], rss=rows[n]['maxrss_MB'])
                   for n in ns]
    with open(os.path.join(RES, f'analysis_{name}.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    return out


def fmt_table(o):
    L = [f"### {o['series']}: beta = {o['beta']:.4f}, beta_c = {o['beta_c']:g}, predicted rate "
         f"min(sigma beta, kappa beta_c, p+1) = {o['predicted_rate']:.3f}; finest level N = {o['N']}", '',
         '| n | d_n = ‖ω_n − ω_2n‖ | rate | origin box | convex boxes | rest | conv. share | unc/d | '
         '‖ω_n − ω_N‖ | rate | est. ‖ω − ω_N‖ / ‖ω_n − ω_N‖ |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    ref = {r['n']: r for r in o['ref']}
    for c in o['cons']:
        r = ref.get(c['n'])
        rt = c.get('rate', {})
        L.append(f"| {c['n']} | {c['diff']['all']:.3e} | {rt.get('all', float('nan')):.2f} | "
                 f"{c['diff']['origin']:.2e} ({rt.get('origin', float('nan')):.2f}) | "
                 f"{c['diff']['convex']:.2e} ({rt.get('convex', float('nan')):.2f}) | "
                 f"{c['diff']['rest']:.2e} ({rt.get('rest', float('nan')):.2f}) | "
                 f"{(c['diff']['convex'] / c['diff']['all']) ** 2:.2f} | {c['unc_over_diff']:.0e} | "
                 + (f"{r['diff']['all']:.3e} | {r.get('rate', {}).get('all', float('nan')):.2f} | "
                    f"{r.get('ref_contamination', float('nan')):.2f} |" if r else ' | | |'))
    est = o['ref_error_estimate']
    L.append('')
    L.append('Estimated ‖ω − ω_N‖: ' + '; '.join(f"{k} (r = {v['rate']:.2f}): {v['est_err_ref']:.2e}"
                                                for k, v in est.items()))
    L.append('Max rel. deviation of grid norm vs mass-matrix norm: '
             f"{max(x['rel_dev'] for x in o['norm_check']):.1e}; max L2 asymmetry ‖ω_h − ω_h∘swap‖/‖ω_h‖: "
             f"{max(x['asym_rel'] for x in o['norm_check']):.1e}; max pert_rel: "
             f"{max(x['pert_rel'] or 0 for x in o['diag']):.1e}; max cond_G: {max(x['cond_G'] for x in o['diag']):.1e}; "
             f"max aspect: {max(x['aspect'] for x in o['diag']):.1e}")
    return '\n'.join(L)


if __name__ == '__main__':
    pats = sys.argv[1:] or ['*']
    files = sorted({f for pt in pats for f in glob.glob(os.path.join(RES, pt + '.json'))
                    if os.path.basename(f).startswith(('c0_', 'cmax0_'))})
    tabs = []
    for f in files:
        o = analyze(f)
        if len(o['levels']) >= 2:
            tabs.append(fmt_table(o))
            print(tabs[-1], '\n', flush=True)
    if len(sys.argv) == 1:
        with open(os.path.join(RES, 'tables.md'), 'w') as fh:
            fh.write('# Smooth-load test f = 1: differences between nested levels (generated by analyze.py)\n\n'
                     'AI-generated (Claude, 2026-12-07); not verified by the authors.\n\n'
                     'conv. share = (‖·‖ on the convex boxes / ‖·‖ on Omega)^2 of d_n; unc/d = summed perturbation-test '
                     'uncertainties of the two levels over d_n; rates in parentheses are the local rates.\n\n'
                     + '\n\n'.join(tabs) + '\n')
