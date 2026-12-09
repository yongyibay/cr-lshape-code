#!/usr/bin/env python
"""Cutoff-singularity benchmark psi = chi(r) S_1 (see cutoff_fields.py) with the main solver of
../main_numerics/cr_lshape_numerics.py (C^0 Q_p, power-graded meshes, mode solver, 1e-15 perturbation test).

The module cr_lshape_numerics is imported unchanged; cutoff_fields.install replaces its module-level functions
fields and u_ext, which Disc2D.grid_pass (load, vorticity on the quadrature grid, hence errors and best
approximation) looks up at call time.  Nothing is written to ../main_numerics.

Parts
    verify    : boundary conditions, omega = -Delta psi and f = -Delta omega by finite differences, an independent
                mpmath check of omega and f = Delta^2 psi (numerical differentiation of chi S_1 in 50 digits),
                support checks (f = 0 for r < r1, psi = 0 for r > r2), check that run_case sees the new fields,
                a small run (p = 2, beta = 2, n = 4, 8) and a quadrature check -> results_verify.json
    main      : production series (kind 'c0', run_case with the options of part_main of the main study)
                -> results_cutoff.json (resume-safe, written after every run)
Run (from this directory)
    ./guard.sh logs/verify.log -- python run_cutoff.py verify
    ./guard.sh logs/main.log -- python run_cutoff.py main --resume
"""
import argparse
import json
import os
import sys
import time

import mpmath as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'main_numerics'))
sys.path.insert(0, HERE)
import cr_lshape_numerics as cr  # noqa: E402
import cutoff_fields as cf  # noqa: E402

ORIG_FIELDS, ORIG_UEXT = cf.install(cr)
fields, u_ext = cr.fields, cr.u_ext
SIGMA = cr.SIGMA


def meta():
    m = cr.meta()
    m.update(solution='psi = chi(r) S_1 (cutoff singularity)', r1=cf.R1, r2=cf.R2, t_cut=cf.T_CUT,
             chi='h((r2-r)/(r2-r1)), h(t) = exp(-1/t)/(exp(-1/t)+exp(-1/(1-t)))')
    return m


# ------------------------------------------------------------------------------------------------ verify
def _psi_mp(x, y):
    """psi = chi(r) S_1 in mpmath (direct closed form, independent of the sympy/numpy code)"""
    r = mp.sqrt(x * x + y * y)
    th = mp.atan2(y, x)
    if th < 0:
        th += 2 * mp.pi
    if th < mp.pi / 4:
        th += 2 * mp.pi
    ph = th - mp.pi / 2
    s = cr.SIGMA_MP
    c = cr.COEF_MP
    F = c[0] * mp.cos((s + 1) * ph) + c[1] * mp.sin((s + 1) * ph) + c[2] * mp.cos((s - 1) * ph) + c[3] * mp.sin((s - 1) * ph)
    t = (mp.mpf(cf.R2) - r) / (mp.mpf(cf.R2) - mp.mpf(cf.R1))
    if t <= 0:
        chi = mp.mpf(0)
    elif t >= 1:
        chi = mp.mpf(1)
    else:
        chi = mp.exp(-1 / t) / (mp.exp(-1 / t) + mp.exp(-1 / (1 - t)))
    return chi * r ** (s + 1) * F


def part_verify(args):
    out = os.path.join(HERE, 'results_verify.json')
    rep = dict(meta=meta())
    rng = np.random.default_rng(3)
    # check that the module-level replacement is in effect for cr's own functions
    rep['install'] = dict(cr_fields_is_cutoff=cr.fields is fields, cr_u_ext_is_cutoff=cr.u_ext is u_ext,
                          grid_pass_global_lookup='fields' in cr.Disc2D.grid_pass.__code__.co_names,
                          u_ext_global_lookup='fields' in ORIG_UEXT.__code__.co_names)
    print('install:', rep['install'], flush=True)
    # ---- (1) boundary conditions: six outer edges, both notch edges (also from the -0.0 side)
    N = 400
    t = np.concatenate([rng.uniform(0, 1, N - 6), [1e-12, 1e-6, 0.05, 0.1, 0.5, 0.9]])
    s2 = rng.uniform(-1, 1, N)
    pieces = {'x=-1': (-np.ones(N), s2), 'y=-1': (s2, -np.ones(N)), 'x=1,y<0': (np.ones(N), -t),
              'y=1,x<0': (-t, np.ones(N)), 'x=0,y>0 (notch)': (np.zeros(N), t), 'y=0,x>0 (notch)': (t, np.zeros(N)),
              'x=-0.0,y>0 (notch, Omega side)': (-0.0 * t, t), 'y=-0.0,x>0 (notch, Omega side)': (t, -0.0 * t)}
    bc = {}
    for k, (X, Y) in pieces.items():
        fl = fields(X, Y, ('psi', 'px', 'py'))
        bc[k] = {kk: float(np.abs(v).max()) for kk, v in fl.items()}
        print(f'  boundary {k:32s}: max|psi|={bc[k]["psi"]:.1e} max|psi_x|={bc[k]["px"]:.1e} '
              f'max|psi_y|={bc[k]["py"]:.1e}', flush=True)
    # the notch-edge values from the Omega side, computed by approaching the edge: x = -d, y in (0, 1)
    for d in (1e-4, 1e-8):
        fl = fields(-d + 0 * t, t, ('psi', 'px', 'py'))
        mx = {kk: float(np.abs(v).max()) for kk, v in fl.items()}
        bc[f'x=-{d:g} (near notch edge x=0)'] = mx
        print(f'  near notch edge x=-{d:g}: {mx}  (psi ~ d^2, grad psi ~ d expected)', flush=True)
    rep['boundary'] = bc
    # ---- (2) finite differences at interior points (half of them in the annulus r1 < r < r2)
    pts = []
    while len(pts) < 80:
        x, y = rng.uniform(-0.99, 0.99, 2)
        rr = np.hypot(x, y)
        if (x > -0.01 and y > -0.01) or rr < 0.02:
            continue
        if len(pts) < 50 and not (cf.R1 < rr < cf.R2):
            continue
        pts.append((x, y))
    pts = np.array(pts)
    X, Y = pts[:, 0], pts[:, 1]
    h = 1e-3
    g = lambda a, b, k: fields(a, b, (k,))[k]

    def lap(key):
        return (-60 * g(X, Y, key) + 16 * (g(X + h, Y, key) + g(X - h, Y, key) + g(X, Y + h, key) + g(X, Y - h, key))
                - (g(X + 2 * h, Y, key) + g(X - 2 * h, Y, key) + g(X, Y + 2 * h, key) + g(X, Y - 2 * h, key))) / (12 * h * h)

    d1 = lambda key, ex, ey: (g(X - 2 * h * ex, Y - 2 * h * ey, key) - 8 * g(X - h * ex, Y - h * ey, key)
                              + 8 * g(X + h * ex, Y + h * ey, key) - g(X + 2 * h * ex, Y + 2 * h * ey, key)) / (12 * h)
    fl = fields(X, Y, ('psi', 'px', 'py', 'pxx', 'pyy', 'omega', 'f'))
    rel = lambda a, b: float(np.abs(a - b).max() / np.abs(b).max())
    fd = dict(px=rel(d1('psi', 1, 0), fl['px']), py=rel(d1('psi', 0, 1), fl['py']),
              pxx=rel(d1('px', 1, 0), fl['pxx']), pyy=rel(d1('py', 0, 1), fl['pyy']),
              omega_vs_minus_lap_psi=rel(-lap('psi'), fl['omega']),
              omega_vs_pxx_pyy=rel(-(fl['pxx'] + fl['pyy']), fl['omega']),
              f_vs_minus_lap_omega=rel(-lap('omega'), fl['f']))
    fd['note'] = 'max over 80 points of |difference| / max |exact value|; h = 1e-3, 4th-order stencils'
    fd['max_abs_f_at_points'] = float(np.abs(fl['f']).max())
    print('  finite-difference checks:', fd, flush=True)
    rep['fd'] = fd
    # ---- (3) independent mpmath check of omega and f (50 digits, numerical differentiation of chi S_1)
    mp_pts = [(-0.3, 0.4), (0.5, -0.2), (-0.12, -0.05), (-0.6, -0.5), (0.05, -0.8), (-0.85, 0.1), (-0.2, -0.2),
              (0.3, -0.3), (-0.45, 0.6), (-0.07, 0.75), (-0.05, -0.06), (0.02, -0.03), (-0.62, -0.62), (-0.0005, 0.3)]
    chk = []
    with mp.workdps(50):
        for (x0, y0) in mp_pts:
            xm, ym = mp.mpf(x0), mp.mpf(y0)
            dd = lambda a, b: mp.diff(_psi_mp, (xm, ym), (a, b))
            om = -(dd(2, 0) + dd(0, 2))
            ff = dd(4, 0) + 2 * dd(2, 2) + dd(0, 4)
            fl1 = fields(np.array([x0]), np.array([y0]), ('psi', 'omega', 'f'))
            row = dict(x=x0, y=y0, r=float(np.hypot(x0, y0)), psi_mp=float(_psi_mp(xm, ym)),
                       psi_code=float(fl1['psi'][0]), omega_mp=float(om), omega_code=float(fl1['omega'][0]),
                       f_mp=float(ff), f_code=float(fl1['f'][0]))
            row['omega_rel'] = abs(row['omega_code'] - row['omega_mp']) / abs(row['omega_mp'])
            row['f_rel'] = (abs(row['f_code'] - row['f_mp']) / abs(row['f_mp'])) if abs(row['f_mp']) > 1e-30 else None
            row['f_abs_diff'] = abs(row['f_code'] - row['f_mp'])
            chk.append(row)
            print(f"  mpmath ({x0},{y0}) r={row['r']:.3f}: omega {row['omega_mp']:.15e} vs {row['omega_code']:.15e} "
                  f"(rel {row['omega_rel']:.1e});  f {row['f_mp']:.15e} vs {row['f_code']:.15e} "
                  f"(rel {row['f_rel'] if row['f_rel'] is None else format(row['f_rel'], '.1e')}, "
                  f"abs {row['f_abs_diff']:.1e})", flush=True)
    ann = [c for c in chk if cf.R1 < c['r'] < cf.R2]
    rep['mpmath'] = dict(points=chk, max_rel_f_annulus=max(c['f_rel'] for c in ann),
                         max_rel_omega=max(c['omega_rel'] for c in chk), n_annulus=len(ann))
    print(f"  mpmath summary: {len(ann)} annulus points, max rel f {rep['mpmath']['max_rel_f_annulus']:.2e}; "
          f"max rel omega (all {len(chk)}) {rep['mpmath']['max_rel_omega']:.2e}", flush=True)
    # ---- (4) supports
    M = 200000
    rr = cf.R1 * np.sqrt(rng.uniform(0, 1, M)) * (1 - 1e-12)
    aa = rng.uniform(np.pi / 2, 2 * np.pi, M)
    fl = fields(rr * np.cos(aa), rr * np.sin(aa), ('f', 'omega'))
    r_out = rng.uniform(cf.R2, 1.5, M)
    a2 = rng.uniform(np.pi / 2, 2 * np.pi, M)
    X2, Y2 = np.clip(r_out * np.cos(a2), -1, 1), np.clip(r_out * np.sin(a2), -1, 1)
    msk = np.hypot(X2, Y2) >= cf.R2
    fl2 = fields(X2[msk], Y2[msk], ('psi', 'px', 'py', 'omega', 'f'))
    band = lambda a, b: (lambda R, A: fields(R * np.cos(A), R * np.sin(A), ('f',))['f'])(
        rng.uniform(a, b, 20000), rng.uniform(np.pi / 2, 2 * np.pi, 20000))
    # omega near the corner: chi = 1 there, so omega r^(1-sigma) = Theta_1(phi), max|Theta_1| = 1 at phi_max
    phm = cr.PHI_MAX + np.pi / 2
    near = {f'{r0:.0e}': float(fields(np.array([r0 * np.cos(phm)]), np.array([r0 * np.sin(phm)]))['omega'][0]
                               * r0 ** (1 - SIGMA)) for r0 in (1e-2, 1e-4, 1e-8)}
    sup = dict(max_abs_f_r_lt_r1=float(np.abs(fl['f']).max()), n_r_lt_r1=M,
               max_abs_fields_r_gt_r2={k: float(np.abs(v).max()) for k, v in fl2.items()}, n_r_gt_r2=int(msk.sum()),
               max_abs_f_r_in_r1_r1p01=float(np.abs(band(cf.R1, cf.R1 + 0.01)).max()),
               max_abs_f_r_in_r1p05_r1p1=float(np.abs(band(cf.R1 + 0.05, cf.R1 + 0.1)).max()),
               max_abs_f_r_in_r2m01_r2=float(np.abs(band(cf.R2 - 0.01, cf.R2)).max()),
               max_abs_f_annulus=float(np.abs(band(cf.R1, cf.R2)).max()),
               omega_r_pow_1_minus_sigma_at_phi_max=near)
    print('  supports:', sup, flush=True)
    rep['support'] = sup
    # run_case sees the new load: grid_pass load equals a direct quadrature of the cutoff f
    d = cr.Disc2D('c0', 2, 4, 2.0)
    Fl, Ol, OM = d.grid_pass()
    XX, YY = np.meshgrid(d.S.X, d.S.X, indexing='ij')
    W = d.S.W[:, None] * d.S.W[None, :] * ~((XX > 0) & (YY > 0))
    fnew = fields(XX, YY, ('f', 'omega'))
    Fd = (d.S.Bq.T @ (fnew['f'] * W) @ d.S.Bq).ravel()[d.V]
    Forig = (d.S.Bq.T @ (ORIG_FIELDS(XX, YY, ('f',))['f'] * W) @ d.S.Bq).ravel()[d.V]
    rep['grid_pass'] = dict(load_vs_direct=float(np.abs(Fl - Fd).max() / np.abs(Fd).max()),
                            load_vs_original_solution=float(np.abs(Fl - Forig).max() / np.abs(Forig).max()),
                            omega_grid_vs_direct=float(np.abs(OM - fnew['omega']).max()),
                            int_f=float(np.sum(fnew['f'] * W)), norm_omega=float(np.sqrt(np.sum(fnew['omega'] ** 2 * W))))
    print('  grid_pass:', rep['grid_pass'], flush=True)
    cr.dump(out, rep)
    # ---- (5) small runs
    rows = []
    for n in (4, 8, 16):
        o = cr.run_case('c0', 2, n, 2.0)
        rows.append(o)
        cr.add_rates(rows)
        print(cr.fmt_row(o) + (f"  rate={o['rate_err']:.3f}" if len(rows) > 1 else ''), flush=True)
    rep['small_run'] = [{k: o.get(k) for k in ('p', 'n', 'beta', 'nV', 'err', 'best', 'ratio', 'err_disk', 'best_disk',
                                                'rate_err', 'rate_best', 'num_unc_over_err', 'pert_rel_diff',
                                                'norm_omega', 'sec')} for o in rows]
    cr.dump(out, rep)
    # ---- (6) quadrature
    settings = [(10, 40, 1 / 8), (14, 50, 1 / 16), (20, 60, 1 / 16), (24, 70, 1 / 32)]
    qrows = []
    for kind, p, n, beta in (('c0', 2, 16, 3 / SIGMA), ('c0', 1, 32, 2 / SIGMA), ('c0', 3, 16, 4 / SIGMA)):
        grp = []
        for q, lev, hq in settings:
            o = cr.run_case(kind, p, n, beta, q=q, levels=lev, hq=hq, pert=False)
            grp.append(o)
            print(f"  quad {kind} p={p} n={n} beta={beta:.4f} q={q} levels={lev} hq={hq:.4f} nq1d={o['nq1d']} "
                  f"err={o['err']:.14e} best={o['best']:.14e} disk={o['err_disk']:.14e} "
                  f"|omega|={o['norm_omega']:.14e} {o['sec']:.0f}s", flush=True)
        ref = grp[-1]
        for o in grp:
            qrows.append(dict(kind=kind, p=p, n=n, beta=beta, q=o['q'], levels=o['levels'], hq=o['hq'],
                              nq1d=o['nq1d'], err=o['err'], best=o['best'], err_disk=o['err_disk'],
                              norm_omega=o['norm_omega'],
                              relchange_err_vs_finest=abs(o['err'] - ref['err']) / ref['err'],
                              relchange_best_vs_finest=abs(o['best'] - ref['best']) / ref['best'],
                              relchange_disk_vs_finest=abs(o['err_disk'] - ref['err_disk']) / ref['err_disk'],
                              relchange_norm_vs_finest=abs(o['norm_omega'] - ref['norm_omega']) / ref['norm_omega']))
            print(f"    q={o['q']} levels={o['levels']} hq={o['hq']:.4f}: rel. change vs finest: "
                  f"err {qrows[-1]['relchange_err_vs_finest']:.1e} best {qrows[-1]['relchange_best_vs_finest']:.1e} "
                  f"disk {qrows[-1]['relchange_disk_vs_finest']:.1e} |omega| {qrows[-1]['relchange_norm_vs_finest']:.1e}",
                  flush=True)
        rep['quadrature'] = qrows
        cr.dump(out, rep)


# production quadrature: the default rule of the main study (q = 10, levels = 40, hq = 1/8) does not resolve the
# load and vorticity in the annulus r1 < r < r2 on coarse meshes (relative change of the error ~1e-6 under
# refinement, results_verify.json 'quadrature'); with hq = 1/32 the change is below 3e-11 ('quadrature_candidates').
PROD_QUAD = dict(q=10, levels=40, hq=1 / 32)


def part_quadsel(args):
    """candidate production rules against the finest rule of part verify (q = 24, levels = 70, hq = 1/32)"""
    out = os.path.join(HERE, 'results_verify.json')
    rep = json.load(open(out))
    ref = {(r['p'], r['n'], round(r['beta'], 10)): r for r in rep['quadrature'] if r['q'] == 24}
    cand = [(10, 40, 1 / 32), (10, 40, 1 / 64), (12, 40, 1 / 32), (12, 50, 1 / 32)]
    rows = []
    for (p, n, beta), rf in ref.items():
        for q, lev, hq in cand:
            o = cr.run_case('c0', p, n, beta, q=q, levels=lev, hq=hq, pert=False)
            row = dict(p=p, n=n, beta=beta, q=q, levels=lev, hq=hq, nq1d=o['nq1d'], err=o['err'], best=o['best'],
                       err_disk=o['err_disk'], relchange_err_vs_finest=abs(o['err'] - rf['err']) / rf['err'],
                       relchange_best_vs_finest=abs(o['best'] - rf['best']) / rf['best'],
                       relchange_disk_vs_finest=abs(o['err_disk'] - rf['err_disk']) / rf['err_disk'], sec=o['sec'])
            rows.append(row)
            print(f"  cand p={p} n={n} beta={beta:.4f} q={q} levels={lev} hq={hq:.4f} nq1d={o['nq1d']}: rel. change "
                  f"vs finest err {row['relchange_err_vs_finest']:.1e} best {row['relchange_best_vs_finest']:.1e} "
                  f"disk {row['relchange_disk_vs_finest']:.1e} {o['sec']:.0f}s", flush=True)
            rep['quadrature_candidates'] = rows
            cr.dump(out, rep)
    # the chosen production rule PROD_QUAD against a refined rule on further cases
    rows = []
    for p, n, beta in ((1, 8, 1.0), (3, 32, 1.25 * 4 / SIGMA), (2, 64, 1.25 * 3 / SIGMA)):
        a = cr.run_case('c0', p, n, beta, **PROD_QUAD, pert=False)
        b = cr.run_case('c0', p, n, beta, q=20, levels=60, hq=1 / 32, pert=False)
        row = dict(p=p, n=n, beta=beta, prod=PROD_QUAD, ref=dict(q=20, levels=60, hq=1 / 32), err=a['err'],
                   best=a['best'], relchange_err=abs(a['err'] - b['err']) / b['err'],
                   relchange_best=abs(a['best'] - b['best']) / b['best'],
                   relchange_disk=abs(a['err_disk'] - b['err_disk']) / b['err_disk'])
        rows.append(row)
        print(f"  production rule p={p} n={n} beta={beta:.4f}: rel. change vs (20, 60, 1/32): err "
              f"{row['relchange_err']:.1e} best {row['relchange_best']:.1e} disk {row['relchange_disk']:.1e}", flush=True)
        rep['quadrature_production_rule'] = rows
        cr.dump(out, rep)


# ------------------------------------------------------------------------------------------------ main
PLAN = ([('c0', 1, lab, b, 256) for lab, b in cr.BETAS[1]]
        + [('c0', 2, lab, b, 128) for lab, b in cr.BETAS[2]]
        + [('c0', 3, lab, b, 64) for lab, b in cr.BETAS[3] if lab in ('crit', 'super')]
        + [('c0', 3, lab, b, 64) for lab, b in cr.BETAS[3] if lab in ('uniform', 'beta2')])


def part_main(args):
    out = os.path.join(HERE, 'results_cutoff.json')
    res = json.load(open(out)) if (args.resume and os.path.exists(out)) else dict(meta=meta(), series=[])
    plan = PLAN
    if args.only:
        sel = [tuple(s.split(':')) for s in args.only.split(',')]
        plan = [x for x in plan if any(x[0] == k and str(x[1]) == pp for k, pp in sel)]
    if args.labels:
        plan = [x for x in plan if x[2] in args.labels.split(',')]
    for kind, p, label, beta, nmax in plan:
        old = [s for s in res['series'] if (s['kind'], s['p'], s['label']) == (kind, p, label)]
        rows = old[0]['rows'] if old else []
        nstart = max([r['n'] for r in rows], default=0)
        for n in [x for x in (4, 8, 16, 32, 64, 128, 256) if nstart < x <= min(nmax, args.nmax)]:
            if cr.est_nV(kind, p, n) > args.nvmax:
                print(f"  skip {kind} p={p} {label} n={n}: est nV {cr.est_nV(kind, p, n):.0f} > nvmax", flush=True)
                break
            o = cr.run_case(kind, p, n, beta, **PROD_QUAD)
            o['label'] = label
            rows.append(o)
            cr.add_rates(rows)
            print(cr.fmt_row(o) + (f"  rate={o['rate_err']:.3f} best_rate={o['rate_best']:.3f} "
                                   f"disk_rate={o['rate_err_disk']:.3f}" if len(rows) > 1 else ''), flush=True)
            ser = dict(kind=kind, p=p, label=label, beta=beta, predicted_rate=min(beta * SIGMA, p + 1), rows=rows)
            res['series'] = [s for s in res['series'] if (s['kind'], s['p'], s['label']) != (kind, p, label)] + [ser]
            res['meta_last'] = meta()
            cr.dump(out, res)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['verify', 'quadsel', 'main'])
    ap.add_argument('--only', default='')
    ap.add_argument('--labels', default='')
    ap.add_argument('--nvmax', type=float, default=2.3e5)
    ap.add_argument('--nmax', type=int, default=256)
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), 'sigma =', SIGMA, flush=True)
    dict(verify=part_verify, quadsel=part_quadsel, main=part_main)[a.part](a)
