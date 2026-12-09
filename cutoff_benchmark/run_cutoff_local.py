#!/usr/bin/env python
"""Cutoff-singularity benchmark psi = chi(r) S_1 (cutoff_fields.py) on the locally graded meshes of SM7.2
(supplement, eq. sm-eq:local): on each half-interval t_j = t(j/n), t(s) = c_* s^beta for s <= s*, linear beyond,
s* = beta t* / (1 - t* + beta t*), c_* = t* (s*)^(-beta), here t* = 1/4.

The meshes are built exactly as for the stream-function study (../stream_function_and_pversion/run_stream.py, stage
'local'): that folder's copies of cr_lshape_numerics.py and mode_solver.py accept the mesh specification
beta = ('local', beta, tstar) in breakpoints() / Half1D through mode_solver.half_bp.  Apart from half_bp (and the
docstrings) they are identical to ../main_numerics; for a float beta half_bp returns (j/n)^beta, so they reproduce
the power-mesh runs of run_cutoff.py (checked in part 'check').  They are imported unchanged; cutoff_fields.install
replaces cr.fields and cr.u_ext as in run_cutoff.py.  Nothing outside this folder is written.

Parts
    check     : breakpoints of cr.breakpoints(n, ('local', beta, 1/4)) against an independent evaluation of
                sm-eq:local (C^1 at s*, t(s*) = t*, largest cell (1 - t* + beta t*)/n); the imported module sees the
                cutoff fields; one power-mesh run of results_cutoff.json reproduced with this module
                -> results_verify_local.json
    quad      : production rule run_cutoff.PROD_QUAD (q = 10, levels = 40, hq = 1/32) against refined rules on
                locally graded meshes -> results_verify_local.json (key 'quadrature')
    main      : production series for one p (--p), beta = (p+1)/sigma and 1.25 (p+1)/sigma, t* = 1/4, run_case
                options as in run_cutoff.py main (method 'mode', 1e-15 perturbation test, best approximation, disk
                parts r < 1/4, PROD_QUAD) -> results_cutoff_local.json (resume-safe; several processes may run
                concurrently, the file is updated under an exclusive lock)
Run (from this directory)
    GUARD_MAX_KB=3900000 ./guard.sh logs/local_main_p1.log -- python run_cutoff_local.py main --p 1
"""
import argparse
import fcntl
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STREAM = os.path.join(HERE, '..', 'stream_function_and_pversion')
sys.path.insert(0, STREAM)
sys.path.insert(0, HERE)
import cr_lshape_numerics as cr  # noqa: E402
import cutoff_fields as cf  # noqa: E402
import mode_solver as msol  # noqa: E402

assert os.path.samefile(os.path.dirname(cr.__file__), STREAM) and os.path.samefile(os.path.dirname(msol.__file__), STREAM)
ORIG_FIELDS, ORIG_UEXT = cf.install(cr)
SIGMA = cr.SIGMA
TSTAR = 0.25
NMAX = {1: 256, 2: 128, 3: 64}
PROD_QUAD = dict(q=10, levels=40, hq=1 / 32)       # = run_cutoff.PROD_QUAD
OUT = os.path.join(HERE, 'results_cutoff_local.json')
OUT_VERIFY = os.path.join(HERE, 'results_verify_local.json')


def md5(path):
    import hashlib
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def meta():
    m = cr.meta()
    m.update(solution='psi = chi(r) S_1 (cutoff singularity)', r1=cf.R1, r2=cf.R2, t_cut=cf.T_CUT,
             mesh='locally graded (SM7.2, sm-eq:local)', tstar=TSTAR, quadrature=PROD_QUAD,
             module_cr=os.path.abspath(cr.__file__), md5_cr=md5(cr.__file__),
             module_mode_solver=os.path.abspath(msol.__file__), md5_mode_solver=md5(msol.__file__))
    return m


def series_plan(p):
    b = (p + 1) / SIGMA
    return [('crit_local_t0.25', b), ('super_local_t0.25', 1.25 * b)]


def aspect_from_bp(bp):
    """max over the cells of the tensor mesh of max(h_x/h_y, h_y/h_x); every pair of univariate cells occurs (e.g. in
    the quadrant x < 0, y < 0), so this is max h / min h of the univariate breakpoints"""
    h = np.diff(bp)
    return float(h.max() / h.min())


def t_local_ref(s, beta, ts):
    """sm-eq:local evaluated independently (no shared code with mode_solver.half_bp)"""
    ss = beta * ts / (1 - ts + beta * ts)
    cs = ts * ss ** (-beta)
    return np.array([cs * x ** beta if x <= ss else ts + (1 - ts) / (1 - ss) * (x - ss) for x in s]), ss, cs


def locked_update(fn):
    """read results_cutoff_local.json under an exclusive lock, apply fn(res), write it back atomically"""
    with open(OUT + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = json.load(open(OUT)) if os.path.exists(OUT) else dict(meta=meta(), series=[])
        fn(res)
        cr.dump(OUT, res)
        fcntl.flock(lk, fcntl.LOCK_UN)
    return res


# ------------------------------------------------------------------------------------------------ check
def part_check(args):
    rep = json.load(open(OUT_VERIFY)) if os.path.exists(OUT_VERIFY) else {}
    rep['meta'] = meta()
    # (1) breakpoints
    bpc = []
    for p in (1, 2, 3):
        for lab, b in series_plan(p):
            for n in (4, 8, 16, 32, 64, 128, 256):
                full = cr.breakpoints(n, ('local', b, TSTAR))
                t = full[n:]
                tr, ss, cs = t_local_ref(np.arange(n + 1) / n, b, TSTAR)
                h = np.diff(t)
                eps = 1e-12
                row = dict(p=p, label=lab, beta=b, n=n, s_star=ss, c_star=cs,
                           max_abs_diff_vs_formula=float(np.abs(t - tr).max()),
                           symmetric=bool(np.array_equal(full[:n + 1], -t[::-1])),
                           monotone=bool(np.all(h > 0)),
                           h_max=float(h.max()), h_max_formula=(1 - TSTAR + b * TSTAR) / n,
                           h_min=float(h[0]), h_min_formula=cs * n ** (-b),
                           aspect=aspect_from_bp(full),
                           aspect_power_mesh=aspect_from_bp(cr.breakpoints(n, b)))
                if p == 1 and n == 4:
                    # C^1 and t(s*) = t* of the mesh map itself
                    tl = lambda x: t_local_ref([x], b, TSTAR)[0][0]
                    row.update(t_at_s_star=tl(ss), slope_left=(tl(ss) - tl(ss - eps * 1e3)) / (eps * 1e3),
                               slope_right=(tl(ss + eps * 1e3) - tl(ss)) / (eps * 1e3),
                               slope_formula=(1 - TSTAR) / (1 - ss))
                bpc.append(row)
    rep['breakpoints'] = dict(rows=bpc, max_abs_diff=max(r['max_abs_diff_vs_formula'] for r in bpc),
                              max_rel_hmax=max(abs(r['h_max'] - r['h_max_formula']) / r['h_max_formula'] for r in bpc),
                              all_symmetric=all(r['symmetric'] for r in bpc), all_monotone=all(r['monotone'] for r in bpc))
    print('breakpoints: max |t - formula| =', rep['breakpoints']['max_abs_diff'], ' max rel. dev. of h_max from '
          '(1-t*+beta t*)/n =', rep['breakpoints']['max_rel_hmax'], ' symmetric', rep['breakpoints']['all_symmetric'],
          ' monotone', rep['breakpoints']['all_monotone'], flush=True)
    for r in bpc:
        if r['p'] == 1 and r['n'] == 4:
            print('  C^1 check', r['label'], {k: r[k] for k in ('s_star', 't_at_s_star', 'slope_left', 'slope_right',
                                                                 'slope_formula')}, flush=True)
    # (2) the imported module uses the cutoff fields
    rep['install'] = dict(cr_fields_is_cutoff=cr.fields is not ORIG_FIELDS,
                          grid_pass_global_lookup='fields' in cr.Disc2D.grid_pass.__code__.co_names)
    print('install:', rep['install'], flush=True)
    cr.dump(OUT_VERIFY, rep)
    # (3) reproduction of a power-mesh run of results_cutoff.json with this module (float beta)
    R = json.load(open(os.path.join(HERE, 'results_cutoff.json')))
    rr = []
    for p, lab, n in ((2, 'crit', 8), (3, 'super', 8)):
        s = [x for x in R['series'] if x['p'] == p and x['label'] == lab][0]
        ref = [x for x in s['rows'] if x['n'] == n][0]
        o = cr.run_case('c0', p, n, s['beta'], **PROD_QUAD, pert=False)
        row = dict(p=p, label=lab, n=n, beta=s['beta'], **{k: o[k] for k in ('err', 'best', 'err_disk', 'best_disk')},
                   **{'ref_' + k: ref[k] for k in ('err', 'best', 'err_disk', 'best_disk')})
        row['max_rel_diff'] = max(abs(o[k] - ref[k]) / ref[k] for k in ('err', 'best', 'err_disk', 'best_disk'))
        rr.append(row)
        print(f"  reproduce power mesh p={p} {lab} n={n}: err {o['err']:.15e} (stored {ref['err']:.15e}), max rel. diff "
              f"{row['max_rel_diff']:.1e}", flush=True)
    rep['reproduce_power'] = rr
    cr.dump(OUT_VERIFY, rep)


# ------------------------------------------------------------------------------------------------ quad
def part_quad(args):
    rep = json.load(open(OUT_VERIFY)) if os.path.exists(OUT_VERIFY) else {}
    rules = [PROD_QUAD, dict(q=20, levels=60, hq=1 / 32), dict(q=16, levels=50, hq=1 / 64)]
    cases = [(2, 'crit_local_t0.25', 32), (3, 'super_local_t0.25', 16), (1, 'crit_local_t0.25', 64)]
    rows = rep.get('quadrature', [])
    for p, lab, n in cases:
        b = dict(series_plan(p))[lab]
        grp = []
        for ru in rules:
            o = cr.run_case('c0', p, n, ('local', b, TSTAR), **ru, pert=False)
            grp.append((ru, o))
            print(f"  quad p={p} {lab} n={n} q={ru['q']} levels={ru['levels']} hq={ru['hq']:.4f} nq1d={o['nq1d']} "
                  f"err={o['err']:.15e} best={o['best']:.15e} disk={o['err_disk']:.10e} {o['sec']:.0f}s", flush=True)
        a = grp[0][1]
        for ru, o in grp[1:]:
            row = dict(p=p, label=lab, beta=b, tstar=TSTAR, n=n, prod=PROD_QUAD, ref=ru, nq1d_prod=a['nq1d'],
                       nq1d_ref=o['nq1d'], err=a['err'], best=a['best'], err_ref=o['err'], best_ref=o['best'],
                       relchange_err=abs(a['err'] - o['err']) / o['err'],
                       relchange_best=abs(a['best'] - o['best']) / o['best'],
                       relchange_disk=abs(a['err_disk'] - o['err_disk']) / o['err_disk'],
                       relchange_best_disk=abs(a['best_disk'] - o['best_disk']) / o['best_disk'])
            rows = [x for x in rows if not (x['p'] == p and x['n'] == n and x['label'] == lab and x['ref'] == ru)]
            rows.append(row)
            print(f"    production vs (q={ru['q']}, levels={ru['levels']}, hq={ru['hq']:.4f}): rel. change err "
                  f"{row['relchange_err']:.1e} best {row['relchange_best']:.1e} disk {row['relchange_disk']:.1e}",
                  flush=True)
        rep['quadrature'] = rows
        cr.dump(OUT_VERIFY, rep)


# ------------------------------------------------------------------------------------------------ main
def part_main(args):
    p = args.p
    res = locked_update(lambda r: None)
    for label, b in series_plan(p):
        if args.labels and label not in args.labels.split(','):
            continue
        old = [s for s in res['series'] if (s['kind'], s['p'], s['label']) == ('c0', p, label)]
        rows = old[0]['rows'] if old else []
        nstart = max([r['n'] for r in rows], default=0)
        for n in [x for x in (4, 8, 16, 32, 64, 128, 256) if nstart < x <= min(NMAX[p], args.nmax)]:
            spec = ('local', b, TSTAR)
            o = cr.run_case('c0', p, n, spec, **PROD_QUAD)
            o['beta'], o['tstar'], o['mesh'], o['label'] = b, TSTAR, 'local', label
            bp = cr.breakpoints(n, spec)
            o['aspect_bp'] = aspect_from_bp(bp)
            o['h_max'] = float(np.diff(bp).max())
            rows.append(o)
            cr.add_rates(rows)
            print(label, cr.fmt_row(o) + f" aspect={o['aspect_bp']:.2e}" +
                  (f"  rate={o['rate_err']:.3f} best_rate={o['rate_best']:.3f} disk_rate={o['rate_err_disk']:.3f}"
                   if len(rows) > 1 else ''), flush=True)
            ser = dict(kind='c0', p=p, label=label, beta=b, tstar=TSTAR, mesh='local',
                       predicted_rate=min(b * SIGMA, p + 1), rows=rows)

            def upd(r, ser=ser):
                r['series'] = [s for s in r['series'] if (s['kind'], s['p'], s['label']) != ('c0', p, label)] + [ser]
                r[f'meta_last_p{p}'] = meta()
            res = locked_update(upd)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['check', 'quad', 'main'])
    ap.add_argument('--p', type=int, default=1)
    ap.add_argument('--labels', default='')
    ap.add_argument('--nmax', type=int, default=256)
    a = ap.parse_args()
    print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), 'sigma =', SIGMA, flush=True)
    dict(check=part_check, quad=part_quad, main=part_main)[a.part](a)
