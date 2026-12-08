#!/usr/bin/env python
"""Experiment 1 (convex corner): CR on the L-shaped domain for psi = S_1 b + A chi(r_c) Re(r_c^{1+lam} Phi_lam(theta_c)),
c = (-1,-1), lam = kappa + i tau, on two-ended graded meshes t_j = I_{j/n}(beta, beta_c), beta = 1.25 (p+1)/sigma,
beta_c in {1, 2}.  AI-written (Claude, 2026-12-06); not verified by the authors.

Parts
    regress   : A = 0, beta_c = 1 (power mesh) against scripts/results_main.json (same problem, original code path)
    quadcheck : quadrature rules (q, levels, levels_end, hq) on three cases
    main      : convergence study; results/exp1_main.json (resume-able, --extend adds larger n)
Run: see README.md
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

cr = C.cr
A_DEFAULT = 1.0
RES = os.path.join(C.HERE, 'results')


def dump(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def part_regress(args):
    C.install('exp1', A=0.0)
    ref = json.load(open(os.path.join(C.SCRIPTS, 'results_main.json')))
    rows = []
    for kind, p, label, n in (('cmax0', 2, 'super', 32), ('c0', 2, 'super', 16), ('cmax0', 3, 'super', 16)):
        ser = [s for s in ref['series'] if (s['kind'], s['p'], s['label']) == (kind, p, label)][0]
        r0 = [r for r in ser['rows'] if r['n'] == n][0]
        o = C.run_case(kind, p, n, ser['beta'], 1.0, parts=False)
        o['ref_err'], o['ref_best'], o['ref_err_disk'] = r0['err'], r0['best'], r0['err_disk']
        o['rel_dev_err'] = abs(o['err'] - r0['err']) / r0['err']
        o['rel_dev_best'] = abs(o['best'] - r0['best']) / r0['best']
        rows.append(o)
        print(C.fmt(o), flush=True)
        print(f"   original: err={r0['err']:.12e} best={r0['best']:.12e} disk={r0['err_disk']:.6e}; here: "
              f"err={o['err']:.12e} best={o['best']:.12e} disk0={o['err_disk0']:.6e}; rel dev err "
              f"{o['rel_dev_err']:.1e} best {o['rel_dev_best']:.1e}", flush=True)
        dump(os.path.join(RES, 'exp1_regress.json'), dict(meta=C.meta(), rows=rows))


def part_quadcheck(args):
    C.install('exp1', A=args.A)
    rows = []
    settings = [(8, 30, 1 / 8, 12, 1 / 32, 12), (10, 40, 1 / 8, 24, 1 / 64, 16), (14, 50, 1 / 16, 30, 1 / 128, 20),
                (20, 60, 1 / 16, 40, 1 / 256, 24)]
    for kind, p, n, bc in (('cmax0', 3, 16, 1.0), ('cmax0', 2, 32, 2.0), ('c0', 2, 16, 1.0)):
        beta = 1.25 * (p + 1) / C.SIGMA
        for q, lev, hq, le, fh, fq in settings:
            orig_q = C.quad1d2
            cr.quad1d = lambda b, q_, l_, h_, le_=le: orig_q(b, q_, l_, h_, le_)
            C.Setup.fine_h, C.Setup.fine_q = fh, fq
            o = C.run_case(kind, p, n, beta, bc, q=q, levels=lev, hq=hq, pert=False)
            o['levels_end'] = le
            rows.append(o)
            print(f"{kind} p={p} n={n} bc={bc:g} q={q} levels={lev} hq={hq:.4f} levels_end={le} fine_h={fh:.5f} "
                  f"fine_q={fq} nq1d={o['nq1d']} err={o['err']:.12e} best={o['best']:.12e} "
                  f"diskc={o['err_diskc']:.10e} bestdiskc={o['best_diskc']:.10e} |omega|={o['norm_omega']:.12e}",
                  flush=True)
            dump(os.path.join(RES, 'exp1_quadcheck.json'), dict(meta=C.meta(), rows=rows))
        cr.quad1d = C.quad1d2
        C.Setup.fine_h, C.Setup.fine_q = 1 / 64, 16


def part_main(args):
    C.install('exp1', A=args.A)
    out = os.path.join(RES, args.out)
    res = json.load(open(out)) if (args.resume and os.path.exists(out)) else dict(meta=C.meta(), series=[])
    plan = []
    for kind, plist in (('cmax0', (2, 3)), ('c0', (2, 3))):
        for p in plist:
            for bc in (1.0, 2.0):
                plan.append((kind, p, 1.25 * (p + 1) / C.SIGMA, bc))
    if args.only:
        sel = [tuple(s.split(':')) for s in args.only.split(',')]
        plan = [x for x in plan if any(x[0] == k and str(x[1]) == pp for k, pp in sel)]
    if args.bc:
        plan = [x for x in plan if x[3] in [float(b) for b in args.bc.split(',')]]
    for kind, p, beta, bc in plan:
        key = (kind, p, bc)
        old = [s for s in res['series'] if (s['kind'], s['p'], s['beta_c']) == key]
        rows = old[0]['rows'] if old else []
        nstart = max([r['n'] for r in rows], default=0)
        for n in [x for x in (8, 16, 32, 64, 128, 256) if nstart < x <= args.nmax]:
            if C.est_nV(kind, p, n) > args.nvmax:
                print(f"  skip {kind} p={p} bc={bc:g} n={n}: est nV {C.est_nV(kind, p, n):.0f} > nvmax", flush=True)
                break
            o = C.run_case(kind, p, n, beta, bc)
            rows.append(o)
            C.add_rates(rows)
            s = C.fmt(o)
            if len(rows) > 1:
                s += (f"  rate={o['rate_err']:.3f} best_rate={o['rate_best']:.3f} diskc_rate={o['rate_err_diskc']:.3f}"
                      f" bestC_rate={o.get('rate_best_convex', float('nan')):.3f}")
            print(s, flush=True)
            ser = dict(kind=kind, p=p, beta=beta, beta_c=bc, A=args.A,
                       predicted=dict(convex=min(C.KAPPA * bc, p + 1), reentrant=min(C.SIGMA * beta, p + 1),
                                      total=min(C.KAPPA * bc, C.SIGMA * beta, p + 1)), rows=rows)
            res['series'] = [s_ for s_ in res['series'] if (s_['kind'], s_['p'], s_['beta_c']) != key] + [ser]
            dump(out, res)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['regress', 'quadcheck', 'main'])
    ap.add_argument('--A', type=float, default=A_DEFAULT)
    ap.add_argument('--only', default='')
    ap.add_argument('--bc', default='')
    ap.add_argument('--nmax', type=int, default=128)
    ap.add_argument('--nvmax', type=float, default=2.3e5)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--out', default='exp1_main.json')
    a = ap.parse_args()
    print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), f'sigma={C.SIGMA} kappa={C.KAPPA} tau={C.TAU} A={a.A}',
          'OMP', os.environ.get('OMP_NUM_THREADS'), flush=True)
    dict(regress=part_regress, quadcheck=part_quadcheck, main=part_main)[a.part](a)
