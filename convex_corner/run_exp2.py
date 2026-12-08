#!/usr/bin/env python
"""Experiment 2 (second re-entrant mode): psi = S_2 b, S_2 = r^{1+lam2} F_2(phi), lam2 = 0.90852918985 (second root,
sin(3 pi lam/2) = -lam, mode odd about the bisector), normalized like S_1 (vorticity r^{lam2-1} Theta_2, max|Theta_2| = 1),
so c_1 = 0, c_2 = 1.  Power meshes (beta_c = 1), beta in {1, (p+1)/lam2, 1.25 (p+1)/lam2}; C^0 Q_1, C^0 Q_2 and the
C^1 quadratic splines (C^0 at 0).  Tests Remark 4.14(ii): rate min(lam2 beta, p+1), log factor at the threshold.
AI-written (Claude, 2026-12-06); not verified by the authors.   Output: results/exp2_main.json, logs/exp2_main.log
Run: see README.md"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

L2 = float(C.LAM2)


def dump(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def main(args):
    C.install('exp2')
    out = os.path.join(C.HERE, 'results', 'exp2_main.json')
    res = json.load(open(out)) if (args.resume and os.path.exists(out)) else dict(meta=C.meta(), series=[])
    plan = []
    for kind, p in (('c0', 1), ('cmax0', 2), ('c0', 2)):
        for label, beta in (('uniform', 1.0), ('crit', (p + 1) / L2), ('super', 1.25 * (p + 1) / L2)):
            plan.append((kind, p, label, beta))
    if args.only:
        sel = [tuple(s.split(':')) for s in args.only.split(',')]
        plan = [x for x in plan if any(x[0] == k and str(x[1]) == pp for k, pp in sel)]
    if args.labels:
        plan = [x for x in plan if x[2] in args.labels.split(',')]
    for kind, p, label, beta in plan:
        key = (kind, p, label)
        old = [s for s in res['series'] if (s['kind'], s['p'], s['label']) == key]
        rows = old[0]['rows'] if old else []
        nstart = max([r['n'] for r in rows], default=0)
        for n in [x for x in (4, 8, 16, 32, 64, 128, 256) if nstart < x <= args.nmax]:
            if C.est_nV(kind, p, n) > args.nvmax:
                print(f"  skip {kind} p={p} {label} n={n}: est nV {C.est_nV(kind, p, n):.0f} > nvmax", flush=True)
                break
            o = C.run_case(kind, p, n, beta, 1.0, parts=False)
            o['label'] = label
            rows.append(o)
            C.add_rates(rows)
            s = C.fmt(o)
            if len(rows) > 1:
                s += f"  rate={o['rate_err']:.3f} best_rate={o['rate_best']:.3f} disk0_rate={o['rate_err_disk0']:.3f}"
            print(s, flush=True)
            ser = dict(kind=kind, p=p, label=label, beta=beta, beta_c=1.0, predicted_rate=min(L2 * beta, p + 1),
                       rows=rows)
            res['series'] = [s_ for s_ in res['series'] if (s_['kind'], s_['p'], s_['label']) != key] + [ser]
            dump(out, res)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    ap.add_argument('--labels', default='')
    ap.add_argument('--nmax', type=int, default=128)
    ap.add_argument('--nvmax', type=float, default=2.3e5)
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), f'lam2={L2}', 'OMP', os.environ.get('OMP_NUM_THREADS'),
          flush=True)
    main(a)
