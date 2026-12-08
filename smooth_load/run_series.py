#!/usr/bin/env python
"""Run one series (space, grading) of the smooth-load test f = 1 over the levels n of --ns; resume-able.
Written and run by an AI agent (Claude, 2026-12-07); not verified by the authors.

    run_series.py KIND P LABEL BETA_C --ns 8,16,32 [--assembled_max 16] [--blk 128]
LABEL in {uniform, crit, super}: beta = 1, (p+1)/sigma, 1.25 (p+1)/sigma.
Outputs: results/<series>.json (diagnostics per level), results/sol/<series>_n<n>.npz (raw coefficients,
knot vector) used by analyze.py for the differences between levels.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sl_common as S  # noqa: E402

RES = os.path.join(S.HERE, 'results')


def beta_of(label, p):
    return dict(uniform=1.0, crit=(p + 1) / S.SIGMA, super=1.25 * (p + 1) / S.SIGMA)[label]


def sname(kind, p, label, bc):
    return f'{kind}_p{p}_{label}_bc{bc:g}'


def dump(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind')
    ap.add_argument('p', type=int)
    ap.add_argument('label')
    ap.add_argument('bc', type=float)
    ap.add_argument('--ns', default='8,16,32,64')
    ap.add_argument('--assembled_max', type=int, default=0)
    ap.add_argument('--blk', type=int, default=0)
    a = ap.parse_args()
    beta = beta_of(a.label, a.p)
    name = sname(a.kind, a.p, a.label, a.bc)
    out = os.path.join(RES, name + '.json')
    res = json.load(open(out)) if os.path.exists(out) else dict(
        series=name, kind=a.kind, p=a.p, label=a.label, beta=beta, beta_c=a.bc,
        predicted_rate=S.predicted_rate(a.p, beta, a.bc), sigma=S.SIGMA, kappa=S.KAPPA, rows=[])
    done = {r['n'] for r in res['rows']}
    print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), f'beta={beta:.6f}', flush=True)
    for n in [int(x) for x in a.ns.split(',')]:
        if n in done:
            continue
        o, C, T = S.run_case(a.kind, a.p, n, beta, a.bc, assembled_check=(n <= a.assembled_max), blk=a.blk or None)
        np.savez(os.path.join(RES, 'sol', f'{name}_n{n}.npz'), C=C, T=T, p=a.p, n=n, beta=beta, beta_c=a.bc,
                 kind=a.kind)
        res['rows'] = sorted(res['rows'] + [o], key=lambda r: r['n'])
        res['date'] = time.strftime('%Y-%m-%d %H:%M:%S')
        dump(out, res)
        dg = o['diag']
        s = (f"{name} n={n:4d} nV={o['nV']:7d} |w_h|={o['norm_omega_h']:.10e} pert_abs={o.get('pert_abs_diff', 0):.2e} "
             f"condG={dg['cond_G_scaled']:.1e} condAG={dg['cond_AGamma_scaled']:.1e} leak={dg['leak_outside_V']:.0e} "
             f"orth={dg['orth_PH_omegah_rel']:.0e} load_sum={o['load_sum']:.15f} aspect={o['aspect_max']:.1e} "
             f"{o['sec']:.0f}s rss={o['maxrss_MB']:.0f}MB")
        if 'assembled_rel_diff' in o:
            s += f" | asm rel diff {o['assembled_rel_diff']:.1e} bwd {o['assembled_bwd_err']:.0e}"
        if 'assembled_failed' in o:
            s += f" | asm FAILED {o['assembled_failed'][:50]}"
        print(s, flush=True)


if __name__ == '__main__':
    main()
