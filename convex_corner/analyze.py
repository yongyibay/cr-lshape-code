#!/usr/bin/env python
"""Tables for REPORT.md from results/exp1_main.json, results/proxy_tensor.json, results/exp2_main.json.
AI-written (Claude, 2026-12-06).  Output: results/tables.md (markdown), printed as well."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda f: json.load(open(os.path.join(HERE, 'results', f))) if os.path.exists(os.path.join(HERE, 'results', f)) else None
out = []
P = out.append
fmt = lambda x: f'{x:.3e}'
rt = lambda o, k: f"{o[k]:.2f}" if k in o else ''
NAME = {'cmax0': 'C^{p-1} (C^0 at 0)', 'c0': 'C^0 Q_p'}

e1 = R('exp1_main.json')
if e1:
    P('## Experiment 1 (convex corner), CR runs\n')
    m = e1['meta']
    P(f"A = {m['A']}, kappa = {m['kappa']:.10f}, tau = {m['tau']:.10f}, sigma = {m['sigma']:.10f}\n")
    for s in sorted(e1['series'], key=lambda s: (s['kind'] != 'cmax0', s['p'], s['beta_c'])):
        P(f"### {s['kind']} ({NAME[s['kind']]}), p = {s['p']}, beta = {s['beta']:.4f}, beta_c = {s['beta_c']:g}; "
          f"predicted total rate min(kappa beta_c, sigma beta, p+1) = {s['predicted']['total']:.3f}\n")
        P('| n | nV | err | rate | best | rate | err/best | err disk c | rate | best disk c | best re-entrant part | '
          'best convex part | rate | err disk 0 | unc/err | cond G | rel. |')
        P('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        for o in s['rows']:
            P(f"| {o['n']} | {o['nV']} | {fmt(o['err'])} | {rt(o, 'rate_err')} | {fmt(o['best'])} | {rt(o, 'rate_best')} | "
              f"{o['ratio']:.3f} | {fmt(o['err_diskc'])} | {rt(o, 'rate_err_diskc')} | {fmt(o['best_diskc'])} | "
              f"{fmt(o.get('best_reent', np.nan))} | {fmt(o.get('best_convex', np.nan))} | {rt(o, 'rate_best_convex')} | "
              f"{fmt(o['err_disk0'])} | {o.get('num_unc_over_err', np.nan):.1e} | {o['diag']['cond_G_scaled']:.1e} | "
              f"{'yes' if o.get('reliable', True) else 'NO'} |")
        P('')
    # direct comparison beta_c = 1 vs 2
    P('### Ratio err(beta_c = 1) / err(beta_c = 2) at equal n\n')
    P('| space | p | ' + ' | '.join(f'n={n}' for n in (8, 16, 32, 64, 128, 256)) + ' |')
    P('|---|---|' + '---|' * 6)
    for kind in ('cmax0', 'c0'):
        for p in (2, 3):
            s1 = [s for s in e1['series'] if (s['kind'], s['p'], s['beta_c']) == (kind, p, 1.0)]
            s2 = [s for s in e1['series'] if (s['kind'], s['p'], s['beta_c']) == (kind, p, 2.0)]
            if not (s1 and s2):
                continue
            d1 = {o['n']: o['err'] for o in s1[0]['rows']}
            d2 = {o['n']: o['err'] for o in s2[0]['rows']}
            P(f'| {kind} | {p} | ' + ' | '.join(f'{d1[n] / d2[n]:.2f}' if n in d1 and n in d2 else '' for n in
                                                (8, 16, 32, 64, 128, 256)) + ' |')
    P('')

px = R('proxy_tensor.json')
if px:
    P('## Experiment 1 supplement: best approximation of the convex part alone (tensor L2 projection on [-1,0]^2)\n')
    for s in px['series']:
        P(f"### {s['kind']}, p = {s['p']}, beta = {s['beta']:.4f}, beta_c = {s['beta_c']:.4f} (kappa beta_c = "
          f"{2.7395933563 * s['beta_c']:.3f}, p+1 = {s['p'] + 1})\n")
        P('| n | best (convex part) | rate | in disk B(c,1/4) | rate | outside D |')
        P('|---|---|---|---|---|---|')
        for o in s['rows']:
            P(f"| {o['n']} | {fmt(o['best'])} | {rt(o, 'rate')} | {fmt(o['best_diskc'])} | {rt(o, 'rate_diskc')} | "
              f"{o['best_outside']:.1e} |")
        P('')

e2 = R('exp2_main.json')
if e2:
    P('## Experiment 2 (second re-entrant mode, psi = S_2 b)\n')
    P(f"lambda_2 = {e2['meta']['lam2']:.10f}\n")
    for s in sorted(e2['series'], key=lambda s: (s['kind'], s['p'], s['beta'])):
        P(f"### {s['kind']}, p = {s['p']}, {s['label']}: beta = {s['beta']:.4f}; predicted rate min(lambda_2 beta, p+1)"
          f" = {s['predicted_rate']:.3f}\n")
        P('| n | nV | err | rate | best | rate | err/best | err disk 0 | rate | best disk 0 | n^{2(p+1)} best_disk0^2 | '
          'unc/err | rel. |')
        P('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        for o in s['rows']:
            sc = o['n'] ** (2 * (s['p'] + 1)) * o['best_disk0'] ** 2
            P(f"| {o['n']} | {o['nV']} | {fmt(o['err'])} | {rt(o, 'rate_err')} | {fmt(o['best'])} | {rt(o, 'rate_best')} | "
              f"{o['ratio']:.3f} | {fmt(o['err_disk0'])} | {rt(o, 'rate_err_disk0')} | {fmt(o['best_disk0'])} | "
              f"{sc:.4g} | {o.get('num_unc_over_err', np.nan):.1e} | {'yes' if o.get('reliable', True) else 'NO'} |")
        P('')

txt = '\n'.join(out)
open(os.path.join(HERE, 'results', 'tables.md'), 'w').write(txt + '\n')
print(txt)

# ------------------------------------------------------------------ compact tables for REPORT.md
out = []
P = out.append
r2 = lambda o, k: f"{o[k]:.2f}" if k in o else '--'
e3 = lambda x: f'{x:.2e}'
if e1:
    P('Experiment 1, CR runs (compact). err = ||omega - omega_h||, best = inf_{V_h} ||omega - v||, '
      'conv./re-ent. = best approximation of the convex / re-entrant part alone, disk c = B((-1,-1), 1/4).\n')
    for s in sorted(e1['series'], key=lambda s: (s['kind'] != 'cmax0', s['p'], s['beta_c'])):
        P(f"**{s['kind']} p={s['p']}, beta={s['beta']:.3f}, beta_c={s['beta_c']:g}** (prediction: "
          f"{s['predicted']['total']:.2f})\n")
        P('| n | err | rate | best | rate | err/best | conv. | re-ent. | err disk c | rate | best disk c | unc/err |')
        P('|---|---|---|---|---|---|---|---|---|---|---|---|')
        for o in s['rows']:
            P(f"| {o['n']} | {e3(o['err'])} | {r2(o, 'rate_err')} | {e3(o['best'])} | {r2(o, 'rate_best')} | "
              f"{o['ratio']:.3f} | {e3(o['best_convex'])} | {e3(o['best_reent'])} | {e3(o['err_diskc'])} | "
              f"{r2(o, 'rate_err_diskc')} | {e3(o['best_diskc'])} | {o['num_unc_over_err']:.0e} |")
        P('')
if px:
    P('Experiment 1 supplement (convex part alone, tensor L2 best approximation on [-1,0]^2): observed rates, global / '
      'in B(c,1/4).\n')
    for kind, p in (('cmax0', 2), ('cmax0', 3), ('c0', 2), ('c0', 3)):
        ss = [s for s in px['series'] if (s['kind'], s['p']) == (kind, p)]
        ns = [o['n'] for o in ss[0]['rows']][1:]
        P(f"**{kind} p={p}** (beta={ss[0]['beta']:.3f})\n")
        P('| beta_c | ' + ' | '.join(f'n={n}' for n in ns) + ' | err at max n (global / disk) |')
        P('|---|' + '---|' * (len(ns) + 1))
        for s in ss:
            P(f"| {s['beta_c']:.3f} | " + ' | '.join(f"{o['rate']:.2f} / {o['rate_diskc']:.2f}" for o in s['rows'][1:])
              + f" | {s['rows'][-1]['best']:.2e} / {s['rows'][-1]['best_diskc']:.2e} |")
        P('')
os_ = R('proxy_oscfit.json')
if os_:
    P('Fit E(n)^2 = n^{-2s}(a + b cos(2 tau ln n) + c sin(2 tau ln n)) of the disk error, n = 512 * 2^(k/4).\n')
    P('| space | p | beta_c | n range | fitted s | modulation | rel. residual | local rates (quarter doublings) |')
    P('|---|---|---|---|---|---|---|---|')
    for r in os_:
        f = r['fit_disk']
        P(f"| {r['kind']} | {r['p']} | {r['beta_c']:g} | {r['ns'][0]}-{r['ns'][-1]} | {f['s']:.3f} | "
          f"{f['modulation']:.2f} | {f['rel_resid']:.1e} | {', '.join(f'{x:.2f}' for x in r['rates_disk'])} |")
    P('')
if e2:
    P('Experiment 2 (compact).\n')
    P('| space | p | grading | beta | pred. | n max | err | rates (last 3) | err/best | best rates (last 3) | '
      'n^{2(p+1)} best_disk0^2 (last 4) |')
    P('|---|---|---|---|---|---|---|---|---|---|---|')
    for s in sorted(e2['series'], key=lambda s: (s['kind'], s['p'], s['beta'])):
        rows = s['rows']
        o = rows[-1]
        sc = [r['n'] ** (2 * (s['p'] + 1)) * r['best_disk0'] ** 2 for r in rows[-4:]]
        P(f"| {s['kind']} | {s['p']} | {s['label']} | {s['beta']:.3f} | {s['predicted_rate']:.3f} | {o['n']} | "
          f"{o['err']:.3e} | {', '.join(f'{r['rate_err']:.3f}' for r in rows[-3:])} | {o['ratio']:.3f} | "
          f"{', '.join(f'{r['rate_best']:.3f}' for r in rows[-3:])} | "
          f"{', '.join((f'{x:.4f}' if s['label'] != 'uniform' else f'{x:.3g}') for x in sc)} |")
    P('')
open(os.path.join(HERE, 'results', 'report_tables.md'), 'w').write('\n'.join(out) + '\n')
