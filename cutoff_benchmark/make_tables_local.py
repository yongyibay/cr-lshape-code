#!/usr/bin/env python
"""Tables of the cutoff benchmark on the locally graded meshes (results_cutoff_local.json), next to the power-mesh
runs at the same beta (results_cutoff.json, labels crit and super).

    table_cutoff_local.tex       : largest n of every series, locally graded (t* = 1/4) and power mesh: p, n, mesh,
                                   beta, error, ratio error/best approximation, rate log2(e_{n/2}/e_n),
                                   r_pred = min(sigma beta, p+1), reliability test value
                                   ||omega_h - omega_h^pert|| / ||omega - omega_h||, maximal aspect ratio alpha
    table_cutoff_local_full.tex  : all n of the locally graded series: error, best approximation, ratio, rate, rate of
                                   the best approximation, rate of the error on the disk r < 1/4, reliability test
                                   value, alpha
    summary_cutoff_local.json    : the numbers of both tables, rates of the last two doublings, run times, peak memory
alpha = max over the cells of max(h_x/h_y, h_y/h_x) = max h / min h of the univariate breakpoints (recomputed here
from the breakpoints for both mesh families and compared with the value aspect_max stored by run_case).
Run: python make_tables_local.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RL = json.load(open(os.path.join(HERE, 'results_cutoff_local.json')))
RP = json.load(open(os.path.join(HERE, 'results_cutoff.json')))
SIGMA = RP['meta']['sigma']
ORDER = {'crit_local_t0.25': 0, 'super_local_t0.25': 1}
LOC = sorted(RL['series'], key=lambda s: (s['p'], ORDER[s['label']]))
POW = {(s['p'], s['label']): s for s in RP['series'] if s['label'] in ('crit', 'super')}
PARTNER = {'crit_local_t0.25': 'crit', 'super_local_t0.25': 'super'}


def half_bp_local(n, beta, ts):
    s = np.arange(n + 1) / n
    ss = beta * ts / (1 - ts + beta * ts)
    t = np.where(s <= ss, ts * ss ** (-beta) * s ** beta, ts + (1 - ts) * (s - ss) / (1 - ss))
    t[0], t[-1] = 0.0, 1.0
    return t


def alpha(t):
    h = np.diff(np.concatenate([-t[::-1], t[1:]]))
    return float(h.max() / h.min())


def e(x):
    m, ex = f'{x:.2e}'.split('e')
    return f'${m}\\mathrm{{e}}{{{int(ex)}}}$'


def e1(x):
    m, ex = f'{x:.1e}'.split('e')
    return f'${m}\\mathrm{{e}}{{{int(ex)}}}$'


def fr(x, d=2):
    return '--' if x is None else f'{x:.{d}f}'


summ = dict(description=__doc__, sigma=SIGMA, largest_n=[], series=[])
chk = []
for s in LOC:
    for r in s['rows']:
        a = alpha(half_bp_local(r['n'], s['beta'], s['tstar']))
        chk.append(abs(a - r['aspect_bp']) / a)
        chk.append(abs(a - r['aspect_max']) / a)
for s in POW.values():
    for r in s['rows']:
        a = alpha((np.arange(r['n'] + 1) / r['n']) ** s['beta'])
        chk.append(abs(a - r['aspect_max']) / a)
summ['max_rel_dev_alpha_recomputed_vs_stored'] = max(chk)


def last_rates(rows, key='rate_err'):
    return [rows[-2].get(key), rows[-1].get(key)]


# ---------------------------------------------------------------------------------------- table (a)
L = [r'\begin{tabular}{@{}rrlrrrrrrr@{}}', r'\toprule',
     r'$p$ & $n$ & mesh & $\beta$ & error & ratio & rate & $r_{\mathrm{pred}}$ & rel.\ test & $\alpha$ \\', r'\midrule']
prev_p = None
for s in LOC:
    sp = POW[(s['p'], PARTNER[s['label']])]
    first = s['p'] != prev_p
    if first and prev_p is not None:
        L.append(r'\addlinespace')
    for k, (mesh, ss) in enumerate((('local', s), ('power', sp))):
        r = ss['rows'][-1]
        tstar = ss.get('tstar')
        a = (alpha(half_bp_local(r['n'], ss['beta'], tstar)) if mesh == 'local'
             else alpha((np.arange(r['n'] + 1) / r['n']) ** ss['beta']))
        if first and k == 0:
            n_group = r['n']
        lead = f"{s['p'] if (first and k == 0) else ' '} & {r['n'] if (first and k == 0) or r['n'] != n_group else ' '}"
        L.append(f"{lead} & {mesh} & {ss['beta']:.2f} & {e(r['err'])} & {r['ratio']:.2f} & {fr(r.get('rate_err'))} & "
                 f"{ss['predicted_rate']:.2f} & {e1(r['num_unc_over_err'])} & {e1(a)} \\\\")
        summ['largest_n'].append(dict(p=s['p'], n=r['n'], mesh=mesh, label=ss['label'], beta=ss['beta'], tstar=tstar,
                                      err=r['err'], best=r['best'], ratio=r['ratio'], rate=r.get('rate_err'),
                                      rates_last_two_doublings=last_rates(ss['rows']),
                                      rate_best=r.get('rate_best'), rate_disk=r.get('rate_err_disk'),
                                      rates_disk_last_two=last_rates(ss['rows'], 'rate_err_disk'),
                                      err_disk=r['err_disk'], disk_fraction_sq=(r['err_disk'] / r['err']) ** 2,
                                      predicted_rate=ss['predicted_rate'], reliability=r['num_unc_over_err'],
                                      aspect=a, sec=r['sec'], maxrss_MB=r['maxrss_MB']))
    prev_p = s['p']
L += [r'\bottomrule', r'\end{tabular}']
for s in LOC:
    nmax = {1: 256, 2: 128, 3: 64}[s['p']]
    if s['rows'][-1]['n'] != nmax:
        print(f"note: p={s['p']} {s['label']} ends at n={s['rows'][-1]['n']} < {nmax}")
open(os.path.join(HERE, 'table_cutoff_local.tex'), 'w').write('\n'.join(L) + '\n')

# ---------------------------------------------------------------------------------------- table (b)
L = [r'\begin{tabular}{@{}rrrrrrrrrrr@{}}', r'\toprule',
     r'$p$ & $\beta$ & $n$ & $\norm{\omega-\omega_h}$ & $\inf_v\norm{\omega-v}$ & ratio & rate & rate (best) & '
     r'rate (disk) & rel.\ test & $\alpha$ \\', r'\midrule']
for i, s in enumerate(LOC):
    if i:
        L.append(r'\addlinespace')
    bstr = f"{s['beta']:.2f}"
    for j, r in enumerate(s['rows']):
        L.append(f"{s['p'] if j == 0 else ' '} & {bstr if j == 0 else ' '} & "
                 f"{r['n']} & {e(r['err'])} & {e(r['best'])} & {r['ratio']:.3f} & {fr(r.get('rate_err'))} & "
                 f"{fr(r.get('rate_best'))} & {fr(r.get('rate_err_disk'))} & {e1(r['num_unc_over_err'])} & "
                 f"{e1(r['aspect_bp'])} \\\\")
    summ['series'].append(dict(p=s['p'], label=s['label'], beta=s['beta'], tstar=s['tstar'],
                               predicted_rate=s['predicted_rate'],
                               rows=[{k: r.get(k) for k in ('n', 'nV', 'err', 'best', 'ratio', 'err_disk', 'best_disk',
                                                            'rate_err', 'rate_best', 'rate_err_disk', 'rate_best_disk',
                                                            'num_unc_over_err', 'pert_rel_diff', 'aspect_bp', 'h_min',
                                                            'h_max', 'sec', 'maxrss_MB')} for r in s['rows']]))
L += [r'\bottomrule', r'\end{tabular}']
open(os.path.join(HERE, 'table_cutoff_local_full.tex'), 'w').write('\n'.join(L) + '\n')

summ['total_sec_local'] = sum(r['sec'] for s in LOC for r in s['rows'])
summ['max_rss_MB_local'] = max(r['maxrss_MB'] for s in LOC for r in s['rows'])
json.dump(summ, open(os.path.join(HERE, 'summary_cutoff_local.json'), 'w'), indent=1)

# ---------------------------------------------------------------------------------------- text summary
for s in LOC:
    print(f"\np={s['p']} {s['label']} beta={s['beta']:.4f} t*={s['tstar']} r_pred={s['predicted_rate']:.3f}")
    for r in s['rows']:
        print(f"  n={r['n']:4d} err={r['err']:.4e} best={r['best']:.4e} ratio={r['ratio']:.3f} "
              f"rate={r.get('rate_err', float('nan')):.3f} best_rate={r.get('rate_best', float('nan')):.3f} "
              f"disk={r['err_disk']:.3e} disk_rate={r.get('rate_err_disk', float('nan')):.3f} "
              f"unc/err={r['num_unc_over_err']:.1e} alpha={r['aspect_bp']:.2e} {r['sec']:.0f}s {r['maxrss_MB']:.0f}MB")
print('\nlargest n, locally graded vs power mesh:')
for x in summ['largest_n']:
    print(f"  p={x['p']} n={x['n']} {x['mesh']:5s} beta={x['beta']:.3f} err={x['err']:.4e} ratio={x['ratio']:.3f} "
          f"rates(last two)={x['rates_last_two_doublings'][0]:.3f},{x['rates_last_two_doublings'][1]:.3f} "
          f"disk rates={x['rates_disk_last_two'][0]:.3f},{x['rates_disk_last_two'][1]:.3f} "
          f"r_pred={x['predicted_rate']:.2f} rel={x['reliability']:.1e} alpha={x['aspect']:.2e} "
          f"disk share of err^2={x['disk_fraction_sq']:.3f}")
print('\nmax rel. deviation alpha recomputed vs stored:', summ['max_rel_dev_alpha_recomputed_vs_stored'])
print('total run time local [s]:', summ['total_sec_local'], ' max ru_maxrss [MB]:', summ['max_rss_MB_local'])
