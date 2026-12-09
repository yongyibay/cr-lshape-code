#!/usr/bin/env python
"""Tables and the critical-grading diagnostic of the cutoff benchmark from results_cutoff.json.

    table_cutoff.tex       : largest n of every series (p, n, beta, error, ratio error/best approximation, rate,
                             r_pred = min(sigma beta, p+1)); booktabs, style of ../main_numerics/table_rework_errors.tex
    table_cutoff_full.tex  : all n of every series (error, best approximation, ratio, rate, rate of the best
                             approximation, reliability test value ||omega_h - omega_h^pert|| / ||omega - omega_h||);
                             split by degree into table_cutoff_full_p1.tex and table_cutoff_full_p23.tex
    log_diagnostic.json    : at beta = (p+1)/sigma and 1.25 (p+1)/sigma: n^{2(p+1)} ||omega - omega_h||^2,
                             n^{2(p+1)} inf ||omega - v||^2 (global and on the disk r < 1/4) and their increments per
                             doubling of n; least-squares fit A = a + b ln n over n >= 16
Run: python make_tables.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, 'results_cutoff.json')))
SIGMA = R['meta']['sigma']
ORDER = {'uniform': 0, 'beta2': 1, 'crit': 2, 'super': 3}
SER = sorted(R['series'], key=lambda s: (s['p'], ORDER[s['label']]))


def e(x):
    m, ex = f'{x:.2e}'.split('e')
    return f'${m}\\mathrm{{e}}{{{int(ex)}}}$'


def fr(x, d=2):
    return '--' if x is None else f'{x:.{d}f}'


# ---------------------------------------------------------------------------------------- table (a)
L = [r'\begin{tabular}{@{}rrrrrrr@{}}', r'\toprule',
     r' & & & \multicolumn{3}{c}{$\norm{\omega-\omega_h}$} & \\', r'\cmidrule(lr){4-6}',
     r'$p$ & $n$ & $\beta$ & error & ratio & rate & $r_{\mathrm{pred}}$ \\', r'\midrule']
prev_p = None
for s in SER:
    r = s['rows'][-1]
    first = s['p'] != prev_p
    if first and prev_p is not None:
        L.append(r'\addlinespace')
    L.append(f"{s['p'] if first else ' '} & {r['n'] if first else '    ':<4}& {s['beta']:.2f} & {e(r['err'])} & "
             f"{r['ratio']:.2f} & {fr(r.get('rate_err'))} & {s['predicted_rate']:.2f} \\\\")
    prev_p = s['p']
L += [r'\bottomrule', r'\end{tabular}']
# the largest n differs within a p group only if a series stopped early; mark it then
for s in SER:
    nmax = max(x['rows'][-1]['n'] for x in SER if x['p'] == s['p'])
    if s['rows'][-1]['n'] != nmax:
        print(f"note: p={s['p']} {s['label']} ends at n={s['rows'][-1]['n']} < {nmax}")
open(os.path.join(HERE, 'table_cutoff.tex'), 'w').write('\n'.join(L) + '\n')

# ---------------------------------------------------------------------------------------- table (b)
HEAD = [r'\begin{tabular}{@{}rrrrrrrrr@{}}', r'\toprule',
        r'$p$ & $\beta$ & $n$ & $\norm{\omega-\omega_h}$ & $\inf_v\norm{\omega-v}$ & ratio & rate & rate (best) & '
        r'rel.\ test \\', r'\midrule']


def full_table(series):
    L = list(HEAD)
    for i, s in enumerate(series):
        if i:
            L.append(r'\addlinespace')
        bstr = f"{s['beta']:.2f}"
        for j, r in enumerate(s['rows']):
            L.append(f"{s['p'] if j == 0 else ' '} & {bstr if j == 0 else ' '} & "
                     f"{r['n']} & {e(r['err'])} & {e(r['best'])} & {r['ratio']:.3f} & {fr(r.get('rate_err'))} & "
                     f"{fr(r.get('rate_best'))} & {e(r['num_unc_over_err'])} \\\\")
    return '\n'.join(L + [r'\bottomrule', r'\end{tabular}']) + '\n'


open(os.path.join(HERE, 'table_cutoff_full.tex'), 'w').write(full_table(SER))
# the same split by degree, each part fitting on one page of the supplement
open(os.path.join(HERE, 'table_cutoff_full_p1.tex'), 'w').write(full_table([s for s in SER if s['p'] == 1]))
open(os.path.join(HERE, 'table_cutoff_full_p23.tex'), 'w').write(full_table([s for s in SER if s['p'] > 1]))

# ---------------------------------------------------------------------------------------- diagnostic (c)
diag = dict(description='A_n = n^{2(p+1)} ||omega - omega_h||^2, B_n = n^{2(p+1)} inf_v ||omega - v||^2 (L2 projection '
                        'onto V_h), *_disk the same over the disk r < 1/4 (part of the same discrete functions); '
                        'inc_* = value at n minus value at n/2; rel_inc_* = inc / value at n. At critical grading '
                        'the theory predicts ||omega - omega_h|| ~ n^{-(p+1)} sqrt(log n), i.e. A_n ~ a + b ln n with '
                        'roughly constant positive increments b ln 2; at 1.25 (p+1)/sigma the increments should '
                        'tend to 0. fit: least squares A_n = a + b ln n over n >= 16.',
            sigma=SIGMA, series=[])
for s in SER:
    if s['label'] not in ('crit', 'super'):
        continue
    p = s['p']
    k = 2 * (p + 1)
    rows = []
    for r in s['rows']:
        n = r['n']
        rows.append(dict(n=n, A=n ** k * r['err'] ** 2, B=n ** k * r['best'] ** 2, A_disk=n ** k * r['err_disk'] ** 2,
                         B_disk=n ** k * r['best_disk'] ** 2, err=r['err'], best=r['best'], err_disk=r['err_disk'],
                         best_disk=r['best_disk'], num_unc_over_err=r['num_unc_over_err']))
    for a, c in zip(rows[:-1], rows[1:]):
        for key in ('A', 'B', 'A_disk', 'B_disk'):
            c['inc_' + key] = c[key] - a[key]
            c['rel_inc_' + key] = (c[key] - a[key]) / c[key]
    fit = {}
    good = [r for r in rows if r['n'] >= 16]
    if len(good) >= 3:
        ln = np.log([r['n'] for r in good])
        Mx = np.vstack([np.ones_like(ln), ln]).T
        for key in ('A', 'B', 'A_disk', 'B_disk'):
            co = np.linalg.lstsq(Mx, np.array([r[key] for r in good]), rcond=None)[0]
            fit[key] = dict(a=float(co[0]), b=float(co[1]), b_ln2=float(co[1] * np.log(2)))
        fit['n_used'] = [r['n'] for r in good]
    diag['series'].append(dict(p=p, label=s['label'], beta=s['beta'], rows=rows, fit=fit))
json.dump(diag, open(os.path.join(HERE, 'log_diagnostic.json'), 'w'), indent=1)

# ---------------------------------------------------------------------------------------- text summary
for s in SER:
    print(f"\np={s['p']} {s['label']} beta={s['beta']:.4f} r_pred={s['predicted_rate']:.3f}")
    for r in s['rows']:
        print(f"  n={r['n']:4d} err={r['err']:.4e} best={r['best']:.4e} ratio={r['ratio']:.3f} "
              f"rate={r.get('rate_err', float('nan')):.3f} best_rate={r.get('rate_best', float('nan')):.3f} "
              f"disk={r['err_disk']:.3e} disk_rate={r.get('rate_err_disk', float('nan')):.3f} "
              f"unc/err={r['num_unc_over_err']:.1e} {r['sec']:.0f}s {r['maxrss_MB']:.0f}MB")
for d in diag['series']:
    print(f"\nlog diagnostic p={d['p']} {d['label']}:")
    for r in d['rows']:
        print(f"  n={r['n']:4d} A={r['A']:.4e} inc={r.get('inc_A', float('nan')):+.3e} | B={r['B']:.4e} "
              f"inc={r.get('inc_B', float('nan')):+.3e} | A_disk={r['A_disk']:.4e} inc={r.get('inc_A_disk', float('nan')):+.3e}"
              f" | B_disk={r['B_disk']:.4e} inc={r.get('inc_B_disk', float('nan')):+.3e}")
    if d['fit']:
        print('  fit A = a + b ln n (n>=16):', {k: v for k, v in d['fit'].items()})
print('\ntotal run time [s]:', sum(r['sec'] for s in SER for r in s['rows']))
