"""Supplementary tables of every run in ../main_numerics/results_main.json, and the data of SM2.1 (results for p = 3).

Writes
  supp_table_main.tex     one booktabs table per space (5 tables), all beta and all n = 4..256
  supp_table_main.json    the unrounded values behind every printed entry
  p3_checks.json          p = 3 rates of err and of best; C^0Q_3 ratios at every n
"""
import json
import os

from common import (F_MAIN, HERE, LABEL_ORDER, REL_TOL, fix, load, main_series, rate, rel, reliable,
                    sci_tex, sci_tex_short)

series = main_series()
sigma = load(F_MAIN)['meta']['sigma']
LABEL_TEX = {'uniform': 'uniform', 'beta2': '$\\beta=2$', 'crit': 'critical', 'super': 'supercritical'}

SPACES = [('c0', 1), ('c0', 2), ('c0', 3), ('cmax0', 2), ('cmax0', 3)]
out_json = []
L = []
for kind, p in SPACES:
    ss = sorted([s for s in series if s['kind'] == kind and s['p'] == p], key=lambda s: LABEL_ORDER.index(s['label']))
    name = ('$C^0Q_%d$' % p) if kind == 'c0' else ('splines of degree %d, $C^{%d}$ except $C^0$ at $0$' % (p, p - 1))
    L.append('\\begin{table}[tbhp]')
    L.append('\\footnotesize')
    L.append('\\caption{All computed results for %s: number $\\dim V_h$ of degrees of freedom, error '
             '$e_n=\\norm{\\omega-\\omega_h}$, best approximation $b_n=\\inf_{v\\in V_h}\\norm{\\omega-v}$, their '
             'quotient, observed rates $\\log_2(e_{n/2}/e_n)$ and $\\log_2(b_{n/2}/b_n)$, and the reliability test '
             '(change of $\\omega_h$ under random relative perturbations of size $10^{-15}$ of all double-precision '
             'data, divided by $e_n$). Rows marked n.r.\\ failed the test (change $\\ge1\\%%$ of $e_n$); their $e_n$, '
             'quotient and rate of $e_n$ (in parentheses) are not reliable; $b_n$ does not depend on $\\omega_h$ and is '
             'not covered by the test. Predicted rate: '
             '$\\min(\\sigma\\beta,p+1)$.}\\label{tab:supp-%s-p%d}' % (name, kind, p))
    L.append('\\centering')
    L.append('\\setlength{\\tabcolsep}{4pt}')
    L.append('\\begin{tabular}{@{}lrrrrrrrrl@{}}')
    L.append('\\toprule')
    L.append('grading & $n$ & $\\dim V_h$ & $e_n$ & $b_n$ & $e_n/b_n$ & rate $e$ & rate $b$ & test & \\\\')
    L.append('\\midrule')
    for k, s in enumerate(ss):
        if k:
            L.append('\\addlinespace')
        pred = min(sigma * s['beta'], p + 1)
        first = True
        prev = None
        for r in s['rows']:
            ok = reliable(r)
            ok_prev = prev is None or reliable(prev)
            re_ = rate(prev['err'], r['err']) if prev else None
            rb_ = rate(prev['best'], r['best']) if prev else None
            # consistency with the stored rate fields
            if prev:
                assert abs(re_ - r['rate_err']) < 1e-12 and abs(rb_ - r['rate_best']) < 1e-12
            par = (lambda t: '(' + t + ')') if not ok else (lambda t: t)
            par_r = (lambda t: '(' + t + ')') if not (ok and ok_prev) else (lambda t: t)
            if first:
                gl = LABEL_TEX[s['label']]
            elif r is s['rows'][1]:
                gl = ('$\\beta=%.2f$' % s['beta']) if s['label'] in ('crit', 'super') else \
                    ('$r_{\\mathrm{pred}}=%.2f$' % pred)
            elif r is s['rows'][2] and s['label'] in ('crit', 'super'):
                gl = '$r_{\\mathrm{pred}}=%.2f$' % pred
            else:
                gl = ''
            L.append('%s & %d & %d & %s & %s & %s & %s & %s & %s & %s \\\\' % (
                gl, r['n'], r['nV'], par(sci_tex(r['err'])), sci_tex(r['best']), par('%.3f' % r['ratio']),
                par_r(fix(re_)) if prev else '---', fix(rb_) if prev else '---',
                sci_tex_short(r['num_unc_over_err']), '' if ok else 'n.r.'))
            out_json.append(dict(kind=kind, p=p, label=s['label'], beta=s['beta'], n=r['n'], nV=r['nV'],
                                 err=r['err'], best=r['best'], ratio=r['ratio'], rate_err=re_, rate_best=rb_,
                                 num_unc_over_err=r['num_unc_over_err'], reliable=ok,
                                 aspect_max=r['aspect_max'], cond_G=r['pert_cond_G']))
            first = False
            prev = r
    L.append('\\bottomrule')
    L.append('\\end{tabular}')
    L.append('\\end{table}')
    L.append('')

with open(os.path.join(HERE, 'supp_table_main.tex'), 'w') as fh:
    fh.write('\n'.join(L) + '\n')
with open(os.path.join(HERE, 'supp_table_main.json'), 'w') as fh:
    json.dump(dict(source=rel(F_MAIN), reliability_threshold=REL_TOL, rows=out_json), fh, indent=1)

# ------------------------------------------------------------------ results for p = 3 (SM2.1)
ans = dict(source=rel(F_MAIN), p3_rates=[], c0q3_ratios=[])
print('Q1: p = 3, strong grading: observed rates of err and best')
for kind in ('c0', 'cmax0'):
    for lab in ('crit', 'super'):
        s = [x for x in series if x['kind'] == kind and x['p'] == 3 and x['label'] == lab][0]
        rows = []
        for a, b in zip(s['rows'][:-1], s['rows'][1:]):
            rows.append(dict(n=b['n'], rate_err=rate(a['err'], b['err']), rate_best=rate(a['best'], b['best']),
                             ratio=b['ratio'], reliable_n=reliable(b), reliable_n_half=reliable(a),
                             ratio_term=rate(a['ratio'], b['ratio'])))
        ans['p3_rates'].append(dict(kind=kind, label=lab, beta=s['beta'], rows=rows))
        print('  %s %s beta=%.2f' % (kind, lab, s['beta']))
        for x in rows:
            print('    n=%4d  rate err %.4f  rate best %.4f  log2(ratio_{n/2}/ratio_n) %+.4f  ratio %.4f  %s' % (
                x['n'], x['rate_err'], x['rate_best'], x['ratio_term'], x['ratio'],
                '' if x['reliable_n'] and x['reliable_n_half'] else 'err n.r.'))
print('Q2: C^0Q_3 ratios err/best at every n')
for lab in ('uniform', 'beta2', 'crit', 'super'):
    s = [x for x in series if x['kind'] == 'c0' and x['p'] == 3 and x['label'] == lab][0]
    rr = [(r['n'], r['ratio']) for r in s['rows']]
    inc = [b[1] - a[1] for a, b in zip(rr[:-1], rr[1:])]
    ans['c0q3_ratios'].append(dict(label=lab, beta=s['beta'], ratios=rr, increments=inc))
    print('  %-8s ' % lab + '  '.join('n=%d: %.4f' % x for x in rr) + '   increments ' +
          ' '.join('%+.4f' % d for d in inc))
with open(os.path.join(HERE, 'p3_checks.json'), 'w') as fh:
    json.dump(ans, fh, indent=1)
