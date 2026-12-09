"""Compact LaTeX table for the paragraph "A singular convex corner and the second exponent".

Reads only ../convex_corner/results/{exp1_main,exp2_main,proxy_tensor,proxy_oscfit}.json and writes
  convex_table.tex            booktabs table (footnotesize, 7 data rows)
  convex_table_sources.json   every printed number with file, selector, field and unrounded value
"""
import json
import os

from common import (F_EXP1, F_EXP2, F_OSC, F_PROXY, HERE, find_series, fix, load, rel, row_at,
                    sci_tex)

exp1 = load(F_EXP1)
exp2 = load(F_EXP2)
proxy = load(F_PROXY)
osc = load(F_OSC)
kappa = exp1['meta']['kappa']
lam2 = exp2['meta']['lam2']

src = []          # provenance records


def rec(name, value, printed, file, selector, field):
    src.append(dict(quantity=name, value=value, printed=printed, file=rel(file),
                    selector=selector, field=field))
    return printed


# ------------------------------------------------------------------ panel (a): convex corner
rows_a = []
for kind, p in [('cmax0', 2), ('cmax0', 3), ('c0', 2), ('c0', 3)]:
    tag = '%s p=%d' % (kind, p)
    cells = []
    # local rate of the L2 best approximation of the added (convex) term on B((-1,-1),1/4), largest n
    for bc in (1.0, 2.0):
        s = find_series(proxy['series'], kind, p, beta_c=bc)
        r = s['rows'][-1]
        cells.append(rec('%s beta_c=%g disk rate (proxy) n=%d' % (tag, bc, r['n']), r['rate_diskc'],
                         fix(r['rate_diskc']), F_PROXY,
                         'series kind=%s p=%d beta_c=%g, row n=%d' % (kind, p, bc, r['n']), 'rate_diskc'))
        nB = r['n']
    # oscillation-corrected exponent (p=2 only; p=3 fit underdetermined)
    f = [o for o in osc if o['kind'] == kind and o['p'] == p and abs(o['beta_c'] - 1) < 1e-9]
    if p == 2 and f:
        s_fit = f[0]['fit_disk']['s']
        cells.append(rec('%s beta_c=1 fitted disk exponent' % tag, s_fit, fix(s_fit), F_OSC,
                         'entry kind=%s p=%d beta_c=1 (ns %d..%d)' % (kind, p, f[0]['ns'][0], f[0]['ns'][-1]),
                         'fit_disk.s'))
    else:
        cells.append('---')
    # global CR error at the largest n of the CR runs (256 for the C^{p-1} splines)
    e = {}
    for bc in (1.0, 2.0):
        s = find_series(exp1['series'], kind, p, beta_c=bc)
        r = s['rows'][-1]
        assert r['reliable']
        nG = r['n']
        e[bc] = r['err']
        cells.append(rec('%s beta_c=%g CR err n=%d' % (tag, bc, nG), r['err'], sci_tex(r['err']), F_EXP1,
                         'series kind=%s p=%d beta_c=%g, row n=%d' % (kind, p, bc, nG), 'err'))
    ratio = e[1.0] / e[2.0]
    cells.append(rec('%s err ratio beta_c=1/2 n=%d' % (tag, nG), ratio, fix(ratio), F_EXP1,
                     'quotient of the two err values above', 'err/err'))
    rows_a.append(dict(kind=kind, p=p, nB=nB, nG=nG, cells=cells))

# ------------------------------------------------------------------ panel (b): psi = S_2 b
rows_b = []
for kind, p in [('c0', 1), ('c0', 2), ('cmax0', 2)]:
    tag = '%s p=%d' % (kind, p)
    cells = []
    for lab in ('uniform', 'crit', 'super'):
        s = find_series(exp2['series'], kind, p, label=lab)
        r = s['rows'][-1]
        assert r['reliable']
        cells.append(rec('%s S2 %s rate n=%d' % (tag, lab, r['n']), r['rate_err'], fix(r['rate_err']), F_EXP2,
                         'series kind=%s p=%d label=%s, row n=%d' % (kind, p, lab, r['n']), 'rate_err')
                     + ('$^{%d}$' % r['n']))
        if lab == 'crit':
            beta_crit = s['beta']
    # disk part n^{2(p+1)} best_disk0^2: increase per doubling at the last step (crit), last value (super)
    for lab in ('crit', 'super'):
        s = find_series(exp2['series'], kind, p, label=lab)
        r1, r0 = s['rows'][-1], s['rows'][-2]
        q = lambda r: r['n'] ** (2 * (p + 1)) * r['best_disk0'] ** 2
        if lab == 'crit':
            inc = q(r1) - q(r0)
            cells.append(rec('%s S2 crit disk part increase n=%d->%d' % (tag, r0['n'], r1['n']), inc,
                             '%.4f' % inc, F_EXP2, 'series kind=%s p=%d label=crit, rows n=%d,%d'
                             % (kind, p, r0['n'], r1['n']), 'n^(2(p+1)) best_disk0^2 (difference)'))
        else:
            inc = q(r1) - q(r0)
            cells.append(rec('%s S2 super disk part increase n=%d->%d' % (tag, r0['n'], r1['n']), inc,
                             ('$-$%.4f' % -inc) if inc < 0 else '%.4f' % inc, F_EXP2,
                             'series kind=%s p=%d label=super, rows n=%d,%d' % (kind, p, r0['n'], r1['n']),
                             'n^(2(p+1)) best_disk0^2 (difference)'))
    rows_b.append(dict(kind=kind, p=p, beta_crit=beta_crit, cells=cells))


def sp(kind, p):
    return '$C^0Q_%d$' % p if kind == 'c0' else '$C^{%d}$, $C^0$ at $0$' % (p - 1)


L = []
L.append('\\begin{table}[tbhp]')
L.append('\\footnotesize')
L.append('\\caption{(a) Convex-corner test, $\\beta=1.25(p+1)/\\sigma$. Columns 3--5: observed local rate of the $L^2$ '
         'projection error of the added corner term on the disk of radius $1/4$ about $(-1,-1)$, between $n/2$ and '
         '$n=2048$ ($C^{p-1}$) or $n=1024$ ($C^0Q_p$), and for $\\beta_c=1$ the exponent with the log-periodic '
         'modulation fitted out (from $n=512$ on); predicted: $\\min(\\kappa\\beta_c,p+1)$, that is, '
         '$\\kappa=%.2f$ for $\\beta_c=1$ and $p+1$ for $\\beta_c=2$. Columns 6--9: global Ciarlet--Raviart error '
         '$\\norm{\\omega-\\omega_h}$ at the largest $n$ computed and the quotient of the errors for $\\beta_c=1$ and '
         '$\\beta_c=2$. (b) $\\psi=S_2b$: observed rates $\\log_2(e_{n/2}/e_n)$ on uniform meshes, at the threshold '
         '$\\beta=(p+1)/\\lambda_2$ and at $1.25(p+1)/\\lambda_2$ (superscript: $n$), and the increase of the disk part '
         '$n^{2(p+1)}\\norm{\\omega-\\PV\\omega}_{L^2(B)}^2$, $B=\\{r<1/4\\}$, from $n/2$ to $n$ at the largest $n$; '
         'predicted rates $\\min(\\lambda_2\\beta,p+1)$ with $\\lambda_2=%.4f$.}\\label{tab:convex}' % (kappa, lam2))
L.append('\\centering')
L.append('\\setlength{\\tabcolsep}{4pt}')
L.append('\\begin{tabular}{@{}llrrrrrrr@{}}')
L.append('\\toprule')
L.append('\\multicolumn{9}{@{}l}{(a) singular convex corner} \\\\')
L.append(' & & \\multicolumn{3}{c}{local rate on the disk} & & \\multicolumn{3}{c}{global error} \\\\')
L.append('\\cmidrule(lr){3-5}\\cmidrule(l){7-9}')
L.append('space & $p$ & $\\beta_c=1$ & $\\beta_c=2$ & fit, $\\beta_c=1$ & $n$ & $\\beta_c=1$ & $\\beta_c=2$ & quotient \\\\')
L.append('\\midrule')
for r in rows_a:
    c = r['cells']
    L.append('%s & %d & %s & %s & %s & %d & %s & %s & %s \\\\' % (sp(r['kind'], r['p']), r['p'], c[0], c[1], c[2],
                                                                r['nG'], c[3], c[4], c[5]))
L.append('\\midrule')
L.append('\\multicolumn{9}{@{}l}{(b) $\\psi=S_2b$} \\\\')
L.append(' & & \\multicolumn{3}{c}{observed rate} & & \\multicolumn{2}{c}{disk part, increase} & \\\\')
L.append('\\cmidrule(lr){3-5}\\cmidrule(lr){7-8}')
L.append('space & $p$ & uniform & threshold & $1.25\\times$ & $(p+1)/\\lambda_2$ & threshold & $1.25\\times$ & \\\\')
L.append('\\midrule')
for r in rows_b:
    c = r['cells']
    L.append('%s & %d & %s & %s & %s & %.2f & %s & %s & \\\\' % (sp(r['kind'], r['p']), r['p'], c[0], c[1], c[2],
                                                              r['beta_crit'], c[3], c[4]))
L.append('\\bottomrule')
L.append('\\end{tabular}')
L.append('\\end{table}')

with open(os.path.join(HERE, 'convex_table.tex'), 'w') as fh:
    fh.write('\n'.join(L) + '\n')
with open(os.path.join(HERE, 'convex_table_sources.json'), 'w') as fh:
    json.dump(dict(kappa=kappa, lam2=lam2, sources=src), fh, indent=1)
print('\n'.join(L))
for s in src:
    print('%-55s %-14s %.6g  [%s :: %s :: %s]' % (s['quantity'], s['printed'], s['value'], s['file'], s['selector'],
                                                  s['field']))
