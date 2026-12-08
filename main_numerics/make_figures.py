#!/usr/bin/env python
"""Figures and LaTeX table from results_main.json (written by cr_lshape_numerics.py main).

Run: python main_numerics/make_figures.py
Outputs: ../figures/cr_lshape_c0.pdf, ../figures/cr_lshape_cmax0.pdf, table_cr_lshape.tex (this directory).
Grayscale-safe: series are distinguished by marker and line style (and gray level); every panel has a legend.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, '..', 'figures')
R = json.load(open(os.path.join(HERE, 'results_main.json')))
SIGMA = R['meta']['sigma']
UNC_MAX = 0.01            # a row is plotted/tabulated only if numerical uncertainty / error < 1 %

plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 8, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'lines.linewidth': 1.0, 'axes.linewidth': 0.8, 'font.family': 'serif',
                     'mathtext.fontset': 'cm', 'pdf.fonttype': 42})
STYLE = {'uniform': dict(marker='o', ls='-', color='0.0', mfc='white'),
         'beta2': dict(marker='s', ls='--', color='0.35', mfc='white'),
         'crit': dict(marker='^', ls='-', color='0.0', mfc='0.0'),
         'super': dict(marker='D', ls=':', color='0.45', mfc='0.45')}
LABEL = {'uniform': r'$\beta=1$', 'beta2': r'$\beta=2$', 'crit': r'$\beta=(p+1)/\sigma$',
         'super': r'$\beta=1.25(p+1)/\sigma$'}


def series(kind, p):
    return {s['label']: s for s in R['series'] if s['kind'] == kind and s['p'] == p}


def good(r):
    return r.get('num_unc_over_err', 0.0) < UNC_MAX


def ref_slope(ax, slope, n0, n1, y0, text, below=True):
    ns = np.array([n0, n1])
    ax.plot(ns, y0 * (ns / n0) ** (-slope), color='0.55', lw=1.0, ls='-.')
    if below:   # below-left of the middle of the (descending) line, i.e. away from the data above it
        nm = np.sqrt(n0 * n1)
        ax.text(nm / 1.15, y0 * (nm / n0) ** (-slope) / 1.8, text, fontsize=8, ha='right', va='top', color='0.25')
    else:       # above the middle of the line
        nm = np.sqrt(n0 * n1)
        ax.text(nm, y0 * (nm / n0) ** (-slope) * 1.5, text, fontsize=8, ha='center', va='bottom', color='0.25')


def panel(ax, kind, p, title):
    ss = series(kind, p)
    if not ss:
        return
    allerr = []
    for lab in ('uniform', 'beta2', 'crit', 'super'):
        if lab not in ss:
            continue
        rows = [r for r in ss[lab]['rows'] if good(r)]
        n = np.array([r['n'] for r in rows])
        e = np.array([r['err'] for r in rows])
        allerr += list(e)
        st = STYLE[lab]
        ax.loglog(n, e, marker=st['marker'], ls=st['ls'], color=st['color'], mfc=st['mfc'], mec=st['color'],
                  ms=4, lw=1.0, label=LABEL[lab])
    nmax = max(r['n'] for s in ss.values() for r in s['rows'] if good(r))
    lo = min(allerr)
    # reference slopes: sigma above the beta=1 curve, p+1 below the lowest data point
    eu = {r['n']: r['err'] for r in ss['uniform']['rows']} if 'uniform' in ss else {}
    if 16 in eu:
        ref_slope(ax, SIGMA, 16, nmax, eu[16] * 2.5, r'slope $\sigma$', below=False)
    # slope p+1 below the last reliable point of the critically graded series
    cr = [r for r in ss.get('crit', {'rows': []})['rows'] if good(r)]
    n1, e1 = (cr[-1]['n'], cr[-1]['err']) if cr else (nmax, lo)
    ref_slope(ax, p + 1, n1 / 4, n1, e1 * 0.3 * 4 ** (p + 1), rf'slope ${p + 1}$')
    ax.set_xscale('log', base=2)
    ticks = [2 ** k for k in range(2, int(np.log2(nmax)) + 1)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(x) if (nmax < 256 or k % 2 == 0) else '' for k, x in enumerate(ticks)])
    ax.minorticks_off()
    ax.set_xlabel(r'$n$')
    ax.text(0.04, 0.04, title, transform=ax.transAxes, fontsize=8, ha='left', va='bottom',
            bbox=dict(facecolor='white', edgecolor='none', pad=0.5))


def figure(kind, ps, fname, titles):
    fig, axs = plt.subplots(1, len(ps), figsize=(5.125, 2.15), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, p, t in zip(axs, ps, titles):
        panel(ax, kind, p, t)
    ylo, yhi = axs[0].get_ylim()
    axs[0].set_ylim(ylo / 2.5, yhi)
    axs[0].set_ylabel(r'$\|\omega-\omega_h\|_{L^2(\Omega)}$')
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.53, 1.02), handlelength=2.4,
               columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6)
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def fmt_e(x):
    m, e = f'{x:.2e}'.split('e')
    return rf'{m}\mathrm{{e}}{{{int(e)}}}'


def table():
    """booktabs table; columns: p, beta, errors at n = 32..256, err/best and observed rate at the largest reliable n,
    predicted rate min(beta sigma, p+1).  'n.r.' = not reliable (num. uncertainty >= 1 % of the error), '---' = not run"""
    ns = [32, 64, 128, 256]
    nc = 2 + len(ns) + 3
    lines = [r'% numbers generated by cr_lshape_numerics.py (' + R['meta']['date'] + r').',
             r'% Columns: errors ||omega-omega_h||_{L^2(Omega)}; ratio = error / L^2 best approximation and rate =',
             r'% observed rate, both at the largest reliable n run; r_pred = min(beta sigma, p+1); --- = not run (size limit).',
             r'\begin{tabular}{@{}rr' + 'r' * len(ns) + r'rrr@{}}', r'\toprule',
             r'$p$ & $\beta$ & ' + ' & '.join(rf'$n={n}$' for n in ns) +
             r' & ratio & rate & $r_{\mathrm{pred}}$ \\', r'\midrule']
    for kind, kname in (('c0', r'$C^0Q_p$'), ('cmax0', r'$C^{p-1}$, $C^0$ at $0$ only')):
        if not any(series(kind, p) for p in (1, 2, 3)):
            continue
        lines.append(rf'\multicolumn{{{nc}}}{{@{{}}l}}{{{kname}}} \\')
        for p in (1, 2, 3):
            ss = series(kind, p)
            for lab in ('uniform', 'beta2', 'crit', 'super'):
                if lab not in ss:
                    continue
                s = ss[lab]
                byn = {r['n']: r for r in s['rows']}
                cells = []
                for n in ns:
                    r = byn.get(n)
                    cells.append('---' if r is None else (rf'${fmt_e(r["err"])}$' if good(r) else r'n.r.'))
                okrows = [r for r in s['rows'] if good(r) and 'rate_err' in r]
                rate = f"{okrows[-1]['rate_err']:.2f}" if okrows else '---'
                ratio = f"{okrows[-1]['ratio']:.2f}" if okrows else '---'
                lines.append(f"{p} & {s['beta']:.2f} & " + ' & '.join(cells) +
                             f" & {ratio} & {rate} & {s['predicted_rate']:.2f}" + r' \\')
            if ss:
                lines.append(r'\addlinespace')
    lines[-1] = r'\bottomrule'
    lines.append(r'\end{tabular}')
    open(os.path.join(HERE, 'table_cr_lshape.tex'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    os.makedirs(FIG, exist_ok=True)
    figure('c0', (1, 2, 3), 'cr_lshape_c0.pdf', [r'(a) $C^0Q_1$', r'(b) $C^0Q_2$', r'(c) $C^0Q_3$'])
    figure('cmax0', (2, 3), 'cr_lshape_cmax0.pdf', [r'(a) $p=2$', r'(b) $p=3$'])
    table()
    print('written', FIG, HERE)
