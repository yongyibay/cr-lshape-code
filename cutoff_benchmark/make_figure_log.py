#!/usr/bin/env python
"""Figure of the critical-grading logarithm test for both manufactured solutions.

For C^0 Q_p, p = 1, 2, 3, and the gradings beta = (p+1)/sigma (critical) and 1.25 (p+1)/sigma (supercritical):
    Q_glob(n) = n^{2(p+1)} ||omega - omega_h||^2_{L^2(Omega)},
    Q_disk(n) = n^{2(p+1)} ||omega - P_h omega||^2_{L^2(D)},  D = {r < 1/4}, P_h the L^2 projection onto V_h,
for psi = Sigma_1 b (../main_numerics/results_main.json, kind 'c0') and the cutoff solution psi = chi Sigma_1
(results_cutoff.json).  Theorem 4.11 gives ||omega - omega_h||^2 ~ n^{-2(p+1)} log n at critical grading, i.e. Q
asymptotically affine in log n, and a finite limit of Q at supercritical grading.

Each curve is divided by its value at the largest n, so that the global and disk quantities share one linear axis;
an affine function of log n stays a straight line under this scaling.  Rows: solution; columns: p.  n >= 8.

Run: python make_figure_log.py  ->  ../../figures/log_diagnostic.pdf; prints the increments per doubling.
"""
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, '..', '..', 'figures')
MAIN = json.load(open(os.path.join(HERE, '..', 'main_numerics', 'results_main.json')))
CUT = json.load(open(os.path.join(HERE, 'results_cutoff.json')))
UNC_MAX = 0.01      # same reliability filter as main_numerics/make_figures.py
N_MIN = 8
YCAP = 3.0          # upper y limit; larger values are stated in the panel

plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'lines.linewidth': 1.0, 'axes.linewidth': 0.8, 'font.family': 'serif',
                     'mathtext.fontset': 'cm', 'pdf.fonttype': 42, 'text.color': 'black',
                     'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black'})

# quantity -> line style and marker fill; grading -> marker shape and grey level
CURVES = [('err', 'crit', dict(ls='-', marker='^', color='0.0', mfc='0.0'),
           r'global error, $\beta=(p+1)/\sigma$'),
          ('err', 'super', dict(ls='-', marker='D', color='0.5', mfc='0.5'),
           r'global error, $\beta=1.25(p+1)/\sigma$'),
          ('best_disk', 'crit', dict(ls='--', marker='^', color='0.0', mfc='white'),
           r'disk part of projection error, $\beta=(p+1)/\sigma$'),
          ('best_disk', 'super', dict(ls='--', marker='D', color='0.5', mfc='white'),
           r'disk part of projection error, $\beta=1.25(p+1)/\sigma$')]
SOLUTIONS = [('sb', MAIN, r'$\psi=\Sigma_1b$'), ('cut', CUT, r'$\psi=\chi\Sigma_1$')]


def scaled(res, p, label, key):
    """(n, n^{2(p+1)} key^2) over the reliable rows of the C^0 Q_p series with the given grading label."""
    s = [s for s in res['series'] if s['kind'] == 'c0' and s['p'] == p and s['label'] == label]
    if not s:
        return None, None
    rows = [r for r in s[0]['rows'] if r.get('num_unc_over_err', 0.0) < UNC_MAX]
    n = np.array([r['n'] for r in rows], dtype=float)
    q = n ** (2 * (p + 1)) * np.array([r[key] for r in rows]) ** 2
    return n, q


def panel(ax, res, p, tag):
    ytop = 1.0
    for key, label, st, name in CURVES:
        n, q = scaled(res, p, label, key)
        if n is None:
            continue
        sel = n >= N_MIN
        n, y = n[sel], q[sel] / q[-1]
        ax.plot(n, y, ms=4, lw=1.0, mec=st['color'], label=name, clip_on=True, **st)
        ytop = max(ytop, max(y[y <= YCAP], default=0.0))
        for nk, yk in zip(n, y):
            if yk > YCAP:
                ax.text(0.97, 0.94, f'off scale at $n={int(nk)}$:\n{yk:.1f}', transform=ax.transAxes,
                        fontsize=7, ha='right', va='top', color='black')
                ytop = YCAP
    ax.set_xscale('log', base=2)
    nmax = max(scaled(res, p, 'crit', 'err')[0])
    ticks = [2 ** k for k in range(int(np.log2(N_MIN)), int(np.log2(nmax)) + 1)]
    ax.set_xticks(ticks)
    # with six ticks label every other one (as in main_numerics/make_figures.py)
    ax.set_xticklabels([str(t) if (len(ticks) < 6 or k % 2 == 1) else '' for k, t in enumerate(ticks)])
    ax.minorticks_off()
    ax.set_xlim(N_MIN / 1.25, nmax * 1.25)
    ax.set_ylim(0.0, YCAP if ytop >= YCAP else 1.08 * ytop)
    ax.grid(True, which='major', color='0.85', lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title(tag, fontsize=8, loc='left', pad=3)


def report():
    for sname, res, _ in SOLUTIONS:
        for p in (1, 2, 3):
            for key, label, _, _ in CURVES:
                n, q = scaled(res, p, label, key)
                if n is None:
                    continue
                inc = np.diff(q)
                print(f'{sname:3s} p={p} {label:5s} {key:9s} Q(nmax={int(n[-1])})={q[-1]:.4e}  '
                      f'last increments: ' + ', '.join(f'{d:+.3e} ({d / q[-1]:+.3f})' for d in inc[-3:]))


def main():
    fig, axs = plt.subplots(2, 3, figsize=(5.125, 3.9))
    letters = 'abcdef'
    for i, (_, res, sol) in enumerate(SOLUTIONS):
        for j, p in enumerate((1, 2, 3)):
            panel(axs[i, j], res, p, f'({letters[3 * i + j]}) {sol}, $C^0Q_{p}$')
        axs[i, 0].set_ylabel(r'$Q_n\,/\,Q_{n_{\max}}$')
    for ax in axs[1]:
        ax.set_xlabel(r'$n$')
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.53, 1.0), handlelength=2.6,
               columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.885), w_pad=0.5, h_pad=0.6)
    os.makedirs(FIG, exist_ok=True)
    out = os.path.join(FIG, 'log_diagnostic.pdf')
    fig.savefig(out)
    plt.close(fig)
    print('written', os.path.normpath(out))


if __name__ == '__main__':
    report()
    main()
