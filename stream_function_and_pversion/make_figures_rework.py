"""Figures for the rework (task 5).  AI-written (Claude, 2026-12-07); not verified by the authors.
Grey-scale, black text, lines >= 1 pt, PDF.  Data: results/stream_main_p1.json, stream_main_p2.json, pversion*.json.
Run: python make_figures_rework.py  -> figures/*.pdf"""
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'figures')
SIGMA = 0.5444837367824639
plt.rcParams.update({'font.size': 8, 'axes.linewidth': 0.8, 'lines.linewidth': 1.2, 'text.color': 'black',
                     'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black',
                     'legend.fontsize': 7, 'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42})
R = lambda f: json.load(open(os.path.join(HERE, 'results', f)))


def fig_domain():
    n, beta = 8, 2.0
    t = (np.arange(n + 1) / n) ** beta
    b = np.concatenate([-t[::-1], t[1:]])
    fig, ax = plt.subplots(figsize=(2.1, 2.1))
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor='0.85', edgecolor='none', hatch='////', linewidth=0))
    for x in b:
        ax.plot([x, x], [-1, 1 if x <= 0 else 0], color='0.35', lw=0.5)
        ax.plot([-1, 1 if x <= 0 else 0], [x, x], color='0.35', lw=0.5)
    ax.plot([-1, 1, 1, 0, 0, -1, -1], [-1, -1, 0, 0, 1, 1, -1], color='black', lw=1.2)
    kw = dict(ha='center', va='center', fontsize=9, color='black',
              bbox=dict(facecolor='white', edgecolor='none', pad=1.0))
    for (x, y), s in (((-0.55, 0.55), '$K_1$'), ((-0.55, -0.55), '$K_2$'), ((0.55, -0.55), '$K_3$'),
                      ((0.55, 0.55), '$K_4$')):
        ax.text(x, y, s, **kw)
    ax.plot(0, 0, 'o', color='black', ms=3)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect('equal')
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(FIG, 'domain_mesh.pdf'))
    plt.close(fig)


def slope_triangle(ax, x0, y0, slope, w=1.6, label=None, below=True):
    x1 = x0 * w
    y1 = y0 * w ** (-slope)
    ax.plot([x0, x1, x1 if below else x0, x0], [y0, y1, y0 if below else y1, y0], color='black', lw=0.8)
    xm = np.sqrt(x0 * x1)
    ax.text(x1 * 1.05 if below else x0 / 1.05, np.sqrt(y0 * y1), label or f'{slope:g}', fontsize=7,
            ha='left' if below else 'right', va='center')


def fig_convergence():
    fig, axs = plt.subplots(1, 2, figsize=(5.1, 2.3), sharey=True)
    styles = {'uniform': ('-', 'o', r'$\beta=1$'), 'beta2': ('--', 's', r'$\beta=2$'),
              'crit': (':', '^', r'$\beta=(p+1)/\sigma$')}
    for ax, p in zip(axs, (1, 2)):
        rows = R(f'stream_main_p{p}.json')['rows']
        for lb, (ls, mk, name) in styles.items():
            S = sorted([r for r in rows if r['label'] == lb and r['unc_err'] < 1e-2], key=lambda r: r['n'])
            n = [r['n'] for r in S]
            e = [r['err'] for r in S]
            ax.loglog(n, e, ls=ls, marker=mk, color='black', mfc='white' if lb != 'beta2' else 'black', ms=4,
                      lw=1.2, label=name)
        ax.set_xlabel('$n$')
        ax.set_title(f'$C^0Q_{p}$', fontsize=8)
        ax.grid(True, which='major', color='0.85', lw=0.5)
        ax.set_xticks([4, 16, 64, 256] if p == 1 else [4, 16, 64, 128])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[0].set_ylabel(r'$\|\omega-\omega_h\|$')
    slope_triangle(axs[0], 90, 0.15, SIGMA, label=r'$\sigma$')
    slope_triangle(axs[0], 25, 3e-3, 2 * SIGMA, label=r'$2\sigma$')
    slope_triangle(axs[0], 90, 1.2e-4, 2.0, label='$2$')
    slope_triangle(axs[1], 40, 0.15, SIGMA, label=r'$\sigma$')
    slope_triangle(axs[1], 12, 3e-3, 2 * SIGMA, label=r'$2\sigma$')
    slope_triangle(axs[1], 7, 2.5e-4, 3.0, label='$3$')
    axs[0].set_ylim(2e-5, 3)
    axs[0].legend(loc='lower left', frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, 'convergence_h.pdf'))
    plt.close(fig)


def fig_pversion():
    rows = R('pversion.json')['rows']
    if os.path.exists(os.path.join(HERE, 'results', 'pversion_ext.json')):
        rows += R('pversion_ext.json')['rows']
    rows = sorted(rows, key=lambda r: r['p'])
    p = np.array([r['p'] for r in rows])
    e = np.array([r['err'] for r in rows])
    b = np.array([r['best'] for r in rows])
    fig, ax = plt.subplots(figsize=(2.6, 2.3))
    ax.loglog(p, e, '-o', color='black', mfc='white', ms=3.5, lw=1.2, label=r'$\|\omega-\omega_h\|$')
    ax.loglog(p, b, '--s', color='0.4', mfc='0.4', ms=2.8, lw=1.0, label=r'$\inf_{v\in V_h}\|\omega-v\|$')
    pr = np.array([8, p.max()])
    ax.loglog(pr, 1.25 * e[p == 8][0] * (pr / 8.0) ** (-2 * SIGMA), ':', color='black', lw=1.0,
              label=r'slope $-2\sigma$')
    ax.set_xlabel('$p$')
    ax.grid(True, which='major', color='0.85', lw=0.5)
    ax.set_xticks([2, 4, 8, 16, 32] if p.max() >= 32 else [2, 4, 8, 16, 24])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(loc='lower left', frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(FIG, 'pversion.pdf'))
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(FIG, exist_ok=True)
    fig_domain()
    fig_convergence()
    fig_pversion()
