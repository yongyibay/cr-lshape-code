"""Figure of section 5 (rework of 2026-12-07; height reduced from 1.56 to 1.40 in by the condensation pass, AI, no data change): (a) domain and power mesh, (b), (c) h-convergence of C^0Q_1, C^0Q_2
on power meshes and on the locally graded mesh.  AI-written (Claude, 2026-12-07), adapted from
../stream_function_and_pversion/make_figures_rework.py (same data, panels resized to fit one row of the text width).
Not verified by the authors.  Grey-scale, black text.
Data: ../stream_function_and_pversion/results/stream_main_p{1,2}.json, stream_local_p{1,2}.json (only rows with
reliability test value unc_err < 1e-2, i.e. all rows).
Run: python make_figure_rework_s5.py  -> ../figures/rework_numerics.pdf"""
import json
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'stream_function_and_pversion', 'results')
OUT = os.path.join(HERE, '..', 'figures', 'rework_numerics.pdf')
SIGMA = 0.5444837367824639
plt.rcParams.update({'font.size': 7, 'axes.linewidth': 0.7, 'lines.linewidth': 1.0, 'text.color': 'black',
                     'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black',
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.3,
                     'font.family': 'serif', 'mathtext.fontset': 'cm', 'pdf.fonttype': 42})
R = lambda f: json.load(open(os.path.join(RES, f)))


def panel_domain(ax):
    n, beta = 8, 2.0
    t = (np.arange(n + 1) / n) ** beta
    b = np.concatenate([-t[::-1], t[1:]])
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor='0.85', edgecolor='none', hatch='////', linewidth=0))
    for x in b:
        ax.plot([x, x], [-1, 1 if x <= 0 else 0], color='0.35', lw=0.45)
        ax.plot([-1, 1 if x <= 0 else 0], [x, x], color='0.35', lw=0.45)
    ax.plot([-1, 1, 1, 0, 0, -1, -1], [-1, -1, 0, 0, 1, 1, -1], color='black', lw=1.1)
    kw = dict(ha='center', va='center', fontsize=7.5, color='black',
              bbox=dict(facecolor='white', edgecolor='none', pad=0.8))
    for (x, y), s in (((-0.55, 0.55), '$K_1$'), ((-0.55, -0.55), '$K_2$'), ((0.55, -0.55), '$K_3$'),
                      ((0.55, 0.55), '$K_4$')):
        ax.text(x, y, s, **kw)
    ax.plot(0, 0, 'o', color='black', ms=2.5)
    ax.set_xlim(-1.06, 1.06)
    ax.set_ylim(-1.06, 1.06)
    ax.set_aspect('equal')
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_title('(a)', fontsize=7)


def slope_triangle(ax, x0, y0, slope, label, w=1.8):
    x1 = x0 * w
    y1 = y0 * w ** (-slope)
    ax.plot([x0, x1, x1, x0], [y0, y1, y0, y0], color='black', lw=0.6)
    ax.text(x1 * 1.06, np.sqrt(y0 * y1), label, fontsize=6.3, ha='left', va='center')


def panel_conv(ax, p, tag):
    styles = [('stream_main', 'uniform', '-', 'o', 'white', r'$\beta=1$'),
              ('stream_main', 'beta2', '--', 's', 'black', r'$\beta=2$'),
              ('stream_main', 'crit', ':', '^', 'white', r'$\beta=(p+1)/\sigma$'),
              ('stream_local', 'local_crit_t0.25', '-.', 'D', '0.55', 'local')]
    for src, lb, ls, mk, mfc, name in styles:
        rows = R(f'{src}_p{p}.json')['rows']
        S = sorted([r for r in rows if r['label'] == lb and r['unc_err'] < 1e-2], key=lambda r: r['n'])
        ax.loglog([r['n'] for r in S], [r['err'] for r in S], ls=ls, marker=mk, color='black', mfc=mfc,
                  ms=3.2, lw=1.0, label=name)
    ax.set_xlabel('$n$', labelpad=1)
    ax.set_title(f'({tag}) $C^0Q_{p}$', fontsize=7)
    ax.grid(True, which='major', color='0.85', lw=0.4)
    ax.set_xticks([4, 16, 64, 256] if p == 1 else [4, 16, 64, 128])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def main():
    fig = plt.figure(figsize=(5.1, 1.40))  # condensation pass 2026-12-07: height 1.56 -> 1.40 in
    ax0 = fig.add_axes([0.035, 0.12, 0.25, 0.74])
    ax1 = fig.add_axes([0.375, 0.215, 0.29, 0.655])
    ax2 = fig.add_axes([0.695, 0.215, 0.29, 0.655], sharey=ax1)
    panel_domain(ax0)
    panel_conv(ax1, 1, 'b')
    panel_conv(ax2, 2, 'c')
    plt.setp(ax2.get_yticklabels(), visible=False)
    ax1.set_ylabel(r'$\|\omega-\omega_h\|$', labelpad=1)
    ax1.set_ylim(3e-6, 3)
    slope_triangle(ax1, 70, 0.2, SIGMA, r'$\sigma$')
    slope_triangle(ax1, 105, 9e-3, 2 * SIGMA, r'$2\sigma$', w=1.6)
    slope_triangle(ax1, 60, 3e-5, 2.0, '$2$')
    slope_triangle(ax2, 35, 0.2, SIGMA, r'$\sigma$')
    slope_triangle(ax2, 50, 1.1e-2, 2 * SIGMA, r'$2\sigma$', w=1.6)
    slope_triangle(ax2, 14, 2e-5, 3.0, '$3$')
    ax1.legend(loc='lower left', frameon=False, handlelength=2.6, borderaxespad=0.2, labelspacing=0.25)
    fig.savefig(OUT)
    plt.close(fig)


if __name__ == '__main__':
    main()
