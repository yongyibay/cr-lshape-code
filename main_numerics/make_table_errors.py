"""Table 2 of the paper (table_errors_disk.tex; table_errors.tex without the disk column) from the stored results.

Vorticity columns (C^0Q_p, p = 1, 2, 3; beta = 1, 2, (p+1)/sigma, 1.25 (p+1)/sigma; largest n = 256, 128, 64)
from results_main.json (kind 'c0'):
  error  ||omega - omega_h||_{L2(Omega)} at the largest n,
  ratio  error / inf_{v in V_h} ||omega - v||,
  rate   log2(e_{n/2} / e_n),
  r_pred min(sigma beta, p + 1).
Stream-function columns from ../stream_function_and_pversion/results/stream_main_p{1,2,3}.json:
  rates log2(e_{n/2} / e_n) of ||grad(J psi~ - psi_h)|| (field grad_zeta) and of ||psi - psi_h|| (field psi_err).

Option --disk adds, after 'rate', the rate log2(d_{n/2} / d_n) of the disk error
d_n = ||omega - omega_h||_{L2(Omega cap {r < 1/4})} (field err_disk, stored as the norm, not its square;
see Disc2D.errors in cr_lshape_numerics.py) and writes table_errors_disk.tex.  It also prints the disk
rates of all rows and, for the strong gradings, the fraction err_disk^2 / err^2 of the squared error inside r < 1/4.

Usage:
  python make_table_errors.py            # writes table_errors.tex
  python make_table_errors.py --disk     # writes table_errors_disk.tex
  python make_table_errors.py --out PATH # writes to PATH instead
"""
import argparse
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, 'results_main.json')
STREAM = os.path.join(HERE, '..', 'stream_function_and_pversion', 'results', 'stream_main_p{p}.json')
LABELS = ('uniform', 'beta2', 'crit', 'super')
STRONG = ('crit', 'super')
NMAX = {1: 256, 2: 128, 3: 64}


def rate(a, b):
    return math.log2(a / b)


def sci(x):
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if float(f'{m:.2f}') >= 10:
        e += 1
        m = x / 10 ** e
    return f'$' + f'{m:.2f}' + r'\mathrm{e}{' + f'{e}' + '}$'


def last_two(rows, nmax):
    rows = sorted(rows, key=lambda r: r['n'])
    assert rows[-1]['n'] == nmax and rows[-2]['n'] == nmax // 2, (rows[-1]['n'], nmax)
    return rows[-2], rows[-1]


def load():
    with open(MAIN) as fh:
        main = json.load(fh)
    sigma = main['meta']['sigma']
    vort = {(s['p'], s['label']): s for s in main['series'] if s['kind'] == 'c0'}
    stream = {}
    for p in NMAX:
        with open(STREAM.format(p=p)) as fh:
            rows = json.load(fh)['rows']
        for lab in LABELS:
            stream[(p, lab)] = [r for r in rows if r['kind'] == 'c0' and r['p'] == p and r['label'] == lab]
    return sigma, vort, stream


def table_rows(sigma, vort, stream):
    out = []
    for p in (1, 2, 3):
        for lab in LABELS:
            s = vort[(p, lab)]
            a, b = last_two(s['rows'], NMAX[p])
            sa, sb = last_two(stream[(p, lab)], NMAX[p])
            assert abs(sb['beta'] - s['beta']) < 1e-12
            out.append(dict(p=p, label=lab, n=b['n'], beta=s['beta'], err=b['err'], ratio=b['ratio'],
                            rate=rate(a['err'], b['err']), rate_disk=rate(a['err_disk'], b['err_disk']),
                            frac_disk=(b['err_disk'] / b['err']) ** 2,
                            r_pred=min(sigma * s['beta'], p + 1),
                            rate_grad_zeta=rate(sa['grad_zeta'], sb['grad_zeta']),
                            rate_psi=rate(sa['psi_err'], sb['psi_err'])))
    return out


def render(rows, disk=False):
    nv = 4 if disk else 3
    ncol = 6 + nv
    g1, g2 = 4, 3 + nv
    s1, s2 = g2 + 2, g2 + 3
    L = [r'\begin{tabular}{@{}' + 'r' * ncol + '@{}}', r'\toprule',
         r' & & & \multicolumn{' + f'{nv}' + r'}{c}{$\norm{\omega-\omega_h}$} & & \multicolumn{2}{c}{rate of} \\',
         r'\cmidrule(lr){' + f'{g1}-{g2}' + r'}\cmidrule(l){' + f'{s1}-{s2}' + '}',
         r'$p$ & $n$ & $\beta$ & error & ratio & rate & '
         + (r'rate, $r<\frac14$ & ' if disk else '')
         + r'$r_{\mathrm{pred}}$ & $\norm{\nabla(J\psit-\psi_h)}$ & $\norm{\psi-\psi_h}$ \\',
         r'\midrule']
    for i, r in enumerate(rows):
        first = r['label'] == LABELS[0]
        if first and i > 0:
            L.append(r'\addlinespace')
        head = f"{r['p']} & {r['n']:<3} & " if first else '  &     & '
        cells = [f"{r['beta']:.2f}", sci(r['err']), f"{r['ratio']:.2f}", f"{r['rate']:.2f}"]
        if disk:
            cells.append(f"{r['rate_disk']:.2f}")
        cells += [f"{r['r_pred']:.2f}", f"{r['rate_grad_zeta']:.2f}", f"{r['rate_psi']:.2f}"]
        L.append(head + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--disk', action='store_true', help='add the disk-rate column (r < 1/4)')
    ap.add_argument('--out', default=None, help='output path')
    args = ap.parse_args()
    sigma, vort, stream = load()
    rows = table_rows(sigma, vort, stream)
    out = args.out or os.path.join(HERE, 'table_errors_disk.tex' if args.disk else 'table_errors.tex')
    with open(out, 'w') as fh:
        fh.write(render(rows, args.disk))
    print(f'wrote {out}')
    if args.disk:
        print('disk rates log2(d_{n/2}/d_n), d_n = ||omega-omega_h||_{L2(r<1/4)}, against global rates:')
        for r in rows:
            print(f"  p={r['p']} n={r['n']:<3} beta={r['beta']:.2f} ({r['label']:<7}) "
                  f"rate={r['rate']:.4f} disk rate={r['rate_disk']:.4f}")
        print('strong grading, largest n: fraction of the squared error inside r<1/4, err_disk^2/err^2:')
        for r in rows:
            if r['label'] in STRONG:
                print(f"  p={r['p']} n={r['n']:<3} beta={r['beta']:.2f} ({r['label']:<7}) {r['frac_disk']:.4f}")


if __name__ == '__main__':
    main()
