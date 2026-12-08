"""Write table_smooth_main.tex (tabular only) for Table tab:smooth of Sect. 5 of the main paper.

Load f = 1, C^0Q_2, beta = 3/sigma (critical), meshes t_j = I_{j/n}(beta, beta_c), beta_c = 1, 2.
Columns: interlevel differences d_n = ||omega_h^n - omega_h^{2n}|| (field cons[].diff.all of
results/analysis_c0_p2_crit_bc{1,2}.json) and the share (cons[].diff.convex / cons[].diff.all)^2 of d_n^2 from the
squares of half-width 1/4 about the five convex corners, at n = 16, 32, 64 (the finest level is 128).
The same d_n are printed in Table tab:supp-smooth-dn (SM3); the share at n = 64 in tab:supp-smooth.

Reads stored results only, recomputes nothing.
Usage (from this directory): python table_smooth_main.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NS = (16, 32, 64)


def sci(x):
    m, e = f'{x:.2e}'.split('e')
    return f'${m}\\mathrm{{e}}{{{int(e)}}}$'


def main():
    rows = []
    for bc in (1, 2):
        with open(os.path.join(HERE, 'results', f'analysis_c0_p2_crit_bc{bc}.json')) as fh:
            a = json.load(fh)
        assert a['p'] == 2 and a['kind'] == 'c0' and a['beta_c'] == bc
        cons = {c['n']: c['diff'] for c in a['cons']}
        d = [cons[n]['all'] for n in NS]
        s = [(cons[n]['convex'] / cons[n]['all']) ** 2 for n in NS]
        rows.append(f'{bc} & ' + ' & '.join(sci(x) for x in d) + ' & ' + ' & '.join(f'{x:.2f}' for x in s) + r' \\')
    head = (r'$\beta_c$ & ' + ' & '.join(f'$d_{{{n}}}$' for n in NS) + ' & '
            + ' & '.join(f'$s_{{{n}}}$' for n in NS) + r' \\')
    out = [r'\begin{tabular}{@{}rrrrrrr@{}}', r'\toprule', head, r'\midrule'] + rows + [r'\bottomrule', r'\end{tabular}']
    with open(os.path.join(HERE, 'table_smooth_main.tex'), 'w') as fh:
        fh.write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
