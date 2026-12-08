#!/usr/bin/env python
"""Tables for REPORT.md from results/main*.json (AI-written, Claude 2026-12-07; not verified by the authors).
Usage: python analyze.py [results/main.json ...]  -> prints markdown, writes results/tables.md"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
args = [a for a in sys.argv[1:] if not a.startswith('--out=')]
outname = ([a[6:] for a in sys.argv[1:] if a.startswith('--out=')] or ['tables.md'])[0]
files = args or [os.path.join(HERE, 'results', 'main.json')]
series = {}
for f in files:
    for s in json.load(open(f))['series']:
        key = (s['kind'], s['p'], s['beta'])
        rows = {r['n']: r for r in series.get(key, [])}
        rows.update({r['n']: r for r in s['rows']})
        series[key] = [rows[n] for n in sorted(rows)]

# C^0-at-0 rows: use the mode-solver error (validated solver of the paper) when it was computed; its own 1e-15
# perturbation test decides reliability.  The assembled value is kept as err_asm.
for key, rows in series.items():
    for r in rows:
        if 'mode_err' in r:
            r['err_asm'], r['reliable_asm'] = r['err'], r['reliable']
            r['err'] = r['mode_err']
            r['ratio'] = r['err'] / r['best']
            r['num_unc_over_err'] = r['mode_pert_unc_over_err']
            r['reliable'] = r['mode_pert_unc_over_err'] < 1e-2
            r['solver'] = 'mode'


def rate(rows, i, k):
    if i == 0:
        return float('nan')
    return np.log(rows[i - 1][k] / rows[i][k]) / np.log(rows[i]['n'] / rows[i - 1]['n'])


out = []
SIG = 0.5444837367824639
for p in (2, 3):
    for beta in sorted({k[2] for k in series if k[1] == p}):
        A = series.get(('cmax', p, beta), [])
        B = series.get(('cmax0', p, beta), [])
        out.append(f"\n### p = {p}, beta = {beta:g}  (best-approximation rate expected min(sigma beta, p+1) = "
                   f"{min(SIG * beta, p + 1):.3f})\n")
        out.append('| n | C^{p-1} at 0: nV | err | rate | best | rate | err/best | unc/err | '
                   'C^0 at 0: nV | err | rate | best | rate | err/best | unc/err | best ratio (C^{p-1}/C^0) | '
                   'err ratio (C^{p-1}/C^0) |')
        out.append('|' + '---|' * 17)
        nA = {r['n']: (i, r) for i, r in enumerate(A)}
        nB = {r['n']: (i, r) for i, r in enumerate(B)}
        for n in sorted(set(nA) | set(nB)):
            cells = [str(n)]
            for rows, idx in ((A, nA), (B, nB)):
                if n in idx:
                    i, r = idx[n]
                    if r['reliable']:
                        re_ = rate(rows, i, 'err') if i == 0 or rows[i - 1]['reliable'] else float('nan')
                        cells += [str(r['nV']), f"{r['err']:.4e}", f"{re_:.3f}", f"{r['best']:.4e}",
                                  f"{rate(rows, i, 'best'):.3f}", f"{r['ratio']:.4f}", f"{r['num_unc_over_err']:.0e}"]
                    else:   # failed the perturbation test: no error, rate or ratio reported
                        cells += [str(r['nV']), 'n.r.', '-', f"{r['best']:.4e}", f"{rate(rows, i, 'best'):.3f}", '-',
                                  f"{r['num_unc_over_err']:.0e}"]
                else:
                    cells += ['-'] * 7
            cells.append(f"{nA[n][1]['best'] / nB[n][1]['best']:.3f}" if n in nA and n in nB else '-')
            ok = n in nA and n in nB and nA[n][1]['reliable'] and nB[n][1]['reliable']
            cells.append(f"{nA[n][1]['err'] / nB[n][1]['err']:.4f}" if ok else '-')
            out.append('| ' + ' | '.join(cells) + ' |')
        # diagnostics of the C^0-at-0 rows run with the mode solver
        md = [(r['n'], r['asm_vs_mode_rel'] if r['reliable_asm'] else float('nan')) for r in B
              if 'asm_vs_mode_rel' in r]
        if md:
            out.append(f"\nC^0-at-0 control (err from the mode solver); assembled solver: ||omega_h^asm - omega_h^mode|| / err = "
                       + ', '.join(f"{v:.0e} (n={n})" for n, v in md))
        dA = [(r['n'], r['err_disk'] / r['err'], r['ratio_disk']) for r in A if r['reliable']]
        out.append("C^{p-1}-at-0 (reliable rows): ||omega-omega_h||_{L2(r<1/4)} / ||omega-omega_h|| and the disk err/best: "
                   + ', '.join(f"n={n}: {a:.3f}/{b:.3f}" for n, a, b in dA))
txt = '\n'.join(out)
print(txt)
open(os.path.join(HERE, 'results', outname), 'w').write(txt + '\n')
