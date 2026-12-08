"""compact summary table for REPORT.md (AI-written, Claude 2026-12-07)"""
import json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
S = {}
for f in ('main.json', 'supp.json'):
    for s in json.load(open(os.path.join(HERE, 'results', f)))['series']:
        rows = {r['n']: r for r in S.get((s['kind'], s['p'], s['beta']), [])}
        rows.update({r['n']: r for r in s['rows']})
        S[(s['kind'], s['p'], s['beta'])] = [rows[n] for n in sorted(rows)]
def E(r):   # C^0-at-0: mode-solver error where computed (reliability from its own perturbation test)
    if 'mode_err' in r:
        return r['mode_err'], r['mode_pert_unc_over_err'] < 1e-2
    return r['err'], r['reliable']
print('| p | beta | min(sigma beta,p+1) | n_max | C^{p-1} at 0: err | rate err / best | err/best at n = 16, 32, 64, 128 | '
      'C^0 at 0: err | rate err / best | err/best at n = 16, 32, 64, 128 | err ratio | best ratio |')
print('|' + '---|' * 12)
for p in (2, 3):
    for beta in sorted({k[2] for k in S if k[1] == p}):
        A, B = S[('cmax', p, beta)], S[('cmax0', p, beta)]
        okA = [r for r in A if r['reliable']]
        nmax = max(r['n'] for r in okA)
        cells = [str(p), f'{beta:g}', f'{min(beta * 0.5444837367824639, p + 1):.3f}', str(nmax)]
        for rows in (A, B):
            d = {r['n']: r for r in rows}
            e1, _ = E(d[nmax]); e0, _ = E(d[nmax // 2])
            rb = np.log(d[nmax // 2]['best'] / d[nmax]['best']) / np.log(2)
            cells += [f'{e1:.4e}', f'{np.log(e0 / e1) / np.log(2):.3f} / {rb:.3f}',
                      ', '.join(f"{E(d[n])[0] / d[n]['best']:.4f}" if n in d and E(d[n])[1] and n <= nmax else '-'
                                for n in (16, 32, 64, 128))]
        dA, dB = {r['n']: r for r in A}, {r['n']: r for r in B}
        cells += [f"{E(dA[nmax])[0] / E(dB[nmax])[0]:.4f}", f"{dA[nmax]['best'] / dB[nmax]['best']:.4f}"]
        print('| ' + ' | '.join(cells) + ' |')
