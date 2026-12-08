"""Tables and rates for NUMERICS_REWORK.md from results/*.json.
AI-written (Claude, 2026-12-07); not verified by the authors.
Run: python analyze_rework.py  -> results/tables_rework.md,
     results/analysis_rework.json"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda f: json.load(open(os.path.join(HERE, 'results', f)))
SIGMA = 0.5444837367824639
UNC = 1e-2
out, summ = [], {}


def e(x, d=2):
    return f"{x:.{d}e}" if x == x else 'nan'


def rate(a, b, na, nb):
    return math.log(a / b) / math.log(nb / na)


def series_rows(rows, label):
    return sorted([r for r in rows if r['label'] == label], key=lambda r: r['n'])


# ------------------------------------------------------------------ (1) stream function
Q = [('err', '||w-w_h||'), ('grad_zeta', '||grad(Jpsi~-psi_h)||'), ('psi_err', '||psi-psi_h||'),
     ('grad_err', '||grad(psi-psi_h)||')]
out.append('## (1) Stream function, C^0Q_p, psi = S_1 b (results/stream_main_p*.json)\n')
summ['stream'] = {}
for p in (1, 2, 3):
    try:
        rows = R(f'stream_main_p{p}.json')['rows']
    except FileNotFoundError:
        continue
    for label in ('uniform', 'beta2', 'crit', 'super'):
        S = series_rows(rows, label)
        if not S:
            continue
        beta = S[0]['beta']
        pv = min(SIGMA * beta, p + 1)
        pg = min(p, (1 + SIGMA) * beta)
        out.append(f"\n### p={p}, {label}, beta={beta:.4f}: predicted rate (Thm rates, upper bound) "
                   f"min(sigma beta, p+1) = {pv:.3f}; best-approximation rate for grad(psi-psi_h) "
                   f"min(p, (1+sigma)beta) = {pg:.3f}\n")
        out.append('| n | nV | aspect | ' + ' | '.join(f'{nm} | rate' for _, nm in Q) +
                   ' | err/best | unc(w) | unc(stream) | corG | corL2 | zeta L2 two routes rel. diff | grad route1 vs 2 rel. diff |')
        out.append('|' + '---|' * (3 + 2 * len(Q) + 7))
        prev = None
        ser = []
        for r in S:
            rel = r.get('unc_err', 0) < UNC and r.get('unc_max_stream', 0) < UNC
            cells = [str(r['n']), str(r['nV']), f"{r['aspect_max']:.1e}"]
            rr = {}
            for k, _ in Q:
                cells.append(e(r[k]))
                if prev is not None:
                    rr[k] = rate(prev[k], r[k], prev['n'], r['n'])
                    cells.append(f"{rr[k]:.2f}")
                else:
                    cells.append('')
            zr = r['zeta_L2_diff'] / r['zeta_L2_dirichlet']
            gr = abs(r['grad_err_route2'] - r['grad_err']) / r['grad_err']
            cells += [f"{r['ratio']:.3f}", e(r.get('unc_err', float('nan')), 1),
                      e(r.get('unc_max_stream', float('nan')), 1), f"{r['cor_grad_ratio']:.3f}",
                      f"{r['cor_L2_ratio']:.3f}", e(zr, 1), e(gr, 1)]
            if not rel:
                cells[0] += ' (n.r.)'
            out.append('| ' + ' | '.join(cells) + ' |')
            ser.append(dict(n=r['n'], reliable=rel, **{k: r[k] for k, _ in Q}, rates=rr))
            prev = r
        summ['stream'][f'p{p}_{label}'] = dict(beta=beta, pred_rate=pv, pred_grad_rate=pg, rows=ser)
    out.append('')

# ------------------------------------------------------------------ (3) locally graded meshes
out.append('\n## (3) Preasymptotic crossover: power meshes vs locally graded meshes (C^0Q_p)\n')
summ['local'] = {}
for p in (1, 2):
    try:
        rows = R(f'stream_main_p{p}.json')['rows'] + R(f'stream_local_p{p}.json')['rows']
    except FileNotFoundError:
        continue
    labels = ['uniform', 'beta2', 'crit', 'local_crit_t0.25', 'local_crit_t0.125']
    out.append(f'\n### p={p}: ||omega-omega_h|| (rate) [h_min, max aspect ratio]; nV is the same for all meshes at '
               f'given n\n')
    out.append('| n | nV | ' + ' | '.join(labels) + ' |')
    out.append('|' + '---|' * (2 + len(labels)))
    ns = sorted({r['n'] for r in rows})
    for n in ns:
        cells = [str(n)]
        nv = [r['nV'] for r in rows if r['n'] == n]
        cells.append(str(nv[0]))
        for lb in labels:
            S = series_rows(rows, lb)
            r = [x for x in S if x['n'] == n]
            if not r:
                cells.append('---')
                continue
            r = r[0]
            pr = [x for x in S if x['n'] == n // 2]
            rt = f" ({rate(pr[0]['err'], r['err'], n // 2, n):.2f})" if pr else ''
            rel = r.get('unc_err', 0) < UNC
            cells.append(f"{e(r['err'])}{rt} [{r['h_min']:.1e}, {r['aspect_max']:.1e}]" + ('' if rel else ' n.r.'))
            summ['local'].setdefault(f'p{p}_{lb}', []).append(dict(n=n, nV=r['nV'], err=r['err'], h_min=r['h_min'],
                                                                   h_max=r['h_max'], aspect=r['aspect_max'],
                                                                   ratio=r['ratio']))
        out.append('| ' + ' | '.join(cells) + ' |')

# ------------------------------------------------------------------ (2) p-version
out.append('\n## (2) p-version, mesh {-1,0,1}, C^0Q_p (results/pversion.json, pversion_ext.json)\n')
prow = R('pversion.json')['rows']
try:
    prow += R('pversion_ext.json')['rows']
except FileNotFoundError:
    pass
prow = sorted(prow, key=lambda r: r['p'])
out.append('| p | nV | ||w-w_h|| | inf_v ||w-v|| | ratio | rate (p-1,p) | best rate (p-1,p) | rate (p/2,p) | '
           '||psi-psi_h|| | ||grad(psi-psi_h)|| | cond2(K) | unc/err | mp40 vs double (/err) | mode solver: rel. diff of err, unc |')
out.append('|' + '---|' * 14)
byp = {r['p']: r for r in prow}
summ['pversion'] = []
for r in prow:
    p = r['p']
    a = byp.get(p - 1)
    h = byp.get(p // 2) if p % 2 == 0 else None
    rt = rate(a['err'], r['err'], p - 1, p) if a else float('nan')
    rb = rate(a['best'], r['best'], p - 1, p) if a else float('nan')
    rh = rate(h['err'], r['err'], p // 2, p) if h else float('nan')
    ms = r.get('modesolver', {})
    msd = f"{e(r['modesolver_err_rel_diff'], 1)}, {e(ms.get('num_unc_over_err', float('nan')), 1)}" \
        if 'modesolver_err_rel_diff' in r and r['modesolver_err_rel_diff'] == r['modesolver_err_rel_diff'] else \
        ('failed/NaN' if ms else '---')
    out.append(f"| {p} | {r['nV']} | {r['err']:.5e} | {r['best']:.5e} | {r['ratio']:.4f} | {rt:.3f} | {rb:.3f} | "
               f"{'' if rh != rh else f'{rh:.3f}'} | {e(r['psi_err'])} | {e(r['grad_psi_err'])} | "
               f"{e(r['cond2_saddle'], 1)} | {e(r['unc_over_err'], 1)} | "
               f"{e(r.get('mp_vs_double_rel_err', float('nan')), 1)} | {msd} |")
    summ['pversion'].append(dict(p=p, err=r['err'], best=r['best'], ratio=r['ratio'], rate=rt, best_rate=rb,
                                 rate_half=rh))
out.append(f"\nPredicted (theory under development): ||w-w_h|| ~ p^(-2 sigma) = p^(-{2 * SIGMA:.4f}).")
import numpy as np  # noqa: E402
fits = {}
for key in ('err', 'best'):
    for p0 in (8, 12, 16):
        P = np.array([r['p'] for r in prow if r['p'] >= p0], float)
        E = np.array([r[key] for r in prow if r['p'] >= p0])
        A = np.stack([np.ones_like(P), -np.log(P)], 1)
        c, res, *_ = np.linalg.lstsq(A, np.log(E), rcond=None)
        fa = dict(a=float(c[1]), C=float(np.exp(c[0])), max_rel_resid=float(np.abs(np.exp(A @ c) / E - 1).max()))
        # e = C p^(-2 sigma) (1 + b/p): linear least squares in (C, C b) for e p^(2 sigma)
        Y = E * P ** (2 * SIGMA)
        B2 = np.stack([np.ones_like(P), 1 / P], 1)
        c2, *_ = np.linalg.lstsq(B2, Y, rcond=None)
        fb = dict(C=float(c2[0]), b=float(c2[1] / c2[0]), max_rel_resid=float(np.abs(B2 @ c2 / Y - 1).max()))
        # e = C p^(-a) (1 + b/p), a free: scan a
        best = None
        for a in np.linspace(0.8, 1.4, 6001):
            Y = E * P ** a
            c3, *_ = np.linalg.lstsq(B2, Y, rcond=None)
            r3 = float(np.abs(B2 @ c3 / Y - 1).max())
            if best is None or r3 < best['max_rel_resid']:
                best = dict(a=float(a), C=float(c3[0]), b=float(c3[1] / c3[0]), max_rel_resid=r3)
        fits[f'{key}_p>={p0}'] = dict(power=fa, fixed_2sigma_with_1_over_p=fb, free_a_with_1_over_p=best)
summ['pversion_fits'] = fits
out.append('\nFits (p >= p0): e = C p^-a: a; e = C p^-2sigma (1 + b/p): max rel. residual; e = C p^-a (1+b/p): a')
out.append('| quantity, p0 | a (pure power) | max rel resid | 2sigma with (1+b/p): b, max rel resid | free a with (1+b/p): a, b, max rel resid |')
out.append('|---|---|---|---|---|')
for k, v in fits.items():
    out.append(f"| {k} | {v['power']['a']:.4f} | {v['power']['max_rel_resid']:.1e} | "
               f"{v['fixed_2sigma_with_1_over_p']['b']:.3f}, {v['fixed_2sigma_with_1_over_p']['max_rel_resid']:.1e} | "
               f"{v['free_a_with_1_over_p']['a']:.4f}, {v['free_a_with_1_over_p']['b']:.3f}, "
               f"{v['free_a_with_1_over_p']['max_rel_resid']:.1e} |")

# ------------------------------------------------------------------ (4) conditioning
out.append('\n## (4) Conditioning\n')
try:
    od = R('conditioning_oned.json')['rows']
    out.append('### Univariate matrices (results/conditioning_oned.json); pencil mu_max/mu_min from the mode solver\n')
    out.append('| p | mesh | n | h_min | cond2(M) Jacobi-scaled | cond2(K_II) scaled | cond2(K_II) | cond2(M_II) |')
    out.append('|' + '---|' * 8)
    for r in od:
        out.append(f"| {r['p']} | {r['label']} ({r['beta']:.2f}) | {r['n']} | {r['h_min']:.1e} | {r['cond_M_scaled']:.1f} | "
                   f"{r['cond_KII_scaled']:.1e} | {e(r.get('cond_KII', float('nan')), 1)} | "
                   f"{e(r.get('cond_MII', float('nan')), 1)} |")
except FileNotFoundError:
    pass
mu = []
for p in (1, 2, 3):
    try:
        for r in R(f'stream_main_p{p}.json')['rows']:
            h = r['diag']['half1d']
            mu.append((p, r['label'], r['beta'], r['n'], h['mu_min'], h['mu_max'], h['dps'], h['t']))
    except FileNotFoundError:
        pass
if mu:
    out.append('\n### Pencil (K_II, M_II) on one half interval (exact, mpmath): mu_min, mu_max, ratio; dps used\n')
    out.append('| p | mesh | n | mu_min | mu_max | mu_max/mu_min | dps | t_1D [s] |')
    out.append('|' + '---|' * 8)
    for p, lb, b, n, a, c, dps, t in mu:
        out.append(f"| {p} | {lb} ({b:.2f}) | {n} | {a:.4f} | {c:.2e} | {c / a:.2e} | {dps} | {t:.1f} |")
try:
    tw = R('conditioning_twod.json')['rows']
    out.append('\n### Assembled Dirichlet stiffness A_PP (double; results/conditioning_twod.json)\n')
    out.append('| p | mesh | n | nP | aspect | cond2(A_PP) | cond2(D^-1/2 A_PP D^-1/2) |')
    out.append('|' + '---|' * 7)
    for r in tw:
        out.append(f"| {r['p']} | {r['label']} ({r['beta']:.2f}) | {r['n']} | {r['nP']} | {r['aspect_max']:.1e} | "
                   f"{e(r.get('cond_App', float('nan')), 1)} | {e(r.get('cond_App_scaled', float('nan')), 1)} |")
except FileNotFoundError:
    pass
try:
    en = R('conditioning_energy.json')['rows']
    out.append('\n### Rounding of x-constant directions in the assembled double stiffness (results/conditioning_energy.json)\n')
    out.append('| p | mesh | n | aspect | eps*aspect | worst prefix K (t) | rel. error of v^T A v | rounding scale |')
    out.append('|' + '---|' * 8)
    for r in en:
        out.append(f"| {r['p']} | {r['label']} ({r['beta']:.2f}) | {r['n']} | {r['aspect_max']:.1e} | "
                   f"{r['eps_times_aspect']:.1e} | {r['K']} ({r['t_supp']:.2e}) | {r['rel_err']:.1e} | "
                   f"{r['rounding_scale_rel']:.1e} |")
except FileNotFoundError:
    pass
for fn in ('conditioning_dps.json', 'conditioning_dps2.json'):
    try:
        dp = R(fn)['rows']
    except FileNotFoundError:
        continue
    out.append(f'\n### Precision of the univariate eigenproblems ({fn})\n')
    out.append('| p | mesh | n | aspect | dps | err | ||w_h(dps)-w_h(ref)||/err | eig check | cond(G) |')
    out.append('|' + '---|' * 9)
    for r in dp:
        if 'failed' in r:
            out.append(f"| {r['p']} | {r['label']} | {r['n']} | {r['aspect_max']:.1e} | {r['dps']} | failed: "
                       f"{r['failed'][:40]} | | | |")
            continue
        out.append(f"| {r['p']} | {r['label']} | {r['n']} | {r['aspect_max']:.1e} | {r['dps']} | {r['err']:.6e} | "
                   f"{r['rel_diff_over_err']:.1e} | {r['check_eig']:.1e} | {r['cond_G']:.1e} |")

open(os.path.join(HERE, 'results', 'tables_rework.md'), 'w').write('\n'.join(out) + '\n')
json.dump(summ, open(os.path.join(HERE, 'results', 'analysis_rework.json'), 'w'), indent=1)
print('\n'.join(out))
