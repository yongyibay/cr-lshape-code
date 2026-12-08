#!/usr/bin/env python
"""Summary of results_main.json: errors, rates (global, best approximation, disk r < 0.25), predicted rates,
critical-case diagnostics, numerical-uncertainty flags.  Writes analysis_summary.json and prints a text table.
Run: python main_numerics/analyze.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, 'results_main.json')))
out = []
for s in R['series']:
    p, beta, kind, lab = s['p'], s['beta'], s['kind'], s['label']
    rows = s['rows']
    print(f"\n{kind} p={p} {lab} beta={beta:.4f} predicted rate min(beta sigma, p+1) = {s['predicted_rate']:.3f}"
          + ('  (critical: n^-(p+1) sqrt(log n))' if lab == 'crit' else ''))
    print(f"{'n':>4} {'nV':>7} {'err':>10} {'rate':>6} {'best':>10} {'rate':>6} {'ratio':>6} {'disk':>10} {'rate':>6} "
          f"{'PH_om/err':>9} {'unc/err':>8} {'sec':>6}" + ('  err n^(p+1)/sqrt(ln n)' if lab == 'crit' else ''))
    ser = dict(kind=kind, p=p, label=lab, beta=beta, predicted=s['predicted_rate'], rows=[])
    for r in rows:
        extra = ''
        if lab == 'crit':
            r['crit_scaled'] = r['err'] * r['n'] ** (p + 1) / np.sqrt(np.log(r['n']))
            r['err_np1'] = r['err'] * r['n'] ** (p + 1)
            extra = f"  {r['crit_scaled']:.4e}"
        print(f"{r['n']:4d} {r['nV']:7d} {r['err']:10.3e} {r.get('rate_err', np.nan):6.2f} {r['best']:10.3e} "
              f"{r.get('rate_best', np.nan):6.2f} {r['ratio']:6.3f} {r['err_disk']:10.3e} "
              f"{r.get('rate_err_disk', np.nan):6.2f} {r['PH_omega'] / r['err']:9.3f} "
              f"{r.get('num_unc_over_err', np.nan):8.1e} {r['sec']:6.0f}" + extra)
        ser['rows'].append({k: r.get(k) for k in ('n', 'nV', 'err', 'rate_err', 'best', 'rate_best', 'ratio', 'err_disk',
                                                   'rate_err_disk', 'best_disk', 'rate_best_disk', 'PH_omega',
                                                   'num_unc_over_err', 'crit_scaled', 'err_np1', 'sec')})
    if lab == 'crit':
        good = [r for r in rows if r['n'] >= 8]
        if len(good) >= 3:
            ln = np.log([r['n'] for r in good])
            y = np.array([r['err'] ** 2 * r['n'] ** (2 * (p + 1)) for r in good])
            A = np.vstack([np.ones_like(ln), ln]).T
            coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
            # log-log fit with free log power:  err = C n^-(p+1) (ln n)^g
            yy = np.log([r['err'] * r['n'] ** (p + 1) for r in good])
            g = np.polyfit(np.log(ln), yy, 1)[0]
            ser['fit_err2n2p2_vs_logn'] = dict(a=float(coef[0]), b=float(coef[1]), n_used=[r['n'] for r in good])
            ser['fit_log_power'] = float(g)
            print(f"   fit err^2 n^(2(p+1)) = a + b ln n over n>=8: a={coef[0]:.3e} b={coef[1]:.3e};  "
                  f"fitted power g in err n^(p+1) ~ (ln n)^g: {g:.2f} (theory 0.5)")
    out.append(ser)
json.dump(out, open(os.path.join(HERE, 'analysis_summary.json'), 'w'), indent=1, default=float)
