"""Tables for REPORT.md from results/*.json.  AI-written (Claude, 2026-12-07); not verified by the authors.
Run: .venv/bin/python analyze.py > results/tables.md"""
import json
import math
import os

H = os.path.dirname(os.path.abspath(__file__))
R = lambda f: json.load(open(os.path.join(H, 'results', f)))
MAIN = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'main_numerics', 'results_main.json')))
OLD = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'main_numerics', 'results_bound.json')))
main = {}
for s in MAIN['series']:
    for r in s['rows']:
        main[(r['kind'], r['p'], round(r['beta'], 6), r['n'])] = r
SP = {('c0', 1): 'C0Q1', ('c0', 2): 'C0Q2', ('c0', 3): 'C0Q3', ('cmax0', 2): 'C1(C0 at 0) p=2'}

print('## T1. Theorem 3.8 at critical/supercritical grading (moment-fitted tail, 50 levels, q=10, hq=1/8)\n')
print('Quotients: qL = err/sqrt(|P_H D|^2+|w-P_V w|^2) (>= 1 means lower bound holds), qI = err/sqrt(|P_H D|^2+(b+e)^2), '
      'qU = err/sqrt(|P_H D|^2+4e^2) (<= 1 means bound holds); b = |u-P_R u|_R, e = (e_x^2+e_y^2)^(1/2), e_x = e_y.\n')
print('| space | grading | n | aspect | err | |P_H D| | e_x=e_y | b | |w-P_Vw| | qL | qI | qU | |P_H D|/err | |w-P_Vw|/err | b/e | id.res | err vs main | main unc/err |')
print('|' + '---|' * 18)
b = R('bound_mf.json')
rows = sorted(b['rows'], key=lambda o: (o['kind'], o['p'], o['label'], o['n']))
allok = True
for o in rows:
    m = main.get((o['kind'], o['p'], round(o['beta'], 6), o['n']))
    dm = f"{abs(o['err'] - m['err']) / m['err']:.0e}" if m else '-'
    um = f"{m['num_unc_over_err']:.1e}" if m and 'num_unc_over_err' in m else '-'
    ok = o['lower_ok'] and o['inter_ok'] and o['upper_ok'] and o['chain_ok'] and o['b_le_e']
    allok &= ok
    print(f"| {SP[(o['kind'], o['p'])]} | {o['label']} | {o['n']} | {o['aspect_max']:.1e} | {o['err']:.4e} | {o['PH_D']:.4e} | "
          f"{o['ex']:.4e} | {o['bR']:.4e} | {o['best']:.4e} | {o['q_lower']:.3f} | {o['q_inter']:.3f} | {o['q_upper']:.3f} | "
          f"{o['PHD_over_err']:.3f} | {o['best_over_err']:.3f} | {o['bR'] / o['e']:.3f} | {o['identity_rel']:.1e} | {dm} | {um} |")
print(f"\nAll inequalities (lower, intermediate, upper, intermediate<=upper, b<=e) hold in all {len(rows)} cases: {allok}")
print(f"max |e_x-e_y|/e_x = {max(abs(o['ex'] - o['ey']) / o['ex'] for o in rows):.1e}; "
      f"Pi reproduces S to {max(o['pi_repro_S'] for o in rows):.1e}; |D| on K4 <= {max(o['norm_D_K4'] for o in rows):.1e}")
print(f"sharper step of the proof, err/sqrt(|P_H D|^2+|w-P_Vw|^2+(gamma+e)^2): "
      f"{min(o['q_sharp'] for o in rows):.3f}..{max(o['q_sharp'] for o in rows):.3f}")
for key in ('q_lower', 'q_inter', 'q_upper', 'PHD_over_err', 'best_over_err'):
    for lab, sel in (('p=1', lambda o: o['p'] == 1), ('p>=2', lambda o: o['p'] >= 2), ('all', lambda o: True)):
        v = [o[key] for o in rows if sel(o)]
        v16 = [o[key] for o in rows if sel(o) and o['n'] >= 16]
        print(f"  {key:14s} {lab:5s}: {min(v):.3f}..{max(v):.3f}   (n>=16: {min(v16):.3f}..{max(v16):.3f})")
asp = [o['aspect_max'] for o in rows]
print(f"  aspect ratios {min(asp):.1e}..{max(asp):.1e}; largest n per series: " +
      ', '.join(sorted({f"{SP[(o['kind'], o['p'])]} {o['label']} {max(x['n'] for x in rows if (x['kind'], x['p'], x['label']) == (o['kind'], o['p'], o['label']))}" for o in rows})))

print('\n## T2. The 24 cases of the manuscript (C0Qp, p=1,2, beta=1,2,3, n=4..32), original rule vs corrected rule\n')
bo = R('bound_old.json')['rows']
k = lambda o: (o['p'], o['beta'], o['n'])
od = {k(o): o for o in OLD['rows']}
g = {k(o): o for o in bo if o['tail'] == 'gauss'}
mf = {k(o): o for o in bo if o['tail'] == 'mf'}
rep = max(max(abs(g[x]['ex'] - od[x]['exR']) / od[x]['exR'], abs(g[x]['PH_D'] - od[x]['PH_D']) / od[x]['PH_D'],
              abs(g[x]['err'] - od[x]['err']) / od[x]['err']) for x in g)
rep2 = max(abs(g[x]['identity_rel'] - od[x]['identity_rel']) / od[x]['identity_rel'] for x in g)
print(f"original rule (tail=gauss, 40 levels) reproduces results_bound.json: max rel. difference of e_x, |P_H D|, err "
      f"= {rep:.1e}; of the identity residual = {rep2:.1e}\n")
print('| rule | qU (const 4) | qU (const 5, as in results_bound.json) | qI | qL | |P_H D|/err | id.res | all ok |')
print('|---|---|---|---|---|---|---|---|')
for nm, dd in (('original (gauss tail, 40 levels)', g), ('corrected (moment-fitted tail, 50 levels)', mf)):
    q5 = [o['err'] / math.sqrt(o['PH_D'] ** 2 + 5 * (o['ex'] ** 2 + o['ey'] ** 2)) for o in dd.values()]
    f = lambda key: f"{min(o[key] for o in dd.values()):.4f}..{max(o[key] for o in dd.values()):.4f}"
    print(f"| {nm} | {f('q_upper')} | {min(q5):.4f}..{max(q5):.4f} | {f('q_inter')} | {f('q_lower')} | {f('PHD_over_err')} | "
          f"{min(o['identity_rel'] for o in dd.values()):.1e}..{max(o['identity_rel'] for o in dd.values()):.1e} | "
          f"{all(o['lower_ok'] and o['inter_ok'] and o['upper_ok'] for o in dd.values())} |")
print(f"\ne_x(corrected)/e_x(original): {min(mf[x]['ex'] / g[x]['ex'] for x in g):.4f}..{max(mf[x]['ex'] / g[x]['ex'] for x in g):.4f}; "
      f"|D|(corrected)/|D|(original): {min(mf[x]['norm_D'] / g[x]['norm_D'] for x in g):.4f}..{max(mf[x]['norm_D'] / g[x]['norm_D'] for x in g):.4f}; "
      f"err, |P_H D|, |w-P_V w| change by at most "
      f"{max(max(abs(mf[x][q] - g[x][q]) / g[x][q] for q in ('err', 'PH_D', 'best')) for x in g):.1e}")

print('\n## T3. Quadrature study of the identity residual |P_H(w+D)|/|P_H w| and of e_x\n')
qs = R('quad_study.json')['rows']
cases = []
for o in qs:
    c = (o['kind'], o['p'], o['n'], round(o['beta'], 4))
    if c not in cases:
        cases.append(c)
for c in cases:
    sel = [o for o in qs if (o['kind'], o['p'], o['n'], round(o['beta'], 4)) == c]
    print(f"\n{SP[c[:2]]}, n={c[2]}, beta={c[3]}:\n")
    print('| tail | q | levels | hq | nq | id.res | |P_H w| | |P_H D| | err | e_x | |D| |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for o in sel:
        print(f"| {o['tail']} | {o['q']} | {o['levels']} | {o['hq']:.4f} | {o['nq1d']} | {o['identity_rel']:.2e} | {o['PH_omega']:.10e} | "
              f"{o['PH_D']:.10e} | {o['err']:.10e} | {o['ex']:.8e} | {o['norm_D']:.8e} |")
    gl = sorted([o for o in sel if o['tail'] == 'gauss' and o['q'] == 10 and o['hq'] == 0.125], key=lambda o: o['levels'])
    rates = [math.log2(a['identity_rel'] / c2['identity_rel']) / (c2['levels'] - a['levels']) for a, c2 in zip(gl[:-1], gl[1:])]
    mfx = [o for o in sel if o['tail'] == 'mf' and o['levels'] == 60][0]['ex'] ** 2
    ex_r = [math.log2((mfx - a['ex'] ** 2) / (mfx - c2['ex'] ** 2)) / (c2['levels'] - a['levels']) for a, c2 in zip(gl[:-1], gl[1:])]
    print(f"\nidentity residual (gauss tail): -log2 decrease per level {', '.join(f'{x:.3f}' for x in rates)} "
          f"(prediction sigma = {0.5444837:.4f}); e_x^2 defect vs mf: {', '.join(f'{x:.3f}' for x in ex_r)} "
          f"(prediction 2 sigma - 1 = {2 * 0.5444837 - 1:.4f})")

print('\n## T4. Extended-precision (mpmath, 50 digits) projections of the same double-precision load vectors\n')
print('| case | aspect | cond(G) | tail | |P_H(w+D)|/|P_H w| double | same, mpmath | |P_H w| double | |P_H w| mpmath |')
print('|---|---|---|---|---|---|---|---|')
for o in R('xp_check.json')['rows']:
    print(f"| {SP[(o['kind'], o['p'])]} n={o['n']} beta={o['beta']:.3f} | {o['aspect_max']:.1e} | {o['condG_scaled']:.1e} | {o['tail']} | "
          f"{o['double_identity_rel']:.6e} | {o['mp_identity_rel']:.6e} | {o['double_PH_omega']:.12e} | {o['mp_PH_omega']:.12e} |")
if os.path.exists(os.path.join(H, 'results', 'pert_check.json')):
    print('\n## T5. Perturbation test (relative 1e-15 on all double data, incl. the loads of w and D)\n')
    print('| case | aspect | cond(G) | id.res | id.res perturbed | change of |P_H D| (rel) | unc/err (omega_h) |')
    print('|---|---|---|---|---|---|---|')
    for o in R('pert_check.json')['rows']:
        print(f"| {SP[(o['kind'], o['p'])]} n={o['n']} beta={o['beta']:.3f} | {o['aspect_max']:.1e} | {o['pert_cond_G']:.1e} | "
              f"{o['identity_rel']:.2e} | {o['pert_identity_rel']:.2e} | {o['pert_PHD_rel_change']:.1e} | {o['pert_unc_over_err']:.1e} |")
