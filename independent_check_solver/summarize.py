"""Collect the key numbers of results/<case>.json into results/summary.json and print markdown tables
(the comparison tables).  Paper values are read from ../main_numerics/results_main.json."""
import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.abspath(os.path.join(HERE, '..', 'main_numerics'))
U_DD = 2.0 ** -106            # unit roundoff of double-double entries (relative rounding of each entry)

main = json.load(open(os.path.join(SCRIPTS, 'results_main.json')))


def paper_row(kind, p, beta, n):
    for s in main['series']:
        if s['kind'] == kind and s['p'] == p and abs(s['beta'] - beta) < 1e-12:
            for r in s['rows']:
                if r['n'] == n:
                    return r
    return None


def digits(a, b):
    d = abs(a - b) / abs(b)
    return 16.0 if d == 0 else -math.log10(d)


cases = []
order = ['a_', 'b_c0p2_super_n16', 'b_c0p2_super_n32', 'c_', 'd_cmax0p3_crit_n32', 'd_cmax0p3_crit_n64',
         'd_cmax0p3_super_n64', 'e_', 'f_', 'g_', 'h_', 'i_', 'j_', 'k_', 'l_', 'm_', 'n_', 'o_', 'q_', 'r_']
files = sorted(glob.glob(os.path.join(HERE, 'results', '*.json')))
files = [f for f in files if not f.endswith(('_mode.json', 'summary.json', 'fields_check.json', 'disk_check.json'))]
files.sort(key=lambda f: [i for i, o in enumerate(order) if os.path.basename(f).startswith(o)][0])
for fn in files:
    d = json.load(open(fn))
    pr = paper_row(d['kind'], d['p'], d['beta'], d['n'])
    e = d['errors_refquad']
    c = dict(label=d['label'], kind=d['kind'], p=d['p'], beta=d['beta'], n=d['n'], nV=d['sizes']['nV'],
             nB=d['sizes']['nB'], aspect=d['sizes']['aspect_max'],
             err_paper_json=pr['err'] if pr else None, best_paper_json=pr['best'] if pr else None,
             paper_unc=pr.get('num_unc_over_err') if pr else None,
             err_mode_theircode=d['mode']['err_their_code'], best_mode_theircode=d['mode']['best_their_code'],
             err_ref=e['ref'], err_mode_refquad=e['mode_theirload'], best_ref=e['best_ref'],
             ratio_ref=e['ref'] / e['best_ref'],
             decisive_solver_only=d['diff_over_err']['mode_their_vs_ref_their'],
             decisive_total=d['diff_over_err']['mode_their_vs_ref_ref'],
             decisive_refload=d['diff_over_err']['mode_ref_vs_ref_ref'],
             load_effect=d['diff_over_err']['ref_their_vs_ref_ref'],
             digits_err_paper_vs_ref=digits(pr['err'], e['ref']) if pr else None,
             digits_best_paper_vs_ref=digits(pr['best'], e['best_ref']) if pr else None,
             dd_direct_rel=d['refinement']['dd_direct_vs_refined_rel'],
             refine_its=len(d['refinement']['ref_load']) - 1,
             refine_final_s2=d['refinement']['ref_load'][-1]['s2_l2_rel'],
             refine_last_dw=[h.get('dw_rel_mass') for h in d['refinement']['ref_load']][-2],
             omega_f_dd_rel=d.get('refinement_omega_f_dd_vs_refined_rel'),
             stage=d['stage'], residuals=d['residuals'],
             cond_App=d['cond']['App_scaled']['cond'], cond_Y=d['cond']['Y_scaled']['cond'],
             cond_Y2=d['cond']['Y_scaled_cond_squared'], mode_cond_G=d['cond']['mode_cond_G_scaled'],
             mode_cond_AG=d['cond']['mode_cond_AGamma_scaled'],
             mode_PH_orth=d['mode']['diag_their'].get('orth_PH_omegah_rel'),
             norm_omega=d['norm_omega_refquad'], rss=d['maxrss_MB'], sec=d['timing']['total'])
    v = d.get('variants', {})
    if 'pert:1e-26' in v:
        c['C_entry'] = max(v['pert:1e-26']['rel']) / 1e-26
        c['C_entry_seeds'] = [x / 1e-26 for x in v['pert:1e-26']['rel']]
        c['predicted_dd_rel'] = c['C_entry'] * U_DD
    if 'pert:1e-22' in v:
        c['linearity_1e-22_over_1e-26'] = max(v['pert:1e-22']['rel']) / max(v['pert:1e-26']['rel'])
    if 'double' in v:
        c['double_entries_rel'] = v['double']['rel']
        c['double_entries_err'] = v['double']['err']
    if 'f128' in v:
        c['f128_vs_ref_rel'] = v['f128']['rel']
    if 'mode_perturbation' in d:
        c['mode_pert'] = d['mode_perturbation']['summary']
    if 'mode_group_perturbation' in d:
        c['mode_group'] = d['mode_group_perturbation']['summary']
    if 'quad_study' in d:
        c['quad_study'] = d['quad_study']
    if 'saddle_theirload' in e:
        c['saddle_err_refquad'] = e['saddle_theirload']
        c['saddle_err_theircode'] = d['mode'].get('saddle_err_their_code')
        c['saddle_dev_over_err'] = d['diff_over_err']['saddle_their_vs_ref_their']
    cases.append(c)

json.dump(cases, open(os.path.join(HERE, 'results', 'summary.json'), 'w'), indent=1, default=float)


def g(x, f='%.2e'):
    return '-' if x is None else f % x


print('| case | nV | aspect | err paper (json) | err ref | digits | best ref | ratio | dev/err (solver) | dev/err (total) |'
      ' dd direct rel | C_entry | mode unc 1e-15 median/max |')
print('|' + '---|' * 13)
for c in cases:
    mp_ = c.get('mode_pert', {}).get('1e-15', {})
    print(f"| {c['label']} | {c['nV']} | {c['aspect']:.1e} | {g(c['err_paper_json'], '%.6e')} | {c['err_ref']:.10e} | "
          f"{g(c['digits_err_paper_vs_ref'], '%.1f')} | {c['best_ref']:.6e} | {c['ratio_ref']:.3f} | "
          f"{c['decisive_solver_only']:.1e} | {c['decisive_total']:.1e} | {c['dd_direct_rel']:.1e} | "
          f"{g(c.get('C_entry'), '%.1e')} | {g(mp_.get('median'), '%.1e')}/{g(mp_.get('max'), '%.1e')} |")
print()
print('| case | res_a hp ref | res_b hp ref | res_a hp mode | res_b hp mode | res_a P_H(ddQR) mode | mode own orth |'
      ' res_a hp ref->double | res_b hp ref->double |')
print('|' + '---|' * 9)
for c in cases:
    r = c['residuals']
    print(f"| {c['label']} | {r['ref']['res_a_hp']:.1e} | {r['ref']['res_b_hp']:.1e} | {r['mode_theirload']['res_a_hp']:.1e} | "
          f"{r['mode_theirload']['res_b_hp']:.1e} | {r['mode_theirload']['res_a_PH_ddQR']:.1e} | {g(c['mode_PH_orth'], '%.1e')} | "
          f"{r['ref_rounded_double']['res_a_hp']:.1e} | {r['ref_rounded_double']['res_b_hp']:.1e} |")
print()
print('| case | cond(D A_PP D) | cond(Y) ref | cond(Y)^2 | mode cond G | mode cond A_Gamma | omega_f dev/err | P_H corr dev/err |')
print('|' + '---|' * 8)
for c in cases:
    print(f"| {c['label']} | {c['cond_App']:.1e} | {c['cond_Y']:.1e} | {c['cond_Y2']:.1e} | {c['mode_cond_G']:.1e} | "
          f"{c['mode_cond_AG']:.2f} | {c['stage']['omega_f_over_err']:.1e} | {c['stage']['PH_corr_over_err']:.1e} |")
