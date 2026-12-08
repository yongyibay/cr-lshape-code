"""Driver: one case of the reference comparison (see README.md).

  run_case.py LABEL KIND P N BETA_EXPR [--saddle] [--pert K] [--groups K] [--variants v1,v2,...] [--quadstudy]
BETA_EXPR is evaluated with SIGMA = 0.5444837367824639 exactly as in cr_lshape_numerics.py (e.g. '1.25*(2+1)/SIGMA').
Variants (precision study of the reference itself): 'double' (2D entries rounded to double, dd arithmetic),
'pert:1e-26' (dd entries perturbed relatively by 1e-26, two seeds), 'f128' (binary128 arithmetic instead of dd).
Writes results/LABEL.json (+ LABEL_mode.npz/json from mode_wrapper.py) and logs/LABEL.log.
"""
import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ref_solver as rs  # noqa: E402

PY = sys.executable
SIGMA = rs.SIGMA


class Tee:
    def __init__(self, path):
        self.fh = open(path, 'a')

    def __call__(self, *a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True)
        self.fh.write(s + '\n')
        self.fh.flush()


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('label')
    ap.add_argument('kind')
    ap.add_argument('p', type=int)
    ap.add_argument('n', type=int)
    ap.add_argument('beta')
    ap.add_argument('--saddle', action='store_true')
    ap.add_argument('--pert', type=int, default=0)
    ap.add_argument('--groups', type=int, default=0)
    ap.add_argument('--variants', default='')
    ap.add_argument('--quadstudy', action='store_true')
    ap.add_argument('--refine', type=int, default=4)
    ap.add_argument('--lowmem', action='store_true', help='release the quadrature while the solver is built')
    ap.add_argument('--skip_mode', action='store_true', help='reuse an existing LABEL_mode.npz')
    a = ap.parse_args()
    beta = float(eval(a.beta, {'SIGMA': SIGMA}))
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    os.makedirs(os.path.join(HERE, 'logs'), exist_ok=True)
    log = Tee(os.path.join(HERE, 'logs', f'{a.label}.log'))
    log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} case {a.label}: {a.kind} p={a.p} n={a.n} beta={a.beta}={beta!r} "
        f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")
    out = dict(label=a.label, kind=a.kind, p=a.p, n=a.n, beta_expr=a.beta, beta=beta, sigma=SIGMA, timing={})
    T0 = time.time()

    # ---------------------------------------------------------------- 1D, quadrature, loads (reference code)
    t = time.time()
    m1 = rs.Mesh1D(a.kind, a.p, a.n, beta)
    out['checks_1d'] = dict(partition_of_unity=m1.pu_check, mass_rowsum=m1.check_mass, stiffness_rowsum=m1.check_stiff)
    Q = rs.Quad2D(m1)
    F, Om = Q.loads([rs.f_field, rs.omega_field])
    out['quad'] = dict(q=Q.q, eta=Q.eta, hq=Q.hq, qD=Q.qD, mD=Q.mD, npts=Q.npts, nleaf=Q.nleaf)
    out['timing']['mesh_quad_loads'] = time.time() - t
    log(f"  1D exact checks {out['checks_1d']}; quadrature {out['quad']}; {time.time() - t:.1f}s")
    myload = os.path.join(HERE, 'results', f'{a.label}_myload.npy')
    np.save(myload, F)

    # ---------------------------------------------------------------- mode solver (separate process)
    mode_npz = os.path.join(HERE, 'results', f'{a.label}_mode.npz')
    if not a.skip_mode:
        t = time.time()
        cmd = [PY, os.path.join(HERE, 'mode_wrapper.py'), '--kind', a.kind, '--p', str(a.p), '--n', str(a.n),
               '--beta', repr(beta), '--out', mode_npz, '--myload', myload]
        if a.saddle:
            cmd.append('--saddle')
        if a.pert:
            cmd += ['--pert', str(a.pert)]
        if a.groups:
            cmd += ['--groups', str(a.groups)]
        log('  ' + ' '.join(cmd))
        with open(os.path.join(HERE, 'logs', f'{a.label}_mode.log'), 'w') as fh:
            r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
        assert r.returncode == 0, 'mode wrapper failed'
        out['timing']['mode_wrapper'] = time.time() - t
    mz = np.load(mode_npz)
    mj = json.load(open(mode_npz.replace('.npz', '.json')))
    out['mode'] = {k: v for k, v in mj.items() if k not in ('pert_meta', 'group_meta')}
    log(f"  mode: err(their code)={mj['err_their_code']:.10e} best(their code)={mj['best_their_code']:.10e} "
        f"cond_G={mj['diag_their']['cond_G_scaled']:.2e} cond_AG={mj['diag_their']['cond_AGamma_scaled']:.2f}")

    # ---------------------------------------------------------------- reference solve
    def raw(v):
        C = np.zeros(m1.nb * m1.nb)
        C[sp_V] = v
        return C.reshape(m1.nb, m1.nb)
    sp_V = mz['V']
    if a.lowmem:
        # provisional normalization by the error of the mode solution (rescaled to err_ref at the end), then the
        # quadrature is released while the solver exists
        e_norm = float(Q.errors(rs.omega_field, [raw(mz['wh_their'])])[0][0])
        del Q
        gc.collect()
        rs.malloc_trim()
    t = time.time()
    R = rs.RefSolver(m1, 'dd', log=log)
    sp, xp = R.sp, R.xp
    assert np.array_equal(sp.V, mz['V']), 'index sets differ'
    gc.collect()
    rs.malloc_trim()
    out['sizes'] = dict(nb=m1.nb, nV=sp.nV, nP=sp.nP, nB=sp.nB, wA=R.wA, wM=R.wM,
                        h_min=float(m1.b[a.n + 1]), aspect_max=float((m1.b[-1] - m1.b[-2]) / m1.b[a.n + 1]))
    out['timing']['ref_setup'] = R.timing
    FV, FtV = F.ravel()[sp.V], mz['Fl_their']
    out['load_rel_diff_max'] = float(np.abs(FV - FtV).max() / np.abs(FtV).max())
    out['load_rel_diff_l2'] = float(np.linalg.norm(FV - FtV) / np.linalg.norm(FtV))
    wh_d, wf_r = R.solve(FV)              # reference load (direct double-double solve)
    wh_dt, wf_rt = R.solve(FtV)           # paper's load
    # iterative refinement with residuals from the ~159-bit entries in 60-digit arithmetic
    log('  refinement (reference load):')
    w_hp, psi_hp, hist = R.refine(FV, its=a.refine, w0=wh_d, log=log)
    log('  refinement (paper load):')
    wt_hp, _, hist_t = R.refine(FtV, its=a.refine, w0=wh_dt, log=log)
    wh_r, wh_rt = R.from_hp(w_hp), R.from_hp(wt_hp)
    wf_dd_t = wf_rt
    wf_rt = R.refine_dirichlet(FtV)
    wf_r = R.refine_dirichlet(FV)
    out['refinement_omega_f_dd_vs_refined_rel'] = R.mass_norm(xp.sub(wf_dd_t, wf_rt)) / R.mass_norm(wf_rt)
    out['refinement'] = dict(ref_load=hist, paper_load=hist_t,
                             dd_direct_vs_refined_rel=R.mass_norm(xp.sub(wh_d, wh_r)) / R.mass_norm(wh_r),
                             dd_direct_vs_refined_rel_paperload=R.mass_norm(xp.sub(wh_dt, wh_rt)) / R.mass_norm(wh_rt))
    out['timing']['ref_solves_refine'] = time.time() - t - R.timing['setup_total']
    cb = R.mass_solve(Om.ravel()[sp.V])   # L2 best approximation (reference)
    f = xp.to_float
    sols = {'ref': f(wh_r), 'ref_theirload': f(wh_rt), 'mode_theirload': mz['wh_their'], 'mode_refload': mz['wh_my'],
            'best_ref': f(cb)}
    if a.saddle:
        sols['saddle_theirload'] = mz['w_saddle']

    names = list(sols)
    if not a.lowmem:
        errs, nrm = Q.errors(rs.omega_field, [raw(sols[k]) for k in names])
        out['errors_refquad'] = {k: float(e) for k, e in zip(names, errs)}
        out['norm_omega_refquad'] = float(nrm)
        e_ref = float(errs[0])
        log(f"  errors (reference quadrature): " + ', '.join(f'{k}={v:.10e}' for k, v in out['errors_refquad'].items()))
    else:
        e_ref = e_norm

    # mass-norm differences in double-double
    def dn(x, y):
        return R.mass_norm(xp.sub(R.vec(x) if not isinstance(x, np.ndarray) or x.dtype != np.complex128 else x,
                                  R.vec(y) if not isinstance(y, np.ndarray) or y.dtype != np.complex128 else y))
    nwh = R.mass_norm(wh_r)
    D = dict(
        mode_their_vs_ref_ref=dn(mz['wh_their'], wh_r),           # total (paper's numbers vs reference)
        mode_their_vs_ref_their=dn(mz['wh_their'], wh_rt),        # solver only, paper's load
        mode_ref_vs_ref_ref=dn(mz['wh_my'], wh_r),                # solver only, reference load
        ref_their_vs_ref_ref=dn(wh_rt, wh_r),                     # load (quadrature) effect
        ref_rounded_double=dn(xp.from_hilo(f(wh_r)), wh_r),       # rounding of the reference to double
    )
    if a.saddle:
        D['saddle_their_vs_ref_their'] = dn(mz['w_saddle'], wh_rt)
    out['diff_mass_norm'] = D
    out['diff_over_err'] = {k: v / e_ref for k, v in D.items()}
    out['norm_omega_h_ref'] = nwh
    # stage-wise: omega_f and the harmonic correction P_H omega_f
    nwf = R.mass_norm(wf_r)
    corr_m = mz['wf_their'] - mz['wh_their']
    corr_r = xp.sub(wf_rt, wh_rt)
    out['stage'] = dict(
        omega_f_rel=dn(mz['wf_their'], wf_rt) / R.mass_norm(wf_rt),
        omega_f_over_err=dn(mz['wf_their'], wf_rt) / e_ref,
        PH_corr_rel=R.mass_norm(xp.sub(R.vec(corr_m), corr_r)) / R.mass_norm(corr_r),
        PH_corr_over_err=R.mass_norm(xp.sub(R.vec(corr_m), corr_r)) / e_ref,
        norm_omega_f_over_omega_h=nwf / nwh)
    log(f"  differences / err_ref: " + ', '.join(f'{k}={v:.3e}' for k, v in out['diff_over_err'].items()))
    log(f"  stages: {out['stage']}")

    # residuals with the high-precision matrices (hp) and the dd-QR projection (PH)
    t = time.time()
    resid = {}
    cand = [('ref', w_hp, FV), ('ref_dd_direct', wh_d, FV), ('ref_rounded_double', f(wh_r), FV),
            ('ref_theirload', wt_hp, FtV), ('mode_theirload', mz['wh_their'], FtV), ('mode_refload', mz['wh_my'], FV)]
    if a.saddle:
        cand.append(('saddle_theirload', mz['w_saddle'], FtV))
    for k, z, FF in cand:
        hp = R.hp_res(z, FF)
        resid[k] = dict(res_a_hp=hp['res_a'], res_b_hp=hp['res_b'], res_a_PH_ddQR=R.res_a(z if not isinstance(z, np.ndarray) or z.dtype != object else R.from_hp(z)))
    out['residuals'] = resid
    log(f"  residuals ({time.time() - t:.0f}s): {resid}")

    # conditioning
    t = time.time()
    out['cond'] = dict(App_scaled=R.cond_App_scaled(), Y_scaled=R.cond_Y(),
                       mode_cond_G_scaled=mj['diag_their']['cond_G_scaled'],
                       mode_cond_AGamma_scaled=mj['diag_their']['cond_AGamma_scaled'])
    out['cond']['Y_scaled_cond_squared'] = out['cond']['Y_scaled']['cond'] ** 2
    log(f"  conditioning: {out['cond']} ({time.time() - t:.1f}s)")

    # mode-solver perturbation study
    if a.pert:
        meta = mj['pert_meta']
        rows = []
        for i, mt in enumerate(meta):
            wp = mz['pert_w'][i]
            rows.append(dict(mt, change_over_err=dn(wp, mz['wh_their']) / e_ref,
                             dev_from_ref_over_err=dn(wp, wh_rt) / e_ref,
                             wf_change_rel=dn(mz['pert_wf'][i], mz['wf_their']) / nwf))
        summ = {}
        for delta in sorted({r['delta'] for r in rows}):
            v = np.array([r['change_over_err'] for r in rows if r['delta'] == delta])
            vf = np.array([r['wf_change_rel'] for r in rows if r['delta'] == delta])
            summ[f'{delta:.0e}'] = dict(n=len(v), max=float(v.max()), median=float(np.median(v)), min=float(v.min()),
                                        wf_rel_median=float(np.median(vf)))
        ks = sorted(summ)
        if len(ks) == 2:
            summ['median_ratio_1e-13_over_1e-15'] = summ['1e-13']['median'] / summ['1e-15']['median']
        out['mode_perturbation'] = dict(rows=rows, summary=summ)
        log(f"  mode perturbation summary: {summ}")
    if a.groups:
        rows = []
        for i, mt in enumerate(mj['group_meta']):
            rows.append(dict(mt, change_over_err=dn(mz['group_w'][i], mz['wh_their']) / e_ref))
        gs = {}
        for r in rows:
            gs.setdefault(r['group'], []).append(r['change_over_err'])
        out['mode_group_perturbation'] = dict(rows=rows, summary={g: dict(max=max(v), median=float(np.median(v)))
                                                                    for g, v in gs.items()})
        log(f"  mode group perturbation (delta=1e-15): {out['mode_group_perturbation']['summary']}")

    # ---------------------------------------------------------------- quadrature study
    if a.quadstudy:
        t = time.time()
        Q2 = rs.Quad2D(m1, q=14, eta=0.5, hq=0.125, qD=32, mD=8)
        F2, Om2 = Q2.loads([rs.f_field, rs.omega_field])
        wh2, _ = R.solve(F2.ravel()[sp.V])
        cb2 = R.mass_solve(Om2.ravel()[sp.V])
        e2, n2 = Q2.errors(rs.omega_field, [raw(f(wh_r)), raw(f(wh2)), raw(f(cb)), raw(f(cb2))])
        out['quad_study'] = dict(
            fine=dict(q=14, eta=0.5, hq=0.125, qD=32, mD=8, npts=Q2.npts, nleaf=Q2.nleaf),
            load_rel_change_l2=float(np.linalg.norm(F2.ravel()[sp.V] - FV) / np.linalg.norm(FV)),
            err_default_quad_default_load=e_ref, err_fine_quad_default_load=float(e2[0]),
            err_fine_quad_fine_load=float(e2[1]), best_default=float(errs[names.index('best_ref')]),
            best_fine_quad_fine_load=float(e2[3]), norm_omega_fine=float(n2),
            omega_h_change_over_err=dn(wh2, wh_r) / e_ref,
            rel_change_err=float(abs(e2[1] - e_ref) / e_ref), sec=time.time() - t)
        log(f"  quadrature study: {out['quad_study']}")

    # ---------------------------------------------------------------- precision variants of the reference
    if a.variants:
        keep = dict(wh=f(wh_r), wh_hl=xp.to_hilo(wh_r))
        Mcsr = R.Mcsr
        var = {}
        for v in a.variants.split(','):
            gc.collect()
            t = time.time()
            if v == 'f128':
                R2 = rs.RefSolver(m1, 'f128', log=log)
                z, _ = R2.solve(FV)
                hl = R2.xp.to_hilo(z)          # binary128 -> (hi, lo) (truncates to ~106 bits)
                diff = R.mass_norm(xp.sub(xp.from_hilo(*hl), wh_r))
                var[v] = dict(diff_over_err=diff / e_ref, rel=diff / nwh, sec=time.time() - t, timing=R2.timing)
            elif v == 'double':
                R2 = rs.RefSolver(m1, 'dd', entry_mode='double', log=log)
                z, _ = R2.solve(FV)
                diff = R.mass_norm(xp.sub(z, wh_r))
                ee = Q.errors(rs.omega_field, [raw(xp.to_float(z))])[0][0]
                var[v] = dict(diff_over_err=diff / e_ref, rel=diff / nwh, err=float(ee), sec=time.time() - t)
            elif v.startswith('pert:'):
                delta = float(v.split(':')[1])
                ds = []
                for seed in (1, 2):
                    R2 = rs.RefSolver(m1, 'dd', entry_mode='pert', delta=delta, seed=seed, log=log)
                    z, _ = R2.solve(FV)
                    ds.append(R.mass_norm(xp.sub(z, wh_r)))
                    del R2, z
                    gc.collect()
                var[v] = dict(delta=delta, diff_over_err=[x / e_ref for x in ds], rel=[x / nwh for x in ds],
                              sec=time.time() - t)
                R2 = None
            log(f"  variant {v}: {var[v]}")
            del R2
        out['variants'] = var
        del Mcsr, keep

    if a.lowmem:
        # free the solver, rebuild the quadrature, compute the errors and rescale all '/err' quantities
        np.savez(os.path.join(HERE, 'results', f'{a.label}_solutions.npz'), **sols)
        del R, xp, wh_d, wh_dt, wf_r, wf_rt, wh_r, wh_rt, w_hp, wt_hp, psi_hp, cb
        gc.collect()
        rs.malloc_trim()
        Q = rs.Quad2D(m1)
        errs, nrm = Q.errors(rs.omega_field, [raw(sols[k]) for k in names])
        out['errors_refquad'] = {k: float(e) for k, e in zip(names, errs)}
        out['norm_omega_refquad'] = float(nrm)
        e_true = float(errs[0])
        s = e_norm / e_true
        out['lowmem_rescale'] = dict(provisional_norm=e_norm, err_ref=e_true, factor=s)
        out['diff_over_err'] = {k: v * s for k, v in out['diff_over_err'].items()}
        for k in ('omega_f_over_err', 'PH_corr_over_err'):
            out['stage'][k] *= s
        if 'mode_perturbation' in out:
            for row in out['mode_perturbation']['rows']:
                row['change_over_err'] *= s
                row['dev_from_ref_over_err'] *= s
            for k, v in out['mode_perturbation']['summary'].items():
                if isinstance(v, dict):
                    for kk in ('max', 'median', 'min'):
                        v[kk] *= s
        if 'mode_group_perturbation' in out:
            for row in out['mode_group_perturbation']['rows']:
                row['change_over_err'] *= s
            for v in out['mode_group_perturbation']['summary'].values():
                v['max'] *= s
                v['median'] *= s
        log(f"  errors (reference quadrature): " + ', '.join(f'{k}={v:.10e}' for k, v in out['errors_refquad'].items()))
        log(f"  rescaled /err quantities by {s!r}: differences / err_ref: " +
            ', '.join(f'{k}={v:.3e}' for k, v in out['diff_over_err'].items()))
    out['timing']['total'] = time.time() - T0
    out['maxrss_MB'] = rss()
    with open(os.path.join(HERE, 'results', f'{a.label}.json'), 'w') as fh:
        json.dump(out, fh, indent=1, default=float)
    log(f"=== done {a.label} in {out['timing']['total']:.0f}s, maxrss {out['maxrss_MB']:.0f} MB")


if __name__ == '__main__':
    main()
