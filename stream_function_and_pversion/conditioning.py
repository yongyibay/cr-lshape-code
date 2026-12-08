"""Task (4): conditioning, the rounding mechanism of double-precision assembly, and the precision needed for the
univariate generalized eigenproblems.

AI-written (Claude, 2026-12-07); not verified by the authors.

Parts
  oned   : univariate C^0 Q_p matrices on [-1,1] (power meshes): 2-norm condition numbers of the Jacobi-scaled mass
           matrix M and of the Jacobi-scaled and unscaled interior stiffness block K_II of one half interval;
           the pencil (K_II, M_II) condition mu_max/mu_min is taken from the mode solver (exact, mpmath) in
           results/stream_main_p*.json.  Unscaled condition numbers are computed in mpmath (exact matrices), the
           scaled ones in double (scaled condition numbers are moderate, so double eigvalsh is accurate).
  twod   : Jacobi-scaled assembled Dirichlet stiffness A_PP (double): extreme eigenvalues by Lanczos (eigsh, and
           shift-invert at 0 for the smallest); n <= 32.
  energy : the rounding mechanism.  v = 1(x) phi(y), phi a fixed y-basis function on a cell in y < 0 of width ~1/n,
           so that grad v = (0, phi') and a(v, v) = 2 int phi'^2 (x over [-1,1]).  The x-stiffness contributes
           (1^T K_x 1)(phi^T M_y phi) = 0 in exact arithmetic (constants are in the kernel of K_x).  Computed:
           a(v,v) from the double-assembled matrix A = sum K_x (x) M_y + M_x (x) K_y, from the exact (mpmath)
           value, and the bound eps * sum_ij |K_x,ij| * (phi^T M_y phi) for the rounding of the x-part.
  dps    : mode solver with the univariate eigenproblems solved at reduced mpmath precision (dps = 16, 20, 24, 32,
           and the production value), all else unchanged; relative change of omega_h divided by the error.
Run: OMP_NUM_THREADS=2 .venv/bin/python conditioning.py PART      -> results/conditioning_<part>.json
"""
import json
import os
import sys
import time

import mpmath as mp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cr_lshape_numerics as crn  # noqa: E402
from mode_solver import Half1D, ModeSolver, half_matrices  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
S = crn.SIGMA
EPS = np.finfo(float).eps / 2


def betas(p):
    return [('uniform', 1.0), ('beta2', 2.0), ('crit', (p + 1) / S), ('super', 1.25 * (p + 1) / S)]


def dump(name, obj):
    out = os.path.join(HERE, 'results', f'conditioning_{name}.json')
    with open(out + '.tmp', 'w') as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(out + '.tmp', out)


def scaled_cond(A):
    d = 1 / np.sqrt(np.diag(A))
    ev = np.linalg.eigvalsh(d[:, None] * A * d[None, :])
    return float(ev[-1] / ev[0])


def part_oned():
    rows = []
    for p in (1, 2, 3):
        for label, beta in betas(p):
            for n in (8, 16, 32, 64, 128):
                Sp = crn.Space1D('c0', p, n, beta, q=2, levels=1, hq=1.0)
                M = Sp.M['n'] + Sp.M['p']
                K = Sp.K['p']
                i0, nb = Sp.i0, Sp.nb
                KII = K[i0 + 1:nb - 1, i0 + 1:nb - 1]
                MII = Sp.M['p'][i0 + 1:nb - 1, i0 + 1:nb - 1]
                o = dict(p=p, label=label, beta=beta, n=n, h_min=float(Sp.b[n + 1]),
                         cond_M_scaled=scaled_cond(M), cond_KII_scaled=scaled_cond(KII),
                         cond_MII_scaled=scaled_cond(MII))
                if n <= 64:
                    hmin = float(Sp.b[n + 1])
                    dps = int(max(40, 2 * np.log10(1 / hmin) + 30))
                    with mp.workdps(dps):
                        bp = [mp.mpf(float(t)) for t in crn.half_bp(n, beta)]
                        Mm, Km = half_matrices(bp, p, 'c0')
                        mI = Mm.rows - 2
                        Ki = Km[1:mI + 1, 1:mI + 1]
                        Mi = Mm[1:mI + 1, 1:mI + 1]
                        ek = mp.eigsy(Ki, eigvals_only=True)
                        em = mp.eigsy(Mi, eigvals_only=True)
                        ek = sorted(ek)
                        em = sorted(em)
                        o.update(cond_KII=float(ek[-1] / ek[0]), cond_MII=float(em[-1] / em[0]),
                                 KII_eigmin=float(ek[0]), KII_eigmax=float(ek[-1]))
                rows.append(o)
                print(o, flush=True)
                dump('oned', dict(rows=rows))


def part_twod():
    rows = []
    for p in (1, 2, 3):
        for label, beta in betas(p):
            for n in (4, 8, 16, 32):
                if p == 3 and n == 32:
                    continue
                d = crn.Disc2D('c0', p, n, beta, q=2, levels=1, hq=1.0)
                A = d.App
                dg = 1 / np.sqrt(A.diagonal())
                As = (sp.diags(dg) @ A @ sp.diags(dg)).tocsc()
                o = dict(p=p, label=label, beta=beta, n=n, nP=d.nP, aspect_max=float((d.S.b[-1] - d.S.b[-2]) / d.S.b[n + 1]))
                try:
                    lmax = spla.eigsh(As, k=1, which='LA', return_eigenvectors=False)[0]
                    lmin = spla.eigsh(As, k=1, sigma=0, which='LM', return_eigenvectors=False)[0]
                    o.update(scaled_eigmax=float(lmax), scaled_eigmin=float(lmin), cond_App_scaled=float(lmax / lmin))
                    lmaxu = spla.eigsh(A.tocsc(), k=1, which='LA', return_eigenvectors=False)[0]
                    lminu = spla.eigsh(A.tocsc(), k=1, sigma=0, which='LM', return_eigenvectors=False)[0]
                    o.update(cond_App=float(lmaxu / lminu))
                except Exception as e:  # noqa: BLE001
                    o['failed'] = f'{type(e).__name__}: {e}'
                rows.append(o)
                print(o, flush=True)
                dump('twod', dict(rows=rows))


def part_energy():
    """rounding of x-constant directions in the assembled double-precision stiffness.
    v = chi_k(x) phi(y): phi = the y-basis function with value 1 at y = -1 (support: the cell [-1, -1 + h_max]),
    chi_k = sum of the x-basis functions supported in [-t_{k+1}, t_{k+1}] (= 1 on [-t_k, t_k], so its x-derivative
    lives only on the two cells t_k < |x| < t_{k+1}).  a(v,v) = (chi^T K_x chi)(phi^T M_y phi) + (chi^T M_x chi)
    (phi^T K_y phi); the first factor is small for large k although K_x has entries of size 1/h_min.  The
    assembled double value v^T A v is compared with the exact value (mpmath, exact univariate matrices); reported
    per mesh: the k with the largest relative error, and the rounding scale eps (chi^T |K_x| chi)(phi^T M_y phi)/a."""
    rows = []
    for p in (1, 2, 3):
        for label, beta in betas(p):
            for n in (8, 16, 32, 64, 128):
                d = crn.Disc2D('c0', p, n, beta, q=2, levels=1, hq=1.0)
                Sp = d.S
                nb, i0 = d.nb, Sp.i0
                j = 0                                                  # y-function with value 1 at y = -1
                hmin = float(Sp.b[n + 1])
                dps = int(max(40, 2 * np.log10(1 / hmin) + 30))
                best = None
                with mp.workdps(dps):
                    bp = [mp.mpf(float(t)) for t in crn.half_bp(n, beta)]
                    Mm, Km = half_matrices(bp, p, 'c0')
                    nh = Mm.rows
                    jj = nh - 1                                        # mirror of global index 0 in the half basis
                    Myy, Kyy = Mm[jj, jj], Km[jj, jj]
                    hi_half = Sp.sup_hi[i0:]                           # supports of the half functions (global i0..)
                    cKc = cMc = cAc = mp.mpf(0)
                    for K in range(nh - 1):                            # chi = sum of half functions 0..K (prefix)
                        cKc += 2 * mp.fsum(Km[a, K] for a in range(max(0, K - p - 1), K)) + Km[K, K]
                        cMc += 2 * mp.fsum(Mm[a, K] for a in range(max(0, K - p - 1), K)) + Mm[K, K]
                        cAc += 2 * mp.fsum(abs(Km[a, K]) for a in range(max(0, K - p - 1), K)) + abs(Km[K, K])
                        a_ex = 2 * (cKc * Myy + cMc * Kyy)
                        scale = 2 * EPS * cAc * Myy / a_ex
                        chi = np.zeros(nb)
                        chi[i0:i0 + K + 1] = 1.0
                        chi[i0 - K:i0 + 1] = 1.0
                        v = np.kron(chi, np.eye(nb)[j])
                        Vd = v[d.V]
                        a_asm = float(Vd @ (d.AVV @ Vd))
                        rel = abs(a_asm - float(a_ex)) / float(a_ex)
                        if best is None or rel > best['rel_err']:
                            best = dict(K=K, t_supp=float(hi_half[K]), a_exact=float(a_ex), a_assembled=a_asm,
                                        rel_err=rel, rounding_scale_rel=float(scale),
                                        xpart_frac=float(2 * cKc * Myy / a_ex))
                o = dict(p=p, label=label, beta=beta, n=n, h_min=hmin, h_max=float(Sp.b[-1] - Sp.b[-2]),
                         aspect_max=float((Sp.b[-1] - Sp.b[-2]) / Sp.b[n + 1]), eps_times_aspect=EPS * float(
                             (Sp.b[-1] - Sp.b[-2]) / Sp.b[n + 1]), **best)
                rows.append(o)
                print(o, flush=True)
                dump('energy', dict(rows=rows))


def part_dps(cases=None, dpss=(None, 32, 24, 20, 16), name='dps'):
    rows = []
    cases = cases or [(2, 'crit', 3 / S, 32), (2, 'super', 3.75 / S, 32), (3, 'crit', 4 / S, 16), (3, 'super', 5 / S, 16),
             (2, 'crit', 3 / S, 64), (3, 'crit', 4 / S, 32), (1, 'super', 2.5 / S, 128)]
    for p, label, beta, n in cases:
        d = crn.Disc2D('c0', p, n, beta)
        Fl, Ol, OM = d.grid_pass()
        ref = None
        for dps in dpss:
            t0 = time.time()
            o = dict(p=p, label=label, beta=beta, n=n, h_min=float(d.S.b[n + 1]),
                     aspect_max=float((d.S.b[-1] - d.S.b[-2]) / d.S.b[n + 1]))
            try:
                h1 = Half1D('c0', p, n, beta, dps=dps, verbose=False)
                ms = ModeSolver(d, h1)
                ms.setup(verbose=False)
                wh = ms.solve(d.Fraw)
                err = d.errors(wh, OM)[0]
                o.update(dps=h1.dps, err=err, check_orth=h1.check_orth, check_eig=h1.check_eig,
                         check_harm=h1.check_harm, cond_G=ms.diag['cond_G_scaled'])
                if ref is None:
                    ref = (wh, err)
                    o['rel_diff_over_err'] = 0.0
                else:
                    dw = wh - ref[0]
                    o['rel_diff_over_err'] = float(np.sqrt(dw @ (d.MVV @ dw)) / ref[1])
            except Exception as e:  # noqa: BLE001
                o.update(dps=dps, failed=f'{type(e).__name__}: {e}')
            o['sec'] = time.time() - t0
            rows.append(o)
            print(o, flush=True)
            dump(name, dict(rows=rows))


if __name__ == '__main__':
    print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
    dps2 = lambda: part_dps([(2, 'super', 3.75 / S, 64), (3, 'super', 5 / S, 32)], (None, 40, 32), 'dps2')
    dict(oned=part_oned, twod=part_twod, energy=part_energy, dps=part_dps, dps2=dps2)[sys.argv[1]]()
