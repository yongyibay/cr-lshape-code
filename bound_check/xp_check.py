"""Task (2), algebraic part: ||P_H g|| for the double-precision load vectors g = omega, D, omega + D recomputed in
mpmath (50 digits) from exact 1D matrices (mode_solver.half_matrices, mpmath), so that the only double-precision
input is the load vector itself.  Compared with the mode solver (double) on the same loads.
AI-written (Claude, 2026-12-07); not verified by the authors.
Run: OMP_NUM_THREADS=2 .venv/bin/python xp_check.py -> results/xp_check.json"""
import os
import sys
import time

import mpmath as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bound_lib as bl  # noqa: E402
from mode_solver import half_matrices  # noqa: E402

S = bl.SIGMA


def mp_PH_norms(kind, p, n, beta, loads, dps=50):
    d = bl.crn.Disc2D(kind, p, n, beta, 10, 2, 1.0)
    nb, i0 = d.nb, d.S.i0
    with mp.workdps(dps):
        bp = [mp.mpf(float(t)) for t in (np.arange(n + 1) / n) ** beta]
        Mh, Kh = half_matrices(bp, p, kind)
        nh = Mh.rows
        def glob(H, side):
            G = mp.zeros(nb, nb)
            idx = [i0 + side * k for k in range(nh)]
            for a in range(nh):
                for c in range(nh):
                    G[idx[a], idx[c]] = H[a, c]
            return G
        M1 = {'n': glob(Mh, -1), 'p': glob(Mh, 1)}
        K1 = {'n': glob(Kh, -1), 'p': glob(Kh, 1)}
        chk = max(float(abs(M1[s][i, j] - d.S.M[s][i, j]) / abs(d.S.M[s]).max()) for s in 'np' for i in range(nb)
                  for j in range(nb))
        V = list(d.V)
        nV = len(V)
        ix = [v // nb for v in V]
        iy = [v % nb for v in V]
        rects = [('n', 'n'), ('n', 'p'), ('p', 'n')]
        M = mp.zeros(nV, nV)
        A = mp.zeros(nV, nV)
        for a in range(nV):
            for c in range(a, nV):
                m_ = k_ = mp.mpf(0)
                for sx, sy in rects:
                    mx, my = M1[sx][ix[a], ix[c]], M1[sy][iy[a], iy[c]]
                    if mx == 0 and K1[sx][ix[a], ix[c]] == 0:
                        continue
                    m_ += mx * my
                    k_ += K1[sx][ix[a], ix[c]] * my + mx * K1[sy][iy[a], iy[c]]
                M[a, c] = M[c, a] = m_
                A[a, c] = A[c, a] = k_
        iP, iB = list(d.iP), list(d.iB)
        App = mp.matrix([[A[i, j] for j in iP] for i in iP])
        ApB = mp.matrix([[A[i, j] for j in iB] for i in iP])
        X = mp.lu_solve(App, ApB) if False else None
        # harmonic extension basis N (nV x nB): N[iB] = I, N[iP] = -App^{-1} ApB
        L, Uu, P = None, None, None
        Ninv = mp.inverse(App) * ApB
        N = mp.zeros(nV, len(iB))
        for jj, j in enumerate(iB):
            N[j, jj] = 1
        for ii, i in enumerate(iP):
            for jj in range(len(iB)):
                N[i, jj] = -Ninv[ii, jj]
        G = N.T * M * N
        Gi = mp.inverse(G)
        out = []
        for g in loads:
            gv = mp.matrix([mp.mpf(float(x)) for x in g])
            r = N.T * gv
            val = (r.T * Gi * r)[0, 0]
            out.append(float(mp.sqrt(val)) if val > 0 else -float(mp.sqrt(-val)))
        # condition number of G (scaled) for the record
        Gd = np.array(G.tolist(), dtype=float)
        dg = 1 / np.sqrt(np.diag(Gd))
        condG = float(np.linalg.cond(dg[:, None] * Gd * dg[None, :]))
    return out, dict(check_1d_vs_double=chk, condG_scaled=condG, nV=nV)


rows = []
out = os.path.join(bl.HERE, 'results', 'xp_check.json')
print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
for kind, p, n, beta in (('c0', 2, 4, 1.0), ('c0', 2, 4, 3 / S), ('cmax0', 2, 8, 3.75 / S)):
    for tail in ('gauss', 'mf'):
        t0 = time.time()
        fn = os.path.join(bl.SCRATCH, f'loads_{kind}{p}_{n}_{tail}.npz')
        o = bl.evaluate(kind, p, n, beta, tail=tail, verbose=False, store_loads=fn)
        z = np.load(fn)
        V = z['V']
        Ov, Dv = z['Ol'].ravel()[V], z['Dl'].ravel()[V]
        vals, info = mp_PH_norms(kind, p, n, beta, [Ov, Dv, Ov + Dv])
        r = dict(kind=kind, p=p, n=n, beta=beta, tail=tail, double_PH_omega=o['PH_omega'], double_PH_D=o['PH_D'],
                 double_PH_sum=o['PH_sum'], double_identity_rel=o['identity_rel'], mp_PH_omega=vals[0],
                 mp_PH_D=vals[1], mp_PH_sum=vals[2], mp_identity_rel=vals[2] / vals[0], aspect_max=o['aspect_max'],
                 sec=time.time() - t0, **info)
        rows.append(r)
        print({k: (f'{v:.6e}' if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        bl.dump(out, dict(meta=bl.meta(), rows=rows))
