"""Checks of Pi1D (bound_lib.py): reproduction of S, Pi g = g at -1, 0, 1, the Galerkin property
int (Pi g)' v' = int g' v' for all v in S (Lemma 2.3(d)) with g' known analytically, the locality of Lemma 2.3(c), and
agreement with cr_lshape_numerics.pi_c0_matrix for C^0 Q_p.  AI-written (Claude, 2026-12-07); not verified by the authors.
Run: .venv/bin/python pi_check.py -> results/pi_check.json"""
import os
import sys

import numpy as np
from scipy.interpolate import BSpline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bound_lib as bl  # noqa: E402

S_ = bl.SIGMA
g = lambda x: np.sin(3 * x) + x ** 5 + np.where(x > 0, x ** 2, 0.0) + np.abs(x) ** 1.5
dg = lambda x: 3 * np.cos(3 * x) + 5 * x ** 4 + np.where(x > 0, 2 * x, 0.0) + 1.5 * np.sign(x) * np.abs(x) ** 0.5
rows = []
for kind, p in (('c0', 1), ('c0', 2), ('c0', 3), ('cmax0', 2), ('cmax0', 3)):
    for n, beta in ((4, 1.0), (8, 2.0), (16, (p + 1) / S_), (16, 1.25 * (p + 1) / S_)):
        Sp = bl.crn.Space1D(kind, p, n, beta, 10, 2, 1.0)
        X, W = bl.quad1d_mf(Sp.b, 10, 50, 1 / 8, 'mf')
        P = bl.make_pi(Sp, X, W)
        C = P.coefs(g(X)[:, None], g(Sp.b)[:, None])[:, 0]
        B, dB = bl.crn.bs_eval(Sp.T, p, X)
        # Galerkin property (Lemma 2.3(d)) <=> (Pi g)' = Q g': compare the S'-coefficients of Q g' obtained by parts
        # (values of g only) with the L^2 projection of the analytic g' (coefficients of order |g'|)
        a = P.last_a[:, 0]
        r = P.N.T @ (W * dg(X))
        aref = P.dM * bl.sla.cho_solve(P.choM, P.dM * r)
        gal = float(np.abs(a - aref).max() / np.abs(aref).max())
        Bb = BSpline.design_matrix(np.array([-1.0, 0.0, 1.0 - 1e-16]), Sp.T, p).toarray()
        vals = Bb @ C
        pts = float(np.abs(vals - g(np.array([-1.0, 0.0, 1.0]))).max())
        # locality: change g on [-1,0) only; Pi g on (0,1] must not change
        g2 = lambda x: g(x) + np.where(x < 0, np.cos(7 * x) * x ** 2, 0.0)
        C2 = P.coefs(g2(X)[:, None], g2(Sp.b)[:, None])[:, 0]
        loc = float(np.abs(C2[Sp.i0:] - C[Sp.i0:]).max())
        cS = np.random.default_rng(1).standard_normal(Sp.nb)
        Bk = BSpline.design_matrix(np.clip(Sp.b, -1, 1 - 1e-16), Sp.T, p).toarray()
        rep = float(np.abs(P.coefs((B @ cS)[:, None], (Bk @ cS)[:, None])[:, 0] - cS).max() / np.abs(cS).max())
        o = dict(kind=kind, p=p, n=n, beta=beta, galerkin=gal, endpoint_values=pts, locality=loc, repro=rep,
                 condM=P.condM)
        if kind == 'c0':
            PiV = bl.crn.pi_c0_matrix(Sp.b, p, X, W)
            o['vs_pi_c0_matrix'] = float(np.abs(PiV @ g(np.concatenate([X, Sp.b])) - B @ C).max() / np.abs(B @ C).max())
        rows.append(o)
        print(o, flush=True)
bl.dump(os.path.join(bl.HERE, 'results', 'pi_check.json'), dict(meta=bl.meta(), rows=rows))
