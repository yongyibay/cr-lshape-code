#!/usr/bin/env python
"""Attempt to read off the leading coefficient c1 of omega for f = 1 from the computed vorticities near the origin.
Written and run by an AI agent (Claude, 2026-12-07); not verified by the authors.

omega = c1 r^(sigma-1) Theta1(phi) + c2 r^(lam2-1) Theta2(phi) + (higher terms) near the origin, Theta1 normalized
by max|Theta1| = 1 (as in the paper).  For f = 1 the problem is symmetric under (x, y) -> (y, x); Theta1 is even and
Theta2 odd about the bisector (checked in the log of this script), so c2 = 0 and the next term is of higher order.
The quotient q(r, phi) = omega_h(r, phi) / (r^(sigma-1) Theta1(phi)) is evaluated on four rays and radii
1e-2..1e-12 for the two finest levels of strongly graded series; a plateau in r, the same on all rays and levels,
is read as c1 (plateau statistics over r in [1e-7, 1e-5]).  The L2 symmetry of omega_h is checked in analyze.py.
Output: results/c1_estimate.json; printed table.
"""
import json
import os
import sys

import mpmath as mp
import numpy as np
from scipy.interpolate import BSpline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sl_common as S  # noqa: E402

cr = S.cr
RES = os.path.join(S.HERE, 'results')
LAM2 = float(mp.findroot(lambda s: mp.sin(3 * mp.pi * s / 2) + s, mp.mpf('0.9085')))


def omega_h(sol, x, y):
    z = np.load(sol)
    T, p, C = z['T'], int(z['p']), z['C']
    Bx = BSpline.design_matrix(np.atleast_1d(x), T, p).toarray()
    By = BSpline.design_matrix(np.atleast_1d(y), T, p).toarray()
    return np.einsum('ij,jk,ik->i', Bx, C, By)


def theta1(phi):
    return -cr.SF['L'](1.0, phi)                  # r^(sigma-1) Theta1 at r = 1


def theta2_parity():
    """Theta2(phi) / Theta2(3pi/2 - phi) for the second clamped mode (null vector of the 4x4 wedge conditions)"""
    with mp.workdps(30):
        lam, w = mp.mpf(LAM2), 3 * mp.pi / 2
        m1, m2 = lam + 1, lam - 1
        M = mp.matrix([[1, 0, 1, 0], [0, m1, 0, m2], [mp.cos(m1 * w), mp.sin(m1 * w), mp.cos(m2 * w), mp.sin(m2 * w)],
                       [-m1 * mp.sin(m1 * w), m1 * mp.cos(m1 * w), -m2 * mp.sin(m2 * w), m2 * mp.cos(m2 * w)]])
        _, _, V = mp.svd_r(M)
        c = [V[3, j] for j in range(4)]
        th = lambda ph: -4 * lam * (c[2] * mp.cos(m2 * ph) + c[3] * mp.sin(m2 * ph))
        return [float(th(ph) / th(w - ph)) for ph in (0.3, 0.7, 1.5)]


def main():
    series = sys.argv[1:] or ['cmax0_p3_crit_bc2', 'cmax0_p3_crit_bc1', 'cmax0_p2_crit_bc2', 'c0_p2_crit_bc2',
                              'c0_p1_crit_bc2', 'cmax0_p3_super_bc2']
    radii = 10.0 ** -np.arange(2, 13)
    phis = [cr.PHI_MAX, 0.5, 2.5, 4.0]            # phi = theta - pi/2 in (0, 3 pi/2)
    par = []
    for ph in (0.3, 0.7, 1.5):
        par.append(float(theta1(ph) / theta1(1.5 * np.pi - ph)))
    print('Theta1(phi)/Theta1(3pi/2-phi) at phi = 0.3, 0.7, 1.5:', par)
    par2 = theta2_parity()
    print('Theta2(phi)/Theta2(3pi/2-phi) at phi = 0.3, 0.7, 1.5:', par2)
    out = dict(theta1_parity=par, theta2_parity=par2, sigma=S.SIGMA, lam2=LAM2, phi_max=cr.PHI_MAX, radii=list(radii), phis=phis, series={})
    for name in series:
        ser_path = os.path.join(RES, name + '.json')
        if not os.path.exists(ser_path):
            continue
        ns = sorted(r['n'] for r in json.load(open(ser_path))['rows'])
        ns = [n for n in ns if os.path.exists(os.path.join(RES, 'sol', f'{name}_n{n}.npz'))][-2:]
        res = {}
        for n in ns:
            sol = os.path.join(RES, 'sol', f'{name}_n{n}.npz')
            tab = {}
            for ph in phis:
                th = ph + np.pi / 2
                x, y = radii * np.cos(th), radii * np.sin(th)
                q = omega_h(sol, x, y) / (radii ** (S.SIGMA - 1) * theta1(ph))
                tab[f'{ph:.6f}'] = dict(q=list(q))
            qs = np.array([tab[k]['q'] for k in tab])
            sel = (radii >= 1e-7) & (radii <= 1e-5)
            tab['plateau'] = dict(r_range=[1e-7, 1e-5], mean=float(qs[:, sel].mean()), min=float(qs[:, sel].min()),
                                               max=float(qs[:, sel].max()))
            res[str(n)] = tab
        out['series'][name] = res
        print(f'== {name}: levels {ns}')
        for n in ns:
            for ph, t in res[str(n)].items():
                if ph == 'plateau':
                    continue
                print(f'  n={n} phi={float(ph):.3f} q(r=1e-2..1e-12): ' + ' '.join(f'{v:.6f}' for v in t['q']))
            pl = res[str(n)]['plateau']
            print(f"  n={n} plateau r in [1e-7,1e-5], 4 rays: mean "
                  f"{pl['mean']:.6f} range [{pl['min']:.6f}, {pl['max']:.6f}]")
    with open(os.path.join(RES, 'c1_estimate.json'), 'w') as fh:
        json.dump(out, fh, indent=1)


if __name__ == '__main__':
    main()
