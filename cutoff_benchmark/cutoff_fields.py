"""Exact fields of the cutoff-singularity manufactured solution psi = chi(r) S_1 on the L-shaped domain.

    S_1 = r^{1+sigma} F(phi): the leading clamped corner mode of ../main_numerics/cr_lshape_numerics.py (same
          normalization, max |Theta_1| = 1 for the vorticity mode -Delta S_1 = r^{sigma-1} Theta_1(phi)).
    chi(r) = h((r2 - r) / (r2 - r1)),  h(t) = e^{-1/t} / (e^{-1/t} + e^{-1/(1-t)}) for 0 < t < 1,
             h = 0 for t <= 0, h = 1 for t >= 1;  r1 = 0.1, r2 = 0.9.

psi is clamped (S_1 is clamped on the notch edges and chi is radial; psi = 0 for r >= r2, in particular near the
outer boundary, where r >= 1).  omega = -Delta psi, f = Delta^2 psi; f is C^infinity on the closure of Omega and
vanishes for r < r1 (S_1 is biharmonic).  The corner coefficients are c_1 = 1, c_2 = 0.

Product rule (Delta^2 S_1 = 0):
    omega = -(chi Delta S + 2 grad chi . grad S + S Delta chi)
    f     = S Delta^2 chi + 2 Delta chi Delta S + 4 grad chi . grad Delta S + 4 grad S . grad Delta chi
            + 4 D^2 chi : D^2 S.
Radial derivatives g_k = chi^{(k)}(r) = h^{(k)}(t) (-1/(r2-r1))^k; h^{(k)} from sympy as polynomials in
sigma = expit(s), tau = 1 - sigma = expit(-s) and the derivatives s^{(j)}(t) of s(t) = 1/(1-t) - 1/t (h = sigma(s)),
using d sigma/dt = sigma tau s'(t), d tau/dt = -sigma tau s'(t); no exponential overflows and 1 - sigma is never
formed by subtraction.
For t <= T_CUT or t >= 1 - T_CUT (T_CUT = 0.004) h is set to 0 or 1 and its derivatives to 0; the neglected terms
are below exp(-240) times a power of 1/T_CUT, i.e. far below double precision.
Cartesian derivatives of chi(r):  grad chi = g1 e,  D^2 chi = g2 e e^T + (g1/r)(I - e e^T),  e = z/r,
    Delta chi = g2 + g1/r,  (Delta chi)' = g3 + g2/r - g1/r^2,  (Delta chi)'' = g4 + g3/r - 2 g2/r^2 + 2 g1/r^3,
    grad Delta chi = (Delta chi)' e,  Delta^2 chi = (Delta chi)'' + (Delta chi)'/r.

install(cr) replaces the module-level names cr.fields and cr.u_ext of cr_lshape_numerics by the functions below.
Disc2D.grid_pass (load and vorticity on the quadrature grid, used by run_case for the load, the errors and the
best approximation) and u_ext look up `fields` in the module namespace at call time, so the replacement takes
effect for every subsequent run_case call.
"""
from math import factorial

import numpy as np
import sympy as sy
from scipy.special import expit

R1, R2 = 0.1, 0.9
WIDTH = R2 - R1
T_CUT = 0.004
TWO_PI = 2 * np.pi


def _build_h_derivs(kmax=4):
    """h^{(k)}, k = 0..kmax, as polynomials in sigma, tau and s_j = s^{(j)}(t) (Faa di Bruno form)"""
    sg, ta = sy.symbols('sigma tau')
    s = sy.symbols('s1:%d' % (kmax + 2))
    exprs = [sg]
    for _ in range(kmax):
        e = exprs[-1]
        d = (sy.diff(e, sg) - sy.diff(e, ta)) * sg * ta * s[0] + sum(sy.diff(e, s[j]) * s[j + 1] for j in range(kmax))
        exprs.append(sy.expand(d))
    return [sy.lambdify((sg, ta) + s[:kmax], e, 'numpy') for e in exprs], exprs


H_FUNCS, H_EXPRS = _build_h_derivs()


def h_derivs(t):
    """h, h', h'', h''', h'''' at t (array)"""
    t = np.asarray(t, float)
    mid = (t > T_CUT) & (t < 1 - T_CUT)
    tm = np.where(mid, t, 0.5)
    s = 1 / (1 - tm) - 1 / tm
    sg, ta = expit(s), expit(-s)
    # s^{(k)}(t) = k! ((1-t)^{-(k+1)} + (-1)^{k+1} t^{-(k+1)})
    sk = [factorial(k) * ((1 - tm) ** (-(k + 1)) + (-1) ** (k + 1) * tm ** (-(k + 1))) for k in range(1, 5)]
    out = []
    for k, fn in enumerate(H_FUNCS):
        v = fn(sg, ta, *sk) * np.ones_like(tm)
        if k == 0:
            v = np.where(mid, v, np.where(t >= 1 - T_CUT, 1.0, 0.0))
        else:
            v = np.where(mid, v, 0.0)
        out.append(v)
    return out


def chi_radial(r):
    """chi(r) and its radial derivatives g1..g4"""
    hs = h_derivs((R2 - np.asarray(r, float)) / WIDTH)
    return [hk * (-1.0 / WIDTH) ** k for k, hk in enumerate(hs)]


def chi_cart(X, Y):
    """chi and its Cartesian derivatives needed by the product rule (dict of arrays)"""
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    R = np.hypot(X, Y)
    band = (R > R1) & (R < R2)          # all derivatives of chi vanish outside the annulus
    Rs = np.where(band, R, 0.5)
    g0, g1, g2, g3, g4 = chi_radial(Rs)
    ex, ey = X / Rs, Y / Rs
    Lc = g2 + g1 / Rs
    Lc1 = g3 + g2 / Rs - g1 / Rs ** 2
    Lc2 = g4 + g3 / Rs - 2 * g2 / Rs ** 2 + 2 * g1 / Rs ** 3
    z = lambda v: np.where(band, v, 0.0)
    out = dict(c=np.where(band, g0, np.where(R <= R1, 1.0, 0.0)),
               cx=z(g1 * ex), cy=z(g1 * ey),
               cxx=z(g2 * ex * ex + g1 / Rs * (1 - ex * ex)), cxy=z((g2 - g1 / Rs) * ex * ey),
               cyy=z(g2 * ey * ey + g1 / Rs * (1 - ey * ey)),
               lap=z(Lc), lapx=z(Lc1 * ex), lapy=z(Lc1 * ey), bih=z(Lc2 + Lc1 / Rs))
    return out


_NEED = dict(psi={'S'}, px={'S', 'Sx'}, py={'S', 'Sy'}, pxx={'S', 'Sx', 'Sxx'}, pyy={'S', 'Sy', 'Syy'},
             omega={'S', 'Sx', 'Sy', 'L'}, f={'S', 'Sx', 'Sy', 'Sxx', 'Sxy', 'Syy', 'L', 'Lx', 'Ly'})


def make_fields(cr):
    SF = cr.SF

    def fields(X, Y, keys=('omega',)):
        """exact fields of psi = chi(r) S_1 at points (X, Y); zero in the missing quadrant (x>0, y>0), at the origin
        and for r >= r2"""
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        shape = np.broadcast(X, Y).shape
        X = np.broadcast_to(X, shape).ravel()
        Y = np.broadcast_to(Y, shape).ravel()
        R = np.hypot(X, Y)
        ok = ~((X > 0) & (Y > 0)) & (R > 0) & (R < R2)
        idx = np.where(ok)[0]
        out = {k: np.zeros(X.size) for k in keys}
        if idx.size:
            x, y, r = X[idx], Y[idx], R[idx]
            th = np.mod(np.arctan2(y, x), TWO_PI)
            th = np.where(th < np.pi / 4, th + TWO_PI, th)
            ph = th - np.pi / 2
            need = set().union(*(_NEED[k] for k in keys))
            s = {k: np.real(SF[k](r, ph)) * np.ones_like(r) for k in need}
            c = chi_cart(x, y)
            for k in keys:
                if k == 'psi':
                    v = c['c'] * s['S']
                elif k == 'px':
                    v = c['cx'] * s['S'] + c['c'] * s['Sx']
                elif k == 'py':
                    v = c['cy'] * s['S'] + c['c'] * s['Sy']
                elif k == 'pxx':
                    v = c['cxx'] * s['S'] + 2 * c['cx'] * s['Sx'] + c['c'] * s['Sxx']
                elif k == 'pyy':
                    v = c['cyy'] * s['S'] + 2 * c['cy'] * s['Sy'] + c['c'] * s['Syy']
                elif k == 'omega':
                    v = -(c['c'] * s['L'] + 2 * (c['cx'] * s['Sx'] + c['cy'] * s['Sy']) + s['S'] * c['lap'])
                elif k == 'f':
                    v = (s['S'] * c['bih'] + 2 * c['lap'] * s['L'] + 4 * (c['cx'] * s['Lx'] + c['cy'] * s['Ly'])
                         + 4 * (s['Sx'] * c['lapx'] + s['Sy'] * c['lapy'])
                         + 4 * (c['cxx'] * s['Sxx'] + 2 * c['cxy'] * s['Sxy'] + c['cyy'] * s['Syy']))
                out[k][idx] = v
        return {k: v.reshape(shape) for k, v in out.items()}

    def u_ext(X, Y):
        """reflection extension of omega to R: omega in Omega, omega(-x,y)+omega(x,-y)-omega(-x,-y) for x,y > 0"""
        X = np.asarray(X, float)
        Y = np.asarray(Y, float)
        q4 = (X > 0) & (Y > 0)
        out = fields(X, Y)['omega']
        if q4.any():
            x, y = X[q4], Y[q4]
            o = lambda a, b: fields(a, b)['omega']
            out[q4] = o(-x, y) + o(x, -y) - o(-x, -y)
        return out

    return fields, u_ext


def install(cr):
    """replace cr.fields and cr.u_ext by the cutoff-solution versions; returns the original pair"""
    orig = (cr.fields, cr.u_ext)
    cr.fields, cr.u_ext = make_fields(cr)
    return orig
