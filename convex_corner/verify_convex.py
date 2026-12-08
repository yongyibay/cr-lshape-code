#!/usr/bin/env python
"""Checks of the manufactured solution of experiment 1 (convex corner) and of the meshes; also the second-mode
function S_2 of experiment 2.  AI-written (Claude, 2026-12-06); not verified by the authors.
Run: see README.md.  Output: results/verify.json, logs/verify.log (redirected stdout)."""
import json
import os
import sys

import mpmath as mp
import numpy as np
import sympy as sy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

cr = C.cr
rep = {}
mp.mp.dps = 40
lam = C.LAM
print('lambda = kappa + i tau =', lam)
r_even = abs(mp.sin(lam * mp.pi / 2) + lam)
r_sq = abs(mp.sin(lam * mp.pi / 2) ** 2 - lam ** 2)
print(f'  |sin(lam pi/2) + lam| = {mp.nstr(r_even, 3)}  |sin^2(lam pi/2) - lam^2| = {mp.nstr(r_sq, 3)}')
print(f'  kappa = {C.KAPPA:.10f} (task: 2.7395933563), tau = {C.TAU:.10f} (task: 1.1190245343)')
# no root of the odd equation sin(lam pi/2) = lam with real part in (0, kappa] other than the spurious lam = 1,
# and no other root of the even equation there: argument-principle-free check by a dense findroot sweep
found = set()
for a in np.linspace(0.05, 3.2, 22):
    for b in np.linspace(0.0, 2.0, 9):
        for sgn in (1, -1):
            try:
                z = mp.findroot(lambda l: mp.sin(l * mp.pi / 2) - sgn * l, mp.mpc(a, b))
            except Exception:  # noqa: BLE001
                continue
            if 1e-8 < z.real < 3.0 and abs(mp.sin(z * mp.pi / 2) - sgn * z) < 1e-25:
                found.add((round(float(z.real), 8), round(abs(float(z.imag)), 8), 'odd' if sgn == 1 else 'even'))
print('  roots with 0 < Re < 3 found by the sweep (lam = 1 is spurious):', sorted(found))
rep['lambda'] = dict(kappa=C.KAPPA, tau=C.TAU, res_even=float(r_even), res_sq=float(r_sq), sweep=sorted(found))

# Phi conditions in mpmath
A_, B_ = C.CA_MP, C.CB_MP
Phi = lambda th: A_ * mp.cos((lam + 1) * (th - mp.pi / 4)) + B_ * mp.cos((lam - 1) * (th - mp.pi / 4))
dPhi = lambda th: mp.diff(Phi, th)
conds = [abs(Phi(0)), abs(dPhi(0)), abs(Phi(mp.pi / 2)), abs(dPhi(mp.pi / 2))]
print('  |Phi(0)|, |Phi\'(0)|, |Phi(pi/2)|, |Phi\'(pi/2)| (mpmath) =', [mp.nstr(c, 3) for c in conds])
print(f'  coefficients: A = {mp.nstr(A_, 15)}, B = {mp.nstr(B_, 15)}, max|cos((lam-1)vt)| = {mp.nstr(C.CMAX_MP, 12)}')
Theta = lambda th: -4 * lam * B_ * mp.cos((lam - 1) * (th - mp.pi / 4))
mx = max(abs(Theta(mp.pi / 2 * k / 400)) for k in range(401))
print(f'  max|Theta_c| over [0, pi/2] = {mp.nstr(mx, 12)}; Theta_c(pi/4) = {mp.nstr(Theta(mp.pi / 4), 12)}')
rep['Phi'] = dict(conds=[float(c) for c in conds], A=str(A_), B=str(B_), max_Theta=float(mx))

# boundary conditions in double precision (convex term alone and total with A = 1)
rng = np.random.default_rng(3)
s = rng.uniform(0, 0.7, 400)
bc = {}
C.install('exp1', A=1.0)
for name, (X, Y) in {'edge y=-1': (-1 + s, -np.ones_like(s)), 'edge x=-1': (-np.ones_like(s), -1 + s)}.items():
    fc = C.convex_fields(X, Y, ('psi', 'px', 'py'))
    ft = cr.fields(X, Y, ('psi', 'px', 'py'))
    bc[name] = dict(convex={k: float(np.abs(v).max()) for k, v in fc.items()},
                    total={k: float(np.abs(v).max()) for k, v in ft.items()})
    print(f'  {name}: convex term max|psi|,|psi_x|,|psi_y| = '
          + ', '.join(f'{bc[name]["convex"][k]:.1e}' for k in ('psi', 'px', 'py'))
          + '; total (A=1): ' + ', '.join(f'{bc[name]["total"][k]:.1e}' for k in ('psi', 'px', 'py')))
# scale: typical size of the convex term and its gradient inside
Xi, Yi = -1 + rng.uniform(0, 0.42, 400), -1 + rng.uniform(0, 0.42, 400)
fi = C.convex_fields(Xi, Yi, ('psi', 'px', 'py'))
print('  interior scale (r_c < 0.6): max|psi|, |grad psi| =', float(np.abs(fi['psi']).max()),
      float(np.hypot(fi['px'], fi['py']).max()))
rep['bc'] = bc

# biharmonicity of V = r^{1+lam} Phi: high-precision evaluation of Delta^2 V and of the dropped chi-coefficient
r, th = C.CSYM['r'], C.CSYM['th']
V = C.CSYM['V']
lapp = lambda e: sy.diff(e, r, 2) + sy.diff(e, r) / r + sy.diff(e, th, 2) / r ** 2
bihV = lapp(lapp(V))
LV = lapp(V)
bh = []
for (r0, t0) in ((0.05, 0.3), (0.2, 1.0), (0.45, 0.1), (0.9, 1.4)):
    sub = {r: sy.Float(r0, 40), th: sy.Float(t0, 40)}
    v1 = complex(bihV.evalf(35, subs=sub))
    v2 = complex(LV.evalf(35, subs=sub)) / r0 ** 2
    v3 = complex(C.CF['_bih'](r0, t0))
    bh.append(dict(r=r0, theta=t0, bih_mp=abs(v1), scale=abs(v2), bih_double_dropped=abs(v3)))
    print(f'  r={r0} theta={t0}: |Delta^2 V| (35 digits) = {abs(v1):.1e}, scale |Delta V|/r^2 = {abs(v2):.2e}, '
          f'dropped double coefficient = {abs(v3):.1e}')
rep['biharmonic'] = bh

# finite-difference checks (convex term, A = 1)
pts = []
while len(pts) < 60:
    u, v = rng.uniform(0.01, 0.7, 2)
    if 0.02 < np.hypot(u, v) < 0.68:
        pts.append((u - 1, v - 1))
pts = np.array(pts)
X, Y = pts[:, 0], pts[:, 1]
h = 1e-3
g = lambda a, b, k: C.convex_fields(a, b, (k,))[k]
lap = lambda k: (-60 * g(X, Y, k) + 16 * (g(X + h, Y, k) + g(X - h, Y, k) + g(X, Y + h, k) + g(X, Y - h, k))
                 - (g(X + 2 * h, Y, k) + g(X - 2 * h, Y, k) + g(X, Y + 2 * h, k) + g(X, Y - 2 * h, k))) / (12 * h * h)
fl = C.convex_fields(X, Y, ('psi', 'px', 'py', 'omega', 'f'))
dx = (g(X - 2 * h, Y, 'psi') - 8 * g(X - h, Y, 'psi') + 8 * g(X + h, Y, 'psi') - g(X + 2 * h, Y, 'psi')) / (12 * h)
dy = (g(X, Y - 2 * h, 'psi') - 8 * g(X, Y - h, 'psi') + 8 * g(X, Y + h, 'psi') - g(X, Y + 2 * h, 'psi')) / (12 * h)
rel = lambda a, b: float(np.abs(a - b).max() / np.abs(b).max())
fd = dict(px=rel(dx, fl['px']), py=rel(dy, fl['py']), omega=rel(-lap('psi'), fl['omega']),
          f=rel(-lap('omega'), fl['f']))
print('  FD checks (convex term, h=1e-3, 4th order, max rel deviation):', fd)
rep['fd'] = fd
# f vanishes for r_c < 0.3 exactly (biharmonic core) and the term vanishes for r_c > 0.6
fi = C.convex_fields(np.array([-0.9, -0.8, -0.75]), np.array([-0.95, -0.85, -0.9]), ('f',))['f']
print('  f at r_c < 0.3 points:', fi)

# independent Cartesian sympy computation of omega and f (polar form not used)
x, y = sy.symbols('x y', real=True)
u, v = x + 1, y + 1
rr = sy.sqrt(u ** 2 + v ** 2)
tt = sy.atan2(v, u)
lamS = C.CSYM['lam']
Phs = C.CSYM['Phi'].subs(th, tt)
Vc = sy.exp((1 + lamS) * sy.log(rr)) * Phs
sS = (rr - C.R0) / (C.R1 - C.R0)
chiS = C.CSYM['chi_s'].subs(C.CSYM['s'], sS)
psiC = chiS * Vc
lapc = lambda e: sy.diff(e, x, 2) + sy.diff(e, y, 2)
omC = -lapc(psiC)
fC = lapc(lapc(psiC))
symchk = []
for (x0, y0) in ((-0.62, -0.85), (-0.95, -0.5), (-0.7, -0.7), (-0.58, -0.98)):
    sub = {x: sy.Float(x0, 40), y: sy.Float(y0, 40)}
    o_ex = complex(omC.evalf(30, subs=sub)).real
    f_ex = complex(fC.evalf(30, subs=sub)).real
    fl1 = C.convex_fields(np.array([x0]), np.array([y0]), ('omega', 'f'))
    symchk.append(dict(x=x0, y=y0, omega_sympy=o_ex, omega_code=float(fl1['omega'][0]), f_sympy=f_ex,
                       f_code=float(fl1['f'][0])))
    print(f'  Cartesian sympy at ({x0},{y0}), r_c={np.hypot(x0 + 1, y0 + 1):.3f}: omega {o_ex:.15e} vs '
          f'{fl1["omega"][0]:.15e}; f {f_ex:.15e} vs {fl1["f"][0]:.15e}')
rep['sympy_cartesian'] = symchk

# corner asymptotics: omega_c r^{1-kappa} = Re(r^{i tau} Theta_c(theta)) for r < 0.3
for rr0, t0 in ((1e-2, np.pi / 4), (1e-5, np.pi / 4), (1e-3, 0.2)):
    Xp, Yp = np.array([-1 + rr0 * np.cos(t0)]), np.array([-1 + rr0 * np.sin(t0)])
    om = C.convex_fields(Xp, Yp, ('omega',))['omega'][0]
    pred = complex(mp.power(rr0, 1j * C.TAU) * Theta(t0)).real
    print(f'  r_c={rr0:.0e} theta={t0:.3f}: omega r^(1-kappa) = {om * rr0 ** (1 - C.KAPPA):.12f}, '
          f'Re(r^(i tau) Theta_c) = {pred:.12f}')

# meshes: Assumption 4.1 (h_j n / w_j bounded above and below, n = 8..1024)
mc = {}
for p in (1, 2, 3):
    for bet in sorted({1.25 * (p + 1) / C.SIGMA, (p + 1) / float(C.LAM2), 1.25 * (p + 1) / float(C.LAM2), 1.0}):
        for bc_ in (1.0, 2.0):
            lo, hi = C.mesh_check(bet, bc_)
            mc[f'{bet:.4f},{bc_:g}'] = (lo, hi)
print('  Assumption 4.1 check, min/max of h_j n / w_j over j and n = 8..1024:')
for k, (lo, hi) in mc.items():
    print(f'    beta,beta_c = {k}: [{lo:.4f}, {hi:.4f}]')
rep['mesh_check'] = mc
t = C.half_breakpoints(16, 2.0, 1.0)
print('  beta_c = 1 reproduces the power mesh: max|t_j - (j/n)^beta| =',
      float(np.abs(t - (np.arange(17) / 16) ** 2).max()))

# disk norms used to fix A: ||omega_0||_{B(0,1/4)} and ||omega_c||_{B(c,1/4)} (A = 1), polar Gauss-Legendre
def disk_norm(fun, center, th0, th1, R=0.25, nt=400, grade=True):
    gr, wr = np.polynomial.legendre.leggauss(40)
    gt, wt = np.polynomial.legendre.leggauss(nt)
    tot = 0.0
    edges = [0.0] + [R * 0.5 ** k for k in range(40, -1, -1)] if grade else [0.0, R]
    T = 0.5 * (th1 - th0) * (gt + 1) + th0
    WT = 0.5 * (th1 - th0) * wt
    for a, b in zip(edges[:-1], edges[1:]):
        Rr = 0.5 * (b - a) * (gr + 1) + a
        WR = 0.5 * (b - a) * wr
        RR, TT = np.meshgrid(Rr, T, indexing='ij')
        val = fun(center[0] + RR * np.cos(TT), center[1] + RR * np.sin(TT))
        tot += np.sum(val ** 2 * RR * WR[:, None] * WT[None, :])
    return np.sqrt(tot)


n0 = disk_norm(lambda X, Y: C.ORIG['fields'](X, Y, ('omega',))['omega'], (0.0, 0.0), np.pi / 2, 2 * np.pi)
nc = disk_norm(lambda X, Y: C.convex_fields(X, Y, ('omega',))['omega'], C.CORNER, 0.0, np.pi / 2)
n0f = disk_norm(lambda X, Y: C.ORIG['fields'](X, Y, ('omega',))['omega'], (0.0, 0.0), np.pi / 2, 2 * np.pi, R=0.6)
ncf = disk_norm(lambda X, Y: C.convex_fields(X, Y, ('omega',))['omega'], C.CORNER, 0.0, np.pi / 2, R=0.6)
print(f'  ||omega_0||_(B(0,1/4)) = {n0:.6e}, ||omega_c||_(B(c,1/4)) (A=1) = {nc:.6e}, ratio = {n0 / nc:.4f}')
print(f'  on radius 0.6: ||omega_0|| = {n0f:.6e}, ||omega_c|| (A=1) = {ncf:.6e}, ratio = {n0f / ncf:.4f}')
rep['disk_norms'] = dict(omega0_B025=n0, omegac_B025_A1=nc, ratio_B025=n0 / nc, omega0_B06=n0f, omegac_B06_A1=ncf)

# experiment 2: second re-entrant mode
coef2, res2, sv2, phm2 = C.wedge_mode(C.LAM2)
print(f'lambda_2 = {mp.nstr(C.LAM2, 15)} (task: 0.9085291898), |sin(3 pi l/2) + l| = '
      f'{mp.nstr(abs(mp.sin(3 * mp.pi * C.LAM2 / 2) + C.LAM2), 3)}; null vector residual {res2:.1e}, '
      f'smallest/largest singular value {sv2:.1e}; coefficients {[float(c) for c in coef2]}; max|Theta_2| at {phm2:.4f}')
c1, _, _, _ = C.wedge_mode(cr.SIGMA_MP)
print('  (same routine for sigma reproduces cr.COEF:', np.allclose([float(c) for c in c1], cr.COEF, rtol=1e-12, atol=1e-14),
      ')')
C.install('exp2')
for name, (X, Y) in {'x=-1': (-np.ones(200), rng.uniform(-1, 1, 200)), 'notch x=0,y>0': (np.zeros(200), rng.uniform(0, 1, 200)),
                     'notch y=0,x>0': (rng.uniform(0, 1, 200), np.zeros(200))}.items():
    fl2 = cr.fields(X, Y, ('psi', 'px', 'py'))
    print(f'  S_2 b boundary {name}: max|psi|,|psi_x|,|psi_y| = '
          + ', '.join(f'{float(np.abs(fl2[k]).max()):.1e}' for k in ('psi', 'px', 'py')))
Xq = pts[:, 0] * 0.9 + 0.4
Yq = pts[:, 1] * 0.9 + 0.2
ok = ~((Xq > -0.01) & (Yq > -0.01))
Xq, Yq = Xq[ok], Yq[ok]
g2 = lambda a, b, k: cr.fields(a, b, (k,))[k]
lap2 = lambda k: (-60 * g2(Xq, Yq, k) + 16 * (g2(Xq + h, Yq, k) + g2(Xq - h, Yq, k) + g2(Xq, Yq + h, k) + g2(Xq, Yq - h, k))
                  - (g2(Xq + 2 * h, Yq, k) + g2(Xq - 2 * h, Yq, k) + g2(Xq, Yq + 2 * h, k) + g2(Xq, Yq - 2 * h, k))) / (12 * h * h)
fl2 = cr.fields(Xq, Yq, ('omega', 'f'))
print('  S_2 b FD: omega vs -Lap psi', rel(-lap2('psi'), fl2['omega']), ' f vs -Lap omega', rel(-lap2('omega'), fl2['f']))
# S_2 is odd about the bisector theta = 5pi/4 (Theta_2 = 0 there); check along theta = pi and on the edge
# direction theta = 2pi^- (phi = 3pi/2, where Theta_2 = +1)
l2 = float(C.LAM2)
m1, m2 = l2 + 1, l2 - 1
Th2 = lambda ph: -4 * l2 * (coef2[2] * mp.cos(m2 * ph) + coef2[3] * mp.sin(m2 * ph))
for rr0 in (1e-2, 1e-4, 1e-6):
    o1 = cr.fields(np.array([-rr0]), np.array([0.0]), ('omega',))['omega'][0]
    o2 = cr.fields(np.array([rr0]), np.array([-1e-14 * rr0]), ('omega',))['omega'][0]
    o3 = cr.fields(np.array([-rr0 / np.sqrt(2)]), np.array([-rr0 / np.sqrt(2)]), ('omega',))['omega'][0]
    print(f'  S_2 b: r={rr0:.0e}: omega r^(1-lam2) at theta=pi: {o1 * rr0 ** (1 - l2):.6f} '
          f'(Theta_2(pi/2) = {float(Th2(mp.pi / 2)):.6f}); at theta=2pi^-: {o2 * rr0 ** (1 - l2):.6f} (Theta_2 = 1); '
          f'at theta=5pi/4: {o3 * rr0 ** (1 - l2):.1e}')
rep['exp2'] = dict(lam2=float(C.LAM2), coef=[float(c) for c in coef2], null_resid=res2)
json.dump(rep, open(os.path.join(C.HERE, 'results', 'verify.json'), 'w'), indent=1, default=float)
