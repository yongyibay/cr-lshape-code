"""Roots of sin^2(theta*lam) = lam^2 (theta = 3pi/2, pi/2) with Re lam > 0, by the analytic count of Appendix A.

Real roots: bisection on sin(theta*lam) -+ lam in (0, 1].
Nonreal roots in the upper half-plane: for each branch j with j*pi > g(0+), the unique eta > 0 with
g(eta) = theta*sin t(eta)*cosh(theta*eta) - t(eta) = j*pi, t(eta) = arccos(eta/sinh(theta*eta)),
and lam = (j*pi + t)/theta + i*eta, a root of sin(theta*lam) = (-1)^j lam.
AI-written (Claude Opus 5.5, 2026-12-07). Run: python branch_roots.py   (needs mpmath)
"""
import mpmath as m

m.mp.dps = 30


def bisect(f, a, b, it=200):
    fa = f(a)
    for _ in range(it):
        c = (a + b) / 2
        if (f(c) < 0) == (fa < 0):
            a, fa = c, f(c)
        else:
            b = c
    return (a + b) / 2


for th, lab, xmax in [(3 * m.pi / 2, "3pi/2", 2.6), (m.pi / 2, "pi/2", 6)]:
    print(f"theta = {lab}: roots with 0 < Re lam <= {xmax}")
    # real roots (sign changes on a fine grid of (0,1]; lam = 1 checked separately)
    for eps in (1, -1):
        f = lambda x: m.sin(th * x) - eps * x
        grid = [m.mpf(k) / 1000 for k in range(1, 1000)]
        for a, b in zip(grid, grid[1:]):
            if f(a) * f(b) < 0:
                print("  real ", m.nstr(bisect(f, a, b), 12), " factor sign", eps)
        if abs(f(m.mpf(1))) < m.mpf(10) ** -25:
            print("  real  1 (spurious)  factor sign", eps)
    g0 = m.sqrt(th ** 2 - 1) - m.acos(1 / th)
    print("  g(0+) =", m.nstr(g0, 8))
    T = lambda y: m.acos(y / m.sinh(th * y))
    j = 0
    while True:
        lower = (j * m.pi + m.acos(1 / th)) / th
        if lower > xmax:
            print(f"  branch j={j}: Re lam > {m.nstr(lower, 4)} > {xmax}; stop")
            break
        if j * m.pi > g0:
            g = lambda y: th * m.sin(T(y)) * m.cosh(th * y) - T(y) - j * m.pi
            b = m.mpf(1)
            while g(b) < 0:
                b *= 2
            y = bisect(g, m.mpf("1e-20"), b)
            lam = m.mpc((j * m.pi + T(y)) / th, y)
            res = abs(m.sin(th * lam) - (-1) ** j * lam)
            print(f"  branch j={j}: lam = {m.nstr(lam, 12)}  (residual {m.nstr(res, 3)})")
        j += 1
