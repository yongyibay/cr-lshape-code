"""Roots of the clamped wedge equation sin^2(lam*w) = lam^2 sin^2(w) (psi ~ r^{1+lam}) for w = 3pi/2 and pi/2,
and the grading thresholds (p+1)/sigma, (p+1)/kappa of the SINUM draft (Table 2.1). AI-written 2026-12-06.
Run: python main_numerics/corner_exponents.py"""
import mpmath as mp
mp.mp.dps = 30


def roots(w, guesses):
    out = set()
    for g in guesses:
        for sgn in (1, -1):
            try:
                z = mp.findroot(lambda l: mp.sin(l * w) - sgn * l * mp.sin(w), g)
            except Exception:
                continue
            if mp.re(z) > 1e-8 and abs(mp.sin(z * w) ** 2 - z ** 2 * mp.sin(w) ** 2) < 1e-20:
                out.add((round(float(mp.re(z)), 10), round(abs(float(mp.im(z))), 10)))
    return sorted(out)


gs = [mp.mpc(a, b) for a in [0.3, 0.5, 0.6, 0.9, 1.0, 1.2, 1.6, 2.0, 2.3, 2.7, 3.0, 3.5, 4, 4.8]
      for b in [0, 0.2, 0.5, 1.0, 1.2, 1.5]]
print("270 deg (lam = 1 is spurious):", roots(3 * mp.pi / 2, gs))
print("90 deg (lam = 1 is spurious):", roots(mp.pi / 2, gs))
s = mp.findroot(lambda l: mp.sin(1.5 * mp.pi * l) - l, 0.54)
k = mp.re(mp.findroot(lambda l: mp.sin(mp.pi / 2 * l) ** 2 - l ** 2, mp.mpc(2.74, 1.12)))
print("sigma =", s, " (p+1)/sigma:", [mp.nstr((p + 1) / s, 6) for p in (1, 2, 3)], " (2 sigma-1)^(-1/2) =", mp.nstr((2 * s - 1) ** -0.5, 5))
print("kappa =", k, " (p+1)/kappa:", [mp.nstr((p + 1) / k, 6) for p in (1, 2, 3)])
