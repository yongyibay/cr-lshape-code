#!/usr/bin/env python
"""Computer-assisted verification of the root structure of the clamped biharmonic wedge equation

        sin^2(lam*theta0) = lam^2 sin^2(theta0),      theta0 in {3*pi/2, pi/2},

i.e. of  f_eps(lam) := sin(theta0*lam) - eps*lam = 0,  eps = +1 or -1  (|sin theta0| = 1 at both angles).
In terms of the original signs:  sin(lam*theta0) = s*lam*sin(theta0)  <=>  f_eps = 0 with eps = s*sin(theta0).

What is proved (interval arithmetic, mpmath `iv` context, outward rounding):
  1. a-priori bound: no root with |Re lam| <= a and |Im lam| >= b                       (interval check of an inequality)
  2. interval Newton: existence, local uniqueness, simplicity and enclosures of roots   (per root)
  3. argument principle: exact number of zeros of f_eps in the rectangle [-a,a]x[-b,b]  (combinatorial winding count)
  4. independent second proof of completeness: exhaustive box subdivision of [0,a]x[0,b]
  5. lam = 1: the 4x4 clamped determinant for the basis {1, theta, cos 2theta, sin 2theta} (exact, sympy)
  6. the characteristic determinant identity for general lam (exact, sympy)
Cross-check (not interval, independent of `iv`): winding numbers recomputed from point values and a Lipschitz bound.

Run:  .venv/bin/python verify_wedge_roots.py > run_output.txt   (about 5 s; writes verify_wedge_roots_results.json)
Exit code 0 and the last line "ALL CHECKS PASSED" mean that every check succeeded.
Tested with Python 3, mpmath 1.3.0, sympy 1.14.0.
Written by an AI agent (Claude Fable 5.2), 2026-12-06. Not verified by the authors.
"""
import json
import os
import sys
import time

import sympy as sp
from mpmath import iv, mp, mpc, mpf

iv.dps = 34
mp.dps = 34

HERE = os.path.dirname(os.path.abspath(__file__))
FAILS = []


def check(cond, msg):
    print(("  [ok]   " if cond else "  [FAIL] ") + msg)
    if not cond:
        FAILS.append(msg)
    return cond


# ----------------------------------------------------------------------------------------------------------------
# complex interval arithmetic built only on real interval +,-,*,/ and real iv.sin, iv.cos, iv.exp
# a complex interval is a pair (re, im) of real intervals (a rectangle, hence convex)
# ----------------------------------------------------------------------------------------------------------------
def R(x):
    """real interval enclosing x (decimal string, int, mpf or interval)"""
    return iv.mpf(x)


def cadd(u, v):
    return (u[0] + v[0], u[1] + v[1])


def csub(u, v):
    return (u[0] - v[0], u[1] - v[1])


def cmul(u, v):
    return (u[0] * v[0] - u[1] * v[1], u[0] * v[1] + u[1] * v[0])


def cdiv(u, v):
    d = v[0] * v[0] + v[1] * v[1]
    assert d.a > 0, "division by a complex interval containing 0"
    n = cmul(u, (v[0], -v[1]))
    return (n[0] / d, n[1] / d)


def lo(x):
    return mpf(x.a)


def hi(x):
    return mpf(x.b)


def midp(x):
    return (mpf(x.a) + mpf(x.b)) / 2


def disjoint(u, v):
    return u[0].b < v[0].a or v[0].b < u[0].a or u[1].b < v[1].a or v[1].b < u[1].a


def has0(u):
    return (0 in u[0]) and (0 in u[1])


def csin(z):
    x, y = z
    e, en = iv.exp(y), iv.exp(-y)
    ch, sh = (e + en) / 2, (e - en) / 2
    return (iv.sin(x) * ch, iv.cos(x) * sh)


def ccos(z):
    x, y = z
    e, en = iv.exp(y), iv.exp(-y)
    ch, sh = (e + en) / 2, (e - en) / 2
    return (iv.cos(x) * ch, -(iv.sin(x) * sh))


class Angle:
    def __init__(self, name, num, den, sin_theta0):
        self.name = name
        self.th = iv.pi * num / den          # interval enclosing theta0
        self.th_mp = mp.pi * num / den
        self.sin_theta0 = sin_theta0         # exactly -1 (3pi/2) or +1 (pi/2)

    def f(self, eps, z):
        s = csin((self.th * z[0], self.th * z[1]))
        return (s[0] - eps * z[0], s[1] - eps * z[1])

    def df(self, eps, z):
        c = ccos((self.th * z[0], self.th * z[1]))
        return (self.th * c[0] - eps, self.th * c[1])

    def f_mp(self, eps, z):
        return mp.sin(self.th_mp * z) - eps * z

    def df_mp(self, eps, z):
        return self.th_mp * mp.cos(self.th_mp * z) - eps


def box(c, r):
    """complex interval: square of half-width r (mpf) centred at the complex point c (mpc)"""
    c = mpc(c)
    return (iv.mpf([c.real - r, c.real + r]), iv.mpf([c.imag - r, c.imag + r]))


def inside_interior(u, v):
    """u subset of the interior of v"""
    return (u[0].a > v[0].a and u[0].b < v[0].b and u[1].a > v[1].a and u[1].b < v[1].b)


def subset(u, v):
    return (u[0].a >= v[0].a and u[0].b <= v[0].b and u[1].a >= v[1].a and u[1].b <= v[1].b)


# ----------------------------------------------------------------------------------------------------------------
# 2. interval Newton.  For analytic f on a rectangle Z with centre m:  every zero z in Z satisfies
#    z = m - f(m)/q with q in hull f'(Z) (mean value in integral form, the rectangle f'(Z) is convex).
#    If 0 notin f'(Z): at most one zero in Z and it is simple.  If moreover N(Z) = m - f(m)/f'(Z) lies in the
#    interior of Z: exactly one zero in Z (Brouwer), and it lies in N(Z).
# ----------------------------------------------------------------------------------------------------------------
def newton_enclosure(ang, eps, z0):
    z0 = mpc(z0)
    for _ in range(8):                                   # polish the approximation (non-rigorous)
        z0 = z0 - ang.f_mp(eps, z0) / ang.df_mp(eps, z0)
    rad = mpf(10) ** (-25)
    Z = box(z0, rad)
    m = (iv.mpf(z0.real), iv.mpf(z0.imag))
    dZ = ang.df(eps, Z)
    if has0(dZ):
        return None
    N = csub(m, cdiv(ang.f(eps, m), dZ))
    if not inside_interior(N, Z):
        return None
    return N, z0


def uniqueness_box(ang, eps, z0):
    """largest tested square around z0 on which 0 notin f'(square): contains at most one zero"""
    for r in ("0.3", "0.2", "0.15", "0.1", "0.07", "0.05", "0.03", "0.02", "0.01", "0.005"):
        Z = box(z0, mpf(r))
        if not has0(ang.df(eps, Z)):
            return Z, r
    return None, None


# ----------------------------------------------------------------------------------------------------------------
# 3. argument principle with a combinatorial winding count.
#    The boundary of the rectangle is cut into pieces; on each piece the interval image B of f is a rectangle
#    (convex) that must not contain 0.  Each piece gets a state
#        U: Im B > 0,   L: Im B < 0,   P: 0 in Im B and Re B > 0,   N: 0 in Im B and Re B < 0.
#    Consecutive pieces share a point, so U|L and P|N are never adjacent.  A continuous argument stays in an
#    interval of length < pi on each piece (convex image not containing 0), so the winding number of the image
#    curve around 0 is the signed number of crossings of the negative real axis,
#        #(U -> N..N -> L) - #(L -> N..N -> U),
#    and equally the signed number of crossings of the positive real axis,
#        #(L -> P..P -> U) - #(U -> P..P -> L).
#    Both are computed and must agree.  By the argument principle this is the number of zeros inside.
# ----------------------------------------------------------------------------------------------------------------
def state_of(B):
    if B[1].a > 0:
        return "U"
    if B[1].b < 0:
        return "L"
    if B[0].a > 0:
        return "P"
    if B[0].b < 0:
        return "N"
    return None                                           # contains 0 (or touches): refine


def winding_from_states(states):
    n = len(states)
    anchors = [i for i, s in enumerate(states) if s in "UL"]
    if not anchors:
        return 0, 0
    st = states[anchors[0]:] + states[:anchors[0]]        # cyclic rotation: starts with U or L
    st.append(st[0])
    wpos = wneg = 0
    prev = st[0]
    run = None
    for i in range(1, len(st)):
        s = st[i]
        if s in "PN":
            assert run in (None, s), "P and N pieces adjacent: impossible"
            run = s
        else:
            if run is None:
                assert s == prev, "U and L pieces adjacent: impossible"
            elif s != prev:
                if run == "P":
                    wpos += 1 if (prev == "L" and s == "U") else -1
                else:
                    wneg += 1 if (prev == "U" and s == "L") else -1
            prev, run = s, None
    return wpos, wneg


def rectangle_edges(rect):
    """counterclockwise boundary of [x0,x1]x[y0,y1] (decimal strings); corners as interval points"""
    x0, x1, y0, y1 = [R(v) for v in rect]
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [(c[k], c[(k + 1) % 4]) for k in range(4)]


def sym_rect(a, b):
    return ("-" + a, a, "-" + b, b)


def count_zeros_argument_principle(ang, eps, rect, n0=64, maxdepth=40):
    states = []
    npieces = 0
    for (P0, P1) in rectangle_edges(rect):
        dx, dy = P1[0] - P0[0], P1[1] - P0[1]
        stack = [(mpf(k) / n0, mpf(k + 1) / n0, 0) for k in range(n0)][::-1]   # dyadic, exact
        while stack:
            t0, t1, depth = stack.pop()
            T = iv.mpf([t0, t1])
            z = (P0[0] + T * dx, P0[1] + T * dy)
            s = state_of(ang.f(eps, z))
            if s is None:
                if depth >= maxdepth:
                    raise RuntimeError("cannot separate f from 0 on the contour (root on the contour?)")
                tm = (t0 + t1) / 2
                stack.append((tm, t1, depth + 1))
                stack.append((t0, tm, depth + 1))
            else:
                states.append(s)
                npieces += 1
    wpos, wneg = winding_from_states(states)
    assert wpos == wneg, "inconsistent crossing counts"
    return wpos, npieces


# cross-check without interval arithmetic: point values (34 digits) and a Lipschitz bound.
# On a piece with midpoint m and half-length h:  f(piece) lies in the disc D(f(m), L*h),
# L = theta0*cosh(theta0*max|Im|) + 1 >= sup |f'|.  The disc is convex; same states as above.
def count_zeros_lipschitz(ang, eps, rect, n0=64, maxdepth=40):
    x0, x1, y0, y1 = [mpf(v) for v in rect]
    corners = [mpc(x0, y0), mpc(x1, y0), mpc(x1, y1), mpc(x0, y1)]
    states = []
    for k in range(4):
        P0, P1 = corners[k], corners[(k + 1) % 4]
        length = abs(P1 - P0)
        stack = [(mpf(j) / n0, mpf(j + 1) / n0, 0) for j in range(n0)][::-1]
        while stack:
            t0, t1, depth = stack.pop()
            m = P0 + (t0 + t1) / 2 * (P1 - P0)
            h = (t1 - t0) / 2 * length
            ymax = max(abs((P0 + t0 * (P1 - P0)).imag), abs((P0 + t1 * (P1 - P0)).imag))
            rho = (ang.th_mp * mp.cosh(ang.th_mp * ymax) + 1) * h * mpf("1.001") + mpf(10) ** (-20)
            w = ang.f_mp(eps, m)
            if abs(w) <= rho * mpf("1.001"):
                if depth >= maxdepth:
                    raise RuntimeError("Lipschitz count: cannot separate f from 0")
                tm = (t0 + t1) / 2
                stack.append((tm, t1, depth + 1))
                stack.append((t0, tm, depth + 1))
                continue
            if w.imag > rho:
                states.append("U")
            elif w.imag < -rho:
                states.append("L")
            else:
                states.append("P" if w.real > 0 else "N")
        # (adjacent discs share a point of the curve, so the adjacency rules hold as before)
    wpos, wneg = winding_from_states(states)
    assert wpos == wneg
    return wpos, len(states)


# ----------------------------------------------------------------------------------------------------------------
# 4. exhaustive subdivision of Q = [0,a]x[0,b]  (f(conj z) = conj f(z): the zero set is symmetric in the real axis)
#    every sub-box is either zero-free (0 notin f(box), natural or mean-value enclosure) or contained in one of the
#    uniqueness squares found in step 2 (and then it is zero-free unless it meets the enclosure of that square's
#    zero).  Hence the zeros in Q are exactly the verified ones whose enclosures lie in Q.
# ----------------------------------------------------------------------------------------------------------------
def exhaustive(ang, eps, a, b, ubx, encl, maxdepth=60):
    A, Bm = R(a), R(b)
    stack = [(iv.mpf([0, A.b]), iv.mpf([0, Bm.b]), 0)]
    nfree = 0
    used = set()
    while stack:
        X, Y, depth = stack.pop()
        Z = (X, Y)
        F = ang.f(eps, Z)
        if not has0(F):
            nfree += 1
            continue
        m = (iv.mpf(X.mid), iv.mpf(Y.mid))
        F2 = cadd(ang.f(eps, m), cmul(ang.df(eps, Z), csub(Z, m)))          # mean-value form
        if not has0(F2):
            nfree += 1
            continue
        hit = [i for i, U in enumerate(ubx) if subset(Z, U)]
        if hit:
            # the only zero in the uniqueness square U_i lies in the enclosure encl[i]
            if disjoint(Z, encl[hit[0]]):
                nfree += 1
            else:
                used.add(hit[0])
            continue
        if depth >= maxdepth:
            raise RuntimeError("exhaustive search did not terminate at box %s %s" % (X, Y))
        if X.delta >= Y.delta:
            xm = X.mid
            stack.append((iv.mpf([X.a, xm]), Y, depth + 1))
            stack.append((iv.mpf([xm, X.b]), Y, depth + 1))
        else:
            ym = Y.mid
            stack.append((X, iv.mpf([Y.a, ym]), depth + 1))
            stack.append((X, iv.mpf([ym, Y.b]), depth + 1))
    return nfree, used


# ----------------------------------------------------------------------------------------------------------------
def candidates(ang, eps, a, b):
    """non-rigorous search for approximate roots with 0 <= Re <= a, Im >= 0 (only used to seed the proofs)"""
    out = []
    a, b = float(mpf(a)), float(mpf(b))
    nx, ny = int(a / 0.11) + 2, int(b / 0.13) + 2
    for i in range(nx + 1):
        for j in range(ny + 1):
            z = mpc(a * i / nx, b * j / ny)
            try:
                for _ in range(60):
                    step = ang.f_mp(eps, z) / ang.df_mp(eps, z)
                    z = z - step
                    if abs(step) < mpf(10) ** (-28):
                        break
                else:
                    continue
            except ZeroDivisionError:
                continue
            if abs(z.imag) < mpf(10) ** (-20):
                z = mpc(z.real, 0)
            if z.imag < 0:
                z = z.conjugate()
            if z.real < -mpf(10) ** (-20) or z.real > a + 0.5 or z.imag > b + 0.5:
                continue
            if abs(z.real) < mpf(10) ** (-20):
                z = mpc(0, z.imag)
            if all(abs(z - w) > mpf(10) ** (-15) for w in out):
                out.append(z)
    return sorted(out, key=lambda w: (w.real, w.imag))


def dec_down(x, n=20):
    """decimal string with n decimals that is <= x (outward rounding of a lower bound)"""
    k = int(mp.floor(x * mpf(10) ** n)) - 1
    return _dec(k, n)


def dec_up(x, n=20):
    k = int(mp.ceil(x * mpf(10) ** n)) + 1
    return _dec(k, n)


def _dec(k, n):
    sgn = "-" if k < 0 else ""
    k = abs(k)
    return "%s%d.%0*d" % (sgn, k // 10 ** n, n, k % 10 ** n)


def digits(x):
    return mp.nstr(x, 16, strip_zeros=False)


def analyse(ang, a, b, results, label):
    """full analysis of f_{+1}, f_{-1} for one angle in the rectangle |Re| <= a, |Im| <= b"""
    print("\n=== theta0 = %s, rectangle |Re lam| <= %s, |Im lam| <= %s  (%s) ===" % (ang.name, a, b, label))
    A, Bm = R(a), R(b)
    # 1. a-priori bound.  A root lam = x+iy satisfies sinh(theta0|y|) <= |sin(theta0 lam)| = |lam|, and
    #    g(y) = sinh(theta0 y) - sqrt(a^2+y^2) is increasing for y>0 (g' >= theta0 - 1 > 0).
    g = (iv.exp(ang.th * Bm) - iv.exp(-ang.th * Bm)) / 2 - iv.sqrt(A * A + Bm * Bm)
    check(g.a > 0 and (ang.th - 1).a > 0,
          "a-priori: sinh(theta0*b) - sqrt(a^2+b^2) >= %s > 0, so no root with |Re| <= a, |Im| >= b" % mp.nstr(lo(g), 6))
    out = {"angle": ang.name, "a": a, "b": b, "eq": {}}
    for eps in (1, -1):
        s = eps * ang.sin_theta0
        eqname = "sin(lam*theta0) = %s lam*sin(theta0)   [f = sin(theta0*lam) %s lam]" % ("+" if s > 0 else "-", "-" if eps > 0 else "+")
        print(" equation " + eqname)
        cands = candidates(ang, eps, a, b)
        roots, ubx = [], []
        for z0 in cands:
            exact = None
            if z0 == 0:
                exact = 0
            elif abs(z0 - 1) < mpf(10) ** (-20):
                exact = 1
            if exact is not None:
                # lam = 0 and lam = 1 are exact roots: f(0) = 0, and f(1) = sin(theta0) - eps = 0 iff eps = sin(theta0)
                z0 = mpc(exact, 0)
                ok_exact = (exact == 0) or (eps == ang.sin_theta0)
                check(ok_exact and has0(ang.f(eps, (iv.mpf(exact), iv.mpf(0)))), "lam = %d is an exact root" % exact)
                encl = (iv.mpf(exact), iv.mpf(0))
            else:
                res = newton_enclosure(ang, eps, z0)
                if not check(res is not None, "interval Newton: unique simple root near %s %+si" % (digits(z0.real), digits(z0.imag))):
                    continue
                encl, z0 = res
            U, r = uniqueness_box(ang, eps, z0)
            check(U is not None, "  f' != 0 on the square of half-width %s around it (at most one root there; simple)" % r)
            if z0.imag == 0 and exact is None:
                # the square is symmetric in the real axis and contains exactly one root, hence the root is real
                encl = (encl[0], iv.mpf(0))
            roots.append({"re": encl[0], "im": encl[1], "z0": z0, "exact": exact, "r": r})
            ubx.append(U)
        # multiplicity-weighted count predicted from the verified roots: 0 (once), each root with Re>0 and its
        # negative (f odd), complex ones with their conjugates
        inrect = [rt for rt in roots if rt["re"].b <= A.a and rt["im"].b <= Bm.a]
        pred = 0
        for rt in inrect:
            if rt["exact"] == 0:
                pred += 1
            elif rt["im"].b == 0 and rt["im"].a == 0:
                pred += 2
            else:
                pred += 4
        t = time.time()
        N, npieces = count_zeros_argument_principle(ang, eps, sym_rect(a, b))
        check(N == pred, "argument principle (interval, %d pieces, %.1fs): %d zeros in the rectangle = %d verified ones "
              "(0, and +-/conjugates of the roots below)" % (npieces, time.time() - t, N, pred))
        N2, np2 = count_zeros_lipschitz(ang, eps, sym_rect(a, b))
        check(N2 == N, "cross-check, Lipschitz/point-value winding count (%d pieces): %d" % (np2, N2))
        t = time.time()
        nfree, used = exhaustive(ang, eps, a, b, ubx, [(rt["re"], rt["im"]) for rt in roots])
        inq = sorted(i for i in range(len(roots)) if roots[i]["re"].b <= A.a and roots[i]["im"].b <= Bm.a)
        check(sorted(used) == inq,
              "exhaustive subdivision of [0,a]x[0,b] (%d zero-free boxes, %.1fs): zeros are exactly the %d verified ones"
              % (nfree, time.time() - t, len(inq)))
        lst = []
        for rt in inrect:
            wid = max(hi(rt["re"]) - lo(rt["re"]), hi(rt["im"]) - lo(rt["im"]))
            print("    root  %s %s   (enclosure width %s, uniqueness square half-width %s)" % (
                digits(midp(rt["re"])), ("+- %s i" % digits(midp(rt["im"]))) if rt["im"].b > 0 else "(real)", mp.nstr(wid, 3), rt["r"]))
            lst.append({"re": [dec_down(lo(rt["re"])), dec_up(hi(rt["re"]))],
                        "im": [dec_down(lo(rt["im"])), dec_up(hi(rt["im"]))]})
        out["eq"]["f = sin(theta0*lam) %s lam" % ("-" if eps > 0 else "+")] = {
            "original_sign": "+" if s > 0 else "-", "zeros_in_rectangle_with_multiplicity": int(N), "roots_Re>=0_Im>=0": lst}
        results.setdefault("_roots", {}).setdefault(ang.name, {})[(eps, a)] = inrect
    results[label] = out
    return out


def table_check(found, table, name):
    """each tabulated value (10 decimals) must agree with a verified enclosure to within 0.5e-10 (correct rounding)"""
    half = mpf("0.5e-10")
    allr = []
    for key, lst in found.items():
        allr += [(key[0], rt) for rt in lst]
    for (tre, tim) in table:
        ok = False
        for eps, rt in allr:
            dre = max(abs(lo(rt["re"]) - mpf(tre)), abs(hi(rt["re"]) - mpf(tre))) + mpf(10) ** (-30)
            dim = max(abs(lo(rt["im"]) - mpf(tim)), abs(hi(rt["im"]) - mpf(tim))) + mpf(10) ** (-30)
            if dre < half and dim < half:
                ok = True
        check(ok, "%s: table value %s %s is the correct 10-decimal rounding of a verified root" % (
            name, tre, ("+- %s i" % tim) if tim != "0" else ""))


# ----------------------------------------------------------------------------------------------------------------
# 5., 6. exact symbolic checks
# ----------------------------------------------------------------------------------------------------------------
def symbolic_checks(results):
    print("\n=== exact symbolic checks (sympy) ===")
    lam, th, t0 = sp.symbols("lambda theta theta0")

    def clamped_matrix(basis):
        rows = []
        for point in (0, t0):
            rows.append([b.subs(th, point) for b in basis])
            rows.append([sp.diff(b, th).subs(th, point) for b in basis])
        return sp.Matrix(rows)

    # general lam: Phi in span{cos((lam+1)theta), sin((lam+1)theta), cos((lam-1)theta), sin((lam-1)theta)},
    # clamped conditions Phi = Phi' = 0 at theta = 0 and theta = theta0  (u = r^{1+lam} Phi, du/dn = r^lam Phi')
    basis = [sp.cos((lam + 1) * th), sp.sin((lam + 1) * th), sp.cos((lam - 1) * th), sp.sin((lam - 1) * th)]
    D = clamped_matrix(basis).det()
    F = sp.sin(lam * t0) ** 2 - lam ** 2 * sp.sin(t0) ** 2
    diff = sp.simplify((D + 4 * F).rewrite(sp.exp))
    check(diff == 0, "det of the clamped 4x4 system (generic basis) = -4*(sin^2(lam*theta0) - lam^2 sin^2(theta0))")
    for b in basis:
        u = sp.symbols("r", positive=True) ** (1 + lam) * b
        r = sp.symbols("r", positive=True)
        lap = lambda w: sp.diff(w, r, 2) + sp.diff(w, r) / r + sp.diff(w, th, 2) / r ** 2
        assert sp.simplify(lap(lap(u))) == 0
    check(True, "the four generic basis functions r^(1+lam)*{cos,sin}((lam+-1)theta) are biharmonic")

    # lam = 1: basis r^2 {1, theta, cos 2theta, sin 2theta}
    basis1 = [sp.Integer(1), th, sp.cos(2 * th), sp.sin(2 * th)]
    r = sp.symbols("r", positive=True)
    lap = lambda w: sp.diff(w, r, 2) + sp.diff(w, r) / r + sp.diff(w, th, 2) / r ** 2
    check(all(sp.simplify(lap(lap(r ** 2 * b))) == 0 for b in basis1), "r^2*{1, theta, cos 2theta, sin 2theta} are biharmonic")
    M1 = clamped_matrix(basis1)
    D1 = sp.simplify(M1.det())
    target = 8 * sp.sin(t0) * (sp.sin(t0) - t0 * sp.cos(t0))
    check(sp.simplify(sp.expand_trig(D1 - target)) == 0, "lam = 1 determinant D1(theta0) = 8 sin(theta0) (sin(theta0) - theta0 cos(theta0))")
    check(sp.simplify(sp.expand_trig(D1 + 4 * sp.diff(F, lam).subs(lam, 1))) == 0, "D1(theta0) = -4 * dF/dlam at lam = 1  (F = sin^2(lam theta0) - lam^2 sin^2 theta0)")
    print("    M1(theta0) =", M1.tolist())
    # lam = 0 (not asked; for completeness): basis r*{cos, sin, theta cos, theta sin}
    basis0 = [sp.cos(th), sp.sin(th), th * sp.cos(th), th * sp.sin(th)]
    check(all(sp.simplify(lap(lap(r * b))) == 0 for b in basis0), "r*{cos, sin, theta cos, theta sin}(theta) are biharmonic")
    D0 = sp.simplify(clamped_matrix(basis0).det())
    check(sp.simplify(D0 - (sp.sin(t0) ** 2 - t0 ** 2)) == 0 or sp.simplify(D0 + (sp.sin(t0) ** 2 - t0 ** 2)) == 0,
          "lam = 0 determinant = %s (nonzero for theta0 > 0): lam = 0 carries no clamped mode either" % D0)
    vals = {}
    for nm, ang in (("3pi/2", 3 * sp.pi / 2), ("pi/2", sp.pi / 2)):
        v = sp.simplify(M1.subs(t0, ang).det())
        rk = M1.subs(t0, ang).rank()
        vals[nm] = str(v)
        check(v == 8 and rk == 4, "theta0 = %s: D1 = %s, rank 4: lam = 1 carries no nonzero clamped mode" % (nm, v))
    results["lambda_1_determinant"] = {"formula": "8*sin(theta0)*(sin(theta0) - theta0*cos(theta0))", "values": vals,
                                       "matrix_rows": "Phi(0), Phi'(0), Phi(theta0), Phi'(theta0); columns 1, theta, cos 2theta, sin 2theta"}


def selftest_interval_functions():
    """sanity test of iv.sin, iv.cos, iv.exp against exact rational Taylor enclosures (not part of the proof)"""
    from fractions import Fraction
    import random
    random.seed(1)
    ok = True

    def taylor(kind, q, terms=80):
        s = Fraction(0)
        term = Fraction(1)
        k = 0
        ssin = scos = sexp = Fraction(0)
        for k in range(terms):
            sexp += term
            if k % 4 == 0:
                scos += term
            elif k % 4 == 1:
                ssin += term
            elif k % 4 == 2:
                scos -= term
            else:
                ssin -= term
            term = term * q / (k + 1)
        rem = abs(term) * 2 * (3 ** 13)       # |q| <= 13: tail <= |q|^n/n! * e^{|q|}, crude
        return {"sin": ssin, "cos": scos, "exp": sexp}[kind], rem

    for _ in range(60):
        q = Fraction(random.randint(-13 * 10 ** 6, 13 * 10 ** 6), 10 ** 6)
        w = Fraction(random.randint(0, 10 ** 5), 10 ** 6)
        for kind, fn in (("sin", iv.sin), ("cos", iv.cos), ("exp", iv.exp)):
            val, rem = taylor(kind, q)
            lo = iv.mpf(val.numerator - 0) / iv.mpf(val.denominator) - iv.mpf(rem.numerator) / iv.mpf(rem.denominator)
            hi = iv.mpf(val.numerator - 0) / iv.mpf(val.denominator) + iv.mpf(rem.numerator) / iv.mpf(rem.denominator)
            for X in (iv.mpf(q.numerator) / iv.mpf(q.denominator),
                      iv.mpf([float(q - w), float(q + w)])):
                Y = fn(X)
                if not (Y.a <= hi.b and Y.b >= lo.a):        # enclosure must meet the exact value's enclosure
                    ok = False
    check(ok, "self-test: iv.sin/cos/exp enclosures contain exact-rational Taylor values at 60 random points (point and wide intervals)")


def selftest_winding(A32, A12):
    """the two winding counters on small rectangles with a known number of zeros, and on a large one"""
    print("\n=== self-test of the zero counters ===")
    tests = [(A32, 1, ("0.4", "0.7", "-0.1", "0.1"), 1), (A32, -1, ("0.4", "0.7", "-0.1", "0.1"), 0),
             (A32, -1, ("0.8", "1.1", "-0.1", "0.1"), 2), (A32, -1, ("0.95", "1.1", "-0.1", "0.1"), 1),
             (A32, 1, ("1.5", "1.7", "0.1", "0.3"), 1), (A32, 1, ("1.5", "1.7", "-0.1", "0.1"), 0),
             (A32, 1, ("-0.3", "0.3", "-0.3", "0.3"), 1), (A12, -1, ("2.5", "3", "1", "1.25"), 1),
             (A12, 1, ("0.5", "1.5", "-0.5", "0.5"), 1), (A12, 1, ("1.5", "4.5", "-3", "3"), 0)]
    ok = True
    for ang, eps, rect, expected in tests:
        n1, _ = count_zeros_argument_principle(ang, eps, rect)
        n2, _ = count_zeros_lipschitz(ang, eps, rect)
        ok = ok and n1 == expected and n2 == expected
    check(ok, "both counters return the known number of zeros (0, 1 or 2) on %d small test rectangles" % len(tests))
    # edges 1.6e-5 from the root sigma = 0.54448373678...: forces adaptive refinement
    n_in, p_in = count_zeros_argument_principle(A32, 1, ("0.4", "0.5445", "-0.1", "0.1"))
    n_out, p_out = count_zeros_argument_principle(A32, 1, ("0.4", "0.54448", "-0.1", "0.1"))
    check(n_in == 1 and n_out == 0 and p_in > 256 and p_out > 256,
          "edge at 0.5445 (root inside): %d zero, %d pieces; edge at 0.54448 (root outside): %d zeros, %d pieces" % (n_in, p_in, n_out, p_out))
    try:
        count_zeros_argument_principle(A32, -1, ("0.5", "1", "-0.1", "0.1"))
        refused = False
    except RuntimeError:
        refused = True
    check(refused, "a contour through the root lam = 1 is refused (no count returned)")
    # large rectangle |Re| <= 10, |Im| <= 2 at 3pi/2: compare with the number of numerically found roots
    tot = 0
    for eps in (1, -1):
        c = [z for z in candidates(A32, eps, "10", "2") if z.real <= 10 and z.imag <= 2]
        pred = sum(1 if z == 0 else (2 if z.imag == 0 else 4) for z in c)
        n1, np1 = count_zeros_argument_principle(A32, eps, sym_rect("10", "2"))
        n2, _ = count_zeros_lipschitz(A32, eps, sym_rect("10", "2"))
        check(n1 == pred == n2, "3pi/2, |Re| <= 10, |Im| <= 2, eps = %+d: %d zeros (interval count, %d pieces) = Lipschitz count = "
              "number found by Newton search" % (eps, n1, np1))
        tot += n1
    return tot


def main():
    t_start = time.time()
    results = {}
    selftest_interval_functions()
    symbolic_checks(results)

    A32 = Angle("3pi/2", 3, 2, -1)
    A12 = Angle("pi/2", 1, 2, +1)
    selftest_winding(A32, A12)

    analyse(A32, "1.6", "1", results, "A: 3pi/2, 0 < Re <= 1.6")
    analyse(A32, "2.6", "1", results, "C: 3pi/2, 0 < Re <= 2.6")
    analyse(A12, "2.8", "2", results, "B: pi/2, 0 < Re <= 2.8")
    analyse(A12, "6", "2", results, "C: pi/2, 0 < Re <= 6")

    print("\n=== table of the paper (10 decimals) ===")
    rts = results.pop("_roots")
    table_check({k: v for k, v in rts["3pi/2"].items() if k[1] == "2.6"},
                [("0.5444837368", "0"), ("0.9085291898", "0"), ("1.6292573768", "0.2312505471"), ("2.3013270607", "0.3158367455")], "3pi/2")
    table_check({k: v for k, v in rts["pi/2"].items() if k[1] == "6"},
                [("2.7395933563", "1.1190245343"), ("4.8082507613", "1.4639281217")], "pi/2")

    print("  strips covered: 3pi/2: 0 < Re lam <= 2.6;  pi/2: 0 < Re lam <= 6;  no root other than the tabulated ones and lam = 1")

    # claims (A), (B) spelled out from the verified data
    print("\n=== claims ===")
    rA = rts["3pi/2"]
    plus = [rt for rt in rA[(1, "1.6")] if rt["exact"] != 0]
    minus = [rt for rt in rA[(-1, "1.6")] if rt["exact"] != 0]
    check(len(plus) == 1 and plus[0]["im"].b == 0 and len(minus) == 2 and all(rt["im"].b == 0 for rt in minus)
          and minus[1]["exact"] == 1 and minus[0]["re"].b < 1,
          "(A) 3pi/2: roots with 0 < Re lam <= 1.6 are exactly sigma (sin(3pi lam/2) = lam), lam_2 and 1 (sin(3pi lam/2) = -lam); all simple")
    nxt = [rt for e in (1, -1) for rt in rA[(e, "2.6")] if rt["re"].a > R("1.6").b]
    check(len(nxt) == 2 and min(rt["re"].a for rt in nxt) > mpf("1.629"),
          "(A) 3pi/2: the next roots (two conjugate pairs, 1.629.. and 2.301..) have real part >= %s > 1.6" % mp.nstr(min(lo(rt["re"]) for rt in nxt), 12))
    rB = rts["pi/2"]
    pB = [rt for rt in rB[(1, "2.8")] if rt["exact"] != 0]
    mB = [rt for rt in rB[(-1, "2.8")] if rt["exact"] != 0]
    check(len(pB) == 1 and pB[0]["exact"] == 1 and len(mB) == 1 and mB[0]["im"].a > 1,
          "(B) pi/2: roots with 0 < Re lam <= 2.8 are exactly lam = 1 and kappa +- i tau = %s +- %s i (simple)"
          % (digits(midp(mB[0]["re"])), digits(midp(mB[0]["im"]))))

    results["all_checks_passed"] = not FAILS
    results["failed"] = FAILS
    results["precision_digits"] = iv.dps
    results["runtime_seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(HERE, "verify_wedge_roots_results.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    print("\n%s  (%.0f s)" % ("ALL CHECKS PASSED" if not FAILS else "FAILED: %d checks" % len(FAILS), time.time() - t_start))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
