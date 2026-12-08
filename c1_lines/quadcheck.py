"""quadrature check for the C^{p-1}-across spaces: default rule (q=10, 40 levels, hq=1/8) vs finer rules
(AI-written, Claude 2026-12-07)"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import c1lines as c1
rows = []
for p, n, beta in ((2, 16, 1.0), (3, 16, 3.0), (3, 32, 2.0)):
    for q, lev, hq in ((10, 40, 1 / 8), (14, 50, 1 / 16), (20, 60, 1 / 16)):
        d = c1.Disc2DS(c1.Space1DS(p, n, beta, q=q, levels=lev, hq=hq))
        Fl, Ol, OM = d.grid_pass(); d.factor(); d.build_G(); wh, _ = d.solve_cr(Fl)
        err = d.errors(wh, OM)[0]; best = d.errors(d.mass_solve(Ol), OM)[0]
        rows.append(dict(p=p, n=n, beta=beta, q=q, levels=lev, hq=hq, err=err, best=best))
        print(f"cmax p={p} n={n} beta={beta} q={q} levels={lev} hq={hq:.4f}: err={err:.12e} best={best:.12e}", flush=True)
c1.cr.dump(os.path.join(HERE, 'results', 'quadcheck.json'), dict(rows=rows))
