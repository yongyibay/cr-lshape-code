"""Independent mpmath check of the manufactured omega = -Delta psi and f = Delta^2 psi used for loads and errors
(ref_solver.independent_fields_check: own sigma, own clamped-wedge null vector by SVD, own normalization,
derivatives by mp.diff) against ../main_numerics/cr_lshape_numerics.fields at 12 points."""
import json
import os

import ref_solver as rs

HERE = os.path.dirname(os.path.abspath(__file__))
pts = [(-0.3, 0.4), (0.5, -0.2), (-0.7, -0.9), (-0.01, -0.02), (-1e-4, 3e-4), (2e-6, -1e-6), (-0.5, 0.9),
       (0.9, -0.5), (-0.95, -0.05), (-0.2, 0.001), (0.001, -0.6), (-0.6, -0.6)]
res = rs.independent_fields_check(pts, dps=40)
res['max_rel_omega'] = max(p['rel_omega'] for p in res['points'])
res['max_rel_f'] = max(p['rel_f'] for p in res['points'])
json.dump(res, open(os.path.join(HERE, 'results', 'fields_check.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'points'}, indent=1))
for p in res['points']:
    print(p)
