"""Independent c1 check: omega_h / r^(sigma-1) on the bisector direction (-1,-1)/sqrt2,
where Theta1 = max Theta1 = 1 in the convention of the paper; own double-precision solver cr_double.py."""
import sys
import numpy as np
from scipy.interpolate import BSpline
import cr_double as M
kind, p, beta, bc, n = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
s = M.solve(M.full_mesh(n, n, beta, bc), p, kind)
r = 10.0 ** -np.arange(1, 7)
x = -r / np.sqrt(2)
B = BSpline.design_matrix(x[::-1], s['T'], p).toarray()[::-1]
w = np.einsum('ij,jk,ik->i', B, s['C'], B)
print(kind, p, round(beta, 4), bc, n, 'res %.1e' % s['res'])
for ri, wi in zip(r, w):
    print(f'  r={ri:.0e} omega_h={wi:+.6e} q={wi / ri ** (M.SIGMA - 1):+.6f}')
