"""Disk parts r < 1/4 of the recomputed cases: compares the L2 error over {r < 1/4} of the mode-solver solution
(the paper's computation, with its own load) with that of the reference solution, on the reference quadrature with
masked points (the circle cuts cells, so these norms are accurate to about 0.2%; the comparison of the two solutions
on the same points is not affected by this).

  disk_check.py LABEL [LABEL ...]   (needs results/LABEL.json, LABEL_mode.npz, LABEL_solutions.npz)

Writes results/disk_check.json (merged over calls)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ref_solver as rs  # noqa: E402

RD2 = 0.25 ** 2


def disk_norms(Q, g, coefs):
    m1, p = Q.m1, Q.m1.p
    e2 = np.zeros(len(coefs))
    d2 = np.zeros(len(coefs))
    for sl in Q.chunks():
        X, Y = Q.XY(sl)
        msk = X * X + Y * Y < RD2
        if not msk.any():
            continue
        Bx = m1.basis_local(Q.cx[sl], Q.u[sl])[msk]
        By = m1.basis_local(Q.cy[sl], Q.v[sl])[msk]
        fx, fy = m1.first[Q.cx[sl]][msk], m1.first[Q.cy[sl]][msk]
        G = g(X[msk], Y[msk])
        w = Q.w[sl][msk]
        vals = []
        for C in coefs:
            val = np.zeros(len(w))
            for r in range(p + 1):
                for s in range(p + 1):
                    val += C[fx + r, fy + s] * Bx[:, r] * By[:, s]
            vals.append(val)
        for k, v in enumerate(vals):
            e2[k] += np.sum(w * (G - v) ** 2)
            d2[k] += np.sum(w * (v - vals[0]) ** 2)
    return np.sqrt(e2), np.sqrt(d2)


def main():
    outp = os.path.join(HERE, 'results', 'disk_check.json')
    res = json.load(open(outp)) if os.path.exists(outp) else {}
    for lab in sys.argv[1:]:
        d = json.load(open(os.path.join(HERE, 'results', f'{lab}.json')))
        m1 = rs.Mesh1D(d['kind'], d['p'], d['n'], d['beta'])
        Q = rs.Quad2D(m1)
        sp_V = np.load(os.path.join(HERE, 'results', f'{lab}_mode.npz'))['V']
        sols = np.load(os.path.join(HERE, 'results', f'{lab}_solutions.npz'))

        def raw(v):
            C = np.zeros(m1.nb * m1.nb)
            C[sp_V] = v
            return C.reshape(m1.nb, m1.nb)
        names = ['ref', 'mode_theirload', 'best_ref']
        e, dv = disk_norms(Q, rs.omega_field, [raw(sols[k]) for k in names])
        r = dict(err_disk_ref=e[0], err_disk_mode=e[1], best_disk_ref=e[2], dev_disk=dv[1],
                 dev_disk_over_err_disk=dv[1] / e[0], rel_change_err_disk=(e[1] - e[0]) / e[0])
        res[lab] = {k: float(v) for k, v in r.items()}
        print(lab, ' '.join(f'{k}={v:.4e}' for k, v in res[lab].items()), flush=True)
        json.dump(res, open(outp, 'w'), indent=1)
        del Q, sols


if __name__ == '__main__':
    main()
