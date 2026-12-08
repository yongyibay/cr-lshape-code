"""Shared paths, loaders and number formatting for the table builders and the number audit.

Written by an AI agent (Claude, 2026-12-07) for the SINUM revision of task L2. Reads stored results only
(no computation of omega_h); nothing here writes outside this directory.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.abspath(os.path.join(HERE, '..'))          # package root
SCRIPTS = os.path.join(PAPER, 'main_numerics')
REV = PAPER
CONVEX = os.path.join(REV, 'convex_corner', 'results')
REFER = os.path.join(REV, 'independent_check_solver', 'results')

F_MAIN = os.path.join(SCRIPTS, 'results_main.json')
F_BOUND = os.path.join(SCRIPTS, 'results_bound.json')
F_CROSS = os.path.join(SCRIPTS, 'results_crosscheck.json')
F_QUAD = os.path.join(SCRIPTS, 'results_quadcheck.json')
F_TABLE1 = os.path.join(SCRIPTS, 'table_cr_lshape.tex')
F_S5 = os.path.join(PAPER, 'paper_sections', 's5_numerics.tex')   # optional: section 5 of the paper, for the audit
F_EXP1 = os.path.join(CONVEX, 'exp1_main.json')
F_EXP2 = os.path.join(CONVEX, 'exp2_main.json')
F_PROXY = os.path.join(CONVEX, 'proxy_tensor.json')
F_OSC = os.path.join(CONVEX, 'proxy_oscfit.json')
F_REFSUM = os.path.join(REFER, 'summary.json')

REL_TOL = 0.01          # reliability criterion of the paper: num_unc_over_err < 1%
LABEL_ORDER = ['uniform', 'beta2', 'crit', 'super']


def load(path):
    with open(path) as fh:
        return json.load(fh)


def rel(path):
    """Path relative to the paper directory, for source citations."""
    return os.path.relpath(path, PAPER)


def main_series():
    return load(F_MAIN)['series']


def find_series(series, kind, p, label=None, beta_c=None):
    out = [s for s in series if s['kind'] == kind and s['p'] == p
           and (label is None or s.get('label') == label)
           and (beta_c is None or abs(s.get('beta_c', 1.0) - beta_c) < 1e-9)]
    assert len(out) == 1, (kind, p, label, beta_c, len(out))
    return out[0]


def row_at(s, n):
    out = [r for r in s['rows'] if r['n'] == n]
    assert len(out) == 1, (s.get('kind'), s.get('p'), n)
    return out[0]


def reliable(r):
    return r['num_unc_over_err'] < REL_TOL


def rate(a, b):
    """log2(e_{n/2}/e_n)."""
    return math.log2(a / b)


# ---------------------------------------------------------------- formatting
def mant_exp(x, sig=3):
    """Mantissa string and exponent of x rounded to sig significant digits."""
    s = '%.*e' % (sig - 1, x)
    m, e = s.split('e')
    return m, int(e)


def sci_plain(x, sig=3):
    m, e = mant_exp(x, sig)
    return '%se%d' % (m, e)


def sci_tex(x, sig=3):
    """Same style as scripts/table_cr_lshape.tex: $5.55\\mathrm{e}{-2}$."""
    m, e = mant_exp(x, sig)
    return '$%s\\mathrm{e}{%d}$' % (m, e)


def sci_tex_short(x, sig=1):
    m, e = mant_exp(x, sig)
    return '$%s\\mathrm{e}{%d}$' % (m, e)


def fix(x, nd=2):
    s = '%.*f' % (nd, x)
    if s.startswith('-'):
        s = '$-$' + s[1:]
    return s


def space_tex(kind, p):
    if kind == 'c0':
        return '$C^0Q_{%d}$' % p
    return '$C^{%d}$, $C^0$ at $0$' % (p - 1)
