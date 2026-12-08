"""Task (1): two-sided bound of Theorem 3.8 at critical and supercritical grading (production runs).
AI-written (Claude, 2026-12-07); not verified by the authors.
Run: OMP_NUM_THREADS=2 .venv/bin/python bound_run.py STAGE [--tail mf] [--levels 40]
  STAGE 'small': all series n <= 64; 'n128': n = 128; 'n256': n = 256 (c0 p=1 and cmax0 p=2).
Results are appended to results/bound_<tail>.json (resumable: finished (kind,p,label,n) are skipped)."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bound_lib as bl  # noqa: E402

S = bl.SIGMA
ap = argparse.ArgumentParser()
ap.add_argument('stage')
ap.add_argument('--tail', default='mf')
ap.add_argument('--levels', type=int, default=40)
ap.add_argument('--only', default='')
a = ap.parse_args()
series = [('c0', 1), ('c0', 2), ('c0', 3), ('cmax0', 2)]
grad = lambda p: [('crit', (p + 1) / S), ('super', 1.25 * (p + 1) / S)]
nmax = {('c0', 1): 256, ('c0', 2): 128, ('c0', 3): 64, ('cmax0', 2): 256}
ns = dict(small=(8, 16, 32, 64), n128=(128,), n256=(256,))[a.stage]
out = os.path.join(bl.HERE, 'results', f'bound_{a.tail}.json')
res = bl.json.load(open(out)) if os.path.exists(out) else dict(meta=bl.meta(), rows=[])
done = {(r['kind'], r['p'], r['label'], r['n']) for r in res['rows']}
print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
for n in ns:
    for kind, p in series:
        if a.only and f'{kind}:{p}' not in a.only.split(','):
            continue
        if n > nmax[(kind, p)]:
            continue
        for label, beta in grad(p):
            if (kind, p, label, n) in done:
                continue
            o = bl.evaluate(kind, p, n, beta, levels=a.levels, tail=a.tail, verbose=True)
            o['label'] = label
            res['rows'].append(o)
            print(bl.fmt(o), flush=True)
            bl.dump(out, res)
