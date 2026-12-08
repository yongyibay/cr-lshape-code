"""Driver for tasks (1) (stream-function errors, main-table cases) and (3) (locally graded meshes).
AI-written (Claude, 2026-12-07); not verified by the authors.

Run (from this directory):
  OMP_NUM_THREADS=2 python run_stream.py main --p 1
  OMP_NUM_THREADS=2 ... run_stream.py local --p 1
Results: results/stream_main_p<p>.json, results/stream_local_p<p>.json (resumable; finished rows are skipped).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stream_lib as sl  # noqa: E402

S = sl.crn.SIGMA
HERE = os.path.dirname(os.path.abspath(__file__))
NMAX = {1: 256, 2: 128, 3: 64}


def series(stage, p):
    if stage == 'main':
        return [('uniform', 1.0), ('beta2', 2.0), ('crit', (p + 1) / S), ('super', 1.25 * (p + 1) / S)]
    # locally graded meshes: power grading with the critical exponent on [0, t*], uniform beyond (C^1 mesh map)
    return [('local_crit_t0.25', ('local', (p + 1) / S, 0.25)), ('local_crit_t0.125', ('local', (p + 1) / S, 0.125))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['main', 'local'])
    ap.add_argument('--p', type=int, required=True)
    ap.add_argument('--nmax', type=int, default=0)
    ap.add_argument('--labels', default='')
    a = ap.parse_args()
    out = os.path.join(HERE, 'results', f'stream_{a.stage}_p{a.p}.json')
    res = json.load(open(out)) if os.path.exists(out) else dict(meta=dict(sl.bl.meta(), argv=sys.argv), rows=[])
    done = {(r['label'], r['n']) for r in res['rows']}
    print(' '.join(sys.argv), time.strftime('%Y-%m-%d %H:%M:%S'), flush=True)
    nmax = a.nmax or NMAX[a.p]
    for label, beta in series(a.stage, a.p):
        if a.labels and label not in a.labels.split(','):
            continue
        for n in (4, 8, 16, 32, 64, 128, 256):
            if n > nmax or (label, n) in done:
                continue
            o = sl.evaluate('c0', a.p, n, beta, verbose=False)
            o['label'] = label
            res['rows'].append(o)
            print(label, sl.fmt(o), flush=True)
            tmp = out + '.tmp'
            with open(tmp, 'w') as fh:
                json.dump(res, fh, indent=1, default=float)
            os.replace(tmp, out)


if __name__ == '__main__':
    main()
