# convex_corner: convex-corner and second-mode experiments (SM3)

Experiment 1 adds a singular term at the convex corner (-1,-1) to the manufactured solution; experiment 2 uses
psi = S_2 b, whose leading singularity at the origin is the second one. The tables are generated from the raw
results by `analyze.py`:
- `results/report_tables.md`: compact tables;
- `results/tables.md`: every row with all diagnostics.

This file gives the layout, the commands and the changes made to (copies of) existing code.

## Files

| file | content |
|---|---|
| `common.py` | shared code: convex clamped-wedge mode, cutoff, fields, two-ended graded mesh, quadrature, `run_case` |
| `mode_solver_bp.py` | copy of `../main_numerics/mode_solver.py`; `Half1D` accepts arbitrary half-interval breakpoints (diff below) |
| `verify_convex.py` | checks of the manufactured solutions (both experiments) and of the meshes; `results/verify.json` |
| `pilot_best.py` | pilot used to fix the amplitude A (L2 best approximation of the two parts separately); `results/pilot_best.json` |
| `run_exp1.py` | experiment 1: parts `regress` (`results/exp1_regress.json`), `quadcheck` (`results/exp1_quadcheck.json`), `main` (`results/exp1_main.json`) |
| `proxy_tensor.py` | experiment 1 supplement: best approximation of the convex part alone up to n = 2048 (cheap, no CR solve); `results/proxy_tensor.json` |
| `proxy_oscfit.py` | experiment 1 supplement: local rate at the convex corner with the log-periodic modulation fitted out; `results/proxy_oscfit.json` |
| `run_exp2.py` | experiment 2 (psi = S_2 b); `results/exp2_main.json` |
| `analyze.py` | writes `results/tables.md` (full) and `results/report_tables.md` (compact) |
| `guard.sh` | runs one command with OMP/OPENBLAS/MKL_NUM_THREADS=2, writes stdout+stderr to the log, kills it above 2.9 GB RSS |
| `results/*.json` | raw results (every diagnostic of every run) |

## Commands (from this directory)

Python 3 with numpy 2.5.4, scipy 1.18.1, sympy 1.14.0, mpmath 1.3.0. All runs with
`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=2`, one heavy process at a time.

```
PY=python3
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
./guard.sh logs/verify.log -- $PY verify_convex.py
./guard.sh logs/pilot_best.log -- $PY pilot_best.py
./guard.sh logs/exp1_regress.log -- $PY run_exp1.py regress
./guard.sh logs/exp1_quadcheck.log -- $PY run_exp1.py quadcheck
./guard.sh logs/exp1_main.log -- $PY run_exp1.py main --nmax 128
./guard.sh logs/proxy_tensor.log -- $PY proxy_tensor.py
./guard.sh logs/exp1_main_extend256.log -- $PY run_exp1.py main --resume --nmax 256 --only cmax0:2
CONVEX_BLK=128 ./guard.sh logs/exp1_main_extend256_p3.log -- $PY run_exp1.py main --resume --nmax 256 --only cmax0:3
./guard.sh logs/proxy_oscfit.log -- $PY proxy_oscfit.py
./guard.sh logs/exp2_main.log -- $PY run_exp2.py --nmax 128
./guard.sh logs/exp2_extend256.log -- $PY run_exp2.py --resume --nmax 256 --only c0:1,cmax0:2 --labels crit,super
$PY analyze.py
```

`--resume` keeps the levels already in the results file and adds, per series, the n above the largest stored one up
to `--nmax`. The cmax0 p = 3,
n = 256 runs need the smaller column block `CONVEX_BLK=128` (default 256) to stay below the 2.9 GB limit of
`guard.sh`; the block size affects memory and time, not the results.

Run time: about 2 h 20 min in total; peak RSS 2.74 GB, in the cmax0 p = 3, n = 256 runs.

## How the existing code is used (no existing file was edited)

`common.py` imports `../main_numerics/cr_lshape_numerics.py` as module `cr` and redirects four module-level names at run time:

- `cr.breakpoints` -> `common.breakpoints2`: the two-ended mesh. `Space1D`/`Disc2D` are called with
  `beta = (beta, beta_c)`; they pass `beta` only to `breakpoints`.
- `cr.quad1d` -> `common.quad1d2`: the original rule, with the two outer cells additionally subdivided geometrically
  toward -1 and +1 (24 dyadic levels), for the singularity at the convex corner.
- `cr.fields` -> `common.fields_total`: the original fields (of `S_1 b`, or of `S_2 b` in experiment 2) plus
  `A` times the fields of the convex term. The convex part of `f` is not integrated on the global grid but by the fine
  local rule `common.convex_load_fine` (subcells <= 1/64, 16 Gauss points) and added to the load; the rules are
  compared by `run_exp1.py quadcheck` (`results/exp1_quadcheck.json`).
- `cr.SF` (experiment 2 only): the lambdified corner function `S_2` built by `common.build_S_funcs`, a copy of
  `cr._build_S_funcs` with the exponent and coefficients as arguments.

`run_case`, the error routine (`errors3`, which adds the disk about (-1,-1)) and the per-part best approximations are
new code in `common.py`; they follow `cr.run_case` and `cr.Disc2D.errors`.

### Diff of `mode_solver_bp.py` against `../main_numerics/mode_solver.py`

Only `Half1D.__init__` changed (plus a header note and a print format). `ModeSolver` is unchanged. The low-memory
column block `ModeSolver.blk` is set from the environment variable `CONVEX_BLK` in `common.run_case` (default 256, as in
the original).

```
106c109
<     def __init__(self, kind, p, n, beta, dps=None, verbose=True):
---
>     def __init__(self, kind, p, n, beta, dps=None, verbose=True, bp_half=None):
108,109c111,118
<         bp_d = (np.arange(n + 1) / n) ** beta                 # identical floats to the double-precision mesh
<         hmin = float(bp_d[1])
---
>         # [convex copy] bp_half: breakpoints 0 = t_0 < ... < t_n = 1 of the half interval (floats identical to the
>         # double-precision mesh); default: the power mesh of the original.  hmin = smallest cell width.
>         if bp_half is None:
>             bp_d = (np.arange(n + 1) / n) ** beta             # identical floats to the double-precision mesh
>         else:
>             bp_d = np.asarray(bp_half, float)
>             assert len(bp_d) == n + 1 and bp_d[0] == 0.0 and bp_d[-1] == 1.0 and np.all(np.diff(bp_d) > 0)
>         hmin = float(np.diff(bp_d).min())
174c183
<             print(f"    Half1D {kind} p={p} n={n} beta={beta:.4f}: m={m} dps={self.dps} mu=[{self.mu_d[0]:.3e},"
---
>             print(f"    Half1D {kind} p={p} n={n} beta={beta}: m={m} dps={self.dps} mu=[{self.mu_d[0]:.3e},"
```

For power meshes (`beta_c = 1`) the smallest cell is the first one, so `hmin` and the working precision are as in the
original. The regression part `run_exp1.py regress` (A = 0, beta_c = 1) reproduces three rows of
`../main_numerics/results_main.json` to 5e-14 relative (`results/exp1_regress.json`, fields `rel_dev_err`,
`rel_dev_best`).
