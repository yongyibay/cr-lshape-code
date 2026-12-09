# cutoff_benchmark: cutoff-singularity manufactured solution psi = chi(r) S_1

A second manufactured solution for the C^0 Q_p study of Sect. 5 ("Smooth loads") and SM8 of the supplement:

- psi = chi(r) S_1, with S_1 = r^{1+sigma} F(phi) the leading clamped corner mode of `../main_numerics/cr_lshape_numerics.py`
  (same normalization, max |Theta_1| = 1), r = |z| the distance to the re-entrant corner;
- chi(r) = h((r2 - r)/(r2 - r1)), h(t) = e^{-1/t} / (e^{-1/t} + e^{-1/(1-t)}) on (0, 1), h = 0 for t <= 0, h = 1 for t >= 1;
  r1 = 0.1, r2 = 0.9.

psi is clamped, vanishes for r >= r2 (so near the outer boundary), f = Delta^2 psi is C^infinity on the closure of
Omega and vanishes for r < r1, the corner coefficients are c_1 = 1, c_2 = 0, and there are no convex-corner singular
parts. omega = -Delta psi and f are evaluated with the product rule (Delta^2 S_1 = 0) from sympy-derived radial
derivatives of chi (see the docstring of `cutoff_fields.py`).

## Files

| file | content |
|---|---|
| `cutoff_fields.py` | exact fields psi, grad psi, psi_xx, psi_yy, omega, f of the cutoff solution and the reflection extension u_ext; `install(cr)` replaces `cr.fields` and `cr.u_ext` |
| `run_cutoff.py` | `verify` (checks below), `quadsel` (choice of the production quadrature rule), `main` (production series, resume-safe) |
| `make_tables.py` | `table_cutoff.tex`, `table_cutoff_full.tex`, `log_diagnostic.json` from `results_cutoff.json`; prints a text summary |
| `guard.sh` | runs one command with OMP/OPENBLAS/MKL_NUM_THREADS=2, appends stdout+stderr to the log, kills it above 2.9 GB RSS (threshold settable by the environment variable `GUARD_MAX_KB`), logs the peak RSS (copy of `../smooth_load/guard.sh`) |
| `results_verify.json` | verification results (keys `install`, `boundary`, `fd`, `mpmath`, `support`, `grid_pass`, `small_run`, `quadrature`, `quadrature_candidates`, `quadrature_production_rule`) |
| `results_cutoff.json` | production results; same layout and row fields as `../main_numerics/results_main.json` (`series` with `kind, p, label, beta, predicted_rate, rows`) |
| `table_cutoff.tex` | largest n of every series: p, n, beta, error, ratio error/best approximation, rate log2(e_{n/2}/e_n), r_pred = min(sigma beta, p+1) |
| `table_cutoff_full.tex` | all n: error, best approximation, ratio, rate, rate of the best approximation, reliability test value |
| `table_cutoff_full_p1.tex`, `table_cutoff_full_p23.tex` | the same split by degree; input by the supplement (SM8, Tables SM21 and SM22) |
| `make_figure_log.py` | `../../figures/log_diagnostic.pdf` (Fig. SM3): scaled errors at strong grading for psi = Sigma_1 b and the cutoff solution, from `../main_numerics/results_main.json` and `log_diagnostic.json` |
| `log_diagnostic.json` | at beta = (p+1)/sigma and 1.25 (p+1)/sigma: n^{2(p+1)} times the squared error and squared best approximation (global and disk r < 1/4), increments per doubling, fit a + b ln n |
| `run_cutoff_local.py` | locally graded meshes (SM7.2): `check`, `quad`, `main --p P` (see the section below) |
| `make_tables_local.py` | `table_cutoff_local.tex`, `table_cutoff_local_full.tex` (Table SM23), `summary_cutoff_local.json` from `results_cutoff_local.json` and `results_cutoff.json`; prints a text summary |
| `results_verify_local.json` | checks of the locally graded runs (keys `breakpoints`, `install`, `reproduce_power`, `quadrature`) |
| `results_cutoff_local.json` | production results on the locally graded meshes; layout of `results_cutoff.json`, series with `kind, p, label, beta, tstar, mesh, predicted_rate, rows`; rows additionally `aspect_bp` (max aspect ratio from the breakpoints), `h_max`, and `beta` as a float (the mesh is `('local', beta, tstar)`) |
| `table_cutoff_local.tex` | largest n, locally graded (t* = 1/4) next to the power mesh at the same beta: p, n, mesh, beta, error, ratio error/best, rate, r_pred, reliability test value, max aspect ratio alpha |
| `table_cutoff_local_full.tex` | all n of the locally graded series: error, best approximation, ratio, rate, rate of the best approximation, rate on the disk r < 1/4, reliability test value, alpha |
| `summary_cutoff_local.json` | numbers of both tables, rates of the last two doublings (global and disk), run times, memory |
| `logs/local_check.log`, `logs/local_quad.log`, `logs/local_main_p{1,2,3}.log`, `logs/make_tables_local.log` | stdout of the locally graded runs (with the GUARD peak-RSS lines) |
| `logs/verify.log`, `logs/quadsel.log`, `logs/main.log`, `logs/make_tables.log` | stdout of the runs (with the GUARD peak-RSS lines); `logs/quadsel_first.log` is a first `quadsel` run before the production-rule check was added (same candidate numbers) |

## Code reuse

No file outside this folder was changed. `run_cutoff.py` imports `../main_numerics/cr_lshape_numerics.py` (and through
it `mode_solver.py`) and calls `cutoff_fields.install(cr)`, which rebinds the module-level names `cr.fields` and
`cr.u_ext`. `Disc2D.grid_pass` (load (f, tau), vorticity on the quadrature grid, hence the errors and the L2 best
approximation) and `u_ext` look `fields` up in the module namespace at call time, and `mode_solver.py` does not
evaluate fields, so every `cr.run_case` call uses the cutoff solution. This is checked in `verify`
(`results_verify.json`, key `install`, and key `grid_pass`: the load assembled by `grid_pass` equals a direct
quadrature of the new f to 1.4e-16 and differs from the load of the original solution).

`run_case` is called as in `part_main` of the main study (method 'mode', 1e-15 perturbation reliability test, best
approximation, disk parts r < 1/4), with one difference: the quadrature rule. The default of the main study (q = 10
Gauss points, 40 levels, subcell width hq <= 1/8) does not resolve the load and vorticity in the annulus
r1 < r < r2 on coarse meshes (relative change of the error ~1e-6 under refinement). Production uses q = 10,
levels = 40, hq = 1/32 (`PROD_QUAD` in `run_cutoff.py`), whose relative change against much finer rules is below
3e-11 for the error and the best approximation in all checked cases. At the largest n the cells in the annulus are
already narrower than 1/32 except for strongly graded p = 2, 3 meshes, so the rule differs from the default only there.

## Commands (from this directory)

```
PY=/path/to/python        # numpy 2.5.4, scipy 1.18.1, sympy 1.14.0, mpmath 1.3.0
./guard.sh logs/verify.log  -- $PY run_cutoff.py verify
./guard.sh logs/quadsel.log -- $PY run_cutoff.py quadsel
nohup ./guard.sh logs/main.log -- $PY run_cutoff.py main --resume > /dev/null 2>&1 &
$PY make_tables.py > logs/make_tables.log
```

`main` runs, strictly one after another in one process: p = 1, beta in {1, 2, 2/sigma, 1.25 * 2/sigma},
n = 4..256; p = 2, beta in {1, 2, 3/sigma, 1.25 * 3/sigma}, n = 4..128; p = 3, beta in {4/sigma, 1.25 * 4/sigma},
then {1, 2}, n = 4..64. `results_cutoff.json` is written after every run; `--resume` continues unfinished series.
Environment: OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = 2 (set by `guard.sh`), one heavy process at a
time, peak RSS logged by `guard.sh`.

## What was verified (`run_cutoff.py verify`, `results_verify.json`)

1. Clamped boundary conditions: psi, psi_x, psi_y at 400 points on each of the four outer edges, on both notch
   edges and on the notch edges approached from the Omega side (-0.0); approach x = -d to the notch edge
   (psi ~ d^2, grad psi ~ d).
2. Finite differences (h = 1e-3, 4th order) at 80 interior points, 50 of them in the annulus: psi_x, psi_y,
   psi_xx, psi_yy, omega = -Delta psi, f = -Delta omega.
3. Independent mpmath check (50 digits, numerical differentiation `mp.diff` of the closed form chi S_1, no
   product rule) of omega and f = psi_xxxx + 2 psi_xxyy + psi_yyyy at 14 points (12 in the annulus).
4. Supports: f = 0 at 2e5 random points with r < r1, psi = grad psi = omega = f = 0 at 2e5 points with r > r2;
   omega r^{1-sigma} = 1 at phi_max near the corner (c_1 = 1, normalization of the main study).
5. Small runs p = 2, beta = 2, n = 4, 8, 16 (error decreases, perturbation test).
6. Quadrature: p = 2, beta = 3/sigma, n = 16; p = 1, beta = 2/sigma, n = 32; p = 3, beta = 4/sigma, n = 16
   with four rules up to q = 24, 70 levels, hq = 1/32; candidate production rules (`quadsel`) and the chosen
   rule against q = 20, 60 levels, hq = 1/32 on p = 1, n = 8, beta = 1; p = 3, n = 32, beta = 1.25 * 4/sigma;
   p = 2, n = 64, beta = 1.25 * 3/sigma.
   The disk parts (r < 1/4) are integrated with the indicator of the disk on the tensor grid, which converges
   slowly; their relative quadrature uncertainty is ~1e-4 to 1e-3 (as in the main study, `../main_numerics/quadcheck.log`).

Results of the checks: (1) |psi|, |grad psi| <= 3.4e-17 on all edges (exactly 0 on the outer edges); near the notch
edge psi ~ d^2, grad psi ~ d. (2) max relative deviations 4.5e-9 (psi_x) to 1.6e-7 (f = -Delta omega), consistent
with the O(h^4) stencil error; omega = -(psi_xx + psi_yy) to 3e-16. (3) mpmath: max relative deviation of f 3.4e-14
over the 12 annulus points, of omega 1.7e-14 over all 14 points; at the two points with r < r1 the mpmath value of f
is below 6e-48. (4) f = 0 exactly for r < r1, all fields 0 for r > r2; |f| <= 4e-21 for r1 < r < r1 + 0.01 and
<= 1e-19 for r2 - 0.01 < r < r2, max |f| = 2.43e3 in the annulus; omega r^{1-sigma} = 1.000000000000000 at phi_max.
(5) errors 1.163, 0.451, 0.0983 (n = 4, 8, 16), reliability test 3.5e-15, 1.1e-14, 1.0e-13. (6) default rule
(10, 40, 1/8): relative change of the error 1.3e-6 to 2.8e-6, of the best approximation 5e-9 to 3e-8; production
rule (10, 40, 1/32): at most 1.8e-11 (error) and 2.1e-11 (best approximation) in all six checked cases.

The run imported `../main_numerics/cr_lshape_numerics.py` with md5 41d00a368195dde5ae86392a64072629 and
`mode_solver.py` with md5 6b7207069d6e7869a0697f32a5e6545f; the md5 sums of all files in `../main_numerics` were
the same before and after the runs.

## Run time and memory

Production: 4782 s summed over the 72 runs (wall clock 06:35 to 07:55 on 2026-12-09); largest single runs p = 1,
n = 256 (457-530 s). Peak RSS 2.31 GB by 2 s polling (`guard.sh`), ru_maxrss 2410 MiB (p = 3, n = 64). No run was
skipped.

## Locally graded meshes (SM7.2)

`run_cutoff_local.py` repeats the critical (beta = (p+1)/sigma) and 1.25-critical series on the locally graded meshes
of the supplement (SM7.2, eq. sm-eq:local): on each half-interval t_j = t(j/n), t(s) = c_* s^beta for s <= s*,
t* + (1 - t*)(s - s*)/(1 - s*) beyond, s* = beta t*/(1 - t* + beta t*), c_* = t* (s*)^(-beta), t* = 1/4;
p = 1, n = 4..256; p = 2, n = 4..128; p = 3, n = 4..64.

Mesh construction: the same as for the locally graded runs of the stream-function study
(`../stream_function_and_pversion/run_stream.py`, stage `local`). `run_cutoff_local.py` imports that folder's copies
of `cr_lshape_numerics.py` (md5 f104cd2107d287da57143d1e13d17c87) and `mode_solver.py` (md5
be0cf1b0090c500b3e76871005aba557) unchanged; they differ from `../main_numerics` only in the docstrings and in
`mode_solver.half_bp`, through which `breakpoints()` and `Half1D` accept the mesh specification
`('local', beta, tstar)`. For a float beta, half_bp returns (j/n)^beta, and the power-mesh runs are reproduced exactly.
The cutoff solution is installed by `cutoff_fields.install(cr)` as in `run_cutoff.py`. `run_case` options are those
of `run_cutoff.py main` (method 'mode', 1e-15 perturbation reliability test, best approximation, disk parts r < 1/4,
quadrature `PROD_QUAD` = (q = 10, levels = 40, hq = 1/32)).

Checks (`run_cutoff_local.py check` and `quad`, `results_verify_local.json`):
1. Breakpoints of `cr.breakpoints(n, ('local', beta, 1/4))` for all 42 (p, beta, n) of the runs against an
   independent evaluation of sm-eq:local: max deviation 1.1e-16; symmetric and increasing; t(s*) = 1/4 and the one-sided
   slopes at s* agree with (1 - t*)/(1 - s*) to 1e-8 (finite differences); largest cell (1 - t* + beta t*)/n exactly,
   except p = 3, beta = 1.25 * 4/sigma, n = 4 (s* = 0.754, no cell lies entirely beyond s*; deviation 3e-4).
2. The imported module uses the cutoff fields (`install`), and with float beta it reproduces the stored power-mesh
   values err, best, err_disk, best_disk of `results_cutoff.json` for p = 2, crit, n = 8 and p = 3, super, n = 8 with
   relative difference 0.
3. Quadrature on locally graded meshes: production rule against (q = 20, levels = 60, hq = 1/32) and
   (q = 16, levels = 50, hq = 1/64) for p = 2, crit, n = 32; p = 3, 1.25 crit, n = 16; p = 1, crit, n = 64. Relative
   change at most 6.3e-13 for the error and 6.5e-15 for the best approximation; disk parts (indicator quadrature, as
   in the main study) up to 1.6e-3.
4. The maximal aspect ratio alpha = max over cells of max(h_x/h_y, h_y/h_x) = max h / min h of the breakpoints
   (all pairs of univariate cells occur in the quadrant x < 0, y < 0) is recomputed in `make_tables_local.py` for
   all runs of both mesh families; it agrees with the value `aspect_max` stored by `run_case` to 1.7e-14 relative.

Results at the largest n (`table_cutoff_local.tex`; reliability = perturbation test value / error):

| p | n | beta | mesh | error | ratio | rate | rates last two doublings | r_pred | reliability | alpha |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 256 | 3.67 | local | 2.46e-3 | 2.21 | 2.00 | 1.99, 2.00 | 2 | 2.0e-9 | 2.0e6 |
| 1 | 256 | 3.67 | power | 7.35e-3 | 2.20 | 1.99 | 1.98, 1.99 | 2 | 5.0e-10 | 1.0e7 |
| 1 | 256 | 4.59 | local | 3.18e-3 | 2.20 | 2.00 | 1.98, 2.00 | 2 | 8.2e-9 | 3.4e8 |
| 1 | 256 | 4.59 | power | 1.11e-2 | 2.16 | 1.98 | 1.94, 1.98 | 2 | 1.1e-9 | 2.0e9 |
| 2 | 128 | 5.51 | local | 6.66e-4 | 1.10 | 2.90 | 2.76, 2.90 | 3 | 8.6e-8 | 2.5e9 |
| 2 | 128 | 5.51 | power | 5.16e-3 | 1.28 | 2.86 | 2.50, 2.86 | 3 | 1.1e-8 | 1.7e10 |
| 2 | 128 | 6.89 | local | 1.04e-3 | 1.13 | 2.86 | 2.73, 2.86 | 3 | 4.3e-7 | 2.1e12 |
| 2 | 128 | 6.89 | power | 9.47e-3 | 1.36 | 2.72 | 2.02, 2.72 | 3 | 9.6e-8 | 1.7e13 |
| 3 | 64 | 7.35 | local | 1.25e-3 | 1.16 | 3.31 | 3.28, 3.31 | 4 | 9.6e-8 | 2.4e11 |
| 3 | 64 | 7.35 | power | 1.80e-2 | 1.19 | 2.64 | 2.27, 2.64 | 4 | 2.8e-8 | 2.0e12 |
| 3 | 64 | 9.18 | local | 2.04e-3 | 1.17 | 3.46 | 2.83, 3.46 | 4 | 1.9e-6 | 5.5e14 |
| 3 | 64 | 9.18 | power | 4.47e-2 | 1.23 | 1.98 | 2.19, 1.98 | 4 | 7.1e-7 | 5.2e15 |

On the locally graded meshes the errors are 3.0 and 3.5 (p = 1), 7.8 and 9.1 (p = 2), 14 and 22 (p = 3) times smaller
than on the power meshes, and alpha is 5 to 10 times smaller. p = 1 reaches the predicted rate 2 (1.99 to 2.00). For
p = 2 the rates at n = 128 are 2.90 and 2.86, still increasing, below 3; for p = 3 they are 3.31 and 3.46 at n = 64,
below 4. In these cases the best approximation has similar rates (p = 2: 2.72, 2.67; p = 3: 3.30, 3.37) and the
ratio error/best approximation decreases with n (1.10 to 1.17 at the largest n), so the shortfall is in the
approximation of omega by V_h on these meshes, not in the Ciarlet-Raviart error relative to the best approximation.
The rates on the disk r < 1/4 at the last doubling are 1.99, 2.00 (p = 1), 2.97, 2.95 (p = 2), 3.33, 4.17 (p = 3);
the disk carries less than 1% of the squared error.

Run: `GUARD_MAX_KB=3900000 ./guard.sh logs/local_main_p<p>.log -- $PY run_cutoff_local.py main --p <p>` for
p = 1, 2, 3 concurrently (results file updated under an exclusive `fcntl` lock on `results_cutoff_local.json.lock`;
`--resume` is implicit: finished n are skipped), after `check` and together with `quad`; then
`$PY make_tables_local.py > logs/make_tables_local.log`. At most three of these processes at a time, each with
OMP/OPENBLAS/MKL_NUM_THREADS = 2. Run time: 2319 s summed over the 36 production runs (p = 1: 999 s, p = 2: 972 s,
p = 3: 348 s), wall clock 08:03 to 08:20 on 2026-12-09 (check 10 s, quadrature check 218 s); largest single runs
p = 1, n = 256 (474 s, 376 s) and p = 2, n = 128 (466 s, 366 s). Peak RSS by 2 s polling 2.41 GB (p = 3 process),
2.12 GB (p = 1), 2.06 GB (p = 2); ru_maxrss at most 2373 MiB. No run was skipped or killed.

Note: the field `meta.mesh` of the stored `results_cutoff_local.json` reads "SM7.3", the number the subsection on
locally graded meshes had while these runs were made; it is SM7.2 in the submitted supplement.
