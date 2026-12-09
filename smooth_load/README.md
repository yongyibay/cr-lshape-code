# smooth_load: smooth-load test f = 1 (Sect. 5 "Smooth loads", SM3; layout and commands)

## Files

| file | content |
|---|---|
| `sl_common.py` | mesh (copy of `../convex_corner/common.py` half_breakpoints/breakpoints2), exact load for f = 1, `run_case` (mode solver + 1e-15 perturbation test + optional assembled cross-check) |
| `run_series.py` | one series (space, grading, β_c) over the levels `--ns`; resume-able; writes `results/<series>.json` and `results/sol/<series>_n<n>.npz` |
| `analyze.py` | exact L2 differences between nested levels on the finest mesh (Gauss p+2 per fine cell), local parts, rates, reference-error estimate, norm and symmetry checks; `results/analysis_<series>.json`, `results/tables.md` |
| `summarize.py` | overview tables `results/summary_tables.md`, `results/summary.json` |
| `c1_estimate.py` | plateau reading of c1 from ω_h near the origin; `results/c1_estimate.json`, `logs/c1_estimate.log` |
| `guard.sh` | runs one command with OMP/OPENBLAS/MKL_NUM_THREADS=2, appends stdout+stderr to the log, kills it above 2.9 GB RSS, logs the peak RSS |
| `queue.sh`, `queue2.sh`, `queue5.sh` | the production queues as run (see order below); `queue3.sh`, `queue4.sh` were stopped while still waiting, before they started any run |
| `table_smooth_main.py` | writes `table_smooth_main.tex` (a main-text table in an earlier version; its convex-corner share at n = 64 is quoted in Sect. 5) from `results/analysis_c0_p2_crit_bc{1,2}.json` |
| `independent_check/` | independently written double-precision CR solver `my_cr.py` (cross-check of d_n on coarse levels) and c1 check `my_c1.py`, with their outputs `my_*.json` |
| `results/assembled_crosscheck.json` | mode solver against the assembled double-precision CR solver (uniform and mildly graded meshes) |
| `logs/production.log` | stdout of every run, with the GUARD peak-RSS lines; `logs/pilot_firstrun.log` the pilot |

## Code reuse (no existing file was edited)

`sl_common.py` imports `../main_numerics/cr_lshape_numerics.py` (as `cr`) and `../convex_corner/mode_solver_bp.py` read-only. It
replaces one module-level name at run time: `cr.breakpoints` becomes the two-ended mesh, and `Disc2D` is called
with beta = (β, β_c). `Disc2D` is built with a minimal quadrature grid (q = 2, levels = 0), which is unused, because
no exact fields exist. The load is exact (`load_f1`).

## Commands (from this directory)

```
PY=python3
./guard.sh logs/pilot.log -- $PY run_series.py cmax0 2 uniform 1 --ns 8,16,32 --assembled_max 32     # pilot
./guard.sh logs/pilot.log -- $PY run_series.py c0 1 crit 1 --ns 8,16 --assembled_max 16             # pilot
nohup ./queue.sh  > logs/queue.out  2>&1 &   # stopped after cmax0_p3_crit_bc1 reached n = 128 (machine loaded)
nohup ./queue2.sh > logs/queue2.out 2>&1 &   # main production (stages 1-4)
nohup ./queue5.sh > logs/queue5.out 2>&1 &   # final stage
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
$PY analyze.py            # all series -> results/analysis_*.json, results/tables.md
$PY summarize.py          # -> results/summary_tables.md, results/summary.json
$PY c1_estimate.py > logs/c1_estimate.log
```

A single series is run with `run_series.py KIND P LABEL BETA_C --ns ...`. KIND is c0 or cmax0, and LABEL is
uniform, crit or super. Add `--blk 128` for nV ≈ 2e5.

## Runtime and memory (20-core machine shared with other jobs, load average 7 to 47 during the runs)

- Levels with nV ≤ 5e4 take 1–80 s each. A full series up to n = 128 (cmax0) or 64 (C⁰Q₂) takes 0.5–2 min.
- Finest levels, nV ≈ 2e5, including the perturbation re-solve, each took 8–21 min depending on the machine load:
  C² cubics n = 256 took 447–1249 s, C¹ quadratics n = 256 took 486–575 s, C⁰Q₁ n = 256 took 498 s, and
  C⁰Q₂ n = 128 took 390–426 s.
  Most of the time goes to the mpmath 1D eigenproblem (`Half1D`, 330–510 s at n = 256 under load) and to the
  low-memory U-blocks.
- Peak RSS: 1.82 GB (GUARD lines in `logs/production.log`); limit 2.9 GB enforced by `guard.sh`.
- Total wall time of the production runs: 07:09 to 08:49 on 2026-12-07 (1 h 40 min).
- `analyze.py` over all series takes about 1 min and under 0.5 GB. `c1_estimate.py` takes seconds.

The solution arrays `results/sol/*.npz` (about 30 MB) are needed by `analyze.py` and `c1_estimate.py`; they can be
regenerated with the commands above.
