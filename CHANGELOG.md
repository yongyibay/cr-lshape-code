# Changelog

## v1.2 (2026-12-09)

Matches the revised paper "Full-order convergence of the Ciarlet–Raviart vorticity at a re-entrant corner on graded
Cartesian meshes". No numerical result of v1.1 changed.

- `independent_check_solver/`: ten further reference cases at strong grading (h–r: C^0Q_1, beta = 2/sigma, n = 256,
  and beta = 1.25 * 2/sigma, n = 128, 256; C^0Q_2, beta = 3/sigma, n = 128, and beta = 1.25 * 3/sigma, n = 64, 128;
  C^0Q_3, beta = 4/sigma and 1.25 * 4/sigma, n = 32, 64), so that all twelve errors entering the strong-grading rates
  of Table 2 are recomputed (`run_endpoints.sh`, `run_endpoints_half.sh`, `run_endpoints_last.sh`);
  `disk_check.py` compares the disk parts r < 1/4 of the two solutions
  (`results/disk_check.json`); `summarize.py` and `results/summary_tables.txt` cover all 20 cases.
- `cutoff_benchmark/` (new): exact solution chi(r) Sigma_1 with a smooth load (SM8), on power meshes and on locally
  graded meshes, with the verification of the fields, the tables of SM8 and the figure `figures/log_diagnostic.pdf`.
- `main_numerics/make_table_errors.py` (new) writes Table 2 (`--disk`: `table_rework_errors_disk.tex`, with the rate of
  the error over r < 1/4) from the stored results.
- Author name written as in the paper, Kathleen A. Yearick (`LICENSE`, `.zenodo.json`).
- README files, `.zenodo.json` and docstrings updated to the revised paper; the p-version
  (`stream_function_and_pversion/pversion.py`) is not reported in this version of the paper.

## v1.1 (2026-12-08)

Matches the revised paper "A defect identity for the Ciarlet–Raviart method on Cartesian meshes of orthogonal
polygons and sharp vorticity rates at a re-entrant corner". No numerical result of v1.0 changed.

- `independent_check_solver/`: two further reference cases at critical grading, C^0Q_2 (beta = 3/sigma, n = 64)
  and C^0Q_1 (beta = 2/sigma, n = 128), which enter the rates of Table 2 (`run_headline.sh`,
  `results/f_c0p2_crit_n64*.json`, `results/g_c0p1_crit_n128*.json`); `summarize.py` and
  `results/summary_tables.txt` now cover all ten cases; `README.md` added.
- `smooth_load/`: `table_smooth_main.py` and `table_smooth_main.tex` (Table 3 of the paper, smooth load f = 1 with
  and without convex-corner grading); `independent_check/` (separately written double-precision cross-check of the
  coarse levels) and `README.md` added.
- `convex_corner/README.md` added.
- Comments, docstrings and README text revised; section, table and theorem references updated to the numbering of
  the revised paper (supplement sections SM1–SM8).
- All paths are relative to the repository; shell scripts use `$PYTHON` (default `python3`); the scratch directory of
  `bound_lib.py` defaults to `/tmp/bound_scratch` (override with `BOUND_SCRATCH`).
- `figures/rework_numerics.pdf` updated to the figure of the revised paper.

## v1.0 (2026-12-08)

First release (DOI 10.5281/zenodo.24983895).
