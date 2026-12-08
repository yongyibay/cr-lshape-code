# Changelog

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
