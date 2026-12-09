# Code and data for "Full-order convergence of the Ciarlet–Raviart vorticity at a re-entrant corner on graded Cartesian meshes"

This repository holds the code and the stored results behind every number, table and figure in the paper and its
supplementary materials.

## Requirements

- Python 3.14 with the packages in `requirements.txt` (`pip install -r requirements.txt`).
- For `independent_check_solver/` only: a C compiler with OpenMP and `__float128` support (gcc).
- Most reported runs used `OMP_NUM_THREADS=2` and one heavy process at a time; the longest take one to two hours and
  need about 3 GB of memory. The ten largest cases of `independent_check_solver/` (added in v1.2) ran up to four at a
  time with 2 or 4 threads each and need up to about 14 GB per process.
- The shell scripts use the Python given in `$PYTHON` (default `python3`).

The stored results (`*.json`) reproduce all tables without recomputation. Large solution arrays (`*.npz`, `*.npy`),
the compiled kernels of `independent_check_solver/` and the run logs (`logs/` folders) cited in the README files are
not included; the commands below regenerate them.

## Folders

| Folder | Computes | Paper |
|---|---|---|
| `main_numerics/` | Main solver for the Ciarlet–Raviart method with tensor-product splines on the L-shape (`cr_lshape_numerics.py`, `mode_solver.py`); vorticity errors, best approximations, rates; LaTeX tables `table_*.tex` (Table 2: `make_table_errors.py --disk` writes `table_errors_disk.tex`). The part `bound` (`results_bound.json`) is a superseded check of an earlier, weaker form of the bound (coefficient 5), kept for the record; see `bound_check/` | Sect. 5, Table 2, SM2 |
| `stream_function_and_pversion/` | Stream-function errors, locally graded meshes, conditioning; p-version (not reported in this version of the paper) | Sect. 5, Figure 1, SM7 |
| `cutoff_benchmark/` | Exact solution chi(r) Sigma_1 with a smooth load on power and locally graded meshes; verification of the fields; scaled-error figure `figures/log_diagnostic.pdf` | Sect. 5, SM8 |
| `independent_check_solver/` | A separately written extended-precision solver (double-double and binary128 kernels in C) that recomputes 20 cases, among them all errors entering the strong-grading rates of Table 2 | Sect. 5, SM1 |
| `corner_exponents/` | Corner exponents of the clamped plate at the re-entrant corner and the root count | Sect. 2, App. A |
| `convex_corner/` | Experiments with a singular convex corner and the second exponent | SM3 |
| `smooth_load/` | Smooth load f = 1 and the leading corner coefficient (`table_smooth_main.py`: a main-text table in an earlier version) | Sect. 5, SM3 |
| `bound_check/` | Numerical check of the two-sided bound of Theorem 3.7 (coefficient 4); the one authoritative reproduction path for this check | Sect. 5, SM4 |
| `c1_lines/` | Splines that are C^1 across the lines through the corner | SM5 |
| `supplement_tables/` | Builds the large supplement tables from the stored results | SM2, SM3 |
| `figures/` | Figures written by the plotting scripts | |

## How to run

All commands are run from the folder named.

**Corner exponents** (seconds):
```bash
cd corner_exponents
python verify_wedge_roots.py      # prints ALL CHECKS PASSED
python branch_roots.py
```

**Main study** (hours in total):
```bash
cd main_numerics
OMP_NUM_THREADS=2 python cr_lshape_numerics.py verify
OMP_NUM_THREADS=2 python cr_lshape_numerics.py quadcheck
OMP_NUM_THREADS=2 python cr_lshape_numerics.py crosscheck
OMP_NUM_THREADS=2 python cr_lshape_numerics.py main
OMP_NUM_THREADS=2 python cr_lshape_numerics.py main --resume --extend --nmax 256 --only c0:1,cmax0:2,cmax0:3
python analyze.py
python make_figures.py            # supplement figures and table_cr_lshape.tex
python make_figure_numerics.py    # Figure 1 of the paper (uses stream_function_and_pversion/results)
python make_table_errors.py --disk   # Table 2 of the paper
```
The part `bound` of `cr_lshape_numerics.py` is not part of this workflow: it checks an earlier, weaker form of the
bound (coefficient 5) and is kept with its stored results (`results_bound.json`) for the record only. The check of
Theorem 3.7 is reproduced by `bound_check/` (see **Two-sided bound** below).

**Stream function and p-version** (about 2.5 hours in total, up to 2.5 GB):
```bash
cd stream_function_and_pversion
export OMP_NUM_THREADS=2
python run_stream.py main --p 1;  python run_stream.py main --p 2;  python run_stream.py main --p 3
python run_stream.py local --p 1; python run_stream.py local --p 2
python pversion.py --pmax 24 --pmp 8 --pmode 16
python pversion.py --pmin 25 --pmax 32 --pmp 0 --pmode 0 --out pversion_ext.json
python conditioning.py energy; python conditioning.py oned; python conditioning.py twod
python conditioning.py dps;    python conditioning.py dps2
python analyze.py                # results/tables.md, results/analysis.json
python make_figures.py           # working figures in figures/ of this folder
```

**Independent extended-precision check** (cases a-g: about 1 h 45 min, up to 2.6 GB):
```bash
cd independent_check_solver
gcc -O2 -march=native -ffp-contract=off -fno-fast-math -fopenmp -fPIC -shared -o build/xpkern_dd.so xpkern.c -lm
gcc -O2 -march=native -ffp-contract=off -fno-fast-math -fopenmp -fPIC -shared -DUSE_F128 -o build/xpkern_f128.so xpkern.c -lm
./run_all.sh                      # eight cases
./run_headline.sh                 # two critical-grading cases behind the rates of Table 2
./run_endpoints.sh                # v1.2: cases h-m (n = 128, 256: up to 14 GB each, about 2 h)
./run_endpoints_half.sh           # v1.2: cases n, o, q, r
./run_endpoints_last.sh           # v1.2: cases l, m alone (as run for the stored results)
python disk_check.py g_c0p1_crit_n128 ...   # v1.2: disk parts r < 1/4 of the two solutions
python summarize.py > results/summary_tables.txt
```

**Smooth-load exact solution** (about 1 h on power meshes, 40 min on locally graded meshes, up to 2.5 GB per run):
```bash
cd cutoff_benchmark
OMP_NUM_THREADS=2 python run_cutoff.py verify; OMP_NUM_THREADS=2 python run_cutoff.py quadsel
OMP_NUM_THREADS=2 python run_cutoff.py main
OMP_NUM_THREADS=2 python run_cutoff_local.py check; OMP_NUM_THREADS=2 python run_cutoff_local.py quad
for p in 1 2 3; do OMP_NUM_THREADS=2 python run_cutoff_local.py main --p $p; done
python make_tables.py; python make_tables_local.py; python make_figure_log.py
```

**Supplement experiments:**
- **Convex corner:** run the scripts in `convex_corner/` (`verify_convex.py`, `run_exp1.py`, `run_exp2.py`,
  `proxy_tensor.py`, `proxy_oscfit.py`, then `analyze.py`).
- **Smooth load:** the runs listed in `smooth_load/README.md` (`queue2.sh`, `queue5.sh`), then `analyze.py`,
  `summarize.py`, `c1_estimate.py` and `table_smooth_main.py`; `smooth_load/independent_check/` holds a separately
  written double-precision cross-check (`cr_double.py`, `c1_double.py`) of the coarse levels.
- **Two-sided bound** (Theorem 3.7, Sect. 5 and SM4; the authoritative reproduction of this check):
  `bound_check/run_all.sh` (42 cases at strong grading) and `bound_check/bound_old.py` (the 24 cases of the
  superseded part `bound` of `main_numerics/`, recomputed with coefficient 4), then `analyze.py`.
- **C^1 lines:** `c1_lines/c1lines.py main` and `run_supp.sh`, then `analyze.py`.
- **Supplement tables** (seconds): `supplement_tables/run_all.sh`.

`guard.sh` and `watchdog.sh` only limit memory and threads; they can be omitted. The empty `logs/` folders (and
`independent_check_solver/build/`) receive the run logs and the compiled kernels; the scripts expect them to exist.

## Changes

See `CHANGELOG.md`.

## License

MIT; see `LICENSE`.
