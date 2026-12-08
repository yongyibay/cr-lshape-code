# Code and data for "A defect identity for the Ciarlet–Raviart method on Cartesian meshes of orthogonal polygons and sharp vorticity rates at a re-entrant corner"

This repository holds the code and the stored results behind every number, table and figure in the paper and its
supplementary materials.

## Requirements

- Python 3.14 with the packages in `requirements.txt` (`pip install -r requirements.txt`).
- For `independent_check_solver/` only: a C compiler with OpenMP and `__float128` support (gcc).
- All reported runs used `OMP_NUM_THREADS=2` and one heavy process at a time. The longest runs take one to two hours
  and need about 3 GB of memory.
- The shell scripts use the Python given in `$PYTHON` (default `python3`).

The stored results (`*.json`) reproduce all tables without recomputation. Large solution arrays (`*.npz`) are not
included; the scripts regenerate them.

## Folders

| Folder | Computes | Paper |
|---|---|---|
| `main_numerics/` | Main solver for the Ciarlet–Raviart method with tensor-product splines on the L-shape (`cr_lshape_numerics.py`, `mode_solver.py`); vorticity errors, best approximations, rates; LaTeX tables `table_*.tex` | Sect. 5, Table 2, SM2 |
| `stream_function_and_pversion/` | Stream-function errors, locally graded meshes, conditioning, p-version | Sect. 5, Figure 1, SM7, SM8 |
| `independent_check_solver/` | A separately written extended-precision solver (double-double and binary128 kernels in C) that recomputes ten cases | Sect. 5, SM1 |
| `corner_exponents/` | Corner exponents of the clamped plate at the re-entrant corner and the root count | Sect. 2, App. A |
| `convex_corner/` | Experiments with a singular convex corner and the second exponent | SM3 |
| `smooth_load/` | Smooth load f = 1 and the leading corner coefficient; Table 3 (`table_smooth_main.py`) | Sect. 5, Table 3, SM3 |
| `bound_check/` | Numerical check of the two-sided bound | SM4 |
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
OMP_NUM_THREADS=2 python cr_lshape_numerics.py bound
OMP_NUM_THREADS=2 python cr_lshape_numerics.py main
OMP_NUM_THREADS=2 python cr_lshape_numerics.py main --resume --extend --nmax 256 --only c0:1,cmax0:2,cmax0:3
python analyze.py
python make_figures.py            # supplement figures and table_cr_lshape.tex
python make_figure_rework_s5.py   # Figure 1 of the paper (uses stream_function_and_pversion/results)
```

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
python analyze_rework.py
python make_figures_rework.py    # working figures in figures/ of this folder
```

**Independent extended-precision check** (about 1 h 45 min, up to 2.6 GB):
```bash
cd independent_check_solver
gcc -O2 -march=native -ffp-contract=off -fno-fast-math -fopenmp -fPIC -shared -o build/xpkern_dd.so xpkern.c -lm
gcc -O2 -march=native -ffp-contract=off -fno-fast-math -fopenmp -fPIC -shared -DUSE_F128 -o build/xpkern_f128.so xpkern.c -lm
./run_all.sh                      # eight cases
./run_headline.sh                 # two critical-grading cases behind the rates of Table 2
python summarize.py > results/summary_tables.txt
```

**Supplement experiments:**
- **Convex corner:** run the scripts in `convex_corner/` (`verify_convex.py`, `run_exp1.py`, `run_exp2.py`,
  `proxy_tensor.py`, `proxy_oscfit.py`, then `analyze.py`).
- **Smooth load:** `smooth_load/queue*.sh`, then `analyze.py`, `summarize.py`, `c1_estimate.py` and
  `table_smooth_main.py` (Table 3 of the paper); `smooth_load/independent_check/` holds a separately written
  double-precision cross-check (`my_cr.py`, `my_c1.py`) of the coarse levels.
- **Two-sided bound:** `bound_check/run_all.sh`, then `analyze.py`.
- **C^1 lines:** `c1_lines/c1lines.py main` and `run_supp.sh`, then `analyze.py`.
- **Supplement tables** (seconds): `supplement_tables/run_all.sh`.

`guard.sh` and `watchdog.sh` only limit memory and threads; they can be omitted.

## Changes

See `CHANGELOG.md`.

## License

MIT; see `LICENSE`.
