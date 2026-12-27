# Historical benchmark report and projected dense baseline

The tables below predate separate physical and pinned diagnostics. The historical 3D residuals cannot establish physical convergence of the undamped system or serve as a like-for-like comparison with the current damped cases.

The repository includes a recorded [benchmark dataset](../benchmarks/results.json) and its [driver](../benchmarks/benchmark_openlbm.py). OpenLBM timings, process RSS, the small dense comparison and the calibration runs are measurements from one host. **The T21/T42 legacy dense memory and runtime comparisons are estimates, not timings of the legacy executable.** Results depend on the workload, solver tolerance, CPU, compiler, BLAS and thread counts.

A separate [measured historical dry TINTGR comparison](../examples/legacy_comparison/measured-historical-dry-e0355b10.md) reports actual numerical compatibility for two fixed cases, not a controlled comparative timing benchmark. The separately distributed Fortran `ln_solver2.2` implementation, inputs and binaries are not included or required for these examples. Here its dimensions are used only for an analytical dense-storage/FLOP-count comparison. The T7L5 direct check assembles the **OpenLBM** operator and tests its solution against a dense solve; it is not a numerical equivalence test against the legacy model.

## Hardware & Methodology

- **Host**: 4-core ARM Neoverse-N1 (`aarch64`), 23.41 GiB RAM, Python 3.12.3, NumPy 1.26.4, GCC C++20 + OpenMP.
- **Historical convergence gate**: The recorded runs required `converged == True` and the then-reported relative residual $\|L x + f\|_2 / \|f\|_2 < 10^{-8}$ (`tol=1e-9`, `restart=60`).
- **Isolated process memory measurement**: Every OpenLBM case runs in a fresh subprocess with `OPENBLAS_NUM_THREADS=1` (preventing NumPy's multi-threaded OpenBLAS scratch pool from inflating process RSS) and records true child peak RSS via Linux `/proc/self/status` `VmHWM` alongside C++ native `model.memory_bytes`.
- **Projected dense baseline**: For T21L20/T42L20, `N = ((T+1)^2 - 1)(3K+1)` gives 29,463/112,728 legacy degrees of freedom. A single float64 dense matrix would occupy 6.945/101.66 GB. The large-system runtime estimates (6,233.5/349,110.4 seconds) divide a dense LU FLOP count by the highest measured small-system throughput (2.74 GFLOP/s at sizes 512 through 3,072); no large dense solve, disk I/O or legacy model run was timed. Ratios in the table compare these estimates with the recorded OpenLBM measurements and are not guaranteed speedups.

## 1. Steady-State Solve: Convergence, Memory & Speedup

| Case | Basic State | DOFs ($N$) | Iters | Rel. Residual | Steady Wall (s) | Native Mem (MiB) | Peak RSS (MiB) | Estimated dense matrix (MiB) | Mem Reduction (vs RSS / Native) | Projected time ratio (dense/OpenLBM) | 10x Mem / 100x Speed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `T21L20_rest` | Resting | 29,524 | 1 | `3.13e-16` | **0.0043** | 5.83 | 97.2 | 6,622.8 | **68.1x** / 1,135.8x | **1,460,464x** | PASS |
| `T21L20_zonal_jet` | Zonal jet | 29,524 | 33 | `1.23e-10` | **0.1223** | 23.18 | 117.9 | 6,622.8 | **56.2x** / 285.7x | **50,977x** | PASS |
| `T21L20_3d` | 3D jet + waves | 29,524 | 260 | `3.41e-11` | **0.9800** | 23.18 | 136.8 | 6,622.8 | **48.4x** / 285.7x | **6,361x** | PASS |
| `T42L20_rest` | Resting | 112,789 | 1 | `2.83e-16` | **0.0163** | 21.81 | 130.6 | 96,951.3 | **742.1x** / 4,445.3x | **21,385,783x** | PASS |
| `T42L20_zonal_jet` | Zonal jet | 112,789 | 31 | `4.83e-10` | **0.5734** | 142.13 | 262.2 | 96,951.3 | **369.8x** / 682.2x | **608,868x** | PASS |
| `T42L20_3d` | 3D jet + waves | 112,789 | 1035 | `2.95e-11` | **39.2770** | 142.13 | 621.5 | 96,951.3 | **156.0x** / 682.2x | **8,888x** | PASS |

The table above and `results.json` were recorded with an earlier solver version. The current solver was measured separately against the version before the flexible GMRES and the full Schur preconditioner, on a 4-core x86-64 host (Intel Xeon 2.1 GHz, GCC 13, portable build, 4 threads, `tol=1e-9`, `restart=60`, default energy-scaled residual norm). The `zonal_jet` rows use a jet of 25 m/s; `benchmark_openlbm.py` uses 20 m/s and the unscaled norm, which gives 119 iterations before and 20 now for `T42L20_zonal_jet`:

| Case | Iterations (before) | Iterations (now) | Solve (before, s) | Solve (now, s) | Native Mem (before / now, MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `T21L20_zonal_jet` | 41 | 19 | 0.079 | **0.032** | 20 / 22 |
| `T21L20_3d` | 234 | 119 | 0.53 | **0.27** | 20 / 22 |
| `T42L20_zonal_jet` | 302 | 19 | 3.18 | **0.21** | 65 / 131 |
| `T42L20_3d` | 1249 | 408 | 45.4 | **9.47** | 65 / 131 |

The discretized equations are identical in both versions. In the two `3d` cases the gauge-pinned residual meets the tolerance, while the energy-scaled physical residual stays near `7e-3` in both versions because this basic state is not mass balanced (`info.converged` is `False`, `info.pinned_converged` is `True`).

## 2. Measured dense vs. matrix-free solves of the same OpenLBM operator (`T7L5`, Zonal Jet)

At `T7L5` (`N = 1,024`, dense matrix `8.0 MiB`), where the full column-by-column dense matrix assembly and LAPACK `DGESV` can be executed directly on the same host:

| Method | Matrix / Handle Mem | Assembly (ms) | Solve (ms) | Total (ms) | Rel. Residual | Solution Rel. Diff | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenLBM operator, dense assembly + `DGESV` | 8.00 MiB | 107.68 | 259.10 | **366.78** | `7.25e-16` | (reference) | 1.0x |
| **OpenLBM matrix-free GMRES** (26 iters) | **0.58 MiB** | 0.00 | **3.34** | **3.34** | `9.43e-13` | **`7.04e-13`** | **109.8x** (77.6x vs DGESV-only) |

## 3. OpenMP Thread Scaling (`T42L20_zonal_jet`)

| OpenMP Threads | Matvec (ms) | Matvec Scaling | Steady Solve (s) | Steady Scaling | Semi-Implicit Step (ms/step) | Rel. Residual (Deterministic) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 25.66 | 1.00x | 2.007 | 1.00x | 62.71 | `4.83463592056245e-10` |
| 2 | 12.86 | **2.00x** | 1.036 | **1.94x** | 31.50 | `4.83463592056245e-10` |
| 4 | 6.87 | **3.73x** | 0.577 | **3.48x** | 17.13 | `4.83463592056245e-10` |

## 4. Semi-Implicit Time Integration & I/O Throughput

- **Time Integration (`dt = 1800 s`, 4 threads)**:
  - `T21L20_rest`: 480 steps (10 days) in `0.434 s` (`0.90 ms/step`, **23.0 sim-days/s**)
  - `T21L20_zonal_jet`: 480 steps (10 days) in `1.728 s` (`3.60 ms/step`, **5.8 sim-days/s**)
  - `T21L20_3d`: 480 steps (10 days) in `1.828 s` (`3.81 ms/step`, **5.5 sim-days/s**)
  - `T42L20_rest`: 240 steps (5 days) in `0.872 s` (`3.63 ms/step`, **5.7 sim-days/s**)
  - `T42L20_zonal_jet`: 240 steps (5 days) in `4.073 s` (`16.97 ms/step`, **1.2 sim-days/s**)
  - `T42L20_3d`: 240 steps (5 days) in `4.211 s` (`17.55 ms/step`, **1.2 sim-days/s**)
- **NetCDF4 & GRIB2 I/O (`T42L20`, `u`, `v`, `T`, `ps`, 3.81 MiB raw float64 payload)**:
  - **NetCDF4**: write `36.5 ms` (`104.5 MiB/s`), read `18.4 ms` (`207.6 MiB/s`), file size `0.08 MiB` (compressed)
  - **GRIB2 (`libeccodes`)**: write `28.6 ms` (`133.2 MiB/s`), read `34.7 ms` (`109.9 MiB/s`), file size `0.95 MiB`
