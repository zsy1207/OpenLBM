# OpenLBM

**OpenLBM** is a modern, high-performance **Dry Linear Baroclinic Model (LBM)** built with a **C++20 + OpenMP** spectral dynamical core and a clean **Python** API supporting **NetCDF4**, **xarray**, and **GRIB2** (`ecCodes`) I/O.

OpenLBM applies its linear operator without assembling a dense matrix. It provides steady-state GMRES/BiCGSTAB solvers, transient semi-implicit/RK4 integration, a C ABI and a Python command-line interface. The scientific model is a **dry linear baroclinic model**, not a nonlinear general circulation model or an operational forecasting system.

## Features

- Matrix-free steady solves with spectral preconditioning for resting, zonal and zonally asymmetric basic states.
- A C++20 spectral dynamical core with OpenMP parallelism.
- A Python `DryLBM` API and `openlbm` CLI (`info`, `solve`, `integrate`, `convert`).
- NetCDF4 input/output, xarray conversion, and GRIB2 via the system ecCodes shared library.
- Synthetic forcing/response, spectral transform, dense-reference and I/O regression tests.

## Build and install from source

The supported build in this release targets **Linux** with GNU C++20, OpenMP, Make and Python 3.10+. Build on the machine where you will run the model: the Makefile uses native CPU optimizations. The source release contains no precompiled library. Optional xarray/GRIB operations and the full test suite need their dependencies.

On Debian/Ubuntu, install the build tools and system ecCodes runtime/tools:

```bash
sudo apt-get update
sudo apt-get install -y g++ make python3 python3-venv libeccodes-dev libeccodes-tools
```

From the top level of the cloned or extracted project (the directory with the Makefile):

```bash
python3 -m venv .venv
. .venv/bin/activate
make
python -m pip install -e '.[dev,xarray]'
openlbm info -T 7 -L 5
```

For core use without the test and xarray extras, install with `python -m pip install -e .`. Keep the checkout and `build/libopenlbm.so` together after editable installation. The Python package does **not** build the C++ core automatically; use `OPENLBM_LIB=/path/to/libopenlbm.so` to select an explicitly built library. Prebuilt wheels and a PyPI release are not assumed by these instructions.

## Quick Start (Python API)

```python
import numpy as np
from openlbm import DryLBM, SolverType, TimeScheme

# Initialize a T21L20 dry linear baroclinic model (resting basic state by default)
with DryLBM(truncation=21, nlev=20) as model:
    # Prescribe a localized Matsuno-Gill tropical diabatic heating forcing (K/s)
    lat, lon, sigma = model.lat, model.lon, model.sigma
    dlon = ((lon - 120.0 + 180.0) % 360.0) - 180.0
    horiz = np.exp(-0.5 * (lat[:, None] / 10.0) ** 2 - 0.5 * (dlon[None, :] / 25.0) ** 2)
    vert = np.sin(np.pi * np.clip(sigma, 0.0, 1.0))
    forcing_T = (2.0 / 86400.0) * vert[:, None, None] * horiz[None, :, :]

    # Solve for the steady linear response: L(x) + f = 0
    result = model.solve_steady(
        forcing_T=forcing_T, tol=1e-9, max_iter=300, restart=60, solver=SolverType.GMRES
    )
    info = result["info"]
    assert info.converged and info.rel_residual < 1e-8

    # Or integrate transiently in time (10 days at dt = 1800 s)
    transient = model.integrate(
        forcing_T=forcing_T, dt=1800.0, nsteps=480, scheme=TimeScheme.SEMI_IMPLICIT
    )

    # Save outputs to NetCDF4 and GRIB2
    model.to_netcdf("/tmp/openlbm_response.nc", result)
    model.to_grib("/tmp/openlbm_response.grib2", result)
```

## NetCDF4, xarray & GRIB2 I/O

```python
import numpy as np
from openlbm import DryLBM, read_netcdf, write_netcdf, read_grib, write_grib

with DryLBM(truncation=21, nlev=20) as model:
    bs = model.get_basic_state()
    write_netcdf("/tmp/basic_state.nc", bs, sigma=model.sigma, lat=model.lat, lon=model.lon)
    write_grib("/tmp/basic_state.grib2", bs, sigma=model.sigma, lat=model.lat, lon=model.lon)

    # Load back as dict or construct DryLBM directly from NetCDF4 / GRIB2 / xarray
    data_nc = read_netcdf("/tmp/basic_state.nc")
    data_grib = read_grib("/tmp/basic_state.grib2")

with DryLBM.from_netcdf("/tmp/basic_state.nc") as m_nc:
    ds = m_nc.to_xarray(m_nc.get_basic_state())

with DryLBM.from_grib("/tmp/basic_state.grib2") as m_grib:
    assert m_grib.truncation == 21
```

### Variable Naming, CF Metadata & Forcing Migration

- **Basic-state variables** (`DryLBM.from_netcdf`, `from_grib`, `from_xarray`): canonical names `u`, `v`, `T`, `ps`, common CF-1.8/reanalysis aliases (e.g. `u_wind`, `eastward_wind`, `air_temperature`, `ta`, `surface_air_pressure`), or matching CF `standard_name` attributes. Unrecognized files raise `ValueError` unless `allow_empty=True`.
- **Forcing variables** (`DryLBM.read_forcing`, `openlbm solve`, `openlbm integrate`): canonical tendency names `forcing_vor` (`s-2`), `forcing_div` (`s-2`), `forcing_T` (`K s-1`), `forcing_ps` (`Pa s-1`), explicit tendency/heating aliases (e.g. `heating`, `diabatic_heating`, `heating_rate`, `vorticity_forcing`, `divergence_tendency`), or matching CF-1.8 tendency `standard_name` attributes (`tendency_of_*`).
- **Ambiguous aliases (`q`, `Q`, `q1`)**: Because `q` commonly denotes specific humidity (`kg kg-1`) in reanalysis datasets and attributes are frequently stripped in processing, metadata-free `q`/`Q`/`q1` variables are **not** implicitly treated as `forcing_T`. They resolve to `forcing_T` only when accompanied by unambiguous CF temperature-tendency `standard_name` and/or SI tendency `units` (`K s-1`, `K/s`, etc.).
- **Migrating legacy bare forcing files (`T`, `vor`, `div`, `ps`)**: Earlier versions of `DryLBM.read_forcing()` fell back to bare `T`, `vor`, `div`, and `ps` variables. Bare state names without tendency metadata are now rejected to prevent accidental ingestion of atmospheric state files as forcings. Migrate legacy forcing files by renaming variables to `forcing_T`, `forcing_vor`, `forcing_div`, and `forcing_ps` (for example with `ncrename -v T,forcing_T forcing.nc` or `ds.rename({"T": "forcing_T"})`), or by attaching explicit CF-1.8 tendency `standard_name` and SI tendency `units` (`K s-1`, `s-2`, `Pa s-1`).

## Command-Line Interface

```bash
# Show model grid, spectral modes, DOF count, and native memory footprint
openlbm info -T 42 -L 20

# Solve steady linear response from NetCDF4 or GRIB2 forcing (and optional --basic-state)
openlbm solve -T 21 -L 20 --forcing forcing.nc --output response.nc --tol 1e-9 --restart 60

# Integrate transiently in time
openlbm integrate -T 21 -L 20 --forcing forcing.nc --output transient.nc --dt 1800 --nsteps 480

# Convert between NetCDF4 and GRIB2
openlbm convert response.nc response.grib2
```

## Running Tests & Benchmarks

```bash
# Run full verification suite (spectral, physics, dense match, I/O, CLI, packaging)
python -m pytest tests/

# Run full benchmark suite and regenerate benchmarks/results.json
python3 benchmarks/benchmark_openlbm.py --json-out benchmarks/results.json
```

---

## Benchmark report: measured OpenLBM runs and a projected dense baseline

The repository includes a recorded [benchmark dataset](benchmarks/results.json) and its [driver](benchmarks/benchmark_openlbm.py). OpenLBM timings, process RSS, the small dense comparison and the calibration runs are measurements from one host. **The T21/T42 legacy dense memory and runtime comparisons are estimates, not timings of the legacy executable.** Results depend on the workload, solver tolerance, CPU, compiler, BLAS and thread counts.

The separately distributed Fortran `ln_solver2.2` implementation, inputs and binaries are not included or required for these examples. Here its dimensions are used only for an analytical dense-storage/FLOP-count comparison. The T7L5 direct check assembles the **OpenLBM** operator and tests its solution against a dense solve; it is not a numerical equivalence test against the legacy model.

### Hardware & Methodology

- **Host**: 4-core ARM Neoverse-N1 (`aarch64`), 23.41 GiB RAM, Python 3.12.3, NumPy 1.26.4, GCC C++20 + OpenMP.
- **Strict convergence gate**: Every steady-state case enforces `converged == True` and true unscaled relative residual $\|L x + f\|_2 / \|f\|_2 < 10^{-8}$ (`tol=1e-9`, `restart=60`).
- **Isolated process memory measurement**: Every OpenLBM case runs in a fresh subprocess with `OPENBLAS_NUM_THREADS=1` (preventing NumPy's multi-threaded OpenBLAS scratch pool from inflating process RSS) and records true child peak RSS via Linux `/proc/self/status` `VmHWM` alongside C++ native `model.memory_bytes`.
- **Projected dense baseline**: For T21L20/T42L20, `N = ((T+1)^2 - 1)(3K+1)` gives 29,463/112,728 legacy degrees of freedom. A single float64 dense matrix would occupy 6.945/101.66 GB. The large-system runtime estimates (6,233.5/349,110.4 seconds) divide a dense LU FLOP count by the highest measured small-system throughput (2.74 GFLOP/s at sizes 512 through 3,072); no large dense solve, disk I/O or legacy model run was timed. Ratios in the table compare these estimates with the recorded OpenLBM measurements and are not guaranteed speedups.

### 1. Steady-State Solve: Convergence, Memory & Speedup

| Case | Basic State | DOFs ($N$) | Iters | Rel. Residual | Steady Wall (s) | Native Mem (MiB) | Peak RSS (MiB) | Estimated dense matrix (MiB) | Mem Reduction (vs RSS / Native) | Projected time ratio (dense/OpenLBM) | 10x Mem / 100x Speed |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `T21L20_rest` | Resting | 29,524 | 1 | `3.13e-16` | **0.0043** | 5.83 | 97.2 | 6,622.8 | **68.1x** / 1,135.8x | **1,460,464x** | PASS |
| `T21L20_zonal_jet` | Zonal jet | 29,524 | 33 | `1.23e-10` | **0.1223** | 23.18 | 117.9 | 6,622.8 | **56.2x** / 285.7x | **50,977x** | PASS |
| `T21L20_3d` | 3D jet + waves | 29,524 | 260 | `3.41e-11` | **0.9800** | 23.18 | 136.8 | 6,622.8 | **48.4x** / 285.7x | **6,361x** | PASS |
| `T42L20_rest` | Resting | 112,789 | 1 | `2.83e-16` | **0.0163** | 21.81 | 130.6 | 96,951.3 | **742.1x** / 4,445.3x | **21,385,783x** | PASS |
| `T42L20_zonal_jet` | Zonal jet | 112,789 | 31 | `4.83e-10` | **0.5734** | 142.13 | 262.2 | 96,951.3 | **369.8x** / 682.2x | **608,868x** | PASS |
| `T42L20_3d` | 3D jet + waves | 112,789 | 1035 | `2.95e-11` | **39.2770** | 142.13 | 621.5 | 96,951.3 | **156.0x** / 682.2x | **8,888x** | PASS |

### 2. Measured dense vs. matrix-free solves of the same OpenLBM operator (`T7L5`, Zonal Jet)

At `T7L5` (`N = 1,024`, dense matrix `8.0 MiB`), where the full column-by-column dense matrix assembly and LAPACK `DGESV` can be executed directly on the same host:

| Method | Matrix / Handle Mem | Assembly (ms) | Solve (ms) | Total (ms) | Rel. Residual | Solution Rel. Diff | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenLBM operator, dense assembly + `DGESV` | 8.00 MiB | 107.68 | 259.10 | **366.78** | `7.25e-16` | (reference) | 1.0x |
| **OpenLBM matrix-free GMRES** (26 iters) | **0.58 MiB** | 0.00 | **3.34** | **3.34** | `9.43e-13` | **`7.04e-13`** | **109.8x** (77.6x vs DGESV-only) |

### 3. OpenMP Thread Scaling (`T42L20_zonal_jet`)

| OpenMP Threads | Matvec (ms) | Matvec Scaling | Steady Solve (s) | Steady Scaling | Semi-Implicit Step (ms/step) | Rel. Residual (Deterministic) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 25.66 | 1.00x | 2.007 | 1.00x | 62.71 | `4.83463592056245e-10` |
| 2 | 12.86 | **2.00x** | 1.036 | **1.94x** | 31.50 | `4.83463592056245e-10` |
| 4 | 6.87 | **3.73x** | 0.577 | **3.48x** | 17.13 | `4.83463592056245e-10` |

### 4. Semi-Implicit Time Integration & I/O Throughput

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

## License

This distribution is available under the [MIT License](LICENSE). The separate legacy Fortran implementation and its datasets are not included; this license does not grant rights to those materials.
