# OpenLBM

**OpenLBM** is a **dry linear baroclinic model (LBM)** for studying how the atmosphere responds to heating and other forcing. Run experiments on your **personal computer** from Python or the command line.

- **One-command installation.** Run `pip install openlbm` on [supported](#installation) x86-64 Windows and Linux systems, including CentOS 7. pip installs the compiled model and its dependencies automatically. No compiler or manual library setup is needed.
- **High performance with C++20 and OpenMP.** In our [steady-state benchmark](https://github.com/zsy1207/OpenLBM/blob/v1.0.1/docs/historical-benchmarks.md#2-measured-dense-vs-matrix-free-solves-of-the-same-openlbm-operator-t7l5-zonal-jet), OpenLBM's matrix-free solver was **over 10× faster** than the dense solution method used by the original Fortran LBM.
- **Python and command-line workflows.** Use the `DryLBM` API or the `openlbm` CLI to prepare, solve, integrate and convert data with NetCDF4, xarray and GRIB2 (ecCodes).

The spectral core provides GMRES and BiCGSTAB steady solvers, semi-implicit and RK4 time integration, and a C ABI. It supports resting, zonal and zonally asymmetric basic states. Nonlinear circulation modeling and operational forecasting are outside its scope.

## Installation

Install [OpenLBM 1.0.1 from PyPI](https://pypi.org/project/openlbm/1.0.1/) with **Python 3.10–3.12**.

```bash
python -m pip install openlbm

# Verify installation
openlbm info -T 7 -L 5
```

Prebuilt wheels cover Linux x86-64 (glibc 2.17+) and 64-bit Windows (`win_amd64`). pip installs NumPy, netCDF4, xarray and ecCodes automatically. On macOS and Linux `aarch64`, `pip` builds from source using a C++20 compiler with **OpenMP** and CMake (macOS Apple Clang requires an OpenMP runtime such as Homebrew `libomp`, or Homebrew GCC).

**Python 3.13 or newer on Windows or modern Linux?** PyPI lists a Python 3.12 upper limit for all of 1.0.1, so pip may select 1.0.0. To install 1.0.1 without compiling, use the [Windows wheel](https://github.com/zsy1207/OpenLBM/releases/download/v1.0.1/openlbm-1.0.1-py3-none-win_amd64.whl) or [Linux wheel](https://github.com/zsy1207/OpenLBM/releases/download/v1.0.1/openlbm-1.0.1-py3-none-manylinux_2_28_x86_64.whl) (glibc 2.28+) with the commands below.

On **CentOS 7 x86-64** and other Linux systems with glibc 2.17–2.27, use
**CPython 3.10–3.12** in a clean virtual environment. Starting with 1.0.1, pip
selects the `manylinux2014` wheel and compatible dependencies, including
ecCodes 2.38.3 with its bundled native library. No compiler, conda or glibc
upgrade is required. For machines without PyPI access, see the
[offline installation guide](https://github.com/zsy1207/OpenLBM/blob/v1.0.1/docs/building-from-source.md#centos-7-x86-64-glibc-217).

```bash
python -m pip install --only-binary=:all: "openlbm==1.0.1"
python -m pip check
python -m eccodes selfcheck
openlbm info -T 7 -L 5
```

For direct installation, download and [verify the release files](https://github.com/zsy1207/OpenLBM/blob/v1.0.1/docs/release-verification.md) for your platform. Run the matching command in the download directory.

```bash
# Linux (x86_64, glibc >= 2.28)
python3 -m pip install ./openlbm-1.0.1-py3-none-manylinux_2_28_x86_64.whl

# CentOS 7 and Linux x86_64 with glibc 2.17–2.27 (CPython 3.10–3.12)
python3 -m pip install ./openlbm-1.0.1-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl

# Windows (64-bit)
python -m pip install ./openlbm-1.0.1-py3-none-win_amd64.whl
```

For editable development from a local checkout (adding test, lint, and formatting tools):

```bash
python -m pip install -e '.[dev]'
```

See [Building from source](docs/building-from-source.md) for C++20/CMake builds, Windows ABI notes, C ABI versioning, and solver memory tuning, and [Verifying release downloads](docs/release-verification.md) for SHA-256 checksum and SLSA provenance verification.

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
    # Defaults to residual_norm="energy_scaled" (pass residual_norm="unscaled" for legacy v0.1 Euclidean 2-norm)
    result = model.solve_steady(
        forcing_T=forcing_T, tol=1e-9, max_iter=300, restart=60, solver=SolverType.GMRES
    )
    info = result["info"]
    assert info.converged and info.rel_residual < 1e-8
    print(
        f"Converged in {info.iterations} iters (rel_residual={info.rel_residual:.2e}); "
        f"max |u|={np.max(np.abs(result['u'])):.2f} m/s, "
        f"max |T|={np.max(np.abs(result['T'])):.2f} K, "
        f"max |ps|={np.max(np.abs(result['ps'])):.1f} Pa"
    )

    # Convert the steady response dict into a labeled xarray.Dataset
    ds = model.to_xarray(result)
    print(ds)

    # Or integrate transiently in time (10 days at dt = 1800 s)
    transient = model.integrate(
        forcing_T=forcing_T, dt=1800.0, nsteps=480, scheme=TimeScheme.SEMI_IMPLICIT
    )

    # Save outputs to NetCDF4 and GRIB2
    model.to_netcdf("openlbm_response.nc", result)
    model.to_grib("openlbm_response.grib2", result)
```

`DryLBM.solve_steady(...)` returns a dictionary with the grid-space linear response arrays (all `float64` in SI units) and solver diagnostics:

| Key | Description | Shape | SI Units |
| --- | --- | --- | --- |
| `u` | Zonal wind perturbation | `(nlev, nlat, nlon)` | `m s-1` |
| `v` | Meridional wind perturbation | `(nlev, nlat, nlon)` | `m s-1` |
| `vor` | Relative vorticity perturbation | `(nlev, nlat, nlon)` | `s-1` |
| `div` | Horizontal divergence perturbation | `(nlev, nlat, nlon)` | `s-1` |
| `T` | Temperature perturbation | `(nlev, nlat, nlon)` | `K` |
| `ps` | Surface pressure perturbation | `(nlat, nlon)` | `Pa` |
| `info` | `SolveInfo` diagnostics (`converged`, `iterations`, `rel_residual`, `abs_residual`, `residual_norm`, …) | scalar metadata | — |

For a model that will only evaluate the dry operator or integrate in time, pass
`transient_only=True` to `DryLBM(...)`. This explicitly disables every steady solver
and preconditioner call (including zero forcing), while retaining the same physical
operator and RK4/IMEX integration. Ordinary models remain steady-capable and allocate
steady preconditioner tables lazily. Pass the option explicitly again when reloading a
saved basic state using `from_netcdf`, `from_xarray`, or `from_grib`; it is not a
persisted physical state or a total memory limit. Older native libraries raise
`NotImplementedError`. See [Solver memory](docs/building-from-source.md#solver-memory).

Since v1.0.0, `DryLBM` supports any 5-smooth longitude count
(`nlon = 2^a * 3^b * 5^c >= 4` and `>= 2*T + 2`) via a mixed-radix 2/3/5 Stockham FFT
and defaults to `grid_sizing=GridSizingMode.SMOOTH` (`"smooth"`), selecting the
smallest even 5-smooth quadratic grid (e.g., T31 `48x96`, T63 `96x192`, T106
`160x320`, T127 `192x384`; T21 `32x64`, T42 `64x128`, and T85 `128x256` are
unchanged). To reproduce `v0.1`/`v0.2.0` power-of-two default grids (such as T31
`64x128` or T63 `128x256`) or match existing checkpoints and forcing grids, pass
`grid_sizing=GridSizingMode.LEGACY_POW2` (`"legacy_pow2"`) or explicit `nlat`/`nlon`;
`DryLBM.from_netcdf()`, `from_xarray()`, and `from_grib()` reload saved files on
their exact stored grid. See [Migrating to v1.0](docs/migration-v0.2.md#smooth-default-grids--mixed-radix-fft).

## Command-Line Interface

```bash
# Show model grid, spectral modes, DOF count, and native memory footprint
openlbm info -T 42 -L 20

# Generate synthetic tropical Gill heating (forcing.nc) and basic state (basic_state.nc) using only the installed wheel
python -c "import numpy as np; from openlbm import DryLBM, write_netcdf; m = DryLBM(21, 20); dlon = ((m.lon - 120.0 + 180.0) % 360.0) - 180.0; fT = (2.0 / 86400.0) * np.sin(np.pi * np.clip(m.sigma, 0.0, 1.0))[:, None, None] * np.exp(-0.5 * (m.lat[:, None] / 10.0) ** 2 - 0.5 * (dlon[None, :] / 25.0) ** 2)[None, :, :]; write_netcdf('forcing.nc', {'forcing_T': fT}, sigma=m.sigma, sigma_half=m.sigma_half, lat=m.lat, lon=m.lon); m.to_netcdf('basic_state.nc'); m.close()"

# Solve steady linear response from NetCDF4 or GRIB2 forcing (and optional --basic-state)
openlbm solve -T 21 -L 20 --forcing forcing.nc --output response.nc --tol 1e-9 --restart 60

# Solve with an explicit basic state and momentum hyper-diffusion mode
openlbm solve --basic-state basic_state.nc --forcing forcing.nc --output response.nc \
  --hdiff-momentum-mode shifted

# Opt into legacy v0.1 raw Euclidean 2-norm convergence gating when migrating existing tolerances
openlbm solve -T 21 -L 20 --forcing forcing.nc --output response.nc --tol 1e-9 --residual-norm unscaled

# Integrate transiently in time
openlbm integrate -T 21 -L 20 --forcing forcing.nc --output transient.nc --dt 1800 --nsteps 480

# Convert between NetCDF4 and GRIB2
openlbm convert response.nc response.grib2
```

If integration produces a non-finite state, residual, or output field, `openlbm integrate` exits with status 2 before writing the output. Any existing output file is preserved. Try reducing `--dt`.

### Additional CLI Options

OpenLBM v1.0.0 also provides:

- `openlbm prepare` to regrid pressure-level or hybrid-sigma-pressure reanalysis NetCDF files onto native OpenLBM sigma and Gaussian grids (providing `--surface-file` enables 2 m / 10 m near-surface anchors automatically unless `--no-surface-anchors` is passed; `--demo` runs an in-memory self-check).
- File-aware `openlbm info <file>` (with optional `--json`) to inspect NetCDF4 or GRIB2 grid dimensions, vertical coordinates, sigma range, persisted physics metadata, and non-SI unit advisories without constructing a solver.
- `--convert-units` on `openlbm solve` and `openlbm integrate` to opt into automatic CF unit conversion (e.g. `hPa`, `degC`, `K day-1`) for `--basic-state`, `--forcing`, and `--initial-state`.

`openlbm solve` and `openlbm integrate` also accept `--vertical-scheme` (`simmons_burridge`, `legacy_midpoint`, `arakawa_suarez`), `--hdiff-momentum-mode historical_shifted`, `--hdiff-order`, `--hdiff-efold-sec` (`<= 0` disables), and `--pi-damping`, and print the active `vertical_scheme` and `hdiff_momentum_mode` in their completion summary. Steady-state preconditioner budgeting via `--precond-max-bytes` applies only to `openlbm solve`. `openlbm integrate` constructs a `transient_only=True` model when supported by the loaded native library (falling back to a standard model on older native libraries) and additionally supports multi-step trajectory output and restarts via `--output-interval`, `--initial-state`, `--time-index`, `--include-initial` / `--no-include-initial`, and `--time-origin` (NetCDF4 output only):

```bash
# Prepare a native-sigma basic state (demo mode) and inspect NetCDF4 metadata
openlbm prepare --demo -T 21 -L 20 --output prepared_demo.nc
openlbm info prepared_demo.nc
openlbm info forcing.nc --json

# Override vertical physics, hyper-diffusion, preconditioner budget, pi damping, or opt into CF unit conversion
openlbm solve --basic-state basic_state.nc --forcing forcing.nc --output response.nc \
  --vertical-scheme simmons_burridge --hdiff-momentum-mode shifted \
  --hdiff-order 2 --hdiff-efold-sec 86400 --precond-max-bytes 268435456 --pi-damping 1e-6 --convert-units

# Record a multi-step NetCDF4 trajectory (excluding t=0) with CF-1.8 time origin and explicit hyper-diffusion
openlbm integrate --basic-state basic_state.nc --forcing forcing.nc --output trajectory.nc \
  --dt 1800 --nsteps 16 --output-interval 4 --no-include-initial \
  --time-origin "2000-01-01 00:00:00" --hdiff-order 2 --hdiff-efold-sec 86400 --convert-units

# Restart a free-decay integration from a saved trajectory snapshot
openlbm integrate --basic-state basic_state.nc --initial-state trajectory.nc --time-index -1 \
  --output restart.nc --dt 1800 --nsteps 8
```

### Residual Norms, Migration & Stored Metadata

Steady solves in Python and `openlbm solve` now default to `residual_norm="energy_scaled"` (pass `residual_norm="unscaled"` / `--residual-norm unscaled` for legacy v0.1 Euclidean 2-norm tolerances) and record full scaled, unscaled, and per-equation residual metadata.
See [Migrating to v1.0](docs/migration-v0.2.md#residual-norms--stored-metadata) for Python/CLI migration and metadata details, and [Building from source — C ABI, C++ API & Versioning Policy](docs/building-from-source.md#c-abi-c-api--versioning-policy) for C entry-point compatibility.

## Core I/O

OpenLBM supports **NetCDF4**, **xarray**, and **GRIB2** (`eccodes`) input and output out of the box:

```python
from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme, read_grib, read_netcdf, write_grib

with DryLBM(truncation=21, nlev=20) as model:
    bs = model.get_basic_state()
    model.to_netcdf("basic_state.nc")
    write_grib("basic_state.grib2", bs, sigma=model.sigma, lat=model.lat, lon=model.lon)

    # Load back as dict or construct DryLBM directly from NetCDF4 / GRIB2 / xarray
    data_nc = read_netcdf("basic_state.nc")
    data_grib = read_grib("basic_state.grib2")

with DryLBM.from_netcdf("basic_state.nc") as m_nc:
    assert m_nc.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
    assert m_nc.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
    ds = m_nc.to_xarray(m_nc.get_basic_state())

with DryLBM.from_grib("basic_state.grib2", vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE, hdiff_momentum_mode=HdiffMomentumMode.SHIFTED) as m_grib:
    assert m_grib.truncation == 21
    assert m_grib.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
    assert m_grib.hdiff_momentum_mode == HdiffMomentumMode.SHIFTED
```

### xarray Trajectories, Restarts & Unit Conversion

`DryLBM.to_xarray(..., time_origin=..., calendar=...)` exports multi-step `integrate(...)` trajectories with CF-1.8 time coordinates, `read_forcing_xarray(...)` and `read_state_xarray(...)` load forcings and time-indexed snapshots directly from `xarray.Dataset` objects, and `integrate(..., initial_state=ds)` accepts a single-snapshot `xarray.Dataset` directly for restarts:

```python
import numpy as np
import xarray as xr
from openlbm import DryLBM, TimeScheme

with DryLBM(truncation=7, nlev=5, transient_only=True) as model:
    # Build a CF-labeled heating dataset in K day-1 and load it with opt-in unit conversion
    heating_k_day = np.zeros((model.nlev, model.nlat, model.nlon))
    heating_k_day[2] = 2.0 * np.cos(np.deg2rad(model.lat))[:, None]
    forcing_ds = xr.Dataset(
        {"forcing_T": (("sigma", "lat", "lon"), heating_k_day, {"units": "K day-1"})},
        coords={"sigma": model.sigma, "lat": model.lat, "lon": model.lon},
    )
    forcing = model.read_forcing_xarray(forcing_ds, convert_units=True)

    # Integrate and export a multi-step trajectory with CF-1.8 time metadata
    traj = model.integrate(
        forcing_T=forcing["forcing_T"],
        dt=1800.0,
        nsteps=4,
        output_interval=2,
        include_initial=True,
        scheme=TimeScheme.SEMI_IMPLICIT,
    )
    traj_ds = model.to_xarray(
        traj, time_origin="2000-01-01 00:00:00", calendar="proleptic_gregorian"
    )

    # Read back a specific snapshot with read_state_xarray, or restart directly from an xarray.Dataset
    last_state = model.read_state_xarray(traj_ds, time_index=-1)
    restarted = model.integrate(
        initial_state=traj_ds.isel(time=-1),
        dt=1800.0,
        nsteps=2,
        scheme=TimeScheme.SEMI_IMPLICIT,
    )
    assert last_state["T"].shape == restarted["T"].shape
```

All `DryLBM` loaders (`from_netcdf`, `from_grib`, `from_xarray`, `read_forcing`, `read_forcing_xarray`, `read_state`, `read_state_xarray`) default to strict SI validation (`convert_units=False`) and accept opt-in `convert_units=True` to convert recognized CF units (such as `hPa`, `degC`, or `K day-1`) to SI in memory; `openlbm.convert_fields_to_si` exposes the same conversion directly for field dictionaries.

### Reanalysis Basic-State Preparation

Installed wheel and package users can prepare pressure-level or hybrid-sigma-pressure ERA5/NCEP/CMIP datasets onto native `DryLBM` sigma and Gaussian grids via the packaged `openlbm prepare` CLI or directly in Python via `openlbm.prepare_basic_state` and the composable helpers in `openlbm.reanalysis` (`regrid_horizontal_to_gaussian`, `interpolate_pressure_to_sigma`, `interpolate_hybrid_to_sigma`), without cloning the repository. See [Reanalysis-driven transient experiments](docs/reanalysis_experiments.md#prepare-your-own-inputs) for usage details and scientific guardrails.

### Variable Naming, CF Metadata & Forcing Migration

Basic-state loaders accept canonical names (`u`, `v`, `T`, `ps`) and CF-1.8 geographic aliases, while forcing loaders require explicit tendency names (`forcing_vor`, `forcing_div`, `forcing_T`, `forcing_ps`), tendency aliases, or CF tendency metadata in SI units on sigma levels.
See [Migrating to v1.0](docs/migration-v0.2.md#variable-naming-cf-metadata--forcing-migration) for legacy bare forcing migration, ambiguous `q`/`Q`/`q1` rules, unit conversion, and vertical-level validation.

### Vertical Discretization, Legacy Files & GRIB2 Compatibility

New `DryLBM(...)` models default to `VerticalScheme.SIMMONS_BURRIDGE` (with optional `LEGACY_MIDPOINT` and `ARAKAWA_SUAREZ`). `model.to_netcdf()` and `model.to_xarray()` persist `sigma_half`, `vertical_scheme`, and `hdiff_momentum_mode` as well as damping/hyper-diffusion settings (`damping_preset`, `hdiff_order`, `hdiff_efold_sec`, `pi_damping`, 1D damping profiles `rayleigh_vor`/`rayleigh_div`/`newtonian_T`) and custom `physical_constants` (`physical_constants_*` attributes for `radius`, `omega`, `gravity`, `r_gas`, `cp`, `p_ref`), so `from_netcdf()`/`from_xarray()` restore them automatically (explicit keyword arguments override persisted attributes; runtime options such as `transient_only`, `num_threads`, and TINTGR history are not persisted). Legacy v0.1 files and GRIB2 default to `LEGACY_MIDPOINT` with arithmetic-midpoint interfaces, `HdiffMomentumMode.LEGACY`, and default damping and Earth constants unless specified (`model.to_grib()` warns on non-default settings or custom `physical_constants`).
See [Migrating to v1.0](docs/migration-v0.2.md#vertical-discretization-legacy-files--grib2-compatibility) for full I/O compatibility details and [Building from source — C ABI, C++ API & Versioning Policy](docs/building-from-source.md#c-abi-c-api--versioning-policy) for C ABI v1/v2 layout and feature detection.

## Documentation Index

### Scientific Formulation & Experiments
- [Dry primitive equations and linearization](docs/equations.md) — Model equations, vertical discretization, and physical sign and unit conventions.
- [Historical full-output qualification (development snapshot)](docs/scientific-diagnostic-validation-e6d3804.md) — Independently verified W/Z and paired streamfunction/velocity-potential comparisons; not a final v1.0.0 artifact receipt.
- [Independent historical dry validation (development snapshot)](docs/scientific-validation-53b7.md) — Four actual fixed-input old/new cases and quantitative errors; distinct from final release-artifact acceptance.
- [ERA5 June 2022 historical dry example](docs/june2022-dry.md) — Reproducible monthly input preparation and 30-day T42L20 compatibility integration with reconstructed heating (not the original Fu experiment).
- [Reanalysis-driven transient experiments and reconstruction limits](docs/reanalysis_experiments.md) — October 2010 stability diagnostics, Fu et al. (2024) figure-derived heating candidates, and user-supplied-data workflows.
- [Experimental historical dry integration](docs/legacy-tintgr-dry.md) — Explicit compatible dry trajectory and two-level checkpoint API, separate from modern strict linear defaults.
- [Experimental historical dry AIM diagnostic](docs/legacy-aim-dry.md) — Explicit projected finite-step and forcing diagnostics, not a modern steady solver or established legacy numerical parity.
- [Experimental same-zonal NSTP1 AIM steady diagnostic](docs/experimental-aim-steady-dry.md) — Optional SciPy-backed projected finite-step equation solver, no default changes or verified legacy parity.
- [Experimental historical two-level time mechanism](docs/legacy-two-level-time.md) — Opt-in `LegacyTwoLevelTime` primitive for controlled historical time-control comparisons.
- [Experimental historical sigma vertical post-step](docs/legacy-vertical-poststep.md) — Opt-in historical vertical diffusion post-step for compatibility studies.

### Validation & Examples
- [Independent nonlinear finite-difference validation](validation/nonlinear_fd/README.md) — Standalone nonlinear reference and exact-commit tangent-linear verification results.
- [Independent Gaussian harmonic diagnostics for dry-model comparison](validation/legacy_alignment/README.md) — NumPy-only diagnostic suite for strictly dry daily anomaly archives on native Gaussian grids.
- [Historical LBM comparison: dry-only protocol](examples/legacy_comparison/README.md) — Dry heating-only comparison templates, provenance rules, and a [measured historical dry TINTGR snapshot](examples/legacy_comparison/measured-historical-dry-e0355b10.md).
- [Matsuno-Gill quickstart example](examples/matsuno_gill_quickstart.py) — Source-checkout example (not packaged in binary wheels) running a self-contained steady-state and transient experiment with `numpy` and `openlbm`, with optional `--write-forcing`, `--write-basic-state`, and `--write-response` NetCDF4 exports.
- [Reanalysis basic-state preparation](docs/reanalysis_experiments.md#prepare-your-own-inputs) — Wheel-compatible CLI (`openlbm prepare`) and Python workflow via `openlbm.prepare_basic_state` and `openlbm.reanalysis` helpers (`regrid_horizontal_to_gaussian`, `interpolate_pressure_to_sigma`, `interpolate_hybrid_to_sigma`) to convert pressure-level or hybrid-level ERA5/NCEP/CMIP NetCDF/xarray inputs (`u`, `v`, `T`, true surface pressure `ps`, and optional 2 m `T` / 10 m `u`/`v` anchors) onto native OpenLBM sigma and Gaussian grids; [examples/prepare_reanalysis_basic_state.py](examples/prepare_reanalysis_basic_state.py) provides a thin source-checkout wrapper around `openlbm prepare` (not packaged in binary wheels, supports `--demo`).
- [T42L20 reanalysis transient example](examples/reanalysis_transient.py) — Runnable transient integration script for user-supplied native-sigma reanalysis data.
- [Fu et al. (2024) heating reconstruction example](examples/reconstruct_fu_forcing.py) — Constrained heating candidate digitization script from user-supplied Fig. S8 EPS.

### Building, Migration, Verification & Benchmarks
- [Migrating to v1.0](docs/migration-v0.2.md) — Residual-norm defaults, CF metadata and forcing-variable rules, vertical-scheme defaults, and NetCDF4/xarray/GRIB2 compatibility.
- [Building from source](docs/building-from-source.md) — Linux/Windows source builds, CMake integration, Windows DLL ABI caveats, portable wheel flags, solver memory tables, and C ABI/C++ versioning policy.
- [Verifying release downloads](docs/release-verification.md) — Linux (bash) and Windows (PowerShell) SHA-256 checksum and SLSA build provenance verification scripts.
- [Historical benchmark report and projected dense baseline](docs/historical-benchmarks.md) — Superseded benchmark tables, dense baseline projections, OpenMP thread scaling, and I/O throughput measurements.

## Running Tests and Benchmarks

```bash
# Run full verification suite (spectral, physics, dense match, I/O, CLI, packaging)
python -m pytest tests/

# Run the full benchmark suite and keep the historical measurements intact
python benchmarks/benchmark_openlbm.py --json-out build/benchmark.json
```

The full benchmark requires physical steady convergence and finite transient integration results for every production and OpenMP scaling case before reporting speed comparisons. A failed integration is not a valid throughput measurement; a run that fails these validation checks does not replace an existing benchmark JSON report.

The benchmark explicitly selects `residual_norm="unscaled"` for comparability with the dense Euclidean residual. The steady solver reports two residuals when the uniform log-pressure mode is undamped. Use `info.converged` and `info.rel_residual` to check the physical equations. The `pinned_*` fields describe the auxiliary system with a constraint on the mean mode. The dense T7L5 reference uses the same constraint for factorization and restores the physical matrix for the residual check.

The synthetic 3D flow can leave a nonzero global-mean pressure tendency even after the constrained solve converges. The full driver now uses explicit `pi_damping=1e-6` s⁻¹ for **all pressure modes in the 3D cases only**, including time integration. This changes those benchmark equations. The model default remains zero. Each run records the damping and both steady residuals. To inspect the undamped case separately, run

```bash
python benchmarks/benchmark_openlbm.py --worker --case-name T21L20_3d_undamped \
  --basic-state 3d --truncation 21 --nlev 20 --pi-damping 0 --integrate-steps 0
```

For earlier recorded tables and projected dense-baseline comparisons, see [Historical benchmark report and projected dense baseline](docs/historical-benchmarks.md).

## License

This distribution is available under the [MIT License](LICENSE).
