# OpenLBM

**OpenLBM** is a modern, high-performance **Dry Linear Baroclinic Model (LBM)** built with a **C++20 + OpenMP** spectral dynamical core and a clean **Python** API supporting **NetCDF4**, **xarray**, and **GRIB2** (`ecCodes`) I/O.

OpenLBM applies its linear operator without assembling a dense matrix. It provides steady-state GMRES/BiCGSTAB solvers, transient semi-implicit/RK4 integration, a C ABI, and a Python command-line interface. The scientific model is a **dry linear baroclinic model**, not a nonlinear general circulation model or an operational forecasting system.

- **Matrix-free steady solves** with spectral preconditioning for resting, zonal, and zonally asymmetric basic states.
- **C++20 + OpenMP dynamical core** with a Python `DryLBM` API and `openlbm` CLI (`info`, `solve`, `integrate`, `convert`).
- **NetCDF4, xarray, and GRIB2 I/O** via `netCDF4`, `xarray`, and the official `eccodes` Python package.

## Installation

Portable `py3-none` binary wheels for Linux (`manylinux_2_28_x86_64`) and 64-bit Windows (`win_amd64`) are published on [GitHub Release `v0.2.0`](https://github.com/zsy1207/OpenLBM/releases/tag/v0.2.0) for Python 3.10+ with **no C++ compiler required**. Runtime dependencies (`numpy`, `netCDF4`, `xarray`, and `eccodes`) install automatically by default:

```bash
# Linux (x86_64) — install the v0.2.0 binary wheel directly
python3 -m pip install https://github.com/zsy1207/OpenLBM/releases/download/v0.2.0/openlbm-0.2.0-py3-none-manylinux_2_28_x86_64.whl

# Windows (64-bit) — install the v0.2.0 binary wheel directly
python -m pip install https://github.com/zsy1207/OpenLBM/releases/download/v0.2.0/openlbm-0.2.0-py3-none-win_amd64.whl

# Verify installation
openlbm info -T 7 -L 5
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

### Development-Source CLI Options (`main`)

When installed from a local development checkout (`python -m pip install -e '.[dev]'`), `openlbm solve` and `openlbm integrate` additionally accept `--vertical-scheme` (`simmons_burridge`, `legacy_midpoint`, `arakawa_suarez`), `--hdiff-momentum-mode historical_shifted`, `--hdiff-order`, `--hdiff-efold-sec` (`<= 0` disables), and `--pi-damping`, and print the active `vertical_scheme` and `hdiff_momentum_mode` in their completion summary (these flags are not yet in the published `v0.2.0` wheel). Steady-state preconditioner budgeting via `--precond-max-bytes` applies only to `openlbm solve`. `openlbm integrate` constructs a `transient_only=True` model when supported by the loaded native library (falling back to a standard model on older native libraries) and additionally supports multi-step trajectory output and restarts via `--output-interval`, `--initial-state`, `--time-index`, `--include-initial` / `--no-include-initial`, and `--time-origin` (NetCDF4 output only):

```bash
# Development source (main) only — override vertical physics, hyper-diffusion, preconditioner budget, or pi damping
openlbm solve --basic-state basic_state.nc --forcing forcing.nc --output response.nc \
  --vertical-scheme simmons_burridge --hdiff-momentum-mode shifted \
  --hdiff-order 2 --hdiff-efold-sec 86400 --precond-max-bytes 268435456 --pi-damping 1e-6

# Record a multi-step NetCDF4 trajectory (excluding t=0) with CF-1.8 time origin and explicit hyper-diffusion
openlbm integrate --basic-state basic_state.nc --forcing forcing.nc --output trajectory.nc \
  --dt 1800 --nsteps 16 --output-interval 4 --no-include-initial \
  --time-origin "2000-01-01 00:00:00" --hdiff-order 2 --hdiff-efold-sec 86400

# Restart a free-decay integration from a saved trajectory snapshot
openlbm integrate --basic-state basic_state.nc --initial-state trajectory.nc --time-index -1 \
  --output restart.nc --dt 1800 --nsteps 8
```

### Residual Norms, Migration & Stored Metadata

- **New Python & CLI default (`energy_scaled`)**: Changed from v0.1's unscaled Euclidean 2-norm, `DryLBM.solve_steady`, `DryLBM.solve_steady_spec`, and `openlbm solve` now default to `residual_norm="energy_scaled"` (`ResidualNorm.ENERGY_SCALED`). Convergence against `--tol`/`tol` is gated on the orientation-independent physical energy-scaled residual $\|D_L(L x + f)\|_2 / \|D_L f\|_2$ (balancing vorticity/divergence, temperature, and surface-pressure equations in dimensionless energy units, with $c_{\text{ref}} = \sqrt{R\,T_{\text{ref}}(\sigma_{\max})}$ evaluated at the lowest / largest-$\sigma$ model level). Both physical (`L(x) + f`) and gauge-pinned (`L_pinned(x) + f`) residuals are scaled consistently in the selected norm, while `converged` requires the physical residual to satisfy `tol`.
- **Migrating from v0.1 unscaled tolerances**: Callers whose existing scripts or tolerance checks expect the legacy raw Euclidean 2-norm $\|L x + f\|_2 / \|f\|_2 \le \text{tol}$ can opt in explicitly via `residual_norm="unscaled"` (or `ResidualNorm.UNSCALED`) in Python or `--residual-norm unscaled` on `openlbm solve`.
- **C ABI & older native-library compatibility**: The legacy v0.1 C entry points (`openlbm_solve_steady_{spec,grid}`) and PR #33 extended entry points (`openlbm_solve_steady_{spec,grid}_ex`) preserve the unscaled Euclidean 2-norm `tol` contract (`OPENLBM_NORM_UNSCALED`). C callers select the physically balanced norm via `openlbm_solve_steady_spec_with_norm` and `openlbm_solve_steady_grid_with_norm` with `OPENLBM_NORM_ENERGY_SCALED` (or `OPENLBM_NORM_UNSCALED`). In Python, `OpenLBMLib` feature-detects these symbols: against an older native library lacking `*_with_norm`, `residual_norm="unscaled"` continues to work (with `None` for unavailable diagnostics), whereas `residual_norm="energy_scaled"` (including the default) raises `NotImplementedError` rather than silently misreporting a norm.
- **Stored residual metadata**: Steady solves populate `SolveInfo` and NetCDF4/xarray global attributes with `residual_norm` (`"energy_scaled"` or `"unscaled"`), the active-norm `rel_residual`, `abs_residual`, `pinned_converged`, `pinned_rel_residual`, and `pinned_abs_residual`, plus `scaled_rel_residual`, `scaled_abs_residual`, `unscaled_rel_residual`, `unscaled_abs_residual`, and per-equation energy-scaled residuals (`{vor,div,T,pi}_{rel,abs}_residual`). Time integration (`integrate`, `integrate_spec`) reports the raw Euclidean 2-norm trailing tendency residual $\|L x + f\|_2$ (or $\|L x\|_2$ when unforced / `f_spec=None`).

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

### Variable Naming, CF Metadata & Forcing Migration

- **Basic-state variables** (`DryLBM.from_netcdf`, `from_grib`, `from_xarray`): canonical names `u`, `v`, `T`, `ps`, common CF-1.8/reanalysis aliases (e.g. `u_wind`, `eastward_wind`, `air_temperature`, `ta`, `surface_air_pressure`), or matching CF `standard_name` attributes. Grid-relative CF wind components (`x_wind`, `y_wind`) are rejected rather than mapped unconditionally to geographic `u`/`v`; rotate them to geographic `eastward_wind`/`northward_wind` and regrid onto a regular geographic lat/lon grid first. Unrecognized files raise `ValueError` unless `allow_empty=True`.
- **Forcing variables** (`DryLBM.read_forcing`, `openlbm solve`, `openlbm integrate`): canonical tendency names `forcing_vor` (`s-2`), `forcing_div` (`s-2`), `forcing_T` (`K s-1`), `forcing_ps` (`Pa s-1`), explicit tendency/heating aliases (e.g. `heating`, `diabatic_heating`, `heating_rate`, `vorticity_forcing`, `divergence_tendency`), or matching CF-1.8 tendency `standard_name` attributes (`tendency_of_*`). The global means of `forcing_vor` and `forcing_div` are removed, because no wind tendency has one; a noticeable mean triggers a `UserWarning`. In GRIB2 the forcing fields use local parameter numbers (192 and above), which are recognized only in files written by OpenLBM (originating centre 98); other centres use the same numbers for other quantities. A GRIB file with different messages for the same field and level (several dates, steps or members) is refused; select one first.
- **Ambiguous aliases (`q`, `Q`, `q1`)**: Because `q` commonly denotes specific humidity (`kg kg-1`) in reanalysis datasets and attributes are frequently stripped in processing, metadata-free `q`/`Q`/`q1` variables are **not** implicitly treated as `forcing_T`. They resolve to `forcing_T` only when accompanied by unambiguous CF temperature-tendency `standard_name` and/or SI tendency `units` (`K s-1`, `K/s`, etc.).
- **Migrating legacy bare forcing files (`T`, `vor`, `div`, `ps`)**: Earlier versions of `DryLBM.read_forcing()` fell back to bare `T`, `vor`, `div`, and `ps` variables. Bare state names without tendency metadata are now rejected to prevent accidental ingestion of atmospheric state files as forcings. Migrate legacy forcing files by renaming variables to `forcing_T`, `forcing_vor`, `forcing_div`, and `forcing_ps` (for example with `ncrename -v T,forcing_T forcing.nc` or `ds.rename({"T": "forcing_T"})`), or by attaching explicit CF-1.8 tendency `standard_name` and SI tendency `units` (`K s-1`, `s-2`, `Pa s-1`).
- **Units**: The model reads SI units only (`m s-1`, `K`, `Pa`, `s-2`, `K s-1`, `Pa s-1`); a variable without `units` is taken to be in these units. If a variable for one of the roles above has other units and no other variable fills the role, loading raises `ValueError`. With `allow_empty=True` the variable is ignored with a warning. `openlbm convert` rewrites common units (`degC`, `hPa`, `km h-1`, `K day-1`, ...) to SI, values included. It takes `degC` as an absolute temperature unless `units_metadata` or `cell_methods` mark a difference or spread. NetCDF output keeps the values and `units` of everything else; GRIB2 output is refused if a known parameter has units or a `standard_name` that do not fit it.
- **Vertical levels**: `write_netcdf`, `write_grib` and `openlbm convert` need the sigma levels of 3D fields and raise an error if they are missing. `openlbm convert` also refuses pressure, hybrid and other non-sigma levels; interpolate such data to sigma levels first. Variables unknown to the model, such as soil temperature, are left out with a warning if they are not on the sigma levels of the model fields. A 3D field on another dimension than the sigma coordinate of its file is refused as well. Loading 3D fields from a file without a sigma coordinate gives a warning and assumes the model order, surface first.

### Vertical Discretization, Legacy Files & GRIB2 Compatibility

- **Fresh-model default change**: Newly constructed `DryLBM(...)` models (and the versioned C API `openlbm_default_config_v2` / `openlbm_create_v2`) default to `VerticalScheme.SIMMONS_BURRIDGE` (Simmons & Burridge 1981 Eq. 3.11) using the exact CCSR/NIES L20 half-level interfaces when `nlev == 20`. Pass `vertical_scheme=VerticalScheme.LEGACY_MIDPOINT` to reproduce v0.1 arithmetic-midpoint results. The v0.1 C ABI (`OpenLBMConfig`, `openlbm_default_config`, `openlbm_create`) remains binary- and behavior-compatible with v0.1 legacy midpoint.
- **Optional AS vertical physics**: `vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ` selects Exner-coordinate hydrostatic and thermodynamic differences with a historical centered top internal temperature face. Supply the actual full/half sigma arrays for historical comparisons. This is an opt-in dry linear physical scheme, not a replacement for the default or a complete reproduction of historical time stepping, diffusion, moisture or nonlinear terms. See [the equations](docs/equations.md).
- **NetCDF4 & xarray round-trips**: `model.to_netcdf()` and `model.to_xarray()` persist `sigma_half`, `vertical_scheme`, `hdiff_momentum_mode`, `damping_preset`, `hdiff_order`, `hdiff_efold_sec`, `pi_damping`, 1D damping profiles (`rayleigh_vor`, `rayleigh_div`, `newtonian_T`), and custom `physical_constants` (`physical_constants_*` attributes for `radius`, `omega`, `gravity`, `r_gas`, `cp`, `p_ref`), so `DryLBM.from_netcdf()` and `DryLBM.from_xarray()` restore those persisted settings automatically (explicit keyword arguments override persisted attributes; runtime options such as `transient_only`, `num_threads`, and TINTGR history are not persisted). Legacy v0.1 NetCDF files (or datasets without a `vertical_scheme` attribute) default to `VerticalScheme.LEGACY_MIDPOINT` on reload so existing files are not silently reinterpreted; pass `vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE` explicitly to migrate them.
- **GRIB2 export & explicit import**: GRIB2 stores full-level `sigma` values only (not `vertical_scheme`, `sigma_half`, `hdiff_momentum_mode`, damping/hyper-diffusion settings, or custom `physical_constants`). `model.to_grib()` emits a `UserWarning` when exporting models with non-legacy/non-default configuration or custom `physical_constants`, and `DryLBM.from_grib()` defaults to `VerticalScheme.LEGACY_MIDPOINT` with arithmetic-midpoint interfaces, `HdiffMomentumMode.LEGACY`, and default damping and Earth constants. Pass those options explicitly to `DryLBM.from_grib()`, or use NetCDF4 / xarray to retain supported vertical-grid, damping/hyper-diffusion, and custom `physical_constants` metadata across round-trips.
- **C ABI & migration decision**:
  - **v0.1 (`OpenLBMConfig`, `openlbm_default_config`, `openlbm_create`)** is frozen at its 128-byte LP64 layout and v0.1 semantics (legacy midpoint vertical discretization, linear grids allowed) so existing C/C++ consumers compiled against v0.1 headers continue to work without recompilation or silent physics changes.
  - **v2 (`OpenLBMConfigV2`, `openlbm_default_config_v2`, `openlbm_create_v2`, `OPENLBM_CONFIG_V2_ABI_VERSION == 2`)** uses a single unified, prefix-sized, append-only layout coordinated across vertical discretization (`sigma_half`, `vertical_scheme`), the reserved deprecated no-op slot `allow_aliased_grid` (accepts `0` or `1` with no runtime effect; linear grid bounds remain active and callers can check quadratic dealiasing via `openlbm_is_grid_quadratic()`), and momentum hyper-diffusion (`hdiff_momentum_mode`). Callers pass `sizeof(*cfg)` to `openlbm_default_config_v2`; omitted trailing fields take their V2 defaults, and future fields may only be appended at the end with `0` as default (unknown non-zero trailing bytes are rejected). New C/C++ callers should migrate to `openlbm_default_config_v2` / `openlbm_create_v2`.
  - **Python loader feature detection**: `OpenLBMLib` feature-detects `openlbm_default_config_v2`, `openlbm_create_v2`, and `openlbm_get_vertical_grid` at load time (`has_config_v2`, `has_vertical_grid`). Against an older v0.1 shared library, `DryLBM(..., vertical_scheme=VerticalScheme.LEGACY_MIDPOINT)` falls back cleanly to `openlbm_create`, while V2-only requests (SB, AS, or custom `sigma_half`) raise an explicit `RuntimeError`.
  - See [Building from source — C ABI, C++ API & Versioning Policy](docs/building-from-source.md#c-abi-c-api--versioning-policy) for the full C++ header rebuild and versioning policy.
- **Optional historical horizontal momentum diffusion**: `hdiff_momentum_mode="historical_shifted"` retains the scalar truncation normalization while subtracting the solid-body rotation eigenvalue from the momentum numerator. The modern `"shifted"` default and v0.1 `"legacy"` mode are unchanged. NetCDF4/xarray preserve the selector; GRIB2 requires explicit import settings. See [the equations](docs/equations.md).

## Documentation Index

### Scientific Formulation & Experiments
- [Dry primitive equations and linearization](docs/equations.md) — Model equations, vertical discretization, and physical sign and unit conventions.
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
- [Reanalysis basic-state preparation example](examples/prepare_reanalysis_basic_state.py) — Converts pressure-level ERA5/NCEP NetCDF inputs (`u`, `v`, `T`, true surface pressure `ps`, and optional 2 m `T` / 10 m `u`/`v` anchors) onto native OpenLBM sigma and Gaussian grids using only `numpy`, `xarray`, and `openlbm` (supports `--demo`).
- [T42L20 reanalysis transient example](examples/reanalysis_transient.py) — Runnable transient integration script for user-supplied native-sigma reanalysis data.
- [Fu et al. (2024) heating reconstruction example](examples/reconstruct_fu_forcing.py) — Constrained heating candidate digitization script from user-supplied Fig. S8 EPS.

### Building, Verification & Benchmarks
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
