# OpenLBM

**OpenLBM** is a modern, high-performance **Dry Linear Baroclinic Model (LBM)** built with a **C++20 + OpenMP** spectral dynamical core and a clean **Python** API supporting **NetCDF4**, **xarray**, and **GRIB2** (`ecCodes`) I/O.

OpenLBM applies its linear operator without assembling a dense matrix. It provides steady-state GMRES/BiCGSTAB solvers, transient semi-implicit/RK4 integration, a C ABI and a Python command-line interface. The scientific model is a **dry linear baroclinic model**, not a nonlinear general circulation model or an operational forecasting system.

For the model equations, vertical discretization, physical sign and unit conventions, see [Dry primitive equations and linearization](docs/equations.md). The [independent nonlinear finite-difference validation](validation/nonlinear_fd/README.md) documents the standalone reference and exact-commit test results.

See also [reanalysis-driven transient experiments and reconstruction limits](docs/reanalysis_experiments.md), including October 2010 stability diagnostics, Fu et al. (2024) figure-derived heating candidates, and user-supplied-data examples.

## Features

- Matrix-free steady solves with spectral preconditioning for resting, zonal and zonally asymmetric basic states.
- A C++20 spectral dynamical core with OpenMP parallelism.
- A Python `DryLBM` API and `openlbm` CLI (`info`, `solve`, `integrate`, `convert`).
- NetCDF4 input/output, xarray conversion, and GRIB2 via the official `eccodes` Python package.
- Synthetic forcing/response, spectral transform, dense-reference and I/O regression tests.

## Build and install from source

OpenLBM builds on **Linux** (GCC or Clang with C++20 and OpenMP) and **Windows** (MSVC with C++20 and OpenMP) using **CMake** and `scikit-build-core` with Python 3.10+. Running `pip install` automatically compiles the C++20 shared library (`libopenlbm.so` on Linux, `openlbm.dll` on Windows) and bundles it inside the `openlbm` package. The source release contains no precompiled library. NetCDF4, xarray and ecCodes/GRIB2 Python dependencies are installed by default; the full test suite needs its additional test dependencies.

### Linux (GCC or Clang)

On Debian/Ubuntu, install the C++20 compiler, CMake, Python, and optional system ecCodes runtime/tools (for GRIB2 I/O):

```bash
sudo apt-get update
sudo apt-get install -y g++ cmake python3 python3-venv libeccodes-dev libeccodes-tools
```

From the repository root, create a virtual environment and install OpenLBM directly with `pip`:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
openlbm info -T 7 -L 5
```

For editable development with test, xarray, and GRIB2 (`eccodes`) extras:

```bash
python -m pip install -e '.[dev,xarray,grib]'
```

You can also invoke CMake directly (`cmake -S . -B build && cmake --build build --parallel`) or use the thin Linux `Makefile` wrapper (`make`, `make clean`, `make test`).

### Windows (MSVC)

Install **Visual Studio 2022** (or **Build Tools for Visual Studio** with the *Desktop development with C++* workload), **CMake**, and **Python 3.10+**, then run from a developer shell or PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install .
openlbm info -T 7 -L 5
```

For editable development on Windows (including the official `eccodes` extra for GRIB2 I/O):

```powershell
python -m pip install -e ".[dev,xarray,grib]"
```

### C++ library & CMake integration

Standalone CMake builds (outside Python wheel `SKBUILD` builds) produce both the shared library (`openlbm`) and static library (`openlbm_static`), run native C++ unit and API tests via CTest, and install public headers (`openlbm/*.hpp`) alongside CMake package config files (`openlbm::openlbm` and `openlbm::openlbm_static`):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release --prefix /path/to/install
```

Downstream CMake projects can consume the installed package with `find_package(openlbm CONFIG REQUIRED)` and link either `openlbm::openlbm` or `openlbm::openlbm_static`.

> **Windows ABI note:** C++ consumers linking `openlbm.dll` (`openlbm::openlbm`) on Windows must use a matching MSVC toolset and `/MD` dynamic C++ runtime because public C++ functions such as `Grid::create` and `default_sigma_levels` pass or return `std::vector` objects across the DLL boundary. Link `openlbm::openlbm_static` (which defines `OPENLBM_STATIC`) or use the C ABI (`openlbm/c_api.hpp`) when ABI stability across compiler/runtime boundaries is required.
> **Windows Python-wheel ABI:** The MSVC-built Python wheel (including a local wheel built from the sdist) exports only the opaque C ABI in `c_api.hpp` and links its C/C++ runtime privately. Do not use the bundled wheel DLL as a C++ development library. Build/install the standalone shared or static CMake library for the full C++ API. The Python and C API signatures remain unchanged. Static runtime security fixes require a rebuilt wheel, not just a system Redistributable update.

### Portable wheels and native CPU tuning

Wheel builds are portable by default (no `-march=native` / `-mcpu=native` flags):

```bash
python -m pip install build
python -m build --wheel
```

To opt into native host CPU tuning on Linux (GCC/Clang), pass `OPENLBM_NATIVE_ARCH=ON`:

```bash
python -m pip install . -Ccmake.define.OPENLBM_NATIVE_ARCH=ON
# or with the standalone CMake build / Makefile wrapper:
cmake -S . -B build -DOPENLBM_NATIVE_ARCH=ON && cmake --build build --parallel
```

Set `OPENLBM_LIB=/path/to/libopenlbm.so` (or `openlbm.dll` on Windows) at runtime to override library discovery with an explicitly built shared library.

### Solver memory

For a non-resting basic state the steady-state preconditioner stores dense single-precision tables whose size grows with `(L + 1)^2 T^3`: about 0.1 GiB at `T42L20`, 0.3 GiB at `T63L20` and 0.8 GiB at `T85L20`. `DryLBM(..., precond_max_bytes=...)` limits them (default 1 GiB). Up to `T85L20` they fit by default; at higher resolution a non-resting state can need about 1.5 GiB in total, and up to another 1 GiB while a new state replaces an old one. When they do not fit, only the lower total wavenumbers are treated exactly, which saves memory at the price of more GMRES iterations and can prevent convergence within the iteration limit. Always check the reported convergence flag and true residual. Lower the limit if memory is short, or raise it above `T85L20` if you have more. For a zonal jet of 25 m/s (the default of `make_zonal_basic_state` in `benchmarks/synthetic_atmosphere.py`) with the default `residual_norm`, `tol=1e-9` and `restart=60`:

| Case | Iterations at 256 MiB | Iterations at 1 GiB |
| :--- | ---: | ---: |
| `T63L20` | 182 | 19 |
| `T85L20` | not converged after 600 | 20 |

`OPENLBM_SCHUR_CUTOFF=<n>`, set before `set_basic_state()`, restricts the dense tables further to total wavenumbers up to `n`. The GMRES basis takes 12 bytes per state entry and iteration, up to 640 MiB, and is released after the solve.

For **time integration only**, development builds (not the released v0.2.0 wheels) also support `DryLBM(..., transient_only=True)`. This opt-in mode omits both the steady Thomas and zonal-mean preconditioner tables at construction and basic-state rebinding; the dry physical operator, spectral transforms, RK4 and semi-implicit integration are unchanged. It is not a hard total-memory cap. The mode explicitly rejects both steady solvers, including zero forcing; create a separate ordinary `DryLBM` for steady calculations. `precond_max_bytes` does not silently enable the steady tables on a transient-only handle. The option requires the corresponding newer native library. It is a runtime construction policy, not a persisted physical-state attribute: pass `transient_only=True` explicitly to `DryLBM.from_netcdf()`, `DryLBM.from_xarray()` or `DryLBM.from_grib()` when loading data for a transient-only experiment.

```python
import numpy as np
from openlbm import DryLBM

with DryLBM(truncation=42, nlev=20, transient_only=True) as model:
    # A simple nonzero dry temperature tendency [K/s] on the resting state.
    heating = np.broadcast_to(
        np.sin(np.pi * model.sigma)[:, None, None] / 86400.0,
        (model.nlev, model.nlat, model.nlon),
    )
    forcing = model.state_grid_to_spec(T=heating)
    x_spec, info = model.integrate_spec(f_spec=forcing, dt=1200.0, nsteps=72)
```

This mode is useful for long transient-only experiments and leaves the existing steady-capable default unchanged. A smaller preconditioner budget is not a substitute for this mode when steady convergence is important.

### Verifying release downloads

Tagged GitHub Releases generated by [`.github/workflows/release.yml`](.github/workflows/release.yml) publish portable `py3-none` binary wheels for Linux (`openlbm-<version>-py3-none-manylinux_2_28_x86_64.whl`) and 64-bit Windows (`openlbm-<version>-py3-none-win_amd64.whl`), clean source archives (`openlbm-<version>.tar.gz` and `openlbm-<version>-src.tar.gz`), a unified `SHA256SUMS.txt` checksum manifest, and SLSA build provenance attestations for every tarball, wheel, and `SHA256SUMS.txt`. Binary wheels work on Python 3.10+ with no C++ compiler required. Earlier releases created before this workflow was enabled (including `v0.1.0`) do not include these binary wheel, checksum, or provenance assets.

#### Linux (bash)

Verify both file integrity and SLSA provenance before installing the binary wheel or building from a source archive:

```bash
# Set the target release tag and version (for workflow-generated releases, e.g. v0.2.0 / 0.2.0)
TAG="vX.Y.Z"
VERSION="${TAG#v}"
WHEEL="openlbm-${VERSION}-py3-none-manylinux_2_28_x86_64.whl"

# Download all release assets (including the GNU runtime corresponding source)
gh release download "${TAG}" --repo zsy1207/OpenLBM

# Verify SHA-256 checksums for all downloaded release files
sha256sum -c SHA256SUMS.txt
sha256sum -c GNU-RUNTIME-SHA256SUMS.txt

# Verify SLSA build provenance attestations with GitHub CLI
gh attestation verify "${WHEEL}" --repo zsy1207/OpenLBM
gh attestation verify "openlbm-${VERSION}.tar.gz" --repo zsy1207/OpenLBM
gh attestation verify "openlbm-${VERSION}-src.tar.gz" --repo zsy1207/OpenLBM
gh attestation verify SHA256SUMS.txt --repo zsy1207/OpenLBM
gh attestation verify GNU-RUNTIME-SHA256SUMS.txt --repo zsy1207/OpenLBM

# Install the verified binary wheel directly (no C++ compiler required)
python3 -m pip install "${WHEEL}"
openlbm info -T 7 -L 5
```

The GNU runtime corresponding-source RPM is the separately verified upstream AlmaLinux source package for the Linux wheel's bundled runtime. Its checksum manifest, signature log, and source provenance accompany the GitHub Release, not the PyPI distributions. The manifest is attested by this workflow; the upstream RPM itself is not built by OpenLBM.

PyPI Trusted Publishing is a separate tag-push-only job after successful GitHub Release creation, gated by the protected `pypi` environment. The stage-job summary identifies the exact three PyPI distributions and their digests. A manually dispatched release workflow only builds and stages assets. Publishing never includes the Git source archive or GNU source RPM.

If you downloaded only a subset of files alongside `SHA256SUMS.txt`, pass `--ignore-missing` to `sha256sum`:

```bash
sha256sum --ignore-missing -c SHA256SUMS.txt
```

#### Windows (PowerShell)

Download the Windows binary wheel and `SHA256SUMS.txt`, verify the SHA-256 checksum and SLSA build provenance, and install with no MSVC installation required:

```powershell
# Set the target release tag and version (for workflow-generated releases, e.g. v0.2.0 / 0.2.0)
$Tag = "vX.Y.Z"
$Version = $Tag.TrimStart("v")
$Wheel = "openlbm-$Version-py3-none-win_amd64.whl"

# Download the Windows wheel and checksum manifest
gh release download $Tag --repo zsy1207/OpenLBM --pattern $Wheel --pattern SHA256SUMS.txt

# Verify the SHA-256 checksum against SHA256SUMS.txt
$Match = Select-String -Path SHA256SUMS.txt -Pattern "\s+$([regex]::Escape($Wheel))$"
if (-not $Match) { throw "No checksum entry found for $Wheel in SHA256SUMS.txt" }
$Expected = ($Match.Line -split "\s+")[0].ToLowerInvariant()
$Actual = (Get-FileHash -Algorithm SHA256 -Path $Wheel).Hash.ToLowerInvariant()
if ($Actual -ne $Expected) { throw "Checksum mismatch for $Wheel (expected $Expected, got $Actual)" }

# Verify SLSA build provenance attestations with GitHub CLI
gh attestation verify $Wheel --repo zsy1207/OpenLBM
gh attestation verify SHA256SUMS.txt --repo zsy1207/OpenLBM

# Install the verified binary wheel directly (no MSVC compiler required)
python -m pip install $Wheel
openlbm info -T 7 -L 5
```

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

- **Basic-state variables** (`DryLBM.from_netcdf`, `from_grib`, `from_xarray`): canonical names `u`, `v`, `T`, `ps`, common CF-1.8/reanalysis aliases (e.g. `u_wind`, `eastward_wind`, `air_temperature`, `ta`, `surface_air_pressure`), or matching CF `standard_name` attributes. Grid-relative CF wind components (`x_wind`, `y_wind`) are rejected rather than mapped unconditionally to geographic `u`/`v`; rotate them to geographic `eastward_wind`/`northward_wind` and regrid onto a regular geographic lat/lon grid first. Unrecognized files raise `ValueError` unless `allow_empty=True`.
- **Forcing variables** (`DryLBM.read_forcing`, `openlbm solve`, `openlbm integrate`): canonical tendency names `forcing_vor` (`s-2`), `forcing_div` (`s-2`), `forcing_T` (`K s-1`), `forcing_ps` (`Pa s-1`), explicit tendency/heating aliases (e.g. `heating`, `diabatic_heating`, `heating_rate`, `vorticity_forcing`, `divergence_tendency`), or matching CF-1.8 tendency `standard_name` attributes (`tendency_of_*`). The global means of `forcing_vor` and `forcing_div` are removed, because no wind tendency has one; a noticeable mean triggers a `UserWarning`. In GRIB2 the forcing fields use local parameter numbers (192 and above), which are recognized only in files written by OpenLBM (originating centre 98); other centres use the same numbers for other quantities. A GRIB file with different messages for the same field and level (several dates, steps or members) is refused; select one first.
- **Ambiguous aliases (`q`, `Q`, `q1`)**: Because `q` commonly denotes specific humidity (`kg kg-1`) in reanalysis datasets and attributes are frequently stripped in processing, metadata-free `q`/`Q`/`q1` variables are **not** implicitly treated as `forcing_T`. They resolve to `forcing_T` only when accompanied by unambiguous CF temperature-tendency `standard_name` and/or SI tendency `units` (`K s-1`, `K/s`, etc.).
- **Migrating legacy bare forcing files (`T`, `vor`, `div`, `ps`)**: Earlier versions of `DryLBM.read_forcing()` fell back to bare `T`, `vor`, `div`, and `ps` variables. Bare state names without tendency metadata are now rejected to prevent accidental ingestion of atmospheric state files as forcings. Migrate legacy forcing files by renaming variables to `forcing_T`, `forcing_vor`, `forcing_div`, and `forcing_ps` (for example with `ncrename -v T,forcing_T forcing.nc` or `ds.rename({"T": "forcing_T"})`), or by attaching explicit CF-1.8 tendency `standard_name` and SI tendency `units` (`K s-1`, `s-2`, `Pa s-1`).

- **Units**: The model reads SI units only (`m s-1`, `K`, `Pa`, `s-2`, `K s-1`, `Pa s-1`); a variable without `units` is taken to be in these units. If a variable for one of the roles above has other units and no other variable fills the role, loading raises `ValueError`. With `allow_empty=True` the variable is ignored with a warning. `openlbm convert` rewrites common units (`degC`, `hPa`, `km h-1`, `K day-1`, ...) to SI, values included. It takes `degC` as an absolute temperature unless `units_metadata` or `cell_methods` mark a difference or spread. NetCDF output keeps the values and `units` of everything else; GRIB2 output is refused if a known parameter has units or a `standard_name` that do not fit it.
- **Vertical levels**: `write_netcdf`, `write_grib` and `openlbm convert` need the sigma levels of 3D fields and raise an error if they are missing. `openlbm convert` also refuses pressure, hybrid and other non-sigma levels; interpolate such data to sigma levels first. Variables unknown to the model, such as soil temperature, are left out with a warning if they are not on the sigma levels of the model fields. A 3D field on another dimension than the sigma coordinate of its file is refused as well. Loading 3D fields from a file without a sigma coordinate gives a warning and assumes the model order, surface first.

### Vertical Discretization, Legacy Files & GRIB2 Compatibility

- **Fresh-model default change**: Newly constructed `DryLBM(...)` models (and the versioned C API `openlbm_default_config_v2` / `openlbm_create_v2`) default to `VerticalScheme.SIMMONS_BURRIDGE` (Simmons & Burridge 1981 Eq. 3.11) using the exact CCSR/NIES L20 half-level interfaces when `nlev == 20`. Pass `vertical_scheme=VerticalScheme.LEGACY_MIDPOINT` to reproduce v0.1 arithmetic-midpoint results. The v0.1 C ABI (`OpenLBMConfig`, `openlbm_default_config`, `openlbm_create`) remains binary- and behavior-compatible with v0.1 legacy midpoint.
- **Optional AS vertical physics**: `vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ` selects Exner-coordinate hydrostatic and thermodynamic differences with a historical centered top internal temperature face. Supply the actual full/half sigma arrays for historical comparisons. This is an opt-in dry linear physical scheme, not a replacement for the default or a complete reproduction of historical time stepping, diffusion, moisture or nonlinear terms. See [the equations](docs/equations.md).
- **NetCDF4 & xarray round-trips**: `model.to_netcdf()` and `model.to_xarray()` persist both `sigma_half` and `vertical_scheme`, so `DryLBM.from_netcdf()` and `DryLBM.from_xarray()` restore the exact vertical discretization automatically. Legacy v0.1 NetCDF files (or datasets without a `vertical_scheme` attribute) default to `VerticalScheme.LEGACY_MIDPOINT` on reload so existing files are not silently reinterpreted; pass `vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE` explicitly to migrate them.
- **GRIB2 export & explicit import**: GRIB2 stores full-level `sigma` values only (not `vertical_scheme` or `sigma_half`). `model.to_grib()` emits a `UserWarning` when exporting models with a non-legacy vertical scheme or non-midpoint `sigma_half` interfaces, and `DryLBM.from_grib()` defaults to `VerticalScheme.LEGACY_MIDPOINT` with arithmetic-midpoint interfaces. Pass `vertical_scheme=...` (and `sigma_half=...` for custom interfaces) explicitly to `DryLBM.from_grib()`, or use NetCDF4 / xarray for lossless vertical-grid round-trips.
- **C ABI & migration decision**:
  - **v0.1 (`OpenLBMConfig`, `openlbm_default_config`, `openlbm_create`)** is frozen at its 128-byte LP64 layout and v0.1 semantics (legacy midpoint vertical discretization, linear grids allowed) so existing C/C++ consumers compiled against v0.1 headers continue to work without recompilation or silent physics changes.
  - **v2 (`OpenLBMConfigV2`, `openlbm_default_config_v2`, `openlbm_create_v2`, `OPENLBM_CONFIG_V2_ABI_VERSION == 2`)** uses a single unified, prefix-sized, append-only layout coordinated across vertical discretization (`sigma_half`, `vertical_scheme`) and grid validation (`allow_aliased_grid`). Callers pass `sizeof(*cfg)` to `openlbm_default_config_v2`; omitted trailing fields take their V2 defaults, and future fields may only be appended at the end with `0` as default (unknown non-zero trailing bytes are rejected). New C/C++ callers should migrate to `openlbm_default_config_v2` / `openlbm_create_v2`.
  - **Python loader feature detection**: `OpenLBMLib` feature-detects `openlbm_default_config_v2`, `openlbm_create_v2`, and `openlbm_get_vertical_grid` at load time (`has_config_v2`, `has_vertical_grid`). Against an older v0.1 shared library, `DryLBM(..., vertical_scheme=VerticalScheme.LEGACY_MIDPOINT)` falls back cleanly to `openlbm_create`, while V2-only requests (SB, AS, or custom `sigma_half`) raise an explicit `RuntimeError`.

- **Optional historical horizontal momentum diffusion**: `hdiff_momentum_mode="historical_shifted"` retains the scalar truncation normalization while subtracting the solid-body rotation eigenvalue from the momentum numerator. The modern `"shifted"` default and v0.1 `"legacy"` mode are unchanged. NetCDF4/xarray preserve the selector; GRIB2 requires explicit import settings. See [the equations](docs/equations.md).

## Command-Line Interface

```bash
# Show model grid, spectral modes, DOF count, and native memory footprint
openlbm info -T 42 -L 20

# Solve steady linear response from NetCDF4 or GRIB2 forcing (and optional --basic-state)
openlbm solve -T 21 -L 20 --forcing forcing.nc --output response.nc --tol 1e-9 --restart 60

# Opt into legacy v0.1 raw Euclidean 2-norm convergence gating when migrating existing tolerances
openlbm solve -T 21 -L 20 --forcing forcing.nc --output response.nc --tol 1e-9 --residual-norm unscaled

# Integrate transiently in time
openlbm integrate -T 21 -L 20 --forcing forcing.nc --output transient.nc --dt 1800 --nsteps 480

# Convert between NetCDF4 and GRIB2
openlbm convert response.nc response.grib2
```

If integration produces a non-finite state, residual, or output field, `openlbm integrate` exits with status 2 before writing the output. Any existing output file is preserved. Try reducing `--dt`.

### Residual Norms, Migration & Stored Metadata

- **New Python & CLI default (`energy_scaled`)**: Changed from v0.1's unscaled Euclidean 2-norm, `DryLBM.solve_steady`, `DryLBM.solve_steady_spec`, and `openlbm solve` now default to `residual_norm="energy_scaled"` (`ResidualNorm.ENERGY_SCALED`). Convergence against `--tol`/`tol` is gated on the orientation-independent physical energy-scaled residual $\|D_L(L x + f)\|_2 / \|D_L f\|_2$ (balancing vorticity/divergence, temperature, and surface-pressure equations in dimensionless energy units, with $c_{\text{ref}} = \sqrt{R\,T_{\text{ref}}(\sigma_{\max})}$ evaluated at the lowest / largest-$\sigma$ model level). Both physical (`L(x) + f`) and gauge-pinned (`L_pinned(x) + f`) residuals are scaled consistently in the selected norm, while `converged` requires the physical residual to satisfy `tol`.
- **Migrating from v0.1 unscaled tolerances**: Callers whose existing scripts or tolerance checks expect the legacy raw Euclidean 2-norm $\|L x + f\|_2 / \|f\|_2 \le \text{tol}$ can opt in explicitly via `residual_norm="unscaled"` (or `ResidualNorm.UNSCALED`) in Python or `--residual-norm unscaled` on `openlbm solve`.
- **C ABI & older native-library compatibility**: The legacy v0.1 C entry points (`openlbm_solve_steady_{spec,grid}`) and PR #33 extended entry points (`openlbm_solve_steady_{spec,grid}_ex`) preserve the unscaled Euclidean 2-norm `tol` contract (`OPENLBM_NORM_UNSCALED`). C callers select the physically balanced norm via `openlbm_solve_steady_spec_with_norm` and `openlbm_solve_steady_grid_with_norm` with `OPENLBM_NORM_ENERGY_SCALED` (or `OPENLBM_NORM_UNSCALED`). In Python, `OpenLBMLib` feature-detects these symbols: against an older native library lacking `*_with_norm`, `residual_norm="unscaled"` continues to work (with `None` for unavailable diagnostics), whereas `residual_norm="energy_scaled"` (including the default) raises `NotImplementedError` rather than silently misreporting a norm.
- **Stored residual metadata**: Steady solves populate `SolveInfo` and NetCDF4/xarray global attributes with `residual_norm` (`"energy_scaled"` or `"unscaled"`), the active-norm `rel_residual`, `abs_residual`, `pinned_converged`, `pinned_rel_residual`, and `pinned_abs_residual`, plus `scaled_rel_residual`, `scaled_abs_residual`, `unscaled_rel_residual`, `unscaled_abs_residual`, and per-equation energy-scaled residuals (`{vor,div,T,pi}_{rel,abs}_residual`). Time integration (`integrate`, `integrate_spec`) reports the raw Euclidean 2-norm trailing tendency residual $\|L x + f\|_2$ (or $\|L x\|_2$ when unforced / `f_spec=None`).

## C ABI, C++ API & Versioning Policy

- **Supported binary-compatible interfaces**: The Python `openlbm` API, the `openlbm` CLI, and the C ABI in [`cpp/include/openlbm/c_api.hpp`](cpp/include/openlbm/c_api.hpp) (which exposes only opaque `OpenLBMHandle*` pointers and plain C structs) are the supported binary-compatible interfaces.
- **Direct C++ headers (`cpp/include/openlbm/*.hpp` other than `c_api.hpp`)**: Public C++ struct layouts (such as `openlbm::Grid`, `openlbm::BasicState`, `openlbm::Config`, `openlbm::State`, and `openlbm::LinearOperator`) do **not** guarantee cross-release C++ ABI stability during `0.x` development, and `libopenlbm` is not SONAME/SOVERSION-versioned for C++ struct layouts.
- **Consumer rebuild & versioning policy**:
  - Downstream C++ consumers that include `openlbm/*.hpp` headers directly **must recompile** against the matching release's headers whenever upgrading `libopenlbm` (do not drop-in replace `libopenlbm.so` or `openlbm.dll` beneath a binary compiled against earlier headers).
  - Under pre-1.0 Semantic Versioning (`0.MINOR.PATCH`), breaking C++ source or ABI changes require at least a **minor version bump** (e.g., `0.1.x` → `0.2.0`) when released. Downstream C++ consumers should pin to matching `0.MINOR.*` headers and rebuild on minor/major upgrades, or link against the opaque C ABI in `c_api.hpp` for binary stability.
- **C++ breaking changes since `0.1.0`**:
  - Removed six unread public `std::vector` members from `openlbm::Grid` (`inv_cos2`, `bot_to_top`, `user_to_tb`, `mode_m`, `mode_n`) and `openlbm::BasicState` (`dT0_dsig`). Because this removes public members and alters struct sizes and field offsets, it is both a **C++ source break** and a **C++ ABI break** requiring downstream C++ consumers to recompile against the updated headers. The C ABI (`c_api.hpp`) and Python API are unaffected.
  - Migration equivalents for any downstream C++ code that referenced these fields:
    - `grid.inv_cos2[j]` → `1.0 / (1.0 - grid.mu[j] * grid.mu[j])` (or `1.0 / (grid.coslat[j] * grid.coslat[j])`)
    - `grid.bot_to_top[p]` → `grid.top_to_bot[grid.nlev - 1 - p]`
    - `grid.user_to_tb[k]` → `grid.sigma_descending ? (grid.nlev - 1 - k) : k`
    - `grid.mode_m` / `grid.mode_n` → iterate `m = 0..grid.T`, `n = m..grid.T` with index `grid.complex_idx(m, n)` (or `grid.m_complex_offset[m] + (n - m)`)
    - `basic_state.dT0_dsig` → previously always zero-initialized and never populated or read.

## Running Tests & Benchmarks

```bash
# Run full verification suite (spectral, physics, dense match, I/O, CLI, packaging)
python -m pytest tests/

# Run the full benchmark suite and keep the historical measurements intact
python3 benchmarks/benchmark_openlbm.py --json-out build/benchmark.json
```

The full benchmark requires physical steady convergence and finite transient integration results for every production and OpenMP scaling case before reporting speed comparisons. A failed integration is not a valid throughput measurement; a run that fails these validation checks does not replace an existing benchmark JSON report.

The benchmark explicitly selects `residual_norm="unscaled"` for comparability with the dense Euclidean residual. The steady solver reports two residuals when the uniform log-pressure mode is undamped. Use `info.converged` and `info.rel_residual` to check the physical equations. The `pinned_*` fields describe the auxiliary system with a constraint on the mean mode. The dense T7L5 reference uses the same constraint for factorization and restores the physical matrix for the residual check.

The synthetic 3D flow can leave a nonzero global-mean pressure tendency even after the constrained solve converges. The full driver now uses explicit `pi_damping=1e-6` s⁻¹ for **all pressure modes in the 3D cases only**, including time integration. This changes those benchmark equations. The model default remains zero. Each run records the damping and both steady residuals. To inspect the undamped case separately, run

```bash
python3 benchmarks/benchmark_openlbm.py --worker --case-name T21L20_3d_undamped \
  --basic-state 3d --truncation 21 --nlev 20 --pi-damping 0 --integrate-steps 0
```

---

## Historical benchmark report and projected dense baseline

The tables below predate separate physical and pinned diagnostics. The historical 3D residuals cannot establish physical convergence of the undamped system or serve as a like-for-like comparison with the current damped cases.

The repository includes a recorded [benchmark dataset](benchmarks/results.json) and its [driver](benchmarks/benchmark_openlbm.py). OpenLBM timings, process RSS, the small dense comparison and the calibration runs are measurements from one host. **The T21/T42 legacy dense memory and runtime comparisons are estimates, not timings of the legacy executable.** Results depend on the workload, solver tolerance, CPU, compiler, BLAS and thread counts.

The separately distributed Fortran `ln_solver2.2` implementation, inputs and binaries are not included or required for these examples. Here its dimensions are used only for an analytical dense-storage/FLOP-count comparison. The T7L5 direct check assembles the **OpenLBM** operator and tests its solution against a dense solve; it is not a numerical equivalence test against the legacy model.

### Hardware & Methodology

- **Host**: 4-core ARM Neoverse-N1 (`aarch64`), 23.41 GiB RAM, Python 3.12.3, NumPy 1.26.4, GCC C++20 + OpenMP.
- **Historical convergence gate**: The recorded runs required `converged == True` and the then-reported relative residual $\|L x + f\|_2 / \|f\|_2 < 10^{-8}$ (`tol=1e-9`, `restart=60`).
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

The table above and `results.json` were recorded with an earlier solver version. The current solver was measured separately against the version before the flexible GMRES and the full Schur preconditioner, on a 4-core x86-64 host (Intel Xeon 2.1 GHz, GCC 13, portable build, 4 threads, `tol=1e-9`, `restart=60`, default energy-scaled residual norm). The `zonal_jet` rows use a jet of 25 m/s; `benchmark_openlbm.py` uses 20 m/s and the unscaled norm, which gives 119 iterations before and 20 now for `T42L20_zonal_jet`:

| Case | Iterations (before) | Iterations (now) | Solve (before, s) | Solve (now, s) | Native Mem (before / now, MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `T21L20_zonal_jet` | 41 | 19 | 0.079 | **0.032** | 20 / 22 |
| `T21L20_3d` | 234 | 119 | 0.53 | **0.27** | 20 / 22 |
| `T42L20_zonal_jet` | 302 | 19 | 3.18 | **0.21** | 65 / 131 |
| `T42L20_3d` | 1249 | 408 | 45.4 | **9.47** | 65 / 131 |

The discretized equations are identical in both versions. In the two `3d` cases the gauge-pinned residual meets the tolerance, while the energy-scaled physical residual stays near `7e-3` in both versions because this basic state is not mass balanced (`info.converged` is `False`, `info.pinned_converged` is `True`).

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
