# Building from source

OpenLBM builds on **Linux** (GCC or Clang with C++20 and OpenMP), **Windows** (MSVC with C++20 and OpenMP), and **macOS** (C++20 compiler with OpenMP—Apple Clang does not ship OpenMP by default, so install an OpenMP runtime such as Homebrew `libomp`, or use Homebrew GCC) using **CMake** and `scikit-build-core` with Python 3.10+. Running `pip install` automatically compiles the C++20 shared library (`libopenlbm.so` on Linux, `openlbm.dll` on Windows, `libopenlbm.dylib` on macOS) and bundles it inside the `openlbm` package. The source release contains no precompiled library. Runtime Python dependencies (`numpy`, `netCDF4` and `xarray`) install by default. The full test suite and linters require the `dev` extra.

## Linux (GCC or Clang)

On Debian/Ubuntu, install the C++20 compiler, CMake, and Python:

```bash
sudo apt-get update
sudo apt-get install -y g++ cmake python3 python3-venv
```

From the repository root, create a virtual environment and install OpenLBM directly with `pip`:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
openlbm info -T 7 -L 5
```

For editable development with test, lint, and formatting tools (`numpy`, `netCDF4` and `xarray` are already installed by default):

```bash
python -m pip install -e '.[dev]'
```

You can also invoke CMake directly (`cmake -S . -B build && cmake --build build --parallel`) or use the thin Linux `Makefile` wrapper (`make`, `make clean`, `make test`).

### CentOS 7 x86-64 (glibc 2.17)

#### Install from PyPI

For OpenLBM 1.1.1, use a glibc 2.17-compatible **CPython 3.10–3.13**.
If 1.1.1 is not yet on PyPI, [verify and install the matching wheel](release-verification.md) from the v1.1.1 GitHub Release when available. Once 1.1.1 is on PyPI, run the following with Python 3.12 on the target machine:

```bash
python3.12 -m venv "$HOME/openlbm-venv"
. "$HOME/openlbm-venv/bin/activate"
python -m pip install --only-binary=:all: "openlbm==1.1.1"
python -m pip check
openlbm info -T 7 -L 5
```

pip selects a `manylinux_2_17_x86_64.manylinux2014_x86_64` wheel for glibc
2.17–2.27. Use `openlbm[aim]==1.1.1` for the optional SciPy solver.
Linux x86-64 systems with glibc 2.28+ prefer the modern wheel.

#### Build the manylinux2014 wheel

The `manylinux2014` wheel selects compatible NumPy, pandas, netCDF4 and cftime
versions. NumPy, pandas and netCDF4 lack glibc 2.17 wheels for CPython 3.14. The modern
Linux and Windows builds have a Python 3.10 minimum and no upper bound.

Run
`bash .github/scripts/build_manylinux2014.sh dist/manylinux2014` on a modern
Linux x86-64 host with Docker, Bash, Python 3.12 and pip. The script compiles on
glibc 2.17, bundles the same GNU OpenMP runtime as the modern Linux wheel,
and tests fresh installs with all four interpreters in CentOS 7.9. The host
downloads the dependencies from PyPI. Containers run without network access.

Copy the newly built wheel from `dist/manylinux2014/` to an empty directory
on the target host. Activate a clean virtual environment and run these
commands from that directory.

```bash
python -m pip install --only-binary=:all: ./openlbm-*-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
python -m pip check
openlbm info -T 7 -L 5
```

#### Build a complete offline environment

CentOS 7 is end-of-life. For targets without Python or PyPI access, run the
following from the repository root on a modern x86-64 Linux host with Docker, Bash, curl, GNU tar,
bzip2 and sha256sum. The host downloads two images pinned by digest and checks
the package hashes. Both containers run with networking disabled.

```bash
bash .github/scripts/build_centos7.sh
```

The script runs CTest with the manylinux2014 toolchain and builds a local
`manylinux_2_17_x86_64` wheel. It checks the glibc requirements of the model and
its bundled OpenMP runtime, then tests the unpacked Python 3.12 environment
in a clean CentOS 7.9 container. Checks include a nonzero steady solve,
NetCDF and xarray round trips, SSE2 dispatch and the SciPy AIM solver.
This exercises CentOS user space on the host kernel.

Copy the contents of the printed `dist/centos7.*` directory to the target.
In that directory, verify the files and unpack once into a new permanent
directory under your home directory. Use a path without spaces.

```bash
set -e
sha256sum -c SHA256SUMS
prefix=$(mktemp -d "$HOME/openlbm.XXXXXXXX")
echo "$prefix"
tar -xzf openlbm-centos7-x86_64.tar.gz -C "$prefix"
export PATH="$prefix/bin:$PATH" PYTHONNOUSERSITE=1
python "$prefix/bin/conda-unpack"
python -m pip check
openlbm info -T 7 -L 5
```

Expect `T7L5`, a `12x24` grid and 64 modes. In future shells, set `prefix` to
the printed path and repeat the `export` line. Unset any `OPENLBM_LIB` or
`PYTHONPATH` pointing to a different installation. To relocate the environment
again, unpack the original archive into a fresh directory.

The archive supplies the full dependency stack.
The [explicit conda-forge lock](../.github/scripts/centos7/runtime-linux-64.lock)
uses `CONDA_OVERRIDE_GLIBC=2.17` with Python 3.12, pip, NumPy, netCDF4, xarray,
SciPy, pthreads OpenBLAS and conda-pack 0.9.2. Keep the SHA-256 pins
and repeat the full build when updating the lock. These local artifacts are
separate from the official GitHub Release and PyPI builds. Review [NOTICE](../NOTICE)
and the bundled dependencies' terms before redistribution.

## Windows (MSVC)

Install **Visual Studio 2022** (or **Build Tools for Visual Studio** with the *Desktop development with C++* workload), **CMake**, and **Python 3.10+**, then run from a developer shell or PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install .
openlbm info -T 7 -L 5
```

For editable development on Windows (`numpy`, `netCDF4` and `xarray` are installed by default):

```powershell
python -m pip install -e ".[dev]"
```

## macOS (Clang + OpenMP or GCC)

CMake requires OpenMP (`find_package(OpenMP REQUIRED)`). Because Apple Clang does not bundle OpenMP by default, install an OpenMP runtime (for example, `brew install libomp cmake` with Homebrew LLVM/Clang, or build with Homebrew GCC) and Python 3.10+ before running `python3 -m pip install .` (or `python3 -m pip install openlbm` when building from the PyPI source distribution).

## C++ library & CMake integration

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

## Portable wheels and native CPU tuning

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

On x86-64 hosts with AVX2+FMA support, portable builds automatically dispatch to AVX2+FMA kernels—including the AVX2+FMA forward Legendre analysis panels—when `OPENLBM_SIMD` is unset or `auto`. To override runtime dispatch in a fresh process, set `OPENLBM_SIMD` to `avx2-fma-legacy` (pre-promotion non-panel AVX2 path), `avx2-fma-panels`, `avx2-fma-packed`, or `sse2` (`baseline`/`off`/`0`). See [Migrating to v1.0](migration-v0.2.md#runtime-simd-dispatch--historical-checkpoints) for checkpoint and historical comparison provenance details.

### Comparing numerical kernels

Save the reference shared library before rebuilding in Release mode. From the
repository root, compare two builds made with the same toolchain and flags.
For example, on Linux run

```bash
OPENLBM_SIMD=auto OPENBLAS_NUM_THREADS=1 python benchmarks/compare_kernels.py \
  /tmp/openlbm-reference.so build/libopenlbm.so --threads 1 --samples \
  --truncations 21 42 --modes rest zonal_jet 3d --tasks apply integrate rk4
```

The script warms both libraries, alternates their order, and records wall time
including the Python call. It checks the last FP64 state in every batch against
the first reference result byte for byte. Each JSON line reports the ratio of
median times (`speedup`) and the median of the paired ratios (`paired_speedup`).
Values above one indicate a faster candidate. Use the same CPU affinity,
thread count and SIMD selection for both builds. Changing these can alter
floating-point reduction order.

Use `--tasks steady-cold steady` to time the first solve on a fresh model and
solves that reuse preconditioner tables. Both exclude model setup and check
convergence, solver diagnostics and a separately recomputed unscaled residual
outside the timer. The 3D case uses the benchmark's pressure damping of
`1e-6` s⁻¹. Keep this comparison separate from the production benchmark and
the tests against analytical and numerical references.

## Solver memory

For a non-resting basic state the steady-state preconditioner stores dense single-precision tables whose size grows with `(L + 1)^2 T^3`: about 0.1 GiB at `T42L20`, 0.3 GiB at `T63L20` and 0.8 GiB at `T85L20`. `DryLBM(..., precond_max_bytes=...)` limits them (default 1 GiB). These estimates are for initialized preconditioner tables. Ordinary resting and non-resting models build their steady tables lazily on first use of the preconditioner; rebinding clears those cached tables, and a warm transactional budget change may temporarily retain old and new tables. Up to `T85L20` the dense tables fit by default. When they do not fit, only the lower total wavenumbers are treated exactly, which saves memory but can require many more GMRES iterations or prevent convergence within the iteration limit. Always check the reported convergence and residual. Lower the limit if memory is short, or raise it above `T85L20` if you have more. For a zonal jet of 25 m/s (the default of `make_zonal_basic_state` in `benchmarks/synthetic_atmosphere.py`) with the default `residual_norm`, `tol=1e-9` and `restart=60`:

| Case | Iterations at 256 MiB | Iterations at 1 GiB |
| :--- | ---: | ---: |
| `T63L20` | 182 | 19 |
| `T85L20` | not converged after 600 | 20 |

`OPENLBM_SCHUR_CUTOFF=<n>`, set before `set_basic_state()`, restricts the dense tables further to total wavenumbers up to `n`. The default GMRES basis takes 12 bytes per state entry and iteration, up to 640 MiB, and is released after the solve.

### Explicit time-integration / operator-only policy

```python
with DryLBM(truncation=42, nlev=20, transient_only=True) as model:
    result = model.integrate(forcing_T=heating, dt=60.0, nsteps=20)
```

Here `transient_only=True` explicitly prohibits all steady solves (GMRES, BiCGSTAB, low-memory GMRES, GCRO-DR, including zero forcing) and steady preconditioner use. It retains the same dry operator, RK4/IMEX integration, basic-state transforms and diagnostics. Rebinding or changing the preconditioner budget never constructs steady tables. Ordinary models already build those tables lazily, so no cold-start saving is promised compared with an ordinary handle that has never used the steady solver. This is a runtime policy, not a hard total-memory cap or a persisted model state variable. To use it with saved basic states, pass the option explicitly to `from_netcdf` or `from_xarray` each time. Older native libraries raise `NotImplementedError`; rebuild or upgrade the native library. C callers can use the additive `openlbm_create_v2_transient` constructor with the unchanged ConfigV2 layout. The library-level `openlbm_supports_solver_type` continues to describe native solver support, independently of the individual handle policy.


## C ABI, C++ API & Versioning Policy

- **Supported binary-compatible interfaces**: The Python `openlbm` API, the `openlbm` CLI, and the C ABI in [`cpp/include/openlbm/c_api.hpp`](../cpp/include/openlbm/c_api.hpp) (which exposes only opaque `OpenLBMHandle*` pointers and plain C structs) are the supported binary-compatible interfaces.
- **C ABI v0.1 vs. v2 configuration layout**:
  - **v0.1 (`OpenLBMConfig`, `openlbm_default_config`, `openlbm_create`)** is frozen at its 128-byte LP64 layout and v0.1 semantics (legacy midpoint vertical discretization, linear grids allowed) so existing C/C++ consumers compiled against v0.1 headers continue to work without recompilation or silent physics changes.
  - **v2 (`OpenLBMConfigV2`, `openlbm_default_config_v2`, `openlbm_create_v2`, `OPENLBM_CONFIG_V2_ABI_VERSION == 2`)** uses a single unified, prefix-sized, append-only layout coordinated across vertical discretization (`sigma_half`, `vertical_scheme`), the reserved deprecated no-op slot `allow_aliased_grid` (accepts `0` or `1` with no runtime effect; linear grid bounds remain active and callers can check quadratic dealiasing via `openlbm_is_grid_quadratic()`), momentum hyper-diffusion (`hdiff_momentum_mode`), and automatic grid sizing (v1.0.0) (`grid_sizing_mode`, appended past the 168-byte V2 prefix so v0.1 and `<= 168`-byte V2 callers preserve `OPENLBM_GRID_SIZING_LEGACY_POW2` while full 176-byte V2 callers default to `OPENLBM_GRID_SIZING_SMOOTH`). Callers pass `sizeof(*cfg)` to `openlbm_default_config_v2`; omitted trailing fields take their compatibility defaults, and future fields may only be appended at the end with `0` as default (unknown non-zero trailing bytes are rejected). New C/C++ callers should migrate to `openlbm_default_config_v2` / `openlbm_create_v2`.
- **Residual-norm C ABI & older native-library compatibility**: The legacy v0.1 C entry points (`openlbm_solve_steady_{spec,grid}`) and PR #33 extended entry points (`openlbm_solve_steady_{spec,grid}_ex`) preserve the unscaled Euclidean 2-norm `tol` contract (`OPENLBM_NORM_UNSCALED`). C callers select the physically balanced norm via `openlbm_solve_steady_spec_with_norm` and `openlbm_solve_steady_grid_with_norm` with `OPENLBM_NORM_ENERGY_SCALED` (or `OPENLBM_NORM_UNSCALED`). In Python, `OpenLBMLib` feature-detects these symbols: against an older native library lacking `*_with_norm`, `residual_norm="unscaled"` continues to work (with `None` for unavailable diagnostics), whereas `residual_norm="energy_scaled"` (including the default) raises `NotImplementedError` rather than silently misreporting a norm.
- **Python loader feature detection**: `OpenLBMLib` feature-detects `openlbm_default_config_v2`, `openlbm_create_v2`, `openlbm_get_vertical_grid`, `openlbm_get_hdiff_momentum_mode`, and `openlbm_get_grid_sizing_mode` at load time (`has_config_v2`, `has_vertical_grid`, `has_hdiff_momentum_mode`, `has_grid_sizing_mode`). Against an older v0.1 shared library, `DryLBM(..., vertical_scheme=VerticalScheme.LEGACY_MIDPOINT, hdiff_momentum_mode=HdiffMomentumMode.LEGACY)` falls back cleanly to `openlbm_create`, while V2-only requests (SB, AS, custom `sigma_half`, or shifted momentum diffusion) raise an explicit `RuntimeError`. Similarly, against any older native library lacking `openlbm_get_grid_sizing_mode`, omitting `grid_sizing` falls back to `GridSizingMode.LEGACY_POW2` using the matching legacy config prefix size, whereas an explicit `grid_sizing="smooth"` / `GridSizingMode.SMOOTH` raises `RuntimeError`.
- **Direct C++ headers (`cpp/include/openlbm/*.hpp` other than `c_api.hpp`)**: Public C++ struct layouts (such as `openlbm::Grid`, `openlbm::BasicState`, `openlbm::Config`, `openlbm::State`, and `openlbm::LinearOperator`) are not covered by the opaque C ABI's binary-stability contract, and `libopenlbm` is not SONAME/SOVERSION-versioned for C++ struct layouts.
- **Consumer rebuild & versioning policy**:
  - Downstream C++ consumers that include `openlbm/*.hpp` headers directly **must recompile** against the matching release's headers whenever upgrading `libopenlbm` (do not drop-in replace `libopenlbm.so` or `openlbm.dll` beneath a binary compiled against earlier headers).
  - During pre-1.0 development, breaking C++ source or ABI changes required at least a minor version bump (e.g., `0.1.x` → `0.2.0`). CMake package-version selection uses same-minor compatibility for `0.x` and same-major compatibility for `1.x` and later; this is not a promise of drop-in binary compatibility for direct C++ struct layouts. Continue to use matching-release C++ headers and rebuild, or link against the opaque C ABI in `c_api.hpp` for binary stability. The package's version 1.0.0 does not change the frozen v0.1 C layout or the V2 configuration ABI version (`OPENLBM_CONFIG_V2_ABI_VERSION == 2`).
- **C++ breaking changes since `0.1.0`**:
  - Removed six unread public `std::vector` members from `openlbm::Grid` (`inv_cos2`, `bot_to_top`, `user_to_tb`, `mode_m`, `mode_n`) and `openlbm::BasicState` (`dT0_dsig`). Because this removes public members and alters struct sizes and field offsets, it is both a **C++ source break** and a **C++ ABI break** requiring downstream C++ consumers to recompile against the updated headers. The C ABI (`c_api.hpp`) and Python API are unaffected.
  - Migration equivalents for any downstream C++ code that referenced these fields:
    - `grid.inv_cos2[j]` → `1.0 / (1.0 - grid.mu[j] * grid.mu[j])` (or `1.0 / (grid.coslat[j] * grid.coslat[j])`)
    - `grid.bot_to_top[p]` → `grid.top_to_bot[grid.nlev - 1 - p]`
    - `grid.user_to_tb[k]` → `grid.sigma_descending ? (grid.nlev - 1 - k) : k`
    - `grid.mode_m` / `grid.mode_n` → iterate `m = 0..grid.T`, `n = m..grid.T` with index `grid.complex_idx(m, n)` (or `grid.m_complex_offset[m] + (n - m)`)
    - `basic_state.dT0_dsig` → previously always zero-initialized and never populated or read.
  - Removed three private `PaddedBuffer` fields (`Fu`, `Fv`, `T_flux_x`) from `openlbm::LinearOperator::ApplyScratch` in `cpp/include/openlbm/operator.hpp` (aliasing those Phase 2 outputs in place onto `u_p`, `v_p`, and `T_p`). Although `ApplyScratch` is a private nested struct (no C++ source break for external callers, and `sizeof(openlbm::LinearOperator)` is unchanged because `scratch_pool_` holds `std::unique_ptr<ApplyScratch>`), changing its header-visible layout is a **C++ ABI change** requiring downstream C++ consumers that include `openlbm/operator.hpp` to rebuild against the matching headers and library. Existing C ABI exports (`c_api.hpp`) and the Python API are unaffected and remain binary-compatible.
