# Building from source

OpenLBM builds on **Linux** (GCC or Clang with C++20 and OpenMP) and **Windows** (MSVC with C++20 and OpenMP) using **CMake** and `scikit-build-core` with Python 3.10+. Running `pip install` automatically compiles the C++20 shared library (`libopenlbm.so` on Linux, `openlbm.dll` on Windows) and bundles it inside the `openlbm` package. The source release contains no precompiled library. Runtime Python dependencies (`numpy`, `netCDF4`, `xarray`, and `eccodes`, where `eccodes>=2.43.0` supplies a native binary on supported pip platforms) install by default; the full test suite and linters require the `dev` extra.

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

For editable development with test, lint, and formatting tools (`numpy`, `netCDF4`, `xarray`, and `eccodes` are already installed by default):

```bash
python -m pip install -e '.[dev]'
```

You can also invoke CMake directly (`cmake -S . -B build && cmake --build build --parallel`) or use the thin Linux `Makefile` wrapper (`make`, `make clean`, `make test`).

## Windows (MSVC)

Install **Visual Studio 2022** (or **Build Tools for Visual Studio** with the *Desktop development with C++* workload), **CMake**, and **Python 3.10+**, then run from a developer shell or PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install .
openlbm info -T 7 -L 5
```

For editable development on Windows (`numpy`, `netCDF4`, `xarray`, and `eccodes` are installed by default):

```powershell
python -m pip install -e ".[dev]"
```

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

## Solver memory

For a non-resting basic state the steady-state preconditioner stores dense single-precision tables whose size grows with `(L + 1)^2 T^3`: about 0.1 GiB at `T42L20`, 0.3 GiB at `T63L20` and 0.8 GiB at `T85L20`. `DryLBM(..., precond_max_bytes=...)` limits them (default 1 GiB). Up to `T85L20` they fit by default; at higher resolution a non-resting state can need about 1.5 GiB in total, and up to another 1 GiB while a new state replaces an old one. When they do not fit, only the lower total wavenumbers are treated exactly, which saves memory at the price of many more GMRES iterations and changes the solution only within the solver tolerance. Lower the limit if memory is short, or raise it above `T85L20` if you have more. For a zonal jet of 25 m/s (the default of `make_zonal_basic_state` in `benchmarks/synthetic_atmosphere.py`) with the default `residual_norm`, `tol=1e-9` and `restart=60`:

| Case | Iterations at 256 MiB | Iterations at 1 GiB |
| :--- | ---: | ---: |
| `T63L20` | 182 | 19 |
| `T85L20` | not converged after 600 | 20 |

`OPENLBM_SCHUR_CUTOFF=<n>`, set before `set_basic_state()`, restricts the dense tables further to total wavenumbers up to `n`. The GMRES basis takes 12 bytes per state entry and iteration, up to 640 MiB, and is released after the solve.

## C ABI, C++ API & Versioning Policy

- **Supported binary-compatible interfaces**: The Python `openlbm` API, the `openlbm` CLI, and the C ABI in [`cpp/include/openlbm/c_api.hpp`](../cpp/include/openlbm/c_api.hpp) (which exposes only opaque `OpenLBMHandle*` pointers and plain C structs) are the supported binary-compatible interfaces.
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
  - Removed three private `PaddedBuffer` fields (`Fu`, `Fv`, `T_flux_x`) from `openlbm::LinearOperator::ApplyScratch` in `cpp/include/openlbm/operator.hpp` (aliasing those Phase 2 outputs in place onto `u_p`, `v_p`, and `T_p`). Although `ApplyScratch` is a private nested struct (no C++ source break for external callers, and `sizeof(openlbm::LinearOperator)` is unchanged because `scratch_pool_` holds `std::unique_ptr<ApplyScratch>`), changing its header-visible layout is a **C++ ABI change** requiring downstream C++ consumers that include `openlbm/operator.hpp` to rebuild against the matching headers and library. Existing C ABI exports (`c_api.hpp`) and the Python API are unaffected and remain binary-compatible.
