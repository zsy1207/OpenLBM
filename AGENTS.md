# AGENTS.md

Guide for contributors and coding agents working in `OpenLBM`.

## Repository layout

- `cpp/` — C++20 + OpenMP spectral dynamical core and C ABI (`CMakeLists.txt` builds `libopenlbm.so` on Linux and `openlbm.dll` on Windows; `Makefile` remains available for local Linux builds).
- `CMakeLists.txt` & `pyproject.toml` — Cross-platform CMake build and `scikit-build-core` PEP 517 packaging.
- `python/openlbm/` — Python `DryLBM` API, NetCDF4/xarray/GRIB2 I/O, and `openlbm` CLI.
- `tests/` — `pytest` verification suite covering spectral, physics, dense-reference, I/O, CLI, and packaging.
- `.github/workflows/ci.yml` — Unified Linux (`ubuntu-latest`) and Windows (`windows-latest`) CI workflow (`build-and-test` across Python 3.10–3.12 and `build-wheels` via `cibuildwheel` with isolated wheel smoke tests).

## Prerequisites

### Linux (Debian / Ubuntu)

OpenLBM builds with CMake, a C++20 compiler (`g++`), OpenMP, Python 3.10+, and system ecCodes libraries/tools (`libeccodes.so` and `grib_ls`) for GRIB2 I/O tests:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  cmake \
  g++ \
  python3 \
  python3-venv \
  libeccodes-dev \
  libeccodes-tools
```

### Windows

OpenLBM builds with CMake, MSVC (Visual Studio Build Tools with C++20 and OpenMP), and Python 3.10+. Install the `[grib]` extra (`eccodes` / `eccodeslib`) for GRIB2 I/O support.

Optionally, install `sccache` (Windows CI pins the official `mozilla/sccache` `v0.23.0` release archive with SHA-256 verification) and use Ninja from an x64 MSVC Developer Prompt to mirror Windows CI compiler caching:

```powershell
$env:CMAKE_GENERATOR = "Ninja"
$env:CC = "cl"
$env:CXX = "cl"
$env:CMAKE_C_COMPILER_LAUNCHER = "sccache"
$env:CMAKE_CXX_COMPILER_LAUNCHER = "sccache"
$env:CMAKE_MSVC_DEBUG_INFORMATION_FORMAT = "Embedded"
```

Setting `CMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded` avoids `/Zi` PDB server conflicts with `sccache` whenever debug information is enabled.

## Local build and verification (CI parity)

From the repository root, create and activate a virtual environment so `python` and `openlbm` resolve on `PATH` from the same environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
```

Run the build, install, smoke-check, and test commands executed by `.github/workflows/ci.yml`:

```bash
# 1. Build the C++20 shared library and install the editable package with extras
python -m pip install -e '.[dev,xarray,grib]'

# 2. Verify CLI and package availability
openlbm --help
openlbm info -T 7 -L 5

# 3. Run the full test suite (includes the four validation self-tests under
#    validation/nonlinear_fd/ and examples/legacy_comparison/test_legacy_method.py)
python -m pytest tests/

# 4. Run the standalone C++ library and CTest suite with warnings as errors (matches cpp-tests CI)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOPENLBM_WERROR=ON
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

`OPENLBM_WERROR` defaults to `OFF` for downstream source and `sdist` builds; `make` (Linux) also remains optional for C++-only iteration.

For fast local iteration on the standalone validation self-tests and legacy comparison regressions:

```bash
python -m pytest -v tests/test_validation_selftests.py
python -m pytest -v tests/test_dry_reference_gate.py
```

When `build/` is absent, `pytest` lazily configures a single shared session-scoped temporary CMake build directory (via `session_cmake_build` in `tests/conftest.py`, forwarding `CMAKE_C_COMPILER_LAUNCHER` and `CMAKE_CXX_COMPILER_LAUNCHER` from the environment) and reuses its compiled objects across `tests/test_cpp_api.py`, `tests/test_c_abi.py`, and `tests/test_dimension_validation.py`; prebuilt binaries under `build/` are still preferred when present.

To verify sdist and wheel packaging locally:

```bash
python -m build --sdist --outdir dist
python -m pip wheel --no-deps --wheel-dir wheelhouse dist/openlbm-*.tar.gz
```

## Important notes for edits

- **Rebuilding after C++ changes**: After modifying any file under `cpp/`, rerun `python -m pip install -e '.[dev,xarray,grib]' --no-build-isolation --no-deps` (or `python -m pip install -e '.[dev,xarray,grib]'`) before running tests; standalone `cmake --build build --config Release --parallel` or `make` (Linux) also remain optional for C++-only iteration.
- **`PATH` consistency**: `tests/test_package.py` invokes `openlbm` and `sys.executable` as subprocesses (with `PYTHONPATH` unset). Ensure the active Python environment's `bin/` (or `Scripts/` on Windows) directory is on `PATH`.
- **GRIB2 tests**: `tests/test_io.py`, `tests/test_package.py`, and `tests/test_benchmarks_and_readme.py` exercise GRIB2 read/write via the official `eccodes` Python package (`pip install -e '.[dev,xarray,grib]'`).
- **Explicit library override**: Set `OPENLBM_LIB=/path/to/libopenlbm.so` (or `openlbm.dll`) only when intentionally loading a library outside `build/` or the installed package.
- **Keep generated artifacts untracked**: Do not commit `build/`, `dist/`, `wheelhouse/`, `.venv/`, `*.egg-info/`, `.pytest_cache/`, or temporary test outputs.

## Lint and formatting checks

Use Ruff 0.17.6 and clang-format 18.1.8 (included in the development extras).
Run `make lint` and `make format-check` from a Git checkout before opening a PR.
`make format` applies formatting to tracked Python, C and C++ source/test files.
The corresponding Lint workflow runs on pull requests and pushes to `main`.
Optional pre-commit hooks pin the same formatter versions; inspect lint fixes
before applying them and do not change numerical behavior to satisfy formatting.
