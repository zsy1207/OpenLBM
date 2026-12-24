# AGENTS.md

Guide for contributors and coding agents working in `OpenLBM`.

## Repository layout

- `cpp/` — C++20 + OpenMP spectral dynamical core and C ABI (`CMakeLists.txt` builds `libopenlbm.so` on Linux and `openlbm.dll` on Windows; `Makefile` remains available for local Linux builds).
- `CMakeLists.txt` & `pyproject.toml` — Cross-platform CMake build and `scikit-build-core` PEP 517 packaging.
- `python/openlbm/` — Python `DryLBM` API, NetCDF4/xarray/GRIB2 I/O, and `openlbm` CLI.
- `tests/` — `pytest` verification suite covering spectral, physics, dense-reference, I/O, CLI, and packaging.
- `.github/workflows/ci.yml` — Unified Linux (`ubuntu-latest`) and Windows (`windows-latest`) CI workflow (`build-and-test` across Python 3.10–3.12 and `build-wheels` via `cibuildwheel` with isolated wheel smoke tests).
- `.github/workflows/release.yml` — Tagged release (`v*.*.*`) and `workflow_dispatch` dry-run pipeline that verifies version parity, builds and smoke-tests both source tarballs and cross-platform wheels (`ubuntu-latest` `manylinux_2_28` and `windows-latest` 64-bit via `cibuildwheel`), generates a unified `SHA256SUMS.txt` and SLSA build provenance attestations, and publishes all assets to GitHub Releases.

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

## Local build and verification (CI parity)

From the repository root, create and activate a virtual environment so `python` and `openlbm` resolve on `PATH` from the same environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
```

Run the build, install, smoke-check, and test commands executed by `.github/workflows/ci.yml`:

```bash
# 1. Configure and compile the C++20 shared library with CMake
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel

# 2. Install the editable package with test, xarray, and GRIB extras
python -m pip install -e '.[dev,xarray,grib]'

# 3. Verify CLI and package availability
openlbm --help
openlbm info -T 7 -L 5

# 4. Run the full test suite
python -m pytest tests/
```

To verify sdist and wheel packaging locally (matching `.github/workflows/ci.yml` and `.github/workflows/release.yml`):

```bash
python -m build --sdist --outdir dist
python -m pip wheel --no-deps --wheel-dir wheelhouse dist/openlbm-*.tar.gz
```

## Important notes for edits

- **Rebuilding after C++ changes**: After modifying any file under `cpp/`, rerun `cmake --build build --config Release --parallel` (or `make` on Linux) before running tests.
- **`PATH` consistency**: `tests/test_package.py` invokes `openlbm` and `sys.executable` as subprocesses (with `PYTHONPATH` unset). Ensure the active Python environment's `bin/` (or `Scripts/` on Windows) directory is on `PATH`.
- **GRIB2 tests**: `tests/test_io.py`, `tests/test_package.py`, and `tests/test_benchmarks_and_readme.py` exercise GRIB2 read/write via the official `eccodes` Python package (`pip install -e '.[dev,xarray,grib]'`).
- **Explicit library override**: Set `OPENLBM_LIB=/path/to/libopenlbm.so` (or `openlbm.dll`) only when intentionally loading a library outside `build/` or the installed package.
- **Keep generated artifacts untracked**: Do not commit `build/`, `dist/`, `wheelhouse/`, `.venv/`, `*.egg-info/`, `.pytest_cache/`, or temporary test outputs.
