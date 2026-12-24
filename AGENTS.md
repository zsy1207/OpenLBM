# AGENTS.md

Guide for contributors and coding agents working in `OpenLBM`.

## Repository layout

- `cpp/` — C++20 + OpenMP spectral dynamical core and C ABI (`CMakeLists.txt` builds `libopenlbm.so` on Linux and `openlbm.dll` on Windows; `Makefile` remains available for local Linux builds).
- `CMakeLists.txt` & `pyproject.toml` — Cross-platform CMake build and `scikit-build-core` PEP 517 packaging.
- `python/openlbm/` — Python `DryLBM` API, NetCDF4/xarray/GRIB2 I/O, and `openlbm` CLI.
- `tests/` — `pytest` verification suite covering spectral, physics, dense-reference, I/O, CLI, and packaging.
- `.github/workflows/ci.yml` — Unified Linux (`ubuntu-latest`) and Windows (`windows-latest`) CI workflow (`build-and-test` across Python 3.10–3.12 and `build-wheels` via `cibuildwheel` with isolated wheel smoke tests).
- `.github/workflows/lint.yml` — Strict lint and formatting CI workflow (`ruff` and `clang-format`).

## Prerequisites

### Linux (Debian / Ubuntu)

OpenLBM builds with CMake, a C++20 compiler (`g++`), OpenMP, Python 3.10+, and system ecCodes libraries/tools (`libeccodes.so` and `grib_ls`) for GRIB2 I/O tests (`ruff==0.17.6` and `clang-format==18.1.8` are installed automatically via the `[dev]` extra to match CI and pre-commit):

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  cmake \
  g++ \
  make \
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
# 1. Build the C++20 shared library and install the editable package with dev (pytest, scipy, ruff, pre-commit), xarray, and GRIB extras
python -m pip install -e '.[dev,xarray,grib]'

# 2. (Optional) Enable git pre-commit hooks
pre-commit install

# 3. Verify CLI and package availability
openlbm --help
openlbm info -T 7 -L 5

# 4. Run the full test suite
python -m pytest tests/
```

Standalone CMake (`cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release --parallel`) or `make` (Linux) builds remain optional for C++-only iteration.

To verify sdist and wheel packaging locally:

```bash
python -m build --sdist --outdir dist
python -m pip wheel --no-deps --wheel-dir wheelhouse dist/openlbm-*.tar.gz
```

## Required lint and formatting checks

Every pull request and push to `main` runs `.github/workflows/lint.yml` in strict mode. Run the exact same checks locally before committing:

### Python Linting and Formatting

```bash
# Lint Python code (same as `make lint`)
ruff check python tests benchmarks .github/scripts

# Verify Python formatting (included in `make format-check`)
ruff format --check python tests benchmarks .github/scripts

# Auto-format Python code (included in `make format`)
ruff format python tests benchmarks .github/scripts
```

Ruff is configured in `pyproject.toml` (`[tool.ruff]` and `[tool.ruff.lint]`) with `target-version = "py310"`. Do not disable rule codes globally; only add targeted `per-file-ignores` when a rule conflicts with valid test or benchmark patterns.

### C/C++ Formatting

```bash
# Verify C/C++ formatting (included in `make format-check`)
shopt -s nullglob
files=(cpp/include/openlbm/*.hpp cpp/src/*.hpp cpp/src/*.cpp tests/*.cpp tests/*.c)
clang-format --dry-run --Werror "${files[@]}"

# Auto-format C/C++ headers, sources, and C/C++ tests (included in `make format`)
clang-format -i "${files[@]}"
```

C++ formatting rules are defined in `.clang-format` at the repository root.

### Makefile Shortcuts and Pre-commit Hooks

```bash
make lint          # Run ruff check
make format        # Format Python and C++ files in place
make format-check  # Check Python and C++ formatting without modifying files
pre-commit run --all-files  # Run all configured pre-commit hooks
```

### C++ Build (`-Wshadow`) and Tests

`CMakeLists.txt` (also wrapped by `Makefile`) compiles the shared library with `-Wall -Wextra -Wshadow` on GCC/Clang (without `-Werror`). Verify a clean rebuild with zero shadowing warnings and run the pytest suite:

```bash
make rebuild
make test
```

## Important notes for edits

- **Rebuilding after C++ changes**: After modifying any file under `cpp/`, rerun `python -m pip install -e '.[dev,xarray,grib]' --no-build-isolation --no-deps` (or `python -m pip install -e '.[dev,xarray,grib]'`) before running tests; standalone `cmake --build build --config Release --parallel` or `make` (Linux) also remain optional for C++-only iteration.
- **`PATH` consistency**: `tests/test_package.py` invokes `openlbm` and `sys.executable` as subprocesses (with `PYTHONPATH` unset). Ensure the active Python environment's `bin/` (or `Scripts/` on Windows) directory is on `PATH`.
- **GRIB2 tests**: `tests/test_io.py`, `tests/test_package.py`, and `tests/test_benchmarks_and_readme.py` exercise GRIB2 read/write via the official `eccodes` Python package (`pip install -e '.[dev,xarray,grib]'`).
- **Explicit library override**: Set `OPENLBM_LIB=/path/to/libopenlbm.so` (or `openlbm.dll`) only when intentionally loading a library outside `build/` or the installed package.
- **Keep generated artifacts untracked**: Do not commit `build/`, `dist/`, `wheelhouse/`, `.venv/`, `*.egg-info/`, `.pytest_cache/`, or temporary test outputs.
