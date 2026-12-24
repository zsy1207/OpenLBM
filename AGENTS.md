# AGENTS.md

Guide for contributors and coding agents working in `OpenLBM`.

## Repository layout

- `cpp/` — C++20 + OpenMP spectral dynamical core and C ABI (`Makefile` builds `build/libopenlbm.so`).
- `python/openlbm/` — Python `DryLBM` API, NetCDF4/xarray/GRIB2 I/O, and `openlbm` CLI.
- `tests/` — `pytest` verification suite covering spectral, physics, dense-reference, I/O, CLI, and packaging.
- `.github/workflows/ci.yml` — Ubuntu CI workflow (`build-and-test` on `ubuntu-latest` with Python 3.12).
- `.github/workflows/lint.yml` — Strict lint and formatting CI workflow (`ruff` and `clang-format`).

## Prerequisites (Debian / Ubuntu)

OpenLBM targets Linux with GNU C++20 (`g++`), OpenMP, `make`, Python 3.10+ (CI uses Python 3.12), `clang-format` (version 18 recommended, matching Ubuntu 24.04 CI), and system ecCodes libraries/tools (`libeccodes.so` and `grib_ls`) for GRIB2 I/O tests:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  g++ \
  make \
  clang-format \
  python3 \
  python3-venv \
  libeccodes-dev \
  libeccodes-tools
```

(In `.github/workflows/ci.yml`, `actions/setup-python` provides Python 3.12, and `apt-get` installs `g++`, `make`, `libeccodes-dev`, and `libeccodes-tools`.)

## Local build and verification (CI parity)

From the repository root, optionally create and activate a virtual environment so `python`, `python3`, and `openlbm` resolve on `PATH` from the same environment:

```bash
python3 -m venv .venv
. .venv/bin/activate
```

Run the exact build, install, smoke-check, and test commands executed by `.github/workflows/ci.yml`:

```bash
# 1. Compile build/libopenlbm.so with -Wall -Wextra -Wshadow (use `make rebuild` for a clean rebuild)
make

# 2. Install the editable package with dev (pytest, scipy, ruff, pre-commit), xarray, and GRIB extras
python -m pip install -e '.[dev,xarray,grib]'

# 3. (Optional) Enable git pre-commit hooks
pre-commit install

# 4. Verify CLI and Python availability on PATH
which python3
which openlbm
openlbm info -T 7 -L 5

# 5. Run the full test suite
python -m pytest tests/
```

## Required lint and formatting checks

Every pull request and push to `main` runs `.github/workflows/lint.yml` in strict mode. Run the exact same checks locally before committing:

### Python Linting and Formatting

```bash
# Lint Python code (same as `make lint`)
ruff check python tests benchmarks

# Verify Python formatting (included in `make format-check`)
ruff format --check python tests benchmarks

# Auto-format Python code (included in `make format`)
ruff format python tests benchmarks
```

Ruff is configured in `pyproject.toml` (`[tool.ruff]` and `[tool.ruff.lint]`) with `target-version = "py310"`. Do not disable rule codes globally; only add targeted `per-file-ignores` when a rule conflicts with valid test or benchmark patterns.

### C++ Formatting

```bash
# Verify C++ formatting (included in `make format-check`)
clang-format --dry-run --Werror cpp/include/openlbm/*.hpp cpp/src/*.cpp

# Auto-format C++ headers and sources (included in `make format`)
clang-format -i cpp/include/openlbm/*.hpp cpp/src/*.cpp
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

The `Makefile` compiles `build/libopenlbm.so` with `-Wall -Wextra -Wshadow` (without `-Werror`). Verify a clean rebuild with zero shadowing warnings and run the pytest suite:

```bash
make rebuild
make test
```

## Important notes for edits

- **C++ core is not built by pip**: `python -m pip install -e ...` does not compile `cpp/`. After modifying any file under `cpp/`, run `make` (or `make rebuild`) to regenerate `build/libopenlbm.so` before running tests.
- **`PATH` consistency**: `tests/test_package.py` invokes both `openlbm` and `python3` as subprocesses (with `PYTHONPATH` unset). Ensure the active Python environment's `bin/` directory is first on `PATH`.
- **GRIB2 tests**: `tests/test_io.py` and `tests/test_package.py` use the `eccodes` Python package (installed via the `grib` extra) and invoke `grib_ls`. Missing `eccodes`, `libeccodes-dev`, or `libeccodes-tools` will cause GRIB2 test failures.
- **Explicit library override**: Set `OPENLBM_LIB=/path/to/libopenlbm.so` only when intentionally loading a library outside `build/libopenlbm.so`.
- **Keep generated artifacts untracked**: Do not commit `build/`, `.venv/`, `*.egg-info/`, `.pytest_cache/`, or temporary test outputs.
