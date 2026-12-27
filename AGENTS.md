# AGENTS.md

Guide for contributors and coding agents working in `OpenLBM`.

## Repository layout

- `cpp/` — C++20 + OpenMP spectral dynamical core and C ABI (`CMakeLists.txt` builds `libopenlbm.so` on Linux and `openlbm.dll` on Windows; `Makefile` remains available for local Linux builds).
- `CMakeLists.txt` & `pyproject.toml` — Cross-platform CMake build and `scikit-build-core` PEP 517 packaging.
- `python/openlbm/` — Python `DryLBM` API, NetCDF4/xarray/GRIB2 I/O, and `openlbm` CLI.
- `tests/` — `pytest` verification suite covering spectral, physics, dense-reference, I/O, CLI, and packaging.
- `.github/workflows/ci.yml` — Unified Linux (`ubuntu-latest`) and Windows (`windows-latest`) CI workflow (`build-and-test` across Python 3.10–3.12, `cpp-tests` C++ libraries and CTest, `build-wheels` via `cibuildwheel` with isolated wheel smoke tests, and `verify-wheel-runtimes` across Python 3.10–3.15).
- `.github/workflows/release.yml` — Tag (`v*.*.*`) and `workflow_dispatch` release workflow that enforces the same `lint` (`make lint`, `make lint-ci`, `make typecheck`, `make format-check`) and `cpp-tests` (`-DBUILD_TESTING=ON -DOPENLBM_WERROR=ON` and CTest `--no-tests=error` on Linux and Windows, matching `make ctest`) gates as PR CI before `stage-release`, `publish-release`, and `publish-pypi`.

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

Optionally, install `ccache` (`sudo apt-get install -y --no-install-recommends ccache`) and export its compiler launchers and wrapper directory to mirror Linux CI compiler caching across editable installs, standalone CMake builds, and `pytest`:

```bash
export PATH="/usr/lib/ccache:${PATH}"
export CMAKE_C_COMPILER_LAUNCHER=ccache
export CMAKE_CXX_COMPILER_LAUNCHER=ccache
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

Run the build, install, smoke-check, Python test, and C++ CTest commands executed by `.github/workflows/ci.yml`:

```bash
# 1. Build the C++20 shared library and install the editable package with extras
python -m pip install -e '.[dev,xarray,grib]'

# 2. Verify CLI and package availability
openlbm --help
openlbm info -T 7 -L 5

# 3. Run the full Python test suite with strict CI flags (includes the four
#    validation self-tests under validation/nonlinear_fd/ and
#    examples/legacy_comparison/test_legacy_method.py)
OPENLBM_REQUIRE_ECCODES=1 python -m pytest -v -W error::pytest.PytestUnknownMarkWarning tests/

# 4. Build standalone C++ libraries/tests with warnings as errors and run all CTest targets (matches cpp-tests CI)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DOPENLBM_WERROR=ON
cmake --build build --config Release --parallel
cmake -E chdir build ctest -C Release --output-on-failure --no-tests=error
```

For fast local iteration on the standalone validation self-tests and legacy comparison regressions (see `validation/nonlinear_fd/README.md` and `examples/legacy_comparison/`):

```bash
python -m pytest -v tests/test_validation_selftests.py
python -m pytest -v tests/test_dry_reference_gate.py
```

`OPENLBM_WERROR` defaults to `OFF` for ordinary library, downstream source, and `sdist` builds (`make` / `make all` retains that default). On Linux, `make test` runs both the standalone CMake build + CTest (`make ctest`, which configures `-DBUILD_TESTING=ON -DOPENLBM_WERROR=ON` and runs `ctest --no-tests=error`) and the strict `pytest` suite (`OPENLBM_REQUIRE_ECCODES=1 python -m pytest -v -W error::pytest.PytestUnknownMarkWarning tests/`). Use `make ctest` for C++-only iteration without Python extras, or `make test OPENLBM_REQUIRE_ECCODES=0` only when working locally without ecCodes.

When `build/` is absent, `pytest` lazily configures a single shared session-scoped temporary CMake build directory (via `session_cmake_build` in `tests/conftest.py`, forwarding `CMAKE_C_COMPILER_LAUNCHER` and `CMAKE_CXX_COMPILER_LAUNCHER` from the environment) and reuses its compiled objects across `tests/test_cpp_api.py`, `tests/test_c_abi.py`, and `tests/test_dimension_validation.py`; prebuilt binaries under `build/` are still preferred when present.

To verify sdist and wheel packaging locally:

```bash
python -m build --sdist --outdir dist
python -m pip wheel --no-deps --wheel-dir wheelhouse dist/openlbm-*.tar.gz
```

## Important notes for edits

- **Rebuilding after C++ changes**: After modifying any file under `cpp/`, rebuild and verify both the editable Python install (`python -m pip install -e '.[dev,xarray,grib]' --no-build-isolation --no-deps` followed by `OPENLBM_REQUIRE_ECCODES=1 python -m pytest -v -W error::pytest.PytestUnknownMarkWarning tests/`) and the standalone CMake C++ tests (`cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DOPENLBM_WERROR=ON && cmake --build build --config Release --parallel && cmake -E chdir build ctest -C Release --output-on-failure --no-tests=error`, or `make test` / `make ctest` on Linux).
- **`PATH` consistency**: `tests/test_package.py` invokes `openlbm` and `sys.executable` as subprocesses (with `PYTHONPATH` unset). Ensure the active Python environment's `bin/` (or `Scripts/` on Windows) directory is on `PATH`.
- **GRIB2 tests**: `tests/test_io.py`, `tests/test_package.py`, and `tests/test_benchmarks_and_readme.py` exercise GRIB2 read/write via the official `eccodes` Python package (`pip install -e '.[dev,xarray,grib]'`).
- **Explicit library override**: Set `OPENLBM_LIB=/path/to/libopenlbm.so` (or `openlbm.dll`) only when intentionally loading a library outside `build/` or the installed package.
- **Keep generated artifacts untracked**: Do not commit `build/`, `dist/`, `wheelhouse/`, `.venv/`, `*.egg-info/`, `.pytest_cache/`, or temporary test outputs.

## Lint and formatting checks

Use Ruff 0.17.6, clang-format 18.1.8, and mypy 2.4.1 (included in the development extras), plus pinned `actionlint` 1.7.12 and `shellcheck` 0.12.0 (`shellcheck-py==0.12.0.1`) for GitHub Actions workflows and shell scripts.
To install workflow and shell linters locally (matching CI):

```bash
python -m pip install --only-binary=:all: shellcheck-py==0.12.0.1
# Install actionlint 1.7.12 from https://github.com/rhysd/actionlint/releases/tag/v1.7.12
# (or with Go: go install github.com/rhysd/actionlint/cmd/actionlint@v1.7.12)
```

Run `make lint`, `make lint-ci`, `make typecheck`, and `make format-check` from a Git checkout before opening a PR.
`make lint-ci` runs `actionlint` on tracked `.github/workflows/*.yml` / `*.yaml` files (and automatically lints embedded `run:` shell blocks when `shellcheck` is on `PATH`) and runs `shellcheck` on tracked `*.sh` scripts.
`make typecheck` runs `mypy` on `python/openlbm` and `.github/scripts` using `[tool.mypy]` in `pyproject.toml`.
`make format` applies formatting to tracked Python, C and C++ source/test files.
The corresponding Lint workflow (`.github/workflows/lint.yml`) runs `make lint`, `make lint-ci`, `make typecheck`, and `make format-check` on pull requests and pushes to `main`, and the Release workflow (`.github/workflows/release.yml`) runs the same `lint` and `cpp-tests` (`make ctest` parity) gates before `stage-release` on `v*.*.*` tags and `workflow_dispatch` dry runs.
Optional pre-commit hooks (`.pre-commit-config.yaml`) pin the same Ruff, clang-format, mypy, `actionlint` (`v1.7.12`), and `shellcheck` (`v0.12.0.1`) versions; inspect lint fixes
before applying them and do not change numerical behavior to satisfy formatting or type checks.
