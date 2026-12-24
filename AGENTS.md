# AGENTS.md

Guidelines and local verification commands for contributors and coding agents working in `OpenLBM`.

## Local Environment Setup

Install the package with development dependencies (including `pytest`, `scipy`, `ruff`, and `pre-commit`) and enable pre-commit hooks:

```bash
pip install -e ".[dev]"
pre-commit install
```

Ensure `clang-format` (version 18 recommended, matching Ubuntu 24.04 CI) and `g++` (C++20 with OpenMP) are available on `PATH`.

## Required Checks Before Committing

Every pull request and push to `main` runs `.github/workflows/lint.yml` in strict mode. Run the exact same checks locally before finishing a change:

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

### Makefile Shortcuts

```bash
make lint          # Run ruff check
make format        # Format Python and C++ files in place
make format-check  # Check Python and C++ formatting without modifying files
```

### Pre-commit Hooks

```bash
# Run all configured hooks across the entire repository
pre-commit run --all-files
```

### C++ Build (`-Wshadow`) and Tests

The `Makefile` compiles `build/libopenlbm.so` with `-Wall -Wextra -Wshadow` (without `-Werror`). Verify a clean rebuild with zero shadowing warnings and run the pytest suite:

```bash
make rebuild
make test
```
