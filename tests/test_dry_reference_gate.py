"""Run the model-free public dry-only evidence and legacy comparison regressions in CI."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONUTF8": "1",
}


def _run_script(script_relpath: str, *args: str) -> None:
    script = REPO_ROOT / script_relpath
    env = os.environ.copy()
    env.update(SINGLE_THREAD_ENV)
    result = subprocess.run(
        [sys.executable, "-B", str(script), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        encoding="utf-8",
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_public_dry_reference_gate() -> None:
    _run_script("examples/legacy_comparison/test_public_template.py")


def test_legacy_method_regression() -> None:
    _run_script(
        "examples/legacy_comparison/test_legacy_method.py",
        "--driver-dir",
        "examples/legacy_comparison",
    )
