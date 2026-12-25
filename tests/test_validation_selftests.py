"""Run standalone nonlinear FD validation self-tests in pytest and CI."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SINGLE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONUTF8": "1",
}

VALIDATION_SELFTESTS = [
    pytest.param(
        "validation/nonlinear_fd/selftest_reference.py",
        (),
        id="selftest_reference",
    ),
    pytest.param(
        "validation/nonlinear_fd/selftest_adapter.py",
        (),
        id="selftest_adapter",
    ),
    pytest.param(
        "validation/nonlinear_fd/fd_runner.py",
        ("--self-test",),
        id="fd_runner_self_test",
    ),
    pytest.param(
        "validation/nonlinear_fd/selftest_checkpoint.py",
        (),
        id="selftest_checkpoint",
    ),
]


@pytest.mark.parametrize(("script_relpath", "extra_args"), VALIDATION_SELFTESTS)
def test_validation_selftest(script_relpath: str, extra_args: tuple[str, ...]) -> None:
    script = REPO_ROOT / script_relpath
    env = os.environ.copy()
    env.update(SINGLE_THREAD_ENV)
    result = subprocess.run(
        [sys.executable, "-B", str(script), *extra_args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        encoding="utf-8",
        text=True,
        check=False,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
