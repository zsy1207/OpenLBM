"""Run the model-free public dry-only evidence regression in CI."""

import subprocess
import sys
from pathlib import Path


def test_public_dry_reference_gate():
    root = Path(__file__).resolve().parents[1]
    script = root / "examples/legacy_comparison/test_public_template.py"
    result = subprocess.run(
        [sys.executable, "-B", str(script)], capture_output=True, text=True, check=False, timeout=90
    )
    assert result.returncode == 0, result.stdout + result.stderr
