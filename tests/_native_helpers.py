"""Shared CTest binary discovery, native execution, and CMake subprocess helpers."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def find_ctest_binary(target_name: str, build_dir: Path | None = None) -> Path | None:
    """Locate a built CTest binary under ``build_dir`` (or ``REPO_ROOT / 'build'``)."""
    root = build_dir if build_dir is not None else (REPO_ROOT / "build")
    exe_name = f"{target_name}.exe" if sys.platform == "win32" else target_name
    candidates = [
        root / "Release" / exe_name,
        root / exe_name,
        root / "RelWithDebInfo" / exe_name,
        root / "Debug" / exe_name,
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def run_native_binary(exe_path: Path, *, timeout: float = 30) -> subprocess.CompletedProcess[str]:
    """Run a native test executable with Windows DLL search directories on ``PATH``."""
    env = dict(os.environ)
    if sys.platform == "win32":
        dll_dirs = [
            str(exe_path.parent),
            str(REPO_ROOT / "build" / "Release"),
            str(REPO_ROOT / "build"),
        ]
        existing_path = env.get("PATH", "")
        env["PATH"] = os.pathsep.join(dll_dirs + ([existing_path] if existing_path else []))
    return subprocess.run(
        [str(exe_path)], check=False, env=env, capture_output=True, text=True, timeout=timeout
    )


def configure_cmake(cmake: str, src: Path, build: Path, *args: str) -> None:
    """Run ``cmake -S <src> -B <build> *args`` and assert zero exit status."""
    proc = subprocess.run(
        [cmake, "-S", str(src), "-B", str(build), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"CMake configure failed:\n{proc.stdout}\n{proc.stderr}"
