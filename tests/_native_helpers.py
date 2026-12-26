"""Shared CTest binary discovery, native execution, and CMake subprocess helpers."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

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


def build_ctest_target_with_cmake(target_name: str, tmp_path: Path) -> Path:
    """Configure and build a single CTest target in Release mode and return its binary path."""
    cmake = shutil.which("cmake")
    assert cmake is not None, (
        f"cmake is required to build '{target_name}' when prebuilt CTest binaries are absent"
    )
    build_dir = tmp_path / "cmake_build"
    configure_cmake(
        cmake,
        REPO_ROOT,
        build_dir,
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_TESTING=ON",
    )
    bld = subprocess.run(
        [
            cmake,
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--target",
            target_name,
            "--parallel",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bld.returncode == 0, f"CMake build failed for {target_name}:\n{bld.stdout}\n{bld.stderr}"
    exe_path = find_ctest_binary(target_name, build_dir=build_dir)
    assert exe_path is not None, f"Built target '{target_name}' not found under {build_dir}"
    return exe_path


def run_cpp_ctest_target(
    target_name: str,
    source_file: Path,
    expected_stdout: str,
    tmp_path: Path,
    session_cmake_build: Any,
    *,
    static_target_name: str | None = None,
    include_dirs: Sequence[Path] | None = None,
    extra_compile_flags: Sequence[str] = (),
    link_openlbm: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a C++ CTest target via prebuilt binary, CMake fallback, or direct POSIX compile.

    Discovery and fallback order:
    1. Run a prebuilt ``target_name`` binary if present (and ``static_target_name`` when
       both prebuilt targets exist).
    2. On Windows, build ``target_name`` via ``session_cmake_build.build_ctest_target``.
    3. On POSIX, resolve ``CXX`` (defaulting to ``g++``). If unavailable, fall back to
       ``session_cmake_build.build_ctest_target`` when ``cmake`` is on ``PATH``, or skip.
    4. Otherwise compile ``source_file`` directly with C++20 warnings-as-errors and run it.
    """
    prebuilt = find_ctest_binary(target_name)
    if prebuilt is not None:
        run = run_native_binary(prebuilt)
        assert run.returncode == 0, (
            f"Prebuilt {target_name} binary failed ({prebuilt}):\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert expected_stdout in run.stdout

        if static_target_name is not None:
            prebuilt_static = find_ctest_binary(static_target_name)
            if prebuilt_static is not None:
                run_static = run_native_binary(prebuilt_static)
                assert run_static.returncode == 0, (
                    f"Prebuilt static {static_target_name} binary failed ({prebuilt_static}):\n"
                    f"stderr:\n{run_static.stderr}\n"
                    f"stdout:\n{run_static.stdout}"
                )
                assert expected_stdout in run_static.stdout
        return run

    if sys.platform == "win32":
        exe_path = session_cmake_build.build_ctest_target(target_name)
        run = run_native_binary(exe_path)
        assert run.returncode == 0, (
            f"CMake-built {target_name} binary failed ({exe_path}):\n"
            f"stderr:\n{run.stderr}\n"
            f"stdout:\n{run.stdout}"
        )
        assert expected_stdout in run.stdout
        return run

    cxx = os.environ.get("CXX", "g++")
    if shutil.which(cxx) is None:
        if shutil.which("cmake") is not None:
            exe_path = session_cmake_build.build_ctest_target(target_name)
            run = run_native_binary(exe_path)
            assert run.returncode == 0, (
                f"CMake-built {target_name} binary failed ({exe_path}):\n"
                f"stderr:\n{run.stderr}\n"
                f"stdout:\n{run.stdout}"
            )
            assert expected_stdout in run.stdout
            return run
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    resolved_include_dirs = (
        (REPO_ROOT / "cpp" / "include",) if include_dirs is None else tuple(include_dirs)
    )
    exe_path = tmp_path / target_name
    compile_cmd = [
        cxx,
        "-std=c++20",
        *extra_compile_flags,
        "-Wall",
        "-Wextra",
        "-Werror",
        *(f"-I{inc}" for inc in resolved_include_dirs),
        str(source_file),
    ]
    if link_openlbm:
        import openlbm

        lib_path = openlbm.find_library().resolve()
        assert lib_path.exists(), (
            f"Shared library not found at {lib_path}; build or install openlbm first."
        )
        compile_cmd.extend(
            [
                f"-L{lib_path.parent}",
                "-lopenlbm",
                f"-Wl,-rpath,{lib_path.parent}",
            ]
        )
    compile_cmd.extend(["-o", str(exe_path)])

    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile {target_name}:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )

    run = run_native_binary(exe_path)
    assert run.returncode == 0, (
        f"{target_name} binary failed:\nstderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )
    assert expected_stdout in run.stdout
    return run
