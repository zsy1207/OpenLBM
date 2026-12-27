"""Shared CTest binary discovery, native execution, and CMake subprocess helpers."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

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


def run_native_binary(
    exe_path: Path,
    *,
    env_overrides: Mapping[str, str | None] | None = None,
    timeout: float = 30,
) -> subprocess.CompletedProcess[str]:
    """Run a native test executable with Windows DLL search directories on ``PATH``."""
    env = dict(os.environ)
    if env_overrides:
        for key, value in env_overrides.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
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


_DEFAULT_CXX_CANDIDATES: tuple[str, ...] = ("g++", "clang++", "c++")


def _resolve_cxx_compiler() -> str:
    """Resolve a C++ compiler from ``CXX`` or fall back to ``g++``, ``clang++``, ``c++``."""
    env_cxx = os.environ.get("CXX", "").strip()
    if env_cxx:
        resolved = shutil.which(env_cxx)
        if resolved is None:
            pytest.skip(f"C++ compiler '{env_cxx}' not available on PATH")
        return resolved

    for candidate in _DEFAULT_CXX_CANDIDATES:
        resolved = shutil.which(candidate)
        if resolved is not None:
            return resolved
    pytest.skip("No C++ compiler found on PATH (tried g++, clang++, c++)")


def compile_inline_cpp_harness(
    name: str,
    source: str,
    tmp_path: Path,
    *,
    platform: Literal["linux", "posix"] | None = None,
    platform_skip_reason: str | None = None,
    include_dirs: Sequence[Path] | None = None,
    extra_sources: Mapping[str, str] | Sequence[Path] = (),
    extra_compile_flags: Sequence[str] = (),
    extra_link_flags: Sequence[str] = (),
    warnings_as_errors: bool = True,
    link_openlbm: bool = True,
) -> Path:
    """Write inline C++20 test source(s) to ``tmp_path`` and compile an executable."""
    if platform == "linux":
        if not sys.platform.startswith("linux"):
            pytest.skip(platform_skip_reason or f"{name} requires Linux")
    elif platform == "posix":
        if sys.platform == "win32":
            pytest.skip(platform_skip_reason or f"{name} requires POSIX")
    elif platform is not None:
        raise ValueError(f"Unsupported platform guard: {platform!r}")

    cxx = _resolve_cxx_compiler()

    cpp_src = tmp_path / f"{name}.cpp"
    cpp_src.write_text(source, encoding="utf-8")
    sources: list[Path] = [cpp_src]
    if isinstance(extra_sources, Mapping):
        for filename, extra_content in extra_sources.items():
            extra_path = tmp_path / filename
            extra_path.write_text(extra_content, encoding="utf-8")
            sources.append(extra_path)
    else:
        sources.extend(Path(src) for src in extra_sources)

    resolved_include_dirs = (
        (REPO_ROOT / "cpp" / "include",) if include_dirs is None else tuple(include_dirs)
    )
    exe_path = tmp_path / name
    compile_cmd = [
        cxx,
        "-std=c++20",
        *extra_compile_flags,
        *(("-Wall", "-Wextra", "-Werror") if warnings_as_errors else ()),
        *(f"-I{inc}" for inc in resolved_include_dirs),
        *(str(src) for src in sources),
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
    compile_cmd.extend(extra_link_flags)
    compile_cmd.extend(["-o", str(exe_path)])

    comp = subprocess.run(compile_cmd, check=False, capture_output=True, text=True)
    assert comp.returncode == 0, (
        f"Failed to compile {name}:\n"
        f"cmd: {' '.join(compile_cmd)}\n"
        f"stderr:\n{comp.stderr}\n"
        f"stdout:\n{comp.stdout}"
    )
    return exe_path


def run_inline_cpp_harness(
    name_or_exe: str | Path,
    source: str | None = None,
    tmp_path: Path | None = None,
    *,
    platform: Literal["linux", "posix"] | None = None,
    platform_skip_reason: str | None = None,
    include_dirs: Sequence[Path] | None = None,
    extra_sources: Mapping[str, str] | Sequence[Path] = (),
    extra_compile_flags: Sequence[str] = (),
    extra_link_flags: Sequence[str] = (),
    warnings_as_errors: bool = True,
    link_openlbm: bool = True,
    env_overrides: Mapping[str, str | None] | None = None,
    timeout: float = 30,
    expected_stdout: str | None = None,
    skip_returncodes: Mapping[int, str] | None = None,
    failure_context: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a compiled inline C++20 binary, or compile and run inline source in one call."""
    if isinstance(name_or_exe, Path):
        exe_path = name_or_exe
    else:
        if source is None or tmp_path is None:
            raise ValueError(
                "source and tmp_path are required when compiling an inline C++ harness"
            )
        exe_path = compile_inline_cpp_harness(
            name_or_exe,
            source,
            tmp_path,
            platform=platform,
            platform_skip_reason=platform_skip_reason,
            include_dirs=include_dirs,
            extra_sources=extra_sources,
            extra_compile_flags=extra_compile_flags,
            extra_link_flags=extra_link_flags,
            warnings_as_errors=warnings_as_errors,
            link_openlbm=link_openlbm,
        )

    run = run_native_binary(exe_path, env_overrides=env_overrides, timeout=timeout)
    if skip_returncodes is not None and run.returncode in skip_returncodes:
        pytest.skip(skip_returncodes[run.returncode])
    label = failure_context or f"{exe_path.name} binary failed"
    assert run.returncode == 0, (
        f"{label} (rc={run.returncode}):\nstderr:\n{run.stderr}\nstdout:\n{run.stdout}"
    )
    if expected_stdout is not None:
        assert expected_stdout in run.stdout, (
            f"{label}: expected {expected_stdout!r} in stdout:\n{run.stdout}"
        )
    return run


def configure_cmake(cmake: str, src: Path, build: Path, *args: str) -> None:
    """Run ``cmake -S <src> -B <build> *args`` and assert zero exit status."""
    proc = subprocess.run(
        [cmake, "-S", str(src), "-B", str(build), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"CMake configure failed:\n{proc.stdout}\n{proc.stderr}"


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
