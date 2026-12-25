"""Unit tests for the shared session-scoped CMake build helper in tests/conftest.py."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from _native_helpers import configure_cmake, find_ctest_binary
from conftest import SessionCMakeBuild
from conftest import configure_cmake as conftest_configure_cmake
from conftest import find_ctest_binary as conftest_find_ctest_binary


def test_session_cmake_build_uses_shared_native_helpers() -> None:
    """SessionCMakeBuild reuses discovery and configure helpers from _native_helpers."""
    assert conftest_find_ctest_binary is find_ctest_binary
    assert conftest_configure_cmake is configure_cmake


def test_session_cmake_build_configures_once_and_forwards_launchers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SessionCMakeBuild configures CMake once, forwards compiler launchers, and caches built targets."""
    build_dir = tmp_path / "session_build"
    helper = SessionCMakeBuild(build_dir)

    monkeypatch.setenv("CMAKE_C_COMPILER_LAUNCHER", "sccache")
    monkeypatch.setenv("CMAKE_CXX_COMPILER_LAUNCHER", "sccache")
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/cmake" if name == "cmake" else None)

    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(list(cmd))
        if "--build" in cmd:
            target_idx = cmd.index("--target") + 1
            for tok in cmd[target_idx:]:
                if tok.startswith("-"):
                    break
                if tok not in {"openlbm", "openlbm_static"}:
                    exe = build_dir / (f"{tok}.exe" if tok.endswith(".exe") else tok)
                    exe.parent.mkdir(parents=True, exist_ok=True)
                    exe.write_text("stub", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("subprocess.run", fake_run)

    # First target triggers one configure + one build
    monkeypatch.setattr("conftest.find_ctest_binary", lambda name, build_dir=None: build_dir / name)
    exe1 = helper.build_ctest_target("cpp_api_compat_test")
    assert exe1 == build_dir / "cpp_api_compat_test"

    # Second target reuses the configured build dir without re-configuring
    exe2 = helper.build_ctest_target("c_abi_v01_compat_test")
    assert exe2 == build_dir / "c_abi_v01_compat_test"

    # Re-requesting an already built target does not invoke cmake --build again
    exe1_again = helper.build_ctest_target("cpp_api_compat_test")
    assert exe1_again == exe1

    # Requesting installable libraries reuses the same session build dir
    lib_dir = helper.ensure_installable_libraries()
    assert lib_dir == build_dir

    configure_cmds = [c for c in recorded_cmds if "-S" in c and "-B" in c]
    build_cmds = [c for c in recorded_cmds if "--build" in c]
    assert len(configure_cmds) == 1
    assert "-DBUILD_TESTING=ON" in configure_cmds[0]
    assert "-DOPENLBM_BUILD_STATIC=ON" in configure_cmds[0]
    assert "-DCMAKE_C_COMPILER_LAUNCHER=sccache" in configure_cmds[0]
    assert "-DCMAKE_CXX_COMPILER_LAUNCHER=sccache" in configure_cmds[0]
    assert len(build_cmds) == 3
    assert build_cmds[2][
        build_cmds[2].index("--target") + 1 : build_cmds[2].index("--parallel")
    ] == [
        "openlbm",
        "openlbm_static",
    ]
