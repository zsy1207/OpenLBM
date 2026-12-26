"""Unit tests for the shared session-scoped CMake build helper in tests/conftest.py."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from _native_helpers import configure_cmake, find_ctest_binary, run_cpp_ctest_target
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


class _FakeSessionCMakeBuild:
    def __init__(self, built_exe: Path) -> None:
        self.built_exe = built_exe
        self.requested_targets: list[str] = []

    def build_ctest_target(self, target_name: str) -> Path:
        self.requested_targets.append(target_name)
        return self.built_exe


def test_run_cpp_ctest_target_runs_prebuilt_and_static_binaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prebuilt primary and optional static CTest binaries execute before any fallback."""
    primary_bin = tmp_path / "cpp_api_compat_test"
    static_bin = tmp_path / "cpp_api_compat_test_static"
    executed: list[Path] = []

    def fake_find(target_name: str, build_dir: Path | None = None) -> Path | None:
        assert build_dir is None
        return {
            "cpp_api_compat_test": primary_bin,
            "cpp_api_compat_test_static": static_bin,
        }.get(target_name)

    def fake_run_native(exe_path: Path, *, timeout: float = 30) -> subprocess.CompletedProcess[str]:
        executed.append(exe_path)
        return subprocess.CompletedProcess([str(exe_path)], 0, stdout="OK marker\n", stderr="")

    monkeypatch.setattr("_native_helpers.find_ctest_binary", fake_find)
    monkeypatch.setattr("_native_helpers.run_native_binary", fake_run_native)

    cmake_helper = _FakeSessionCMakeBuild(tmp_path / "unused")
    run = run_cpp_ctest_target(
        "cpp_api_compat_test",
        tmp_path / "cpp_api_compat_test.cpp",
        "OK marker",
        tmp_path,
        cmake_helper,
        static_target_name="cpp_api_compat_test_static",
    )
    assert run.returncode == 0
    assert executed == [primary_bin, static_bin]
    assert cmake_helper.requested_targets == []

    # When static binary is absent, only the primary prebuilt binary runs.
    executed.clear()
    monkeypatch.setattr(
        "_native_helpers.find_ctest_binary",
        lambda name, build_dir=None: primary_bin if name == "cpp_api_compat_test" else None,
    )
    run_cpp_ctest_target(
        "cpp_api_compat_test",
        tmp_path / "cpp_api_compat_test.cpp",
        "OK marker",
        tmp_path,
        cmake_helper,
        static_target_name="cpp_api_compat_test_static",
    )
    assert executed == [primary_bin]


def test_run_cpp_ctest_target_windows_uses_session_cmake_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Windows without prebuilt binaries, build and run via session_cmake_build."""
    built_exe = tmp_path / "cpp_grid_validation_test.exe"
    executed: list[Path] = []

    monkeypatch.setattr("_native_helpers.find_ctest_binary", lambda name, build_dir=None: None)
    monkeypatch.setattr("_native_helpers.sys.platform", "win32")
    monkeypatch.setattr(
        "_native_helpers.run_native_binary",
        lambda exe_path, *, timeout=30: (
            executed.append(exe_path)
            or subprocess.CompletedProcess([str(exe_path)], 0, stdout="WIN OK\n", stderr="")
        ),
    )

    cmake_helper = _FakeSessionCMakeBuild(built_exe)
    run_cpp_ctest_target(
        "cpp_grid_validation_test",
        tmp_path / "cpp_grid_validation_test.cpp",
        "WIN OK",
        tmp_path,
        cmake_helper,
    )
    assert cmake_helper.requested_targets == ["cpp_grid_validation_test"]
    assert executed == [built_exe]


def test_run_cpp_ctest_target_posix_respects_cxx_and_compile_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On POSIX, CXX env var, include_dirs, extra_compile_flags, and link_openlbm are honored."""
    fake_lib = tmp_path / "lib" / "libopenlbm.so"
    fake_lib.parent.mkdir(parents=True, exist_ok=True)
    fake_lib.write_text("stub", encoding="utf-8")

    compile_cmds: list[list[str]] = []
    executed: list[Path] = []

    monkeypatch.setattr("_native_helpers.find_ctest_binary", lambda name, build_dir=None: None)
    monkeypatch.setattr("_native_helpers.sys.platform", "linux")
    monkeypatch.setenv("CXX", "clang++")
    monkeypatch.setattr(
        "_native_helpers.shutil.which",
        lambda name: "/usr/bin/clang++" if name == "clang++" else None,
    )
    monkeypatch.setattr("openlbm.find_library", lambda: fake_lib)

    def fake_subprocess_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        compile_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr("_native_helpers.subprocess.run", fake_subprocess_run)
    monkeypatch.setattr(
        "_native_helpers.run_native_binary",
        lambda exe_path, *, timeout=30: (
            executed.append(exe_path)
            or subprocess.CompletedProcess([str(exe_path)], 0, stdout="PASS\n", stderr="")
        ),
    )

    cmake_helper = _FakeSessionCMakeBuild(tmp_path / "unused")
    src = tmp_path / "sample_test.cpp"
    run_cpp_ctest_target(
        "sample_test",
        src,
        "PASS",
        tmp_path,
        cmake_helper,
        extra_compile_flags=("-O2",),
        link_openlbm=True,
    )
    assert cmake_helper.requested_targets == []
    assert executed == [tmp_path / "sample_test"]
    assert compile_cmds[0][0] == "clang++"
    assert "-std=c++20" in compile_cmds[0]
    assert "-O2" in compile_cmds[0]
    assert "-lopenlbm" in compile_cmds[0]
    assert f"-L{fake_lib.resolve().parent}" in compile_cmds[0]
    assert f"-Wl,-rpath,{fake_lib.resolve().parent}" in compile_cmds[0]

    # Standalone target without libopenlbm linking and with custom include dirs.
    compile_cmds.clear()
    executed.clear()
    inc_a = tmp_path / "inc_a"
    inc_b = tmp_path / "inc_b"
    run_cpp_ctest_target(
        "standalone_test",
        src,
        "PASS",
        tmp_path,
        cmake_helper,
        include_dirs=(inc_a, inc_b),
        extra_compile_flags=("-pthread",),
        link_openlbm=False,
    )
    assert executed == [tmp_path / "standalone_test"]
    assert "-pthread" in compile_cmds[0]
    assert f"-I{inc_a}" in compile_cmds[0]
    assert f"-I{inc_b}" in compile_cmds[0]
    assert "-lopenlbm" not in compile_cmds[0]


def test_run_cpp_ctest_target_posix_falls_back_to_cmake_when_cxx_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On POSIX, fall back to session_cmake_build when CXX is absent and cmake is available."""
    built_exe = tmp_path / "cpp_split_dense_test"
    executed: list[Path] = []

    monkeypatch.setattr("_native_helpers.find_ctest_binary", lambda name, build_dir=None: None)
    monkeypatch.setattr("_native_helpers.sys.platform", "linux")
    monkeypatch.setenv("CXX", "missing-cxx")
    monkeypatch.setattr(
        "_native_helpers.shutil.which",
        lambda name: "/usr/bin/cmake" if name == "cmake" else None,
    )
    monkeypatch.setattr(
        "_native_helpers.run_native_binary",
        lambda exe_path, *, timeout=30: (
            executed.append(exe_path)
            or subprocess.CompletedProcess([str(exe_path)], 0, stdout="CMAKE OK\n", stderr="")
        ),
    )

    cmake_helper = _FakeSessionCMakeBuild(built_exe)
    run_cpp_ctest_target(
        "cpp_split_dense_test",
        tmp_path / "cpp_split_dense_test.cpp",
        "CMAKE OK",
        tmp_path,
        cmake_helper,
        link_openlbm=False,
    )
    assert cmake_helper.requested_targets == ["cpp_split_dense_test"]
    assert executed == [built_exe]


def test_run_cpp_ctest_target_posix_skips_when_neither_cxx_nor_cmake_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On POSIX, skip cleanly when neither CXX nor cmake is available on PATH."""
    monkeypatch.setattr("_native_helpers.find_ctest_binary", lambda name, build_dir=None: None)
    monkeypatch.setattr("_native_helpers.sys.platform", "linux")
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr("_native_helpers.shutil.which", lambda name: None)

    cmake_helper = _FakeSessionCMakeBuild(tmp_path / "unused")
    with pytest.raises(pytest.skip.Exception, match="g\\+\\+"):
        run_cpp_ctest_target(
            "cpp_grid_validation_test",
            tmp_path / "cpp_grid_validation_test.cpp",
            "OK",
            tmp_path,
            cmake_helper,
        )
    assert cmake_helper.requested_targets == []
