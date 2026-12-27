"""Tests for cross-platform shared-library discovery, Windows DLL loading, and C ABI exports."""

from __future__ import annotations

import ast
import ctypes
import ctypes.util
import os
import re
import sys
import sysconfig
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import openlbm.core as core
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPORT_HEADER = REPO_ROOT / "cpp" / "include" / "openlbm" / "export.hpp"
C_API_HEADER = REPO_ROOT / "cpp" / "include" / "openlbm" / "c_api.hpp"


def _make_fake_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Create a fake repo_root/python/openlbm/core.py layout and return (repo_root, pkg_dir)."""
    pkg_dir = tmp_path / "python" / "openlbm"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    fake_core = pkg_dir / "core.py"
    fake_core.write_text("# fake core.py for testing\n", encoding="utf-8")
    for marker in ("pyproject.toml", "CMakeLists.txt", "cpp/src/c_api.cpp"):
        path = tmp_path / marker
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return tmp_path, pkg_dir


def _touch_with_mtime(path: Path, mtime_ns: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake-lib")
    os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def test_c_api_header_defines_openlbm_c_api_and_annotates_all_functions() -> None:
    export_text = EXPORT_HEADER.read_text(encoding="utf-8")
    assert "#ifndef OPENLBM_API" in export_text
    assert "OPENLBM_STATIC" in export_text
    assert "__declspec(dllexport)" in export_text
    assert "__declspec(dllimport)" in export_text
    assert '__attribute__((visibility("default")))' in export_text
    assert "OPENLBM_EXPORTS" in export_text
    assert "OPENLBM_BUILD_DLL" in export_text
    wheel_branch, separator, ordinary_branch = export_text.partition("#else\n#ifndef OPENLBM_API")
    assert separator
    assert "#if defined(OPENLBM_WHEEL_C_ABI_ONLY)" in wheel_branch
    assert "#define OPENLBM_API\n" in wheel_branch
    assert "#define OPENLBM_C_API __declspec(dllexport)" in wheel_branch
    assert "#define OPENLBM_C_API OPENLBM_API" in ordinary_branch
    text = C_API_HEADER.read_text(encoding="utf-8")
    assert '#include "openlbm/export.hpp"' in text

    # Find all function declarations starting with a return type and openlbm_*
    all_decls = re.findall(
        r"^[ \t]*(?:OPENLBM_(?:C_)?API[ \t]+)?(?:const[ \t]+)?[A-Za-z_][A-Za-z0-9_* \t]*(?:\n[ \t]*)?\b(openlbm_[a-z0-9_]+)\s*\(",
        text,
        flags=re.MULTILINE,
    )
    annotated_decls = re.findall(
        r"^[ \t]*OPENLBM_C_API[ \t]+(?:const[ \t]+)?[A-Za-z_][A-Za-z0-9_* \t]*(?:\n[ \t]*)?\b(openlbm_[a-z0-9_]+)\s*\(",
        text,
        flags=re.MULTILINE,
    )

    assert len(all_decls) == 62, (
        f"Expected 62 C API declarations, found {len(all_decls)}: {all_decls}"
    )
    assert len(set(all_decls)) == 62
    # Verify exact 61 -> 62 additive C ABI export inventory transition
    from test_windows_wheel_runtime_proof import (
        EXPECTED_C_EXPORTS,
        EXPECTED_C_EXPORTS_PRE_GRID_SIZING,
    )

    assert len(EXPECTED_C_EXPORTS_PRE_GRID_SIZING) == 61
    assert set(all_decls) == EXPECTED_C_EXPORTS
    assert set(all_decls) - EXPECTED_C_EXPORTS_PRE_GRID_SIZING == {"openlbm_get_grid_sizing_mode"}
    for expected_fn in (
        "openlbm_avx2_analysis_packed_enabled",
        "openlbm_avx2_analysis_panels_enabled",
        "openlbm_experimental_weak_ft_damping_profiles",
        "openlbm_default_config_v2",
        "openlbm_create_v2",
        "openlbm_create_v2_transient",
        "openlbm_set_precond_max_bytes",
        "openlbm_get_precond_max_bytes",
        "openlbm_get_vertical_grid",
        "openlbm_get_num_threads",
        "openlbm_get_hdiff_momentum_mode",
        "openlbm_get_grid_sizing_mode",
        "openlbm_get_config_v2",
        "openlbm_is_grid_quadratic",
        "openlbm_is_transient_only",
        "openlbm_is_basic_state_rest",
        "openlbm_set_basic_state_grid_ex",
        "openlbm_set_basic_state_grid_checked",
        "openlbm_prepare_basic_state_grid_checked",
        "openlbm_commit_prepared_basic_state",
        "openlbm_free_prepared_basic_state",
        "openlbm_truncate_basic_state",
        "openlbm_supports_solver_type",
        "openlbm_solve_steady_spec_ex",
        "openlbm_solve_steady_grid_ex",
        "openlbm_solve_steady_spec_with_norm",
        "openlbm_solve_steady_grid_with_norm",
        "openlbm_compute_residual_diagnostics",
        "openlbm_integrate_skips_null_info",
        "openlbm_integrate_spec_ex",
        "openlbm_integrate_grid_ex",
        "openlbm_integrate_grid_from_state_ex",
    ):
        assert expected_fn in annotated_decls
    assert "openlbm_get_last_solve_info" not in all_decls
    assert annotated_decls == all_decls, (
        f"Unannotated C API declarations: {sorted(set(all_decls) - set(annotated_decls))}"
    )


def test_find_library_linux_resolution_and_mtime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo_root, pkg_dir = _make_fake_repo(tmp_path)
    monkeypatch.delenv("OPENLBM_LIB", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(core, "__file__", str(pkg_dir / "core.py"))
    monkeypatch.setattr(ctypes.util, "find_library", lambda _name: None)

    older = _touch_with_mtime(pkg_dir / "libopenlbm.so", 1_000_000_000)
    newer = _touch_with_mtime(repo_root / "build" / "libopenlbm.so", 2_000_000_000)

    assert core.find_library() == newer

    # Make pkg_dir copy newer and verify newest-mtime wins
    os.utime(older, ns=(3_000_000_000, 3_000_000_000))
    assert core.find_library() == older


def test_find_library_windows_filenames_and_multiconfig_dirs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo_root, pkg_dir = _make_fake_repo(tmp_path)
    monkeypatch.delenv("OPENLBM_LIB", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(core, "__file__", str(pkg_dir / "core.py"))
    monkeypatch.setattr(ctypes.util, "find_library", lambda _name: None)

    # Multi-config build/Release/openlbm.dll is discovered
    release_dll = _touch_with_mtime(repo_root / "build" / "Release" / "openlbm.dll", 1_000_000_000)
    assert core.find_library() == release_dll

    # Newer libopenlbm.dll in package dir wins by mtime
    pkg_dll = _touch_with_mtime(pkg_dir / "libopenlbm.dll", 2_000_000_000)
    assert core.find_library() == pkg_dll

    # Newer cpp/build/Debug/openlbm.dll wins by mtime
    cpp_debug_dll = _touch_with_mtime(
        repo_root / "cpp" / "build" / "Debug" / "openlbm.dll", 3_000_000_000
    )
    assert core.find_library() == cpp_debug_dll

    # Linux .so files are ignored on Windows
    _touch_with_mtime(repo_root / "build" / "libopenlbm.so", 9_000_000_000)
    assert core.find_library() == cpp_debug_dll


def test_find_library_scikit_build_editable_redirect_and_platlib_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _repo_root, pkg_dir = _make_fake_repo(tmp_path)
    redirect_dir = tmp_path / "skbuild_editable" / "openlbm"
    platlib_dir = tmp_path / "site-packages"

    monkeypatch.delenv("OPENLBM_LIB", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(core, "__file__", str(pkg_dir / "core.py"))
    monkeypatch.setattr(ctypes.util, "find_library", lambda _name: None)
    monkeypatch.setattr(
        sysconfig,
        "get_path",
        lambda key: str(platlib_dir) if key in ("platlib", "purelib") else None,
    )

    # 1. scikit-build-core editable redirect path in openlbm.__path__
    fake_pkg = SimpleNamespace(__path__=[str(pkg_dir), str(redirect_dir)])
    monkeypatch.setitem(sys.modules, "openlbm", fake_pkg)
    redirect_so = _touch_with_mtime(redirect_dir / "libopenlbm.so", 2_000_000_000)
    assert core.find_library() == redirect_so

    # 2. Fallback to sysconfig platlib/purelib when no local/editable copy exists
    redirect_so.unlink()
    installed_so = _touch_with_mtime(platlib_dir / "openlbm" / "libopenlbm.so", 1_000_000_000)
    assert core.find_library() == installed_so


@pytest.mark.parametrize(
    ("platform", "libname"), [("linux", "libopenlbm.so"), ("win32", "openlbm.dll")]
)
def test_installed_wheel_ignores_newer_sibling_build_and_extra_package_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, platform: str, libname: str
) -> None:
    root = tmp_path / "venv"
    pkg_dir = root / "site-packages" / "openlbm"
    sibling_dir = root / "build"
    redirect_dir = tmp_path / "unrelated" / "openlbm"
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(core, "__file__", str(pkg_dir / "core.py"))
    monkeypatch.delenv("OPENLBM_LIB", raising=False)
    monkeypatch.setattr(ctypes.util, "find_library", lambda _name: None)
    monkeypatch.setattr(sysconfig, "get_path", lambda _key: None)
    monkeypatch.setitem(
        sys.modules,
        "openlbm",
        SimpleNamespace(
            __path__=[str(pkg_dir), str(redirect_dir)],
        ),
    )
    original_exists = Path.exists

    def no_host_library(path: Path) -> bool:
        if path.parent in (Path("/usr/local/lib"), Path("/usr/lib")):
            return False
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", no_host_library)
    bundle = _touch_with_mtime(pkg_dir / libname, 1_000_000_000)
    sibling = _touch_with_mtime(sibling_dir / libname, 2_000_000_000)
    _touch_with_mtime(redirect_dir / libname, 3_000_000_000)
    assert core.find_library() == bundle

    monkeypatch.setenv("OPENLBM_LIB", str(sibling))
    assert core.find_library() == sibling
    monkeypatch.delenv("OPENLBM_LIB")
    bundle.unlink()
    with pytest.raises(FileNotFoundError) as exc:
        core.find_library()
    assert sibling not in _extract_searched_paths(str(exc.value))


def test_python_layout_alone_does_not_enable_source_build_search(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root, pkg_dir = _make_fake_repo(tmp_path)
    (root / "CMakeLists.txt").unlink()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(core, "__file__", str(pkg_dir / "core.py"))
    monkeypatch.delenv("OPENLBM_LIB", raising=False)
    bundle = _touch_with_mtime(pkg_dir / "libopenlbm.so", 1_000_000_000)
    _touch_with_mtime(root / "build" / "libopenlbm.so", 2_000_000_000)
    assert core.find_library() == bundle


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_find_library_env_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, platform: str
) -> None:
    repo_root, pkg_dir = _make_fake_repo(tmp_path)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(core, "__file__", str(pkg_dir / "core.py"))

    # Even if a newer local library exists, OPENLBM_LIB takes precedence
    _touch_with_mtime(
        repo_root / "build" / ("openlbm.dll" if platform == "win32" else "libopenlbm.so"),
        9_000_000_000,
    )
    custom = _touch_with_mtime(tmp_path / "custom" / "my_openlbm.bin", 1_000_000_000)
    monkeypatch.setenv("OPENLBM_LIB", str(custom))
    assert core.find_library() == custom

    # Non-existent OPENLBM_LIB raises FileNotFoundError
    missing = tmp_path / "custom" / "does_not_exist.dll"
    monkeypatch.setenv("OPENLBM_LIB", str(missing))
    with pytest.raises(FileNotFoundError, match="OPENLBM_LIB points to non-existent file"):
        core.find_library()


def _extract_searched_paths(message: str) -> list[Path]:
    """Parse the ``Searched: [...]`` path list from a ``find_library()`` error message."""
    _, searched_repr = message.split("Searched: ", 1)
    return [Path(item) for item in ast.literal_eval(searched_repr)]


def test_find_library_not_found_error_is_platform_accurate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _repo_root, pkg_dir = _make_fake_repo(tmp_path)
    empty_site = tmp_path / "empty_site"
    monkeypatch.delenv("OPENLBM_LIB", raising=False)
    monkeypatch.setattr(core, "__file__", str(pkg_dir / "core.py"))
    monkeypatch.setattr(ctypes.util, "find_library", lambda _name: None)
    monkeypatch.setattr(sysconfig, "get_path", lambda _key: str(empty_site))

    posix_usr_local = Path("/usr/local/lib")
    posix_usr_lib = Path("/usr/lib")

    # Windows error mentions openlbm.dll and libopenlbm.dll, and excludes POSIX system dirs
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(FileNotFoundError) as win_exc:
        core.find_library()
    win_msg = str(win_exc.value)
    win_searched = _extract_searched_paths(win_msg)
    win_parents = {p.parent for p in win_searched}
    assert "openlbm.dll" in win_msg
    assert "libopenlbm.dll" in win_msg
    assert "Release" in win_msg
    assert posix_usr_local not in win_parents
    assert posix_usr_lib not in win_parents

    # Linux error mentions libopenlbm.so and includes POSIX system paths
    monkeypatch.setattr(sys, "platform", "linux")
    original_exists = Path.exists

    def _no_system_openlbm(self: Path) -> bool:
        if self in {posix_usr_local / "libopenlbm.so", posix_usr_lib / "libopenlbm.so"}:
            return False
        return original_exists(self)

    monkeypatch.setattr(Path, "exists", _no_system_openlbm)
    with pytest.raises(FileNotFoundError) as linux_exc:
        core.find_library()
    linux_msg = str(linux_exc.value)
    linux_searched = _extract_searched_paths(linux_msg)
    assert "libopenlbm.so" in linux_msg
    assert posix_usr_local / "libopenlbm.so" in linux_searched
    assert posix_usr_lib / "libopenlbm.so" in linux_searched
    assert "openlbm.dll" not in linux_msg


def test_find_library_ctypes_util_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _repo_root, pkg_dir = _make_fake_repo(tmp_path)
    empty_site = tmp_path / "empty_site"
    monkeypatch.delenv("OPENLBM_LIB", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(core, "__file__", str(pkg_dir / "core.py"))
    monkeypatch.setattr(sysconfig, "get_path", lambda _key: str(empty_site))
    monkeypatch.setattr(
        ctypes.util,
        "find_library",
        lambda name: "C:/System/openlbm.dll" if name == "openlbm" else None,
    )

    assert core.find_library() == Path("C:/System/openlbm.dll")


def test_openlbmlib_windows_registers_and_closes_dll_directory_around_cdll(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo_root, pkg_dir = _make_fake_repo(tmp_path)
    dll_path = _touch_with_mtime(repo_root / "build" / "Release" / "openlbm.dll", 1_000_000_000)

    monkeypatch.delenv("OPENLBM_LIB", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(core, "__file__", str(pkg_dir / "core.py"))

    events: list[tuple[str, str]] = []
    fake_cdll = MagicMock(name="cdll_instance")

    class _FakeDllDirHandle:
        def __init__(self, directory: str) -> None:
            self.directory = directory

        def close(self) -> None:
            events.append(("close", self.directory))

    def fake_add_dll_directory(directory: str) -> object:
        events.append(("add_dll_directory", directory))
        return _FakeDllDirHandle(directory)

    def fake_cdll_ctor(path_str: str) -> object:
        events.append(("CDLL", path_str))
        return fake_cdll

    monkeypatch.setattr(os, "add_dll_directory", fake_add_dll_directory, raising=False)
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll_ctor)

    wrapper = core.OpenLBMLib()

    expected_dir = str(dll_path.resolve().parent)
    assert wrapper.path == dll_path
    assert wrapper.lib is fake_cdll
    assert events == [
        ("add_dll_directory", expected_dir),
        ("CDLL", str(dll_path)),
        ("close", expected_dir),
    ]


def test_openlbmlib_windows_repeated_explicit_loads_close_every_dll_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dll_path = _touch_with_mtime(tmp_path / "explicit" / "openlbm.dll", 1_000_000_000)
    monkeypatch.setattr(sys, "platform", "win32")

    opened = 0
    closed = 0

    class _CountingHandle:
        def close(self) -> None:
            nonlocal closed
            closed += 1

    def fake_add_dll_directory(_directory: str) -> object:
        nonlocal opened
        opened += 1
        return _CountingHandle()

    monkeypatch.setattr(os, "add_dll_directory", fake_add_dll_directory, raising=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: MagicMock(name="cdll_instance"))

    for _ in range(20):
        wrapper = core.OpenLBMLib(dll_path)
        assert wrapper.path == dll_path

    assert opened == 20
    assert closed == 20


@pytest.mark.parametrize("use_wrapper", [False, True])
def test_load_library_windows_closes_dll_handle_on_cdll_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, use_wrapper: bool
) -> None:
    dll_path = _touch_with_mtime(tmp_path / "openlbm.dll", 1_000_000_000)
    monkeypatch.setattr(sys, "platform", "win32")

    events: list[str] = []

    class _FakeHandle:
        def close(self) -> None:
            events.append("close")

    def fake_add_dll_directory(_dir: str) -> object:
        events.append("add")
        return _FakeHandle()

    def failing_cdll(_path_str: str) -> object:
        events.append("CDLL")
        raise OSError("missing dependent DLL")

    monkeypatch.setattr(os, "add_dll_directory", fake_add_dll_directory, raising=False)
    monkeypatch.setattr(ctypes, "CDLL", failing_cdll)

    loader = core.OpenLBMLib if use_wrapper else core.load_library
    with pytest.raises(OSError, match="missing dependent DLL"):
        loader(dll_path)

    assert events == ["add", "CDLL", "close"]


def test_openlbmlib_windows_closes_dll_handle_on_missing_symbol_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dll_path = _touch_with_mtime(tmp_path / "openlbm.dll", 1_000_000_000)
    monkeypatch.setattr(sys, "platform", "win32")

    events: list[str] = []

    class _FakeHandle:
        def close(self) -> None:
            events.append("close")

    class _MissingSymbolCDLL:
        def __getattr__(self, name: str) -> object:
            raise AttributeError(f"function '{name}' not found")

    def fake_add_dll_directory(_dir: str) -> object:
        events.append("add")
        return _FakeHandle()

    def fake_cdll(_path_str: str) -> object:
        events.append("CDLL")
        return _MissingSymbolCDLL()

    monkeypatch.setattr(os, "add_dll_directory", fake_add_dll_directory, raising=False)
    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)

    with pytest.raises(AttributeError, match="openlbm_default_config"):
        core.OpenLBMLib(dll_path)

    assert events == ["add", "CDLL", "close"]


def test_openlbmlib_linux_does_not_call_add_dll_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    so_path = _touch_with_mtime(tmp_path / "libopenlbm.so", 1_000_000_000)
    monkeypatch.setattr(sys, "platform", "linux")

    add_mock = MagicMock(name="add_dll_directory")
    fake_cdll = MagicMock(name="cdll_instance")
    monkeypatch.setattr(os, "add_dll_directory", add_mock, raising=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: fake_cdll)

    wrapper = core.OpenLBMLib(so_path)

    assert wrapper.path == so_path
    assert wrapper.lib is fake_cdll
    add_mock.assert_not_called()


def test_openlbmlib_feature_detects_missing_ex_symbols_on_older_library(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Older v0.1 shared libraries lacking openlbm_*_ex symbols load cleanly."""
    so_path = _touch_with_mtime(tmp_path / "libopenlbm.so", 1_000_000_000)
    monkeypatch.setattr(sys, "platform", "linux")

    missing_symbols = {
        "openlbm_solve_steady_spec_ex",
        "openlbm_solve_steady_grid_ex",
        "openlbm_integrate_spec_ex",
        "openlbm_integrate_grid_ex",
    }

    class _LegacyV1CDLL:
        def __init__(self) -> None:
            self._funcs: dict[str, MagicMock] = {}

        def __getattr__(self, name: str) -> object:
            if name in missing_symbols:
                raise AttributeError(f"function '{name}' not found")
            if name not in self._funcs:
                self._funcs[name] = MagicMock(name=name)
            return self._funcs[name]

    legacy_cdll = _LegacyV1CDLL()
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: legacy_cdll)

    wrapper = core.OpenLBMLib(so_path)
    assert wrapper.has_solve_steady_spec_ex is False
    assert wrapper.has_solve_steady_grid_ex is False
    assert wrapper.has_integrate_spec_ex is False
    assert wrapper.has_integrate_grid_ex is False
    assert wrapper.has_solve_info_ex is False


def test_drylbm_fallback_with_v01_library_without_ex_symbols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DryLBM loads and runs grid, solve, and integrate paths against a v0.1 library without *_ex symbols."""
    import numpy as np
    import openlbm.model as model_mod
    from openlbm import DryLBM, SolverType, TimeScheme

    real_core = core.get_lib()
    assert real_core.has_solve_steady_spec_ex is True
    assert real_core.has_solve_steady_grid_ex is True
    assert real_core.has_integrate_spec_ex is True
    assert real_core.has_integrate_grid_ex is True
    assert real_core.has_solve_info_ex is True
    assert real_core.has_solve_steady_spec_with_norm is True
    assert real_core.has_solve_steady_grid_with_norm is True
    assert real_core.has_compute_residual_diagnostics is True

    hidden_symbols = {
        "openlbm_solve_steady_spec_ex",
        "openlbm_solve_steady_grid_ex",
        "openlbm_integrate_spec_ex",
        "openlbm_integrate_grid_ex",
        "openlbm_solve_steady_spec_with_norm",
        "openlbm_solve_steady_grid_with_norm",
        "openlbm_compute_residual_diagnostics",
    }

    class _LegacyLibProxy:
        def __init__(self, wrapped: ctypes.CDLL, hidden: set[str]) -> None:
            self._wrapped = wrapped
            self._hidden = hidden

        def __getattr__(self, name: str) -> object:
            if name in self._hidden:
                raise AttributeError(f"function '{name}' not found")
            return getattr(self._wrapped, name)

    fake_legacy_core = object.__new__(core.OpenLBMLib)
    fake_legacy_core.path = real_core.path
    fake_legacy_core.lib = _LegacyLibProxy(real_core.lib, hidden_symbols)
    fake_legacy_core._bind()
    assert fake_legacy_core.has_solve_steady_spec_ex is False
    assert fake_legacy_core.has_solve_steady_grid_ex is False
    assert fake_legacy_core.has_integrate_spec_ex is False
    assert fake_legacy_core.has_integrate_grid_ex is False
    assert fake_legacy_core.has_solve_info_ex is False
    assert fake_legacy_core.has_solve_steady_spec_with_norm is False
    assert fake_legacy_core.has_solve_steady_grid_with_norm is False
    assert fake_legacy_core.has_compute_residual_diagnostics is False

    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: fake_legacy_core)

    with DryLBM(truncation=3, nlev=2, pi_damping=0.0, num_threads=1) as model:
        # 1. Grid-only and spectral/operator operations work cleanly
        assert model.lat.shape == (model.nlat,)
        assert model.lon.shape == (model.nlon,)
        assert model.sigma.shape == (model.nlev,)
        y0 = model.apply_operator(np.zeros(model.state_size, dtype=np.float64))
        assert np.all(y0 == 0.0)

        # 2. Unsupported energy_scaled requests and compute_residual_diagnostics fail explicitly
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[2 * model.nlev * model.nmodes + 2] = 1e-5
        with pytest.raises(NotImplementedError, match="openlbm_solve_steady_spec_with_norm"):
            model.solve_steady_spec(f_spec, tol=1e-10, max_iter=100, solver=SolverType.GMRES)
        # Capability check must precede eager float(tol) coercion on older libraries
        with pytest.raises(NotImplementedError, match="openlbm_solve_steady_spec_with_norm"):
            model.solve_steady_spec(
                f_spec,
                tol="not-a-number",  # type: ignore[arg-type]
                max_iter=100,
                solver=SolverType.GMRES,
            )
        with pytest.raises(TypeError, match="tol"):
            model.solve_steady_spec(
                f_spec,
                tol="not-a-number",  # type: ignore[arg-type]
                max_iter=100,
                solver=SolverType.GMRES,
                residual_norm="unscaled",
            )
        with pytest.raises(NotImplementedError, match="openlbm_compute_residual_diagnostics"):
            model.compute_residual_diagnostics(f_spec, np.zeros_like(f_spec))

        # Legacy solve_steady_spec path (residual_norm="unscaled"): reports truthful unavailable diagnostics
        x_spec, info_ss = model.solve_steady_spec(
            f_spec, tol=1e-10, max_iter=100, solver=SolverType.GMRES, residual_norm="unscaled"
        )
        assert np.all(np.isfinite(x_spec))
        assert info_ss.converged is True
        assert info_ss.iterations >= 1
        assert info_ss.matvecs >= 1
        assert info_ss.rel_residual < 1e-10
        assert info_ss.residual_norm == "unscaled"
        assert info_ss.unscaled_rel_residual == info_ss.rel_residual
        assert info_ss.unscaled_abs_residual == info_ss.abs_residual
        assert info_ss.scaled_rel_residual is None
        assert info_ss.scaled_abs_residual is None
        assert info_ss.per_variable_residuals is None
        assert info_ss.pinned_converged is None
        assert info_ss.pinned_rel_residual is None
        assert info_ss.pinned_abs_residual is None

        # Incompatible forcing on legacy path also leaves pinned_* and scaled_* as None rather than fabricating
        f_incompat = np.zeros(model.state_size, dtype=np.float64)
        f_incompat[3 * model.nlev * model.nmodes] = 1e-8
        _, info_incompat = model.solve_steady_spec(
            f_incompat, tol=1e-10, max_iter=50, solver=SolverType.GMRES, residual_norm="unscaled"
        )
        assert info_incompat.converged is False
        assert info_incompat.pinned_converged is None
        assert info_incompat.pinned_rel_residual is None
        assert info_incompat.pinned_abs_residual is None
        assert info_incompat.scaled_rel_residual is None

        # 3. Legacy solve_steady (grid) path
        f_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        f_T[0, :, :] = 1e-5 * np.cos(np.deg2rad(model.lat))[:, None]
        with pytest.raises(NotImplementedError, match="openlbm_solve_steady_grid_with_norm"):
            model.solve_steady(forcing_T=f_T, tol=1e-8, max_iter=100, solver=SolverType.GMRES)
        # Capability check must precede eager float(tol) coercion on older libraries
        with pytest.raises(NotImplementedError, match="openlbm_solve_steady_grid_with_norm"):
            model.solve_steady(
                forcing_T=f_T,
                tol="not-a-number",  # type: ignore[arg-type]
                max_iter=100,
                solver=SolverType.GMRES,
            )
        with pytest.raises(TypeError, match="tol"):
            model.solve_steady(
                forcing_T=f_T,
                tol="not-a-number",  # type: ignore[arg-type]
                max_iter=100,
                solver=SolverType.GMRES,
                residual_norm="unscaled",
            )

        res_grid = model.solve_steady(
            forcing_T=f_T, tol=1e-8, max_iter=100, solver=SolverType.GMRES, residual_norm="unscaled"
        )
        info_sg = res_grid["info"]
        assert info_sg.converged is True
        assert info_sg.residual_norm == "unscaled"
        assert info_sg.pinned_converged is None
        assert info_sg.pinned_rel_residual is None
        assert info_sg.pinned_abs_residual is None
        assert info_sg.scaled_rel_residual is None
        assert info_sg.per_variable_residuals is None

        # Metadata extraction omits unavailable pinned_* / scaled_* / per-variable attributes
        attrs = model._extract_result_attrs(res_grid)
        assert "converged" in attrs
        assert "rel_residual" in attrs
        assert attrs["residual_norm"] == "unscaled"
        assert "pinned_converged" not in attrs
        assert "pinned_rel_residual" not in attrs
        assert "pinned_abs_residual" not in attrs
        assert "scaled_rel_residual" not in attrs
        assert "vor_rel_residual" not in attrs

        # 4. Legacy integrate_spec path
        x_int, info_is = model.integrate_spec(
            f_spec=f_spec, dt=600.0, nsteps=3, scheme=TimeScheme.RK4
        )
        assert np.all(np.isfinite(x_int))
        assert info_is.converged is True
        assert info_is.iterations == 3
        assert info_is.pinned_converged is None
        assert info_is.pinned_rel_residual is None
        assert info_is.pinned_abs_residual is None

        # 5. Legacy integrate (grid) path
        res_int = model.integrate(
            forcing_T=f_T, dt=1800.0, nsteps=2, scheme=TimeScheme.SEMI_IMPLICIT
        )
        info_ig = res_int["info"]
        assert info_ig.converged is True
        assert info_ig.iterations == 2
        assert info_ig.pinned_converged is None
        assert info_ig.pinned_rel_residual is None
        assert info_ig.pinned_abs_residual is None

    # 6. Partial Ex availability: hiding solve_steady_spec_ex + with_norm still uses Ex for the other 3 calls
    partial_core = object.__new__(core.OpenLBMLib)
    partial_core.path = real_core.path
    partial_core.lib = _LegacyLibProxy(
        real_core.lib,
        {
            "openlbm_solve_steady_spec_ex",
            "openlbm_solve_steady_spec_with_norm",
            "openlbm_solve_steady_grid_with_norm",
            "openlbm_compute_residual_diagnostics",
        },
    )
    partial_core._bind()
    assert partial_core.has_solve_steady_spec_ex is False
    assert partial_core.has_solve_steady_grid_ex is True
    assert partial_core.has_integrate_spec_ex is True
    assert partial_core.has_integrate_grid_ex is True
    assert partial_core.has_solve_info_ex is False
    assert partial_core.has_solve_steady_spec_with_norm is False
    assert partial_core.has_solve_steady_grid_with_norm is False
    assert partial_core.has_compute_residual_diagnostics is False

    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: partial_core)
    with DryLBM(truncation=3, nlev=2, pi_damping=0.0, num_threads=1) as model:
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[2 * model.nlev * model.nmodes + 2] = 1e-5
        _, info_legacy_spec = model.solve_steady_spec(
            f_spec, tol=1e-10, max_iter=100, residual_norm="unscaled"
        )
        assert info_legacy_spec.pinned_converged is None
        assert info_legacy_spec.scaled_rel_residual is None
        _, info_ex_int = model.integrate_spec(
            f_spec=f_spec, dt=600.0, nsteps=2, scheme=TimeScheme.RK4
        )
        assert info_ex_int.pinned_converged is True
        assert info_ex_int.pinned_rel_residual is not None
        assert info_ex_int.pinned_abs_residual is not None
        f_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        f_T[0, :, :] = 1e-5 * np.cos(np.deg2rad(model.lat))[:, None]
        res_ex_grid = model.integrate(
            forcing_T=f_T, dt=1800.0, nsteps=2, scheme=TimeScheme.SEMI_IMPLICIT
        )
        assert res_ex_grid["info"].pinned_converged is True
        assert res_ex_grid["info"].pinned_rel_residual is not None
        assert res_ex_grid["info"].pinned_abs_residual is not None

    # 7. Diagnostics available alongside fallback steady-spec tiers (_ex and v0.1)
    for hidden_steady in (
        {"openlbm_solve_steady_spec_with_norm"},
        {"openlbm_solve_steady_spec_with_norm", "openlbm_solve_steady_spec_ex"},
    ):
        diag_core = object.__new__(core.OpenLBMLib)
        diag_core.path = real_core.path
        diag_core.lib = _LegacyLibProxy(real_core.lib, hidden_steady)
        diag_core._bind()
        assert diag_core.has_solve_steady_spec_with_norm is False
        assert diag_core.has_compute_residual_diagnostics is True
        monkeypatch.setattr(model_mod, "get_lib", lambda _path=None, _c=diag_core: _c)
        with DryLBM(truncation=3, nlev=2, pi_damping=0.0, num_threads=1) as model:
            f_spec = np.zeros(model.state_size, dtype=np.float64)
            f_spec[2 * model.nlev * model.nmodes + 2] = 1e-5
            _, info_fb = model.solve_steady_spec(
                f_spec, tol=1e-10, max_iter=100, residual_norm="unscaled"
            )
            assert info_fb.converged is True
            assert info_fb.residual_norm == "unscaled"
            assert info_fb.scaled_rel_residual is not None
            assert info_fb.per_variable_residuals is not None
            expected_pinned = "openlbm_solve_steady_spec_ex" not in hidden_steady
            assert (info_fb.pinned_converged is not None) is expected_pinned

    # 8. Optional solver capability guard (PR #137 compatibility): when core exposes
    # supports_solver_type returning False, reject before norm/int/tol/array validation.
    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: fake_legacy_core)
    monkeypatch.setattr(
        fake_legacy_core,
        "supports_solver_type",
        lambda solver_type: int(solver_type) != int(SolverType.BICGSTAB),
        raising=False,
    )
    with DryLBM(truncation=3, nlev=2, pi_damping=0.0, num_threads=1) as model:
        with pytest.raises(NotImplementedError, match="openlbm_supports_solver_type"):
            model.solve_steady_spec(
                np.zeros(1, dtype=np.float64),
                tol="not-a-number",  # type: ignore[arg-type]
                max_iter=-1,
                solver="bicgstab",
                residual_norm="invalid_norm",
            )
        with pytest.raises(NotImplementedError, match="openlbm_supports_solver_type"):
            model.solve_steady(
                forcing_T=np.zeros((1, 1, 1), dtype=np.float64),
                tol="not-a-number",  # type: ignore[arg-type]
                max_iter=-1,
                solver="bicgstab",
                residual_norm="invalid_norm",
            )


def test_drylbm_compatibility_with_pr33_library_without_with_norm_symbols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An older PR #33-era library (has *_ex, lacks *_with_norm/diagnostics) supports unscaled and rejects energy_scaled."""
    import numpy as np
    import openlbm.model as model_mod
    from openlbm import DryLBM, SolverType

    real_core = core.get_lib()
    hidden_pr36 = {
        "openlbm_solve_steady_spec_with_norm",
        "openlbm_solve_steady_grid_with_norm",
        "openlbm_compute_residual_diagnostics",
    }

    class _Pr33LibProxy:
        def __init__(self, wrapped: ctypes.CDLL) -> None:
            self._wrapped = wrapped

        def __getattr__(self, name: str) -> object:
            if name in hidden_pr36:
                raise AttributeError(f"function '{name}' not found")
            return getattr(self._wrapped, name)

    pr33_core = object.__new__(core.OpenLBMLib)
    pr33_core.path = real_core.path
    pr33_core.lib = _Pr33LibProxy(real_core.lib)
    pr33_core._bind()
    assert pr33_core.has_solve_info_ex is True
    assert pr33_core.has_solve_steady_spec_with_norm is False
    assert pr33_core.has_solve_steady_grid_with_norm is False
    assert pr33_core.has_compute_residual_diagnostics is False

    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: pr33_core)

    with DryLBM(truncation=3, nlev=2, pi_damping=0.0, num_threads=1) as model:
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[2 * model.nlev * model.nmodes + 2] = 1e-5
        f_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        f_T[0, :, :] = 1e-5 * np.cos(np.deg2rad(model.lat))[:, None]

        # Default (energy_scaled) and explicit energy_scaled must fail explicitly rather than falling back silently
        with pytest.raises(NotImplementedError, match="openlbm_solve_steady_spec_with_norm"):
            model.solve_steady_spec(f_spec, tol=1e-8, max_iter=50)
        with pytest.raises(NotImplementedError, match="openlbm_solve_steady_spec_with_norm"):
            model.solve_steady_spec(f_spec, tol=1e-8, max_iter=50, residual_norm="energy_scaled")
        with pytest.raises(NotImplementedError, match="openlbm_solve_steady_grid_with_norm"):
            model.solve_steady(forcing_T=f_T, tol=1e-8, max_iter=50)
        with pytest.raises(NotImplementedError, match="openlbm_compute_residual_diagnostics"):
            model.compute_residual_diagnostics(f_spec, np.zeros_like(f_spec))

        # Explicit residual_norm="unscaled" succeeds via *_ex, populating pinned_* while leaving scaled_* as None
        _, info_spec = model.solve_steady_spec(
            f_spec, tol=1e-10, max_iter=100, solver=SolverType.GMRES, residual_norm="unscaled"
        )
        assert info_spec.converged is True
        assert info_spec.pinned_converged is True
        assert info_spec.pinned_rel_residual is not None
        assert info_spec.pinned_abs_residual is not None
        assert info_spec.residual_norm == "unscaled"
        assert info_spec.unscaled_rel_residual == info_spec.rel_residual
        assert info_spec.scaled_rel_residual is None
        assert info_spec.scaled_abs_residual is None
        assert info_spec.per_variable_residuals is None

        res_grid = model.solve_steady(
            forcing_T=f_T,
            tol=1e-8,
            max_iter=100,
            solver=SolverType.BICGSTAB,
            residual_norm="unscaled",
        )
        info_grid = res_grid["info"]
        assert info_grid.converged is True
        assert info_grid.pinned_converged is True
        assert info_grid.residual_norm == "unscaled"
        assert info_grid.scaled_rel_residual is None
        assert info_grid.per_variable_residuals is None


def test_openlbmlib_feature_detects_missing_v2_symbols_on_older_library(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Older v0.1 shared libraries lacking V2/vertical-grid symbols load cleanly."""
    so_path = _touch_with_mtime(tmp_path / "libopenlbm.so", 1_000_000_000)
    monkeypatch.setattr(sys, "platform", "linux")

    missing_symbols = {
        "openlbm_default_config_v2",
        "openlbm_create_v2",
        "openlbm_get_vertical_grid",
        "openlbm_get_num_threads",
        "openlbm_get_hdiff_momentum_mode",
    }

    class _LegacyV1CDLL:
        def __init__(self) -> None:
            self._funcs: dict[str, MagicMock] = {}

        def __getattr__(self, name: str) -> object:
            if name in missing_symbols:
                raise AttributeError(f"function '{name}' not found")
            if name not in self._funcs:
                self._funcs[name] = MagicMock(name=name)
            return self._funcs[name]

    legacy_cdll = _LegacyV1CDLL()
    monkeypatch.setattr(ctypes, "CDLL", lambda _path: legacy_cdll)

    wrapper = core.OpenLBMLib(so_path)
    assert wrapper.has_config_v2 is False
    assert wrapper.has_vertical_grid is False
    assert wrapper.has_get_num_threads is False
    assert wrapper.has_hdiff_momentum_mode is False


def test_drylbm_fallback_with_v01_library_without_v2_symbols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DryLBM falls back to v0.1 openlbm_create for LEGACY_MIDPOINT and rejects V2-only requests."""
    import numpy as np
    from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme

    real_core = core.get_lib()
    assert real_core.has_config_v2 is True
    assert real_core.has_vertical_grid is True
    assert real_core.has_get_num_threads is True
    assert real_core.has_hdiff_momentum_mode is True

    # Reference legacy midpoint vertical grid from the native library
    with DryLBM(truncation=7, nlev=20, vertical_scheme=VerticalScheme.LEGACY_MIDPOINT) as ref:
        ref_sigma_half = ref.sigma_half.copy()
        ref_dsigma = ref.dsigma.copy()
        ref_hydro_g = ref.hydro_G.copy()
        ref_omega_w = ref.omega_W.copy()

    hidden_symbols = {
        "openlbm_default_config_v2",
        "openlbm_create_v2",
        "openlbm_get_vertical_grid",
        "openlbm_get_num_threads",
        "openlbm_get_hdiff_momentum_mode",
    }

    class _LegacyLibProxy:
        def __init__(self, wrapped: ctypes.CDLL) -> None:
            self._wrapped = wrapped

        def __getattr__(self, name: str) -> object:
            if name in hidden_symbols:
                raise AttributeError(f"function '{name}' not found")
            return getattr(self._wrapped, name)

    fake_legacy_core = object.__new__(core.OpenLBMLib)
    fake_legacy_core.path = real_core.path
    fake_legacy_core.lib = _LegacyLibProxy(real_core.lib)
    fake_legacy_core.has_config_v2 = False
    fake_legacy_core.has_vertical_grid = False
    fake_legacy_core.has_get_num_threads = False
    fake_legacy_core.has_hdiff_momentum_mode = False
    fake_legacy_core._bind()
    assert fake_legacy_core.has_config_v2 is False
    assert fake_legacy_core.has_vertical_grid is False
    assert fake_legacy_core.has_get_num_threads is False
    assert fake_legacy_core.has_hdiff_momentum_mode is False

    import openlbm.model as model_mod

    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: fake_legacy_core)

    # Default Simmons-Burridge requires openlbm_create_v2 -> actionable RuntimeError
    with pytest.raises(RuntimeError, match="openlbm_create_v2"):
        DryLBM(truncation=7, nlev=5)

    # Custom sigma_half requires openlbm_create_v2 -> actionable RuntimeError
    with pytest.raises(RuntimeError, match="openlbm_create_v2"):
        DryLBM(
            truncation=7,
            nlev=2,
            sigma=np.array([0.8, 0.2]),
            sigma_half=np.array([1.0, 0.6, 0.0]),
            vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
        )

    # Explicit LEGACY_MIDPOINT + LEGACY hdiff + LEGACY_POW2 grid_sizing without custom sigma_half
    # works end-to-end via v0.1 openlbm_create
    from openlbm import GridSizingMode

    with DryLBM(
        truncation=7,
        nlev=20,
        vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
        grid_sizing=GridSizingMode.LEGACY_POW2,
    ) as m_old:
        assert m_old.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
        assert m_old.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
        assert m_old.num_threads == 0
        assert np.max(np.abs(m_old.sigma_half - ref_sigma_half)) < 1e-14
        assert np.max(np.abs(m_old.dsigma - ref_dsigma)) < 1e-14
        assert np.max(np.abs(m_old.hydro_G - ref_hydro_g)) < 1e-13
        assert np.max(np.abs(m_old.omega_W - ref_omega_w)) < 1e-14
        y = m_old.apply_operator(np.zeros(m_old.state_size, dtype=np.float64))
        assert np.all(y == 0.0)

    with pytest.raises(RuntimeError, match="closed"):
        _ = m_old.num_threads

    with DryLBM(
        truncation=7,
        nlev=20,
        vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
        grid_sizing=GridSizingMode.LEGACY_POW2,
        num_threads=3,
    ) as m_old_explicit:
        assert m_old_explicit.num_threads == 3


def test_pyproject_configures_windows_delvewheel_repair() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    text = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib

        config = tomllib.loads(text)
    except ModuleNotFoundError:
        pytest.skip("tomllib requires Python 3.11+")

    cibw = config["tool"]["cibuildwheel"]
    win = cibw["windows"]
    assert "delvewheel==1.13.4" in win["before-build"]
    assert "pefile==2024.8.26" in win["before-build"]
    assert "capstone==5.0.9" in win["before-build"]
    repair_cmd = win["repair-wheel-command"]
    assert ".github/scripts/repair_windows_wheel.py" in repair_cmd
    repair = (REPO_ROOT / ".github/scripts/repair_windows_wheel.py").read_text(encoding="utf-8")
    assert "--analyze-existing" in repair and "--no-mangle-all" in repair
    assert "{dest_dir}" in repair_cmd
    assert "{wheel}" in repair_cmd


def test_openlbmlib_feature_detects_missing_v2_symbols_and_falls_back_for_legacy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Older v0.1 shared libraries without V2 symbols bind cleanly and support LEGACY fallback."""
    from openlbm import DryLBM, GridSizingMode, HdiffMomentumMode, VerticalScheme

    so_path = _touch_with_mtime(tmp_path / "libopenlbm.so", 1_000_000_000)
    monkeypatch.setattr(sys, "platform", "linux")

    class _V1OnlyCDLL:
        def __getattr__(self, name: str) -> object:
            if name in (
                "openlbm_default_config_v2",
                "openlbm_create_v2",
                "openlbm_get_hdiff_momentum_mode",
            ):
                raise AttributeError(name)
            fn = MagicMock(name=name)
            setattr(self, name, fn)
            return fn

    monkeypatch.setattr(ctypes, "CDLL", lambda _path: _V1OnlyCDLL())
    wrapper = core.OpenLBMLib(so_path)
    assert wrapper.has_config_v2 is False
    assert wrapper.has_hdiff_momentum_mode is False

    # Simulate a live library without V2 symbols: SHIFTED raises RuntimeError, LEGACY + LEGACY_MIDPOINT falls back to v0.1
    real_core = core.get_lib()
    monkeypatch.setattr(real_core, "has_config_v2", False)
    monkeypatch.setattr(real_core, "has_hdiff_momentum_mode", False)
    with pytest.raises(RuntimeError, match="openlbm_create_v2"):
        DryLBM(
            truncation=4,
            nlev=2,
            vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
            hdiff_momentum_mode=HdiffMomentumMode.SHIFTED,
        )

    with DryLBM(
        truncation=4,
        nlev=2,
        vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
        grid_sizing=GridSizingMode.LEGACY_POW2,
    ) as model:
        assert model.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
        assert model.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
        assert model.truncation == 4
        assert model.nlev == 2


def test_drylbm_compat_with_old_160_byte_v2_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Faithful proxy of the released 160-byte #34 V2 library without hdiff_momentum_mode.

    The older #34 library exports openlbm_default_config_v2 / openlbm_create_v2 /
    openlbm_get_vertical_grid, lacks openlbm_get_hdiff_momentum_mode, rejects
    non-zero trailing bytes past its 160-byte struct, and silently accepts
    all-zero trailing bytes while always applying LEGACY momentum hyper-diffusion.
    """
    import numpy as np
    from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme

    real_core = core.get_lib()
    real_lib = real_core.lib
    legacy_v2_size = core.OPENLBM_CONFIG_V2_PRE_HDIFF_SIZE
    pre_grid_sizing_size = core.OPENLBM_CONFIG_V2_PRE_GRID_SIZING_SIZE
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert legacy_v2_size == 160
        assert pre_grid_sizing_size == 168
        assert ctypes.sizeof(core.OpenLBMConfigV2) == 176

    class _Old160ByteV2Proxy:
        """Proxy faithfully modeling the released 160-byte #34 V2 native library."""

        def __init__(self, wrapped: ctypes.CDLL) -> None:
            self._wrapped = wrapped
            self.default_v2_sizes: list[int] = []
            self.create_v2_sizes: list[int] = []
            self._last_create_err: bytes = b""

            class _CallableSlot:
                def __init__(self, fn) -> None:
                    self._fn = fn
                    self.argtypes = None
                    self.restype = None

                def __call__(self, *args):
                    return self._fn(*args)

            self.openlbm_default_config_v2 = _CallableSlot(self._default_config_v2)
            self.openlbm_create_v2 = _CallableSlot(self._create_v2)
            self.openlbm_last_error = _CallableSlot(self._last_error)

        def _default_config_v2(self, cfg_ref, struct_size: int, truncation: int, nlev: int) -> int:
            self.default_v2_sizes.append(int(struct_size))
            self._last_create_err = b""
            # Real #34 library zeroes struct_size bytes and populates through allow_aliased_grid
            return int(
                self._wrapped.openlbm_default_config_v2(cfg_ref, struct_size, truncation, nlev)
            )

        def _create_v2(self, cfg_ref):
            cfg = cfg_ref._obj
            self.create_v2_sizes.append(int(cfg.struct_size))
            self._last_create_err = b""
            # Exact #34 tail check: reject non-zero bytes past 160-byte prefix
            if cfg.struct_size > legacy_v2_size:
                raw = bytes(cfg)
                if any(b != 0 for b in raw[legacy_v2_size : cfg.struct_size]):
                    self._last_create_err = (
                        b"unsupported non-zero trailing fields in OpenLBMConfigV2"
                    )
                    return None
            # Old #34 library ignores unknown trailing zero bytes and always applies LEGACY hdiff
            forwarded = core.OpenLBMConfigV2()
            ctypes.memmove(
                ctypes.byref(forwarded), ctypes.byref(cfg), min(cfg.struct_size, legacy_v2_size)
            )
            forwarded.struct_size = ctypes.sizeof(core.OpenLBMConfigV2)
            forwarded.hdiff_momentum_mode = int(HdiffMomentumMode.LEGACY)
            return self._wrapped.openlbm_create_v2(ctypes.byref(forwarded))

        def _last_error(self, handle):
            if not handle and self._last_create_err:
                return self._last_create_err
            return self._wrapped.openlbm_last_error(handle)

        def __getattr__(self, name: str) -> object:
            if name in ("openlbm_get_hdiff_momentum_mode", "openlbm_get_grid_sizing_mode"):
                raise AttributeError(f"function '{name}' not found")
            return getattr(self._wrapped, name)

    proxy_lib = _Old160ByteV2Proxy(real_lib)

    # First verify the proxy itself reproduces the exact #34 trailing-byte rejection
    # for both the 168-byte pre-grid_sizing layout and the full 176-byte layout:
    for larger_size in (pre_grid_sizing_size, ctypes.sizeof(core.OpenLBMConfigV2)):
        cfg_larger = core.OpenLBMConfigV2()
        assert proxy_lib.openlbm_default_config_v2(ctypes.byref(cfg_larger), larger_size, 1, 2) == 0
        cfg_larger.hdiff_momentum_mode = int(HdiffMomentumMode.LEGACY)
        assert proxy_lib.openlbm_create_v2(ctypes.byref(cfg_larger)) is None
        assert b"trailing" in proxy_lib.openlbm_last_error(None)
    proxy_lib.default_v2_sizes.clear()
    proxy_lib.create_v2_sizes.clear()

    fake_160_core = object.__new__(core.OpenLBMLib)
    fake_160_core.path = real_core.path
    fake_160_core.lib = proxy_lib
    fake_160_core.has_config_v2 = False
    fake_160_core.has_vertical_grid = False
    fake_160_core.has_hdiff_momentum_mode = False
    fake_160_core.has_grid_sizing_mode = False
    fake_160_core._bind()
    assert fake_160_core.has_config_v2 is True
    assert fake_160_core.has_vertical_grid is True
    assert fake_160_core.has_hdiff_momentum_mode is False
    assert fake_160_core.has_grid_sizing_mode is False

    import openlbm.model as model_mod

    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: fake_160_core)

    # 1. SHIFTED (default and explicit) must fail fast requiring an upgraded library,
    #    never silently calling openlbm_create_v2 on the old 160-byte library.
    with pytest.raises(RuntimeError, match="openlbm_get_hdiff_momentum_mode"):
        DryLBM(truncation=1, nlev=2)
    with pytest.raises(RuntimeError, match="openlbm_get_hdiff_momentum_mode"):
        DryLBM(
            truncation=7,
            nlev=5,
            vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
            hdiff_momentum_mode=HdiffMomentumMode.SHIFTED,
        )
    assert proxy_lib.create_v2_sizes == []

    # 2. LEGACY sends the 160-byte prefix and preserves Simmons-Burridge L20 vertical scheme
    from openlbm import GridSizingMode

    with DryLBM(
        truncation=7,
        nlev=20,
        vertical_scheme=VerticalScheme.SIMMONS_BURRIDGE,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
        grid_sizing=GridSizingMode.LEGACY_POW2,
    ) as m_sb:
        assert m_sb.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
        assert m_sb.vertical_scheme == VerticalScheme.SIMMONS_BURRIDGE
        assert abs(float(m_sb.dsigma[-1]) - 0.02) < 1e-12
    assert proxy_lib.default_v2_sizes[-1] == legacy_v2_size
    assert proxy_lib.create_v2_sizes[-1] == legacy_v2_size

    # 3. LEGACY preserves custom sigma_half and LEGACY_MIDPOINT vertical scheme
    sigma3 = np.array([0.85, 0.50, 0.15], dtype=np.float64)
    sh3 = np.array([1.0, 0.70, 0.30, 0.0], dtype=np.float64)
    with DryLBM(
        truncation=7,
        nlev=3,
        sigma=sigma3,
        sigma_half=sh3,
        vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
        grid_sizing=GridSizingMode.LEGACY_POW2,
    ) as m_custom:
        assert m_custom.hdiff_momentum_mode == HdiffMomentumMode.LEGACY
        assert m_custom.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
        assert np.allclose(m_custom.sigma_half, sh3, atol=1e-12)
    assert proxy_lib.default_v2_sizes[-1] == legacy_v2_size
    assert proxy_lib.create_v2_sizes[-1] == legacy_v2_size

    # 4. LEGACY on T=1, L=2 actually applies v0.1 unshifted momentum damping (rate = 1 / efold)
    efold_sec = 86400.0
    zeros = np.zeros(2, dtype=np.float64)
    with DryLBM(
        truncation=1,
        nlev=2,
        hdiff_order=2,
        hdiff_efold_sec=efold_sec,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
        grid_sizing=GridSizingMode.LEGACY_POW2,
        rayleigh_vor=zeros,
        rayleigh_div=zeros,
        newtonian_T=zeros,
        pi_damping=0.0,
    ) as m_t1:
        x = np.zeros(m_t1.state_size, dtype=np.float64)
        vor_idx = 1
        div_idx = m_t1.nlev * m_t1.nmodes + 1
        x[vor_idx] = 1.0
        vor_rate = -float(m_t1.apply_operator(x)[vor_idx])
        x[vor_idx] = 0.0
        x[div_idx] = 1.0
        div_rate = -float(m_t1.apply_operator(x)[div_idx])
        assert abs(vor_rate - 1.0 / efold_sec) < 1e-15
        assert abs(div_rate - 1.0 / efold_sec) < 1e-15
    assert proxy_lib.default_v2_sizes[-1] == legacy_v2_size
    assert proxy_lib.create_v2_sizes[-1] == legacy_v2_size


def test_old_v2_prefix_with_new_native_defaults_to_legacy() -> None:
    """Old V2 C callers (144-byte base, 160-byte #34, and 168-byte pre-grid_sizing prefixes)
    on the new native library must preserve their exact backward-compatible defaults alongside
    the new 176-byte layout:
    - 144B / 160B prefixes: hdiff_momentum_mode=LEGACY, grid_sizing_mode=LEGACY_POW2 (T31 -> 64x128)
    - 168B prefix:          hdiff_momentum_mode=SHIFTED, grid_sizing_mode=LEGACY_POW2 (T31 -> 64x128)
    - 176B full layout:     hdiff_momentum_mode=SHIFTED, grid_sizing_mode=SMOOTH (T31 -> 48x96)
    """
    import numpy as np
    from openlbm import GridSizingMode, HdiffMomentumMode

    real_core = core.get_lib()
    lib = real_core.lib
    assert real_core.has_config_v2 is True
    assert real_core.has_hdiff_momentum_mode is True
    assert real_core.has_grid_sizing_mode is True

    # Base V2 prefix (up through num_threads), #34 160-byte prefix (up through allow_aliased_grid),
    # 168-byte pre-grid_sizing prefix (up through hdiff_momentum_mode), and full 176-byte layout.
    base_fields = []
    for name, ctype in core.OpenLBMConfigV2._fields_:
        base_fields.append((name, ctype))
        if name == "num_threads":
            break

    class _BaseV2Prefix(ctypes.Structure):
        _fields_ = base_fields

    base_size = ctypes.sizeof(_BaseV2Prefix)
    coord160_size = core.OPENLBM_CONFIG_V2_PRE_HDIFF_SIZE
    hdiff168_size = core.OPENLBM_CONFIG_V2_PRE_GRID_SIZING_SIZE
    full_size = ctypes.sizeof(core.OpenLBMConfigV2)
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert base_size == 144
        assert coord160_size == 160
        assert hdiff168_size == 168
        assert full_size == 176

    efold_sec = 86400.0
    expected_rate = 1.0 / efold_sec
    zeros = np.zeros(2, dtype=np.float64)
    zeros_p = zeros.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    def _measure_t1_rates(handle: int) -> tuple[float, float, float]:
        nlev = lib.openlbm_get_nlev(handle)
        nmodes = lib.openlbm_get_nmodes(handle)
        state_size = lib.openlbm_get_state_size(handle)
        x = np.zeros(state_size, dtype=np.float64)
        y = np.zeros(state_size, dtype=np.float64)
        xp = x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        yp = y.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        vor_idx = 1
        div_idx = nlev * nmodes + 1
        T_idx = 2 * nlev * nmodes + 1

        x[vor_idx] = 1.0
        assert lib.openlbm_apply_operator(handle, xp, yp) == 0
        vor_rate = -float(y[vor_idx])
        x[vor_idx] = 0.0

        x[div_idx] = 1.0
        assert lib.openlbm_apply_operator(handle, xp, yp) == 0
        div_rate = -float(y[div_idx])
        x[div_idx] = 0.0

        x[T_idx] = 1.0
        assert lib.openlbm_apply_operator(handle, xp, yp) == 0
        T_rate = -float(y[T_idx])
        return vor_rate, div_rate, T_rate

    # 1. 144-byte base and 160-byte #34 prefixes omit both hdiff_momentum_mode and grid_sizing_mode
    for prefix_size in (base_size, coord160_size):
        cfg = core.OpenLBMConfigV2()
        assert lib.openlbm_default_config_v2(ctypes.byref(cfg), prefix_size, 1, 2) == 0
        assert cfg.struct_size == prefix_size
        cfg.hdiff_order = 2
        cfg.hdiff_efold_sec = efold_sec
        cfg.rayleigh_vor = zeros_p
        cfg.rayleigh_div = zeros_p
        cfg.newtonian_T = zeros_p
        cfg.pi_damping = 0.0

        handle = lib.openlbm_create_v2(ctypes.byref(cfg))
        assert handle
        try:
            assert lib.openlbm_get_hdiff_momentum_mode(handle) == int(HdiffMomentumMode.LEGACY)
            assert lib.openlbm_get_grid_sizing_mode(handle) == int(GridSizingMode.LEGACY_POW2)
            vor_rate, div_rate, T_rate = _measure_t1_rates(handle)
            assert abs(vor_rate - expected_rate) < 1e-15
            assert abs(div_rate - expected_rate) < 1e-15
            assert abs(T_rate - expected_rate) < 1e-15
        finally:
            lib.openlbm_destroy(handle)

        # At T=31, 144B/160B prefixes default to legacy power-of-two 64x128
        cfg_t31 = core.OpenLBMConfigV2()
        assert lib.openlbm_default_config_v2(ctypes.byref(cfg_t31), prefix_size, 31, 2) == 0
        handle_t31 = lib.openlbm_create_v2(ctypes.byref(cfg_t31))
        assert handle_t31
        try:
            assert lib.openlbm_get_grid_sizing_mode(handle_t31) == int(GridSizingMode.LEGACY_POW2)
            assert (lib.openlbm_get_nlat(handle_t31), lib.openlbm_get_nlon(handle_t31)) == (64, 128)
        finally:
            lib.openlbm_destroy(handle_t31)

    # 2. 168-byte pre-grid_sizing prefix includes hdiff_momentum_mode (defaults to SHIFTED)
    #    but omits grid_sizing_mode (defaults to LEGACY_POW2, T=31 -> 64x128)
    cfg_168 = core.OpenLBMConfigV2()
    assert lib.openlbm_default_config_v2(ctypes.byref(cfg_168), hdiff168_size, 1, 2) == 0
    assert cfg_168.struct_size == hdiff168_size
    assert cfg_168.hdiff_momentum_mode == int(HdiffMomentumMode.SHIFTED)
    cfg_168.hdiff_order = 2
    cfg_168.hdiff_efold_sec = efold_sec
    cfg_168.rayleigh_vor = zeros_p
    cfg_168.rayleigh_div = zeros_p
    cfg_168.newtonian_T = zeros_p
    cfg_168.pi_damping = 0.0

    handle_168 = lib.openlbm_create_v2(ctypes.byref(cfg_168))
    assert handle_168
    try:
        assert lib.openlbm_get_hdiff_momentum_mode(handle_168) == int(HdiffMomentumMode.SHIFTED)
        assert lib.openlbm_get_grid_sizing_mode(handle_168) == int(GridSizingMode.LEGACY_POW2)
        vor_rate, div_rate, T_rate = _measure_t1_rates(handle_168)
        assert abs(vor_rate) < 1e-15
        assert abs(div_rate) < 1e-15
        assert abs(T_rate - expected_rate) < 1e-15
    finally:
        lib.openlbm_destroy(handle_168)

    cfg_168_t31 = core.OpenLBMConfigV2()
    assert lib.openlbm_default_config_v2(ctypes.byref(cfg_168_t31), hdiff168_size, 31, 2) == 0
    handle_168_t31 = lib.openlbm_create_v2(ctypes.byref(cfg_168_t31))
    assert handle_168_t31
    try:
        assert lib.openlbm_get_hdiff_momentum_mode(handle_168_t31) == int(HdiffMomentumMode.SHIFTED)
        assert lib.openlbm_get_grid_sizing_mode(handle_168_t31) == int(GridSizingMode.LEGACY_POW2)
        assert (lib.openlbm_get_nlat(handle_168_t31), lib.openlbm_get_nlon(handle_168_t31)) == (
            64,
            128,
        )
    finally:
        lib.openlbm_destroy(handle_168_t31)

    # 3. Full 176-byte V2 config initialized by new callers defaults to SHIFTED + SMOOTH (T=31 -> 48x96)
    cfg_full = core.OpenLBMConfigV2()
    assert lib.openlbm_default_config_v2(ctypes.byref(cfg_full), full_size, 1, 2) == 0
    assert cfg_full.struct_size == full_size
    assert cfg_full.hdiff_momentum_mode == int(HdiffMomentumMode.SHIFTED)
    assert cfg_full.grid_sizing_mode == int(GridSizingMode.SMOOTH)
    cfg_full.hdiff_order = 2
    cfg_full.hdiff_efold_sec = efold_sec
    cfg_full.rayleigh_vor = zeros_p
    cfg_full.rayleigh_div = zeros_p
    cfg_full.newtonian_T = zeros_p
    cfg_full.pi_damping = 0.0

    handle_full = lib.openlbm_create_v2(ctypes.byref(cfg_full))
    assert handle_full
    try:
        assert lib.openlbm_get_hdiff_momentum_mode(handle_full) == int(HdiffMomentumMode.SHIFTED)
        assert lib.openlbm_get_grid_sizing_mode(handle_full) == int(GridSizingMode.SMOOTH)
        vor_rate, div_rate, T_rate = _measure_t1_rates(handle_full)
        assert abs(vor_rate) < 1e-15
        assert abs(div_rate) < 1e-15
        assert abs(T_rate - expected_rate) < 1e-15
    finally:
        lib.openlbm_destroy(handle_full)

    cfg_full_t31 = core.OpenLBMConfigV2()
    assert lib.openlbm_default_config_v2(ctypes.byref(cfg_full_t31), full_size, 31, 2) == 0
    assert cfg_full_t31.grid_sizing_mode == int(GridSizingMode.SMOOTH)
    handle_full_t31 = lib.openlbm_create_v2(ctypes.byref(cfg_full_t31))
    assert handle_full_t31
    try:
        assert lib.openlbm_get_grid_sizing_mode(handle_full_t31) == int(GridSizingMode.SMOOTH)
        assert (lib.openlbm_get_nlat(handle_full_t31), lib.openlbm_get_nlon(handle_full_t31)) == (
            48,
            96,
        )
    finally:
        lib.openlbm_destroy(handle_full_t31)


def test_opt_in_solvers_fail_explicitly_on_v01_or_unsupported_native_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit opt-in solvers ('gmres_lowmem', 'gcrodr') must fail closed on unsupported libs."""
    import numpy as np
    import openlbm.model as model_mod
    from openlbm import DryLBM, HdiffMomentumMode, SolverType, VerticalScheme

    real_core = core.get_lib()
    assert int(SolverType.GMRES_LOWMEM) == 2
    assert int(SolverType.GCRODR) == 3
    assert real_core.has_supports_solver_type is True
    assert real_core.has_avx2_analysis_panels_enabled is True
    assert real_core.has_avx2_analysis_packed_enabled is True
    assert real_core.has_integrate_skips_null_info is True
    assert real_core.supports_solver_type(SolverType.GMRES) is True
    assert real_core.supports_solver_type(SolverType.BICGSTAB) is True
    assert real_core.supports_solver_type(SolverType.GMRES_LOWMEM) is True
    assert real_core.supports_solver_type(SolverType.GCRODR) is True
    assert real_core.supports_solver_type(-1) is False
    assert real_core.supports_solver_type(4) is False

    # 1. Faithful v0.1 library proxy: lacks openlbm_supports_solver_type, V2, *_ex, and *_with_norm
    v01_hidden = {
        "openlbm_avx2_analysis_packed_enabled",
        "openlbm_avx2_analysis_panels_enabled",
        "openlbm_supports_solver_type",
        "openlbm_default_config_v2",
        "openlbm_create_v2",
        "openlbm_get_vertical_grid",
        "openlbm_get_hdiff_momentum_mode",
        "openlbm_set_basic_state_grid_checked",
        "openlbm_prepare_basic_state_grid_checked",
        "openlbm_commit_prepared_basic_state",
        "openlbm_free_prepared_basic_state",
        "openlbm_solve_steady_spec_ex",
        "openlbm_solve_steady_grid_ex",
        "openlbm_solve_steady_spec_with_norm",
        "openlbm_solve_steady_grid_with_norm",
        "openlbm_compute_residual_diagnostics",
        "openlbm_integrate_skips_null_info",
        "openlbm_integrate_spec_ex",
        "openlbm_integrate_grid_ex",
    }
    solve_calls: list[tuple[str, int]] = []

    class _V01LibProxy:
        def __init__(self, wrapped: ctypes.CDLL) -> None:
            self._wrapped = wrapped

        def __getattr__(self, name: str) -> object:
            if name in v01_hidden:
                raise AttributeError(f"function '{name}' not found")
            attr = getattr(self._wrapped, name)
            if name in ("openlbm_solve_steady_spec", "openlbm_solve_steady_grid"):

                def _spy(*args: object) -> object:
                    solver_idx = 6 if name == "openlbm_solve_steady_spec" else 9
                    solve_calls.append((name, int(args[solver_idx])))  # type: ignore[arg-type]
                    return attr(*args)

                return _spy
            return attr

    v01_core = object.__new__(core.OpenLBMLib)
    v01_core.path = real_core.path
    v01_core.lib = _V01LibProxy(real_core.lib)
    v01_core._bind()
    assert v01_core.has_supports_solver_type is False
    assert v01_core.has_avx2_analysis_panels_enabled is False
    assert v01_core.avx2_analysis_panels_enabled() is False
    assert v01_core.has_avx2_analysis_packed_enabled is False
    assert v01_core.avx2_analysis_packed_enabled() is False
    assert v01_core.has_integrate_skips_null_info is False
    assert v01_core.integrate_skips_null_info() is False
    assert v01_core.supports_solver_type(SolverType.GMRES) is True
    assert v01_core.supports_solver_type(SolverType.BICGSTAB) is True
    assert v01_core.supports_solver_type(SolverType.GMRES_LOWMEM) is False
    assert v01_core.supports_solver_type(SolverType.GCRODR) is False

    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: v01_core)

    with DryLBM(
        truncation=7,
        nlev=3,
        vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
        num_threads=1,
    ) as model:
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[2 * model.nlev * model.nmodes + 2] = 1e-5
        f_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        f_T[0, :, :] = 1e-5 * np.cos(np.deg2rad(model.lat))[:, None]

        # Both string and enum forms fail explicitly on both spec and grid entry points
        for solver_arg in (
            "gmres_lowmem",
            SolverType.GMRES_LOWMEM,
            "gcrodr",
            SolverType.GCRODR,
        ):
            with pytest.raises(NotImplementedError, match="openlbm_supports_solver_type"):
                model.solve_steady_spec(
                    f_spec,
                    tol=1e-8,
                    max_iter=50,
                    solver=solver_arg,
                    residual_norm="unscaled",
                )
            with pytest.raises(NotImplementedError, match="openlbm_supports_solver_type"):
                model.solve_steady(
                    forcing_T=f_T,
                    tol=1e-8,
                    max_iter=50,
                    solver=solver_arg,
                    residual_norm="unscaled",
                )
        # Must not have called the native v0.1 solve functions at all (no silent fallback)
        assert solve_calls == []

        # Default GMRES and BiCGSTAB still work on the v0.1 library
        _, info_gmres = model.solve_steady_spec(
            f_spec, tol=1e-8, max_iter=50, solver="gmres", residual_norm="unscaled"
        )
        assert info_gmres.converged is True
        res_bicg = model.solve_steady(
            forcing_T=f_T, tol=1e-8, max_iter=50, solver="bicgstab", residual_norm="unscaled"
        )
        assert res_bicg["info"].converged is True
        assert [c[1] for c in solve_calls] == [int(SolverType.GMRES), int(SolverType.BICGSTAB)]

    # 2. Library exporting openlbm_supports_solver_type supporting (0, 1, 2) but NOT GCRODR (3)
    def _no_gcrodr_probe(solver_type: int) -> int:
        return 1 if solver_type in (0, 1, 2) else 0

    class _NoGcroDrCapabilityProxy:
        def __init__(self, wrapped: ctypes.CDLL) -> None:
            self._wrapped = wrapped
            self.openlbm_supports_solver_type = _no_gcrodr_probe

        def __getattr__(self, name: str) -> object:
            return getattr(self._wrapped, name)

    no_gcrodr_core = object.__new__(core.OpenLBMLib)
    no_gcrodr_core.path = real_core.path
    no_gcrodr_core.lib = _NoGcroDrCapabilityProxy(real_core.lib)
    no_gcrodr_core._bind()
    assert no_gcrodr_core.has_supports_solver_type is True
    assert no_gcrodr_core.supports_solver_type(SolverType.GMRES) is True
    assert no_gcrodr_core.supports_solver_type(SolverType.GMRES_LOWMEM) is True
    assert no_gcrodr_core.supports_solver_type(SolverType.GCRODR) is False

    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: no_gcrodr_core)
    with DryLBM(truncation=4, nlev=2, num_threads=1) as model:
        f_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        f_T[0, :, :] = 1e-5 * np.cos(np.deg2rad(model.lat))[:, None]
        with pytest.raises(NotImplementedError, match="gcrodr"):
            model.solve_steady(forcing_T=f_T, tol=1e-8, max_iter=50, solver="gcrodr")

    # 3. Library exporting openlbm_supports_solver_type that reports 0 for GMRES_LOWMEM (2)
    def _no_lowmem_probe(solver_type: int) -> int:
        return 1 if solver_type in (0, 1, 3) else 0

    class _NoLowMemCapabilityProxy:
        def __init__(self, wrapped: ctypes.CDLL) -> None:
            self._wrapped = wrapped
            self.openlbm_supports_solver_type = _no_lowmem_probe

        def __getattr__(self, name: str) -> object:
            return getattr(self._wrapped, name)

    no_lowmem_core = object.__new__(core.OpenLBMLib)
    no_lowmem_core.path = real_core.path
    no_lowmem_core.lib = _NoLowMemCapabilityProxy(real_core.lib)
    no_lowmem_core._bind()
    assert no_lowmem_core.has_supports_solver_type is True
    assert no_lowmem_core.supports_solver_type(SolverType.GMRES) is True
    assert no_lowmem_core.supports_solver_type(SolverType.GMRES_LOWMEM) is False
    assert no_lowmem_core.supports_solver_type(SolverType.GCRODR) is True

    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: no_lowmem_core)
    with DryLBM(truncation=4, nlev=2, num_threads=1) as model:
        f_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        f_T[0, :, :] = 1e-5 * np.cos(np.deg2rad(model.lat))[:, None]
        with pytest.raises(NotImplementedError, match="gmres_lowmem"):
            model.solve_steady(forcing_T=f_T, tol=1e-8, max_iter=50, solver="gmres_lowmem")


def test_grid_sizing_older_native_library_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On older native libraries (v0.1, 160-byte V2, and 168-byte V2) lacking
    openlbm_get_grid_sizing_mode, both omitted grid_sizing with automatic grid
    dimensions and explicit grid_sizing='smooth' must fail closed rather than
    silently switching to LEGACY_POW2, while explicit grid_sizing='legacy_pow2'
    (or explicit power-of-two nlat/nlon with omitted grid_sizing) works cleanly.
    """
    import openlbm.model as model_mod
    from openlbm import DryLBM, GridSizingMode, HdiffMomentumMode, VerticalScheme

    real_core = core.get_lib()
    real_lib = real_core.lib
    assert real_core.has_grid_sizing_mode is True

    # --- 1. Genuine 168-byte V2 native library (v0.2.0-era: has hdiff_mode, no grid_sizing) ---
    pre_grid_sizing_size = core.OPENLBM_CONFIG_V2_PRE_GRID_SIZING_SIZE
    assert pre_grid_sizing_size == 168

    class _CallableSlot:
        def __init__(self, fn) -> None:
            self._fn = fn
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._fn(*args)

    class _Old168ByteV2Proxy:
        def __init__(self, wrapped: ctypes.CDLL) -> None:
            self._wrapped = wrapped
            self.default_v2_sizes: list[int] = []
            self.create_v2_sizes: list[int] = []
            self._last_create_err: bytes = b""
            self.openlbm_default_config_v2 = _CallableSlot(self._default_config_v2)
            self.openlbm_create_v2 = _CallableSlot(self._create_v2)
            self.openlbm_last_error = _CallableSlot(self._last_error)

        def _default_config_v2(self, cfg_ref, struct_size: int, truncation: int, nlev: int) -> int:
            self.default_v2_sizes.append(int(struct_size))
            return int(
                self._wrapped.openlbm_default_config_v2(cfg_ref, struct_size, truncation, nlev)
            )

        def _create_v2(self, cfg_ref):
            cfg = cfg_ref._obj
            self.create_v2_sizes.append(int(cfg.struct_size))
            self._last_create_err = b""
            if cfg.struct_size > pre_grid_sizing_size:
                raw = bytes(cfg)
                if any(b != 0 for b in raw[pre_grid_sizing_size : cfg.struct_size]):
                    self._last_create_err = (
                        b"unsupported non-zero trailing fields in OpenLBMConfigV2"
                    )
                    return None
            forwarded = core.OpenLBMConfigV2()
            ctypes.memmove(
                ctypes.byref(forwarded),
                ctypes.byref(cfg),
                min(cfg.struct_size, pre_grid_sizing_size),
            )
            forwarded.struct_size = ctypes.sizeof(core.OpenLBMConfigV2)
            forwarded.grid_sizing_mode = int(GridSizingMode.LEGACY_POW2)
            return self._wrapped.openlbm_create_v2(ctypes.byref(forwarded))

        def _last_error(self, handle):
            if not handle and self._last_create_err:
                return self._last_create_err
            return self._wrapped.openlbm_last_error(handle)

        def __getattr__(self, name: str) -> object:
            if name == "openlbm_get_grid_sizing_mode":
                raise AttributeError(f"function '{name}' not found")
            return getattr(self._wrapped, name)

    proxy_168 = _Old168ByteV2Proxy(real_lib)
    # Verify the 168-byte proxy itself rejects a 176-byte config with non-zero trailing grid_sizing_mode
    cfg_176_leg = core.OpenLBMConfigV2()
    assert (
        proxy_168.openlbm_default_config_v2(
            ctypes.byref(cfg_176_leg), ctypes.sizeof(cfg_176_leg), 31, 5
        )
        == 0
    )
    cfg_176_leg.grid_sizing_mode = int(GridSizingMode.LEGACY_POW2)
    assert proxy_168.openlbm_create_v2(ctypes.byref(cfg_176_leg)) is None
    assert b"trailing" in proxy_168.openlbm_last_error(None)
    proxy_168.default_v2_sizes.clear()
    proxy_168.create_v2_sizes.clear()

    core_168 = object.__new__(core.OpenLBMLib)
    core_168.path = real_core.path
    core_168.lib = proxy_168
    core_168._bind()
    assert core_168.has_config_v2 is True
    assert core_168.has_hdiff_momentum_mode is True
    assert core_168.has_grid_sizing_mode is False

    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: core_168)

    # Omitted grid_sizing with automatic grid sizing AND explicit smooth (str or enum)
    # must fail closed before calling native create — never silently changing T31 to 64x128.
    with pytest.raises(RuntimeError, match="openlbm_get_grid_sizing_mode"):
        DryLBM(truncation=31, nlev=5)
    for smooth_arg in ("smooth", GridSizingMode.SMOOTH):
        with pytest.raises(RuntimeError, match="openlbm_get_grid_sizing_mode"):
            DryLBM(truncation=31, nlev=5, grid_sizing=smooth_arg)
        with pytest.raises(RuntimeError, match="openlbm_get_grid_sizing_mode"):
            DryLBM(truncation=31, nlev=5, nlat=64, nlon=128, grid_sizing=smooth_arg)
    # Explicit non-power-of-two nlon (even with omitted grid_sizing) must also fail closed
    with pytest.raises(RuntimeError, match="power-of-two"):
        DryLBM(truncation=31, nlev=5, nlat=48, nlon=96)
    assert proxy_168.create_v2_sizes == []

    # Explicit legacy_pow2 succeeds cleanly with the 168-byte prefix (T31 -> 64x128)
    for legacy_arg in ("legacy_pow2", GridSizingMode.LEGACY_POW2):
        with DryLBM(truncation=31, nlev=5, grid_sizing=legacy_arg) as m_legacy:
            assert (m_legacy.nlat, m_legacy.nlon) == (64, 128)
            assert m_legacy.grid_sizing_mode == GridSizingMode.LEGACY_POW2
    assert proxy_168.default_v2_sizes[-1] == pre_grid_sizing_size
    assert proxy_168.create_v2_sizes[-1] == pre_grid_sizing_size

    # Omitted grid_sizing with explicit power-of-two nlat & nlon (e.g. saved file reload)
    # succeeds cleanly without changing grid geometry.
    with DryLBM(truncation=31, nlev=5, nlat=64, nlon=128) as m_explicit_pow2:
        assert (m_explicit_pow2.nlat, m_explicit_pow2.nlon) == (64, 128)
        assert m_explicit_pow2.grid_sizing_mode == GridSizingMode.LEGACY_POW2
    assert proxy_168.default_v2_sizes[-1] == pre_grid_sizing_size
    assert proxy_168.create_v2_sizes[-1] == pre_grid_sizing_size

    # --- 2. 160-byte V2 native library (no hdiff_mode, no grid_sizing) ---
    pre_hdiff_size = core.OPENLBM_CONFIG_V2_PRE_HDIFF_SIZE

    class _Old160Proxy:
        def __init__(self, wrapped: ctypes.CDLL) -> None:
            self._wrapped = wrapped
            self.create_v2_sizes: list[int] = []
            self.openlbm_create_v2 = _CallableSlot(self._create_v2)

        def _create_v2(self, cfg_ref):
            cfg = cfg_ref._obj
            self.create_v2_sizes.append(int(cfg.struct_size))
            forwarded = core.OpenLBMConfigV2()
            ctypes.memmove(
                ctypes.byref(forwarded),
                ctypes.byref(cfg),
                min(cfg.struct_size, pre_hdiff_size),
            )
            forwarded.struct_size = ctypes.sizeof(core.OpenLBMConfigV2)
            forwarded.hdiff_momentum_mode = int(HdiffMomentumMode.LEGACY)
            forwarded.grid_sizing_mode = int(GridSizingMode.LEGACY_POW2)
            return self._wrapped.openlbm_create_v2(ctypes.byref(forwarded))

        def __getattr__(self, name: str) -> object:
            if name in ("openlbm_get_hdiff_momentum_mode", "openlbm_get_grid_sizing_mode"):
                raise AttributeError(f"function '{name}' not found")
            return getattr(self._wrapped, name)

    proxy_160 = _Old160Proxy(real_lib)
    core_160 = object.__new__(core.OpenLBMLib)
    core_160.path = real_core.path
    core_160.lib = proxy_160
    core_160._bind()
    assert core_160.has_config_v2 is True
    assert core_160.has_hdiff_momentum_mode is False
    assert core_160.has_grid_sizing_mode is False

    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: core_160)

    with pytest.raises(RuntimeError, match="openlbm_get_grid_sizing_mode"):
        DryLBM(
            truncation=31,
            nlev=5,
            hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
        )
    with pytest.raises(RuntimeError, match="openlbm_get_grid_sizing_mode"):
        DryLBM(
            truncation=31,
            nlev=5,
            hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
            grid_sizing="smooth",
        )
    assert proxy_160.create_v2_sizes == []

    with DryLBM(
        truncation=31,
        nlev=5,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
        grid_sizing=GridSizingMode.LEGACY_POW2,
    ) as m_160:
        assert (m_160.nlat, m_160.nlon) == (64, 128)
        assert m_160.grid_sizing_mode == GridSizingMode.LEGACY_POW2
    assert proxy_160.create_v2_sizes == [pre_hdiff_size]

    # --- 3. v0.1 native library (no openlbm_create_v2, no grid_sizing) ---
    class _OldV01Proxy:
        def __init__(self, wrapped: ctypes.CDLL) -> None:
            self._wrapped = wrapped
            self.v01_create_calls = 0
            self.openlbm_create = _CallableSlot(self._create)

        def _create(self, cfg_ref):
            self.v01_create_calls += 1
            return self._wrapped.openlbm_create(cfg_ref)

        def __getattr__(self, name: str) -> object:
            if name in (
                "openlbm_default_config_v2",
                "openlbm_create_v2",
                "openlbm_get_hdiff_momentum_mode",
                "openlbm_get_grid_sizing_mode",
            ):
                raise AttributeError(f"function '{name}' not found")
            return getattr(self._wrapped, name)

    proxy_v01 = _OldV01Proxy(real_lib)
    core_v01 = object.__new__(core.OpenLBMLib)
    core_v01.path = real_core.path
    core_v01.lib = proxy_v01
    core_v01._bind()
    assert core_v01.has_config_v2 is False
    assert core_v01.has_grid_sizing_mode is False

    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: core_v01)

    with pytest.raises(RuntimeError, match="openlbm_get_grid_sizing_mode"):
        DryLBM(
            truncation=31,
            nlev=5,
            vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
            hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
        )
    with pytest.raises(RuntimeError, match="openlbm_get_grid_sizing_mode"):
        DryLBM(
            truncation=31,
            nlev=5,
            vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
            hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
            grid_sizing=GridSizingMode.SMOOTH,
        )
    assert proxy_v01.v01_create_calls == 0

    with DryLBM(
        truncation=31,
        nlev=5,
        vertical_scheme=VerticalScheme.LEGACY_MIDPOINT,
        hdiff_momentum_mode=HdiffMomentumMode.LEGACY,
        grid_sizing=GridSizingMode.LEGACY_POW2,
    ) as m_v01:
        assert (m_v01.nlat, m_v01.nlon) == (64, 128)
        assert m_v01.grid_sizing_mode == GridSizingMode.LEGACY_POW2
    assert proxy_v01.v01_create_calls == 1
