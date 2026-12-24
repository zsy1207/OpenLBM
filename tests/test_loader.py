"""Tests for cross-platform shared-library discovery, Windows DLL loading, and C ABI exports."""

from __future__ import annotations

import ast
import ctypes
import ctypes.util
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import openlbm.core as core


REPO_ROOT = Path(__file__).resolve().parent.parent
EXPORT_HEADER = REPO_ROOT / "cpp" / "include" / "openlbm" / "export.hpp"
C_API_HEADER = REPO_ROOT / "cpp" / "include" / "openlbm" / "c_api.hpp"


def _make_fake_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Create a fake repo_root/python/openlbm/core.py layout and return (repo_root, pkg_dir)."""
    pkg_dir = tmp_path / "python" / "openlbm"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    fake_core = pkg_dir / "core.py"
    fake_core.write_text("# fake core.py for testing\n", encoding="utf-8")
    return tmp_path, pkg_dir


def _touch_with_mtime(path: Path, mtime_ns: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake-lib")
    os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def test_c_api_header_defines_openlbm_api_and_annotates_all_functions() -> None:
    export_text = EXPORT_HEADER.read_text(encoding="utf-8")
    assert "#ifndef OPENLBM_API" in export_text
    assert "OPENLBM_STATIC" in export_text
    assert "__declspec(dllexport)" in export_text
    assert "__declspec(dllimport)" in export_text
    assert '__attribute__((visibility("default")))' in export_text
    assert "OPENLBM_EXPORTS" in export_text
    assert "OPENLBM_BUILD_DLL" in export_text
    text = C_API_HEADER.read_text(encoding="utf-8")
    assert '#include "openlbm/export.hpp"' in text

    # Find all function declarations starting with a return type and openlbm_*
    all_decls = re.findall(
        r"^[ \t]*(?:OPENLBM_API[ \t]+)?(?:const[ \t]+)?[A-Za-z_][A-Za-z0-9_* \t]*\b(openlbm_[a-z0-9_]+)\s*\(",
        text,
        flags=re.MULTILINE,
    )
    annotated_decls = re.findall(
        r"^[ \t]*OPENLBM_API[ \t]+(?:const[ \t]+)?[A-Za-z_][A-Za-z0-9_* \t]*\b(openlbm_[a-z0-9_]+)\s*\(",
        text,
        flags=re.MULTILINE,
    )

    assert len(all_decls) == 45, f"Expected 45 C API declarations, found {len(all_decls)}: {all_decls}"
    for expected_fn in (
        "openlbm_experimental_weak_ft_damping_profiles",
        "openlbm_default_config_v2",
        "openlbm_create_v2",
        "openlbm_get_vertical_grid",
        "openlbm_set_precond_schur_max_m",
        "openlbm_get_precond_schur_cutoff",
        "openlbm_set_precond_schur_auto_fallback",
        "openlbm_get_precond_schur_auto_fallback",
        "openlbm_is_grid_quadratic",
        "openlbm_set_basic_state_grid_ex",
        "openlbm_truncate_basic_state",
        "openlbm_solve_steady_spec_ex",
        "openlbm_solve_steady_grid_ex",
        "openlbm_integrate_spec_ex",
        "openlbm_integrate_grid_ex",
    ):
        assert expected_fn in annotated_decls
    assert "openlbm_get_last_solve_info" not in all_decls
    assert annotated_decls == all_decls, (
        f"Unannotated C API declarations: {sorted(set(all_decls) - set(annotated_decls))}"
    )


def test_precond_c_api_symbols_exported_under_hidden_visibility_and_windows(tmp_path: Path) -> None:
    """Verify preconditioner C API symbols are exported in the live library, under
    -fvisibility=hidden, and with Windows dllexport/dllimport."""
    target_symbols = (
        "openlbm_create",
        "openlbm_set_precond_schur_max_m",
        "openlbm_get_precond_schur_cutoff",
        "openlbm_set_precond_schur_auto_fallback",
        "openlbm_get_precond_schur_auto_fallback",
    )

    # 1. Live shared library / DLL exports both symbols (fails on Windows if dllexport is missing).
    loaded = core.get_lib()
    for sym in target_symbols:
        assert hasattr(loaded.lib, sym), f"Loaded library is missing exported symbol {sym}"

    # 2. Hidden-visibility compilation and Windows preprocessor expansion checks on GCC/Clang.
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None or sys.platform == "win32":
        return

    inc_dir = REPO_ROOT / "cpp" / "include"
    c_api_cpp = REPO_ROOT / "cpp" / "src" / "c_api.cpp"
    obj_path = tmp_path / "c_api_hidden.o"

    comp = subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-fPIC",
            "-fvisibility=hidden",
            "-DOPENLBM_BUILD_DLL",
            f"-I{inc_dir}",
            "-c",
            str(c_api_cpp),
            "-o",
            str(obj_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"Hidden-visibility compile of c_api.cpp failed:\n{comp.stderr}"

    readelf = shutil.which("readelf")
    if readelf is not None:
        symtab = subprocess.run(
            [readelf, "-Ws", str(obj_path)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for sym in target_symbols:
            matches = [
                line for line in symtab.splitlines()
                if re.search(rf"\b{re.escape(sym)}\s*$", line)
            ]
            assert matches, f"Symbol {sym} not found in c_api_hidden.o"
            assert any("GLOBAL" in line and "DEFAULT" in line for line in matches), (
                f"Expected GLOBAL DEFAULT visibility for {sym} under -fvisibility=hidden, got:\n"
                + "\n".join(matches)
            )

    # 3. Windows dllexport (building DLL) and dllimport (consumer) preprocessor expansion.
    for extra_defs, expected_attr in [
        (["-D_WIN32", "-DOPENLBM_BUILD_DLL"], "__declspec(dllexport)"),
        (["-D_WIN32"], "__declspec(dllimport)"),
    ]:
        pre = subprocess.run(
            [cxx, "-E", "-P", *extra_defs, f"-I{inc_dir}", str(C_API_HEADER)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for sym in target_symbols[1:]:
            pattern = rf"{re.escape(expected_attr)}\s+int\s+{re.escape(sym)}\s*\("
            assert re.search(pattern, pre), (
                f"Expected {sym} to expand with {expected_attr} under {extra_defs}"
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


def test_find_library_ctypes_util_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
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
    from openlbm import DryLBM, SolverType, TimeScheme
    import openlbm.model as model_mod

    real_core = core.get_lib()
    assert real_core.has_solve_steady_spec_ex is True
    assert real_core.has_solve_steady_grid_ex is True
    assert real_core.has_integrate_spec_ex is True
    assert real_core.has_integrate_grid_ex is True
    assert real_core.has_solve_info_ex is True

    hidden_symbols = {
        "openlbm_solve_steady_spec_ex",
        "openlbm_solve_steady_grid_ex",
        "openlbm_integrate_spec_ex",
        "openlbm_integrate_grid_ex",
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

    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: fake_legacy_core)

    with DryLBM(truncation=3, nlev=2, pi_damping=0.0, num_threads=1) as model:
        # 1. Grid-only and spectral/operator operations work cleanly
        assert model.lat.shape == (model.nlat,)
        assert model.lon.shape == (model.nlon,)
        assert model.sigma.shape == (model.nlev,)
        y0 = model.apply_operator(np.zeros(model.state_size, dtype=np.float64))
        assert np.all(y0 == 0.0)

        # 2. Legacy solve_steady_spec path: reports legacy diagnostics, pinned_* unavailable (None)
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[2 * model.nlev * model.nmodes + 2] = 1e-5
        x_spec, info_ss = model.solve_steady_spec(
            f_spec, tol=1e-10, max_iter=100, solver=SolverType.GMRES
        )
        assert np.all(np.isfinite(x_spec))
        assert info_ss.converged is True
        assert info_ss.iterations >= 1
        assert info_ss.matvecs >= 1
        assert info_ss.rel_residual < 1e-10
        assert info_ss.pinned_converged is None
        assert info_ss.pinned_rel_residual is None
        assert info_ss.pinned_abs_residual is None

        # Incompatible forcing on legacy path also leaves pinned_* as None rather than fabricating
        f_incompat = np.zeros(model.state_size, dtype=np.float64)
        f_incompat[3 * model.nlev * model.nmodes] = 1e-8
        _, info_incompat = model.solve_steady_spec(
            f_incompat, tol=1e-10, max_iter=50, solver=SolverType.GMRES
        )
        assert info_incompat.converged is False
        assert info_incompat.pinned_converged is None
        assert info_incompat.pinned_rel_residual is None
        assert info_incompat.pinned_abs_residual is None

        # 3. Legacy solve_steady (grid) path
        f_T = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        f_T[0, :, :] = 1e-5 * np.cos(np.deg2rad(model.lat))[:, None]
        res_grid = model.solve_steady(forcing_T=f_T, tol=1e-8, max_iter=100, solver=SolverType.GMRES)
        info_sg = res_grid["info"]
        assert info_sg.converged is True
        assert info_sg.pinned_converged is None
        assert info_sg.pinned_rel_residual is None
        assert info_sg.pinned_abs_residual is None

        # Metadata extraction omits unavailable pinned_* attributes rather than fabricating or raising
        attrs = model._extract_result_attrs(res_grid)
        assert "converged" in attrs
        assert "rel_residual" in attrs
        assert "pinned_converged" not in attrs
        assert "pinned_rel_residual" not in attrs
        assert "pinned_abs_residual" not in attrs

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

    # 6. Partial Ex availability: hiding only solve_steady_spec_ex still uses Ex for the other 3 calls
    partial_core = object.__new__(core.OpenLBMLib)
    partial_core.path = real_core.path
    partial_core.lib = _LegacyLibProxy(real_core.lib, {"openlbm_solve_steady_spec_ex"})
    partial_core._bind()
    assert partial_core.has_solve_steady_spec_ex is False
    assert partial_core.has_solve_steady_grid_ex is True
    assert partial_core.has_integrate_spec_ex is True
    assert partial_core.has_integrate_grid_ex is True
    assert partial_core.has_solve_info_ex is False

    monkeypatch.setattr(model_mod, "get_lib", lambda _path=None: partial_core)
    with DryLBM(truncation=3, nlev=2, pi_damping=0.0, num_threads=1) as model:
        f_spec = np.zeros(model.state_size, dtype=np.float64)
        f_spec[2 * model.nlev * model.nmodes + 2] = 1e-5
        _, info_legacy_spec = model.solve_steady_spec(f_spec, tol=1e-10, max_iter=100)
        assert info_legacy_spec.pinned_converged is None
        _, info_ex_int = model.integrate_spec(f_spec=f_spec, dt=600.0, nsteps=2, scheme=TimeScheme.RK4)
        assert info_ex_int.pinned_converged is True
        assert info_ex_int.pinned_rel_residual is not None
        assert info_ex_int.pinned_abs_residual is not None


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


def test_drylbm_fallback_with_v01_library_without_v2_symbols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DryLBM falls back to v0.1 openlbm_create for LEGACY_MIDPOINT and rejects V2-only requests."""
    import numpy as np
    from openlbm import DryLBM, VerticalScheme

    real_core = core.get_lib()
    assert real_core.has_config_v2 is True
    assert real_core.has_vertical_grid is True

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
    fake_legacy_core._bind()
    assert fake_legacy_core.has_config_v2 is False
    assert fake_legacy_core.has_vertical_grid is False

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

    # Explicit LEGACY_MIDPOINT without custom sigma_half works end-to-end via v0.1 openlbm_create
    with DryLBM(truncation=7, nlev=20, vertical_scheme=VerticalScheme.LEGACY_MIDPOINT) as m_old:
        assert m_old.vertical_scheme == VerticalScheme.LEGACY_MIDPOINT
        assert np.max(np.abs(m_old.sigma_half - ref_sigma_half)) < 1e-14
        assert np.max(np.abs(m_old.dsigma - ref_dsigma)) < 1e-14
        assert np.max(np.abs(m_old.hydro_G - ref_hydro_g)) < 1e-13
        assert np.max(np.abs(m_old.omega_W - ref_omega_w)) < 1e-14
        y = m_old.apply_operator(np.zeros(m_old.state_size, dtype=np.float64))
        assert np.all(y == 0.0)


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
    assert "delvewheel" in win["before-build"]
    repair_cmd = win["repair-wheel-command"]
    assert "delvewheel repair" in repair_cmd
    assert "--analyze-existing" in repair_cmd
    assert "{dest_dir}" in repair_cmd
    assert "{wheel}" in repair_cmd

