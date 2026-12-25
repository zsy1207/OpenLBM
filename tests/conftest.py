"""Shared pytest fixtures and synthetic atmospheric forcing/basic-state helpers."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import sysconfig
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest

# Ensure openlbm python package is importable even before editable install
TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
PYTHON_DIR = REPO_ROOT / "python"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

from _native_helpers import configure_cmake, find_ctest_binary
from synthetic_atmosphere import (
    make_gill_heating as make_gill_heating,
)
from synthetic_atmosphere import (
    make_zonal_basic_state as make_zonal_basic_state,
)


def make_3d_basic_state(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    sigma: np.ndarray,
    u_jet_ms: float = 20.0,
) -> dict[str, np.ndarray]:
    """Create a smooth 3D (zonally asymmetric) basic state with stationary wave-2 structure."""
    bs = make_zonal_basic_state(lat_deg, lon_deg, sigma, u_jet_ms=u_jet_ms)
    lat_rad = np.deg2rad(lat_deg)
    lon_rad = np.deg2rad(lon_deg)
    wave_u = (
        4.0
        * np.exp(-0.5 * ((sigma - 0.30) / 0.20) ** 2)[:, None, None]
        * (np.sin(2.0 * lat_rad)[None, :, None] ** 2)
        * np.cos(2.0 * lon_rad)[None, None, :]
    )
    wave_v = (
        2.0
        * np.exp(-0.5 * ((sigma - 0.30) / 0.20) ** 2)[:, None, None]
        * (np.cos(lat_rad)[None, :, None] ** 2)
        * np.sin(2.0 * lon_rad)[None, None, :]
    )
    wave_T = (
        3.0
        * np.sin(np.pi * np.clip(sigma, 0.0, 1.0))[:, None, None]
        * (np.cos(lat_rad)[None, :, None] ** 2)
        * np.cos(2.0 * lon_rad - 0.4)[None, None, :]
    )
    wave_ps = 300.0 * (np.cos(lat_rad)[:, None] ** 2) * np.cos(2.0 * lon_rad)[None, :]

    bs["u"] = np.ascontiguousarray(bs["u"] + wave_u, dtype=np.float64)
    bs["v"] = np.ascontiguousarray(bs["v"] + wave_v, dtype=np.float64)
    bs["T"] = np.ascontiguousarray(bs["T"] + wave_T, dtype=np.float64)
    bs["ps"] = np.ascontiguousarray(bs["ps"] + wave_ps, dtype=np.float64)
    return bs


def find_installed_openlbm_cli() -> Path | None:
    """Locate the installed ``openlbm`` console script for the active Python environment.

    Checks the directory containing ``sys.executable`` first (covering unactivated virtualenvs),
    then ``sysconfig.get_path("scripts")``. Returns ``None`` if no executable console script
    is installed for the active interpreter.
    """
    names = ("openlbm.exe", "openlbm") if sys.platform == "win32" else ("openlbm",)
    search_dirs: list[Path] = [Path(sys.executable).parent]
    scripts_dir = sysconfig.get_path("scripts")
    if scripts_dir:
        scripts_path = Path(scripts_dir)
        if scripts_path not in search_dirs:
            search_dirs.append(scripts_path)
    for directory in search_dirs:
        for name in names:
            cli_path = directory / name
            if cli_path.is_file() and os.access(cli_path, os.X_OK):
                return cli_path
    return None


def resolve_openlbm_cli() -> list[str]:
    """Return a command prefix to invoke the OpenLBM CLI using the active Python environment.

    Prefers the console script installed alongside ``sys.executable`` and falls back to
    ``[sys.executable, "-m", "openlbm.cli"]`` when the script is not present (for example,
    in source-tree runs without an installed entry point).
    """
    cli_path = find_installed_openlbm_cli()
    if cli_path is not None:
        return [str(cli_path)]
    return [sys.executable, "-m", "openlbm.cli"]


_RLIMIT_AS_PRELUDE = """\
import resource

def _apply_rlimit_as(headroom_bytes: int, *, min_limit_bytes: int = 0) -> tuple[int, int]:
    vm_now = 0
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmSize:"):
                vm_now = int(line.split()[1]) * 1024
                break
    assert vm_now > 0

    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = max(min_limit_bytes, vm_now + headroom_bytes)
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    return soft, hard
"""


def run_rlimit_as_subprocess(
    script: str,
    *,
    env_overrides: Mapping[str, str] | None = None,
    expected_stdout: Sequence[str] = (),
    failure_context: str = "Expected RLIMIT_AS subprocess to exit 0",
) -> subprocess.CompletedProcess[str]:
    """Run a Python script in a subprocess with ``_apply_rlimit_as`` preloaded.

    Skips on non-Linux platforms or when ``resource.RLIMIT_AS`` / ``/proc/self/status``
    are unavailable. Prepends ``PYTHON_DIR`` to ``PYTHONPATH`` and applies optional
    ``env_overrides`` to the child environment.
    """
    if not sys.platform.startswith("linux"):
        pytest.skip("RLIMIT_AS /proc/self/status test is Linux-specific")

    try:
        import resource
    except ImportError:
        pytest.skip("resource module not available on this platform")

    if not hasattr(resource, "RLIMIT_AS") or not Path("/proc/self/status").exists():
        pytest.skip("RLIMIT_AS /proc/self/status test is Linux-specific")

    repo_python = str(PYTHON_DIR)
    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{repo_python}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else repo_python
    )
    if env_overrides:
        env.update(env_overrides)

    full_script = f"{_RLIMIT_AS_PRELUDE}\n{textwrap.dedent(script)}"
    proc = subprocess.run(
        [sys.executable, "-c", full_script],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"{failure_context}, got exit {proc.returncode}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    for marker in expected_stdout:
        assert marker in proc.stdout, (
            f"Missing expected stdout marker {marker!r}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _smoke_official_eccodes(eccodes_mod: object) -> bool:
    """Verify the official ``eccodes`` Python package can create and release a GRIB2 sample."""
    h = None
    try:
        h = eccodes_mod.codes_grib_new_from_samples("GRIB2")
        return h is not None
    finally:
        if h is not None:
            eccodes_mod.codes_release(h)


def has_eccodes() -> bool:
    """Return True if OpenLBM's ecCodes GRIB2 backend can create a GRIB2 sample handle."""
    try:
        import openlbm.io as io_mod
    except Exception:
        return False

    import_eccodes = getattr(io_mod, "_import_eccodes", None)
    if callable(import_eccodes):
        try:
            return _smoke_official_eccodes(import_eccodes())
        except Exception:
            return False

    get_eccodes = getattr(io_mod, "_get_eccodes", None)
    if callable(get_eccodes):
        h = None
        ec = None
        try:
            ec = get_eccodes()
            h = ec.lib.codes_grib_handle_new_from_samples(None, b"GRIB2")
            return bool(h)
        except (ImportError, OSError, RuntimeError):
            return False
        finally:
            if h and ec is not None:
                try:
                    ec.lib.codes_handle_delete(h)
                except Exception:
                    pass

    try:
        import eccodes

        return _smoke_official_eccodes(eccodes)
    except Exception:
        return False


def _is_truthy_env(name: str) -> bool:
    val = os.environ.get(name, "").strip().lower()
    return bool(val) and val not in {"0", "false", "no", "off"}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip @pytest.mark.grib tests when ecCodes is absent, unless strictly required."""
    if _is_truthy_env("OPENLBM_REQUIRE_ECCODES"):
        return

    markexpr = (config.getoption("-m", default="") or "").strip()
    if re.search(r"(?<!not\s)\bgrib\b", markexpr):
        return

    if has_eccodes():
        return

    skip_grib = pytest.mark.skip(
        reason="ecCodes not available (set OPENLBM_REQUIRE_ECCODES=1 or pass -m grib to require)"
    )
    for item in items:
        if item.get_closest_marker("grib") is not None:
            item.add_marker(skip_grib)


@pytest.fixture
def tmp_io_dir(tmp_path: Path) -> Path:
    d = tmp_path / "io_artifacts"
    d.mkdir(parents=True, exist_ok=True)
    return d


class SessionCMakeBuild:
    """Lazily configures and reuses one temporary CMake build directory per pytest session."""

    def __init__(self, build_dir: Path) -> None:
        self.build_dir = build_dir
        self._configured = False
        self._built_targets: set[str] = set()

    def _configure_args(self) -> list[str]:
        args = [
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_TESTING=ON",
            "-DOPENLBM_BUILD_STATIC=ON",
        ]
        for env_var in ("CMAKE_C_COMPILER_LAUNCHER", "CMAKE_CXX_COMPILER_LAUNCHER"):
            launcher = os.environ.get(env_var, "").strip()
            if launcher:
                args.append(f"-D{env_var}={launcher}")
        if sys.platform == "win32":
            debug_fmt = os.environ.get("CMAKE_MSVC_DEBUG_INFORMATION_FORMAT", "Embedded").strip()
            if debug_fmt:
                args.append(f"-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT={debug_fmt}")
        return args

    def ensure_configured(self) -> str:
        cmake = shutil.which("cmake")
        assert cmake is not None, (
            "cmake is required to build C/C++ tests when prebuilt CTest binaries are absent"
        )
        if not self._configured:
            configure_cmake(cmake, REPO_ROOT, self.build_dir, *self._configure_args())
            self._configured = True
        return cmake

    def build_targets(self, *targets: str) -> Path:
        cmake = self.ensure_configured()
        pending = [t for t in targets if t not in self._built_targets]
        if pending:
            bld = subprocess.run(
                [
                    cmake,
                    "--build",
                    str(self.build_dir),
                    "--config",
                    "Release",
                    "--target",
                    *pending,
                    "--parallel",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            assert bld.returncode == 0, (
                f"CMake build failed for {', '.join(pending)}:\n{bld.stdout}\n{bld.stderr}"
            )
            self._built_targets.update(pending)
        return self.build_dir

    def build_ctest_target(self, target_name: str) -> Path:
        self.build_targets(target_name)
        exe_path = find_ctest_binary(target_name, build_dir=self.build_dir)
        assert exe_path is not None, (
            f"Built target '{target_name}' not found under {self.build_dir}"
        )
        return exe_path

    def ensure_installable_libraries(self) -> Path:
        return self.build_targets("openlbm", "openlbm_static")


@pytest.fixture(scope="session")
def session_cmake_build(tmp_path_factory: pytest.TempPathFactory) -> SessionCMakeBuild:
    """Shared lazily-configured CMake build directory for C/C++ fallback tests."""
    return SessionCMakeBuild(tmp_path_factory.mktemp("openlbm_cmake_session"))
