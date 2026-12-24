"""Shared wheel archive inspection and isolated venv smoke-test runner for CI."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

WHEEL_GLOB = "openlbm-*-py3-none-*.whl"

SMOKE_CODE = (
    "import importlib.metadata, os, sys\n"
    "from pathlib import Path\n"
    "import numpy as np, openlbm\n"
    "label = sys.argv[1]\n"
    "metadata_version = importlib.metadata.version('openlbm')\n"
    "expected_version = os.environ.get('OPENLBM_SMOKE_EXPECTED_VERSION')\n"
    "venv_root_raw = os.environ.get('OPENLBM_SMOKE_VENV_ROOT')\n"
    "if venv_root_raw:\n"
    "    venv_root = Path(venv_root_raw).resolve()\n"
    "    lib_path = openlbm.find_library().resolve()\n"
    "    assert lib_path.is_file() and lib_path.is_relative_to(venv_root), (\n"
    "        f'Expected bundled lib in {venv_root}, loaded {lib_path}'\n"
    "    )\n"
    "    expected_lib_name = os.environ.get('OPENLBM_SMOKE_EXPECTED_LIB_NAME')\n"
    "    if expected_lib_name:\n"
    "        assert lib_path.name == expected_lib_name, (\n"
    "            f'Expected {expected_lib_name}, loaded {lib_path}'\n"
    "        )\n"
    "with openlbm.DryLBM(truncation=7, nlev=5) as m:\n"
    "    assert metadata_version == openlbm.__version__ == m.version, (\n"
    "        metadata_version, openlbm.__version__, m.version\n"
    "    )\n"
    "    if expected_version:\n"
    "        assert metadata_version == expected_version, (\n"
    "            metadata_version, expected_version\n"
    "        )\n"
    "    q = np.zeros((m.nlev, m.nlat, m.nlon))\n"
    "    q[2] = 1e-5 * np.exp(-0.5 * (m.lat[:, None] / 15.0) ** 2)\n"
    "    res = m.solve_steady(forcing_T=q, tol=1e-8, max_iter=100)\n"
    "    assert res['info'].converged\n"
    "    expected_omp = os.environ.get('OPENLBM_SMOKE_EXPECTED_OPENMP_DLL')\n"
    "    if sys.platform == 'win32' and expected_omp:\n"
    "        import ctypes\n"
    "        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)\n"
    "        kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]\n"
    "        kernel32.GetModuleHandleW.restype = ctypes.c_void_p\n"
    "        kernel32.GetModuleFileNameW.argtypes = [\n"
    "            ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32\n"
    "        ]\n"
    "        kernel32.GetModuleFileNameW.restype = ctypes.c_uint32\n"
    "        handle = kernel32.GetModuleHandleW(expected_omp)\n"
    "        assert handle, (\n"
    "            f'Expected bundled OpenMP runtime {expected_omp} to be loaded in process'\n"
    "        )\n"
    "        buf = ctypes.create_unicode_buffer(32768)\n"
    "        nchars = kernel32.GetModuleFileNameW(handle, buf, len(buf))\n"
    "        assert nchars > 0, (\n"
    "            f'GetModuleFileNameW failed for {expected_omp}: {ctypes.get_last_error()}'\n"
    "        )\n"
    "        omp_path = Path(buf.value).resolve()\n"
    "        if venv_root_raw:\n"
    "            assert omp_path.is_relative_to(Path(venv_root_raw).resolve()), (\n"
    "                f'Expected bundled OpenMP runtime inside {venv_root_raw}, loaded {omp_path}'\n"
    "            )\n"
    "        assert omp_path.parent.name == 'openlbm.libs', (\n"
    "            f'Expected OpenMP runtime in openlbm.libs/, loaded {omp_path}'\n"
    "        )\n"
    "        print('Verified bundled Windows OpenMP runtime loaded from wheel:', omp_path)\n"
    "    print(f'{label} smoke test passed:', metadata_version, openlbm.__version__, m.version)\n"
)


def expected_shared_library(platform: str | None = None) -> str:
    """Return the expected bundled shared library path inside the wheel."""
    target_platform = sys.platform if platform is None else platform
    return "openlbm/openlbm.dll" if target_platform == "win32" else "openlbm/libopenlbm.so"


def find_wheel(wheel_dir: Path) -> Path:
    """Resolve wheel_dir and return the single matching OpenLBM wheel."""
    resolved_dir = Path(wheel_dir).resolve()
    wheels = sorted(resolved_dir.glob(WHEEL_GLOB))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected 1 py3-none wheel in {resolved_dir}, found {wheels}")
    return wheels[0]


def check_wheel_filename(
    wheel: Path,
    expected_version: str,
    platform: str | None = None,
) -> None:
    """Verify that the wheel filename matches the expected version and platform tag."""
    target_platform = sys.platform if platform is None else platform
    if target_platform == "win32":
        expected_name = f"openlbm-{expected_version}-py3-none-win_amd64.whl"
        if wheel.name != expected_name:
            raise RuntimeError(f"Expected {expected_name}, got {wheel.name}")
    else:
        expected_prefix = f"openlbm-{expected_version}-py3-none-manylinux_2_28_"
        if not (wheel.name.startswith(expected_prefix) and wheel.name.endswith(".whl")):
            raise RuntimeError(
                f"Expected manylinux_2_28 wheel matching {expected_prefix}*.whl, got {wheel.name}"
            )


def _find_bundled_vcomp(names: Sequence[str]) -> list[str]:
    """Return name-mangled delvewheel vcomp140-*.dll entries under openlbm.libs/."""
    return [
        name
        for name in names
        if name.startswith("openlbm.libs/")
        and re.fullmatch(r"vcomp140-[0-9a-f]+\.dll", Path(name).name.lower())
    ]


def check_wheel_contents(
    wheel: Path,
    platform: str | None = None,
    *,
    check_delvewheel: bool = False,
) -> None:
    """Verify that the wheel archive contains the expected native shared library.

    When ``check_delvewheel`` is True on Windows (``win32``), also verifies that
    delvewheel bundled a name-mangled ``vcomp140-<hex>.dll`` under
    ``openlbm.libs/`` and injected its DLL loader patch into
    ``openlbm/__init__.py``.
    """
    target_platform = sys.platform if platform is None else platform
    expected_lib = expected_shared_library(target_platform)
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
        init_source = (
            zf.read("openlbm/__init__.py").decode("utf-8")
            if check_delvewheel and target_platform == "win32" and "openlbm/__init__.py" in names
            else ""
        )
    if expected_lib not in names:
        raise RuntimeError(f"Missing {expected_lib} in {wheel}: {names}")
    if check_delvewheel and target_platform == "win32":
        bundled_vcomp = _find_bundled_vcomp(names)
        if not bundled_vcomp:
            raise RuntimeError(
                f"Missing bundled name-mangled vcomp140-*.dll in openlbm.libs/ of {wheel}: {names}"
            )
        if "# start delvewheel patch" not in init_source:
            raise RuntimeError(
                f"Missing delvewheel DLL loader patch in openlbm/__init__.py of {wheel}"
            )


def clean_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of the environment with PYTHONPATH and OPENLBM_LIB stripped."""
    source = os.environ if environ is None else environ
    return {k: v for k, v in source.items() if k.upper() not in {"PYTHONPATH", "OPENLBM_LIB"}}


def verify_wheel(
    wheel_dir: Path,
    label: str = "Wheel",
    *,
    check_delvewheel: bool = False,
    expected_version: str | None = None,
) -> None:
    """Inspect a built OpenLBM wheel and smoke-test it inside an isolated venv."""
    wheel = find_wheel(wheel_dir)
    if expected_version is not None:
        check_wheel_filename(wheel, expected_version)
    check_wheel_contents(wheel, check_delvewheel=check_delvewheel)

    is_windows = sys.platform == "win32"
    expected_openmp_dll = ""
    if check_delvewheel and is_windows:
        with zipfile.ZipFile(wheel) as zf:
            bundled_vcomp = _find_bundled_vcomp(zf.namelist())
        if bundled_vcomp:
            expected_openmp_dll = Path(bundled_vcomp[0]).name

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp).resolve()
        venv_dir = tmp_dir / "venv"
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)

        bin_dir = venv_dir / ("Scripts" if is_windows else "bin")
        venv_python = bin_dir / ("python.exe" if is_windows else "python")
        venv_cli = bin_dir / ("openlbm.exe" if is_windows else "openlbm")

        env = clean_env()
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", "--upgrade", "pip"],
            check=True,
            env=env,
        )
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", str(wheel)],
            check=True,
            env=env,
        )
        smoke_env = dict(env)
        smoke_env["OPENLBM_SMOKE_VENV_ROOT"] = str(venv_dir)
        smoke_env["OPENLBM_SMOKE_EXPECTED_LIB_NAME"] = Path(expected_shared_library()).name
        if expected_version is not None:
            smoke_env["OPENLBM_SMOKE_EXPECTED_VERSION"] = expected_version
        if expected_openmp_dll:
            smoke_env["OPENLBM_SMOKE_EXPECTED_OPENMP_DLL"] = expected_openmp_dll
        subprocess.run(
            [str(venv_python), "-c", SMOKE_CODE, label],
            cwd=tmp_dir,
            check=True,
            env=smoke_env,
        )
        subprocess.run([str(venv_cli), "--help"], cwd=tmp_dir, check=True, env=env)
        subprocess.run(
            [str(venv_cli), "info", "-T", "7", "-L", "5"],
            cwd=tmp_dir,
            check=True,
            env=env,
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for wheel smoke testing."""
    parser = argparse.ArgumentParser(
        description=(
            "Inspect and smoke-test a built OpenLBM wheel in an isolated virtual environment."
        )
    )
    parser.add_argument(
        "--wheel-dir",
        type=Path,
        required=True,
        help="Directory containing the built openlbm-*-py3-none-*.whl artifact.",
    )
    parser.add_argument(
        "--label",
        default="Wheel",
        help="Label printed in the smoke-test pass message (default: Wheel).",
    )
    parser.add_argument(
        "--check-delvewheel",
        action="store_true",
        help=(
            "On Windows, also verify delvewheel bundled vcomp140-*.dll "
            "and patched openlbm/__init__.py."
        ),
    )
    parser.add_argument(
        "--expected-version",
        default=None,
        help="Optional expected release version to enforce on wheel filename and runtime parity.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    if args.expected_version is not None:
        verify_wheel(
            args.wheel_dir,
            label=args.label,
            check_delvewheel=args.check_delvewheel,
            expected_version=args.expected_version,
        )
    else:
        verify_wheel(args.wheel_dir, label=args.label, check_delvewheel=args.check_delvewheel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
