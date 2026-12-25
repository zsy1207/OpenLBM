"""Shared wheel archive inspection and isolated venv smoke-test runner for CI."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

WHEEL_GLOB = "openlbm-*-py3-none-*.whl"

SMOKE_CODE = (
    "import hashlib, importlib.metadata, os, sys\n"
    "from pathlib import Path\n"
    "import numpy as np, openlbm\n"
    "label = sys.argv[1]\n"
    "metadata_version = importlib.metadata.version('openlbm')\n"
    "expected_version = os.environ.get('OPENLBM_SMOKE_EXPECTED_VERSION')\n"
    "venv_root = Path(os.environ['OPENLBM_SMOKE_VENV_ROOT']).resolve()\n"
    "expected_lib_name = os.environ['OPENLBM_SMOKE_EXPECTED_LIB_NAME']\n"
    "expected_lib_sha = os.environ['OPENLBM_SMOKE_EXPECTED_LIB_SHA256']\n"
    "package_dir = Path(openlbm.__file__).resolve().parent\n"
    "expected_path = (package_dir / expected_lib_name).resolve()\n"
    "if not package_dir.is_relative_to(venv_root) or expected_path.parent != package_dir:\n"
    "    raise RuntimeError(f'Expected native library in installed package under {venv_root}, got {expected_path}')\n"
    "def verify_native(path):\n"
    "    path = Path(path).resolve()\n"
    "    if path != expected_path or not path.is_file():\n"
    "        raise RuntimeError(f'Expected bundled library {expected_path}, loaded {path}')\n"
    "    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()\n"
    "    if actual_sha != expected_lib_sha:\n"
    "        raise RuntimeError(f'Native library SHA-256 mismatch: expected {expected_lib_sha}, got {actual_sha}')\n"
    "verify_native(openlbm.find_library())\n"
    "with openlbm.DryLBM(truncation=7, nlev=5) as m:\n"
    "    verify_native(m._core.path)\n"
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
    "    if sys.platform == 'win32':\n"
    "        import ctypes\n"
    "        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)\n"
    "        kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]\n"
    "        kernel32.GetModuleHandleW.restype = ctypes.c_void_p\n"
    "        kernel32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]\n"
    "        kernel32.GetModuleFileNameW.restype = ctypes.c_uint32\n"
    "        def loaded_module_path(handle):\n"
    "            buf = ctypes.create_unicode_buffer(32768)\n"
    "            nchars = kernel32.GetModuleFileNameW(handle, buf, len(buf))\n"
    "            if not 0 < nchars < len(buf):\n"
    "                raise RuntimeError(f'GetModuleFileNameW failed: {ctypes.get_last_error()}')\n"
    "            return Path(buf.value).resolve()\n"
    "        verify_native(loaded_module_path(m._core.lib._handle))\n"
    "        if expected_omp:\n"
    "            handle = kernel32.GetModuleHandleW(expected_omp)\n"
    "            assert handle, f'Expected bundled OpenMP runtime {expected_omp} to be loaded in process'\n"
    "            omp_path = loaded_module_path(handle)\n"
    "            assert omp_path.is_relative_to(venv_root), (\n"
    "                f'Expected bundled OpenMP runtime inside {venv_root}, loaded {omp_path}'\n"
    "            )\n"
    "            assert omp_path.parent.name == 'openlbm.libs', (\n"
    "                f'Expected OpenMP runtime in openlbm.libs/, loaded {omp_path}'\n"
    "            )\n"
    "            print('Verified bundled Windows OpenMP runtime loaded from wheel:', omp_path)\n"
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


WINDOWS_RUNTIME_MEMBERS = {
    "openlbm.libs/msvcp140.dll",
    "openlbm.libs/vcruntime140.dll",
    "openlbm.libs/vcruntime140_1.dll",
    "openlbm.libs/vcomp140.dll",
}


def check_wheel_contents(
    wheel: Path,
    platform: str | None = None,
    *,
    check_delvewheel: bool = False,
) -> None:
    """Verify that the wheel archive contains the expected native shared library.

    When ``check_delvewheel`` is True on Windows (``win32``), also verifies that
    delvewheel bundled the exact unmodified runtime DLL inventory under
    ``openlbm.libs/`` and injected its DLL loader patch into
    ``openlbm/__init__.py``. The actual repair proof is checked separately.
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
    if names.count(expected_lib) != 1:
        raise RuntimeError(f"Expected exactly one {expected_lib} in {wheel}: {names}")
    if check_delvewheel and target_platform == "win32":
        expected = {expected_lib, *WINDOWS_RUNTIME_MEMBERS}
        dlls = [n for n in names if n.lower().endswith(".dll")]
        if len(dlls) != len(expected) or set(dlls) != expected:
            raise RuntimeError(
                f"Expected exact unmodified Windows runtime DLL inventory in {wheel}: {dlls}"
            )
        if "# start delvewheel patch" not in init_source:
            raise RuntimeError(
                f"Missing delvewheel DLL loader patch in openlbm/__init__.py of {wheel}"
            )


def clean_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Strip inherited module/library overrides and smoke-test context, case-insensitively."""
    source = os.environ if environ is None else environ
    return {
        k: v
        for k, v in source.items()
        if k.upper()
        not in {
            "PYTHONPATH",
            "PYTHONHOME",
            "PYTHONOPTIMIZE",
            "PYTHONUSERBASE",
            "OPENLBM_LIB",
            "LD_LIBRARY_PATH",
            "LD_PRELOAD",
            "VIRTUAL_ENV",
            "KMP_DUPLICATE_LIB_OK",
        }
        and not k.upper().startswith(("OPENLBM_SMOKE_", "ECCODES_", "GRIB_", "CONDA_", "MAMBA_"))
    }


def verify_wheel(
    wheel_dir: Path,
    label: str = "Wheel",
    *,
    check_delvewheel: bool = False,
    expected_version: str | None = None,
    windows_repair_proof: Path | None = None,
) -> None:
    """Inspect a built OpenLBM wheel and smoke-test it inside an isolated venv."""
    wheel = find_wheel(wheel_dir)
    if expected_version is not None:
        check_wheel_filename(wheel, expected_version)
    check_wheel_contents(wheel, check_delvewheel=check_delvewheel)
    expected_lib = expected_shared_library()
    with zipfile.ZipFile(wheel) as zf:
        expected_lib_sha = hashlib.sha256(zf.read(expected_lib)).hexdigest()

    is_windows = sys.platform == "win32"
    expected_openmp_dll = ""
    windows_gate = Path(__file__).resolve().with_name("verify_windows_wheel_runtime.py")
    if check_delvewheel and is_windows:
        if windows_repair_proof is None or not windows_repair_proof.is_file():
            raise RuntimeError("missing mandatory Windows repair proof")
        windows_repair_proof = windows_repair_proof.resolve()
        subprocess.run(
            [
                sys.executable,
                str(windows_gate),
                "--wheel",
                str(wheel),
                "--proof",
                str(windows_repair_proof),
                "--archive-only",
            ],
            check=True,
            env=clean_env(),
        )
        expected_openmp_dll = "vcomp140.dll"
    elif windows_repair_proof is not None:
        raise RuntimeError("Windows repair proof is only valid for a repaired Windows wheel")
    if check_delvewheel and not is_windows:
        linux_gate = Path(__file__).resolve().with_name("repair_manylinux_wheel.py")
        subprocess.run(
            [sys.executable, str(linux_gate), "--wheel", str(wheel), "--verify-only"],
            check=True,
            env=clean_env(),
        )

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp).resolve()
        venv_dir = tmp_dir / "venv"
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)

        bin_dir = venv_dir / ("Scripts" if is_windows else "bin")
        venv_python = bin_dir / ("python.exe" if is_windows else "python")
        venv_cli = bin_dir / ("openlbm.exe" if is_windows else "openlbm")

        env = clean_env()
        if check_delvewheel and is_windows:
            # Do not borrow a compiler/conda/JDK runtime from the runner PATH.
            windows_root = Path(os.environ["SystemRoot"])
            env["PATH"] = os.pathsep.join(
                map(str, (bin_dir, windows_root / "System32", windows_root))
            )
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", "--upgrade", "pip"],
            check=True,
            env=env,
        )
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", "--only-binary=:all:", str(wheel)],
            check=True,
            env=env,
        )
        smoke_env = dict(env)
        smoke_env["OPENLBM_SMOKE_VENV_ROOT"] = str(venv_dir)
        smoke_env["OPENLBM_SMOKE_EXPECTED_LIB_NAME"] = Path(expected_lib).name
        smoke_env["OPENLBM_SMOKE_EXPECTED_LIB_SHA256"] = expected_lib_sha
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
        if check_delvewheel:
            subprocess.run(
                [str(venv_python), "-m", "pip", "check"], cwd=tmp_dir, check=True, env=env
            )
            subprocess.run(
                [str(venv_python), "-m", "eccodes", "selfcheck"], cwd=tmp_dir, check=True, env=env
            )
            io_gate = Path(__file__).resolve().with_name("verify_installed_wheel_io.py")
            io_cmd = [str(venv_python), "-I", str(io_gate), "--wheel", str(wheel)]
            if expected_version is not None:
                io_cmd.extend(["--expected-version", expected_version])
            io_env = {**env, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
            subprocess.run(io_cmd, cwd=tmp_dir, check=True, env=io_env)
        if windows_repair_proof is not None:
            # Validation-only tooling, after the clean default-dependency and I/O checks.
            subprocess.run(
                [
                    str(venv_python),
                    "-m",
                    "pip",
                    "install",
                    "--no-deps",
                    "--only-binary=:all:",
                    "pefile==2024.8.26",
                ],
                cwd=tmp_dir,
                check=True,
                env=env,
            )
            gate_cmd = [
                str(venv_python),
                "-I",
                str(windows_gate),
                "--wheel",
                str(wheel),
                "--proof",
                str(windows_repair_proof),
            ]
            errors = []
            for extra in ([], ["--openlbm-first"]):
                try:
                    subprocess.run([*gate_cmd, *extra], cwd=tmp_dir, check=True, env=env)
                except subprocess.CalledProcessError as exc:
                    errors.append((extra, exc.returncode))
            if errors:
                raise RuntimeError(f"Windows IAT runtime proof failed for import orders: {errors}")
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
        description="Inspect and smoke-test a built OpenLBM wheel in an isolated virtual environment."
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
        help="On Windows, verify the exact unmodified runtime inventory and mandatory repair proof.",
    )
    parser.add_argument(
        "--windows-repair-proof",
        type=Path,
        help="Required matching proof for repaired Windows wheels.",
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
    extra = {}
    if args.expected_version is not None:
        extra["expected_version"] = args.expected_version
    if args.windows_repair_proof is not None:
        extra["windows_repair_proof"] = args.windows_repair_proof
    verify_wheel(args.wheel_dir, label=args.label, check_delvewheel=args.check_delvewheel, **extra)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
