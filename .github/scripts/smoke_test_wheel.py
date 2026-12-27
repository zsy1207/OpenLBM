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


# Historical scientific API must also run from the actual installed artifact.
HISTORY_SMOKE_CODE = """\
# Exercise the packed midpoint on the installed package, independently of pytest.
# The first case has a closed-form answer and the second solves the full
# coupled (not Schur/LU-eliminated) midpoint across both packed chunks.
from openlbm.legacy_history import LegacyTwoLevelTime
from openlbm.legacy_tintgr import LegacyTintgrDry

def verify_history(h):
    for name in ("current_spec", "previous_spec",
                 "current_pressure_anomaly_pa", "previous_pressure_anomaly_pa"):
        a = getattr(h, name)
        assert np.isfinite(a).all() and not a.flags.writeable, name

def synthetic_stepper(truncation, hydro, M, g, s, rv, rd, rt):
    nm = (truncation + 1) ** 2
    return LegacyTwoLevelTime(
        truncation=truncation, delta=1200, radius=6371000.,
        hydro=hydro, temperature_divergence=M, pressure_geopotential=g,
        sigma_thickness=s, rayleigh_vor=rv, rayleigh_div=rd, newtonian_T=rt,
        basic_pressure_pa=np.full((1, nm), 100000.),
        synthesize_log_pressure=lambda x: x.reshape(1, nm),
        analyze_log_pressure=lambda x: x.ravel(),
    )

# A zero-length sum must never enter the batched triangular recurrence.
# This fails deterministically even if an allocator happens to return zeros.
original_einsum = np.einsum
def nonempty_einsum(eq, *operands, **kwargs):
    if eq == "mr,rm->m":
        assert operands[0].shape[1] > 0, "Historical triangular empty reduction"
    return original_einsum(eq, *operands, **kwargs)

np.einsum = nonempty_einsum
try:
    zero = np.zeros((1, 2))
    step = synthetic_stepper(1, np.zeros((1, 1)), np.zeros((1, 1)),
                             np.zeros(1), np.ones(1), zero, zero, zero)
    h = step.start()
    f = np.zeros(step.state_size)
    f[2 * step.nmodes:3 * step.nmodes] = np.arange(1., step.nmodes + 1.)
    for factor, clock in ((600, (1, 0)), (1200, (2, 0)), (2400, (2, 1))):
        h = step.advance(h, f)
        verify_history(h)
        np.testing.assert_array_equal(h.current_spec, f * factor)
        assert (h.bootstrap_stages, h.nominal_step) == clock
    print("Installed historical K1 analytic stages: 3 finite and exact")

    t, k = 23, 4
    degree = np.array([n for order in range(t + 1) for n in range(order, t + 1)
                       for _ in range(1 if order == 0 else 2)])
    nm = len(degree)
    assert nm == 576
    rng = np.random.default_rng(286)
    H = 100. * np.tril(rng.uniform(0.1, 1., (k, k)))
    M = 150. * rng.uniform(0.1, 1., (k, k))
    g = rng.uniform(10000., 30000., k)
    s = np.arange(1., k + 1.)
    s /= s.sum()
    rv, rd, rt = (rng.uniform(1e-6, 8e-5, (k, t + 1)) for _ in range(3))
    step = synthetic_stepper(t, H, M, g, s, rv, rd, rt)
    scale = np.r_[np.full(2 * k, 1e-6), np.ones(k), 1e-3]
    unknown_scale = scale[k:]
    h = step.start((rng.normal(size=(3 * k + 1, nm)) * scale[:, None]).ravel())
    verify_history(h)
    worst_scaled_error = 0.
    for dt in (300, 600, 1200, 1200):
        total = rng.normal(size=(3*k+1, nm)) * scale[:, None] * 1e-5
        old = h.previous_spec.reshape(total.shape)
        now = h.current_spec.reshape(total.shape)
        got = step.advance(h, total.ravel())
        verify_history(got)
        expected = np.empty_like(old)
        for i, n in enumerate(degree):
            z, D, T, pressure = old[:k, i], old[k:2*k, i], old[2*k:3*k, i], old[-1, i]
            az, ad, at, ap = now[:k, i], now[k:2*k, i], now[2*k:3*k, i], now[-1, i]
            lap = -float(n) * (n + 1) / 6371000.**2
            v, d, r = rv[:, n], rd[:, n], rt[:, n]
            C = 1 + 2*dt*r
            Fz = total[:k, i] + v*az
            Fd = total[k:2*k, i] + d*ad + lap*(H @ at + g*ap)
            Ft = total[2*k:3*k, i] + r*at + M @ ad
            Fp = total[-1, i] + s @ ad
            A = np.zeros((2*k+1, 2*k+1))
            A[:k, :k] = np.diag(1+2*dt*d)
            A[:k, k:2*k] = dt*lap*(H*C[None, :]/C[:, None])
            A[:k, -1] = dt*lap*g
            A[k:2*k, :k] = dt*M
            A[k:2*k, k:2*k] = np.diag(C)
            A[-1, :k] = dt*s
            A[-1, -1] = 1.
            rhs = np.r_[(1+dt*d)*D + dt*Fd, (1+dt*r)*T + dt*Ft, pressure + dt*Fp]
            c = np.linalg.solve(A*unknown_scale[None, :]/unknown_scale[:, None],
                                rhs/unknown_scale)*unknown_scale
            expected[:, i] = np.r_[(z + 2*dt*Fz)/(1+2*dt*v),
                                  2*c[:k]-D, 2*c[k:2*k]-T, 2*c[-1]-pressure]
        actual = got.current_spec.reshape(expected.shape)
        np.testing.assert_allclose(actual / scale[:, None], expected / scale[:, None],
                                   rtol=1e-12, atol=1e-13)
        worst_scaled_error = max(worst_scaled_error,
                                 float(np.max(np.abs(actual-expected)/scale[:, None])))
        h = got
    assert (h.bootstrap_stages, h.nominal_step) == (2, 2)
    print("Installed historical K4 T23 full coupled stages: 4 x 576; max scaled error:",
          worst_scaled_error)

    # Actual installed native Gaussian transforms and historical wrapper.
    # Restoring into an independent handle must preserve every history and
    # the default continuous operator must not change after historical runs.
    kwargs = dict(truncation=t, nlev=k, vertical_scheme="arakawa_suarez",
                  hdiff_momentum_mode="historical_shifted", hdiff_order=2,
                  hdiff_efold_sec=43200., pi_damping=0., transient_only=True, num_threads=1)
    with openlbm.DryLBM(**kwargs) as m, openlbm.DryLBM(**kwargs) as n:
        verify_native(m._core.path)
        verify_native(n._core.path)
        for model in (m, n):
            model.set_basic_state_rest(T0_profile=220+70*model.sigma, ps0=100000.)
        forcing = np.zeros(m.state_size)
        force_T = forcing.reshape(3*k+1, nm)[2*k:3*k]
        force_T[:, 1:] = rng.normal(size=(k, nm-1))*1e-8
        assert force_T[:, 512:].any()
        before = m.apply_operator(forcing)
        opts = dict(delta=1200, f_spec=forcing, historic_ke=True, vor_tau_days=1000.,
                    div_tau_days=1000., temperature_tau_days=1000.)
        left = LegacyTintgrDry(m, **opts)
        right = LegacyTintgrDry(n, **opts)
        a = left.start()
        for _ in range(4):
            a = left.advance(a)
            verify_history(a)
        restored = right.restore(left.checkpoint(a))
        for _ in range(2):
            a = left.advance(a)
            restored = right.advance(restored)
            verify_history(a)
            verify_history(restored)
            for name in ("current_spec", "previous_spec",
                         "current_pressure_anomaly_pa", "previous_pressure_anomaly_pa"):
                assert np.array_equal(getattr(a, name), getattr(restored, name)), name
        assert (a.bootstrap_stages, a.nominal_step) == (2, 4)
        assert np.array_equal(m.apply_operator(forcing), before)
    print("Installed historical T23 native checkpoint: finite, bitwise cross-handle, operator unchanged")
finally:
    np.einsum = original_einsum
"""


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
            "OPENLBM_SIMD",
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
            [str(venv_python), "-c", SMOKE_CODE + HISTORY_SMOKE_CODE, label],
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
            # Check that the bare wheel did not install the optional AIM dependency.
            aim_gate = Path(__file__).resolve().with_name("verify_installed_wheel_aim.py")
            aim_cmd = ["-I", str(aim_gate), "--wheel", str(wheel)]
            if expected_version is not None:
                aim_cmd.extend(["--expected-version", expected_version])
            aim_env = {**env, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
            subprocess.run(
                [str(venv_python), *aim_cmd, "--mode", "default"],
                cwd=tmp_dir,
                check=True,
                env=aim_env,
            )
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
                    "capstone==5.0.9",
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

        if check_delvewheel:
            # Test the optional extra in a different clean venv, never by
            # modifying the completed default-install environment. Raw sdist
            # wheel smoke keeps its existing scope.
            aim_venv = tmp_dir / "venv-aim"
            subprocess.run([sys.executable, "-m", "venv", str(aim_venv)], check=True)
            aim_bin = aim_venv / ("Scripts" if is_windows else "bin")
            aim_python = aim_bin / ("python.exe" if is_windows else "python")
            aim_env = dict(aim_env)
            if is_windows:
                windows_root = Path(os.environ["SystemRoot"])
                aim_env["PATH"] = os.pathsep.join(
                    map(str, (aim_bin, windows_root / "System32", windows_root))
                )
            subprocess.run(
                [str(aim_python), "-m", "pip", "install", "--upgrade", "pip"],
                cwd=tmp_dir,
                check=True,
                env=aim_env,
            )
            subprocess.run(
                [str(aim_python), "-m", "pip", "install", "--only-binary=:all:", f"{wheel}[aim]"],
                cwd=tmp_dir,
                check=True,
                env=aim_env,
            )
            subprocess.run(
                [str(aim_python), "-m", "pip", "check"],
                cwd=tmp_dir,
                check=True,
                env=aim_env,
            )
            subprocess.run(
                [str(aim_python), *aim_cmd, "--mode", "aim"],
                cwd=tmp_dir,
                check=True,
                env=aim_env,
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
