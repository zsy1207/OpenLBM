"""Check optional AIM on an exact wheel, separately from its default install."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import importlib.util
import sys
import zipfile
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_installed(openlbm, model, wheel, expected_version, *, windows_runtime):
    prefix = Path(sys.prefix).resolve()
    package = Path(openlbm.__file__).resolve().parent
    require(package.is_relative_to(prefix), "package outside isolated venv")
    native = package / ("openlbm.dll" if sys.platform == "win32" else "libopenlbm.so")
    require(
        model._core.path.resolve() == openlbm.find_library().resolve() == native,
        "native library lookup escaped exact wheel",
    )
    version = importlib.metadata.version("openlbm")
    require(version == openlbm.__version__ == model.version, "package/native version mismatch")
    if expected_version is not None:
        require(version == expected_version, "unexpected package version")
    data = native.read_bytes()
    with zipfile.ZipFile(wheel) as archive:
        require(data == archive.read("openlbm/" + native.name), "native bytes differ from wheel")
        for name in archive.namelist():
            if name.startswith("openlbm/") and name.endswith(".py"):
                require(
                    archive.read(name) == (package.parent / name).read_bytes(),
                    "installed Python binding differs from wheel: " + name,
                )
        if windows_runtime:
            runtime_member = "openlbm.libs/vcomp140.dll"
            runtime = package.parent / runtime_member
            runtime_data = runtime.read_bytes()
            require(runtime_data == archive.read(runtime_member), "Windows runtime bytes differ")
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
            kernel.GetModuleHandleW.restype = ctypes.c_void_p
            kernel.GetModuleFileNameW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_wchar_p,
                ctypes.c_uint32,
            ]
            kernel.GetModuleFileNameW.restype = ctypes.c_uint32

            def module_path(handle):
                buf = ctypes.create_unicode_buffer(32768)
                n = kernel.GetModuleFileNameW(handle, buf, len(buf))
                require(0 < n < len(buf), "cannot identify loaded DLL")
                return Path(buf.value).resolve()

            # The default wheel gate separately verifies every OpenMP IAT slot.
            # Here check the actual DLL and runtime identity with SciPy present.
            require(module_path(model._core.lib._handle) == native, "wrong loaded native DLL")
            handle = kernel.GetModuleHandleW("vcomp140.dll")
            require(
                handle and module_path(handle) == runtime.resolve(), "wrong loaded vcomp140 DLL"
            )
    print(
        "AIM wheel identity:",
        version,
        hashlib.sha256(data).hexdigest(),
        hashlib.sha256(wheel.read_bytes()).hexdigest(),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheel", type=Path, required=True)
    p.add_argument("--expected-version")
    p.add_argument("--mode", choices=("default", "aim"), required=True)
    args = p.parse_args()
    has_scipy = importlib.util.find_spec("scipy") is not None
    require(has_scipy == (args.mode == "aim"), "unexpected SciPy availability")
    if has_scipy:
        # Import the actual LAPACK runtime before constructing the native model.
        scipy = importlib.import_module("scipy")
        importlib.import_module("scipy.linalg.lapack")
        require(
            Path(scipy.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()),
            "SciPy imported outside isolated venv",
        )
        print("AIM optional SciPy:", importlib.metadata.version("scipy"), flush=True)

    # On the optional path LAPACK has actually loaded before the OpenLBM
    # package (and hence before any bundled Windows runtime loader).
    import openlbm
    from openlbm import DryLBM
    from openlbm.legacy_aim import LegacyAIMDry
    from openlbm.legacy_aim_steady import LegacyAIMSteadyDry, scalar_zonal_basic_state

    K, T = 2, 3
    half = np.linspace(1, 0, K + 1)
    sigma = (half[:-1] + half[1:]) / 2
    config = dict(
        truncation=T,
        nlev=K,
        sigma=sigma,
        sigma_half=half,
        vertical_scheme="ARAKAWA_SUAREZ",
        hdiff_momentum_mode="historical_shifted",
        hdiff_order=2,
        hdiff_efold_sec=86400,
        pi_damping=0.0,
        num_threads=1,
        transient_only=True,
        rayleigh_vor=np.full(K, 3e-6),
        rayleigh_div=np.full(K, 2e-6),
        newtonian_T=np.full(K, 5e-6),
    )
    with DryLBM(**config) as full, DryLBM(**config) as zone:
        lat, lon = np.meshgrid(np.deg2rad(full.lat), np.deg2rad(full.lon), indexing="ij")
        full.set_basic_state(
            u=np.broadcast_to(8 * np.cos(lat) + 1.5 * np.cos(lon), (K, *lat.shape)).copy(),
            v=np.broadcast_to(0.75 * np.sin(lon), (K, *lat.shape)).copy(),
            T=220 + 60 * sigma[:, None, None] + 3 * np.sin(lat) + 4 * np.cos(lon),
            ps=100000 + 700 * np.sin(lat) ** 2 + 500 * np.cos(lon),
            warn_subtruncation=False,
        )
        zone.set_basic_state(
            **scalar_zonal_basic_state(full), warn_subtruncation=False, spectral_truncate=False
        )
        flags = dict(
            delta=2400,
            classic_omit_cross_ke=True,
            subtract_arithmetic_temperature_mean=True,
            vor_tau_days=1000,
            div_tau_days=1000,
            temperature_tau_days=1000,
        )
        F = LegacyAIMDry(full, **flags)
        Z = LegacyAIMDry(zone, fast_reference_temperature=F.reference_temperature, **flags)
        solver = LegacyAIMSteadyDry(F, Z)
        rng = np.random.default_rng(4162)
        f = np.zeros((3 * K + 1, full.nmodes))
        f[: 2 * K, 1:] = rng.normal(size=(2 * K, full.nmodes - 1)) * 1e-12
        f[2 * K : 3 * K, 1:] = rng.normal(size=(K, full.nmodes - 1)) * 1e-6
        f = f.ravel()
        zero = solver.solve(np.zeros_like(f))
        require(
            zero.converged and zero.verification == "analytic_zero" and not np.any(zero.state_spec),
            "analytic-zero AIM solve failed",
        )
        if args.mode == "default":
            try:
                solver.solve(f, tol=1e-10)
            except ImportError as exc:
                require("openlbm[aim]" in str(exc), "missing optional install guidance")
            else:
                raise RuntimeError("nonzero AIM must request SciPy in the default installation")
            print("Default wheel has no SciPy; optional AIM install guidance verified", flush=True)
        else:
            result = solver.solve(f, tol=1e-10, restart=32, max_iter=180)
            x = result.state_spec
            require(np.isfinite(x).all() and np.any(x), "expected finite nonzero AIM response")
            # Recompute the target from direct per-order actions, not the solver's
            # optimized target, private norm, convergence flag or returned residual.
            order = np.concatenate(
                [np.zeros(T + 1, dtype=int)]
                + [np.full(2 * (T - m + 1), m) for m in range(1, T + 1)]
            )
            view = x.reshape(-1, full.nmodes)
            W = np.zeros_like(view)
            for m in range(T + 1):
                part = np.zeros_like(view)
                part[:, order == m] = view[:, order == m]
                W += Z.sample_zonal_matrix_tendency(part.ravel(), zonal_order=m).reshape(view.shape)
            rhs = F.modify_forcing(f)
            full_action = F.apply_operator(x)
            residual = full_action - Z.apply_operator(x) + W.ravel() + rhs
            scales = np.asarray([1e-6] * (2 * K) + [1.0] * K + [1e-3])[:, None]

            def scaled(value):
                return value.reshape(-1, full.nmodes) / scales

            # The documented discrete equation excludes the degree-zero slot.
            # The modern equation is an unprojected, separately scaled diagnostic.
            denominator = np.linalg.norm(scaled(rhs)[:, 1:])
            require(denominator > 0 and np.isfinite(denominator), "degenerate AIM source")
            relative = np.linalg.norm(scaled(residual)[:, 1:]) / denominator
            full_relative = np.linalg.norm(scaled(residual)) / denominator
            require(
                result.converged
                and result.verification == "independent_streamed_same_order"
                and result.iterations > 0
                and relative <= 1e-10
                and full_relative <= 1e-10
                and result.relative_projected_discrete_residual <= 1e-10,
                f"nonzero AIM discrete residual did not converge: {relative}",
            )
            np.testing.assert_array_equal(result.projected_discrete_residual_spec, residual)
            stage = full_action + rhs
            modern = full.apply_operator(x) + f
            np.testing.assert_array_equal(result.projected_full_stage_residual_spec, stage)
            np.testing.assert_array_equal(result.unprojected_modern_residual_spec, modern)
            stage_relative = np.linalg.norm(scaled(stage)[:, 1:]) / denominator
            modern_relative = np.linalg.norm(scaled(modern)) / np.linalg.norm(scaled(f))
            require(
                np.isfinite(stage_relative) and np.isfinite(modern_relative),
                "nonfinite separate AIM diagnostics",
            )
            print(
                "Installed optional AIM NEW discrete equation:",
                "iterations",
                result.iterations,
                "independent relative residual",
                relative,
                "including n=0:",
                full_relative,
                "full-stage diagnostic:",
                stage_relative,
                "unprojected modern diagnostic:",
                modern_relative,
                "(only discrete residual gated; not old executable parity)",
                flush=True,
            )
        check_installed(
            openlbm,
            full,
            args.wheel,
            args.expected_version,
            windows_runtime=sys.platform == "win32",
        )


if __name__ == "__main__":
    main()
