"""T42L20 transient with user-supplied, prepared native-sigma data.

No climate data are included or fetched. See docs/reanalysis_experiments.md.
Projection changes the background; finite integration is not a steady solution.
Both damping profiles use the modern strict dry linear SB/SHIFTED operator;
this is not the optional historical LegacyTintgrDry integrator.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
from openlbm import DryLBM, __version__
from openlbm.core import HdiffMomentumMode, VerticalScheme

DAY = 86400.0
SIGMA = np.array(
    [
        0.995,
        0.97999,
        0.94995,
        0.89988,
        0.82977,
        0.74468,
        0.64954,
        0.54946,
        0.45447,
        0.36948,
        0.29450,
        0.22953,
        0.17457,
        0.12440,
        0.084683,
        0.0598005,
        0.0449337,
        0.0349146,
        0.02488,
        0.00829901,
    ]
)
HALF = np.array(
    [
        1.0,
        0.99,
        0.97,
        0.93,
        0.87,
        0.79,
        0.70,
        0.60,
        0.50,
        0.41,
        0.33,
        0.26,
        0.20,
        0.15,
        0.10,
        0.07,
        0.05,
        0.04,
        0.03,
        0.02,
        0.0,
    ]
)
CAP = {"u": 100.0, "v": 100.0, "T": 50.0, "relative_ps": 0.10}
WARN = {"u": 50.0, "v": 50.0, "T": 15.0, "relative_ps": 0.05}
FIG_S8_SHA = "50a7404c462fa4722251fdec8434ff65632f67c5c4174814831ebb0c3176d0fb"
CONSTANT_FIELDS = ("radius", "omega", "gravity", "r_gas", "cp", "p_ref")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def jsonable(value):
    if dataclasses.is_dataclass(value):
        return jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [jsonable(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def save_json(path: Path, value) -> None:
    with path.open("x") as stream:
        json.dump(jsonable(value), stream, indent=2, allow_nan=False)
        stream.write("\n")


def gaussian_heating(sigma, lat, lon):
    """October example: native-sampled maximum exactly 4 K day**-1 (K/s)."""
    dx = (lon - 135.0 + 180.0) % 360.0 - 180.0
    dy = lat - 30.0
    dz = sigma - 0.45447
    q = np.exp(
        -0.5
        * (
            (dx[None, None, :] / 10.0) ** 2
            + (dy[None, :, None] / 6.0) ** 2
            + (dz[:, None, None] / 0.15) ** 2
        )
    )
    return q / q.max() * (4.0 / DAY)


def damping_options(profile: str, threads: int) -> dict:
    if profile == "classic":
        tau = np.array([0.5, 0.5, 0.5, 5.0] + [30.0] * 14 + [1.0, 0.5])
        temperature = 1.0 / (tau * DAY)
        extra = (1.0 + np.tanh((-8000.0 * np.log(SIGMA) + 8000.0 * np.log(SIGMA[-1])) / 7000.0)) / (
            30.0 * DAY
        )
        momentum = temperature + extra
        horizontal = 0.0833 * DAY
    else:
        pbl = np.where(SIGMA > 0.70, ((SIGMA - 0.70) / 0.30) ** 2, 0.0)
        top = np.where(SIGMA < 0.06, ((0.06 - SIGMA) / 0.06) ** 2, 0.0)
        extra = pbl / DAY + top / (2.0 * DAY)
        momentum = 1.0 / (20.0 * DAY) + extra
        temperature = 1.0 / (15.0 * DAY) + extra
        horizontal = DAY
    return {
        "num_threads": threads,
        "vertical_scheme": "simmons_burridge",
        "hdiff_momentum_mode": "shifted",
        "rayleigh_vor": momentum,
        "rayleigh_div": momentum,
        "newtonian_T": temperature,
        "hdiff_order": 2,
        "hdiff_efold_sec": horizontal,
        "pi_damping": 0.0,
        "precond_max_bytes": 256 * 2**20,
    }


def resolved_physical_metadata(model: DryLBM) -> dict:
    """Record actual successful construction, not inferred reference defaults."""
    getter = getattr(model, "get_physical_config", None)
    if getter is None:
        raise RuntimeError(
            "Use the current OpenLBM API with get_physical_config() for this example"
        )
    actual = getter()
    if not all(key in actual and np.isfinite(actual[key]) for key in CONSTANT_FIELDS):
        raise RuntimeError("Invalid actual six physical constants")
    if (
        actual.get("vertical_scheme") != int(VerticalScheme.SIMMONS_BURRIDGE)
        or actual.get("hdiff_momentum_mode") != int(HdiffMomentumMode.SHIFTED)
        or actual.get("pi_damping") != 0.0
    ):
        raise RuntimeError("The modern strict dry reanalysis configuration differs from its policy")
    return {
        "actual_physical_config": actual,
        "physics_scope": "modern_strict_dry_linear",
        "pressure_diagnostics": {
            "packed_state_coordinate": "pi_prime_dimensionless_log_surface_pressure",
            "grid_anomaly_Pa": "ps_basic_Pa * pi_prime",
            "relative_anomaly": "abs(grid_anomaly_Pa / ps_basic_Pa)",
            "historical_expm1_pressure_history": False,
        },
    }


def fu_candidate(path: Path, model: DryLBM, experiment: int, method: str):
    manifest_path = path.parent / "forcing_candidates_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source_eps_sha256") != FIG_S8_SHA or manifest.get(
        "candidate_npz_sha256"
    ) != sha256(path):
        raise ValueError("Fu forcing archive/manifest hash mismatch")
    case = "pnwi" if experiment in (1, 2) else "central_india"
    with np.load(path, allow_pickle=False) as data:
        axes = (
            ("latitude_south_first_deg", model.lat, 1e-10),
            ("longitude_east_deg", model.lon, 1e-10),
            ("gaussian_weights_south_first", model.gauss_weights, 1e-12),
            ("digitized_sigma_full_surface_to_top", model.sigma, 1e-8),
        )
        for name, actual, atol in axes:
            if data[name].shape != actual.shape or not np.allclose(
                data[name], actual, rtol=0, atol=atol
            ):
                raise ValueError(f"Fu forcing axis mismatch: {name}")
        q = np.ascontiguousarray(data[f"{case}_{method}_heating_K_per_s"], dtype=np.float64)
    return q


def thermal_forcing(args, model: DryLBM):
    if args.fu_candidates:
        return fu_candidate(args.fu_candidates, model, args.experiment, args.candidate_method)
    if args.forcing:
        force = model.read_forcing(args.forcing)
        if force.get("forcing_T") is None or any(
            force.get(key) is not None for key in ("forcing_vor", "forcing_div", "forcing_ps")
        ):
            raise ValueError("A thermal-only forcing is required for this example")
        return force["forcing_T"]
    return gaussian_heating(model.sigma, model.lat, model.lon)


def extrema(model: DryLBM, state, basic):
    grid = model.state_spec_to_grid(state)
    if not all(np.isfinite(x).all() for x in grid.values()):
        raise FloatingPointError("Non-finite grid")
    values = {key: float(np.max(np.abs(grid[key]))) for key in ("u", "v", "T", "ps")}
    values["relative_ps"] = float(np.max(np.abs(grid["ps"] / basic["ps"])))
    return values


def require_projection(requested: str, effective: bool) -> None:
    """Prevent a persisted projected basic from being mislabeled as raw."""
    if bool(effective) != (requested == "projected"):
        raise ValueError(
            "Requested projection conflicts with the model's effective spectral_truncate; "
            "use a genuinely unprojected native input for a raw experiment"
        )


def pure_self_test() -> None:
    mu, _ = np.polynomial.legendre.leggauss(64)
    lat = np.rad2deg(np.arcsin(mu))
    lon = np.arange(128) * 360.0 / 128
    q = gaussian_heating(SIGMA, lat, lon)
    if q.shape != (20, 64, 128) or not np.isfinite(q).all() or q.min() < 0.0:
        raise RuntimeError("Gaussian forcing shape/finiteness")
    if not np.isclose(q.max() * DAY, 4.0, rtol=0, atol=1e-14):
        raise RuntimeError("Incorrect discrete peak")
    if not np.allclose(q, gaussian_heating(SIGMA, lat, lon + 360.0), rtol=0, atol=1e-18):
        raise RuntimeError("Incorrect periodic longitude")
    for profile in ("october", "classic"):
        options = damping_options(profile, 1)
        for key in ("rayleigh_vor", "rayleigh_div", "newtonian_T"):
            if options[key].shape != (20,) or np.min(options[key]) < 0.0:
                raise RuntimeError("Invalid damping profile")
    require_projection("raw", False)
    require_projection("projected", True)
    for requested, effective in (("raw", True), ("projected", False)):
        try:
            require_projection(requested, effective)
        except ValueError:
            pass
        else:
            raise RuntimeError("Mislabeled persisted projection was accepted")
    print("Pure NumPy forcing/damping/projection guard self-test passed (no native integration).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basic", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--forcing", type=Path, help="User-prepared thermal NetCDF")
    source.add_argument("--fu-candidates", type=Path, help="Verified Fig. S8 candidate NPZ")
    parser.add_argument("--experiment", type=int, choices=(1, 2, 3))
    parser.add_argument(
        "--candidate-method",
        default="visible_nodes_plus_bounded_tail",
        choices=("visible_nodes_plus_bounded_tail", "smooth_gaussian"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--profile",
        choices=("october", "classic"),
        default="october",
        help=(
            "Damping profile only; classic uses historical-alternative rates with the same "
            "modern dry SB/SHIFTED operator, not LegacyTintgrDry."
        ),
    )
    parser.add_argument("--projection", choices=("projected", "raw"), default="projected")
    parser.add_argument("--dt", type=int, default=900)
    parser.add_argument(
        "--scheme",
        choices=("semi_implicit", "rk4"),
        default="semi_implicit",
        help="Modern strict dry linear integrator, not the historical two-level integrator.",
    )
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--expected-basic-sha256")
    parser.add_argument("--expected-forcing-sha256")
    parser.add_argument("--expected-native-sha256")
    parser.add_argument("--steady-check", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        pure_self_test()
        return
    if args.basic is None or args.output is None:
        parser.error("--basic and --output are required")
    if args.fu_candidates and args.experiment is None:
        parser.error("--fu-candidates requires --experiment")
    if args.experiment is not None and not args.fu_candidates:
        parser.error("--experiment requires --fu-candidates")
    if args.profile == "classic" and not (args.fu_candidates or args.forcing):
        parser.error("The classic reconstruction requires explicit thermal forcing")
    if not (1 <= args.days <= 30 and args.dt > 0 and 21600 % args.dt == 0):
        parser.error("Use 1-30 days and a positive time step dividing six hours")
    if not 1 <= args.threads <= 4:
        parser.error("This example uses 1-4 requested threads")

    args.output.mkdir(mode=0o700, exist_ok=False)
    options = damping_options(args.profile, args.threads)
    input_forcing = args.forcing or args.fu_candidates
    meta = {
        "reference_commit": "ee528ad11335eaf19b0da456279433db85acbee1",
        "basic_sha256": sha256(args.basic),
        "input_forcing_sha256": sha256(input_forcing) if input_forcing else None,
        "forcing_method": args.candidate_method
        if args.fu_candidates
        else ("user_thermal_netcdf" if args.forcing else "normalized_native_gaussian"),
        "experiment": args.experiment,
        "profile": args.profile,
        "requested_projection": args.projection,
        "options": options,
        "dt_sec": args.dt,
        "requested_days": args.days,
        "scheme": args.scheme,
        "warning_caps": WARN,
        "hard_caps": CAP,
        "day_mean": "uniform left endpoints, every step; endpoint saved separately",
    }
    if args.expected_basic_sha256 and meta["basic_sha256"] != args.expected_basic_sha256:
        raise ValueError("Basic input SHA256 mismatch")
    if (
        args.expected_forcing_sha256
        and meta["input_forcing_sha256"] != args.expected_forcing_sha256
    ):
        raise ValueError("Forcing input SHA256 mismatch")
    save_json(args.output / "configuration.json", meta)
    with DryLBM.from_netcdf(
        args.basic,
        truncation=42,
        spectral_truncate=args.projection == "projected",
        **options,
    ) as model:
        if (
            (model.nlat, model.nlon, model.nlev) != (64, 128, 20)
            or not np.array_equal(model.sigma, SIGMA)
            or not np.array_equal(model.sigma_half, HALF)
        ):
            raise ValueError("Input must match this native T42L20 full/half sigma geometry")
        meta["effective_spectral_truncate"] = bool(model.spectral_truncate)
        require_projection(args.projection, model.spectral_truncate)
        # Hash the library actually loaded by the model; never serialize its private path.
        native_hash = sha256(Path(model._core.path))
        if args.expected_native_sha256 and native_hash != args.expected_native_sha256:
            raise ValueError("Loaded native library SHA256 mismatch")
        meta["actual_native_sha256"] = native_hash
        meta["actual_native_version"] = model.version
        meta["actual_package_version"] = __version__
        meta["actual_damping_profiles"] = model.get_damping_profiles()
        meta.update(resolved_physical_metadata(model))
        basic = model.get_basic_state()
        if not all(np.isfinite(x).all() for x in basic.values()) or basic["ps"].min() < 1.0:
            raise ValueError("Invalid basic fields")
        model.to_netcdf(args.output / "actual_basic_used.nc")
        q = thermal_forcing(args, model)
        if q.shape != (20, 64, 128) or not np.isfinite(q).all():
            raise ValueError("Invalid forcing shape or non-finite value")
        forcing = model.state_grid_to_spec(T=q)
        with (args.output / "forcing_actual.npz").open("xb") as archive:
            np.savez_compressed(
                archive,
                Q_raw_K_s=q,
                Q_bandlimited_K_s=model.state_spec_to_grid(forcing)["T"],
                forcing_spec=forcing,
            )
        state = np.zeros(model.state_size)
        endpoints, means, logs, quarter_checks = [], [], [], []
        first_warning_sample_day = None
        stop = None
        steps = int(DAY / args.dt)
        for day in range(1, args.days + 1):
            daily = np.zeros_like(state)
            daymax = {key: 0.0 for key in ("u", "v", "T", "ps", "relative_ps")}
            day_warning = False
            for step in range(steps):
                daily += state
                state, info = model.integrate_spec(
                    x0_spec=state,
                    f_spec=forcing,
                    dt=float(args.dt),
                    nsteps=1,
                    scheme=args.scheme,
                )
                sample_day = day - 1 + (step + 1) / steps
                if not info.converged or not np.isfinite(state).all():
                    stop = {"reason": "nonfinite integration", "day": sample_day}
                    break
                if (step + 1) % (steps // 4) == 0:
                    try:
                        maximum = extrema(model, state, basic)
                    except FloatingPointError:
                        stop = {"reason": "nonfinite grid", "day": sample_day}
                        break
                    daymax = {key: max(daymax[key], v) for key, v in maximum.items()}
                    warning = any(maximum[key] > value for key, value in WARN.items())
                    day_warning = day_warning or warning
                    if warning and first_warning_sample_day is None:
                        first_warning_sample_day = sample_day
                    diag = model.compute_residual_diagnostics(forcing, state)
                    if not all(np.isfinite(v) for v in diag.values()):
                        stop = {"reason": "nonfinite true tendency", "day": sample_day}
                        break
                    quarter_checks.append(
                        {
                            "day": sample_day,
                            "max_abs": maximum,
                            "true_tendency": diag,
                            "linearity_warning": warning,
                        }
                    )
                    if any(maximum[key] > value for key, value in CAP.items()):
                        stop = {
                            "reason": "physical cap",
                            "day": sample_day,
                            "max_abs": maximum,
                        }
                        break
            if stop:
                break
            endpoints.append(state.copy())
            means.append(daily / steps)
            logs.append(
                {
                    "day": day,
                    "true_tendency": diag,
                    "max_abs_endpoint": maximum,
                    "max_abs_sampled_within_day": daymax,
                    "linearity_warning": day_warning,
                }
            )
            print(day, diag["rel_scaled"], maximum, flush=True)

        empty = np.zeros((0, model.state_size))
        with (args.output / "history.npz").open("xb") as archive:
            np.savez_compressed(
                archive,
                endpoint=np.stack(endpoints) if endpoints else empty,
                day_mean=np.stack(means) if means else empty,
                forcing=forcing,
                sigma=model.sigma,
                sigma_half=model.sigma_half,
                lat=model.lat,
                lon=model.lon,
                gauss_weights=model.gauss_weights,
            )
        if stop:
            with (args.output / "first_invalid_state.npz").open("xb") as archive:
                np.savez_compressed(archive, state=state)
        meta.update(
            status="STOPPED" if stop else "COMPLETE_TRAJECTORY",
            actual_completed_days=len(endpoints),
            stop=stop,
            daily=logs,
            quarter_checks=quarter_checks,
            first_warning_sample_day=first_warning_sample_day,
        )
        if args.steady_check:
            steady, info = model.solve_steady_spec(
                forcing,
                tol=1e-9,
                max_iter=1500,
                restart=60,
                solver="gmres",
                residual_norm="energy_scaled",
            )
            steady_diag = (
                model.compute_residual_diagnostics(forcing, steady)
                if np.isfinite(steady).all()
                else None
            )
            valid = steady_diag is not None and all(np.isfinite(v) for v in steady_diag.values())
            meta["independent_steady_check"] = {
                "info": info,
                "true_physical": steady_diag,
                "diagnostic_finite": valid,
                "converged": bool(info.converged and valid),
            }
            with (args.output / "steady_diagnostic.npz").open("xb") as archive:
                np.savez_compressed(archive, state=steady, converged=bool(info.converged and valid))
        else:
            meta["independent_steady_check"] = {"not_run": True}
        meta["interpretation"] = (
            "Finite integration does not establish a steady solution. Inspect true "
            "tendency, amplitude and late changes; preserve failed trials."
        )
    meta["artifact_sha256"] = {
        path.name: sha256(path) for path in args.output.iterdir() if path.is_file()
    }
    save_json(args.output / "manifest.json", meta)


if __name__ == "__main__":
    main()
