"""Self-contained Matsuno-Gill quickstart using only core OpenLBM dependencies.

Constructs a pure-NumPy zonal-mean basic state and localized tropical diabatic
heating profile, solves the steady linear baroclinic response, runs a short
transient semi-implicit integration, and optionally writes ``forcing.nc``,
``basic_state.nc``, or ``response.nc`` for the ``openlbm`` CLI walkthrough.

Example usage:
    python examples/matsuno_gill_quickstart.py --write-forcing forcing.nc
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from openlbm import DryLBM, SolverType, TimeScheme, write_netcdf

SECONDS_PER_DAY = 86400.0


def make_gill_heating(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    sigma: np.ndarray,
    *,
    lon0_deg: float = 120.0,
    lat0_deg: float = 0.0,
    dlon_deg: float = 25.0,
    dlat_deg: float = 10.0,
    amplitude_k_per_day: float = 2.0,
) -> np.ndarray:
    """Create a localized Gill-type tropical diabatic heating profile Q(k, j, i) in K/s."""
    dlon = ((lon_deg - lon0_deg + 180.0) % 360.0) - 180.0
    dlat = lat_deg - lat0_deg
    horiz = np.exp(-0.5 * (dlat[:, None] / dlat_deg) ** 2 - 0.5 * (dlon[None, :] / dlon_deg) ** 2)
    vert = np.sin(np.pi * np.clip(sigma, 0.0, 1.0))
    heating = (amplitude_k_per_day / SECONDS_PER_DAY) * vert[:, None, None] * horiz[None, :, :]
    return np.ascontiguousarray(heating, dtype=np.float64)


def make_zonal_basic_state(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    sigma: np.ndarray,
    *,
    u_jet_ms: float = 25.0,
    t_surf_k: float = 288.0,
) -> dict[str, np.ndarray]:
    """Create a smooth zonal-mean basic state on ``(lev, lat, lon)``."""
    n_lev = len(sigma)
    n_lat = len(lat_deg)
    n_lon = len(lon_deg)
    lat_rad = np.deg2rad(lat_deg)

    vert_jet = np.exp(-0.5 * ((sigma - 0.25) / 0.18) ** 2)
    lat_jet = np.sin(2.0 * lat_rad) ** 2
    u_2d = u_jet_ms * vert_jet[:, None] * lat_jet[None, :]
    u = np.broadcast_to(u_2d[:, :, None], (n_lev, n_lat, n_lon)).copy()
    v = np.zeros((n_lev, n_lat, n_lon), dtype=np.float64)

    t_vert = t_surf_k * (np.clip(sigma, 0.01, 1.0) ** 0.19)
    t_lat = -20.0 * (np.sin(lat_rad) ** 2)
    t_2d = t_vert[:, None] + t_lat[None, :]
    temperature = np.broadcast_to(t_2d[:, :, None], (n_lev, n_lat, n_lon)).copy()

    ps = np.full((n_lat, n_lon), 101325.0, dtype=np.float64)
    return {"u": u, "v": v, "T": temperature, "ps": ps}


def _format_extrema(fields: dict[str, np.ndarray]) -> str:
    return (
        f"max |u|={float(np.max(np.abs(fields['u']))):.3f} m/s, "
        f"max |v|={float(np.max(np.abs(fields['v']))):.3f} m/s, "
        f"max |T|={float(np.max(np.abs(fields['T']))):.3f} K, "
        f"max |ps|={float(np.max(np.abs(fields['ps']))):.2f} Pa"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a self-contained Matsuno-Gill steady and transient experiment with DryLBM "
            "and optionally export NetCDF4 forcing/basic-state files."
        )
    )
    parser.add_argument("-T", "--truncation", type=int, default=21, help="Spectral truncation.")
    parser.add_argument("-L", "--nlev", type=int, default=20, help="Number of sigma levels.")
    parser.add_argument(
        "--basic-state",
        choices=("zonal", "resting"),
        default="zonal",
        help="Background state to linearize around (default: zonal).",
    )
    parser.add_argument("--tol", type=float, default=1e-9, help="Steady solver tolerance.")
    parser.add_argument("--max-iter", type=int, default=300, help="Steady solver max iterations.")
    parser.add_argument("--restart", type=int, default=60, help="GMRES restart subspace size.")
    parser.add_argument("--dt", type=float, default=1800.0, help="Transient time step in seconds.")
    parser.add_argument(
        "--nsteps",
        type=int,
        default=240,
        help="Number of transient semi-implicit steps (default: 240 = 5 days at dt=1800 s).",
    )
    parser.add_argument(
        "--write-forcing",
        type=Path,
        default=None,
        help="Write the synthetic Gill heating forcing to a NetCDF4 file.",
    )
    parser.add_argument(
        "--write-basic-state",
        type=Path,
        default=None,
        help="Write the model basic state to a NetCDF4 file.",
    )
    parser.add_argument(
        "--write-response",
        type=Path,
        default=None,
        help="Write the steady-state response fields to a NetCDF4 file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    with DryLBM(truncation=args.truncation, nlev=args.nlev) as model:
        if args.basic_state == "zonal":
            basic_state = make_zonal_basic_state(model.lat, model.lon, model.sigma)
            model.set_basic_state(**basic_state, spectral_truncate=True)

        forcing_t = make_gill_heating(model.lat, model.lon, model.sigma)
        scheme_name = model.vertical_scheme.name.lower()

        print(
            f"OpenLBM quickstart: T{model.truncation}L{model.nlev} "
            f"(nlat={model.nlat}, nlon={model.nlon}, dof={model.state_size}, "
            f"basic_state={args.basic_state}, scheme={scheme_name})"
        )
        print(
            f"Forcing: tropical Gill heating peak = "
            f"{float(np.max(forcing_t)) * SECONDS_PER_DAY:.2f} K/day"
        )

        steady = model.solve_steady(
            forcing_T=forcing_t,
            tol=args.tol,
            max_iter=args.max_iter,
            restart=args.restart,
            solver=SolverType.GMRES,
        )
        steady_info = steady["info"]
        print(
            f"Steady solve: converged={steady_info.converged}, "
            f"iters={steady_info.iterations}, "
            f"rel_residual={steady_info.rel_residual:.3e} "
            f"({steady_info.residual_norm})"
        )
        print(f"Steady response: {_format_extrema(steady)}")
        if not steady_info.converged:
            raise RuntimeError(
                f"Steady solve failed to converge (rel_residual={steady_info.rel_residual:.3e})"
            )

        transient = model.integrate(
            forcing_T=forcing_t,
            dt=args.dt,
            nsteps=args.nsteps,
            scheme=TimeScheme.SEMI_IMPLICIT,
        )
        trans_info = transient["info"]
        sim_days = args.dt * args.nsteps / SECONDS_PER_DAY
        print(
            f"Transient integration: converged={trans_info.converged}, "
            f"steps={args.nsteps} ({sim_days:.2f} days at dt={args.dt:g} s), "
            f"trailing_residual={trans_info.abs_residual:.3e}"
        )
        print(f"Transient response: {_format_extrema(transient)}")
        if not trans_info.converged:
            raise RuntimeError("Transient integration produced a non-finite state")

        if args.write_forcing is not None:
            write_netcdf(
                args.write_forcing,
                {"forcing_T": forcing_t},
                sigma=model.sigma,
                sigma_half=model.sigma_half,
                lat=model.lat,
                lon=model.lon,
                attrs={
                    "truncation": model.truncation,
                    "vertical_coord_type": "sigma",
                    "vertical_scheme": scheme_name,
                },
            )
            print(f"Wrote forcing NetCDF4: {args.write_forcing}")

        if args.write_basic_state is not None:
            model.to_netcdf(args.write_basic_state)
            print(f"Wrote basic-state NetCDF4: {args.write_basic_state}")

        if args.write_response is not None:
            model.to_netcdf(args.write_response, steady)
            print(f"Wrote steady-response NetCDF4: {args.write_response}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
