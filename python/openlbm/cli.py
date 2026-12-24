"""Command-line interface for OpenLBM."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from . import __version__
from .io import read_grib, read_netcdf, write_grib, write_netcdf
from .model import DryLBM


def _positive_finite_float(value: str) -> float:
    try:
        val = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise argparse.ArgumentTypeError(f"must be a finite positive number, got {value!r}")
    return val


def _is_grib(path: Path) -> bool:
    return path.suffix.lower() in {".grib", ".grib2", ".grb", ".grb2"}


def _read_any(path: Path):
    return read_grib(path) if _is_grib(path) else read_netcdf(path)


def _write_any(path: Path, data):
    if _is_grib(path):
        write_grib(path, data["fields"], sigma=data["sigma"], lat=data["lat"], lon=data["lon"])
    else:
        write_netcdf(path, data["fields"], sigma=data["sigma"], lat=data["lat"], lon=data["lon"])


def _open_model(
    basic_state: Path | None,
    truncation: int | None,
    nlev: int,
    num_threads: int,
    *,
    allow_aliased_grid: bool = False,
    spectral_truncate: bool | None = None,
) -> DryLBM:
    if basic_state is not None:
        if _is_grib(basic_state):
            return DryLBM.from_grib(
                basic_state,
                truncation=truncation,
                num_threads=num_threads,
                allow_aliased_grid=allow_aliased_grid,
                spectral_truncate=spectral_truncate,
            )
        return DryLBM.from_netcdf(
            basic_state,
            truncation=truncation,
            num_threads=num_threads,
            allow_aliased_grid=allow_aliased_grid,
            spectral_truncate=spectral_truncate,
        )
    return DryLBM(
        truncation=21 if truncation is None else truncation,
        nlev=nlev,
        num_threads=num_threads,
        allow_aliased_grid=allow_aliased_grid,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="openlbm",
        description="OpenLBM Dry Linear Baroclinic Model CLI",
    )
    parser.add_argument("-V", "--version", action="version", version=f"openlbm {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("info", help="Display model configuration and memory footprint")
    p_info.add_argument("-T", "--truncation", type=int, default=21)
    p_info.add_argument("-L", "--nlev", type=int, default=20)
    p_info.add_argument("-j", "--threads", type=int, default=0, help="OpenMP threads (0=auto)")

    p_solve = sub.add_parser("solve", help="Solve steady linear response L(x) + f = 0")
    p_solve.add_argument(
        "-T",
        "--truncation",
        type=int,
        default=None,
        help="Spectral truncation T (auto-inferred from --basic-state, else 21)",
    )
    p_solve.add_argument("-L", "--nlev", type=int, default=20)
    p_solve.add_argument("--basic-state", type=Path, default=None, help="NetCDF or GRIB2 basic state")
    p_solve.add_argument("--forcing", type=Path, required=True, help="NetCDF or GRIB2 forcing file")
    p_solve.add_argument("--output", type=Path, required=True, help="Output NetCDF or GRIB2 path")
    p_solve.add_argument("--solver", choices=["gmres", "bicgstab"], default="gmres")
    p_solve.add_argument("--tol", type=_positive_finite_float, default=1e-8)
    p_solve.add_argument("--max-iter", type=int, default=200)
    p_solve.add_argument("--restart", type=int, default=30, help="GMRES Krylov restart size")
    p_solve.add_argument(
        "--allow-nonconverged",
        action="store_true",
        default=False,
        help="Keep exit code 0 when the solver does not converge",
    )
    p_solve.add_argument(
        "--allow-aliased-grid",
        action="store_true",
        default=False,
        help="Allow sub-quadratic linear/aliased Gaussian grids from --basic-state (emits a warning)",
    )
    p_solve.add_argument(
        "--spectral-truncate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Spectrally project --basic-state to truncation T (default: saved attribute or enabled; pass --no-spectral-truncate for raw grid values)",
    )
    p_solve.add_argument("-j", "--threads", type=int, default=0, help="OpenMP threads (0=auto)")

    p_int = sub.add_parser("integrate", help="Integrate dx/dt = L(x) + f in time")
    p_int.add_argument(
        "-T",
        "--truncation",
        type=int,
        default=None,
        help="Spectral truncation T (auto-inferred from --basic-state, else 21)",
    )
    p_int.add_argument("-L", "--nlev", type=int, default=20)
    p_int.add_argument("--basic-state", type=Path, default=None, help="NetCDF or GRIB2 basic state")
    p_int.add_argument("--forcing", type=Path, required=True, help="NetCDF or GRIB2 forcing file")
    p_int.add_argument("--output", type=Path, required=True, help="Output NetCDF or GRIB2 path")
    p_int.add_argument("--dt", type=_positive_finite_float, default=1800.0, help="Time step [s]")
    p_int.add_argument("--nsteps", type=int, default=48, help="Number of time steps")
    p_int.add_argument("--scheme", choices=["semi_implicit", "rk4"], default="semi_implicit")
    p_int.add_argument(
        "--allow-aliased-grid",
        action="store_true",
        default=False,
        help="Allow sub-quadratic linear/aliased Gaussian grids from --basic-state (emits a warning)",
    )
    p_int.add_argument(
        "--spectral-truncate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Spectrally project --basic-state to truncation T (default: saved attribute or enabled; pass --no-spectral-truncate for raw grid values)",
    )
    p_int.add_argument("-j", "--threads", type=int, default=0, help="OpenMP threads (0=auto)")

    p_conv = sub.add_parser("convert", help="Convert between NetCDF4 and GRIB2")
    p_conv.add_argument("input", type=Path)
    p_conv.add_argument("output", type=Path)

    args = parser.parse_args(argv)

    if args.cmd == "info":
        with DryLBM(truncation=args.truncation, nlev=args.nlev, num_threads=args.threads) as model:
            print(
                f"OpenLBM v{model.version} | T{model.truncation}L{model.nlev} "
                f"({model.nlat}x{model.nlon} Gaussian grid, {model.nmodes} modes, "
                f"state_size={model.state_size}, mem={model.memory_bytes / (1024**2):.2f} MB)"
            )
        return 0

    if args.cmd == "convert":
        data = _read_any(args.input)
        _write_any(args.output, data)
        print(f"Converted {args.input} -> {args.output}")
        return 0

    if args.cmd == "solve":
        with _open_model(
            args.basic_state,
            args.truncation,
            args.nlev,
            args.threads,
            allow_aliased_grid=args.allow_aliased_grid,
            spectral_truncate=args.spectral_truncate,
        ) as model:
            forcing = model.read_forcing(args.forcing)
            res = model.solve_steady(
                forcing_vor=forcing["forcing_vor"],
                forcing_div=forcing["forcing_div"],
                forcing_T=forcing["forcing_T"],
                forcing_ps=forcing["forcing_ps"],
                tol=args.tol,
                max_iter=args.max_iter,
                restart=args.restart,
                solver=args.solver,
            )
            if _is_grib(args.output):
                model.to_grib(args.output, res)
            else:
                model.to_netcdf(args.output, res)
            info = res["info"]
            print(
                f"Solved T{model.truncation}L{model.nlev} ({args.solver}): "
                f"converged={info.converged}, iters={info.iterations}, "
                f"matvecs={info.matvecs}, rel_res={info.rel_residual:.2e}, "
                f"elapsed={info.elapsed_sec:.3f}s -> {args.output}"
            )
            if not info.converged:
                print(
                    f"Warning: {args.solver} did not converge after {info.iterations} iterations "
                    f"(rel_res={info.rel_residual:.2e}).",
                    file=sys.stderr,
                )
                if not args.allow_nonconverged:
                    return 2
        return 0

    if args.cmd == "integrate":
        with _open_model(
            args.basic_state,
            args.truncation,
            args.nlev,
            args.threads,
            allow_aliased_grid=args.allow_aliased_grid,
            spectral_truncate=args.spectral_truncate,
        ) as model:
            forcing = model.read_forcing(args.forcing)
            res = model.integrate(
                forcing_vor=forcing["forcing_vor"],
                forcing_div=forcing["forcing_div"],
                forcing_T=forcing["forcing_T"],
                forcing_ps=forcing["forcing_ps"],
                dt=args.dt,
                nsteps=args.nsteps,
                scheme=args.scheme,
            )
            if _is_grib(args.output):
                model.to_grib(args.output, res)
            else:
                model.to_netcdf(args.output, res)
            info = res["info"]
            print(
                f"Integrated T{model.truncation}L{model.nlev} ({args.scheme}, "
                f"dt={args.dt}s, nsteps={args.nsteps}): "
                f"elapsed={info.elapsed_sec:.3f}s -> {args.output}"
            )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
