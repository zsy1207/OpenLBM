"""Thin CLI wrapper around :mod:`openlbm.reanalysis` for NetCDF basic-state preparation.

Converts monthly or snapshot pressure-level or hybrid-sigma-pressure u, v, T
and true surface pressure (ps / sp) files from ERA5, NCEP, CMIP, or
CF-compliant NetCDF datasets onto a target ``DryLBM`` native sigma and Gaussian
latitude/longitude grid using :mod:`openlbm.reanalysis`.

Example usage:
    python examples/prepare_reanalysis_basic_state.py --demo
    python examples/prepare_reanalysis_basic_state.py \\
        --input era5_pl.nc --ps-file era5_sfc.nc --surface-file era5_sfc.nc \\
        --use-surface-anchors -T 42 -L 20 --output basic.nc
"""

from __future__ import annotations

import argparse
import tempfile
import warnings
from pathlib import Path

import xarray as xr
from openlbm import DryLBM
from openlbm import reanalysis as _reanalysis
from openlbm.reanalysis import (
    GRAVITY,
    RD_DRY,
    _normalize_lat_lon_grid,
    interpolate_hybrid_to_sigma,
    interpolate_pressure_to_sigma,
    make_synthetic_reanalysis_dataset,
    regrid_horizontal_to_gaussian,
)

# Backward-compatible alias for callers importing directly from this example script.
remap_horizontal_bilinear = regrid_horizontal_to_gaussian

__all__ = [
    "GRAVITY",
    "RD_DRY",
    "_normalize_lat_lon_grid",
    "build_parser",
    "interpolate_hybrid_to_sigma",
    "interpolate_pressure_to_sigma",
    "main",
    "make_synthetic_reanalysis_dataset",
    "prepare_basic_state",
    "regrid_horizontal_to_gaussian",
    "remap_horizontal_bilinear",
]


def prepare_basic_state(
    *,
    ds_u: xr.Dataset,
    ds_v: xr.Dataset,
    ds_t: xr.Dataset,
    ds_ps: xr.Dataset,
    ds_sfc: xr.Dataset | None,
    truncation: int,
    nlev: int,
    vertical_scheme: str,
    use_surface_anchors: bool,
    output_path: Path,
    time_index: int | None = None,
    u_var: str | None = None,
    v_var: str | None = None,
    t_var: str | None = None,
    ps_var: str | None = None,
    t2m_var: str | None = None,
    u10_var: str | None = None,
    v10_var: str | None = None,
) -> dict[str, object]:
    """Run the preparation pipeline via :mod:`openlbm.reanalysis` and print diagnostics."""
    try:
        _, diagnostics = _reanalysis.prepare_basic_state(
            u_source=ds_u,
            v_source=ds_v,
            t_source=ds_t,
            ps_source=ds_ps,
            surface_source=ds_sfc,
            truncation=truncation,
            nlev=nlev,
            vertical_scheme=vertical_scheme,
            use_surface_anchors=use_surface_anchors,
            output_path=output_path,
            time_index=time_index,
            u_var=u_var,
            v_var=v_var,
            t_var=t_var,
            ps_var=ps_var,
            t2m_var=t2m_var,
            u10_var=u10_var,
            v10_var=v10_var,
            return_diagnostics=True,
        )
    except ValueError as exc:
        if not use_surface_anchors and "use_surface_anchors=True" in str(exc):
            raise ValueError(f"{exc} (CLI: pass `openlbm prepare --use-surface-anchors`)") from exc
        raise
    src_shape = diagnostics["src_shape"]
    dst_shape = diagnostics["dst_shape"]
    target_sigma = diagnostics["target_sigma"]
    anchor_pct_by_level = diagnostics["anchor_pct_by_level"]

    print(
        f"Prepared T{truncation}L{nlev} basic state "
        f"(src={src_shape}, dst={dst_shape}, "
        f"surface_anchors={'enabled' if use_surface_anchors else 'disabled'})"
    )
    if use_surface_anchors:
        nonzero_levels = [
            f"sigma={target_sigma[k]:.4f}: {pct:.2f}%"
            for k, pct in enumerate(anchor_pct_by_level)
            if pct > 0.0
        ]
        summary = ", ".join(nonzero_levels) if nonzero_levels else "0.00% on all levels"
        print(f"Near-surface anchor coverage: {summary}")

    print(f"Wrote native-sigma basic state: {output_path}")
    return {
        "output_path": output_path,
        "anchor_pct_by_level": anchor_pct_by_level,
        "total_anchored": diagnostics["total_anchored"],
    }


def _verify_reload(path: Path) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM.from_netcdf(path, spectral_truncate=True) as model:
            summary = (
                f"DryLBM.from_netcdf verified: T{model.truncation}L{model.nlev}, "
                f"nlat={model.nlat}, nlon={model.nlon}, "
                f"scheme={model.vertical_scheme.name.lower()}"
            )
    if caught:
        messages = "; ".join(str(w.message) for w in caught)
        raise RuntimeError(f"DryLBM.from_netcdf emitted unexpected warning(s): {messages}")
    print(summary)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert pressure-level or hybrid-sigma-pressure reanalysis NetCDF files onto "
            "OpenLBM native sigma and Gaussian latitude/longitude grids."
        )
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Synthesize a regular-grid pressure-level dataset in memory, run the full "
        "preparation pipeline, and reload with DryLBM.from_netcdf.",
    )
    parser.add_argument("--input", type=Path, help="Combined or pressure-level NetCDF file.")
    parser.add_argument("--u-file", type=Path, help="NetCDF file containing 3D u.")
    parser.add_argument("--v-file", type=Path, help="NetCDF file containing 3D v.")
    parser.add_argument("--t-file", type=Path, help="NetCDF file containing 3D T.")
    parser.add_argument(
        "--ps-file", type=Path, help="NetCDF file containing true surface pressure ps/sp."
    )
    parser.add_argument(
        "--surface-file",
        type=Path,
        help="NetCDF file containing 2 m T and 10 m u/v near-surface anchors.",
    )
    parser.add_argument("--u-var", help="Variable name for 3D zonal wind.")
    parser.add_argument("--v-var", help="Variable name for 3D meridional wind.")
    parser.add_argument("--t-var", help="Variable name for 3D temperature.")
    parser.add_argument("--ps-var", help="Variable name for true surface pressure.")
    parser.add_argument("--t2m-var", help="Variable name for 2 m temperature anchor.")
    parser.add_argument("--u10-var", help="Variable name for 10 m zonal wind anchor.")
    parser.add_argument("--v10-var", help="Variable name for 10 m meridional wind anchor.")
    parser.add_argument(
        "--time-index",
        type=int,
        default=None,
        help="0-based time slice index when input files have multiple time steps.",
    )
    parser.add_argument(
        "-T",
        "--truncation",
        type=int,
        default=21,
        help="Target spectral truncation (default: 21; use 42 for T42L20).",
    )
    parser.add_argument(
        "-L", "--nlev", type=int, default=20, help="Target number of sigma levels (default: 20)."
    )
    parser.add_argument(
        "--vertical-scheme",
        choices=("simmons_burridge", "legacy_midpoint", "arakawa_suarez"),
        default="simmons_burridge",
        help="Target DryLBM vertical discretization scheme (default: simmons_burridge).",
    )
    anchor_group = parser.add_mutually_exclusive_group()
    anchor_group.add_argument(
        "--use-surface-anchors",
        dest="use_surface_anchors",
        action="store_true",
        default=None,
        help="Use 2 m T and 10 m u/v to bracket near-surface sigma levels above ground.",
    )
    anchor_group.add_argument(
        "--no-surface-anchors",
        dest="use_surface_anchors",
        action="store_false",
        help="Disable near-surface anchors (strict pressure-level brackets only).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output NetCDF4 basic-state path (required unless --demo is set).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Reload the written NetCDF4 file with DryLBM.from_netcdf after writing.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.demo:
        use_anchors = True if args.use_surface_anchors is None else args.use_surface_anchors
        demo_ds = make_synthetic_reanalysis_dataset()
        if args.output is not None:
            prepare_basic_state(
                ds_u=demo_ds,
                ds_v=demo_ds,
                ds_t=demo_ds,
                ds_ps=demo_ds,
                ds_sfc=demo_ds,
                truncation=args.truncation,
                nlev=args.nlev,
                vertical_scheme=args.vertical_scheme,
                use_surface_anchors=use_anchors,
                output_path=args.output,
            )
            _verify_reload(args.output)
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                out_path = Path(tmpdir) / "demo_basic_state.nc"
                prepare_basic_state(
                    ds_u=demo_ds,
                    ds_v=demo_ds,
                    ds_t=demo_ds,
                    ds_ps=demo_ds,
                    ds_sfc=demo_ds,
                    truncation=args.truncation,
                    nlev=args.nlev,
                    vertical_scheme=args.vertical_scheme,
                    use_surface_anchors=use_anchors,
                    output_path=out_path,
                )
                _verify_reload(out_path)
        return 0

    if args.output is None:
        parser.error("--output is required unless --demo is specified")

    u_path = args.u_file or args.input
    v_path = args.v_file or args.input
    t_path = args.t_file or args.input
    ps_path = args.ps_file or args.input
    if not all((u_path, v_path, t_path, ps_path)):
        parser.error(
            "Provide --input (or explicit --u-file, --v-file, --t-file, and --ps-file) "
            "or run with --demo."
        )

    use_anchors = (
        args.surface_file is not None
        if args.use_surface_anchors is None
        else bool(args.use_surface_anchors)
    )
    sfc_path = (args.surface_file or args.ps_file or args.input) if use_anchors else None

    opened: dict[Path, xr.Dataset] = {}
    try:
        for path in (u_path, v_path, t_path, ps_path, sfc_path):
            if path is not None and path not in opened:
                opened[path] = xr.open_dataset(path)
        prepare_basic_state(
            ds_u=opened[u_path],
            ds_v=opened[v_path],
            ds_t=opened[t_path],
            ds_ps=opened[ps_path],
            ds_sfc=opened[sfc_path] if sfc_path is not None else None,
            truncation=args.truncation,
            nlev=args.nlev,
            vertical_scheme=args.vertical_scheme,
            use_surface_anchors=use_anchors,
            output_path=args.output,
            time_index=args.time_index,
            u_var=args.u_var,
            v_var=args.v_var,
            t_var=args.t_var,
            ps_var=args.ps_var,
            t2m_var=args.t2m_var,
            u10_var=args.u10_var,
            v10_var=args.v10_var,
        )
    finally:
        for ds in opened.values():
            ds.close()

    if args.verify:
        _verify_reload(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
