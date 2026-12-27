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
from pathlib import Path

import xarray as xr
from openlbm.cli import (
    _add_prepare_args,
    _prepare_and_report,
    _run_prepare_command,
    _verify_prepared_reload,
)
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
_verify_reload = _verify_prepared_reload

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
    use_surface_anchors: bool | None = None,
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
    """Run the preparation pipeline via :mod:`openlbm.cli` and print diagnostics.

    Delegates to :func:`openlbm.reanalysis.prepare_basic_state` with
    ``return_diagnostics=True``.
    """
    return _prepare_and_report(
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
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert pressure-level or hybrid-sigma-pressure reanalysis NetCDF files onto "
            "OpenLBM native sigma and Gaussian latitude/longitude grids."
        )
    )
    _add_prepare_args(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return _run_prepare_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
