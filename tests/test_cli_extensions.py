"""Tests for openlbm prepare, file-aware openlbm info, --convert-units, and surface_source anchors."""

from __future__ import annotations

import json
import os
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from conftest import resolve_openlbm_cli
from openlbm import DryLBM, prepare_basic_state, reanalysis
from openlbm.io import read_netcdf, write_grib, write_netcdf


def _clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}


def _make_pressure_and_surface_files(tmp_path: Path) -> tuple[Path, Path]:
    """Write separate pressure-level and surface-anchor NetCDF4 files (with non-SI units)."""
    ds_demo = reanalysis.make_synthetic_reanalysis_dataset(n_lat=37, n_lon=72)
    pl_path = tmp_path / "era5_pl.nc"
    sfc_path = tmp_path / "era5_sfc.nc"

    ds_pl = ds_demo[["u", "v", "t"]].copy(deep=True)
    ds_sfc = ds_demo[["sp", "t2m", "u10", "v10"]].copy(deep=True)
    ds_pl.to_netcdf(pl_path)
    ds_sfc.to_netcdf(sfc_path)
    return pl_path, sfc_path


def test_prepare_basic_state_surface_source_auto_enables_anchors() -> None:
    """Passing surface_source auto-enables anchors unless use_surface_anchors=False is explicit."""
    ds_demo = reanalysis.make_synthetic_reanalysis_dataset(n_lat=37, n_lon=72)
    ds_pl = ds_demo[["u", "v", "t", "sp"]].copy(deep=True)
    ds_sfc = ds_demo[["t2m", "u10", "v10"]].copy(deep=True)

    # Without surface_source and without use_surface_anchors, underground levels fail cleanly
    # without leaking CLI flags into core library errors.
    with pytest.raises(ValueError, match=r"use_surface_anchors=True") as exc_info:
        prepare_basic_state(ds_pl, truncation=7, nlev=20)
    assert "--use-surface-anchors" not in str(exc_info.value)

    # Passing surface_source automatically enables anchors and succeeds with zero warnings.
    ds_out = prepare_basic_state(ds_pl, surface_source=ds_sfc, truncation=7, nlev=20)
    assert isinstance(ds_out, xr.Dataset)
    assert ds_out.attrs["reanalysis_use_surface_anchors"] == 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM.from_xarray(ds_out, spectral_truncate=True) as model:
            assert (model.truncation, model.nlev) == (7, 20)
    assert not caught, f"Unexpected warnings: {[str(w.message) for w in caught]}"

    # Explicitly setting use_surface_anchors=False disables anchors even when surface_source is passed.
    with pytest.raises(ValueError, match="unsupported masked points"):
        prepare_basic_state(
            ds_pl,
            surface_source=ds_sfc,
            use_surface_anchors=False,
            truncation=7,
            nlev=20,
        )


def test_cli_prepare_demo_and_no_anchors(tmp_path: Path) -> None:
    """openlbm prepare --demo succeeds, writes verifiable output, and respects --no-surface-anchors."""
    cli = resolve_openlbm_cli()
    env = _clean_env()

    # 1. --demo without --output uses a temp file and verifies reload cleanly.
    proc_tmp = subprocess.run(
        [*cli, "prepare", "--demo", "-T", "7", "-L", "5"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_tmp.returncode == 0, f"STDOUT:\n{proc_tmp.stdout}\nSTDERR:\n{proc_tmp.stderr}"
    assert "Prepared T7L5 basic state" in proc_tmp.stdout
    assert "surface_anchors=enabled" in proc_tmp.stdout
    assert "DryLBM.from_netcdf verified: T7L5" in proc_tmp.stdout

    # 2. --demo with explicit --output writes a NetCDF4 file that reloads with zero warnings.
    out_nc = tmp_path / "demo_t7l20.nc"
    proc_out = subprocess.run(
        [*cli, "prepare", "--demo", "-T", "7", "-L", "20", "-o", str(out_nc)],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_out.returncode == 0, f"STDOUT:\n{proc_out.stdout}\nSTDERR:\n{proc_out.stderr}"
    assert out_nc.exists()
    assert "Near-surface anchor coverage:" in proc_out.stdout
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM.from_netcdf(out_nc, spectral_truncate=True) as model:
            assert (model.truncation, model.nlev) == (7, 20)
    assert not caught

    # 3. --demo --no-surface-anchors fails with actionable openlbm prepare hint.
    proc_no_anc = subprocess.run(
        [*cli, "prepare", "--demo", "--no-surface-anchors", "-T", "7", "-L", "20"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_no_anc.returncode != 0
    combined = proc_no_anc.stdout + proc_no_anc.stderr
    assert "unsupported masked points" in combined
    assert "openlbm prepare --use-surface-anchors" in combined


def test_cli_prepare_surface_file_auto_anchors_and_override(tmp_path: Path) -> None:
    """--surface-file auto-enables anchors, while --no-surface-anchors explicitly disables them."""
    cli = resolve_openlbm_cli()
    env = _clean_env()
    pl_path, sfc_path = _make_pressure_and_surface_files(tmp_path)
    out_nc = tmp_path / "basic_t7l20.nc"

    # --surface-file without --use-surface-anchors enables anchors automatically.
    proc_auto = subprocess.run(
        [
            *cli,
            "prepare",
            "--input",
            str(pl_path),
            "--ps-file",
            str(sfc_path),
            "--surface-file",
            str(sfc_path),
            "-T",
            "7",
            "-L",
            "20",
            "--vertical-scheme",
            "simmons_burridge",
            "--hdiff-momentum-mode",
            "shifted",
            "--output",
            str(out_nc),
            "--verify",
        ],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_auto.returncode == 0, f"STDOUT:\n{proc_auto.stdout}\nSTDERR:\n{proc_auto.stderr}"
    assert "surface_anchors=enabled" in proc_auto.stdout
    assert "Near-surface anchor coverage:" in proc_auto.stdout
    assert "DryLBM.from_netcdf verified: T7L20" in proc_auto.stdout
    assert out_nc.exists()

    # --surface-file paired with --no-surface-anchors disables anchors explicitly.
    out_disabled = tmp_path / "basic_disabled.nc"
    proc_off = subprocess.run(
        [
            *cli,
            "prepare",
            "--input",
            str(pl_path),
            "--ps-file",
            str(sfc_path),
            "--surface-file",
            str(sfc_path),
            "--no-surface-anchors",
            "-T",
            "7",
            "-L",
            "20",
            "--output",
            str(out_disabled),
        ],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_off.returncode != 0
    assert "unsupported masked points" in (proc_off.stdout + proc_off.stderr)
    assert "openlbm prepare --use-surface-anchors" in (proc_off.stdout + proc_off.stderr)
    assert not out_disabled.exists()


def test_cli_prepare_swapped_cf_height_order_and_no_surface_anchors(tmp_path: Path) -> None:
    """CLI prepare selects 2 m/10 m CF anchors independent of 100 m variable order and honors --no-surface-anchors."""
    cli = resolve_openlbm_cli()
    env = _clean_env()

    ds_base = reanalysis.make_synthetic_reanalysis_dataset(n_lat=37, n_lon=72)
    ref = prepare_basic_state(ds_base, truncation=7, nlev=20, use_surface_anchors=True)

    lat_vals = ds_base["latitude"].values
    lon_vals = ds_base["longitude"].values
    t2m_vals = ds_base["t2m"].values
    u10_vals = ds_base["u10"].values
    v10_vals = ds_base["v10"].values
    t100m_vals = t2m_vals - 20.23
    u100m_vals = u10_vals + 15.0
    v100m_vals = v10_vals - 12.0

    # Put 100 m CF-height variables BEFORE 2 m / 10 m variables in a separate surface file.
    pl_path = tmp_path / "pl_in.nc"
    sfc_swapped_path = tmp_path / "sfc_swapped_2m_100m.nc"
    ds_base[["u", "v", "t", "sp"]].to_netcdf(pl_path)

    ds_sfc_swapped = xr.Dataset(
        data_vars={
            "temp_100m": (
                ("latitude", "longitude"),
                t100m_vals,
                {
                    "units": "K",
                    "standard_name": "air_temperature",
                    "coordinates": "height_100m",
                },
            ),
            "wind_u_100m": (
                ("latitude", "longitude"),
                u100m_vals,
                {
                    "units": "m s-1",
                    "standard_name": "eastward_wind",
                    "coordinates": "height_100m",
                },
            ),
            "wind_v_100m": (
                ("latitude", "longitude"),
                v100m_vals,
                {
                    "units": "m s-1",
                    "standard_name": "northward_wind",
                    "coordinates": "height_100m",
                },
            ),
            "temp_2m": (
                ("latitude", "longitude"),
                t2m_vals,
                {
                    "units": "K",
                    "standard_name": "air_temperature",
                    "coordinates": "height_2m",
                },
            ),
            "wind_u_10m": (
                ("latitude", "longitude"),
                u10_vals,
                {
                    "units": "m s-1",
                    "standard_name": "eastward_wind",
                    "coordinates": "height_10m",
                },
            ),
            "wind_v_10m": (
                ("latitude", "longitude"),
                v10_vals,
                {
                    "units": "m s-1",
                    "standard_name": "northward_wind",
                    "coordinates": "height_10m",
                },
            ),
        },
        coords={
            "latitude": ("latitude", lat_vals, {"units": "degrees_north"}),
            "longitude": ("longitude", lon_vals, {"units": "degrees_east"}),
            "height_2m": ((), 2.0, {"units": "m", "standard_name": "height", "positive": "up"}),
            "height_10m": ((), 10.0, {"units": "m", "standard_name": "height", "positive": "up"}),
            "height_100m": (
                (),
                100.0,
                {"units": "m", "standard_name": "height", "positive": "up"},
            ),
        },
    )
    ds_sfc_swapped.to_netcdf(sfc_swapped_path)

    # 1. --surface-file auto-enables anchors and picks 2 m / 10 m even though 100 m appears first.
    out_nc = tmp_path / "swapped_out.nc"
    proc_ok = subprocess.run(
        [
            *cli,
            "prepare",
            "--input",
            str(pl_path),
            "--surface-file",
            str(sfc_swapped_path),
            "-T",
            "7",
            "-L",
            "20",
            "--output",
            str(out_nc),
            "--verify",
        ],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0, f"STDOUT:\n{proc_ok.stdout}\nSTDERR:\n{proc_ok.stderr}"
    assert "surface_anchors=enabled" in proc_ok.stdout
    assert "DryLBM.from_netcdf verified: T7L20" in proc_ok.stdout
    with xr.open_dataset(out_nc) as ds_out:
        assert int(ds_out.attrs["reanalysis_use_surface_anchors"]) == 1
        assert int(ds_out.attrs["reanalysis_total_anchored"]) > 0
        for name in ("u", "v", "T", "ps"):
            np.testing.assert_allclose(
                ds_out[name].values, ref[name].values, rtol=1e-13, atol=1e-13
            )

    # 2. Same swapped surface file with --no-surface-anchors rejects underground levels with CLI hint.
    out_disabled = tmp_path / "swapped_disabled.nc"
    proc_off = subprocess.run(
        [
            *cli,
            "prepare",
            "--input",
            str(pl_path),
            "--surface-file",
            str(sfc_swapped_path),
            "--no-surface-anchors",
            "-T",
            "7",
            "-L",
            "20",
            "--output",
            str(out_disabled),
        ],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_off.returncode != 0
    combined = proc_off.stdout + proc_off.stderr
    assert "unsupported masked points" in combined
    assert "openlbm prepare --use-surface-anchors" in combined
    assert not out_disabled.exists()

    # 3. Packaged CLI must call public prepare_basic_state(..., return_diagnostics=True).
    cli_src = (Path(__file__).resolve().parents[1] / "python" / "openlbm" / "cli.py").read_text(
        encoding="utf-8"
    )
    assert "_prepare_basic_state_with_diagnostics" not in cli_src
    assert "return_diagnostics=True" in cli_src


def test_cli_prepare_hybrid_and_overrides(tmp_path: Path) -> None:
    """openlbm prepare supports hybrid-sigma-pressure coordinates and hybrid overrides."""
    cli = resolve_openlbm_cli()
    env = _clean_env()

    ds_hyb = reanalysis.make_synthetic_hybrid_dataset(n_lat=37, n_lon=72, use_a_p0=True)
    hyb_path = tmp_path / "hybrid_in.nc"
    ds_hyb.to_netcdf(hyb_path)
    out_nc = tmp_path / "hybrid_out.nc"

    proc = subprocess.run(
        [
            *cli,
            "prepare",
            "--input",
            str(hyb_path),
            "--vertical-coord",
            "hybrid",
            "--a-var",
            "a",
            "--b-var",
            "b",
            "--p0",
            "100000",
            "-T",
            "7",
            "-L",
            "5",
            "--output",
            str(out_nc),
            "--verify",
        ],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "DryLBM.from_netcdf verified: T7L5" in proc.stdout
    assert out_nc.exists()


def test_cli_info_file_netcdf_and_non_si_advisories(tmp_path: Path) -> None:
    """openlbm info <file.nc> inspects metadata, sigma range, persisted attrs, and non-SI units."""
    cli = resolve_openlbm_cli()
    env = _clean_env()

    with DryLBM(truncation=5, nlev=4, pi_damping=1e-6) as model:
        bs = model.get_basic_state()
        nc_path = tmp_path / "non_si_basic.nc"
        write_netcdf(
            nc_path,
            {
                "u": bs["u"] * 3.6,
                "v": bs["v"],
                "T": bs["T"] - 273.15,
                "ps": bs["ps"] / 100.0,
            },
            sigma=model.sigma,
            sigma_half=model.sigma_half,
            lat=model.lat,
            lon=model.lon,
            attrs={
                "truncation": 5,
                "vertical_coord_type": "sigma",
                "vertical_scheme": "simmons_burridge",
                "hdiff_momentum_mode": "shifted",
                "pi_damping": 1e-6,
            },
            var_attrs={
                "u": {"units": "km h-1"},
                "v": {"units": "m s-1"},
                "T": {"units": "degC", "standard_name": "air_temperature"},
                "ps": {"units": "hPa", "standard_name": "surface_air_pressure"},
            },
        )

    # Human-readable text output
    proc_txt = subprocess.run(
        [*cli, "info", str(nc_path)],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_txt.returncode == 0, f"STDOUT:\n{proc_txt.stdout}\nSTDERR:\n{proc_txt.stderr}"
    assert "NetCDF4" in proc_txt.stdout
    assert "T5" in proc_txt.stdout
    assert "sigma=" in proc_txt.stdout
    assert "simmons_burridge" in proc_txt.stdout
    assert "degC" in proc_txt.stdout
    assert "hPa" in proc_txt.stdout
    assert "--convert-units" in proc_txt.stdout

    # JSON output
    proc_json = subprocess.run(
        [*cli, "info", str(nc_path), "--json"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_json.returncode == 0, f"STDOUT:\n{proc_json.stdout}\nSTDERR:\n{proc_json.stderr}"
    payload = json.loads(proc_json.stdout)
    assert payload["format"] == "NetCDF4"
    assert payload["inferred_truncation"] == 5
    assert payload["saved_truncation"] == 5
    assert payload["vertical_coord_type"] == "sigma"
    assert payload["has_sigma_half"] is True
    assert len(payload["sigma_range"]) == 2
    assert payload["persisted_metadata"]["vertical_scheme"] == "simmons_burridge"
    assert payload["persisted_metadata"]["hdiff_momentum_mode"] == "shifted"
    assert payload["variables"]["T"]["units"] == "degC"
    assert payload["variables"]["T"]["requires_convert_units"] is True
    assert payload["variables"]["ps"]["units"] == "hPa"
    assert payload["variables"]["ps"]["requires_convert_units"] is True
    assert payload["variables"]["v"]["requires_convert_units"] is False
    assert len(payload["non_si_advisories"]) == 3  # u, T, ps

    # Reject incompatible -T or -L flags with file path
    for flag in (["-T", "5"], ["-L", "4"]):
        proc_bad = subprocess.run(
            [*cli, "info", str(nc_path), *flag],
            check=False,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc_bad.returncode != 0
        assert "Cannot specify -T/--truncation or -L/--nlev" in proc_bad.stderr


@pytest.mark.grib
def test_cli_info_file_grib2(tmp_path: Path) -> None:
    """openlbm info <file.grib2> reports GRIB2 metadata and valid JSON."""
    pytest.importorskip("eccodes")
    cli = resolve_openlbm_cli()
    env = _clean_env()

    with DryLBM(truncation=5, nlev=4) as model:
        bs = model.get_basic_state()
        grib_path = tmp_path / "basic.grib2"
        write_grib(grib_path, bs, sigma=model.sigma, lat=model.lat, lon=model.lon)

    proc_txt = subprocess.run(
        [*cli, "info", str(grib_path)],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_txt.returncode == 0, f"STDOUT:\n{proc_txt.stdout}\nSTDERR:\n{proc_txt.stderr}"
    assert "GRIB2" in proc_txt.stdout
    assert "sigma=" in proc_txt.stdout

    proc_json = subprocess.run(
        [*cli, "info", str(grib_path), "--json"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_json.returncode == 0, f"STDOUT:\n{proc_json.stdout}\nSTDERR:\n{proc_json.stderr}"
    payload = json.loads(proc_json.stdout)
    assert payload["format"] == "GRIB2"
    assert payload["vertical_coord_type"] == "sigma"
    assert payload["grid"]["nlev"] == 4
    assert payload["variables"]["T"]["units"] == "K"
    assert payload["non_si_advisories"] == []


def test_cli_info_synthetic_backward_compat_and_lazy_import(tmp_path: Path) -> None:
    """openlbm info -T 21 -L 20 preserves existing single-line output and avoids importing reanalysis."""
    cli = resolve_openlbm_cli()
    env = _clean_env()

    proc = subprocess.run(
        [*cli, "info", "-T", "21", "-L", "20"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    line = proc.stdout.strip()
    assert line.startswith("OpenLBM v")
    assert "T21L20 (32x64 Gaussian grid, 484 modes, state_size=29524" in line
    assert "\n" not in line

    # Verify openlbm/cli.py lazy-imports openlbm.reanalysis and xarray (no top-level imports)
    import ast

    cli_source = Path(__file__).resolve().parent.parent / "python" / "openlbm" / "cli.py"
    tree = ast.parse(cli_source.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("xarray", "openlbm.reanalysis")), (
                    f"Unexpected top-level import {alias.name!r} in cli.py"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "reanalysis" not in mod and not mod.startswith("xarray"), (
                f"Unexpected top-level import from {mod!r} in cli.py"
            )


def test_cli_solve_and_integrate_convert_units(tmp_path: Path) -> None:
    """--convert-units converts non-SI basic state, forcing, and initial state while default stays strict."""
    cli = resolve_openlbm_cli()
    env = _clean_env()

    with DryLBM(truncation=5, nlev=4) as ref:
        bs_si = ref.get_basic_state()
        heating_si = np.zeros((ref.nlev, ref.nlat, ref.nlon), dtype=np.float64)
        heating_si[2, ref.nlat // 2, 0] = 2.0 / 86400.0
        init_t = np.zeros((ref.nlev, ref.nlat, ref.nlon), dtype=np.float64)
        init_t[1, ref.nlat // 2, 0] = 1.5
        init_ps = np.full((ref.nlat, ref.nlon), 100.0, dtype=np.float64)

        bs_si_nc = tmp_path / "bs_si.nc"
        bs_non_si_nc = tmp_path / "bs_non_si.nc"
        f_si_nc = tmp_path / "f_si.nc"
        f_non_si_nc = tmp_path / "f_non_si.nc"
        init_si_nc = tmp_path / "init_si.nc"
        init_non_si_nc = tmp_path / "init_non_si.nc"

        ref.to_netcdf(bs_si_nc)
        write_netcdf(
            bs_non_si_nc,
            {
                "u": bs_si["u"] * 3.6,
                "v": bs_si["v"],
                "T": bs_si["T"] - 273.15,
                "ps": bs_si["ps"] / 100.0,
            },
            sigma=ref.sigma,
            sigma_half=ref.sigma_half,
            lat=ref.lat,
            lon=ref.lon,
            attrs={
                "truncation": 5,
                "vertical_coord_type": "sigma",
                "vertical_scheme": "simmons_burridge",
                "hdiff_momentum_mode": "shifted",
            },
            var_attrs={
                "u": {"units": "km h-1"},
                "v": {"units": "m s-1"},
                "T": {"units": "degC", "standard_name": "air_temperature"},
                "ps": {"units": "hPa", "standard_name": "surface_air_pressure"},
            },
        )
        write_netcdf(
            f_si_nc,
            {"forcing_T": heating_si},
            sigma=ref.sigma,
            lat=ref.lat,
            lon=ref.lon,
        )
        write_netcdf(
            f_non_si_nc,
            {"forcing_T": heating_si * 86400.0},
            sigma=ref.sigma,
            lat=ref.lat,
            lon=ref.lon,
            var_attrs={"forcing_T": {"units": "K day-1"}},
        )
        write_netcdf(
            init_si_nc,
            {"T": init_t, "ps": init_ps},
            sigma=ref.sigma,
            lat=ref.lat,
            lon=ref.lon,
        )
        write_netcdf(
            init_non_si_nc,
            {"T": init_t, "ps": init_ps / 100.0},
            sigma=ref.sigma,
            lat=ref.lat,
            lon=ref.lon,
            var_attrs={"T": {"units": "degC"}, "ps": {"units": "hPa"}},
        )

    # 1. Strict default (without --convert-units) rejects non-SI inputs for both solve and integrate.
    for cmd_args in (
        [
            "solve",
            "--basic-state",
            str(bs_non_si_nc),
            "--forcing",
            str(f_non_si_nc),
            "--output",
            str(tmp_path / "fail_solve.nc"),
        ],
        [
            "integrate",
            "--basic-state",
            str(bs_non_si_nc),
            "--forcing",
            str(f_non_si_nc),
            "--initial-state",
            str(init_non_si_nc),
            "--output",
            str(tmp_path / "fail_int.nc"),
            "--nsteps",
            "2",
        ],
    ):
        proc_fail = subprocess.run(
            [*cli, *cmd_args],
            check=False,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc_fail.returncode != 0
        assert "units" in proc_fail.stderr.lower()

    # 2. Solve with --convert-units matches SI reference solve.
    out_solve_si = tmp_path / "solve_si.nc"
    out_solve_conv = tmp_path / "solve_conv.nc"
    for bs_p, f_p, out_p, extra in (
        (bs_si_nc, f_si_nc, out_solve_si, []),
        (bs_non_si_nc, f_non_si_nc, out_solve_conv, ["--convert-units"]),
    ):
        proc = subprocess.run(
            [
                *cli,
                "solve",
                "--basic-state",
                str(bs_p),
                "--forcing",
                str(f_p),
                "--output",
                str(out_p),
                "--tol",
                "1e-10",
                *extra,
            ],
            check=False,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    res_si = read_netcdf(out_solve_si)["fields"]
    res_conv = read_netcdf(out_solve_conv)["fields"]
    for key in ("u", "v", "T", "ps"):
        np.testing.assert_allclose(res_conv[key], res_si[key], rtol=1e-10, atol=1e-12)

    # 3. Integrate with --convert-units (non-SI basic state, forcing, and initial state) matches SI.
    out_int_si = tmp_path / "int_si.nc"
    out_int_conv = tmp_path / "int_conv.nc"
    for bs_p, f_p, init_p, out_p, extra in (
        (bs_si_nc, f_si_nc, init_si_nc, out_int_si, []),
        (bs_non_si_nc, f_non_si_nc, init_non_si_nc, out_int_conv, ["--convert-units"]),
    ):
        proc = subprocess.run(
            [
                *cli,
                "integrate",
                "--basic-state",
                str(bs_p),
                "--forcing",
                str(f_p),
                "--initial-state",
                str(init_p),
                "--output",
                str(out_p),
                "--dt",
                "1800",
                "--nsteps",
                "4",
                *extra,
            ],
            check=False,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    int_si = read_netcdf(out_int_si)["fields"]
    int_conv = read_netcdf(out_int_conv)["fields"]
    for key in ("u", "v", "T", "ps"):
        np.testing.assert_allclose(int_conv[key], int_si[key], rtol=1e-10, atol=1e-12)


def test_cli_info_surface_only_float32_trajectory(tmp_path: Path) -> None:
    """Surface-only float32 NetCDF trajectory reports nlev=None, actual dims, and float32 dtype."""
    netCDF4 = pytest.importorskip("netCDF4")
    cli = resolve_openlbm_cli()
    env = _clean_env()

    nc_path = tmp_path / "surface_traj_f32.nc"
    with netCDF4.Dataset(str(nc_path), "w", format="NETCDF4") as ds:
        ds.createDimension("time", 3)
        ds.createDimension("lat", 16)
        ds.createDimension("lon", 32)
        t_var = ds.createVariable("time", "f8", ("time",))
        t_var.units = "seconds since 2000-01-01 00:00:00"
        t_var[:] = [0.0, 3600.0, 7200.0]
        lat_var = ds.createVariable("lat", "f8", ("lat",))
        lat_var[:] = np.linspace(-80.0, 80.0, 16)
        lon_var = ds.createVariable("lon", "f8", ("lon",))
        lon_var[:] = np.linspace(0.0, 348.75, 32)
        ps_var = ds.createVariable("ps", "f4", ("time", "lat", "lon"))
        ps_var.units = "hPa"
        ps_var.standard_name = "surface_air_pressure"
        ps_var[:] = np.full((3, 16, 32), 1013.25, dtype=np.float32)

    proc_json = subprocess.run(
        [*cli, "info", str(nc_path), "--json"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_json.returncode == 0, f"STDOUT:\n{proc_json.stdout}\nSTDERR:\n{proc_json.stderr}"
    payload = json.loads(proc_json.stdout)
    assert payload["format"] == "NetCDF4"
    assert payload["grid"] == {"nlat": 16, "nlon": 32, "nlev": None, "ntime": 3}
    assert payload["vertical_coord_type"] is None
    assert payload["sigma_range"] is None
    assert payload["has_sigma_half"] is False
    ps_info = payload["variables"]["ps"]
    assert ps_info["dims"] == ["time", "lat", "lon"]
    assert ps_info["shape"] == [3, 16, 32]
    assert ps_info["dtype"] == "float32"
    assert ps_info["units"] == "hPa"
    assert ps_info["requires_convert_units"] is True

    proc_txt = subprocess.run(
        [*cli, "info", str(nc_path)],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_txt.returncode == 0, f"STDOUT:\n{proc_txt.stdout}\nSTDERR:\n{proc_txt.stderr}"
    assert "3 time steps" in proc_txt.stdout
    assert "3 levels" not in proc_txt.stdout
    assert "dims=(time, lat, lon)" in proc_txt.stdout
    assert "dtype=float32" in proc_txt.stdout
    assert "--convert-units" in proc_txt.stdout


def test_cli_info_large_sparse_trajectory_without_materializing(tmp_path: Path) -> None:
    """openlbm info inspects a sparse >622 MB trajectory from metadata without reading full data."""
    netCDF4 = pytest.importorskip("netCDF4")
    cli = resolve_openlbm_cli()
    env = _clean_env()

    # 500 x 20 x 64 x 128 x 8 bytes = 655,360,000 bytes (~625 MiB > 512 MiB default read cap),
    # while leaving chunks unallocated keeps the NetCDF4 file on disk around ~20 KB.
    ntime, nlev, nlat, nlon = 500, 20, 64, 128
    nc_path = tmp_path / "sparse_long_traj.nc"
    with netCDF4.Dataset(str(nc_path), "w", format="NETCDF4") as ds:
        ds.vertical_coord_type = "sigma"
        ds.vertical_scheme = "simmons_burridge"
        ds.createDimension("time", ntime)
        ds.createDimension("sigma", nlev)
        ds.createDimension("lat", nlat)
        ds.createDimension("lon", nlon)

        t_var = ds.createVariable("time", "f8", ("time",))
        t_var.units = "seconds since 2000-01-01 00:00:00"
        t_var[:] = np.arange(ntime, dtype=np.float64) * 3600.0

        sig_var = ds.createVariable("sigma", "f8", ("sigma",))
        sig_var[:] = np.linspace(0.05, 0.995, nlev)

        lat_var = ds.createVariable("lat", "f8", ("lat",))
        lat_var[:] = np.linspace(-87.86, 87.86, nlat)

        lon_var = ds.createVariable("lon", "f8", ("lon",))
        lon_var[:] = np.linspace(0.0, 360.0 - 360.0 / nlon, nlon)

        u_var = ds.createVariable(
            "u",
            "f4",
            ("time", "sigma", "lat", "lon"),
            chunksizes=(1, nlev, nlat, nlon),
            zlib=True,
        )
        u_var.units = "m s-1"
        ps_var = ds.createVariable(
            "ps",
            "f8",
            ("time", "lat", "lon"),
            chunksizes=(1, nlat, nlon),
            zlib=True,
        )
        ps_var.units = "Pa"

    # Confirm the file is tiny on disk while full read_netcdf rejects its >622 MB float64 footprint.
    assert nc_path.stat().st_size < 100_000
    with pytest.raises(ValueError, match="max_bytes"):
        read_netcdf(nc_path)

    proc_json = subprocess.run(
        [*cli, "info", str(nc_path), "--json"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_json.returncode == 0, f"STDOUT:\n{proc_json.stdout}\nSTDERR:\n{proc_json.stderr}"
    payload = json.loads(proc_json.stdout)
    assert payload["format"] == "NetCDF4"
    assert payload["grid"] == {"nlat": nlat, "nlon": nlon, "nlev": nlev, "ntime": ntime}
    assert payload["vertical_coord_type"] == "sigma"
    assert payload["sigma_range"] == pytest.approx([0.05, 0.995])
    assert payload["variables"]["u"]["dims"] == ["time", "sigma", "lat", "lon"]
    assert payload["variables"]["u"]["shape"] == [ntime, nlev, nlat, nlon]
    assert payload["variables"]["u"]["dtype"] == "float32"
    assert payload["variables"]["ps"]["dims"] == ["time", "lat", "lon"]
    assert payload["variables"]["ps"]["shape"] == [ntime, nlat, nlon]
    assert payload["variables"]["ps"]["dtype"] == "float64"


def test_cli_info_surface_ensemble_member_axis_not_vertical(tmp_path: Path) -> None:
    """Surface-only ensemble (member, time, lat, lon) does not misclassify member as vertical."""
    netCDF4 = pytest.importorskip("netCDF4")
    cli = resolve_openlbm_cli()
    env = _clean_env()

    nc_path = tmp_path / "surface_ensemble.nc"
    with netCDF4.Dataset(str(nc_path), "w", format="NETCDF4") as ds:
        ds.createDimension("member", 5)
        ds.createDimension("time", 3)
        ds.createDimension("lat", 16)
        ds.createDimension("lon", 32)

        m_var = ds.createVariable("member", "i4", ("member",))
        m_var.standard_name = "realization"
        m_var[:] = np.arange(5, dtype=np.int32)

        t_var = ds.createVariable("time", "f8", ("time",))
        t_var.units = "seconds since 2000-01-01 00:00:00"
        t_var[:] = [0.0, 3600.0, 7200.0]

        lat_var = ds.createVariable("lat", "f8", ("lat",))
        lat_var[:] = np.linspace(-80.0, 80.0, 16)

        lon_var = ds.createVariable("lon", "f8", ("lon",))
        lon_var[:] = np.linspace(0.0, 348.75, 32)

        ps_var = ds.createVariable("ps", "f4", ("member", "time", "lat", "lon"))
        ps_var.units = "hPa"
        ps_var.standard_name = "surface_air_pressure"
        ps_var[:] = np.full((5, 3, 16, 32), 1013.25, dtype=np.float32)

    proc_json = subprocess.run(
        [*cli, "info", str(nc_path), "--json"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_json.returncode == 0, f"STDOUT:\n{proc_json.stdout}\nSTDERR:\n{proc_json.stderr}"
    payload = json.loads(proc_json.stdout)
    assert payload["format"] == "NetCDF4"
    assert payload["grid"] == {"nlat": 16, "nlon": 32, "nlev": None, "ntime": 3}
    assert payload["extra_dims"] == {"member": 5}
    assert payload["vertical_coord_type"] is None
    assert payload["sigma_range"] is None
    assert payload["has_sigma_half"] is False
    assert "member" not in payload["variables"]
    ps_info = payload["variables"]["ps"]
    assert ps_info["dims"] == ["member", "time", "lat", "lon"]
    assert ps_info["shape"] == [5, 3, 16, 32]
    assert ps_info["dtype"] == "float32"
    assert ps_info["units"] == "hPa"
    assert ps_info["requires_convert_units"] is True

    proc_txt = subprocess.run(
        [*cli, "info", str(nc_path)],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_txt.returncode == 0, f"STDOUT:\n{proc_txt.stdout}\nSTDERR:\n{proc_txt.stderr}"
    assert "5 levels" not in proc_txt.stdout
    assert "realization" not in proc_txt.stdout
    assert "3 time steps" in proc_txt.stdout
    assert "Extra dimensions: member=5 (unsupported by DryLBM)" in proc_txt.stdout
    assert "Vertical: none (surface-only)" in proc_txt.stdout
    assert "dims=(member, time, lat, lon)" in proc_txt.stdout

    # Also confirm an explicit vertical coordinate (plev) alongside member is classified properly.
    plev_ens_path = tmp_path / "isobaric_ensemble.nc"
    with netCDF4.Dataset(str(plev_ens_path), "w", format="NETCDF4") as ds:
        ds.createDimension("member", 5)
        ds.createDimension("time", 3)
        ds.createDimension("plev", 4)
        ds.createDimension("lat", 16)
        ds.createDimension("lon", 32)

        m_var = ds.createVariable("member", "i4", ("member",))
        m_var.standard_name = "realization"
        m_var[:] = np.arange(5, dtype=np.int32)

        t_var = ds.createVariable("time", "f8", ("time",))
        t_var.units = "seconds since 2000-01-01 00:00:00"
        t_var[:] = [0.0, 3600.0, 7200.0]

        p_var = ds.createVariable("plev", "f8", ("plev",))
        p_var.units = "hPa"
        p_var.standard_name = "air_pressure"
        p_var.axis = "Z"
        p_var[:] = [1000.0, 850.0, 500.0, 200.0]

        lat_var = ds.createVariable("lat", "f8", ("lat",))
        lat_var[:] = np.linspace(-80.0, 80.0, 16)

        lon_var = ds.createVariable("lon", "f8", ("lon",))
        lon_var[:] = np.linspace(0.0, 348.75, 32)

        t3d = ds.createVariable("T", "f4", ("member", "time", "plev", "lat", "lon"))
        t3d.units = "K"
        t3d[:] = np.full((5, 3, 4, 16, 32), 250.0, dtype=np.float32)

    proc_plev = subprocess.run(
        [*cli, "info", str(plev_ens_path), "--json"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_plev.returncode == 0, f"STDOUT:\n{proc_plev.stdout}\nSTDERR:\n{proc_plev.stderr}"
    plev_payload = json.loads(proc_plev.stdout)
    assert plev_payload["grid"] == {"nlat": 16, "nlon": 32, "nlev": 4, "ntime": 3}
    assert plev_payload["extra_dims"] == {"member": 5}
    assert plev_payload["vertical_coord_type"] == "isobaric"
    assert plev_payload["sigma_range"] is None
    assert "member" not in plev_payload["variables"]
    assert "plev" not in plev_payload["variables"]
    assert plev_payload["variables"]["T"]["dims"] == ["member", "time", "plev", "lat", "lon"]
    assert plev_payload["variables"]["T"]["shape"] == [5, 3, 4, 16, 32]


def test_cli_combined_prepare_info_convert_units_progress_and_exit_code_2(tmp_path: Path) -> None:
    """Verify combined #272/#275/#278 CLI workflow: prepare -> info -> solve/integrate."""
    cli = resolve_openlbm_cli()
    env = _clean_env()

    # 1. Prepare a T5L5 basic state from synthetic reanalysis via packaged `openlbm prepare`.
    prepared_nc = tmp_path / "prepared_t5l5.nc"
    proc_prep = subprocess.run(
        [*cli, "prepare", "--demo", "-T", "5", "-L", "5", "--output", str(prepared_nc)],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_prep.returncode == 0, f"STDOUT:\n{proc_prep.stdout}\nSTDERR:\n{proc_prep.stderr}"
    assert prepared_nc.exists()

    # 2. Inspect the prepared file via file-aware `openlbm info --json`.
    proc_info = subprocess.run(
        [*cli, "info", str(prepared_nc), "--json"],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_info.returncode == 0, f"STDOUT:\n{proc_info.stdout}\nSTDERR:\n{proc_info.stderr}"
    info_payload = json.loads(proc_info.stdout)
    assert info_payload["format"] == "NetCDF4"
    assert info_payload["inferred_truncation"] == 5
    assert info_payload["saved_truncation"] == 5
    assert info_payload["grid"]["nlev"] == 5
    assert info_payload["vertical_coord_type"] == "sigma"

    # 3. Write a non-SI thermal forcing (K day-1) on the prepared model grid.
    with DryLBM.from_netcdf(prepared_nc, spectral_truncate=True) as model:
        forcing_T_kday = np.zeros((model.nlev, model.nlat, model.nlon), dtype=np.float64)
        forcing_T_kday[2, model.nlat // 2, :] = np.cos(np.deg2rad(model.lon))
        forcing_nc = tmp_path / "forcing_kday.nc"
        write_netcdf(
            forcing_nc,
            {"forcing_T": forcing_T_kday},
            sigma=model.sigma,
            lat=model.lat,
            lon=model.lon,
            var_attrs={"forcing_T": {"units": "K day-1"}},
        )

    # 4. Run `openlbm solve` with `--convert-units` under `--progress off` vs `--progress on`:
    #    progress output on stderr must be observational and bit-for-bit identical in output.
    solve_off_nc = tmp_path / "solve_off.nc"
    solve_on_nc = tmp_path / "solve_on.nc"
    for out_path, prog_mode in ((solve_off_nc, "off"), (solve_on_nc, "on")):
        proc_solve = subprocess.run(
            [
                *cli,
                "solve",
                "--basic-state",
                str(prepared_nc),
                "--spectral-truncate",
                "--forcing",
                str(forcing_nc),
                "--convert-units",
                "--pi-damping",
                "1e-6",
                "--progress",
                prog_mode,
                "--max-iter",
                "100",
                "--output",
                str(out_path),
            ],
            check=False,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc_solve.returncode == 0, (
            f"solve ({prog_mode}) failed:\nSTDOUT:\n{proc_solve.stdout}\nSTDERR:\n{proc_solve.stderr}"
        )
        assert "Solved T5L5" in proc_solve.stdout
        if prog_mode == "on":
            assert "openlbm: solving T5L5" in proc_solve.stderr
            assert "openlbm: solve converged" in proc_solve.stderr
        else:
            assert "openlbm: solving T5L5" not in proc_solve.stderr

    fields_off = read_netcdf(solve_off_nc)["fields"]
    fields_on = read_netcdf(solve_on_nc)["fields"]
    assert fields_off.keys() == fields_on.keys()
    for name in fields_off:
        np.testing.assert_array_equal(fields_off[name], fields_on[name])

    # 5. Run `openlbm integrate` with `--convert-units` under `--progress off` vs `--progress on`:
    #    bit-for-bit identical output, and numerical blow-up exits 2 without writing output.
    int_off_nc = tmp_path / "int_off.nc"
    int_on_nc = tmp_path / "int_on.nc"
    for out_path, prog_mode in ((int_off_nc, "off"), (int_on_nc, "on")):
        proc_int = subprocess.run(
            [
                *cli,
                "integrate",
                "--basic-state",
                str(prepared_nc),
                "--spectral-truncate",
                "--forcing",
                str(forcing_nc),
                "--convert-units",
                "--scheme",
                "semi_implicit",
                "--dt",
                "1800",
                "--nsteps",
                "4",
                "--progress",
                prog_mode,
                "--output",
                str(out_path),
            ],
            check=False,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc_int.returncode == 0, (
            f"integrate ({prog_mode}) failed:\nSTDOUT:\n{proc_int.stdout}\nSTDERR:\n{proc_int.stderr}"
        )
        assert "Integrated T5L5" in proc_int.stdout
        if prog_mode == "on":
            assert "openlbm: integrating (" in proc_int.stderr
            assert "openlbm: integrated 4/4 steps" in proc_int.stderr
        else:
            assert "openlbm: integrating (" not in proc_int.stderr

    int_fields_off = read_netcdf(int_off_nc)["fields"]
    int_fields_on = read_netcdf(int_on_nc)["fields"]
    assert int_fields_off.keys() == int_fields_on.keys()
    for name in int_fields_off:
        np.testing.assert_array_equal(int_fields_off[name], int_fields_on[name])

    # Numerical failure with `--convert-units --progress on` must exit 2 and not write output.
    bad_out_nc = tmp_path / "int_blowup.nc"
    proc_bad = subprocess.run(
        [
            *cli,
            "integrate",
            "--basic-state",
            str(prepared_nc),
            "--spectral-truncate",
            "--forcing",
            str(forcing_nc),
            "--convert-units",
            "--scheme",
            "rk4",
            "--dt",
            "1000000",
            "--nsteps",
            "50",
            "--progress",
            "on",
            "--output",
            str(bad_out_nc),
        ],
        check=False,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_bad.returncode == 2, (
        f"Expected exit code 2, got {proc_bad.returncode}\nSTDOUT:\n{proc_bad.stdout}\n"
        f"STDERR:\n{proc_bad.stderr}"
    )
    assert not bad_out_nc.exists()
    assert "Integration failed" in proc_bad.stderr
    assert "non-finite" in proc_bad.stderr.lower()
    assert "Output not written." in proc_bad.stderr
    assert "openlbm: error:" not in proc_bad.stderr
