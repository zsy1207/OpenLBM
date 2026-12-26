"""Actual modern synthetic entry only; no ERA5, Fu or old model data/results."""

import json
import sys
from pathlib import Path

import numpy as np
from openlbm import DryLBM, write_netcdf


def test_reanalysis_classic_damping_modern_dry_manifest(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import reanalysis_transient as runner

    basic, forcing = tmp_path / "synthetic_basic.nc", tmp_path / "synthetic_heating.nc"
    with DryLBM(42, 20, num_threads=1, transient_only=True) as m:
        m.set_basic_state_rest(T0_profile=220.0 + 70.0 * m.sigma, ps0=100000.0)
        actual_constants = {key: m.get_physical_config()[key] for key in runner.CONSTANT_FIELDS}
        m.to_netcdf(basic)
        # Tiny, constant-in-time synthetic heating; four coarse modern steps
        # test entry and metadata mechanics, not a converged physical response.
        lat, lon = np.meshgrid(np.deg2rad(m.lat), np.deg2rad(m.lon), indexing="ij")
        q = 1e-8 * m.sigma[:, None, None] * np.cos(lat) * np.sin(lon)
        write_netcdf(forcing, {"forcing_T": q}, sigma=m.sigma, lat=m.lat, lon=m.lon)
    dest = tmp_path / "synthetic_output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reanalysis_transient.py",
            "--basic",
            str(basic),
            "--forcing",
            str(forcing),
            "--profile",
            "classic",
            "--projection",
            "raw",
            "--dt",
            "21600",
            "--days",
            "1",
            "--output",
            str(dest),
        ],
    )
    runner.main()
    report = json.loads((dest / "manifest.json").read_text())
    assert report["status"] == "COMPLETE_TRAJECTORY"
    assert report["actual_completed_days"] == 1
    assert report["profile"] == "classic" and report["scheme"] == "semi_implicit"
    assert report["physics_scope"] == "modern_strict_dry_linear"
    assert report["forcing_method"] == "user_thermal_netcdf"
    actual = report["actual_physical_config"]
    assert {key: actual[key] for key in runner.CONSTANT_FIELDS} == actual_constants
    assert actual["vertical_scheme"] == actual["hdiff_momentum_mode"] == 0
    assert actual["hdiff_order"] == 2 and actual["pi_damping"] == 0.0
    assert actual["hdiff_efold_sec"] == runner.damping_options("classic", 1)["hdiff_efold_sec"]
    for key in ("rayleigh_vor", "rayleigh_div", "newtonian_T"):
        np.testing.assert_array_equal(
            report["actual_damping_profiles"][key], runner.damping_options("classic", 1)[key]
        )
    pressure = report["pressure_diagnostics"]
    assert pressure["grid_anomaly_Pa"] == "ps_basic_Pa * pi_prime"
    assert pressure["historical_expm1_pressure_history"] is False
    with np.load(dest / "history.npz", allow_pickle=False) as hist:
        assert hist["endpoint"].shape[0] == hist["day_mean"].shape[0] == 1
        assert np.isfinite(hist["endpoint"]).all()
