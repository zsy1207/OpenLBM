"""Synthetic mechanics only: never manufacture a successful old-LBM reference."""

from pathlib import Path

import numpy as np
import pytest
from openlbm import DryLBM


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "examples/legacy_comparison")
    )
    import historical_dry_compare

    return historical_dry_compare


def test_missing_old_reference_is_not_admissible(driver):
    with pytest.raises(ValueError, match="no matching independent actual old dry reference review"):
        driver.verify_review(
            {"status": "synthetic_not_actual"},
            case="T21",
            receipt={},
            proof={},
            accounting_sha="",
            accounting_text="",
            ledger_sha="",
        )
    # An incomplete review may not even reach the receipt checks. There are
    # intentionally no synthetic success receipts or realistic archive files.
    incomplete = {
        "status": "passed_independent_actual_old_dry_reference",
        "schema": driver.REVIEW_SCHEMA,
        "reviewer": "synthetic reviewer",
        "case": "T21",
        "checks": {k: False for k in driver.REVIEW_CHECKS},
    }
    with pytest.raises(ValueError, match="checks incomplete"):
        driver.verify_review(
            incomplete,
            case="T21",
            receipt={},
            proof={},
            accounting_sha="",
            accounting_text="",
            ledger_sha="",
        )


def test_native_build_attestation_negative_controls(driver):
    with pytest.raises(ValueError, match="independent actual OpenLBM native build review required"):
        driver.verify_native_build_review({}, native_sha="", sources={}, build_log_sha="")
    # This inconsistent synthetic review intentionally cannot be accepted.
    review = {
        "schema": driver.BUILD_REVIEW_SCHEMA,
        "status": "passed_actual_openlbm_native_build_review",
        "reviewer": "synthetic sentinel",
        "native_sha256": "not-this-artifact",
        "build_log_sha256": "not-this-log",
    }
    with pytest.raises(ValueError, match="native artifact pin differs"):
        driver.verify_native_build_review(
            review, native_sha="different", sources={}, build_log_sha=""
        )
    review["native_sha256"] = "test-artifact"
    with pytest.raises(ValueError, match="actual build log pin differs"):
        driver.verify_native_build_review(
            review, native_sha="test-artifact", sources={}, build_log_sha="different"
        )
    review["build_log_sha256"] = "test-log"
    review["native_source_git_objects"] = {"cpp": "other-native-tree"}
    with pytest.raises(ValueError, match="native source objects differ"):
        driver.verify_native_build_review(
            review,
            native_sha="test-artifact",
            sources={"cpp": "actual-tree"},
            build_log_sha="test-log",
        )
    review["native_source_git_objects"] = {"cpp": "actual-tree"}
    with pytest.raises(ValueError, match="review checks incomplete"):
        driver.verify_native_build_review(
            review,
            native_sha="test-artifact",
            sources={"cpp": "actual-tree"},
            build_log_sha="test-log",
        )


@pytest.mark.parametrize(
    "text,node,error",
    [
        ("123.batch|COMPLETED|0:0|testcompute", "testcompute", "one exact"),
        ("123|FAILED|1:0|testcompute", "testcompute", "allocation failed"),
        ("123|COMPLETED|0:1|testcompute", "testcompute", "allocation failed"),
        ("123|COMPLETED|0:0|anothernode", "testcompute", "node and runtime"),
        ("123|COMPLETED|0:0|login01", "login01", "login node"),
        (
            "123|COMPLETED|0:0|testcompute\n123|COMPLETED|0:0|testcompute",
            "testcompute",
            "one exact",
        ),
        ("123|COMPLETED|0:0", "testcompute", "accounting format"),
    ],
)
def test_accounting_negative_controls(driver, text, node, error):
    # These are generic parser strings, not case receipts or old-run claims.
    with pytest.raises(ValueError, match=error):
        driver.reviewed_accounting(text, "123", node)


def test_extra_evidence_outside_archive_rejected(driver, tmp_path):
    archive = tmp_path / "archive"
    archive.mkdir()
    outside = tmp_path / "not-authorized.txt"
    outside.write_text("pure synthetic sentinel")
    with pytest.raises(ValueError, match="outside the authorized archive root"):
        driver.approved_file(outside, archive, "accounting", "slurm", driver.digest(outside))
    p = archive / "sentinel.txt"
    p.write_text("pure synthetic sentinel")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        driver.approved_file(p, archive, "accounting", "slurm", "0" * 64)


def test_imported_modules_from_other_checkout_rejected(driver, tmp_path):
    # Pytest has physically imported OpenLBM from this checkout, not tmp_path.
    with pytest.raises(ValueError, match="imported OpenLBM module outside registered checkout"):
        driver.loaded_package_lock(tmp_path, {})


def test_stale_comparison_bytecode_rejected(driver, tmp_path):
    folder = tmp_path / "examples" / "legacy_comparison"
    folder.mkdir(parents=True)
    (folder / "synthetic-stale.pyc").touch()
    with pytest.raises(ValueError, match="stale example bytecode"):
        driver.comparison_lock(tmp_path)


def test_metric_gate_synthetic_controls(driver):
    # Pure synthetic numeric rows exercise the gate, not the archive path.
    rows = [
        dict(
            region="global",
            time="all_days",
            field=field,
            vertical_weighting="area_time" if field == "ps_Pa" else "sigma_thickness_time",
            relative_l2=1e-6,
            anomaly_correlation=0.9999999,
            correlation_defined=True,
            rmse=1e-6,
            absolute_linf=2e-6,
            units="Pa" if field == "ps_Pa" else "dimension-specific",
        )
        for field in driver.PRIMARY
    ]
    assert driver.metric_gate(rows)["passed"]
    rows[0]["relative_l2"] = 1e-3
    assert not driver.metric_gate(rows)["passed"]
    rows[0]["relative_l2"] = 0.0
    rows[0]["correlation_defined"] = False
    rows[0]["anomaly_correlation"] = None
    assert not driver.metric_gate(rows)["passed"]
    with pytest.raises(ValueError, match="incomplete global primary"):
        driver.metric_gate(rows[1:])
    with pytest.raises(ValueError, match="duplicate/unknown"):
        driver.metric_gate(rows + rows[:1])


def synthetic_setup(driver, *, wrong_scheme=False):
    c = dict(
        truncation=3,
        nlev=3,
        nlon=16,
        nlat=8,
        dt_sec=2400,
        nsteps=72,
        days=2,
        hdiff_efold_sec=7200.0,
    )
    sigma = np.array([0.82, 0.45, 0.12])
    half = np.array([1.0, 0.65, 0.25, 0.0])
    damp = dict(
        rayleigh_vor=np.full(3, 2e-6),
        rayleigh_div=np.full(3, 3e-6),
        newtonian_T=np.array([4e-6, 5e-6, 6e-6]),
    )
    m = DryLBM(
        truncation=3,
        nlev=3,
        nlat=8,
        nlon=16,
        sigma=sigma,
        sigma_half=half,
        vertical_scheme="simmons_burridge" if wrong_scheme else "arakawa_suarez",
        hdiff_momentum_mode="historical_shifted",
        transient_only=True,
        hdiff_order=2,
        hdiff_efold_sec=7200.0,
        pi_damping=0.0,
        physical_constants=driver.CONSTANTS,
        num_threads=1,
        **damp,
    )
    lat, lon = np.meshgrid(np.deg2rad(m.lat[::-1]), np.deg2rad(m.lon), indexing="ij")
    T = 220 + 70 * sigma[:, None, None] + 2 * np.sin(lat) * np.cos(lon)
    forcing = 1e-5 * sigma[:, None, None] * np.cos(lat) * np.sin(lat) * np.cos(lon)
    z3, z2 = np.zeros_like(T), np.zeros_like(lat)
    d = dict(
        sigma=sigma,
        sigma_half=half,
        gaussian_weights=m.gauss_weights[::-1].copy(),
        lat_north_to_south=m.lat[::-1].copy(),
        lon=m.lon.copy(),
        bs_T=T,
        bs_u=np.broadcast_to(6 * np.cos(lat), T.shape).copy(),
        bs_v=z3,
        bs_ps_Pa=95000 + 1500 * np.sin(lat) * np.sin(lon),
        forcing_T=forcing,
        forcing_vor=z3,
        forcing_div=z3,
        forcing_dlnps=z2,
        forcing_ps_Pa_s=z2,
        **{v: damp[k] for k, v in driver.DAMPING.items()},
    )
    return m, c, d


def test_synthetic_native_clock_and_orientation(driver):
    model, c, d = synthetic_setup(driver)
    with model:
        with pytest.warns(UserWarning, match="sub-truncation power"):
            out, forcing, stats = driver.integrate_history(model, c, d)
        assert stats["actual_operator_calls"] == 74
        assert stats["actual_nominal_steps"] == 72
        assert stats["actual_bootstrap_stages"] == 2
        np.testing.assert_array_equal(out["day_sample_count"], [35, 36])
        np.testing.assert_array_equal(out["day_duration_seconds"], [84000, 86400])
        np.testing.assert_array_equal(out["time_midpoint_seconds"], [43200, 129600])
        np.testing.assert_array_equal(model.get_basic_state()["T"], d["bs_T"][:, ::-1])
        np.testing.assert_array_equal(out["lat_north_to_south"], model.lat[::-1])
        # Independent direct scalar transform of the north-to-south input.
        expected_T = model.grid_to_spec_3d(np.ascontiguousarray(d["forcing_T"][:, ::-1]))
        actual = forcing.reshape(10, model.nmodes)
        np.testing.assert_array_equal(actual[6:9], expected_T)
        assert not actual[:6].any() and not actual[9:].any()
        assert out["ps_Pa"].shape == (2, 8, 16)
        assert np.isfinite(out["ps_Pa"]).all() and np.any(out["ps_Pa"])
        # Only compare this synthetic result to itself: tests the metrics
        # adapter and physical units without asserting any old-model match.
        gate = driver.metric_gate(driver.metrics_rows(out, out))
        assert gate["passed"] and gate["fields"]["ps_Pa"]["units"] == "Pa"


@pytest.mark.parametrize("defect", ["wrong_scheme", "wind_forcing", "latitude_reverse", "damping"])
def test_native_input_rejects_synthetic_defects(driver, defect):
    model, c, d = synthetic_setup(driver, wrong_scheme=defect == "wrong_scheme")
    with model:
        if defect == "wind_forcing":
            d["forcing_vor"] = np.full_like(d["forcing_vor"], 1e-9)
        elif defect == "latitude_reverse":
            d["lat_north_to_south"] = d["lat_north_to_south"][::-1]
        elif defect == "damping":
            d["rayleigh_vor_total_per_s"] = d["rayleigh_vor_total_per_s"] * 1.1
        with pytest.raises(ValueError):
            driver.install_historical_input(model, c, d)
