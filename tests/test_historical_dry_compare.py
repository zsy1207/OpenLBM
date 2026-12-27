"""Synthetic mechanics only: never manufacture a successful old-LBM reference."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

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
        driver.verify_native_build_review(
            {}, native_sha="", sources={}, build_log_sha="", expected_version="0.3.0"
        )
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
            review, native_sha="different", sources={}, build_log_sha="", expected_version="0.3.0"
        )
    review["native_sha256"] = "test-artifact"
    with pytest.raises(ValueError, match="actual build log pin differs"):
        driver.verify_native_build_review(
            review,
            native_sha="test-artifact",
            sources={},
            build_log_sha="different",
            expected_version="0.3.0",
        )
    review["build_log_sha256"] = "test-log"
    review["native_source_git_objects"] = {"cpp": "other-native-tree"}
    with pytest.raises(ValueError, match="native source objects differ"):
        driver.verify_native_build_review(
            review,
            native_sha="test-artifact",
            sources={"cpp": "actual-tree"},
            build_log_sha="test-log",
            expected_version="0.3.0",
        )
    review["native_source_git_objects"] = {"cpp": "actual-tree"}
    with pytest.raises(ValueError, match="built native version differs"):
        driver.verify_native_build_review(
            review,
            native_sha="test-artifact",
            sources={"cpp": "actual-tree"},
            build_log_sha="test-log",
            expected_version="0.3.0",
        )
    review["actual_native_version"] = "0.3.0"
    with pytest.raises(ValueError, match="review checks incomplete"):
        driver.verify_native_build_review(
            review,
            native_sha="test-artifact",
            sources={"cpp": "actual-tree"},
            build_log_sha="test-log",
            expected_version="0.3.0",
        )


def test_v1_native_review_explicitly_excluded(driver):
    # Schema-v1 cannot authorize this path even if other synthetic fields
    # resemble an otherwise matching review; the source pyproject was absent.
    with pytest.raises(ValueError, match="independent actual OpenLBM native build review required"):
        driver.verify_native_build_review(
            {
                "schema": "independent-openlbm-native-build-review-1",
                "status": "passed_actual_openlbm_native_build_review",
                "reviewer": "synthetic sentinel",
            },
            native_sha="",
            sources={},
            build_log_sha="",
            expected_version="0.3.0",
        )


@pytest.mark.parametrize(
    "text",
    [
        '[project]\nversion = "0.2.0"\nversion = "0.3.0"\n',
        '[project]\nversion = "0.2.0"\n[project]\nversion = "0.3.0"\n',
        '[project] # not a CMake literal section\nversion = "0.3.0"\n',
        "[project]\nversion = '0.3.0'\n",
        '[project]\nversion = "0.3.bad"\n',
        '[project]\n"version" = "0.3.0"\n',
        "[project]\nversion =\n",
        '[tool.example]\nversion = "0.3.0"\n',
    ],
)
def test_ambiguous_or_missing_source_project_version_rejected(driver, tmp_path, text):
    (tmp_path / "pyproject.toml").write_text(text)
    with pytest.raises(ValueError):
        driver.project_version(tmp_path)


def test_literal_source_project_version(driver, tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '# version = "unrelated"\n[project]\nname = "synthetic"\nversion = "0.3.0rc1" # exact suffix\n'
        '[tool.test]\nversion = "unrelated"\n'
    )
    assert driver.project_version(tmp_path) == "0.3.0rc1"


def test_version_bump_changes_native_source_review_identity(driver, tmp_path):
    # A small synthetic Git repository (not old-model data) demonstrates
    # version-only metadata changes invalidate the previous native review.
    (tmp_path / "cpp").mkdir()
    for name in ("cpp/sentinel.cpp", "CMakeLists.txt", "Makefile"):
        (tmp_path / name).write_text("synthetic build source sentinel\n")
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nversion = "0.2.0"\n')

    def git(*args):
        subprocess.run(
            [
                "git",
                "-C",
                str(tmp_path),
                "-c",
                "user.name=synthetic test",
                "-c",
                "user.email=synthetic@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=" + str(tmp_path / "no-hooks"),
                *args,
            ],
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "synthetic old native source version")
    before = driver.native_build_identity(tmp_path)
    assert driver.project_version(tmp_path) == "0.2.0"
    pyproject.write_text('[project]\nversion = "0.3.0"\n')
    git("add", "pyproject.toml")
    git("commit", "-qm", "synthetic version-only change")
    after = driver.native_build_identity(tmp_path)
    assert set(after) == {"cpp", "CMakeLists.txt", "Makefile", "pyproject.toml"}
    assert {k for k in after if after[k] != before[k]} == {"pyproject.toml"}
    assert driver.project_version(tmp_path) == "0.3.0"
    inconsistent = {
        "schema": driver.BUILD_REVIEW_SCHEMA,
        "status": "passed_actual_openlbm_native_build_review",
        "reviewer": "synthetic sentinel",
        "native_sha256": "test-artifact",
        "build_log_sha256": "test-log",
        "actual_native_version": "0.3.0",
        "native_source_git_objects": before,
    }
    with pytest.raises(ValueError, match="native source objects differ"):
        driver.verify_native_build_review(
            inconsistent,
            native_sha="test-artifact",
            sources=after,
            build_log_sha="test-log",
            expected_version="0.3.0",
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


def test_collected_daily_fields_own_north_first_storage(driver, monkeypatch):
    from openlbm.legacy_tintgr import LegacyTintgrDry

    original_days = LegacyTintgrDry.days
    days_seen = []

    def observed_days(self, **kwargs):
        for day in original_days(self, **kwargs):
            days_seen.append(day)
            yield day

    monkeypatch.setattr(LegacyTintgrDry, "days", observed_days)
    model, c, d = synthetic_setup(driver)
    with model, pytest.warns(UserWarning, match="sub-truncation power"):
        actual, _, _ = driver.integrate_history(model, c, d)
    assert len(days_seen) == c["days"] == 2
    for key in ("u", "v", "T", "ps_Pa"):
        result = actual[key]
        assert result.dtype == np.float64 and result.flags.c_contiguous
        assert result.flags.owndata and result.flags.writeable
        for i, day in enumerate(days_seen):
            raw = getattr(day, key)
            assert not np.shares_memory(result, raw)
            np.testing.assert_array_equal(
                result[i].view(np.uint64), raw[..., ::-1, :].view(np.uint64)
            )


def test_collect_rejects_inconsistent_number_of_days(driver):
    model, c, d = synthetic_setup(driver)
    with model, pytest.warns(UserWarning, match="sub-truncation power"):
        with pytest.raises(ValueError, match="historical day count differs"):
            driver.integrate_history(model, {**c, "days": c["days"] + 1}, d)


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


@pytest.mark.parametrize("selector", [None, "auto", "avx2-fma-legacy"])
def test_registered_default_simd_receipt(driver, monkeypatch, selector):
    if selector is None:
        monkeypatch.delenv("OPENLBM_SIMD", raising=False)
    else:
        monkeypatch.setenv("OPENLBM_SIMD", selector)
    recorded = driver.default_simd_request()
    expected_policy = "historical_legacy" if selector == "avx2-fma-legacy" else "default"
    core = SimpleNamespace(
        has_avx2_analysis_panels_enabled=True,
        avx2_analysis_panels_enabled=lambda: False,
        has_avx2_analysis_packed_enabled=True,
        avx2_analysis_packed_enabled=lambda: False,
    )
    model = SimpleNamespace(_core=core)
    assert driver.default_simd_receipt(model, recorded) == {
        "OPENLBM_SIMD": selector,
        "policy": expected_policy,
        "avx2_analysis_panels_enabled": False,
        "avx2_analysis_packed_enabled": False,
    }
    # Under default policy (unset/auto), active native panels are recorded;
    # under avx2-fma-legacy, active panels must be rejected.
    core.avx2_analysis_panels_enabled = lambda: True
    if selector == "avx2-fma-legacy":
        with pytest.raises(ValueError, match="native analysis panels active under avx2-fma-legacy"):
            driver.default_simd_receipt(model, recorded)
    else:
        assert driver.default_simd_receipt(model, recorded) == {
            "OPENLBM_SIMD": selector,
            "policy": "default",
            "avx2_analysis_panels_enabled": True,
            "avx2_analysis_packed_enabled": False,
        }
    core.avx2_analysis_panels_enabled = lambda: False
    core.avx2_analysis_packed_enabled = lambda: True
    with pytest.raises(ValueError, match="opt-in native packed analysis active"):
        driver.default_simd_receipt(model, recorded)
    core.avx2_analysis_packed_enabled = lambda: False
    # The general loader's legacy fallback False is not an observation.
    core.has_avx2_analysis_panels_enabled = False
    core.avx2_analysis_panels_enabled = lambda: False
    with pytest.raises(ValueError, match="actual native panel status query required"):
        driver.default_simd_receipt(model, recorded)
    if selector is None:
        monkeypatch.setenv("OPENLBM_SIMD", "auto")
    else:
        monkeypatch.delenv("OPENLBM_SIMD")
    with pytest.raises(ValueError, match="OPENLBM_SIMD changed"):
        driver.default_simd_receipt(model, recorded)


@pytest.mark.parametrize(
    "setting",
    ["", "AUTO", "AVX2-FMA-LEGACY", "sse2", "avx2-fma-panels", "avx2-fma-packed", "typo"],
)
def test_formal_run_rejects_nondefault_simd_before_import(driver, monkeypatch, setting):
    monkeypatch.setenv("OPENLBM_SIMD", setting)
    with pytest.raises(ValueError, match="unset, auto, or avx2-fma-legacy"):
        driver.default_simd_request()


def test_historical_dry_compare_real_script_and_simd_modes(tmp_path):
    """Real script CLI preflight + real native DryLBM execution across allowed SIMD modes."""
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "examples/legacy_comparison/historical_dry_compare.py"
    dummy = str(tmp_path / "nonexistent-manifest.json")
    cli_args = [
        sys.executable,
        "-B",
        str(script),
        "--manifest",
        dummy,
        "--archive-root",
        str(tmp_path),
        "--reference-ledger",
        dummy,
        "--old-review",
        dummy,
        "--old-review-sha",
        "0" * 64,
        "--old-accounting",
        dummy,
        "--accounting-sha",
        "0" * 64,
        "--native-build-review",
        dummy,
        "--native-build-review-sha",
        "0" * 64,
        "--native-build-log",
        dummy,
        "--native-build-log-sha",
        "0" * 64,
        "--execute",
    ]

    # 1. Verify the actual script CLI rejects disallowed OPENLBM_SIMD values at
    #    preflight and accepts unset, auto, and avx2-fma-legacy past SIMD preflight.
    for setting in ("sse2", "avx2-fma-panels", "avx2-fma-packed"):
        env = os.environ.copy()
        env["OPENLBM_SIMD"] = setting
        proc = subprocess.run(cli_args, env=env, capture_output=True, text=True, check=False)
        assert proc.returncode != 0
        assert "unset, auto, or avx2-fma-legacy" in proc.stderr

    for setting in (None, "auto", "avx2-fma-legacy"):
        env = os.environ.copy()
        if setting is None:
            env.pop("OPENLBM_SIMD", None)
        else:
            env["OPENLBM_SIMD"] = setting
        proc = subprocess.run(cli_args, env=env, capture_output=True, text=True, check=False)
        assert proc.returncode != 0
        assert "unset, auto, or avx2-fma-legacy" not in proc.stderr
        assert "FileNotFoundError" in proc.stderr

    # 2. Verify real native DryLBM + default_simd_request/receipt + integrate_history
    #    in fresh processes for unset, auto, and avx2-fma-legacy.
    worker_code = """
import json, sys, warnings
from pathlib import Path
import numpy as np

repo_root = Path(sys.argv[1])
sys.path.insert(0, str(repo_root / "examples/legacy_comparison"))
sys.path.insert(0, str(repo_root / "tests"))

import historical_dry_compare as driver

req = driver.default_simd_request()

import openlbm
from test_historical_dry_compare import synthetic_setup

model, c, d = synthetic_setup(driver)
with model:
    simd_before = driver.default_simd_receipt(model, req)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out, _forcing, stats = driver.integrate_history(model, c, d)
    simd_after = driver.default_simd_receipt(model, req)
    assert simd_before == simd_after

payload = {
    "simd": simd_before,
    "configuration_sha256": stats["configuration_sha256"],
    "u_hex": out["u"].tobytes().hex(),
    "ps_hex": out["ps_Pa"].tobytes().hex(),
    "u": out["u"].tolist(),
    "ps_Pa": out["ps_Pa"].tolist(),
}
print(json.dumps(payload))
"""

    def run_mode(setting):
        env = os.environ.copy()
        if setting is None:
            env.pop("OPENLBM_SIMD", None)
        else:
            env["OPENLBM_SIMD"] = setting
        proc = subprocess.run(
            [sys.executable, "-B", "-c", worker_code, str(repo_root)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)

    res_unset = run_mode(None)
    res_auto = run_mode("auto")
    res_legacy = run_mode("avx2-fma-legacy")

    assert res_unset["simd"]["OPENLBM_SIMD"] is None
    assert res_unset["simd"]["policy"] == "default"
    assert res_unset["simd"]["avx2_analysis_packed_enabled"] is False
    assert res_auto["simd"]["OPENLBM_SIMD"] == "auto"
    assert res_auto["simd"]["policy"] == "default"
    assert (
        res_auto["simd"]["avx2_analysis_panels_enabled"]
        is res_unset["simd"]["avx2_analysis_panels_enabled"]
    )
    assert res_auto["simd"]["avx2_analysis_packed_enabled"] is False
    assert res_auto["configuration_sha256"] == res_unset["configuration_sha256"]
    assert res_auto["u_hex"] == res_unset["u_hex"]
    assert res_auto["ps_hex"] == res_unset["ps_hex"]

    assert res_legacy["simd"] == {
        "OPENLBM_SIMD": "avx2-fma-legacy",
        "policy": "historical_legacy",
        "avx2_analysis_panels_enabled": False,
        "avx2_analysis_packed_enabled": False,
    }
    if res_unset["simd"]["avx2_analysis_panels_enabled"]:
        # On AVX2+FMA hosts, default (panels active) and historical legacy
        # (panels inactive) must keep distinct checkpoint fingerprints while
        # agreeing to floating-point rounding level.
        assert res_legacy["configuration_sha256"] != res_unset["configuration_sha256"]
    else:
        assert res_legacy["configuration_sha256"] == res_unset["configuration_sha256"]

    for field in ("u", "ps_Pa"):
        a = np.asarray(res_unset[field], dtype=np.float64)
        b = np.asarray(res_legacy[field], dtype=np.float64)
        rel_l2 = np.linalg.norm(a - b) / np.linalg.norm(a)
        assert rel_l2 < 1e-12, f"{field} default vs avx2-fma-legacy rel_l2={rel_l2:.3e}"


def test_actual_loaded_native_version_gate(driver):
    # Real current native artifact on a tiny synthetic mode, no old run.
    expected = driver.project_version(Path(__file__).resolve().parents[1])
    model, _c, _d = synthetic_setup(driver)
    with model:
        assert driver.require_native_version(model, expected) == expected
        with pytest.raises(ValueError, match="actual loaded native version differs"):
            driver.require_native_version(model, expected + "+different")
