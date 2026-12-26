"""Artificial fields only: no historical model or output is used."""

import csv
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

BASE = Path(__file__).resolve().parents[1] / "examples" / "legacy_comparison"


def load(name):
    spec = importlib.util.spec_from_file_location(name, BASE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REVIEW = load("stratified_dry_review")
METRICS = load("primary_metrics")


def design(*, limits=True):
    return dict(
        schema="dry-strata-design-1",
        case="synthetic",
        days=2,
        sigma=[0.75, 0.25],
        rationale="Synthetic regression thresholds only, not research acceptance thresholds.",
        reference_ledger_sha256=None,
        limits={
            k: dict(
                units=v,
                weak_reference_rms_at_most=0.01,
                weak_reference_anomaly_rms_at_most=0.01,
                rmse_at_most=0.001,
                absolute_linf_at_most=0.02,
                relative_l2_at_most=0.01,
                normalized_linf_at_most=0.01,
                correlation_at_least=0.99,
            )
            for k, v in REVIEW.FIELDS.items()
        }
        if limits
        else None,
    )


def table(rows):
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=METRICS.CSV_FIELDS)
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue().encode()


@pytest.fixture
def rows():
    nd, k, ny, nx = 2, 2, 16, 32
    mu, w = np.polynomial.legendre.leggauss(ny)
    lat = np.rad2deg(np.arcsin(mu))[::-1]
    lon = np.arange(nx) * 360.0 / nx
    sc = np.array([35, 36])
    old = dict(
        lat_north_to_south=lat,
        lon=lon,
        gaussian_weights=w[::-1],
        sigma=np.array([0.75, 0.25]),
        sigma_half=np.array([1.0, 0.5, 0.0]),
        time_midpoint_seconds=(np.arange(nd) + 0.5) * 86400,
        day_sample_count=sc,
        day_duration_seconds=sc * 2400,
    )
    rng = np.random.default_rng(773)
    for field in METRICS.PRIMARY:
        old[field] = rng.normal(size=(nd, ny, nx) if field == "ps_Pa" else (nd, k, ny, nx))
    east = np.ix_(
        np.flatnonzero((lat >= 20) & (lat <= 45)), np.flatnonzero((lon >= 105) & (lon <= 145))
    )
    old["T"][0, 1][east] *= 0.003
    new = {name: v.copy() for name, v in old.items()}
    new["T"][0, 1][east] *= -1
    return METRICS.metrics_rows(old, new)


def test_sign_reversal_and_full_strata(rows):
    d = design()
    data = table(rows)
    a = REVIEW.audit(data, d)
    assert (
        a["global_screen_passed"] and a["status"] == "limits_not_met" and a["expected_strata"] == 78
    )
    row = next(
        r
        for r in a["failed_strata"]
        if r["field"] == "T" and r["time"] == "1" and r["level"] == 0.25 and r["region"] != "global"
    )
    assert row["weak"] and row["failed"] == ["rmse"] and row["rmse"] == pytest.approx(0.0054810608)
    assert row["relative_l2"] == pytest.approx(2) and row["anomaly_correlation"] == pytest.approx(
        -1
    )
    assert row["reference_rms"] > 0 and row["normalized_linf"] == pytest.approx(2)
    g = next(i for i in a["by_field_and_region"] if i["field"] == "T" and i["region"] != "global")
    assert g["worst"]["anomaly_correlation"]["level"] == 0.25
    assert a == REVIEW.audit(table(list(reversed(rows))), d)
    assert REVIEW.audit(data, design(limits=False))["status"] == "diagnostic_only"
    for field in d["limits"].values():
        field["weak_reference_rms_at_most"] = 0.0
        field["weak_reference_anomaly_rms_at_most"] = 0.0
    fail = REVIEW.audit(data, d)
    assert any(
        "anomaly_correlation" in r["failed"] and not r["weak"] for r in fail["failed_strata"]
    )
    assert fail["classified_counts"]["weak"] == 0


@pytest.mark.parametrize(
    "error",
    [
        "missing",
        "duplicate",
        "level",
        "region",
        "unit",
        "inf",
        "bad_ratio",
        "undefined",
        "no_corr",
        "duplicate_header",
        "false_zero",
    ],
)
def test_fail_closed(rows, error):
    rows = [r.copy() for r in rows]
    if error == "missing":
        rows.pop()
    if error == "duplicate":
        rows.append(rows[0])
    if error == "level":
        rows[0]["level"] = ".251"
    if error == "region":
        rows[0]["region"] = "unknown"
    if error == "unit":
        rows[0]["units"] = "hPa"
    if error == "inf":
        rows[0]["absolute_linf"] = float("inf")
    if error == "bad_ratio":
        rows[0]["relative_l2"] = 2.0
    if error == "undefined":
        rows[0]["correlation_defined"] = False
    if error == "no_corr":
        rows[0]["anomaly_correlation"] = None
    if error == "false_zero":
        rows[0]["reference_rms"] = 0.0
    data = table(rows)
    if error == "duplicate_header":
        data = data.replace(b"estimate_rms,", b"reference_rms,", 1)
    with pytest.raises(ValueError):
        REVIEW.audit(data, design())


def test_zero_weak_and_identical_nonzero_constant(rows):
    for r in rows:
        vals = np.zeros(4) if r["field"] == "ps_Pa" else np.ones(4)
        metric = METRICS.primary_metrics(vals, vals.copy(), np.ones(4))
        metric.pop("shape")
        r.update(metric)
    report = REVIEW.audit(table(rows), design())
    ps = next(r for r in report["by_field_and_region"] if r["field"] == "ps_Pa")
    assert not report["global_screen_passed"] and ps["undefined"]["normalized_linf"] == ps["count"]
    assert ps["worst"]["normalized_linf"] is None
    assert report["status"] == "limits_met" and not report["failed_strata"]
    assert report["correlation_rule_counts"] == {"exactly_identical": 78}


def test_centered_variation_floor_does_not_hide_collapse(rows):
    ref = 1.0 + np.array([-1, 1, -1, 1]) * 1e-9
    inverse = 2.0 - ref

    def update(estimate):
        m = METRICS.primary_metrics(ref, estimate, np.ones(4))
        m.pop("shape")
        for r in rows:
            r.update(m)

    update(inverse)
    a = REVIEW.audit(table(rows), design())
    assert a["status"] == "limits_met" and a["correlation_rule_counts"] == {
        "weak_reference_variation": 78
    }
    assert rows[0]["reference_anomaly_rms"] == pytest.approx(1e-9, abs=2e-16)
    assert rows[0]["anomaly_correlation"] == pytest.approx(-1.0)
    d = design()
    for p in d["limits"].values():
        p["weak_reference_anomaly_rms_at_most"] = 0.0
    assert all(
        r["failed"] == ["anomaly_correlation"]
        for r in REVIEW.audit(table(rows), d)["failed_strata"]
    )
    update(np.ones(4))
    a = REVIEW.audit(table(rows), design())
    assert len(a["failed_strata"]) == 78 and all(
        r["failed"] == ["estimate_anomaly_collapsed"] for r in a["failed_strata"]
    )
    # Collapse also fails for a clearly strong centered reference.
    ref = np.array([-2.0, 2.0, -2.0, 2.0])
    update(np.zeros(4))
    assert all(
        "estimate_anomaly_collapsed" in r["failed"]
        for r in REVIEW.audit(table(rows), design())["failed_strata"]
    )


def test_legacy_csv_never_promoted_from_raw_rms(rows):
    # Strip optional columns and keep cross-case labels unchanged.
    fields = tuple(k for k in METRICS.CSV_FIELDS if k not in REVIEW.SPREAD)

    def older():
        s = io.StringIO()
        w = csv.DictWriter(s, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
        return s.getvalue().encode()

    d = design()
    for p in d["limits"].values():
        p.update(
            rmse_at_most=1.0,
            absolute_linf_at_most=1.0,
            relative_l2_at_most=100.0,
            normalized_linf_at_most=100.0,
            correlation_at_least=-1.0,
        )
    assert REVIEW.audit(older(), design(limits=False))["status"] == "diagnostic_only"
    a = REVIEW.audit(older(), d)
    assert a["status"] == "needs_centered_scale_review" and a["needs_centered_scale_review"]
    assert all(
        r["absolute_linf"] > 0 and r["reference_anomaly_rms"] is None
        for r in a["needs_centered_scale_review"]
    )


def test_private_cli_and_pins(tmp_path, rows):
    data = table(rows)
    d = design()
    dp, cp, out = [tmp_path / x for x in ("design.json", "metrics.csv", "review.json")]

    def call(check=True):
        return subprocess.run(
            [
                sys.executable,
                "-B",
                str(BASE / "stratified_dry_review.py"),
                "--design",
                str(dp),
                "--design-sha256",
                hashlib.sha256(dp.read_bytes()).hexdigest(),
                "--metrics",
                str(cp),
                "--metrics-sha256",
                hashlib.sha256(data).hexdigest(),
                "--output",
                str(out),
            ],
            check=check,
            capture_output=True,
            text=True,
        )

    dp.write_text(json.dumps(d))
    cp.write_bytes(data)
    assert call(False).returncode == 2 and json.loads(out.read_text())["status"] == "limits_not_met"
    assert call(False).returncode not in (0, 2)
    out.unlink()
    dp.write_text(json.dumps(design(limits=False)))
    assert call().returncode == 0
    out.unlink()
    cp.write_bytes(data + b"\n")
    assert call(False).returncode != 0 and not out.exists()
    cp.write_bytes(data)
    dp.write_text(dp.read_text().replace('"days": 2', '"days": 2, "days": 2'))
    assert "duplicate JSON" in call(False).stderr and not out.exists()
    real = {
        **design(),
        "case": "T42",
        "days": 12,
        "sigma": np.linspace(0.98, 0.02, 20).tolist(),
        "reference_ledger_sha256": "a" * 64,
    }
    REVIEW.design_check(real)
    dp.write_text(json.dumps(real))
    assert "pinned run" in call(False).stderr and not out.exists()
    with pytest.raises(ValueError, match="run receipt"):
        REVIEW.bind(real, {"case": "T21"}, "x")
    with pytest.raises(ValueError, match="CSV hash"):
        REVIEW.bind(
            real,
            dict(
                case="T42",
                method="historical_dry_ke",
                status="actual_historical_dry_comparison_metric_fail",
                reference_ledger_sha256="a" * 64,
                output_sha256={},
            ),
            "x",
        )


@pytest.mark.parametrize("case,days,count", [("T21", 30, 4154), ("T42", 12, 1742)])
def test_independent_real_design_expected_grid(case, days, count):
    # Dimensions only: no historical run, numerical rows, or receipt.
    d = design(limits=False)
    d.update(
        case=case,
        days=days,
        sigma=np.linspace(0.98, 0.02, 20).tolist(),
        reference_ledger_sha256="a" * 64,
    )
    REVIEW.design_check(d)
    assert len(set(REVIEW.expected(d))) == count


@pytest.mark.parametrize(
    "edit",
    [
        "short_sigma",
        "extra_day",
        "unordered",
        "missing_field",
        "units",
        "negative",
        "boolean_limit",
        "bound",
        "bad_schema",
    ],
)
def test_bad_design(edit):
    d = design()
    if edit == "short_sigma":
        d["case"] = "T21"
        d["days"] = 30
    if edit == "extra_day":
        d["case"] = "T42"
        d["days"] = 30
    if edit == "unordered":
        d["sigma"] = [0.25, 0.75]
    if edit == "missing_field":
        del d["limits"]["T"]
    if edit == "units":
        d["limits"]["ps_Pa"]["units"] = "hPa"
    if edit == "negative":
        d["limits"]["T"]["rmse_at_most"] = -0.1
    if edit == "boolean_limit":
        d["limits"]["T"]["rmse_at_most"] = True
    if edit == "bound":
        d["limits"]["T"]["correlation_at_least"] = 1.01
    if edit == "bad_schema":
        d["typo"] = 1
    with pytest.raises(ValueError):
        REVIEW.design_check(d)


@pytest.mark.parametrize(
    "issue",
    [
        "error_peak_zero",
        "reference_peak_zero",
        "zero_ref_corr",
        "zero_est_corr",
        "rms_triangle",
        "positive_peak_zero_rms",
        "rms_above_peak",
    ],
)
def test_metric_bounds_not_merely_finite(rows, issue):
    raw = rows[0]
    r = raw.copy()
    if issue == "error_peak_zero":
        r.update(
            rmse=5e-4, relative_l2=5e-4 / r["reference_rms"], absolute_linf=0.0, normalized_linf=0.0
        )
    elif issue == "reference_peak_zero":
        r.update(reference_linf=0.0, normalized_linf=None)
    elif issue == "zero_ref_corr":
        r.update(
            reference_rms=0.0,
            reference_linf=0.0,
            relative_l2=None,
            normalized_linf=None,
            estimate_rms=0.0,
            rmse=0.0,
            absolute_linf=0.0,
            anomaly_correlation=1.0,
            correlation_defined=True,
        )
    elif issue == "zero_est_corr":
        r.update(
            estimate_rms=0.0,
            rmse=r["reference_rms"],
            absolute_linf=r["reference_linf"],
            relative_l2=1.0,
            normalized_linf=1.0,
            anomaly_correlation=1.0,
            correlation_defined=True,
        )
    elif issue == "rms_triangle":
        r.update(estimate_rms=10 * r["reference_rms"])
    elif issue == "positive_peak_zero_rms":
        r.update(
            rmse=0.0,
            absolute_linf=0.01,
            relative_l2=0.0,
            normalized_linf=0.01 / r["reference_linf"],
        )
    else:
        r.update(
            reference_rms=2 * r["reference_linf"], relative_l2=r["rmse"] / (2 * r["reference_linf"])
        )
    with pytest.raises(ValueError):
        REVIEW.audit(table([r, *rows[1:]]), design())


def test_preexisting_csv_cli_needs_review(tmp_path, rows):
    # Each old/new field differs very slightly; receipt-free synthetic CLI only.
    vals = np.array([1.0, 2.0, 3.0, 4.0])
    replacement = METRICS.primary_metrics(vals, vals + 1e-8, np.ones(4))
    for row in rows:
        row.update({k: v for k, v in replacement.items() if k != "shape"})
    streams = io.StringIO()
    names = [k for k in METRICS.CSV_FIELDS if k not in REVIEW.SPREAD]
    w = csv.DictWriter(streams, fieldnames=names, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    data = streams.getvalue().encode()
    d = json.dumps(design()).encode()
    p, q, o = (tmp_path / k for k in ("policy.json", "rows.csv", "out.json"))
    p.write_bytes(d)
    q.write_bytes(data)
    rc = REVIEW.main(
        [
            "--design",
            str(p),
            "--design-sha256",
            hashlib.sha256(d).hexdigest(),
            "--metrics",
            str(q),
            "--metrics-sha256",
            hashlib.sha256(data).hexdigest(),
            "--output",
            str(o),
        ]
    )
    assert rc == 3 and len(json.loads(o.read_text())["needs_centered_scale_review"]) == 78


def test_exact_error_cannot_have_legacy_negative_correlation(rows):
    vals = np.ones(4)
    m = METRICS.primary_metrics(vals, vals, np.ones(4))
    m.pop("shape")
    rows[0].update(m)
    rows[0].update(
        anomaly_correlation=-1.0,
        correlation_defined=True,
        reference_anomaly_rms=None,
        estimate_anomaly_rms=None,
    )
    with pytest.raises(ValueError, match="identical fields"):
        REVIEW.audit(table(rows), design())
