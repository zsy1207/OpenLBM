"""Audit every stratum of an existing dry comparison CSV, without rerunning a model."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
from itertools import pairwise
from pathlib import Path

FIELDS = {"u": "m s-1", "v": "m s-1", "T": "K", "ps_Pa": "Pa"}
REGIONS = ("global", "east_asia_20_45N_105_145E")
AXES = ("field", "region", "time", "level", "vertical_weighting")
ABS = ("reference_rms", "reference_linf", "estimate_rms", "rmse", "absolute_linf")
REL = ("relative_l2", "normalized_linf", "anomaly_correlation")
SPREAD = ("reference_anomaly_rms", "estimate_anomaly_rms")
REQUIRED = {*AXES, *ABS, *REL, "units", "correlation_defined"}
LIMITS_V1 = {
    "units",
    "weak_reference_rms_at_most",
    "weak_reference_anomaly_rms_at_most",
    "rmse_at_most",
    "absolute_linf_at_most",
    "relative_l2_at_most",
    "normalized_linf_at_most",
    "correlation_at_least",
}
LIMITS_V2 = LIMITS_V1 | {"weak_reference_linf_at_most"}
DESIGNS = {"dry-strata-design-1": LIMITS_V1, "dry-strata-design-2": LIMITS_V2}

SCOPE = (
    "Numerical reporting for this CSV only; not independent old-run verification, "
    "scientific equivalence, or release approval."
)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, pin):
    data = path.read_bytes()
    need(
        bool(re.fullmatch(r"[0-9a-f]{64}", pin)) and hashlib.sha256(data).hexdigest() == pin,
        f"mismatched SHA-256: {path.name}",
    )
    return data


def unique(items):
    out = {}
    for key, value in items:
        need(key not in out, f"duplicate JSON member {key}")
        out[key] = value
    return out


def number(v):
    need(type(v) in (int, float) and math.isfinite(v), "expected a finite JSON number")
    return v


def design_check(d):
    keys = {"schema", "case", "days", "sigma", "rationale", "reference_ledger_sha256", "limits"}
    need(
        isinstance(d, dict)
        and set(d) == keys
        and isinstance(d["schema"], str)
        and d["schema"] in DESIGNS,
        "invalid design schema",
    )
    case, days, levels = d["case"], d["days"], d["sigma"]
    need(
        case in ("T21", "T42", "synthetic") and type(days) is int and days > 0, "unknown case/days"
    )
    need(
        isinstance(levels, list)
        and levels
        and all(0 < number(v) < 1 for v in levels)
        and all(a > b for a, b in pairwise(levels)),
        "invalid ordered sigma",
    )
    if case != "synthetic":
        need(
            days == {"T21": 30, "T42": 12}[case] and len(levels) == 20,
            "wrong historical case shape",
        )
        need(
            isinstance(d["reference_ledger_sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", d["reference_ledger_sha256"]),
            "missing reference ledger pin",
        )
    else:
        need(
            d["reference_ledger_sha256"] is None,
            "synthetic design cannot assert a reference ledger",
        )
    need(isinstance(d["rationale"], str) and d["rationale"].strip(), "missing design rationale")
    if d["limits"] is None:
        return
    need(
        isinstance(d["limits"], dict) and set(d["limits"]) == set(FIELDS),
        "incomplete per-field limits",
    )
    allowed = DESIGNS[d["schema"]]
    for key, units in FIELDS.items():
        p = d["limits"][key]
        need(
            isinstance(p, dict) and set(p) == allowed and p["units"] == units,
            "incomplete limits or wrong SI units",
        )
        for name in allowed - {"units"}:
            n = number(p[name])
            need((-1 <= n <= 1) if name == "correlation_at_least" else n >= 0, f"invalid {name}")


def expected(d):
    for field in FIELDS:
        for region in REGIONS:
            for time in [*(str(i) for i in range(1, d["days"] + 1)), "all_days"]:
                suffix = "_time" if time == "all_days" else ""
                if field == "ps_Pa":
                    yield field, region, time, "surface", "area" + suffix
                else:
                    for level in d["sigma"]:
                        yield field, region, time, level, "area" + suffix
                    for style in ("sigma_thickness", "equal_layer"):
                        yield field, region, time, "all", style + suffix


def parse_row(raw):
    field, region, time, level, weight = (raw[k] for k in AXES)
    need(field in FIELDS and raw["units"] == FIELDS[field], "unknown field or wrong SI units")
    if level not in ("surface", "all"):
        level = float(level)
        need(math.isfinite(level), "nonfinite sigma")
    m = {k: float(raw[k]) for k in ABS}
    need(all(math.isfinite(x) and x >= 0 for x in m.values()), "invalid absolute error/scale")
    # A weighted RMS cannot exceed its pointwise maximum; tolerate a few
    # relative ULPs from weight normalization, never a spurious exact zero.
    # Nonzero peaks with unrepresentable zero RMS cannot certify a weak field.
    roundoff = 16 * sys.float_info.epsilon
    for rms, peak in (("reference_rms", "reference_linf"), ("rmse", "absolute_linf")):
        a, b = m[rms], m[peak]
        need(
            (a == 0) == (b == 0) and (a <= b or math.isclose(a, b, rel_tol=roundoff)),
            f"inconsistent {rms} and {peak}",
        )
    # Norm triangle and reverse triangle also hold for the same positive weights.
    # Scale before addition to avoid overflow for large representable inputs.
    es = [m["reference_rms"], m["estimate_rms"], m["rmse"]]
    largest = max(es)
    if largest:
        a, b, c = sorted(x / largest for x in es)
        need(
            a + b >= c or math.isclose(a + b, c, rel_tol=roundoff),
            "inconsistent reference, estimate and error RMS",
        )
    for k in REL:
        x = None if raw[k] == "" else float(raw[k])
        m[k] = x
        need(
            x is None
            or (math.isfinite(x) and ((-1 <= x <= 1) if k == "anomaly_correlation" else x >= 0)),
            f"invalid {k}",
        )
    for name, err, ref in (
        ("relative_l2", "rmse", "reference_rms"),
        ("normalized_linf", "absolute_linf", "reference_linf"),
    ):
        x = m[name]
        s = m[ref]
        need(
            (s == 0 and x is None)
            or (s > 0 and x is not None and math.isclose(x, m[err] / s, rel_tol=1e-12, abs_tol=0)),
            f"inconsistent {name} / reference scale",
        )
    need(
        raw["correlation_defined"] == str(m["anomaly_correlation"] is not None),
        "inconsistent correlation_defined",
    )
    if not m["reference_rms"] or not m["estimate_rms"]:
        need(m["anomaly_correlation"] is None, "zero field cannot have a defined correlation")
    sr, se = (None if raw.get(k) in ("", None) else float(raw[k]) for k in SPREAD)
    for name, spread, rms in zip(
        SPREAD, (sr, se), (m["reference_rms"], m["estimate_rms"]), strict=True
    ):
        need(
            spread is None
            or (
                math.isfinite(spread)
                and spread >= 0
                and (spread <= rms or math.isclose(spread, rms, rel_tol=roundoff))
            ),
            f"invalid {name}",
        )
        m[name] = spread
    corr = m["anomaly_correlation"]
    if m["absolute_linf"] == 0:
        need(
            m["reference_rms"] == m["estimate_rms"]
            and (corr is None or math.isclose(corr, 1, rel_tol=1e-12)),
            "identical fields have inconsistent scales or correlation",
        )
    if sr == 0 or se == 0:
        need(corr is None, "constant field cannot have a defined correlation")
    if sr is not None and se is not None:
        need((corr is not None) == (sr > 0 and se > 0), "correlation and centered scales disagree")
        if m["absolute_linf"] == 0:
            need(
                sr == se,
                "identical fields have inconsistent centered metrics",
            )
    elif any(k in raw for k in SPREAD):
        need(corr is None, "unavailable centered scale with a defined correlation")
    return (field, region, time, level, weight), m


def weak_peak(m, p, weak_rms):
    """V1 retains its recorded RMS coupling. V2 preregisters an independent peak."""
    if "weak_reference_linf_at_most" not in p:
        return weak_rms
    return m["reference_linf"] <= p["weak_reference_linf_at_most"]


def verdict(m, p):
    failed = []
    for k in ("rmse", "absolute_linf"):
        if m[k] > p[k + "_at_most"]:
            failed.append(k)
    weak = m["reference_rms"] <= p["weak_reference_rms_at_most"]
    if not weak and (m["relative_l2"] is None or m["relative_l2"] > p["relative_l2_at_most"]):
        failed.append("relative_l2")
    if not weak_peak(m, p, weak) and (
        m["normalized_linf"] is None or m["normalized_linf"] > p["normalized_linf_at_most"]
    ):
        failed.append("normalized_linf")
    sr, se = (m[k] for k in SPREAD)
    if m["absolute_linf"] == 0:
        classification = "exactly_identical"
    elif sr is not None and sr > 0 and se == 0:
        classification = "estimate_collapsed"
        failed.append("estimate_anomaly_collapsed")
    elif sr is None or se is None:
        classification = "scale_unavailable"
    elif sr <= p["weak_reference_anomaly_rms_at_most"]:
        classification = "weak_reference_variation"
    else:
        classification = "correlation_required"
        if m["anomaly_correlation"] is None or m["anomaly_correlation"] < p["correlation_at_least"]:
            failed.append("anomaly_correlation")
    return weak, classification, failed


def audit(csv_bytes, d):
    design_check(d)
    reader = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"), newline=""), strict=True)
    names = reader.fieldnames or []
    need(
        len(names) == len(set(names)) and REQUIRED.issubset(names),
        "missing or duplicate CSV columns",
    )
    need(
        all(k in names for k in SPREAD) or not any(k in names for k in SPREAD),
        "partial centered-scale columns",
    )
    pending = set(expected(d))
    size = len(pending)
    by = {}
    failures = []
    unavailable = []
    reasons = {}
    counts = dict(weak=0, strong=0)
    peak_counts = dict(weak=0, strong=0)
    v2 = d["schema"] == "dry-strata-design-2"
    screened = {}
    for raw in reader:
        need(None not in raw and all(v is not None for v in raw.values()), "invalid CSV row width")
        key, m = parse_row(raw)
        need(key in pending, f"duplicate or unexpected stratum: {key}")
        pending.remove(key)
        field, region, time, level, weight = key
        tier = "surface" if field == "ps_Pa" else "all"
        if (
            region == "global"
            and time == "all_days"
            and level == tier
            and weight == ("area_time" if field == "ps_Pa" else "sigma_thickness_time")
        ):
            screened[field] = dict(**m, units=FIELDS[field])
        g = by.setdefault((field, region), dict(count=0, worst={}, undefined={k: 0 for k in REL}))
        g["count"] += 1
        coord = dict(time=time, level=level, vertical_weighting=weight)
        for name in ("rmse", "absolute_linf", *REL):
            v = m[name]
            old = g["worst"].get(name)
            if v is None:
                g["undefined"][name] += 1
                continue
            # Stable ties independent of input order.
            rank = (v if name == "anomaly_correlation" else -v, time, str(level), weight)
            if old is None or rank < old[0]:
                g["worst"][name] = (rank, dict(**coord, **m))
        if d["limits"] is not None:
            policy = d["limits"][field]
            weak, reason, why = verdict(m, policy)
            peak_weak = weak_peak(m, policy, weak)
            peak_counts["weak" if peak_weak else "strong"] += 1
            counts["weak" if weak else "strong"] += 1
            reasons[reason] = reasons.get(reason, 0) + 1
            if reason == "scale_unavailable":
                unavailable.append(
                    dict(field=field, region=region, **coord, units=FIELDS[field], **m)
                )
            if why:
                failures.append(
                    dict(
                        field=field,
                        region=region,
                        **coord,
                        units=FIELDS[field],
                        weak=weak,
                        **({"weak_reference_linf": peak_weak} if v2 else {}),
                        correlation_rule=reason,
                        failed=why,
                        **m,
                    )
                )
    need(not pending, f"missing {len(pending)} expected strata")
    groups = [
        dict(
            field=f,
            region=r,
            units=FIELDS[f],
            count=g["count"],
            undefined=g["undefined"],
            worst={
                k: (g["worst"][k][1] if k in g["worst"] else None)
                for k in ("rmse", "absolute_linf", *REL)
            },
        )
        for (f, r), g in sorted(by.items())
    ]
    failures.sort(key=lambda row: tuple(str(row[k]) for k in AXES))
    unavailable.sort(key=lambda row: tuple(str(row[k]) for k in AXES))
    status = (
        "diagnostic_only"
        if d["limits"] is None
        else (
            "limits_not_met"
            if failures
            else ("needs_centered_scale_review" if unavailable else "limits_met")
        )
    )
    report = dict(
        schema="dry-strata-report-2" if v2 else "dry-strata-report-1",
        case=d["case"],
        scope=SCOPE,
        status=status,
        expected_strata=size,
        observed_strata=size,
        global_screen_rows=screened,
        global_screen_passed=all(
            m["relative_l2"] is not None
            and m["relative_l2"] < 1e-3
            and m["anomaly_correlation"] is not None
            and m["anomaly_correlation"] >= 0.999999
            for m in screened.values()
        ),
        by_field_and_region=groups,
        classified_counts=counts if d["limits"] is not None else None,
        failed_strata=failures,
        correlation_rule_counts=reasons if d["limits"] is not None else None,
        needs_centered_scale_review=unavailable,
    )
    if v2:
        report.update(
            design_schema=d["schema"],
            relative_l2_weakness_policy="reference_rms",
            normalized_linf_weakness_policy="reference_linf",
            peak_classified_counts=peak_counts if d["limits"] is not None else None,
        )
    return report


def bind(d, run, csv_sha):
    need(
        d["case"] != "synthetic"
        and isinstance(run, dict)
        and run.get("case") == d["case"]
        and run.get("method") == "historical_dry_ke"
        and run.get("status")
        in (
            "actual_historical_dry_comparison_metric_pass",
            "actual_historical_dry_comparison_metric_fail",
        ),
        "require completed matching historical run receipt (including failed screening)",
    )
    need(
        run.get("reference_ledger_sha256") == d["reference_ledger_sha256"]
        and run.get("output_sha256", {}).get("primary_metrics.csv") == csv_sha,
        "run/design ledger or CSV hash differs",
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("design", "metrics", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--design-sha256", required=True)
    p.add_argument("--metrics-sha256", required=True)
    p.add_argument("--run", type=Path)
    p.add_argument("--run-sha256")
    a = p.parse_args(argv)
    d = json.loads(checked(a.design, a.design_sha256), object_pairs_hook=unique)
    design_check(d)
    if d["case"] != "synthetic":
        need(
            a.run is not None and a.run_sha256 is not None,
            "real cases require a pinned run receipt",
        )
        run = json.loads(checked(a.run, a.run_sha256), object_pairs_hook=unique)
        bind(d, run, a.metrics_sha256)
    else:
        need(a.run is None and a.run_sha256 is None, "synthetic input cannot claim a real receipt")
    result = audit(checked(a.metrics, a.metrics_sha256), d)
    if d["case"] != "synthetic":
        need(
            run["status"]
            == "actual_historical_dry_comparison_metric_"
            + ("pass" if result["global_screen_passed"] else "fail"),
            "run screening status inconsistent with CSV",
        )
        need(
            type(run.get("metric_row_count")) is int
            and run["metric_row_count"] == result["observed_strata"],
            "run row count inconsistent with CSV",
        )
    result.update(
        design_sha256=a.design_sha256, metrics_sha256=a.metrics_sha256, run_sha256=a.run_sha256
    )
    body = json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n"
    with open(
        a.output, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600)
    ) as out:
        out.write(body)
    return {"limits_not_met": 2, "needs_centered_scale_review": 3}.get(result["status"], 0)


if __name__ == "__main__":
    raise SystemExit(main())
