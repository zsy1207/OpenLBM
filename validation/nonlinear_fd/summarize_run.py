#!/usr/bin/env python3
"""Extract a compact path-free digest of a completed FD run, without loading native code.

The raw run.json and per-case arrays remain the evidence, and must be archived
separately. This summary does not perform a new numerical acceptance test.
"""

from __future__ import annotations  # noqa: I001

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import sys

FIELDS = ("vor", "div", "temp", "pi")
UNITS = dict(vor="s^-2", div="s^-2", temp="K s^-1", pi="s^-1")
SIZES = dict(smoke=(5, 10), core=(84, 6), quadrature=(8, 6))
BASE_DIRECTIONS = {"vor", "div", "temp", "pi", "mixed", "pi_mean"}
SMOKE_CONTROLS = {"vor_m1_im", "div_m0_n1", "temp_mean", "pi_m1_re"}
HASH_FIELDS = (
    "git_commit",
    "git_tree",
    "native_sha256",
    "oracle_sha256",
    "adapter_sha256",
    "runner_sha256",
    "build_record_sha256",
)


def need(condition, label):
    if not condition:
        raise ValueError(label)


def read_json(path):
    def unique(pairs):
        d = {}
        for k, v in pairs:
            need(k not in d, "duplicate JSON key")
            d[k] = v
        return d

    def invalid(_):
        raise ValueError("nonfinite JSON token")

    return json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=unique, parse_constant=invalid
    )


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hash_string(value, n=64):
    need(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{" + str(n) + "}", value),
        "invalid SHA field",
    )
    return value


def number(value, *, nonnegative=False):
    need(type(value) in (float, int) and math.isfinite(value), "nonfinite or nonnumeric metric")
    if nonnegative:
        need(value >= 0, "negative magnitude")
    return value


def boolean(value):
    need(type(value) is bool, "invalid boolean record")
    return value


def update_max(dst, key, value):
    if value is not None:
        value = number(value, nonnegative=True)
        dst[key] = value if dst[key] is None else max(dst[key], value)


def summarize(raw, *, verify_arrays=False):
    raw = raw.resolve(strict=True)
    d = read_json(raw)
    status = d["status"]
    need(
        status in ("pass", "failed_acceptance"),
        "not a completed numerical run; retain original failed/partial checkpoint",
    )
    m = d["provenance"]["manifest"]
    suite = m["suite"]
    need(suite in SIZES, "unknown suite")
    ncases, ndirections = SIZES[suite]
    directions_expected = BASE_DIRECTIONS | SMOKE_CONTROLS if suite == "smoke" else BASE_DIRECTIONS
    need(len(d["cases"]) == ncases, "unexpected number of cases")
    hash_data = {
        k: hash_string(m[k], 40 if k in ("git_commit", "git_tree") else 64) for k in HASH_FIELDS
    }
    policy = d["policy"]
    need(policy == m["policy"], "policy provenance inconsistent")
    eps = [number(x, nonnegative=True) for x in policy["epsilon"]]
    need(len(eps) >= 2 and all(a > b > 0 for a, b in zip(eps, eps[1:])), "invalid epsilon grid")  # noqa: B905, RUF007
    need(set(policy["absolute_floors"]) == set(FIELDS), "unknown fields")
    # Copy only named hashes, numeric/Boolean policy parameters and metrics,
    # never host paths, free-text failure messages, environment or manifests.
    out = dict(
        schema_version=1,
        status=status,
        suite=suite,
        raw_run_json_sha256=digest(raw),
        manifest_sha256=hash_string(d["manifest_sha256"]),
        provenance_hashes=hash_data,
        original_physical_policy=dict(
            epsilon=eps,
            relative_tolerance=number(policy["relative_tolerance"], nonnegative=True),
            absolute_floors={
                f: number(policy["absolute_floors"][f], nonnegative=True) for f in FIELDS
            },
            minimum_adjacent_passes=number(policy["minimum_adjacent_passes"], nonnegative=True),
        ),
        directions_total=ncases * ndirections,
        directions_passed=0,
        directions_with_common_physical_pair=0,
        failures=[],
        cases=[],
        arrays_sha256_verified=verify_arrays,
        selected_pair_counts=[],
        max_selected_pair_errors={
            f: dict(
                SI_unit=UNITS[f],
                rms_absolute=None,
                linf_absolute=None,
                rms_active_relative=None,
                linf_active_relative=None,
                combined_budget_fraction=None,
            )
            for f in FIELDS
        },
        resolved_order_triplets=0,
        resolved_order_min=None,
        resolved_order_max=None,
        max_resolved_analytic_relative_error=dict(rms=None, linf=None),
        max_projected_mass_tangent_difference_Pa_per_s=None,
        max_quadrature_relative_difference=dict(native=None, oracle_at_fixed_eps=None),
    )
    pairs = collections.Counter()
    seen = set()
    for c in d["cases"]:
        cid = c["case_id"]
        need(
            isinstance(cid, str) and re.fullmatch(r"[A-Za-z0-9_]+", cid) and cid not in seen,
            "invalid/duplicate case id",
        )
        seen.add(cid)
        need(c["status"] in ("pass", "fail"), "incomplete case")
        need(
            len(c["directions"]) == ndirections
            and {t["direction"] for t in c["directions"]} == directions_expected,
            "missing/duplicate directions",
        )
        array = c["arrays"]
        need(array["file"] == cid + ".npz", "unexpected case array filename")
        array_sha = hash_string(array["sha256"])
        if verify_arrays:
            p = raw.parent / array["file"]
            need(
                p.is_file() and p.resolve().parent == raw.parent, "missing or out-of-run case array"
            )
            need(digest(p) == array_sha, "case array SHA mismatch")
        case_count = 0
        for t in c["directions"]:
            passed = boolean(t["passed"])
            case_count += passed
            out["directions_passed"] += passed
            if not passed:
                out["failures"].append(dict(case_id=cid, direction=t["direction"]))
            rows = t["epsilon_results"]
            need([e["epsilon"] for e in rows] == eps, "missing/mismatched epsilon record")
            pair = t["common_adjacent_pass_pair"]
            if pair is not None:
                need(
                    isinstance(pair, list) and len(pair) == 2 and pair[0] in eps,
                    "invalid adjacent pair",
                )
                i = eps.index(pair[0])
                need(
                    pair == eps[i : i + 2] and all(boolean(r["all_pass"]) for r in rows[i : i + 2]),
                    "recorded pair does not pass",
                )
                out["directions_with_common_physical_pair"] += 1
                pairs[tuple(pair)] += 1
                for r in rows[i : i + 2]:
                    for f in FIELDS:
                        v, dest = r["fields"][f], out["max_selected_pair_errors"][f]
                        need(
                            v["SI_unit"] == UNITS[f] and boolean(v["passed"]),
                            "invalid field in selected pair",
                        )
                        for norm in ("rms", "linf"):
                            err = number(v["error"][norm], nonnegative=True)
                            limit = number(v["limit"][norm], nonnegative=True)
                            need(limit > 0 and err <= limit, "selected field exceeds bound")
                            update_max(dest, norm + "_absolute", err)
                            if not boolean(v["reference_near_zero"][norm]):
                                update_max(dest, norm + "_active_relative", v["relative"][norm])
                            update_max(dest, "combined_budget_fraction", err / limit)
                    mass = r["mass"]
                    need(boolean(mass["same_convention_pass"]), "mass comparison did not pass")
                    update_max(
                        out,
                        "max_projected_mass_tangent_difference_Pa_per_s",
                        abs(number(mass["difference_Pa_per_s"])),
                    )
            else:
                need(not passed, "passing direction lacks common adjacent pair")
            for f in FIELDS:
                for r in t["central_order"][f]:
                    if not boolean(r["resolved"]):
                        continue
                    order = number(r["observed_order"])
                    out["resolved_order_triplets"] += 1
                    lo, hi = out["resolved_order_min"], out["resolved_order_max"]
                    out["resolved_order_min"] = order if lo is None else min(lo, order)
                    out["resolved_order_max"] = order if hi is None else max(hi, order)
                    for k in ("relative_polynomial_error_1", "relative_polynomial_error_2"):
                        for norm, value in r.get(k, {}).items():
                            need(norm in ("rms", "linf"), "unknown norm")
                            update_max(out["max_resolved_analytic_relative_error"], norm, value)
            for source, metrics in t.get("quadrature_comparison", {}).items():
                need(
                    source in out["max_quadrature_relative_difference"], "unknown quadrature metric"
                )
                for f in FIELDS:
                    for norm in ("rms", "linf"):
                        update_max(
                            out["max_quadrature_relative_difference"],
                            source,
                            metrics[f]["relative"][norm],
                        )
        need((c["status"] == "pass") == (case_count == ndirections), "inconsistent case status")
        out["cases"].append(dict(case_id=cid, directions_passed=case_count, array_sha256=array_sha))
    out["selected_pair_counts"] = [
        {"epsilon": list(pair), "directions": count}
        for pair, count in sorted(pairs.items(), reverse=True)
    ]
    need(
        (status == "pass") == (out["directions_passed"] == out["directions_total"]),
        "inconsistent run status",
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_json", type=Path)
    p.add_argument("--verify-arrays", action="store_true")
    p.add_argument(
        "--require-pass", action="store_true", help="exit 2 for a completed failed numerical run"
    )
    a = p.parse_args()
    try:
        result = summarize(a.run_json, verify_arrays=a.verify_arrays)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print("Cannot summarize complete run: " + type(exc).__name__, file=sys.stderr)
        return 2
    return 2 if a.require_pass and result["status"] != "pass" else 0


if __name__ == "__main__":
    raise SystemExit(main())
