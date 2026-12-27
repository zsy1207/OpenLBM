# Fixed git commands use the trusted user-prepared environment; no shell.
# ruff: noqa: S607
"""Compare actual old dry TINTGR with the explicit historical dry OpenLBM API.

This is a separate opt-in driver. A schema-2 exact-reference registration,
independent old-run review, successful Slurm accounting and independent
actual OpenLBM native-build review are mandatory.
The modern SB/IMEX manifest fields identify the registered reference, not the
new historical integrator. Nothing downloads or executes the old model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import manifest_contract as contract
import numpy as np
from legacy_compare import (
    CONSTANTS,
    allocation_guard,
    case_input,
    case_manifest,
    digest,
    ensure_inputs_locked,
    finite,
    load_json,
    old_primary,
    require,
    sampling,
    sha_value,
    verify_wsl_runtime,
)
from primary_metrics import CSV_FIELDS, PRIMARY, metrics_rows
from register_manifest import exact_reference, verify_source_lock

METHOD = "historical_dry_ke"
REVIEW_SCHEMA = "independent-actual-old-dry-review-1"
BUILD_REVIEW_SCHEMA = "independent-openlbm-native-build-review-2"
BUILD_CHECKS = (
    "actual_clean_source_and_build_config_reviewed",
    "actual_successful_build_log_reviewed",
    "actual_built_artifact_hash_reviewed",
    "actual_native_version_matches_project_reviewed",
)
REVIEW_CHECKS = (
    "independent_old_source_build_reviewed",
    "actual_scheduler_completion_reviewed",
    "actual_zero_q_input_history_restart_reviewed",
    "actual_raw_clock_and_units_reviewed",
)
LIMITS = {"relative_l2_exclusive_upper": 1e-3, "anomaly_correlation_inclusive_lower": 0.999999}
DAMPING = {
    "rayleigh_vor": "rayleigh_vor_total_per_s",
    "rayleigh_div": "rayleigh_div_total_per_s",
    "newtonian_T": "newtonian_T_per_s",
}
AXES = ("sigma", "sigma_half", "lat_north_to_south", "lon", "gaussian_weights")


def method_configuration(c):
    return {
        **c,
        "method": METHOD,
        "vertical_scheme": "arakawa_suarez",
        "hdiff_momentum_mode": "historical_shifted",
        "hdiff_order": 2,
        "pi_damping": 0.0,
        "basic_state_projection": "raw",
        "transient_only": True,
        "historic_ke": True,
        "vor_tau_days": 1000.0,
        "div_tau_days": 1000.0,
        "temperature_tau_days": 1000.0,
        "startup": "historical_two_bootstrap_stages",
    }


def approved_file(value, root, label, mode, expected_sha):
    p = contract.under_archive(value, root, label)
    require(p.is_file(), f"missing {label}")
    if mode == "wsl":
        contract.require_ext4(p, label)
    require(digest(p) == sha_value(expected_sha, label), f"{label} SHA256 mismatch")
    return p


def reviewed_accounting(text, job_id, node):
    """Single-node primary Slurm allocation record, not a step or retrieve job."""
    require(re.fullmatch(r"[1-9][0-9]*", job_id) is not None, "invalid old job ID")
    require(
        isinstance(node, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", node),
        "invalid old compute node",
    )
    require(not node.lower().split(".")[0].startswith("login"), "old job ran on login node")
    matches = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.strip().removesuffix("|").split("|")
        require(len(fields) == 4, "accounting format must be JobIDRaw|State|ExitCode|NodeList")
        if fields[0] == job_id:
            matches.append(fields)
    require(len(matches) == 1, "need one exact old Slurm allocation accounting record")
    _, state, exit_code, node_list = matches[0]
    require(state == "COMPLETED" and exit_code == "0:0", "old Slurm allocation failed")
    require(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", node_list)
        and node_list.split(".")[0] == node.split(".")[0],
        "old Slurm node and runtime receipt differ",
    )
    return {"job_id": job_id, "state": state, "exit_code": exit_code, "node": node_list}


def verify_review(review, *, case, receipt, proof, accounting_sha, accounting_text, ledger_sha):
    """Require an independent human/operator review bound to exact old bytes.

    This checks consistency; a JSON assertion is not cryptographic proof of a
    person's identity or scheduler authenticity. The invoker must ensure both.
    """
    require(
        isinstance(review, dict)
        and review.get("schema") == REVIEW_SCHEMA
        and review.get("status") == "passed_independent_actual_old_dry_reference"
        and review.get("case") == case,
        "no matching independent actual old dry reference review",
    )
    require(
        isinstance(review.get("reviewer"), str) and review["reviewer"].strip(),
        "independent reviewer identity required",
    )
    require(
        isinstance(review.get("checks"), dict)
        and set(review["checks"]) == set(REVIEW_CHECKS)
        and all(review["checks"][k] is True for k in REVIEW_CHECKS),
        "independent old-run review checks incomplete",
    )
    require(
        receipt.get("status") == "completed_strictly_dry_old_reference"
        and receipt.get("case") == case,
        "old run receipt does not identify the actual fixed case",
    )
    job = str(receipt.get("actual_slurm_job_id", ""))
    slurm = receipt.get("slurm") or {}
    require(
        review.get("old_slurm_job_id") == job == str(slurm.get("job_id", "")),
        "independent review and old runtime job IDs differ",
    )
    require(review.get("accounting_sha256") == accounting_sha, "review accounting pin differs")
    require(review.get("reference_ledger_sha256") == ledger_sha, "review ledger pin differs")
    # Require every old artifact that the independent raw/schema-2 validator
    # actually consumed, excluding only the newly built OpenLBM library.
    old_hashes = {k: v for k, v in proof.items() if k != "native"}
    require(review.get("old_artifact_sha256") == old_hashes, "review old artifact pins differ")
    return reviewed_accounting(accounting_text, job, slurm.get("node"))


def native_build_identity(checkout):
    """Native build inputs, including the CMake-configured package version."""
    sources = ("cpp", "CMakeLists.txt", "Makefile", "pyproject.toml")
    extra = subprocess.check_output(  # noqa: S603
        ["git", "-C", str(checkout), "ls-files", "--others", "--", *sources],
        text=True,
    ).strip()
    require(not extra, "untracked native source/build files in dedicated checkout")
    return {
        key: sha_value(
            subprocess.check_output(  # noqa: S603
                ["git", "-C", str(checkout), "rev-parse", "HEAD:" + key],
                text=True,
            ).strip(),
            "native source Git object",
            40,
        )
        for key in sources
    }


def project_version(checkout):
    """Read the exact double-quoted project version accepted by CMake.

    Intentionally reject ambiguous/malformed source metadata rather than
    relying on a best-effort parser or a build-dependent SKBUILD override.
    This small strict lexer also works with Python 3.10 (no tomllib).
    """
    sections, versions = 0, []
    in_project = False
    for line in (checkout / "pyproject.toml").read_text(encoding="utf-8").splitlines():
        if re.fullmatch(r"[ \t]*\[project\][ \t]*(?:#.*)?", line):
            require(
                re.fullmatch(r"[ \t]*\[project\][ \t]*", line),
                "ambiguous project section for CMake version",
            )
            sections += 1
            in_project = True
        elif re.match(r"^[ \t]*\[", line):
            in_project = False
        elif in_project and re.match(r"^[ \t]*(?:version|\"version\"|'version')\s*=", line):
            match = re.fullmatch(r'[ \t]*version[ \t]*=[ \t]*"([^"\\]+)"[ \t]*(?:#.*)?', line)
            require(match is not None, "literal double-quoted CMake project version required")
            versions.append(match.group(1))
    require(sections == 1 and len(versions) == 1, "one exact project version required")
    version = versions[0]
    require(
        re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+[0-9A-Za-z.+-]*", version),
        "CMake project version must start with a numeric version",
    )
    return version


ALLOWED_SIMD_REQUESTS = (None, "auto", "avx2-fma-legacy")


def default_simd_request():
    """Require an explicit registered SIMD policy before OpenLBM import."""
    request = os.environ.get("OPENLBM_SIMD")
    require(
        request in ALLOWED_SIMD_REQUESTS,
        "formal dry comparison requires OPENLBM_SIMD unset, auto, or avx2-fma-legacy",
    )
    return request


def default_simd_receipt(model, request):
    """Read the loaded native policy markers, not just the cached process environment."""
    require(default_simd_request() == request, "OPENLBM_SIMD changed after execution preflight")
    core = model._core
    require(core.has_avx2_analysis_panels_enabled, "actual native panel status query required")
    panels_enabled = bool(core.avx2_analysis_panels_enabled())
    if request == "avx2-fma-legacy":
        require(not panels_enabled, "native analysis panels active under avx2-fma-legacy")
    packed_enabled = False
    if getattr(core, "has_avx2_analysis_packed_enabled", False):
        packed_enabled = bool(core.avx2_analysis_packed_enabled())
        require(not packed_enabled, "opt-in native packed analysis active")
    return {
        "OPENLBM_SIMD": request,
        "policy": "historical_legacy" if request == "avx2-fma-legacy" else "default",
        "avx2_analysis_panels_enabled": panels_enabled,
        "avx2_analysis_packed_enabled": packed_enabled,
    }


def require_native_version(model, expected):
    actual = model.version
    require(
        actual == expected, "actual loaded native version differs from registered project version"
    )
    return actual


def verify_native_build_review(review, *, native_sha, sources, build_log_sha, expected_version):
    """Require independent review of actual successful build and output identity."""
    require(
        isinstance(review, dict)
        and review.get("schema") == BUILD_REVIEW_SCHEMA
        and review.get("status") == "passed_actual_openlbm_native_build_review"
        and isinstance(review.get("reviewer"), str)
        and review["reviewer"].strip(),
        "independent actual OpenLBM native build review required",
    )
    require(review.get("native_sha256") == native_sha, "review native artifact pin differs")
    require(review.get("build_log_sha256") == build_log_sha, "review actual build log pin differs")
    require(
        review.get("native_source_git_objects") == sources, "review native source objects differ"
    )
    require(
        review.get("actual_native_version") == expected_version,
        "review actually built native version differs from registered project version",
    )
    require(
        isinstance(review.get("checks"), dict)
        and set(review["checks"]) == set(BUILD_CHECKS)
        and all(review["checks"][k] is True for k in BUILD_CHECKS),
        "independent native build review checks incomplete",
    )


def package_lock(checkout):
    """Reject alternate importable code and stale Python bytecode in source tree."""
    rels = subprocess.check_output(  # noqa: S603
        [
            "git",
            "-C",
            str(checkout),
            "ls-tree",
            "-r",
            "--name-only",
            "HEAD",
            "--",
            "python/openlbm",
        ],
        text=True,
    ).splitlines()
    tracked = {p for p in rels if p.endswith(".py")}
    package = checkout / "python/openlbm"
    observed = {str(p.relative_to(checkout)) for p in package.rglob("*.py")}
    require(
        tracked and tracked == observed, "unexpected/missing Python source in registered package"
    )
    require(not any(package.rglob("*.pyc")), "remove stale bytecode from dedicated clean checkout")
    require(
        not any(p.suffix in {".so", ".pyd", ".dll", ".dylib"} for p in package.rglob("*")),
        "use a clean source package and separate registered native build artifact",
    )
    return tracked_source_hashes(checkout, tracked)


def tracked_source_hashes(checkout, paths):
    hashes = {}
    for rel in sorted(paths):
        p = checkout / rel
        require(not p.is_symlink() and p.resolve() == p, "source symlink not allowed")
        expected = subprocess.check_output(  # noqa: S603
            ["git", "-C", str(checkout), "show", "HEAD:" + rel]
        )
        hashes[rel] = digest(p)
        require(hashes[rel] == hashlib.sha256(expected).hexdigest(), "tracked source bytes differ")
    return hashes


def comparison_lock(checkout):
    names = (
        "historical_dry_compare",
        "legacy_compare",
        "manifest_contract",
        "dry_reference",
        "primary_metrics",
        "register_manifest",
    )
    folder = checkout / "examples/legacy_comparison"
    require(not any(folder.rglob("*.pyc")), "remove stale example bytecode; run with python -B")
    paths = set()
    for name in names:
        loaded = sys.modules[__name__ if name == "historical_dry_compare" else name]
        path = folder / (name + ".py")
        require(
            Path(loaded.__file__).resolve() == path, "actual comparison helper identity differs"
        )
        paths.add(str(path.relative_to(checkout)))
    return tracked_source_hashes(checkout, paths)


def loaded_package_lock(checkout, hashes):
    """Record all actually imported OpenLBM modules under the locked package."""
    imported = {}
    for name, mod in sys.modules.copy().items():
        if name == "openlbm" or name.startswith("openlbm."):
            p = Path(mod.__file__).resolve()
            require(
                p.is_relative_to(checkout), "imported OpenLBM module outside registered checkout"
            )
            rel = str(p.relative_to(checkout))
            require(
                rel in hashes and digest(p) == hashes[rel], "loaded OpenLBM source identity differs"
            )
            imported[name] = rel
    require("openlbm.core" in imported and "openlbm.model" in imported, "core/model not imported")
    return imported


def install_historical_input(model, c, d):
    """Validate effective native geometry, physical inputs and heating-only packing."""
    require(
        (model.truncation, model.nlev, model.nlat, model.nlon)
        == tuple(c[k] for k in ("truncation", "nlev", "nlat", "nlon")),
        "native model dimensions differ",
    )
    config = model.get_physical_config()
    expected = {
        "schema_version": 1,
        **CONSTANTS,
        "hdiff_order": 2,
        "hdiff_efold_sec": c["hdiff_efold_sec"],
        "hdiff_momentum_mode": 2,
        "vertical_scheme": 2,
        "pi_damping": 0.0,
        "transient_only": True,
    }
    require(config == expected, "historical physical configuration differs")
    require(
        np.array_equal(model.sigma, d["sigma"])
        and np.array_equal(model.sigma_half, d["sigma_half"]),
        "native sigma readback differs",
    )
    require(
        np.allclose(model.lat[::-1], d["lat_north_to_south"], rtol=0, atol=5e-6)
        and np.allclose(model.lon, d["lon"], rtol=0, atol=5e-6),
        "native latitude/longitude readback differs",
    )
    native_w = model.gauss_weights[::-1]
    input_w = d["gaussian_weights"]
    require(
        np.allclose(native_w / native_w.sum(), input_w / input_w.sum(), rtol=3e-6, atol=3e-8),
        "native Gaussian weights differ",
    )
    active = model.get_damping_profiles()
    require(
        all(np.array_equal(active[k], d[v]) for k, v in DAMPING.items()),
        "native damping profiles differ",
    )
    require(
        not any(
            np.any(d[k]) for k in ("forcing_vor", "forcing_div", "forcing_dlnps", "forcing_ps_Pa_s")
        ),
        "historical fixed cases require exact heating-only forcing",
    )
    basic = {
        key: np.ascontiguousarray(d[src][..., ::-1, :])
        for key, src in {"u": "bs_u", "v": "bs_v", "T": "bs_T", "ps": "bs_ps_Pa"}.items()
    }
    model.set_basic_state(**basic, spectral_truncate=False)
    actual = model.get_basic_state()
    require(
        model.basic_state_revision == 1
        and model.spectral_truncate is False
        and all(np.array_equal(actual[k], basic[k]) for k in basic),
        "raw basic state differs after native readback",
    )
    forcing = finite(
        model.state_grid_to_spec(T=np.ascontiguousarray(d["forcing_T"][..., ::-1, :])),
        "packed thermal forcing",
        (model.state_size,),
    )
    blocks = forcing.reshape(3 * model.nlev + 1, model.nmodes)
    require(
        not np.any(blocks[: 2 * model.nlev])
        and not np.any(blocks[-1])
        and np.any(blocks[2 * model.nlev : 3 * model.nlev]),
        "effective forcing is not nonzero and exactly thermal-only",
    )
    return forcing, config


def integrate_history(model, c, d):
    """Public historical API only; independent clock/readback checks around it."""
    from openlbm.legacy_tintgr import LegacyTintgrDry

    forcing, physical = install_historical_input(model, c, d)
    calls = 0
    apply = model.apply_operator

    def counted(state):
        nonlocal calls
        result = apply(state)
        calls += 1
        return result

    model.apply_operator = counted
    try:
        stepper = LegacyTintgrDry(
            model,
            delta=c["dt_sec"],
            f_spec=forcing,
            historic_ke=True,
            vor_tau_days=1000.0,
            div_tau_days=1000.0,
            temperature_tau_days=1000.0,
        )
        require(np.array_equal(stepper.packed_forcing, forcing), "stepper forcing differs")
        counts, durations, midpoints = sampling(c["dt_sec"], c["nsteps"])
        # The trusted sample clock fixes the leading dimension. Write each verified
        # day directly into its final slot; retaining a list and stacking it
        # would hold two complete trajectories at once.
        require(len(counts) == c["days"], "historical day count differs")
        fields = {}
        count_log, duration_log, midpoint_log = [], [], []
        for i, day in enumerate(stepper.days(total_days=c["days"])):
            require(i < c["days"] and day.day_index == i, "daily sequence differs")
            count_log.append(day.sample_count)
            duration_log.append(day.duration_seconds)
            midpoint_log.append(day.nominal_midpoint_seconds)
            require(
                day.sample_count == counts[i]
                and day.duration_seconds == durations[i]
                and day.nominal_midpoint_seconds == midpoints[i],
                "actual historical daily sample clock differs",
            )
            state = day.terminal_history
            expected_steps = (i + 1) * (86400 // c["dt_sec"])
            require(
                state.bootstrap_stages == 2
                and state.nominal_step == expected_steps
                and calls == expected_steps + 2,
                "actual bootstrap / nominal operator call count differs",
            )
            for key in PRIMARY:
                shape = (
                    (c["nlat"], c["nlon"]) if key == "ps_Pa" else (c["nlev"], c["nlat"], c["nlon"])
                )
                values = finite(getattr(day, key), key, shape)
                if i == 0:
                    fields[key] = np.empty((len(counts), *shape), dtype=values.dtype)
                fields[key][i] = values[..., ::-1, :]
        require(
            len(count_log) == c["days"] and calls == c["nsteps"] + 2, "incomplete historical run"
        )
        checkpoint = stepper.checkpoint(state)
        for key in (
            "current_spec",
            "previous_spec",
            "current_pressure_anomaly_pa",
            "previous_pressure_anomaly_pa",
        ):
            finite(getattr(checkpoint, key), key)
        out = fields
        out.update({key: d[key] for key in AXES})
        out.update(
            day_sample_count=np.array(count_log),
            day_duration_seconds=np.array(duration_log),
            time_midpoint_seconds=np.array(midpoint_log),
        )
        stats = {
            "configuration_sha256": stepper.configuration_sha256,
            "actual_operator_calls": calls,
            "actual_bootstrap_stages": checkpoint.bootstrap_stages,
            "actual_nominal_steps": checkpoint.nominal_step,
            "physical_config": physical,
            "basic_state_revision": model.basic_state_revision,
            "pressure_observable": (
                "actual historical physical anomaly Pa, not p_basic * mean(lnps)"
            ),
        }
        return out, forcing, stats
    finally:
        model.apply_operator = apply


def metric_gate(rows):
    selected = {}
    for row in rows:
        key = row["field"]
        expected = "area_time" if key == "ps_Pa" else "sigma_thickness_time"
        if (
            row["region"] == "global"
            and row["time"] == "all_days"
            and row["vertical_weighting"] == expected
        ):
            require(
                key in PRIMARY and key not in selected, "duplicate/unknown global primary metric"
            )
            rel, corr = row["relative_l2"], row["anomaly_correlation"]
            passed = (
                row["correlation_defined"] is True
                and rel is not None
                and corr is not None
                and 0 <= rel < LIMITS["relative_l2_exclusive_upper"]
                and LIMITS["anomaly_correlation_inclusive_lower"] <= corr <= 1
            )
            selected[key] = dict(
                relative_l2=rel,
                anomaly_correlation=corr,
                rmse=row["rmse"],
                absolute_linf=row["absolute_linf"],
                units=row["units"],
                passed=passed,
            )
    require(set(selected) == set(PRIMARY), "incomplete global primary metrics")
    return dict(
        passed=all(row["passed"] for row in selected.values()), limits=LIMITS, fields=selected
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--reference-ledger", type=Path, required=True)
    p.add_argument("--old-review", type=Path, required=True)
    p.add_argument("--old-review-sha", required=True)
    p.add_argument("--old-accounting", type=Path, required=True)
    p.add_argument("--accounting-sha", required=True)
    p.add_argument("--native-build-review", type=Path, required=True)
    p.add_argument("--native-build-review-sha", required=True)
    p.add_argument("--native-build-log", type=Path, required=True)
    p.add_argument("--native-build-log-sha", required=True)
    p.add_argument("--execution-mode", choices=["slurm", "wsl"], default="slurm")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    # No native execution or selector requirement for the reference-only preflight.
    simd_request = default_simd_request() if args.execute else None
    m = load_json(args.manifest)
    manifest_sha = digest(args.manifest)
    c = case_manifest(m)
    contract.validate_declarations(m)
    allocation = allocation_guard(m["native"]["num_threads"], args.execution_mode)
    root, _ = contract.archive_paths(m, args.archive_root, mode=args.execution_mode)
    registration = contract.verify_registration(m, root, args.execution_mode)
    require(registration["mode"] == "exact_reference", "exact dry reference registration required")
    ledger_sha = registration["reference_ledger_sha256"]
    ledger = approved_file(
        args.reference_ledger, root, "reference ledger", args.execution_mode, ledger_sha
    )
    review = approved_file(
        args.old_review, root, "independent old review", args.execution_mode, args.old_review_sha
    )
    accounting = approved_file(
        args.old_accounting, root, "old accounting", args.execution_mode, args.accounting_sha
    )
    build_review = approved_file(
        args.native_build_review,
        root,
        "independent native build review",
        args.execution_mode,
        args.native_build_review_sha,
    )
    build_log = approved_file(
        args.native_build_log,
        root,
        "actual native build log",
        args.execution_mode,
        args.native_build_log_sha,
    )
    require(build_log.stat().st_size > 0, "actual native build log empty")
    exact_reference(m, load_json(ledger))
    checkout = verify_source_lock(m["native"])
    native_sources = native_build_identity(checkout)
    expected_version = project_version(checkout)
    verify_native_build_review(
        load_json(build_review),
        native_sha=m["native"]["sha256"],
        sources=native_sources,
        build_log_sha=args.native_build_log_sha,
        expected_version=expected_version,
    )
    require(
        Path(__file__).resolve()
        == checkout / "examples/legacy_comparison/historical_dry_compare.py",
        "driver must be run from the exact registered checkout",
    )
    python_hashes = package_lock(checkout)
    comparison_hashes = comparison_lock(checkout)
    proof = ensure_inputs_locked(m)
    old_receipt = load_json(m["dry_reference"]["receipt"]["path"])
    scheduler = verify_review(
        load_json(review),
        case=m["case"],
        receipt=old_receipt,
        proof=proof,
        accounting_sha=args.accounting_sha,
        accounting_text=accounting.read_text(),
        ledger_sha=ledger_sha,
    )
    d = case_input(m, c)
    require(
        not any(
            np.any(d[k]) for k in ("forcing_vor", "forcing_div", "forcing_dlnps", "forcing_ps_Pa_s")
        )
        and np.any(d["forcing_T"]),
        "actual archive is not nonzero heating-only",
    )
    old = old_primary(m, c, d)
    report = {
        "status": "actual_old_dry_input_preflight_passed",
        "case": m["case"],
        "method": METHOD,
        "configuration": method_configuration(c),
        "constants": CONSTANTS,
        "registered_reference_configuration": m["configuration"],
        "old_scheduler_record": scheduler,
        "hashes": proof,
        "independent_old_review_sha256": args.old_review_sha,
        "old_accounting_sha256": args.accounting_sha,
        "reference_ledger_sha256": ledger_sha,
        "manifest_sha256": manifest_sha,
        "git_sha": m["native"]["git_sha"],
        "git_tree": m["native"]["git_tree"],
        "python_package_sha256": python_hashes,
        "comparison_source_sha256": comparison_hashes,
        "native_source_git_objects": native_sources,
        "expected_project_native_version": expected_version,
        "native_build_review_schema": BUILD_REVIEW_SCHEMA,
        "independent_native_build_review_sha256": args.native_build_review_sha,
        "native_build_log_sha256": args.native_build_log_sha,
        "driver_sha256": digest(Path(__file__)),
        "allocation": allocation,
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    if not args.execute:
        require(args.output is None, "provide --output only with --execute")
        return 0
    require(args.output is not None, "new output directory required")
    output = contract.output_location(args.output, root, mode=args.execution_mode)
    require(not output.is_relative_to(checkout), "output must not be inside public checkout")
    require(
        not any(k == "openlbm" or k.startswith("openlbm.") for k in sys.modules),
        "OpenLBM must not be imported before provenance preflight",
    )
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(checkout / "python"))
    import openlbm
    from openlbm import DryLBM

    require(
        Path(openlbm.__file__).resolve() == checkout / "python/openlbm/__init__.py",
        "actual imported package differs",
    )
    loaded_package_lock(checkout, python_hashes)
    require(
        getattr(openlbm, "__version__", None) == expected_version,
        "actual imported Python package version differs from registered project version",
    )
    os.umask(0o077)
    output.mkdir(mode=0o700, exist_ok=False)
    start = time.perf_counter()
    with DryLBM(
        truncation=c["truncation"],
        nlev=c["nlev"],
        nlat=c["nlat"],
        nlon=c["nlon"],
        sigma=d["sigma"],
        sigma_half=d["sigma_half"],
        vertical_scheme="arakawa_suarez",
        hdiff_momentum_mode="historical_shifted",
        hdiff_order=2,
        hdiff_efold_sec=c["hdiff_efold_sec"],
        pi_damping=0.0,
        physical_constants=CONSTANTS,
        transient_only=True,
        **{k: d[v] for k, v in DAMPING.items()},
        num_threads=m["native"]["num_threads"],
        lib_path=m["native"]["path"],
    ) as model:
        require(
            Path(model._core.path).resolve() == Path(m["native"]["path"]).resolve(),
            "actual loaded native artifact differs",
        )
        require(
            model._core.has_get_num_threads and model.num_threads == m["native"]["num_threads"],
            "actual native thread count differs from registered allocation",
        )
        simd = default_simd_receipt(model, simd_request)
        actual_native_version = require_native_version(model, expected_version)
        runtime = verify_wsl_runtime(m["native"]) if args.execution_mode == "wsl" else {}
        new, forcing, stats = integrate_history(model, c, d)
        require(
            default_simd_receipt(model, simd_request) == simd,
            "loaded native SIMD dispatch status changed during calculation",
        )
        require_native_version(model, expected_version)
        report.update(
            native_version=actual_native_version,
            actual_python_package_version=openlbm.__version__,
            actual_native_num_threads=model.num_threads,
            historical_simd_runtime=simd,
            stats=stats,
            imported_openlbm_sources=loaded_package_lock(checkout, python_hashes),
        )
        if args.execution_mode == "wsl":
            require(verify_wsl_runtime(m["native"]) == runtime, "loaded WSL runtime changed")
    require(
        verify_source_lock(m["native"]) == checkout
        and package_lock(checkout) == python_hashes
        and comparison_lock(checkout) == comparison_hashes
        and native_build_identity(checkout) == native_sources
        and project_version(checkout) == expected_version,
        "registered package/native identity changed",
    )
    require(
        ensure_inputs_locked(m) == proof
        and digest(args.manifest) == manifest_sha
        and digest(ledger) == ledger_sha
        and digest(review) == args.old_review_sha
        and digest(accounting) == args.accounting_sha
        and digest(build_review) == args.native_build_review_sha
        and digest(build_log) == args.native_build_log_sha
        and digest(Path(__file__)) == report["driver_sha256"],
        "registered evidence changed during calculation",
    )
    rows = metrics_rows(old, new)
    gate = metric_gate(rows)
    np.savez_compressed(output / "old_primary.npz", **old)
    np.savez_compressed(output / "new_daily.npz", **new)
    np.savez_compressed(
        output / "packed_forcing.npz",
        f_spec=forcing,
        original_inputs_sha256=np.array(proof["verified_inputs"]),
    )
    with (output / "primary_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report.update(
        status="actual_historical_dry_comparison_metric_" + ("pass" if gate["passed"] else "fail"),
        actual_metric_gate=gate,
        metric_row_count=len(rows),
        python=sys.version,
        numpy=np.__version__,
        seconds=time.perf_counter() - start,
        loaded_runtime=runtime,
        execution_host=socket.gethostname(),
        execution_job_id=os.environ.get("SLURM_JOB_ID"),
        output_sha256={p.name: digest(p) for p in sorted(output.iterdir())},
        scope=(
            "one fixed-case aggregate metric gate; not scientific equivalence or release approval"
        ),
    )
    (output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": report["status"], "metric_gate": gate}, indent=2, allow_nan=False))
    return 0 if gate["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
