#!/usr/bin/env python3
# Fixed git/findmnt commands use the user-prepared trusted environment; no shell.
# ruff: noqa: S607
"""Register an authorized local copy of one reviewed legacy benchmark case.

This is a checksum registration tool, not a data downloader, converter,
legacy solver, or scientific result. It never overwrites inputs or a manifest.
Use the fixed YAML-free JSON template, optionally an independent checksum
ledger for an exact reference replay, and an already-built OpenLBM checkout.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
from pathlib import Path

import manifest_contract as contract
from dry_reference import DRY_FILES, DRY_SCHEMA
from legacy_compare import (
    allocation_guard,
    case_input,
    case_manifest,
    digest,
    ensure_inputs_locked,
    load_json,
    old_primary,
    sha_value,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pin(mapping, key, value, label, length=64):
    """A provided hash is an expectation, never silently replaced."""
    current = mapping.get(key)
    sha_value(value, label, length)
    if current is not None:
        require(
            sha_value(current, label, length) == value,
            f"provided {label} does not match actual bytes",
        )
    mapping[key] = value


def git_text(checkout, *args):
    return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()  # noqa: S603


def register_source(native, checkout_path):
    checkout = contract.absolute(checkout_path, "checkout").resolve(strict=True)
    require(checkout.is_dir(), "checkout path is not a directory")
    require(
        Path(git_text(checkout, "rev-parse", "--show-toplevel")).resolve() == checkout,
        "checkout must be the source repository root",
    )
    require(
        subprocess.run(  # noqa: S603
            ["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--"],
            check=False,
        ).returncode
        == 0,
        "tracked source modified; build the intended clean source first",
    )
    commit, tree = (
        git_text(checkout, "rev-parse", "HEAD"),
        git_text(checkout, "rev-parse", "HEAD^{tree}"),
    )
    pin(native, "git_sha", commit, "source commit", 40)
    pin(native, "git_tree", tree, "source tree", 40)
    if native.get("checkout_path") is not None:
        require(
            contract.absolute(native["checkout_path"], "checkout").resolve(strict=True) == checkout,
            "different source checkout in template",
        )
    native["checkout_path"] = str(checkout)
    core = (checkout / "python/openlbm/core.py").resolve(strict=True)
    require(
        core.is_relative_to(checkout) and core.is_file(), "missing binding source inside checkout"
    )
    pin(native, "python_core_sha256", digest(core), "binding source")
    lib = contract.absolute(native.get("path"), "native library").resolve(strict=True)
    require(lib.is_file(), "missing already-built native artifact")
    native["path"] = str(lib)
    pin(native, "sha256", digest(lib), "native library")
    return checkout


def verify_source_lock(native):
    """Read only the registered checkout and artifact hashes before any load."""
    # Require an already-completed registration; do not create missing pins.
    for key in ("git_sha", "git_tree", "python_core_sha256", "sha256"):
        sha_value(native.get(key), key, 40 if key in ("git_sha", "git_tree") else 64)
    observed = copy.deepcopy(native)
    checkout = register_source(observed, native.get("checkout_path"))
    require(observed == native, "native/source lock would change during verification")
    return checkout


def register_runtime(native, mode):
    if mode == "slurm":
        # The explicitly locked WSL runtime paths are specific to WSL only.
        native.pop("runtime_objects", None)
        native.pop("runtime_env", None)
        return
    records = native.get("runtime_objects")
    require(
        isinstance(records, dict)
        and set(records) == {"libstdc++.so.6", "libgcc_s.so.1", "libgomp.so.1"},
        "WSL requires explicit local runtime objects",
    )
    renv = native.get("runtime_env")
    require(
        isinstance(renv, dict)
        and set(renv) == {"LD_LIBRARY_PATH", "LD_PRELOAD", "MKL_THREADING_LAYER"}
        and all(isinstance(v, str) for v in renv.values()),
        "WSL requires explicit runtime environment strings",
    )
    require(
        all(os.environ.get(k, "") == v for k, v in renv.items()),
        "registration environment differs from declared WSL runtime lock",
    )
    for name, record in records.items():
        p = contract.absolute(record.get("path"), name).resolve(strict=True)
        require(p.is_file(), f"missing local runtime: {name}")
        record["path"] = str(p)
        pin(record, "sha256", digest(p), name)


def exact_reference(m, known):
    """Require exact bytes and case definition from an independently supplied ledger."""
    require(
        known.get("schema") == DRY_SCHEMA,
        "historical non-dry checksum ledger is excluded; new dry-only ledger required",
    )
    entry = known["cases"][m["case"]]
    require(
        m["configuration"] == entry["configuration"] and m["constants"] == entry["constants"],
        "reference case configuration/constants differ",
    )
    require(
        m["projection"] == entry["projection"] and m["startup_modes"] == entry["startup_modes"],
        "reference projection/startup policy differs",
    )
    h = entry["sha256"]
    for label, actual in (
        ("verified_input_npz", m["verified_inputs"]["sha256"]),
        ("historical_reference_npz", m["old_reference"]["sha256"]),
        ("historical_sysin", m["old_sysin"]["sha256"]),
    ):
        require(h[label] == actual, f"reference checksum mismatch: {label}")
    require(
        m["old_output"]["raw_sha256"] == h["historical_gt3_fields"],
        "reference raw field checksums differ",
    )
    require(
        h.get("dry_reference_evidence")
        == {name: m["dry_reference"][name]["sha256"] for name in DRY_FILES},
        "dry reference evidence ledger differs",
    )
    for label, section in (
        ("input_checksum_sidecar", "verified_inputs"),
        ("raw_checksum_sidecar", "old_output"),
    ):
        if label in h:
            require(
                m[section].get("sidecar_sha256") == h[label],
                f"reference checksum mismatch: {label}",
            )


def register(m, archive_root, checkout, mode, expected_ledger=None):
    """Pure metadata/hash registration after the caller's genuine compute guard."""
    m = copy.deepcopy(m)
    case_manifest(m)
    contract.validate_declarations(m)
    require(
        m.get("registration") is None,
        "start from an unregistered template; never overwrite registered evidence",
    )
    root, paths = contract.archive_paths(m, archive_root, mode=mode)
    for section in ("verified_inputs", "old_reference", "old_sysin"):
        path = paths[f"{section}.path"]
        m[section]["path"] = str(path)
        pin(m[section], "sha256", digest(path), f"{section} bytes")
    m["old_output"]["directory"] = str(paths["old_output.directory"])
    raw = m["old_output"].get("raw_sha256")
    require(
        isinstance(raw, dict) and set(raw) == set(contract.RAW_UNITS),
        "explicit four raw hash fields required",
    )
    for name in contract.RAW_UNITS:
        pin(raw, name, digest(paths[f"old_output.raw.{name}"]), f"old raw {name}")
    for section in ("verified_inputs", "old_output"):
        key = f"{section}.sha256_sidecar"
        if key in paths:
            m[section]["sha256_sidecar"] = str(paths[key])
            pin(m[section], "sidecar_sha256", digest(paths[key]), f"{section} checksum sidecar")
    if "old_wind_mean_evidence.path" in paths:
        ev = m["old_wind_mean_evidence"]
        p = paths["old_wind_mean_evidence.path"]
        ev["path"] = str(p)
        pin(ev, "sha256", digest(p), "old wind mean evidence")
    for name in DRY_FILES:
        p = paths["dry_reference." + name]
        m["dry_reference"][name]["path"] = str(p)
        pin(m["dry_reference"][name], "sha256", digest(p), "dry reference " + name)
    register_source(m["native"], checkout)
    register_runtime(m["native"], mode)
    ledger_sha = None
    if expected_ledger is not None:
        ledger_path = contract.absolute(expected_ledger, "reference checksum ledger").resolve(
            strict=True
        )
        ledger_sha = digest(ledger_path)
        exact_reference(m, load_json(ledger_path))
    m["registration"] = {
        "schema": "public-legacy-manifest-registration-2",
        "mode": "exact_reference" if expected_ledger is not None else "registered_local",
        "archive_root": str(root),
        "execution_mode": mode,
        "reference_ledger_sha256": ledger_sha,
    }
    # Independently recheck archive pins and original sidecar agreement before
    # writing a new lock. Dry evidence arrays are parsed, but no model is invoked.
    ensure_inputs_locked(m)
    c = case_manifest(m)
    old_primary(m, c, case_input(m, c))
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--template", type=Path, required=True, help="local filled unregistered JSON (keep private)"
    )
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--execution-mode", choices=("slurm", "wsl"), required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--register-local",
        action="store_true",
        help="register new local bytes; not exact archived-reference reproduction",
    )
    group.add_argument(
        "--expected-ledger", type=Path, help="require exact published reference checksum ledger"
    )
    p.add_argument(
        "--output", type=Path, required=True, help="new private locked manifest outside archive"
    )
    a = p.parse_args()
    m = load_json(a.template)
    allocation_guard(m["native"]["num_threads"], a.execution_mode)
    root = contract.absolute(a.archive_root, "archive root").resolve(strict=True)
    output = contract.output_location(a.output, root, mode=a.execution_mode)
    registered = register(m, root, a.checkout, a.execution_mode, a.expected_ledger)
    # Exclusively create a new private manifest; no existing file is modified.
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(registered, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print("Registered", registered["registration"]["mode"], "manifest SHA-256", digest(output))
    print(
        "Dry evidence and canonical primary parity verified; no model run. Perform input preflight before integration."  # noqa: E501
    )


if __name__ == "__main__":
    main()
