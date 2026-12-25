# Fixed git/findmnt commands use the user-prepared trusted environment; no shell.
# ruff: noqa: S607
"""Fail-closed metadata/path contract for user-supplied legacy comparison archives.

This validates declared metadata, hashes and boundary paths. It cannot grant
rights, infer missing physical units or prove the provenance of a third-party
archive; the user must legitimately obtain and review inputs.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from dry_reference import DRY_FILES

INPUT_UNITS = {
    "bs_u": "m s-1",
    "bs_v": "m s-1",
    "bs_T": "K",
    "bs_ps_Pa": "Pa",
    "bs_q": "kg kg-1 (zero audit only)",
    "forcing_vor": "s-2",
    "forcing_div": "s-2",
    "forcing_T": "K s-1",
    "forcing_dlnps": "s-1",
    "forcing_ps_Pa_s": "Pa s-1",
    "sigma": "1",
    "sigma_half": "1",
    "lat_north_to_south": "degrees_north",
    "lon": "degrees_east",
    "gaussian_weights": "1",
    "rayleigh_vor_total_per_s": "s-1",
    "rayleigh_div_total_per_s": "s-1",
    "newtonian_T_per_s": "s-1",
    "radius_m": "m",
    "gravity_mps2": "m s-2",
    "r_gas": "J kg-1 K-1",
    "cp": "J kg-1 K-1",
    "omega_radps": "rad s-1",
    "dt_sec": "s",
    "nsteps": "1",
    "hdiff_new_power": "1",
    "hdiff_efold_sec": "s",
}
COORDINATE_CONTRACT = {
    "latitude_order": "north_to_south",
    "longitude_order": "increasing_0_to_less_than_360",
    "vertical_order": "surface_to_top",
    "field_dimensions": "level_latitude_longitude",
    "pressure_dimensions": "latitude_longitude",
    "time_labels": "historical_noon_daily_means",
    "forcing": "heating_only",
}
RAW_UNITS = {"u": "m/s", "v": "m/s", "t": "K", "p": "mb"}
DRY_PRIMARY_KEYS = {
    "u",
    "v",
    "T",
    "ps_Pa",
    "sigma",
    "sigma_half",
    "lat_north_to_south",
    "lon",
    "gaussian_weights",
    "day_sample_count",
    "day_duration_seconds",
    "time_midpoint_seconds",
}
DATA_SECTIONS = {
    "verified_inputs": ("path", "sha256_sidecar"),
    "old_reference": ("path",),
    "old_sysin": ("path",),
    "old_output": ("directory", "sha256_sidecar"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def absolute(value, label):
    require(
        isinstance(value, (str, Path)) and Path(value).is_absolute(),
        f"{label} must be an explicit absolute path",
    )
    return Path(value)


def validate_declarations(manifest):
    declared = manifest.get("rights_and_provenance", {})
    for key in (
        "authorized_access",
        "unit_schema_reviewed",
        "case_configuration_reviewed",
        "redistribution_not_assumed",
    ):
        require(declared.get(key) is True, f"user has not confirmed {key}")
    require(
        isinstance(declared.get("description"), str) and declared["description"].strip(),
        "describe provided archive provenance",
    )
    keys = manifest["verified_inputs"].get("keys")
    require(
        isinstance(keys, dict) and bool(keys) and set(keys) <= INPUT_UNITS.keys(),
        "unknown or missing input schema keys",
    )
    require(
        all(isinstance(value, str) and value for value in keys.values()),
        "explicit NPZ array key mapping required",
    )
    require(len(set(keys.values())) == len(keys), "duplicate NPZ mapping")
    mandatory = {
        "bs_u",
        "bs_v",
        "bs_T",
        "bs_ps_Pa",
        "bs_q",
        "forcing_vor",
        "forcing_div",
        "forcing_T",
        "forcing_dlnps",
        "sigma",
        "sigma_half",
        "lat_north_to_south",
        "lon",
        "gaussian_weights",
    }
    case = manifest.get("case")
    require(case in ("T21", "T42"), "unknown public case")
    if case == "T42":
        mandatory.add("forcing_ps_Pa_s")
    require(mandatory <= keys.keys(), "mandatory physical NPZ keys missing")
    damping = {"rayleigh_vor_total_per_s", "rayleigh_div_total_per_s", "newtonian_T_per_s"}
    require(
        not (damping & keys.keys()) or damping <= keys.keys(),
        "all total damping arrays must be registered together",
    )
    old = manifest.get("old_reference", {})
    require(
        old.get("compare_raw") is True,
        "canonical dry primary NPZ must independently match raw GT3 for both cases",
    )
    mapping = old.get("keys")
    require(
        isinstance(mapping, dict)
        and set(mapping) == DRY_PRIMARY_KEYS
        and all(isinstance(v, str) and v for v in mapping.values())
        and len(set(mapping.values())) == len(mapping),
        "explicit canonical SI raw/reference field, axes and time mapping required",
    )
    require(
        manifest.get("input_units") == {key: INPUT_UNITS[key] for key in keys},
        "input unit declarations must match the exact canonical array contract",
    )
    require(
        manifest.get("historical_raw_units") == RAW_UNITS,
        "historical raw GT3 field unit declarations differ",
    )
    require(
        manifest.get("coordinate_contract") == COORDINATE_CONTRACT,
        "coordinate/time/forcing declarations differ",
    )


def under_archive(value, root, label):
    p = absolute(value, label).resolve(strict=True)
    require(p.is_relative_to(root), f"{label} resolves outside the authorized archive root")
    return p


def require_ext4(path, label):
    fs = subprocess.check_output(  # noqa: S603
        ["findmnt", "-n", "-o", "FSTYPE", "-T", str(path)],
        text=True,
    ).strip()
    require(fs == "ext4", f"{label} must be on local WSL ext4")


def archive_paths(manifest, archive_root, *, mode):
    """Resolve every data path before content access, including raw-file symlinks."""
    require(mode in ("slurm", "wsl"), "unknown execution mode")
    root = absolute(archive_root, "archive root").resolve(strict=True)
    require(root.is_dir(), "archive root must be a directory")
    found = {}
    for section, keys in DATA_SECTIONS.items():
        for key in keys:
            value = manifest[section].get(key)
            if key == "sha256_sidecar" and value is None:
                require(
                    manifest[section].get("sidecar_sha256") is None,
                    f"{section}: sidecar hash without sidecar",
                )
                continue
            p = under_archive(value, root, f"{section}.{key}")
            require(
                p.is_dir() if key == "directory" else p.is_file(),
                f"wrong archive object type: {section}.{key}",
            )
            found[f"{section}.{key}"] = p
    raw_dir = found["old_output.directory"]
    for name in RAW_UNITS:
        require(
            not (raw_dir / name).is_symlink(),
            f"raw GT3 field must be a local regular file, not a symlink: {name}",
        )
        p = under_archive(raw_dir / name, root, "old raw " + name)
        require(p.is_file(), f"missing raw field {name}")
        found[f"old_output.raw.{name}"] = p
    dry = manifest.get("dry_reference")
    require(
        isinstance(dry, dict) and set(dry) == set(DRY_FILES),
        "actual dry reference evidence required",
    )
    for name in DRY_FILES:
        entry = dry[name]
        require(
            isinstance(entry, dict) and set(entry) == {"path", "sha256"},
            "invalid dry reference file entry",
        )
        p = under_archive(entry.get("path"), root, "dry reference " + name)
        require(p.is_file(), "missing required dry reference file")
        found["dry_reference." + name] = p
    evidence = manifest.get("old_wind_mean_evidence")
    if evidence is not None:
        p = under_archive(evidence.get("path"), root, "old wind mean evidence")
        require(p.is_file(), "missing optional old wind mean evidence")
        found["old_wind_mean_evidence.path"] = p
    if mode == "wsl":
        require_ext4(root, "archive root")
        for label, path in found.items():
            require_ext4(path, label)
    return root, found


def output_location(output, archive_root, *, mode):
    p = absolute(output, "output location")
    parent = p.parent.resolve(strict=True)
    final = parent / p.name
    require(not final.exists() and not p.is_symlink(), "output must be a fresh location")
    require(
        not final.is_relative_to(archive_root), "output must be separate from the source archive"
    )
    if mode == "wsl":
        require_ext4(parent, "output parent")
    return final


def verify_registration(manifest, root, execution_mode):
    r = manifest.get("registration")
    require(
        isinstance(r, dict) and r.get("schema") == "public-legacy-manifest-registration-2",
        "run register_manifest.py on the authorized archive first",
    )
    require(r.get("mode") in ("registered_local", "exact_reference"), "invalid registration mode")
    require(
        r.get("archive_root") == str(root) and r.get("execution_mode") == execution_mode,
        "registered archive root/execution mode differs",
    )
    ledger = r.get("reference_ledger_sha256")
    if r["mode"] == "exact_reference":
        require(
            isinstance(ledger, str) and re.fullmatch(r"[0-9a-f]{64}", ledger) is not None,
            "exact-reference registration needs a checksum ledger hash",
        )
    else:
        require(ledger is None, "local registration must not assert a reference ledger")
    return r
