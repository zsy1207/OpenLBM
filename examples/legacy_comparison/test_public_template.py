#!/usr/bin/env python3
# Fixed git/findmnt commands use the user-prepared trusted environment; no shell.
# ruff: noqa: S607
"""Pure synthetic metadata, archive boundary, registration and scientific fixtures.

No real archive, native library, Slurm/WSL job or network use. The low-level
registration function is called on a tiny artificial archive and fake binary;
its user-facing CLI additionally requires genuine allocation/WSL guards.
"""

from __future__ import annotations

import copy
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path

import manifest_contract as contract
import numpy as np
from dry_reference import (
    DRY_FILES,
    DRY_SCHEMA,
    Q_HISTORY_LINE,
    digest,
    reject_known_excluded_archives,
    verify_basic_and_forcing,
    verify_step_log,
)
from legacy_compare import CASE, CONSTANTS, case_input, ensure_inputs_locked, stamp
from register_manifest import register, verify_source_lock

HERE = Path(__file__).resolve().parent


def rejects(fn, label):
    try:
        fn()
    except (ValueError, FileNotFoundError):
        return
    raise AssertionError(f"allowed invalid {label}")


def make_fake_checkout(root):
    repo = root / "fake_checkout"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)  # noqa: S603
    core = repo / "python/openlbm/core.py"
    core.parent.mkdir(parents=True)
    core.write_text("# purely synthetic source identity fixture\n")
    subprocess.run(["git", "-C", str(repo), "add", "python/openlbm/core.py"], check=True)  # noqa: S603
    subprocess.run(  # noqa: S603
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Synthetic Fixture",
            "-c",
            "user.email=example.invalid@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "synthetic",
        ],
        check=True,
    )
    binary = root / "not_a_real_native_library.bin"
    binary.write_bytes(b"synthetic hash fixture, NEVER load or execute")
    return repo, binary


def synthetic_archive(root, case):
    folder = root / case
    folder.mkdir()
    raw = folder / "old_output"
    raw.mkdir()
    c = CASE[case]
    K, Y, X = (c[k] for k in ("nlev", "nlat", "nlon"))
    mu, w = np.polynomial.legendre.leggauss(Y)
    h = np.linspace(1.0, 0.0, K + 1)
    s = (h[:-1] + h[1:]) * 0.5
    shape = (K, Y, X)
    hshape = (Y, X)
    values = dict(
        bs_u=np.zeros(shape),
        bs_v=np.zeros(shape),
        bs_T=np.full(shape, 250.0),
        bs_ps_Pa=np.full(hshape, 100000.0),
        bs_q=np.zeros(shape),
        forcing_vor=np.zeros(shape),
        forcing_div=np.zeros(shape),
        forcing_T=np.full(shape, float(np.float32(1e-6))),
        forcing_dlnps=np.zeros(hshape),
        sigma=s,
        sigma_half=h,
        lat_north_to_south=np.rad2deg(np.arcsin(mu))[::-1],
        lon=np.arange(X) * 360.0 / X,
        gaussian_weights=w[::-1],
        radius_m=CONSTANTS["radius"],
        gravity_mps2=CONSTANTS["gravity"],
        cp=CONSTANTS["cp"],
        r_gas=CONSTANTS["r_gas"],
        omega_radps=CONSTANTS["omega"],
    )
    if case == "T42":
        thermal = 1 / (np.array([0.5] * 3 + [5.0] + [30.0] * 14 + [1.0, 0.5]) * 86400.0)
        extra = (1 + np.tanh((-8000 * np.log(s) + 8000 * np.log(s[-1])) / 7000)) / (30 * 86400.0)
        values.update(
            forcing_ps_Pa_s=np.zeros(hshape),
            rayleigh_vor_total_per_s=thermal + extra,
            rayleigh_div_total_per_s=thermal + extra,
            newtonian_T_per_s=thermal,
            dt_sec=c["dt_sec"],
            nsteps=c["nsteps"],
            hdiff_new_power=2,
            hdiff_efold_sec=c["hdiff_efold_sec"],
        )
    inputs = folder / "synthetic_inputs.npz"
    np.savez(inputs, **values)
    # Generate valid but wholly synthetic old primary records and an independent
    # canonical SI NPZ. Actual registration must compare both, not just hashes.
    ref = folder / "synthetic_reference.npz"
    sysin = folder / "synthetic_SYSIN"
    sysin.write_text("synthetic checksum fixture only\n")
    days, dt = c["days"], c["dt_sec"]
    primary = {
        key: values[key]
        for key in ("sigma", "sigma_half", "lat_north_to_south", "lon", "gaussian_weights")
    }
    counts = np.full(days, 86400 // dt, dtype=np.int64)
    counts[0] -= 1
    primary.update(
        day_sample_count=counts,
        day_duration_seconds=counts * dt,
        time_midpoint_seconds=(np.arange(days) + 0.5) * 86400,
    )
    for name, item, unit, levels, key, factor in (
        ("u", "U", "m/s", K, "u", 1.0),
        ("v", "V", "m/s", K, "v", 1.0),
        ("t", "T", "K", K, "T", 1.0),
        ("p", "PS", "mb", 1, "ps_Pa", 100.0),
    ):
        fields = []
        with (raw / name).open("wb") as f:
            for day in range(1, days + 1):
                a = np.full((levels, Y, X), np.float32(day / 7), dtype=np.float32)
                f.write(_gt3(item, unit, a, dt=dt, day=day))
                fields.append(
                    a.astype(np.float64)[0] * factor
                    if levels == 1
                    else a.astype(np.float64) * factor
                )
        primary[key] = np.stack(fields)
    np.savez_compressed(ref, **primary)
    return folder, raw, inputs, ref, sysin


def _record(payload):
    marker = struct.pack(">I", len(payload))
    return marker + payload + marker


def _gt3(item, unit, values, *, date="00000101 000000", dt=None, day=None):
    a = np.asarray(values, dtype=">f4")
    k, y, x = a.shape
    words = [""] * 64
    for i, v in {
        2: item,
        15: unit,
        26: date,
        28: f"GLON{x}",
        29: "1",
        30: str(x),
        31: f"GGLA{y}",
        32: "1",
        33: str(y),
        34: "SFC1" if k == 1 else f"CSIG{k}",
        35: "1",
        36: str(k),
        37: "UR4",
    }.items():
        words[i] = v
    if day is not None:
        words[25] = "HOUR"
        words[26] = stamp(day, 43200)
        words[27] = str(round((86400 - dt if day == 1 else 86400) / 3600))
        words[47] = stamp(day, 0)
        words[48] = stamp(day, 86400 - dt)
    h = "".join(w.ljust(16) for w in words).encode("ascii")
    return _record(h) + _record(a.tobytes())


def synthetic_dry_evidence(folder, raw, inputs, ref, sysin, case):
    # Structurally valid fabricated records solely for testing the evidence
    # validator. No actual old job, executable, or scientific claim.
    c = CASE[case]
    k, y, x, days, dt = (c[n] for n in ("nlev", "nlat", "nlon", "days", "dt_sec"))
    original = folder / "original_sysin"
    original.write_bytes(b" &nmfrc ffrc='forcing.grd', oper=f, nfcs=1 &end\n")
    sysin.write_bytes(original.read_bytes() + Q_HISTORY_LINE)
    paths = {name: folder / name for name in DRY_FILES}
    paths["original_sysin"] = original
    with np.load(inputs, allow_pickle=False) as z:
        basic = b"".join(
            _gt3(tag, unit, z[key] if key != "bs_ps_Pa" else z[key][None, ...] / 100)
            for tag, unit, key in (
                ("GAU", "m/s", "bs_u"),
                ("GAV", "m/s", "bs_v"),
                ("GAT", "K", "bs_T"),
                ("GAPS", "hPa", "bs_ps_Pa"),
                ("GAQ", "kg/kg", "bs_q"),
            )
        )
        if case == "T21":
            basic += _gt3("GAQL", "kg/kg", np.zeros((k, y, x)))
        paths["basic_gt3"].write_bytes(basic)
        with paths["forcing_grd"].open("wb") as f:
            for key in ("forcing_vor", "forcing_div", "forcing_T", "forcing_dlnps"):
                v = z[key] if key != "forcing_dlnps" else z[key][None, ...]
                for a in v:
                    f.write(_record(np.asarray(a, dtype=">f4").tobytes()))
    paths["input_manifest"].write_text(
        json.dumps(
            {
                "case": case,
                "nonthermal_forcing_exact_zero": True,
                "zero_humidity_records": ["GAQ"],
                "dry_sha256": {
                    "basic": digest(paths["basic_gt3"]),
                    "forcing": digest(paths["forcing_grd"]),
                    "sysin": digest(original),
                    "verified_inputs": digest(inputs),
                },
            }
        )
    )
    with paths["q_history"].open("wb") as f:
        for d in range(1, days + 1):
            f.write(_gt3("Q", "kg/kg", np.zeros((k, y, x)), dt=dt, day=d))
    terminal_date = "00000201 000000" if case == "T21" else "00000113 000000"
    with paths["terminal_restart"].open("wb") as f:
        for prefix in ("GA", "GB"):
            for tag, unit in (
                ("U", "m/s"),
                ("V", "m/s"),
                ("T", "K"),
                ("PS", "hPa"),
                ("Q", "kg/kg"),
            ):
                f.write(
                    _gt3(
                        prefix + tag,
                        unit,
                        np.zeros((1 if tag == "PS" else k, y, x)),
                        date=terminal_date,
                    )
                )
    steps = []
    for j in range(1, c["nsteps"] + 3):
        sec = max(0, j - 3) * dt
        day, rem = divmod(sec, 86400)
        hh, rem = divmod(rem, 3600)
        mm, ss = divmod(rem, 60)
        steps.append(f" *** STEP= {j} TIME=0000/01/{day + 1:02d}-{hh:02d}:{mm:02d}:{ss:02d}\n")
    paths["run_log"].write_text(
        "SYNTHETIC test fixture only: HUMIDITY: NOT APPLIED\n"
        + "".join(steps)
        + "CPU TIME SUMMARY\n"
    )
    paths["old_executable"].write_bytes(
        b"synthetic old executable checksum fixture only; never executed"
    )
    paths["old_build_config"].write_bytes(b"synthetic old build identity fixture only")
    pins = {n: digest(p) for n, p in paths.items() if n != "receipt"}
    counts = [86400 // dt - 1] + [86400 // dt] * (days - 1)
    r = {
        "status": "completed_strictly_dry_old_reference",
        "case": case,
        "actual_slurm_job_id": "123",
        "configuration": {
            name: c[name] for name in ("days", "dt_sec", "nlat", "nlon", "nlev", "truncation")
        },  # fake only, never used for CLI execution
        "verified_input_manifest_sha256": pins["input_manifest"],
        "actual_executed_sysin_sha256": digest(sysin),
        "dry_basic_sha256": pins["basic_gt3"],
        "forcing_sha256": pins["forcing_grd"],
        "verified_npz_sha256": digest(inputs),
        "reference_dry_oldlbm_sha256": digest(ref),
        "old_executable_sha256": pins["old_executable"],
        "old_build_config_sha256": pins["old_build_config"],
        "actual_model_exit_zero": True,
        "actual_stage_count": c["nsteps"] + 2,
        "actual_initial_q_zero_by_oper_false": True,
        "actual_q_forcing_omitted_classic_3K1": True,
        "artifacts": {
            name: {"sha256": pins[key]}
            for name, key in (
                ("run_evidence", "run_log"),
                ("original_sysin", "original_sysin"),
                ("basic_gt3", "basic_gt3"),
                ("forcing_grd", "forcing_grd"),
                ("q_history", "q_history"),
                ("terminal_restart", "terminal_restart"),
            )
        },
        "actual_private_q_zero_invariance_proof": {
            "all_values_exact_zero": True,
            "daily_records": days,
            "samples": days * k * y * x,
            "field_sha256": pins["q_history"],
        },
        "terminal_dry_restart_proof": {
            "file_sha256": pins["terminal_restart"],
            "fields": {
                tag: {
                    "exact_zero": True,
                    "elements": k * y * x,
                    "date": terminal_date,
                    "format": "UR4",
                }
                for tag in ("GAQ", "GBQ")
            },
        },
        "history_sample_counts": counts,
        "history_duration_seconds": [n * dt for n in counts],
        "primary_history_metadata": {v: {"sha256": digest(raw / v)} for v in contract.RAW_UNITS},
    }
    if case == "T42":
        r["configuration"]["nsteps"] = c["nsteps"]
    r["artifacts"].update(
        executable={"sha256": r["old_executable_sha256"]},
        build_config={"sha256": r["old_build_config_sha256"]},
    )
    paths["receipt"].write_text(json.dumps(r))
    return {n: {"path": str(p), "sha256": None} for n, p in paths.items()}


def expected_ledger_for(m):
    return {
        "schema": DRY_SCHEMA,
        "cases": {
            m["case"]: {
                "configuration": m["configuration"],
                "constants": m["constants"],
                "projection": m["projection"],
                "startup_modes": m["startup_modes"],
                "sha256": {
                    "verified_input_npz": m["verified_inputs"]["sha256"],
                    "historical_reference_npz": m["old_reference"]["sha256"],
                    "historical_sysin": m["old_sysin"]["sha256"],
                    "historical_gt3_fields": m["old_output"]["raw_sha256"],
                    "dry_reference_evidence": {
                        n: m["dry_reference"][n]["sha256"] for n in DRY_FILES
                    },
                },
            }
        },
    }


def main():
    prior = json.loads((HERE / "archive_provenance.json").read_text())
    for case in ("T21", "T42"):
        excluded = prior["cases"][case]["sha256"]
        rejects(
            lambda excluded=excluded: reject_known_excluded_archives(
                {"verified_inputs": excluded["verified_input_npz"]}
            ),
            "known prior non-dry input",
        )
        rejects(
            lambda excluded=excluded: reject_known_excluded_archives(
                {"old_raw_t": excluded["historical_gt3_fields"]["t"]}
            ),
            "known prior non-dry output",
        )
    with tempfile.TemporaryDirectory(prefix="public-legacy-synthetic-") as t:
        temp = Path(t).resolve()
        archive = temp / "synthetic_archive"
        archive.mkdir()
        repo, binary = make_fake_checkout(temp)
        for case in ("T21", "T42"):
            raw_json = (HERE / f"manifest_{case}.template.json").read_text()
            template = json.loads(raw_json)
            folder, raw, inputs, ref, sysin = synthetic_archive(archive, case)
            # Unit/provenance declarations must be intentionally reviewed.
            rejects(lambda: contract.validate_declarations(template), "unconfirmed template")  # noqa: B023
            m = copy.deepcopy(template)
            m["rights_and_provenance"].update(
                authorized_access=True,
                unit_schema_reviewed=True,
                case_configuration_reviewed=True,
                description="synthetic fixture only",
            )
            m["verified_inputs"]["path"] = str(inputs)
            m["old_reference"]["path"] = str(ref)
            m["old_sysin"]["path"] = str(sysin)
            m["old_output"]["directory"] = str(raw)
            m["native"]["path"] = str(binary)
            m["dry_reference"] = synthetic_dry_evidence(folder, raw, inputs, ref, sysin, case)
            r = register(m, archive, repo, "slurm")
            assert (  # noqa: S101
                r["registration"]["mode"] == "registered_local"
                and r["registration"]["reference_ledger_sha256"] is None
            )
            assert (  # noqa: S101
                m["registration"] is None and m["verified_inputs"]["sha256"] is None
            )  # nothing overwritten
            assert contract.verify_registration(r, archive, "slurm") == r["registration"]  # noqa: S101
            assert verify_source_lock(r["native"]) == repo  # noqa: S101
            assert len(ensure_inputs_locked(r)) == 8 + len(DRY_FILES)  # noqa: S101
            # A freshly rehashed canonical NPZ in native mb rather than Pa is
            # not eligible: actual raw/NPZ readback must agree for both cases.
            before_ref = ref.read_bytes()
            rp = Path(m["dry_reference"]["receipt"]["path"])
            before_receipt = rp.read_bytes()
            with np.load(ref, allow_pickle=False) as z:
                primary = {key: z[key] for key in z.files}
            try:
                primary["ps_Pa"] = primary["ps_Pa"] / 100
                np.savez_compressed(ref, **primary)
                rec = json.loads(before_receipt)
                rec["reference_dry_oldlbm_sha256"] = digest(ref)
                rp.write_text(json.dumps(rec))
                rejects(
                    lambda m=m: register(m, archive, repo, "slurm"),
                    "raw/NPZ pressure unit mismatch",
                )
            finally:
                ref.write_bytes(before_ref)
                rp.write_bytes(before_receipt)
            d = case_input(r, CASE[case])
            assert d["bs_T"].shape == (  # noqa: S101
                CASE[case]["nlev"],
                CASE[case]["nlat"],
                CASE[case]["nlon"],
            ) and not np.any(d["forcing_ps_Pa_s"])
            ledger = temp / f"synthetic-ledger-{case}.json"
            ledger.write_text(json.dumps(expected_ledger_for(r)))
            x = register(m, archive, repo, "slurm", ledger)
            assert (  # noqa: S101
                x["registration"]["mode"] == "exact_reference"
                and len(x["registration"]["reference_ledger_sha256"]) == 64
            )
            wrong = json.loads(ledger.read_text())
            wrong["cases"][case]["sha256"]["historical_sysin"] = "0" * 64
            wrong_schema = json.loads(ledger.read_text())
            wrong_schema["schema"] = "legacy-lbm-validation-provenance-1"
            ledger.write_text(json.dumps(wrong_schema))
            rejects(
                lambda m=m, ledger=ledger: register(m, archive, repo, "slurm", ledger),
                "non-dry exact ledger schema",
            )
            ledger.write_text(json.dumps(wrong))
            rejects(
                lambda: register(m, archive, repo, "slurm", ledger),  # noqa: B023
                "false exact-reference identity",
            )
            for mutate in (
                lambda a: a.pop("dry_reference"),
                lambda a: a["old_reference"].update(compare_raw=False),
                lambda a: a.update(schema_version=1),
                lambda a: a["verified_inputs"]["keys"].pop("bs_q"),
                lambda a: a["dry_reference"]["q_history"].update(sha256="0" * 64),
                lambda a: a["input_units"].update(bs_ps_Pa="hPa"),
                lambda a: a["coordinate_contract"].update(latitude_order="south_to_north"),
                lambda a: a["verified_inputs"].update(sha256="0" * 64),
                lambda a: a["old_reference"].update(path=str(binary)),
                lambda a: a["native"].update(git_tree="0" * 40),
                lambda a: a["rights_and_provenance"].update(authorized_access=False),
            ):
                bad = copy.deepcopy(m)
                mutate(bad)
                rejects(
                    lambda: register(bad, archive, repo, "slurm"),  # noqa: B023
                    "wrong units/axis/checksum/path/source/rights",
                )
            clock_log = Path(m["dry_reference"]["run_log"]["path"]).read_bytes()
            bad_clock = clock_log.replace(
                b"STEP= 1 TIME=0000/01/01-00:00:00", b"STEP= 1 TIME=0000/01/01-00:00:01", 1
            )
            assert bad_clock != clock_log  # noqa: S101
            rejects(
                lambda bad_clock=bad_clock, case=case: verify_step_log(
                    bad_clock, CASE[case]["days"], CASE[case]["dt_sec"]
                ),
                "wrong actual bootstrap clock",
            )
            bad_receipt = json.loads(Path(m["dry_reference"]["receipt"]["path"]).read_text())
            rp = Path(m["dry_reference"]["receipt"]["path"])
            original_receipt = rp.read_bytes()
            try:
                # Valid-looking arbitrary executable digest must not replace
                # the hash of the actual authorized local file.
                bad_receipt["old_executable_sha256"] = "0" * 64
                bad_receipt["artifacts"]["executable"]["sha256"] = "0" * 64
                rp.write_text(json.dumps(bad_receipt))
                rejects(
                    lambda m=m: register(m, archive, repo, "slurm"), "forged executable receipt"
                )
            finally:
                rp.write_bytes(original_receipt)
            # Input arrays must actually contain exact-zero Q (not simply a
            # missing array, or a number that converts to zero in float64).
            original_npz = inputs.read_bytes()
            with np.load(inputs, allow_pickle=False) as z:
                saved = {name: z[name] for name in z.files}
            for missing in (True, False):
                values = dict(saved)
                if missing:
                    values.pop("bs_q")
                else:
                    values["bs_q"] = saved["bs_q"].copy()
                    values["bs_q"].flat[0] = 1e-20
                try:
                    np.savez(inputs, **values)
                    evidence_paths = {n: Path(v["path"]) for n, v in m["dry_reference"].items()}
                    rejects(
                        lambda evidence_paths=evidence_paths, m=m, case=case: (
                            verify_basic_and_forcing(evidence_paths, m, CASE[case])
                        ),
                        "missing/nonzero basic Q payload",
                    )
                finally:
                    inputs.write_bytes(original_npz)
            # Matched raw/NPZ data cannot disguise all-zero or missing-sentinel heat.
            force_path = Path(m["dry_reference"]["forcing_grd"]["path"])
            old_force = force_path.read_bytes()
            cfg = CASE[case]
            rec_bytes = cfg["nlat"] * cfg["nlon"] * 4 + 8
            for heat_scalar in (0.0, -999.0):
                values = dict(saved)
                values["forcing_T"] = np.full_like(saved["forcing_T"], heat_scalar)
                a = bytearray(old_force)
                for j in range(2 * cfg["nlev"], 3 * cfg["nlev"]):
                    a[j * rec_bytes : (j + 1) * rec_bytes] = _record(
                        np.asarray(values["forcing_T"][j - 2 * cfg["nlev"]], dtype=">f4").tobytes()
                    )
                try:
                    force_path.write_bytes(a)
                    np.savez(inputs, **values)
                    evidence_paths = {n: Path(v["path"]) for n, v in m["dry_reference"].items()}
                    rejects(
                        lambda evidence_paths=evidence_paths, m=m, case=case: (
                            verify_basic_and_forcing(evidence_paths, m, CASE[case])
                        ),
                        "zero or missing-sentinel heating",
                    )
                finally:
                    force_path.write_bytes(old_force)
                    inputs.write_bytes(original_npz)
            # Do not merely detect a stale file checksum: refresh the unregistered
            # paths and the synthetic receipt's matching hashes, then reject
            # actual nonzero/extra data by parsing their contents.
            for name in ("basic_gt3", "q_history", "terminal_restart", "forcing_grd"):
                path = Path(m["dry_reference"][name]["path"])
                rp = Path(m["dry_reference"]["receipt"]["path"])
                original, original_receipt = path.read_bytes(), rp.read_bytes()
                data = bytearray(original)
                if name == "forcing_grd":
                    data += _record(
                        np.zeros((CASE[case]["nlat"], CASE[case]["nlon"]), dtype=">f4").tobytes()
                    )
                else:
                    item = (
                        b"GAQ" if name in ("basic_gt3", "terminal_restart") else b"Q               "
                    )
                    # Locate the exact GT3 header ITEM word, not arbitrary data.
                    offset = 0
                    while offset < len(data):
                        hlen = struct.unpack_from(">I", data, offset)[0]
                        start = offset + 4
                        tag = bytes(data[start + 32 : start + 48]).strip()
                        payload = offset + hlen + 8
                        n = struct.unpack_from(">I", data, payload)[0]
                        if tag == item.strip():
                            data[payload + 4 : payload + 8] = struct.pack(">f", 1e-4)
                            break
                        offset = payload + n + 8
                    else:
                        raise AssertionError("synthetic Q record missing")
                try:
                    path.write_bytes(data)
                    rec = json.loads(original_receipt)
                    hh = digest(path)
                    rec["artifacts"][name]["sha256"] = hh
                    if name == "basic_gt3":
                        rec["dry_basic_sha256"] = hh
                    elif name == "forcing_grd":
                        rec["forcing_sha256"] = hh
                    elif name == "q_history":
                        rec["actual_private_q_zero_invariance_proof"]["field_sha256"] = hh
                    else:
                        rec["terminal_dry_restart_proof"]["file_sha256"] = hh
                    rp.write_text(json.dumps(rec))
                    rejects(lambda: register(m, archive, repo, "slurm"), f"actual non-dry {name}")  # noqa: B023
                finally:
                    path.write_bytes(original)
                    rp.write_bytes(original_receipt)
            if hasattr(os, "symlink"):
                p = raw / "u"
                backup = p.read_bytes()
                p.unlink()
                try:
                    p.symlink_to(binary)
                except OSError:
                    p.write_bytes(backup)
                else:
                    rejects(lambda: register(m, archive, repo, "slurm"), "raw file symlink")  # noqa: B023
                    p.unlink()
                    p.write_bytes(backup)
            rejects(
                lambda: contract.output_location(folder / "new_results", archive, mode="slurm"),  # noqa: B023
                "output inside archive",
            )
            assert (  # noqa: S101
                contract.output_location(temp / "new-results", archive, mode="slurm")
                == temp / "new-results"
            )
            print(
                case,
                "synthetic registration/dry GT3 proof/unit/schema/path/pin and input-array validation PASS (no actual archive/native)",  # noqa: E501
            )
        # The old scientific code itself separately checks actual modeled
        # clocks, tiny GT3 fixture and forcing mean gates using synthetic data.
    print("Public legacy template checks passed; no model call, no real historical data.")


if __name__ == "__main__":
    main()
