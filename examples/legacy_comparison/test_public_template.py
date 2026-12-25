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
import subprocess
import tempfile
from pathlib import Path

import manifest_contract as contract
import numpy as np
from legacy_compare import CASE, CONSTANTS, case_input, ensure_inputs_locked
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
        forcing_vor=np.zeros(shape),
        forcing_div=np.zeros(shape),
        forcing_T=np.full(shape, 1e-6),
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
    # These are hash fixtures only. They are not claimed to be valid GT3
    # or historical SYSIN/response data; actual GT3 format tests live in the
    # byte-identical scientific driver self-test.
    ref = folder / "synthetic_reference.npz"
    np.savez(ref, placeholder=np.zeros(1))
    sysin = folder / "synthetic_SYSIN"
    sysin.write_text("synthetic only, not an old model input\n")
    for name in contract.RAW_UNITS:
        (raw / name).write_text("fake checksum only " + name)
    return folder, raw, inputs, ref, sysin


def expected_ledger_for(m):
    return {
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
                },
            }
        }
    }


def main():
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
            assert len(ensure_inputs_locked(r)) == 8  # noqa: S101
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
            ledger.write_text(json.dumps(wrong))
            rejects(
                lambda: register(m, archive, repo, "slurm", ledger),  # noqa: B023
                "false exact-reference identity",
            )
            for mutate in (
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
                "synthetic registration/unit/schema/path/pin and input-array validation PASS (no actual GT3/archive/native)",  # noqa: E501
            )
        # The old scientific code itself separately checks actual modeled
        # clocks, tiny GT3 fixture and forcing mean gates using synthetic data.
    print("Public legacy template checks passed; no model call, no real historical data.")


if __name__ == "__main__":
    main()
