"""Verify the private zero-water evidence for a dry historical reference.

No humidity state, transport, or forecast capability is introduced. The
historical program is never executed here. A reviewed run receipt is necessary,
but declarations alone are insufficient: the actual basic state, classic
forcing, daily zero-water diagnostic and terminal restart are parsed and
matched to the pinned inputs and output receipt. This is evidence validation,
not authentication of an arbitrary third-party job or executable.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np

DRY_SCHEMA = "legacy-lbm-dry-reference-provenance-2"
DRY_FILES = (
    "basic_gt3",
    "forcing_grd",
    "input_manifest",
    "original_sysin",
    "q_history",
    "terminal_restart",
    "run_log",
    "old_executable",
    "old_build_config",
    "receipt",
)
Q_HISTORY_LINE = b" &nmhist item='Q', file='q', tintv=1, tavrg=1, tunit='DAY' &end\n"


def require(ok, message):
    if not ok:
        raise ValueError("dry reference: " + message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hash_value(value):
    require(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
        "missing or invalid SHA-256",
    )
    return value


def record(f, size, *, eof=False):
    marker = f.read(4)
    if eof and not marker:
        return None
    require(
        len(marker) == 4 and struct.unpack(">I", marker)[0] == size, "wrong Fortran record marker"
    )
    data = f.read(size)
    require(len(data) == size and f.read(4) == marker, "truncated/mismatched record")
    return data


def header(f, *, eof=False):
    raw = record(f, 1024, eof=eof)
    if raw is None:
        return None
    return [raw[i : i + 16].decode("ascii").strip() for i in range(0, 1024, 16)]


def field(f, h, k, y, x, unit, *, restart=False):
    require(
        h[15] in unit and h[37] in (("UR4", "UR8") if restart else ("UR4",)),
        f"{h[2]} wrong units or encoding",
    )
    expected = [
        f"GLON{x}",
        "1",
        str(x),
        f"GGLA{y}",
        "1",
        str(y),
        "SFC1" if k == 1 else f"CSIG{k}",
        "1",
        str(k),
    ]
    require(h[28:37] == expected, f"{h[2]} does not match reviewed axes")
    dtype = np.dtype(">f4" if h[37] == "UR4" else ">f8")
    a = np.frombuffer(record(f, k * y * x * dtype.itemsize), dtype=dtype).reshape(k, y, x)
    require(np.isfinite(a).all() and not np.any(a == -999), f"{h[2]} invalid data")
    return a


def zero(a, shape, label):
    # Test original stored values, not a cast that could underflow to zero.
    require(
        a.dtype.kind in "iuf" and a.shape == shape and np.isfinite(a).all() and not np.any(a != 0),
        f"{label} is not explicitly exact zero with correct shape",
    )


def verify_basic_and_forcing(paths, m, c):
    k, y, x = (c[n] for n in ("nlev", "nlat", "nlon"))
    shape = (k, y, x)
    mapping = m["verified_inputs"]["keys"]
    require("bs_q" in mapping, "missing audited basic Q; absence is not zero")
    with (
        np.load(m["verified_inputs"]["path"], allow_pickle=False) as z,
        paths["basic_gt3"].open("rb") as f,
    ):
        require(mapping["bs_q"] in z.files, "missing verified input Q array")
        zero(z[mapping["bs_q"]], shape, "verified basic Q")
        # The original T21 wind headers used '1/s' even though verified old
        # initial fields are winds in m/s. Accept that specific legacy label;
        # no unit conversion or re-interpretation is applied.
        wu = ("m/s", "1/s") if m["case"] == "T21" else ("m/s",)
        for item, key, levels, units in (
            ("GAU", "bs_u", k, wu),
            ("GAV", "bs_v", k, wu),
            ("GAT", "bs_T", k, ("K",)),
            ("GAPS", "bs_ps_Pa", 1, ("hPa", "mb")),
            ("GAQ", "bs_q", k, ("kg/kg",)),
        ):
            h = header(f)
            require(h[2] == item, "unexpected basic GT3 field order")
            a = field(f, h, levels, y, x, units).astype(np.float64)
            if key == "bs_ps_Pa":
                a = a[0] * 100.0
            require(np.array_equal(a, z[mapping[key]]), f"basic GT3 and verified NPZ differ: {key}")
        h = header(f, eof=True)
        if h is not None:
            require(h[2] == "GAQL", "unexpected extra basic-state field")
            zero(field(f, h, k, y, x, ("kg/kg",)), shape, "basic liquid-water diagnostic")
            require(header(f, eof=True) is None, "unexpected trailing basic GT3 fields")
        # A classic forcing file contains exactly 3K+1 raw records; a Q
        # record is not a permitted optional forcing. Match actual U/V/T/pi
        # contents against the same verified arrays, including heat units.
        with paths["forcing_grd"].open("rb") as force:
            for key, levels in (
                ("forcing_vor", k),
                ("forcing_div", k),
                ("forcing_T", k),
                ("forcing_dlnps", 1),
            ):
                a = np.stack(
                    [
                        np.frombuffer(record(force, y * x * 4), dtype=">f4").reshape(y, x)
                        for _ in range(levels)
                    ]
                ).astype(np.float64)
                if levels == 1:
                    a = a[0]
                require(
                    np.isfinite(a).all()
                    and not np.any(a == -999.0)
                    and np.array_equal(a, z[mapping[key]]),
                    f"raw classic forcing and verified NPZ differ: {key}",
                )
                if key != "forcing_T":
                    require(not np.any(a), f"{key} is not zero in heating-only forcing")
                else:
                    require(np.any(a), "fixed heating-only experiment requires nonzero heating")
            require(not force.read(1), "extra classic forcing record (including Q) is forbidden")


def reject_known_excluded_archives(proof):
    """Never relabel any checksum-identified old non-dry primary artifact."""
    historical = json.loads(Path(__file__).with_name("archive_provenance.json").read_text())
    excluded = set()
    for entry in historical["cases"].values():
        h = entry["sha256"]
        excluded.update((h["verified_input_npz"], h["historical_reference_npz"]))
        excluded.update(h["historical_gt3_fields"].values())
    require(
        not excluded.intersection(proof.values()),
        "checksum-identified prior non-dry archive is excluded",
    )


def verify_step_log(log, days, dt):
    """Observe the actual two unclocked bootstrap and nominal old advances."""
    pattern = rb"^\s*\*\*\* STEP=\s*(\d+)\s+TIME=(\d{4}/\d{2}/\d{2}-\d{2}:\d{2}:\d{2})\s*$"
    rows = re.findall(pattern, log, flags=re.M)
    nsteps = days * (86400 // dt)
    require(
        len(rows) == nsteps + 2 and b"CPU TIME SUMMARY" in log.upper(),
        "actual old step count or completion marker absent",
    )
    for j, (num, stamp) in enumerate(rows, 1):
        sec = max(0, j - 3) * dt
        day, rem = divmod(sec, 86400)
        hh, rem = divmod(rem, 3600)
        mm, ss = divmod(rem, 60)
        expected = f"0000/01/{day + 1:02d}-{hh:02d}:{mm:02d}:{ss:02d}".encode("ascii")
        require(int(num) == j and stamp == expected, "actual historical startup/step clock differs")


def verify_dry_reference(m, c, proof, gt3_stream):
    reject_known_excluded_archives(proof)
    section = m.get("dry_reference")
    require(
        isinstance(section, dict) and set(section) == set(DRY_FILES),
        "actual dry archive evidence required; historical ledgers are not valid",
    )
    paths, pins = {}, {}
    for name in DRY_FILES:
        entry = section[name]
        require(
            isinstance(entry, dict) and set(entry) == {"path", "sha256"},
            f"invalid {name} declaration",
        )
        p = Path(entry["path"]) if isinstance(entry["path"], str) else Path()
        require(p.is_absolute() and p.is_file(), f"missing {name} file")
        paths[name] = p
        pins[name] = hash_value(entry["sha256"])
        require(digest(p) == pins[name], f"{name} checksum mismatch")
    k, y, x, days, dt = (c[n] for n in ("nlev", "nlat", "nlon", "days", "dt_sec"))
    verify_basic_and_forcing(paths, m, c)
    # The actual old run must use zero initial disturbances, classic
    # heating-only input, unchanged primary output declarations and exactly
    # one added Q-only validation history field. This is not a wet option.
    orig = paths["original_sysin"].read_bytes()
    actual = Path(m["old_sysin"]["path"]).read_bytes()
    require(
        actual == orig + Q_HISTORY_LINE,
        "executed SYSIN must differ only by the prescribed zero-Q diagnostic",
    )
    nml = re.findall(rb"&nmfrc\b([^&]*)", orig, flags=re.I)
    require(
        len(nml) == 1
        and re.search(rb"\boper\s*=\s*(?:f|\.false\.)\s*[,\s]", nml[0] + b" ", flags=re.I),
        "original SYSIN must disable initial perturbation file",
    )
    log = paths["run_log"].read_bytes()
    require(
        b"HUMIDITY: NOT APPLIED" in log.upper(), "actual classic log lacks no-Q-forcing observation"
    )
    verify_step_log(log, days, dt)
    with paths["q_history"].open("rb") as f:
        q = gt3_stream(f, "Q", "kg/kg", k, y, x, dt, days)
    zero(q, (days, k, y, x), "historical daily Q diagnostics")
    # Validate terminal previous/current states independently, with their
    # exact old restart dates (30-day Jan calendar in the T21 run).
    terminal_date = "00000201 000000" if m["case"] == "T21" else "00000113 000000"
    fields = {}
    with paths["terminal_restart"].open("rb") as f:
        while (h := header(f, eof=True)) is not None:
            tag = h[2]
            require(
                tag in {f"{p}{v}" for p in ("GA", "GB") for v in ("U", "V", "T", "PS", "Q", "QL")},
                "unexpected terminal restart field",
            )
            levels = 1 if tag.endswith("PS") else k
            units = (
                ("kg/kg",)
                if tag.endswith(("Q", "QL"))
                else (("hPa", "mb") if levels == 1 else (("K",) if tag.endswith("T") else ("m/s",)))
            )
            a = field(f, h, levels, y, x, units, restart=True)
            require(h[26] == terminal_date, "unexpected terminal restart date")
            require(tag not in fields, "duplicate terminal restart field")
            fields[tag] = {"date": h[26], "format": h[37], "elements": int(a.size)}
            if tag.endswith(("Q", "QL")):
                zero(a, (k, y, x), f"terminal {tag}")
                fields[tag]["exact_zero"] = True
    required = {f"{p}{v}" for p in ("GA", "GB") for v in ("U", "V", "T", "PS", "Q")}
    require(
        set(fields) in (required, required | {"GAQL", "GBQL"}),
        "complete terminal GA/GB restart fields required, including GAQ/GBQ and any liquid pair",
    )
    # Evidence documents bind the validated artifacts to the actual old run
    # and recorded executable/build identities. They cannot substitute for
    # the exact zero fields and input/forcing byte readback above.
    inp = json.loads(paths["input_manifest"].read_text())
    require(
        isinstance(inp, dict)
        and inp.get("case") == m["case"]
        and inp.get("nonthermal_forcing_exact_zero") is True,
        "incorrect dry input audit",
    )
    audited = inp.get("dry_sha256")
    require(
        isinstance(audited, dict)
        and {
            pins["basic_gt3"],
            pins["forcing_grd"],
            pins["original_sysin"],
            proof["verified_inputs"],
        }
        <= set(audited.values()),
        "dry input audit is not bound to actual files",
    )
    require("GAQ" in inp.get("zero_humidity_records", ()), "dry input audit lacks GAQ observation")
    r = json.loads(paths["receipt"].read_text())
    require(
        isinstance(r, dict)
        and r.get("status") == "completed_strictly_dry_old_reference"
        and str(r.get("case", "")).startswith(m["case"]),
        "no completed matching dry reference run receipt",
    )
    require(
        re.fullmatch(r"[1-9][0-9]*", str(r.get("actual_slurm_job_id", ""))) is not None,
        "old run job id missing",
    )
    require(
        r.get("old_executable_sha256") == pins["old_executable"]
        and r.get("old_build_config_sha256") == pins["old_build_config"],
        "old executable/build audit checksum mismatch",
    )
    require(r.get("actual_model_exit_zero") is True, "receipt lacks actual successful old exit")
    require(
        r.get("actual_stage_count") == days * (86400 // dt) + 2,
        "receipt actual stage count differs",
    )
    expected_config = {
        name: c[name] for name in ("days", "dt_sec", "nlat", "nlon", "nlev", "truncation")
    }
    require(
        r.get("configuration")
        in (expected_config, {**expected_config, "nsteps": days * (86400 // dt)}),
        "old run configuration differs",
    )
    require(
        r.get("actual_initial_q_zero_by_oper_false") is True
        and r.get("actual_q_forcing_omitted_classic_3K1") is True,
        "old classic initialization/forcing source audit missing",
    )
    expected = {
        "verified_input_manifest_sha256": pins["input_manifest"],
        "actual_executed_sysin_sha256": proof["old_sysin"],
        "dry_basic_sha256": pins["basic_gt3"],
        "forcing_sha256": pins["forcing_grd"],
        "verified_npz_sha256": proof["verified_inputs"],
        "reference_dry_oldlbm_sha256": proof["old_reference"],
    }
    require(
        all(r.get(key) == value for key, value in expected.items()),
        "receipt is not bound to actual basic/forcing/input/reference/SYSIN",
    )
    artifacts = r.get("artifacts", {})
    for name, value in (
        ("run_evidence", pins["run_log"]),
        ("original_sysin", pins["original_sysin"]),
        ("basic_gt3", pins["basic_gt3"]),
        ("forcing_grd", pins["forcing_grd"]),
        ("q_history", pins["q_history"]),
        ("terminal_restart", pins["terminal_restart"]),
        ("executable", r["old_executable_sha256"]),
        ("build_config", r["old_build_config_sha256"]),
    ):
        require(
            artifacts.get(name, {}).get("sha256") == value,
            f"receipt artifact identity differs: {name}",
        )
    qproof = r.get("actual_private_q_zero_invariance_proof", {})
    require(
        qproof.get("all_values_exact_zero") is True
        and qproof.get("daily_records") == days
        and qproof.get("samples") == int(q.size)
        and qproof.get("field_sha256") == pins["q_history"],
        "receipt Q diagnostic provenance differs",
    )
    restart = r.get("terminal_dry_restart_proof", {})
    require(
        restart.get("file_sha256") == pins["terminal_restart"]
        and restart.get("fields")
        == {tag: value for tag, value in fields.items() if tag.endswith(("Q", "QL"))},
        "receipt terminal Q provenance differs",
    )
    count = [86400 // dt - 1] + [86400 // dt] * (days - 1)
    require(
        r.get("history_sample_counts") == count
        and r.get("history_duration_seconds") == [n * dt for n in count],
        "receipt historical sampling differs",
    )
    hist = r.get("primary_history_metadata", {})
    require(
        all(hist.get(v, {}).get("sha256") == proof["old_raw_" + v] for v in ("u", "v", "t", "p")),
        "receipt does not belong to the primary old output files",
    )
    return {"dry_" + name: value for name, value in pins.items()}
