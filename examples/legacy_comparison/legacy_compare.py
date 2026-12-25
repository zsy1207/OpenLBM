# Fixed git/findmnt commands use the user-prepared trusted environment; no shell.
# ruff: noqa: S607
"""Locked, same-input old-LBM / OpenLBM response comparison.

Use only authorized, locally available copies of the historical input/output archive.
Do not compute on a shared-cluster login node. This is a fixed-case public template,
not a distributor of historical LBM source or data.
Only --self-test is unrestricted. Preflight and execution require authorized
Slurm allocation or an explicitly selected real WSL2 single-CPU session on
verified local archive copies, and immutable archive/native/source hashes.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import io
import json
import math
import os
import re
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import manifest_contract as public_contract
import numpy as np
from dry_reference import verify_dry_reference

CASE = {
    "T21": dict(
        truncation=21,
        nlev=20,
        nlat=32,
        nlon=64,
        dt_sec=2400,
        nsteps=1080,
        days=30,
        hdiff_efold_sec=43200.0,
    ),
    "T42": dict(
        truncation=42,
        nlev=20,
        nlat=64,
        nlon=128,
        dt_sec=1200,
        nsteps=864,
        days=12,
        hdiff_efold_sec=7197.12,
    ),
}
CONSTANTS = dict(
    radius=6370000.0,
    gravity=9.800000190734863,
    r_gas=287.040008544921875,
    cp=1004.5999755859375,
    omega=2 * math.pi / 86400,
    p_ref=100000.0,
)
ARRAY_KEYS = (
    "bs_u",
    "bs_v",
    "bs_T",
    "bs_ps_Pa",
    "forcing_vor",
    "forcing_div",
    "forcing_T",
    "forcing_dlnps",
    "forcing_ps_Pa_s",
    "sigma",
    "sigma_half",
    "lat_north_to_south",
    "lon",
    "gaussian_weights",
    "rayleigh_vor_total_per_s",
    "rayleigh_div_total_per_s",
    "newtonian_T_per_s",
)
OPTIONAL_SCALARS = {
    "radius_m": "radius",
    "gravity_mps2": "gravity",
    "r_gas": "r_gas",
    "cp": "cp",
    "omega_radps": "omega",
    "dt_sec": "dt_sec",
    "nsteps": "nsteps",
    "hdiff_new_power": "hdiff_order",
    "hdiff_efold_sec": "hdiff_efold_sec",
}
OLD_FIELDS = {"u": ("U", "m/s"), "v": ("V", "m/s"), "t": ("T", "K"), "p": ("PS", "mb")}
PTR = ct.POINTER(ct.c_double)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha_value(s, label, length=64):
    require(
        isinstance(s, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", s),
        f"missing/malformed pinned hash for {label}",
    )
    return s


def absolute_path(p, label):
    require(isinstance(p, str) and Path(p).is_absolute(), f"{label} path must be absolute")
    return Path(p)


def verified(path, want, label):
    p = absolute_path(path, label)
    want = sha_value(want, label)
    require(p.is_file(), f"missing {label}")
    actual = digest(p)
    require(actual == want, f"{label} SHA256 mismatch")
    return actual


def load_json(path):
    def pairs(seq):
        out = {}
        for k, v in seq:
            require(k not in out, f"duplicate manifest key {k}")
            out[k] = v
        return out

    return json.loads(
        Path(path).read_text(),
        object_pairs_hook=pairs,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"nonfinite JSON token {x}")),
    )


def allocation_guard(nthreads, mode="slurm"):
    if mode == "slurm":
        require(
            os.environ.get("ALLOW_LAB_EXECUTION") == "1", "explicit lab execution approval absent"
        )
        require(
            os.environ.get("SLURM_JOB_ID") and os.environ.get("SLURMD_NODENAME"),
            "Slurm allocation required",
        )
        require(
            not socket.gethostname().lower().split(".")[0].startswith("login"),
            "no login-node access",
        )
        limit = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
        require(
            isinstance(nthreads, int)
            and not isinstance(nthreads, bool)
            and 1 <= nthreads <= min(4, limit),
            "thread count must fit allocated CPUs, 1..4",
        )
        return dict(
            execution_mode="slurm",
            kernel_release=os.uname().release if hasattr(os, "uname") else None,
            cpu_affinity=sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None,
        )
    require(mode == "wsl", "unknown execution mode")
    require(os.environ.get("ALLOW_WSL_EXECUTION") == "1", "explicit WSL execution approval absent")
    require(sys.platform.startswith("linux"), "WSL2 requires actual Linux userspace")
    release = Path("/proc/sys/kernel/osrelease").read_text().strip()
    require(
        "microsoft" in release.lower() and "wsl2" in release.lower(), "actual WSL2 kernel required"
    )
    require(
        not any(
            os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURMD_NODENAME", "SLURM_CPUS_PER_TASK")
        ),
        "WSL mode must not carry Slurm allocation variables",
    )
    require(
        isinstance(nthreads, int)
        and not isinstance(nthreads, bool)
        and nthreads == 1
        and os.environ.get("OPENLBM_WSL_THREADS") == "1",
        "WSL execution requires exactly one requested CPU",
    )
    require(hasattr(os, "sched_getaffinity"), "CPU affinity proof required")
    cpus = sorted(os.sched_getaffinity(0))
    require(len(cpus) == 1, "WSL execution must be taskset-bound to one CPU")
    for key in (
        "OMP_NUM_THREADS",
        "OMP_THREAD_LIMIT",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        require(os.environ.get(key) == "1", f"WSL execution requires {key}=1")
    require(
        os.environ.get("OMP_DYNAMIC", "").upper() == "FALSE",
        "WSL execution requires OMP_DYNAMIC=FALSE",
    )
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    require(
        soft == hard == 2 * (1 << 30),
        "WSL execution requires a 2 GiB per-process address-space cap",
    )
    return dict(
        execution_mode="wsl",
        kernel_release=release,
        cpu_affinity=cpus,
        address_space_limit_bytes=soft,
    )


def verify_wsl_runtime(native):
    records = native.get("runtime_objects")
    require(
        isinstance(records, dict)
        and set(records) == {"libstdc++.so.6", "libgcc_s.so.1", "libgomp.so.1"},
        "WSL runtime object lock required",
    )
    expected_env = native.get("runtime_env")
    require(
        isinstance(expected_env, dict)
        and set(expected_env) == {"LD_LIBRARY_PATH", "LD_PRELOAD", "MKL_THREADING_LAYER"},
        "explicit WSL runtime environment lock required",
    )
    require(
        all(os.environ.get(k, "") == v for k, v in expected_env.items()),
        "actual WSL runtime environment differs",
    )
    preload = expected_env["LD_PRELOAD"]
    require(
        not preload
        or (
            Path(preload).is_absolute()
            and not any(c in preload for c in " :\t\r\n")
            and Path(preload).resolve(strict=True)
            == Path(records["libgomp.so.1"]["path"]).resolve(strict=True)
            and Path(preload).resolve().name.startswith("libgomp")
        ),
        "preload must be the single locked GNU runtime, or empty",
    )
    require(
        expected_env["MKL_THREADING_LAYER"] in ("", "GNU"),
        "unsupported per-process MKL threading layer",
    )
    paths = set()
    for row in Path("/proc/self/maps").read_text().splitlines():
        parts = row.split(maxsplit=5)
        if len(parts) == 6 and parts[-1].startswith("/") and not parts[-1].endswith(" (deleted)"):
            paths.add(Path(parts[-1]).resolve())
    expected = absolute_path(native["path"], "native library").resolve(strict=True)
    require(expected in paths, "actual native library not loaded from locked path")
    observed = {}
    for name, record in records.items():
        path = absolute_path(record["path"], name).resolve(strict=True)
        require(path in paths, f"actual runtime object not loaded: {name}")
        actual = verified(str(path), record["sha256"], name)
        observed[name] = {"path": str(path), "sha256": actual}
    omp = {p for p in paths if p.name.lower().startswith(("libgomp", "libomp", "libiomp"))}
    expected_omp = Path(observed["libgomp.so.1"]["path"])
    require(
        omp == {expected_omp},
        "expected one locked OpenMP runtime; actual " + str(sorted(map(str, omp))),
    )
    return {
        "native_loaded_path": str(expected),
        "runtime_objects": observed,
        "openmp_modules": [str(expected_omp)],
        "runtime_env": expected_env,
    }


def sidecar_entries(path, want):
    verified(path, want, "checksum sidecar")
    rows = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r"([0-9A-Fa-f]{64})\s+[* ]?(.+)", line.strip())
        require(m is not None, "malformed SHA256 sidecar")
        name = Path(m.group(2)).name
        require(name not in rows, f"ambiguous repeated checksum for {name}")
        rows[name] = m.group(1).lower()
    return rows


def case_manifest(m):
    require(
        m.get("schema_version") == 2,
        "require a new dry-only manifest; historical non-dry ledgers are excluded",
    )
    key = m.get("case")
    require(key in CASE, "unknown fixed legacy case")
    c = CASE[key]
    require(
        m.get("configuration")
        == {
            **c,
            "hdiff_order": 2,
            "vertical_scheme": 0,
            "hdiff_momentum_mode": 0,
            "pi_damping": 0.0,
        },
        "fixed case configuration differs",
    )
    require(m.get("constants") == CONSTANTS, "fixed physical constants differ")
    require(m.get("startup_modes") == ["clock_matched", "zero_clock"], "startup policy differs")
    require(
        m.get("projection") == {"basic_state": "raw", "wind_tendency_mean": "remove_n0_audit"},
        "fixed projection policy differs",
    )
    return c


def ensure_inputs_locked(m):
    iv = m["verified_inputs"]
    proof = {}
    proof["verified_inputs"] = verified(iv["path"], iv["sha256"], "verified inputs")
    if iv.get("sha256_sidecar"):
        entries = sidecar_entries(iv["sha256_sidecar"], iv["sidecar_sha256"])
        require(
            entries.get(Path(iv["path"]).name) == proof["verified_inputs"],
            "archived input sidecar disagrees",
        )
        proof["verified_sidecar"] = iv["sidecar_sha256"]
    old = m["old_reference"]
    proof["old_reference"] = verified(old["path"], old["sha256"], "old reference")
    sysin = m["old_sysin"]
    proof["old_sysin"] = verified(sysin["path"], sysin["sha256"], "archived SYSIN")
    output = m["old_output"]
    directory = absolute_path(output["directory"], "old output")
    raws = output.get("raw_sha256") or {}
    entries = {}
    if output.get("sha256_sidecar"):
        entries = sidecar_entries(output["sha256_sidecar"], output["sidecar_sha256"])
        proof["raw_sidecar"] = output["sidecar_sha256"]
    for f in OLD_FIELDS:
        want = raws.get(f) or entries.get(f)
        if raws.get(f) and entries:
            require(raws[f] == entries.get(f), f"literal/sidecar disagree for {f}")
        proof["old_raw_" + f] = verified(str(directory / f), want, "old raw " + f)
    evidence = m.get("old_wind_mean_evidence")
    if evidence:
        require(
            evidence.get("excluded_n0") is True
            and isinstance(evidence.get("reviewed_provenance"), str)
            and evidence["reviewed_provenance"].strip(),
            "malformed old n0 exclusion evidence",
        )
        proof["old_wind_mean_evidence"] = verified(
            evidence.get("path"), evidence.get("sha256"), "old n0 exclusion evidence"
        )
    native = m["native"]
    proof["native"] = verified(native["path"], native["sha256"], "native")
    # Binding/source provenance checks remain independent of the Slurm wrapper.
    sha_value(native["git_sha"], "final git commit", 40)
    sha_value(native["python_core_sha256"], "Python core")
    proof.update(verify_dry_reference(m, case_manifest(m), proof, gt3_stream))
    return proof


def finite(x, label, shape=None):
    a = np.asarray(x, dtype=np.float64)
    require(a.size > 0 and np.isfinite(a).all(), f"{label} nonfinite or empty")
    if shape is not None:
        require(a.shape == shape, f"{label} shape {a.shape} != {shape}")
    return np.ascontiguousarray(a)


def case_input(m, c):
    mapping = m["verified_inputs"].get("keys")
    damping_keys = ARRAY_KEYS[-3:]
    required = set(ARRAY_KEYS[:-3])
    if m["case"] == "T21":
        required.remove(
            "forcing_ps_Pa_s"
        )  # verified T21 archive lacks this redundant derived field
    require(
        isinstance(mapping, dict) and required <= mapping.keys(),
        "require explicit reviewed mapping of physical input arrays",
    )
    if any(k in mapping for k in damping_keys):
        require(
            all(k in mapping for k in damping_keys), "damping mapping must contain all total arrays"
        )
    else:
        require(
            m.get("damping_profile_source")
            == "reviewed legacy SYSIN + NMHDIF source formula; validate archive totals if present",
            "unverified omission of archived damping arrays",
        )
    require(
        all(isinstance(v, str) and v for v in mapping.values()), "unresolved input archive schema"
    )
    require(len(set(mapping.values())) == len(mapping), "input key mapping is ambiguous")
    d = {}
    with np.load(m["verified_inputs"]["path"], allow_pickle=False) as f:
        require(
            all(v in f.files for v in mapping.values()),
            "pinned input schema does not match actual NPZ",
        )
        for k in ARRAY_KEYS:
            if k in mapping:
                d[k] = finite(f[mapping[k]], k)
        expected = {**CONSTANTS, **c, "hdiff_order": 2}
        for k, val in OPTIONAL_SCALARS.items():
            if k in mapping:
                a = finite(f[mapping[k]], k)
                require(
                    a.size == 1
                    and math.isclose(
                        float(a.item()), float(expected[val]), rel_tol=2e-13, abs_tol=0.0
                    ),
                    f"archived {k} differs",
                )
    K, Y, X = c["nlev"], c["nlat"], c["nlon"]
    if m["case"] == "T21" and "forcing_ps_Pa_s" not in d:
        d["forcing_ps_Pa_s"] = np.ascontiguousarray(d["forcing_dlnps"] * d["bs_ps_Pa"])
    for k in ("bs_u", "bs_v", "bs_T", "forcing_vor", "forcing_div", "forcing_T"):
        require(d[k].shape == (K, Y, X), f"{k} shape differs")
    for k in ("bs_ps_Pa", "forcing_dlnps", "forcing_ps_Pa_s"):
        require(d[k].shape == (Y, X), f"{k} shape differs")
    require(d["sigma"].shape == (K,), "sigma shape differs")
    sig, half = d["sigma"], d["sigma_half"]
    require(
        half.shape == (K + 1,)
        and half[0] == 1
        and half[-1] == 0
        and np.all(np.diff(half) < 0)
        and np.all((sig < half[:-1]) & (sig > half[1:])),
        "expected surface-first sigma and bracketing half levels",
    )
    lat, lon, w = d["lat_north_to_south"], d["lon"], d["gaussian_weights"]
    mu, wref = np.polynomial.legendre.leggauss(Y)
    require(
        lat.shape == (Y,) and np.allclose(lat, np.rad2deg(np.arcsin(mu))[::-1], rtol=0, atol=5e-6),
        "archived Gaussian latitudes",
    )
    require(
        lon.shape == (X,) and np.allclose(lon, np.arange(X) * 360 / X, rtol=0, atol=5e-6),
        "archived uniform longitude",
    )
    require(
        w.shape == (Y,)
        and np.all(w > 0)
        and np.allclose(w / w.sum(), wref[::-1] / 2, rtol=3e-6, atol=3e-8),
        "archived Gaussian weights",
    )
    require(np.all(d["bs_T"] > 0) and np.all(d["bs_ps_Pa"] >= 1), "invalid absolute basic state")
    require(
        np.allclose(
            d["forcing_ps_Pa_s"], d["forcing_dlnps"] * d["bs_ps_Pa"], rtol=3e-6, atol=1e-12
        ),
        "Pa/s and log-pressure forcing differ",
    )
    # Reviewed old NMHDIF default includes ordinary momentum-only aloft drag
    # in both cases; ORAYCL=F disables the separate flow-dependent term only.
    days = (
        ([0.5] * 3 + [20.0] * 15 + [1.0, 1.0])
        if m["case"] == "T21"
        else ([0.5] * 3 + [5.0] + [30.0] * 14 + [1.0, 0.5])
    )
    thermal = 1 / (np.array(days) * 86400.0)
    extra = (1 + np.tanh((-8000 * np.log(sig) + 8000 * np.log(sig[-1])) / 7000)) / (30 * 86400.0)
    expected_damping = (thermal + extra, thermal + extra, thermal)
    for key, expected in zip(damping_keys, expected_damping):  # noqa: B905
        if key in d:
            require(
                d[key].shape == (K,)
                and np.all(d[key] >= 0)
                and np.allclose(d[key], expected, rtol=3e-6, atol=1e-12),
                f"archived {key} contradicts reviewed old source",
            )
        else:
            d[key] = np.ascontiguousarray(expected)
    if m["case"] == "T21":
        require(
            not np.any(d["forcing_vor"])
            and not np.any(d["forcing_div"])
            and not np.any(d["forcing_dlnps"])
            and not np.any(d["forcing_ps_Pa_s"]),
            "T21 archived setup expected heating-only forcing",
        )
    return d


def sampling(dt, nsteps):
    require(isinstance(dt, int) and dt > 0 and 86400 % dt == 0, "dt must divide day")
    require(
        isinstance(nsteps, int) and nsteps > 0 and nsteps % (86400 // dt) == 0,
        "complete days required",
    )
    steps = 86400 // dt
    days = nsteps // steps
    count = np.full(days, steps, dtype=np.int64)
    count[0] -= 1
    require(count[0] > 0, "first day no accepted samples")
    return count, count * dt, (np.arange(days) + 0.5) * 86400


def stamp(day, second):
    hh, rest = divmod(second, 3600)
    mm, ss = divmod(rest, 60)
    return f"000001{day:02d} {hh:02d}{mm:02d}{ss:02d}"


def record(f, n, allow_eof=False):
    head = f.read(4)
    if not head and allow_eof:
        return None
    require(len(head) == 4 and struct.unpack(">I", head)[0] == n, "wrong Fortran record marker")
    b = f.read(n)
    tail = f.read(4)
    require(
        len(b) == n and len(tail) == 4 and struct.unpack(">I", tail)[0] == n,
        "truncated/mismatched Fortran record",
    )
    return b


def gt3_stream(f, item, unit, K, Y, X, dt, days):
    count, duration, _ = sampling(dt, days * (86400 // dt))  # noqa: RUF059
    rows = []
    for day in range(1, days + 1):
        raw = record(f, 1024)
        words = [raw[i : i + 16].decode("ascii").strip() for i in range(0, 1024, 16)]
        expected = {
            2: item,
            15: unit,
            25: "HOUR",
            26: stamp(day, 43200),
            27: str(math.floor(duration[day - 1] / 3600 + 0.5)),
            28: f"GLON{X}",
            29: "1",
            30: str(X),
            31: f"GGLA{Y}",
            32: "1",
            33: str(Y),
            34: "SFC1" if K == 1 else f"CSIG{K}",
            35: "1",
            36: str(K),
            37: "UR4",
            47: stamp(day, 0),
            48: stamp(day, 86400 - dt),
        }
        for idx, want in expected.items():
            require(
                words[idx] == want,
                f"{item} day {day} header[{idx}]={words[idx]!r}, expected {want!r}",
            )
        x = np.frombuffer(record(f, K * Y * X * 4), dtype=">f4").astype(np.float64).reshape(K, Y, X)
        require(
            np.isfinite(x).all() and not np.any(x == -999.0), f"{item} day {day} missing/nonfinite"
        )
        rows.append(x[0] if K == 1 else x)
    require(not f.read(1), f"{item} trailing/unexpected records")
    return np.stack(rows)


def old_primary(m, c, d):
    Y, X, K, dt, days = (c[k] for k in ("nlat", "nlon", "nlev", "dt_sec", "days"))
    out = {}
    for key, (item, unit) in OLD_FIELDS.items():
        with (Path(m["old_output"]["directory"]) / key).open("rb") as f:
            a = gt3_stream(f, item, unit, 1 if key == "p" else K, Y, X, dt, days)
        out[{"t": "T", "p": "ps_Pa"}.get(key, key)] = a * 100.0 if key == "p" else a
    count, duration, mid = sampling(dt, c["nsteps"])
    out.update(
        {k: d[k] for k in ("sigma", "sigma_half", "lat_north_to_south", "lon", "gaussian_weights")}
    )
    out.update(day_sample_count=count, day_duration_seconds=duration, time_midpoint_seconds=mid)
    # Both new dry references must exactly match independent raw GT3 readback,
    # including SI pressure (native mb converted once), axes and clock.
    ref = m["old_reference"]
    require(ref.get("compare_raw") is True, "dry raw/reference parity is mandatory")
    mapping = ref.get("keys")
    require(
        isinstance(mapping, dict) and set(mapping) == public_contract.DRY_PRIMARY_KEYS,
        "explicit complete dry primary reference schema required",
    )
    with np.load(ref["path"], allow_pickle=False) as f:
        for k, src in mapping.items():
            require(
                k in out and src in f.files and np.array_equal(out[k], f[src]),
                f"pinned raw/NPZ disagreement {k}",
            )
    return out


def audit_forcing_means(d, m, verified_evidence=False):
    w = d["gaussian_weights"] / np.sum(d["gaussian_weights"])
    report = {}
    for name in ("forcing_vor", "forcing_div"):
        f = d[name]
        mean = np.mean(f, axis=-1) @ w
        peak = np.max(np.abs(f), axis=(1, 2))
        rms = np.sqrt(np.mean(f * f, axis=-1) @ w)
        relative = np.divide(np.abs(mean), peak, out=np.zeros_like(mean), where=peak > 0)
        significant = bool(np.any(np.abs(mean) > 1e-12 * np.max(peak)))
        noticeable = bool(np.any((np.abs(mean) > 1e-12 * np.max(peak)) & (relative > 1e-3)))
        report[name] = dict(
            mean_per_level=mean.tolist(),
            peak_per_level=peak.tolist(),
            rms_per_level=rms.tolist(),
            abs_mean_over_peak=relative.tolist(),
            material_mean=significant,
            noticeable_above_point_one_percent=noticeable,
            native_effective_n0="zero; #89 grid-packing convention",
        )
        if significant:
            evidence = m.get("old_wind_mean_evidence") or {}
            require(
                verified_evidence
                and evidence.get("excluded_n0") is True
                and isinstance(evidence.get("reviewed_provenance"), str)
                and evidence["reviewed_provenance"].strip(),
                "material wind forcing global mean requires hash-verified old LBM n0 projection evidence",  # noqa: E501
            )
            report[name]["old_projection_review"] = evidence["reviewed_provenance"]
            report[name]["sensitivity_status"] = (
                "primary compares effective projected forcing; unphysical unprojected n0 sensitivity not run"  # noqa: E501
            )
    return report


class Native:
    def __init__(self, m, c, d):
        import openlbm.core as core

        core_path = Path(core.__file__).resolve()
        require(
            digest(core_path) == m["native"]["python_core_sha256"], "imported Python core mismatch"
        )
        repo = core_path.parents[2]
        require(
            subprocess.check_output(  # noqa: S603
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                text=True,
            ).strip()
            == m["native"]["git_sha"],
            "source git commit mismatch",
        )
        require(
            subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--"]).returncode  # noqa: PLW1510, S603
            == 0,
            "tracked source modified",
        )
        self.lib = ct.CDLL(m["native"]["path"])
        self.h = None
        self.core, self.c, self.d, self.repo = core, c, d, repo
        self.Config = core.OpenLBMConfigV2
        self.Info = core.OpenLBMSolveInfoEx
        require(ct.sizeof(self.Config) == 168, "unexpected C ABI V2 layout")
        self.bind()
        K, Y, X = (c[k] for k in ("nlev", "nlat", "nlon"))
        cfg = self.Config()
        self.check(
            self.lib.openlbm_default_config_v2(ct.byref(cfg), ct.sizeof(cfg), c["truncation"], K)
        )
        require(
            cfg.abi_version == 2 and cfg.struct_size == ct.sizeof(cfg), "unexpected v2 ABI/version"
        )
        cfg.truncation = c["truncation"]
        cfg.nlat = Y
        cfg.nlon = X
        cfg.nlev = K
        for k, v in CONSTANTS.items():
            setattr(cfg, k, v)
        self.keep = [
            d["sigma"],
            d["sigma_half"],
            d["rayleigh_vor_total_per_s"],
            d["rayleigh_div_total_per_s"],
            d["newtonian_T_per_s"],
        ]
        for name, a in zip(  # noqa: B905
            ("sigma", "sigma_half", "rayleigh_vor", "rayleigh_div", "newtonian_T"), self.keep
        ):
            setattr(cfg, name, self.ptr(a))
        cfg.vertical_scheme = 0
        cfg.hdiff_momentum_mode = 0
        cfg.allow_aliased_grid = 0
        cfg.hdiff_order = 2
        cfg.hdiff_efold_sec = c["hdiff_efold_sec"]
        cfg.pi_damping = 0.0
        cfg.num_threads = m["native"]["num_threads"]
        self.cfg = cfg
        self.h = self.lib.openlbm_create_v2(ct.byref(cfg))
        require(bool(self.h), self.error())
        try:
            self.nm = self.lib.openlbm_get_nmodes(self.h)
            self.N = self.lib.openlbm_get_state_size(self.h)
            require(
                self.nm == (c["truncation"] + 1) ** 2 and self.N == (3 * K + 1) * self.nm,
                "unexpected state packing",
            )
            self.readback()
            self.bs = [
                np.ascontiguousarray(d[k][..., ::-1, :])
                for k in ("bs_u", "bs_v", "bs_T", "bs_ps_Pa")
            ]
            self.check(
                self.lib.openlbm_set_basic_state_grid_ex(self.h, *[self.ptr(a) for a in self.bs], 0)
            )
            bsback = [np.empty_like(a) for a in self.bs]
            self.check(
                self.lib.openlbm_get_basic_state_grid(self.h, *[self.ptr(a) for a in bsback])
            )
            require(
                all(np.array_equal(a, b) for a, b in zip(self.bs, bsback)),  # noqa: B905
                "raw basic state readback differs",
            )
            ff = [
                np.ascontiguousarray(d[k][..., ::-1, :])
                for k in ("forcing_vor", "forcing_div", "forcing_T", "forcing_dlnps")
            ]
            self.f = np.empty(self.N)
            self.check(
                self.lib.openlbm_state_grid_to_spec(
                    self.h, *[self.ptr(a) for a in ff], 0, self.ptr(self.f)
                )
            )
            require(
                np.isfinite(self.f).all() and not np.any(self.f[: 2 * K * self.nm : self.nm]),
                "packed forcing nonfinite or physical n0 wind tendency nonzero",
            )
        except Exception:
            self.close()
            raise

    @staticmethod
    def ptr(a):
        return a.ctypes.data_as(PTR)

    def bind(self):
        H = ct.c_void_p
        I = ct.c_int  # noqa: E741
        D = ct.c_double
        S = ct.c_size_t

        def fn(name, args, rest=I):
            x = getattr(self.lib, name)
            x.argtypes = args
            x.restype = rest

        fn("openlbm_default_config_v2", [ct.POINTER(self.Config), S, I, I])
        fn("openlbm_create_v2", [ct.POINTER(self.Config)], H)
        fn("openlbm_destroy", [H], None)
        fn("openlbm_last_error", [H], ct.c_char_p)
        fn("openlbm_get_nmodes", [H])
        fn("openlbm_get_state_size", [H])
        fn("openlbm_get_hdiff_momentum_mode", [H])
        fn("openlbm_memory_bytes", [H], S)
        fn("openlbm_get_grid", [H, PTR, PTR, PTR, PTR])
        fn("openlbm_get_vertical_grid", [H, PTR, PTR, PTR, PTR])
        fn("openlbm_get_damping_profiles", [H, PTR, PTR, PTR])
        fn("openlbm_set_basic_state_grid_ex", [H, PTR, PTR, PTR, PTR, I])
        fn("openlbm_get_basic_state_grid", [H, PTR, PTR, PTR, PTR])
        fn("openlbm_state_grid_to_spec", [H, PTR, PTR, PTR, PTR, I, PTR])
        fn("openlbm_state_spec_to_grid", [H, PTR, PTR, PTR, PTR, PTR, PTR, PTR])
        fn("openlbm_spec_to_grid_2d", [H, PTR, PTR])
        fn("openlbm_integrate_spec_ex", [H, PTR, PTR, D, I, I, PTR, ct.POINTER(self.Info)])

    def error(self):
        x = self.lib.openlbm_last_error(self.h)
        return x.decode(errors="replace") if x else "native error"

    def check(self, rc):
        if rc != 0:
            raise RuntimeError(self.error())

    def close(self):
        if self.h:
            self.lib.openlbm_destroy(self.h)
            self.h = None

    def readback(self):
        c, d = self.c, self.d
        K, Y, X = (c[k] for k in ("nlev", "nlat", "nlon"))
        lat, lon, w, sig = np.empty(Y), np.empty(X), np.empty(Y), np.empty(K)
        self.check(self.lib.openlbm_get_grid(self.h, *map(self.ptr, (lat, lon, w, sig))))
        require(
            np.allclose(lat[::-1], d["lat_north_to_south"], rtol=0, atol=5e-6)
            and np.allclose(lon, d["lon"], rtol=0, atol=5e-6)
            and np.allclose(
                w[::-1] / w.sum(),
                d["gaussian_weights"] / d["gaussian_weights"].sum(),
                rtol=3e-6,
                atol=3e-8,
            )
            and np.array_equal(sig, d["sigma"]),
            "native grid mismatch",
        )
        h, ds = np.empty(K + 1), np.empty(K)
        self.check(
            self.lib.openlbm_get_vertical_grid(self.h, self.ptr(h), self.ptr(ds), None, None)
        )
        require(
            np.array_equal(h, d["sigma_half"]) and np.allclose(ds, -np.diff(h), rtol=2e-14, atol=0),
            "native half levels mismatch",
        )
        actual = [np.empty(K) for _ in range(3)]
        self.check(self.lib.openlbm_get_damping_profiles(self.h, *map(self.ptr, actual)))
        require(
            all(np.array_equal(a, b) for a, b in zip(actual, self.keep[2:])),  # noqa: B905
            "native damping mismatch",
        )
        require(self.lib.openlbm_get_hdiff_momentum_mode(self.h) == 0, "wrong hdiff momentum mode")

    def step(self, x):
        y = np.empty_like(x)
        info = self.Info()
        info.struct_size = ct.sizeof(info)
        self.check(
            self.lib.openlbm_integrate_spec_ex(
                self.h,
                self.ptr(x),
                self.ptr(self.f),
                float(self.c["dt_sec"]),
                1,
                0,
                self.ptr(y),
                ct.byref(info),
            )
        )
        require(
            info.converged == 1
            and info.iterations == 1
            and np.isfinite(y).all()
            and math.isfinite(info.abs_residual)
            and math.isfinite(info.rel_residual),
            "native integration failed/nonfinite",
        )
        return y, info

    def pressure(self, x):
        pi = np.empty((self.c["nlat"], self.c["nlon"]))
        block = x[-self.nm :]
        self.check(self.lib.openlbm_spec_to_grid_2d(self.h, self.ptr(block), self.ptr(pi)))
        with np.errstate(over="raise", invalid="raise"):
            return self.bs[-1] * np.expm1(pi), self.bs[-1] * pi

    def decode(self, x):
        K, Y, X = (self.c[k] for k in ("nlev", "nlat", "nlon"))
        u, v, T = (np.empty((K, Y, X)) for _ in range(3))
        ps = np.empty((Y, X))
        self.check(
            self.lib.openlbm_state_spec_to_grid(
                self.h, self.ptr(x), self.ptr(u), self.ptr(v), None, None, self.ptr(T), self.ptr(ps)
            )
        )
        return (
            u[..., ::-1, :].copy(),
            v[..., ::-1, :].copy(),
            T[..., ::-1, :].copy(),
            ps[::-1, :].copy(),
        )


def integrate_daily(n, c, d, startup):
    count, duration, mid = sampling(c["dt_sec"], c["nsteps"])
    steps = 86400 // c["dt_sec"]
    x = np.zeros(n.N)
    sumx = np.zeros_like(x)
    p = np.zeros_like(n.bs[-1])
    pl = np.zeros_like(p)
    result = {k: [] for k in ("u", "v", "T", "ps_Pa", "ps_linear_Pa")}
    samples = 0
    matvecs = 0
    nactual = 0
    max_tail = 0.0
    if startup == "clock_matched":
        x, info = n.step(x)
        nactual += 1
        matvecs += info.matvecs
        max_tail = max(max_tail, float(info.abs_residual))
    for j in range(c["nsteps"]):
        # Old first day excludes nominal t=0; later day includes its left endpoint.
        if j > 0:
            sumx += x
            a, b = n.pressure(x)
            p += a
            pl += b
            samples += 1
        if (j + 1) % steps == 0:
            day = j // steps
            require(samples == count[day], "daily sample mismatch")
            u, v, T, pslinear = n.decode(sumx / samples)
            require(
                np.allclose(pslinear, pl[::-1, :] / samples, rtol=2e-11, atol=1e-8),
                "linear pressure average mismatch",
            )
            for key, value in zip(result, (u, v, T, p[::-1, :] / samples, pl[::-1, :] / samples)):  # noqa: B905
                result[key].append(finite(value, key))
            print(f"saved day {day + 1}: {samples} samples / {duration[day]} seconds", flush=True)
            sumx.fill(0)
            p.fill(0)
            pl.fill(0)
            samples = 0
        # Advance once AFTER sample; TEND is never included in the means.
        x, info = n.step(x)
        nactual += 1
        matvecs += info.matvecs
        max_tail = max(max_tail, float(info.abs_residual))
    out = {k: np.stack(v) for k, v in result.items()}
    out.update(
        {k: d[k] for k in ("sigma", "sigma_half", "lat_north_to_south", "lon", "gaussian_weights")}
    )
    out.update(day_sample_count=count, day_duration_seconds=duration, time_midpoint_seconds=mid)
    return out, dict(
        native_steps=nactual,
        matvecs=matvecs,
        max_trailing_abs_tendency=max_tail,
        native_retained_bytes=int(n.lib.openlbm_memory_bytes(n.h)),
    )


def _self_test():
    for c in CASE.values():
        n, d, t = sampling(c["dt_sec"], c["nsteps"])
        assert n[0] == 86400 // c["dt_sec"] - 1 and int(d[0]) == 86400 - c["dt_sec"]  # noqa: S101
        assert all(d[1:] == 86400) and t[0] == 43200  # noqa: S101
    # Independent tiny Gtool fixture; the raw records are big-endian Fortran.
    X, Y, K, dt, days = 4, 2, 1, 2400, 2
    _, duration, _ = sampling(dt, days * (86400 // dt))
    stream = io.BytesIO()

    def rec(b):
        stream.write(struct.pack(">I", len(b)) + b + struct.pack(">I", len(b)))

    for day in range(1, days + 1):
        words = [""] * 64
        expected = {
            2: "PS",
            15: "mb",
            25: "HOUR",
            26: stamp(day, 43200),
            27: str(math.floor(duration[day - 1] / 3600 + 0.5)),
            28: f"GLON{X}",
            29: "1",
            30: str(X),
            31: f"GGLA{Y}",
            32: "1",
            33: str(Y),
            34: "SFC1",
            35: "1",
            36: "1",
            37: "UR4",
            47: stamp(day, 0),
            48: stamp(day, 86400 - dt),
        }
        for k, v in expected.items():
            words[k] = v
        rec("".join(w.ljust(16) for w in words).encode("ascii"))
        rec(np.full((K, Y, X), day, dtype=">f4").tobytes())
    stream.seek(0)
    a = gt3_stream(stream, "PS", "mb", K, Y, X, dt, days)
    assert a.shape == (days, Y, X) and np.all(a[1] == 2)  # noqa: S101
    bad = io.BytesIO(stream.getvalue() + b"x")
    try:
        gt3_stream(bad, "PS", "mb", K, Y, X, dt, days)
    except ValueError:
        pass
    else:
        raise AssertionError("trailing record accepted")
    f = np.zeros((2, 2, 4))
    f[0] = 0.5
    d = {"gaussian_weights": np.array([1.0, 1.0]), "forcing_vor": f, "forcing_div": f * 0}
    try:
        audit_forcing_means(d, {})
    except ValueError:
        pass
    else:
        raise AssertionError("material wind mean without old projection evidence accepted")
    assert audit_forcing_means(  # noqa: S101
        d,
        {"old_wind_mean_evidence": {"excluded_n0": True, "reviewed_provenance": "synthetic"}},
        verified_evidence=True,
    )["forcing_vor"]["material_mean"]
    print("legacy driver synthetic clock / GT3 / wind mean checks passed; no native invocation")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path)
    p.add_argument(
        "--archive-root", type=Path, help="explicit authorized local archive root from registration"
    )
    p.add_argument(
        "--reference-ledger",
        type=Path,
        help="same approved ledger used by exact-reference registration",
    )
    p.add_argument("--execute", action="store_true")
    p.add_argument("--execution-mode", choices=["slurm", "wsl"], default="slurm")
    p.add_argument("--startup", choices=["clock_matched", "zero_clock"], default="clock_matched")
    p.add_argument("--output", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        _self_test()
        return
    require(
        args.manifest is not None and args.archive_root is not None,
        "registered manifest and explicit archive root required",
    )
    m = load_json(args.manifest)
    c = case_manifest(m)
    public_contract.validate_declarations(m)
    allocation = allocation_guard(m["native"]["num_threads"], args.execution_mode)
    archive_root, _ = public_contract.archive_paths(m, args.archive_root, mode=args.execution_mode)
    registration = public_contract.verify_registration(m, archive_root, args.execution_mode)
    from register_manifest import exact_reference, verify_source_lock

    if registration["mode"] == "exact_reference":
        require(
            args.reference_ledger is not None and args.reference_ledger.is_absolute(),
            "same explicit reference ledger required",
        )
        require(
            digest(args.reference_ledger) == registration["reference_ledger_sha256"],
            "reference ledger changed after registration",
        )
        exact_reference(m, load_json(args.reference_ledger))
    else:
        require(
            args.reference_ledger is None,
            "registered-local archive must not assert an exact reference",
        )
    checkout = verify_source_lock(m["native"])
    if args.execute:
        require(args.output is not None, "new output directory required")
        args.output = public_contract.output_location(
            args.output, archive_root, mode=args.execution_mode
        )
    proof = ensure_inputs_locked(m)
    d = case_input(m, c)
    # Public template describes the two reviewed heating-only configurations.
    require(
        not any(
            np.any(d[k]) for k in ("forcing_vor", "forcing_div", "forcing_dlnps", "forcing_ps_Pa_s")
        ),
        "fixed-case public template requires the reviewed heating-only forcing",
    )
    audit = audit_forcing_means(d, m, verified_evidence="old_wind_mean_evidence" in proof)
    old = old_primary(m, c, d)
    print(
        json.dumps(
            {
                "status": "input_preflight_passed",
                "strict_dry_reference_verified": True,
                "case": m["case"],
                "registration_mode": registration["mode"],
                "reference_ledger_sha256": registration["reference_ledger_sha256"],
                "hashes": proof,
                "forcing_mean_audit": audit,
                "allocation": allocation,
            },
            indent=2,
            allow_nan=False,
        )
    )
    if not args.execute:
        return
    require(args.output is not None, "new output directory required")
    os.umask(0o077)  # restricted scientific data outputs in this process only
    args.output.mkdir(parents=False, exist_ok=False, mode=0o700)
    start = time.perf_counter()
    locked_manifest_sha = digest(args.manifest)
    driver_sha = digest(Path(__file__))
    dry_validator = Path(__file__).with_name("dry_reference.py")
    dry_validator_sha = digest(dry_validator)
    native = Native(m, c, d)
    actual_tree = subprocess.check_output(  # noqa: S603
        ["git", "-C", str(native.repo), "rev-parse", "HEAD^{tree}"],
        text=True,
    ).strip()
    try:
        require(
            native.repo.resolve() == checkout and actual_tree == m["native"]["git_tree"],
            "actual imported checkout/tree differs from registered source",
        )
        runtime = verify_wsl_runtime(m["native"]) if args.execution_mode == "wsl" else {}
        new, stats = integrate_daily(native, c, d, args.startup)
        if args.execution_mode == "wsl":
            require(
                verify_wsl_runtime(m["native"]) == runtime,
                "loaded dependency identity changed during run",
            )
        # Actual packed values and original input hash permit later effective-forcing audit.
        np.savez_compressed(
            args.output / "packed_forcing.npz",
            f_spec=native.f,
            original_inputs_sha256=np.array(proof["verified_inputs"]),
        )
    finally:
        native.close()
    require(ensure_inputs_locked(m) == proof, "input or native bytes changed during calculation")
    require(
        digest(args.manifest) == locked_manifest_sha
        and digest(Path(__file__)) == driver_sha
        and digest(dry_validator) == dry_validator_sha,
        "manifest, driver or dry evidence validator changed",
    )
    require(
        digest(native.repo / "python/openlbm/core.py") == m["native"]["python_core_sha256"]
        and subprocess.check_output(  # noqa: S603
            ["git", "-C", str(native.repo), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        == m["native"]["git_sha"]
        and subprocess.check_output(  # noqa: S603
            ["git", "-C", str(native.repo), "rev-parse", "HEAD^{tree}"],
            text=True,
        ).strip()
        == actual_tree
        and subprocess.run(  # noqa: PLW1510, S603
            ["git", "-C", str(native.repo), "diff", "--quiet", "HEAD", "--"]
        ).returncode
        == 0,
        "source changed during calculation",
    )
    np.savez_compressed(args.output / "old_primary.npz", **old)
    np.savez_compressed(args.output / "new_daily.npz", **new)
    report = {
        "status": "completed",
        "strict_dry_reference_verified": True,
        "case": m["case"],
        "startup": args.startup,
        "configuration": m["configuration"],
        "constants": CONSTANTS,
        "hashes": proof,
        "forcing_mean_audit": audit,
        "provenance": {
            "git_sha": m["native"]["git_sha"],
            "git_tree": actual_tree,
            "python_core_sha256": m["native"]["python_core_sha256"],
            "locked_manifest_sha256": locked_manifest_sha,
            "driver_sha256": driver_sha,
            "dry_reference_validator_sha256": dry_validator_sha,
            "python": sys.version,
            "numpy": np.__version__,
            "hostname": socket.gethostname(),
            "threads_requested": m["native"]["num_threads"],
            "registration_mode": registration["mode"],
            "reference_ledger_sha256": registration["reference_ledger_sha256"],
            **allocation,
            **runtime,
            "environment": {
                k: os.environ.get(k)
                for k in (
                    "SLURM_JOB_ID",
                    "SLURMD_NODENAME",
                    "SLURM_CPUS_PER_TASK",
                    "ALLOW_WSL_EXECUTION",
                    "OPENLBM_WSL_THREADS",
                    "LD_LIBRARY_PATH",
                    "LD_PRELOAD",
                    "MKL_THREADING_LAYER",
                    "OMP_NUM_THREADS",
                    "OMP_THREAD_LIMIT",
                    "OMP_DYNAMIC",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "BLIS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            },
        },
        "packed_forcing_sha256": digest(args.output / "packed_forcing.npz"),
        "packed_wind_mean_n0_exactly_zero": True,
        "stats": stats,
        "elapsed_sec": time.perf_counter() - start,
        "clock_note": "clock_matched uses one extra whole dt before nominal zero; not exact old leapfrog/Asselin startup",  # noqa: E501
        "pressure_note": "physical perturbation Pbar*expm1(pi) each sample then mean; linear Pbar*pi supplemental",  # noqa: E501
        "physical_scope": "strict dry same input response, SB/IMEX versus old AS/historical two-level recurrence, not identical equations/time filter",  # noqa: E501
    }
    (args.output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
