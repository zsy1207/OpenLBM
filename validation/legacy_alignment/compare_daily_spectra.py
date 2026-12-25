"""Compare aligned native Gaussian daily primary fields in harmonic space.

This standalone diagnostic does not run either model or certify whether the
supplied inputs are dry. Use only independently verified strictly dry data
for dry-model acceptance. It refuses mismatched coordinates/time samples
rather than interpolating, and writes a bounded aggregate output.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import struct
import zipfile
from pathlib import Path

import numpy as np

from .spectral_diagnostics import GaussianSpectra, _real, paired_power, spectral_summary

_AXES = ("sigma", "sigma_half", "lat_north_to_south", "lon", "gaussian_weights")
_CLOCK = ("day_sample_count", "day_duration_seconds", "time_midpoint_seconds")
_FIELDS = ("u", "v", "T", "ps_Pa")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_npy_header(stream, member_size, required):
    # NPY's public header reader is used only after explicitly bounding the
    # declared header length, avoiding allocation from an unchecked shape.
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        prefix_format, reader = "<H", np.lib.format.read_array_header_1_0
    elif version == (2, 0):
        prefix_format, reader = "<I", np.lib.format.read_array_header_2_0
    else:
        raise ValueError("plain numeric NPY v1 or v2 arrays required")
    prefix_size = struct.calcsize(prefix_format)
    prefix = stream.read(prefix_size)
    if len(prefix) != prefix_size:
        raise ValueError("truncated NPY header length")
    (length,) = struct.unpack(prefix_format, prefix)
    if not 0 < length <= 10000:
        raise ValueError("NPY header exceeds diagnostic header limit")
    header = stream.read(length)
    if len(header) != length:
        raise ValueError("truncated NPY header")
    source = io.BytesIO(prefix + header)
    shape, _, dtype = reader(source, max_header_size=10000)
    if (
        any(not isinstance(n, int) or n < 0 for n in shape)
        or dtype.hasobject
        or dtype.kind not in ("iuf" if required else "biufSU")
        or dtype.fields is not None
    ):
        raise ValueError("invalid plain numeric NPY shape or dtype")
    if stream.tell() + math.prod(shape) * dtype.itemsize != member_size:
        raise ValueError("declared NPY shape/size differs from archive member")


def _bounded_npz(path, limit):
    """Check archive metadata before array payloads are decompressed."""
    with zipfile.ZipFile(path) as f:
        members = f.infolist()
        names = [m.filename for m in members]
        if len(set(names)) != len(names) or any(
            not n.endswith(".npy") or "/" in n or "\\" in n for n in names
        ):
            raise ValueError("input is not an unambiguous named NPZ array archive")
        size = sum(m.file_size for m in members)
        if size > limit:
            raise ValueError(f"NPZ uncompressed size exceeds configured byte limit: {size}")
        missing = set(k + ".npy" for k in _AXES + _CLOCK + _FIELDS) - set(names)
        if missing:
            raise ValueError(f"required named coordinates/fields absent: {sorted(missing)}")
        required = set(k + ".npy" for k in _AXES + _CLOCK + _FIELDS)
        for member in members:
            with f.open(member) as stream:
                _read_npy_header(stream, member.file_size, member.filename in required)
        return size


def _match_axes(old, new):
    out = {}
    for k in _AXES + _CLOCK:
        a, b = old[k], new[k]
        if (
            a.ndim != 1
            or not np.issubdtype(a.dtype, np.number)
            or not np.isrealobj(a)
            or not np.isfinite(a).all()
            or not np.issubdtype(b.dtype, np.number)
            or not np.isrealobj(b)
            or not np.array_equal(a, b)
        ):
            raise ValueError(f"native coordinates/sample clock differ or are invalid: {k}")
        out[k] = a
    s, h = out["sigma"], out["sigma_half"]
    if h.shape != (s.size + 1,) or s.size < 1:
        raise ValueError("exact full/half sigma axes required")
    if h[0] > h[-1]:
        s, h = s[::-1], h[::-1]
    if (
        h[0] != 0.0
        or h[-1] != 1.0
        or np.any(np.diff(h) <= 0)
        or np.any(s <= h[:-1])
        or np.any(s >= h[1:])
    ):
        raise ValueError("sigma layers must be strictly bracketed by native interfaces")
    count, duration, mid = (out[k] for k in _CLOCK)
    signed_mid = _real(mid, "sample times")
    days = len(count)
    if (
        days < 1
        or duration.shape != count.shape
        or mid.shape != count.shape
        or not np.issubdtype(count.dtype, np.integer)
        or np.any(count <= 0)
        or np.any(duration <= 0)
        or np.any(signed_mid[1:] <= signed_mid[:-1])
    ):
        raise ValueError(
            "positive actual daily sample counts/weights and increasing sample times required"
        )
    return out


def _check_field(a, shape, label):
    array = _real(a, label)
    if array.shape != shape:
        raise ValueError(f"{label} invalid finite real field on expected named axes")
    return array


def _families(spectrum, old, new, axes):
    days = axes["day_sample_count"].size
    k = axes["sigma"].size
    shape = (days, k, *spectrum.shape)
    by_family = {}
    closure = {}
    u, v = old["u"], old["v"]
    u1, v1 = new["u"], new["v"]
    u, v, u1, v1 = (
        _check_field(data, shape, label)
        for data, label in (
            (u, "reference u"),
            (v, "reference v"),
            (u1, "estimate u"),
            (v1, "estimate v"),
        )
    )
    pol, tor = [], []
    wind_coverage = {q: [] for q in ("reference", "estimate", "error")}
    for day in range(days):
        a, b = spectrum.wind(u[day], v[day])
        c, d = spectrum.wind(u1[day], v1[day])
        pp = paired_power(spectrum, a, c)
        tp = paired_power(spectrum, b, d)
        pol.append(pp)
        tor.append(tp)
        for label, x, y in (
            ("reference", u[day], v[day]),
            ("estimate", u1[day], v1[day]),
            ("error", u1[day] - u[day], v1[day] - v[day]),
        ):
            grid = spectrum.area_mean_square(x) + spectrum.area_mean_square(y)
            represented = (pp[label + "_power"] + tp[label + "_power"]).sum(axis=-1)
            wind_coverage[label].append(_coverage(grid, represented))
    by_family["wind_divergent"] = _stack(pol)
    by_family["wind_rotational"] = _stack(tor)
    closure["wind"] = _stack_coverage(wind_coverage)
    del u, v, u1, v1
    for field in ("T", "ps_Pa"):
        q = old[field]
        r = new[field]
        expected = shape if field == "T" else (days, *spectrum.shape)
        q = _check_field(q, expected, f"reference {field}")
        r = _check_field(r, expected, f"estimate {field}")
        powers = []
        coverage = {q: [] for q in ("reference", "estimate", "error")}
        for day in range(days):
            p = paired_power(spectrum, spectrum.scalar(q[day]), spectrum.scalar(r[day]))
            powers.append(p)
            for label, x in (
                ("reference", q[day]),
                ("estimate", r[day]),
                ("error", r[day] - q[day]),
            ):
                coverage[label].append(
                    _coverage(spectrum.area_mean_square(x), p[label + "_power"].sum(axis=-1))
                )
        by_family[field] = _stack(powers)
        closure[field] = _stack_coverage(coverage)
    return by_family, closure


def _coverage(grid, represented):
    req = np.all(represented <= grid * (1 + 2e-9) + np.finfo(np.float64).tiny)
    if not req:
        raise ValueError("spectral energy exceeds independently measured Gaussian-grid power")
    return {"grid_power": grid, "represented_power": represented}


def _stack(rows):
    return {k: np.stack([q[k] for q in rows]) for k in rows[0]}


def _stack_coverage(coverage):
    return {k: _stack(rows) for k, rows in coverage.items()}


def _default_bands(t):
    bounds = [(0, 0), (1, 3), (4, 7), (8, 14), (15, 21), (22, 42), (43, t)]
    return [(a, min(b, t)) for a, b in bounds if t >= a]


def compare_files(reference, estimate, truncation, output, max_input_bytes=512 * 1024**2):
    reference, estimate, output = map(Path, (reference, estimate, output))
    if output.exists():
        raise ValueError("refusing to overwrite diagnostic output")
    if not isinstance(max_input_bytes, int) or max_input_bytes <= 0:
        raise ValueError("max_input_bytes must be a positive integer")
    sizes = [_bounded_npz(p, max_input_bytes) for p in (reference, estimate)]
    if sum(sizes) > max_input_bytes:
        raise ValueError("combined input NPZ uncompressed size exceeds configured byte limit")
    pins = {"reference_sha256": _sha(reference), "estimate_sha256": _sha(estimate)}
    with (
        np.load(reference, allow_pickle=False) as old,
        np.load(estimate, allow_pickle=False) as new,
    ):
        axes = _match_axes(old, new)
        spectrum = GaussianSpectra(
            axes["lat_north_to_south"], axes["lon"], axes["gaussian_weights"], truncation
        )
        families, closure = _families(spectrum, old, new, axes)
    if _sha(reference) != pins["reference_sha256"] or _sha(estimate) != pins["estimate_sha256"]:
        raise ValueError("input file changed during diagnostics")
    ds = np.abs(np.diff(axes["sigma_half"]))
    dt = np.asarray(axes["day_duration_seconds"], dtype=float)
    time_weight = dt / dt.max()
    time_weight /= time_weight.sum()
    bands = _default_bands(truncation)
    summaries = {
        f: spectral_summary(p, bands, None if f == "ps_Pa" else ds, dt) for f, p in families.items()
    }
    closure_summary = {}
    for f, parts in closure.items():
        closure_summary[f] = {}
        for typ, p in parts.items():
            g, q = p["grid_power"], p["represented_power"]
            if f != "ps_Pa":
                g, q = g @ ds, q @ ds
            gg, qq = float(time_weight @ g), float(time_weight @ q)
            closure_summary[f][typ] = {
                "all_days_fraction": qq / gg if gg else None,
                "each_day_fraction": [
                    float(a / b) if b else None for a, b in zip(q, g, strict=True)
                ],
            }
    result = {
        "scope": (
            "Harmonic diagnostic only; input dry/authentic run provenance "
            "must be independently established."
        ),
        **pins,
        "truncation": int(truncation),
        "level_count": int(axes["sigma"].size),
        "day_count": int(dt.size),
        "bands": bands,
        "units": {
            "wind_divergent": "m^2/s^2",
            "wind_rotational": "m^2/s^2",
            "T": "K^2",
            "ps_Pa": "Pa^2",
        },
        "families": summaries,
        "retained_spectrum_fraction": closure_summary,
        "limits": {
            "combined_input_uncompressed_bytes": sum(sizes),
            "max_input_bytes": max_input_bytes,
        },
    }
    arrays = {
        **{f"{family}_{name}": a for family, p in families.items() for name, a in p.items()},
        **{
            f"{field}_{typ}_{name}": a
            for field, c in closure.items()
            for typ, p in c.items()
            for name, a in p.items()
        },
        **axes,
    }
    output.mkdir(exist_ok=False)
    np.savez_compressed(output / "spectral_power.npz", **arrays)
    result["spectral_power_sha256"] = _sha(output / "spectral_power.npz")
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--estimate", type=Path, required=True)
    p.add_argument("--truncation", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--max-input-mib", type=int, default=512, help="combined uncompressed NPZ size gate"
    )
    a = p.parse_args()
    r = compare_files(a.reference, a.estimate, a.truncation, a.output, a.max_input_mib * 1024**2)
    print(f"Compared {r['day_count']} exact aligned samples; wrote new diagnostic {a.output}")


if __name__ == "__main__":
    main()
