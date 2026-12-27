"""Prepare and run the independent June 2022 dry T42L20 historical-time case.

No original or historical LBM binaries, fields, or climate inputs are packaged.
Obtain the public source data and EPS yourself. See june2022-dry.md.
Only locally supplied data are read. This is NOT exact Fu et al. reproduction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np

DAY = 86400
DT = 1200
CONSTANTS = {
    "radius": 6370000.0,
    "gravity": float(np.float32(9.8)),
    "r_gas": float(np.float32(287.04)),
    "cp": float(np.float32(1004.6)),
    "omega": 2 * math.pi / DAY,
    "p_ref": 100000.0,
}
# Explicit historical L20 grid configuration, held at the tested precision.
# Full-level Exner values are layer means; this avoids computing last bits
# differently across libm implementations. This is a numerical grid, not data.
HALF = np.array(
    [
        1,
        0.99,
        0.97,
        0.93,
        0.87,
        0.79,
        0.70,
        0.60,
        0.50,
        0.41,
        0.33,
        0.26,
        0.20,
        0.15,
        0.10,
        0.07,
        0.05,
        0.04,
        0.03,
        0.02,
        0,
    ],
    dtype=np.float32,
).astype(float)
SIGMA = np.array(
    [
        0.9949970136612364,
        0.9799878713338905,
        0.9499498890899066,
        0.8998809350701815,
        0.8297704260496666,
        0.7446761990750135,
        0.6495416217555917,
        0.5494580415787264,
        0.4544691899783571,
        0.36948406321277594,
        0.29450432831274975,
        0.22953264835135195,
        0.17457317752964485,
        0.1244001722361381,
        0.08468298974533578,
        0.059800530981968525,
        0.04493370735626879,
        0.034914633819042314,
        0.0248800331640454,
        0.008299006525866856,
    ]
)
PHYS_KEYS = ("bs_u", "bs_v", "bs_T", "bs_ps_Pa", "bs_q", "forcing_T")
PINNED = dict(
    zip(
        PHYS_KEYS,
        [
            "9a3a136f48b51e393ee04b2750b30afb9d7b8d20d82b8ae2a5267d9844b12f40",
            "49d85b47f4f12a0aa4e233b5ac5256d33979e6e3dcdbdbfffa0a748d96bd7d9f",
            "9f2fda906c1b08cc05b51b99794d6b311be202007b9b66acb4a11a68372e2605",
            "3c2856d419a047b11ced1fb07dc6deb6468331ad4b02d7553b69e8245e4a84d5",
            "439292e489a0a35e4a3a0fe304ea1a680337243fa53b135aa9310881e1d7e078",
            "ba200d4d7486511d69aa70569ef883c389f140c8de1009e4d9b5317ed1a9f004",
        ],
        strict=True,
    )
)
PRESSURE_ID = "440261f216c042a5c690de4423362217114854fef6ed088a28932f4b501d86dd"
SURFACE_ID = "79ed6851004c40bae97f378aa4c358525b7b8f40d4608c1e878e207950f60382"
CANDIDATE = "pnwi_visible_nodes_plus_bounded_tail_heating_K_per_s"
GRID_KEYS = ("sigma", "sigma_half", "lat_north_to_south", "lon", "gaussian_weights")
SHAPE = (20, 64, 128)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha_file(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def sha_array(array):
    return sha_bytes(np.ascontiguousarray(array, dtype="<f8").tobytes())


def save_json(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def plain(value):
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def load_source(path, expected, bound_name):
    # NCSS serves NetCDF3; SciPy is already used to digitize the public EPS.
    # Keep raw-file hashes AND an identifier of all scientific content/attrs.
    # Translation Date is a server-request timestamp, not climate data.
    from scipy.io import netcdf_file

    with netcdf_file(path, "r", mmap=False) as nc:
        ga = {k: plain(v) for k, v in sorted(nc._attributes.items())}
        ga["History"], count = re.subn(
            r"(?<=Translation Date = )\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z$",
            "<REQUEST_TIMESTAMP>",
            ga.get("History", ""),
        )
        require(count == 1, "Unrecognized NCSS translation metadata")
        vs, data = {}, {}
        for key, v in sorted(nc.variables.items()):
            raw = v.data
            le = raw.astype(raw.dtype.newbyteorder("<"), copy=False)
            attrs = {k: plain(x) for k, x in sorted(v._attributes.items())}
            vs[key] = dict(
                dims=list(v.dimensions),
                shape=list(raw.shape),
                canonical_dtype=le.dtype.str,
                payload_sha256_le=sha_bytes(le.tobytes("C")),
                attributes=attrs,
            )
            data[key] = np.array(raw, dtype=float), attrs.get("units", "")
        receipt = dict(dims=dict(sorted(nc.dimensions.items())), global_=ga, variables=vs)
        receipt["global"] = receipt.pop("global_")
    normalized = sha_bytes(
        json.dumps(receipt, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    )
    require(
        normalized == expected, f"{path.name}: scientific source content differs from reference"
    )
    bounds, units = data[bound_name]
    require(
        units == "Hour since 1979-01-01T00:00:00Z"
        and bounds.shape == (1, 2)
        and np.array_equal(bounds[0], [380568.0, 381288.0]),
        "Not June 2022 monthly mean",
    )
    return data, dict(raw_sha256=sha_file(path), normalized_sha256=normalized)


def variable(data, key, unit, shape):
    raw, units = data[key]
    require(
        units == unit and raw.shape == (1, *shape) and np.isfinite(raw).all(),
        f"Invalid {key}: dimensions, units or missing data",
    )
    return raw[0]


def grid():
    mu, w = np.polynomial.legendre.leggauss(64)
    return dict(
        sigma=SIGMA.copy(),
        sigma_half=HALF.copy(),
        lat_north_to_south=np.rad2deg(np.arcsin(mu))[::-1],
        lon=np.arange(128) * 360 / 128,
        gaussian_weights=w[::-1],
    )


def old_r4(a):
    return a.astype("f4").astype("f8")


def prepare(args):
    p, p_id = load_source(args.pressure, PRESSURE_ID, "time_bounds")
    s, s_id = load_source(args.surface, SURFACE_ID, "time1_bounds")
    lat0, lon0 = p["latitude"][0], p["longitude"][0]
    require(
        np.array_equal(lat0, s["latitude"][0])
        and np.array_equal(lon0, s["longitude"][0])
        and np.max(abs(lat0 - np.linspace(90, -90, 91))) < 1e-4
        and np.array_equal(lon0, np.arange(0, 360, 2)),
        "Wrong source horizontal grid",
    )
    lev, unit = p["isobaric"]
    require(
        unit == "hPa"
        and lev.shape == (37,)
        and lev[0] == 1
        and lev[-1] == 1000
        and np.all(np.diff(lev) > 0),
        "Need full 37 pressure levels",
    )
    lev = lev * 100.0
    ps = variable(s, "Surface_pressure_surface_Average", "Pa", (91, 180))
    t2 = variable(s, "2_metre_temperature_surface_Average", "K", ps.shape)
    require(
        40000 < ps.min() <= ps.max() < 110000 and 160 < t2.min() <= t2.max() < 360,
        "Unphysical input ps or 2 m T",
    )

    fields = grid()
    lat, lon = fields["lat_north_to_south"], fields["lon"]
    yl = np.searchsorted(-lat0, -lat) - 1
    xl = (np.searchsorted(lon0, lon, side="right") - 1) % 180
    fy = (lat0[yl] - lat) / (lat0[yl] - lat0[yl + 1])
    fx = (lon - lon0[xl]) / 2
    require(
        np.all((yl >= 0) & (yl < 90))
        and np.all((fy >= 0) & (fy <= 1))
        and np.all((fx >= 0) & (fx < 1)),
        "Source grid does not bracket target",
    )

    def horizontal(a):
        return (a[..., yl[:, None], xl] * (1 - fx) + a[..., yl[:, None], (xl + 1) % 180] * fx) * (
            1 - fy
        )[:, None] + (
            a[..., yl[:, None] + 1, xl] * (1 - fx) + a[..., yl[:, None] + 1, (xl + 1) % 180] * fx
        ) * fy[:, None]

    # Terrain-following interpolation on the source columns first, then horizontal.
    pt = SIGMA[:, None, None] * ps
    index = np.arange(ps.size).reshape(ps.shape)
    area = np.maximum(np.cos(np.deg2rad(lat0)), 0)[:, None] * np.ones_like(ps)
    anchors = {}
    for code, pl_name, unit, anchor_name, z in (
        ("u", "U_component_of_wind", "m s**-1", "10_metre_U_wind_component_surface_Average", 10.0),
        ("v", "V_component_of_wind", "m s**-1", "10_metre_V_wind_component_surface_Average", 10.0),
        ("T", "Temperature", "K", "2_metre_temperature_surface_Average", 2.0),
    ):
        a = variable(p, pl_name + "_isobaric_Average", unit, (37, 91, 180))
        surface = variable(s, anchor_name, unit, (91, 180))
        pa = ps * np.exp(-CONSTANTS["gravity"] * z / (CONSTANTS["r_gas"] * t2))
        require(np.all(pt > lev[0]) and np.all(pt < pa), "Target outside observed pressure support")
        hi = np.searchsorted(lev, pt, side="right")
        lo = hi - 1
        require(np.all((lo >= 0) & (lo < 37)), "Missing lower-pressure bracket")
        use_anchor = (hi == 37) | (lev[np.minimum(36, hi)] > pa)
        pl = lev[lo]
        ph = np.where(use_anchor, pa, lev[np.minimum(hi, 36)])
        require(
            np.all((pl <= pt) & (pt <= ph) & (pl < ph) & (ph <= pa)),
            "Underground or invalid bracket",
        )
        flat = a.reshape(37, -1)
        vl = flat[lo, index]
        vh = np.where(use_anchor, surface, flat[np.minimum(hi, 36), index])
        weight = np.log(pt / pl) / np.log(ph / pl)
        fields["bs_" + code] = old_r4(horizontal(vl + (vh - vl) * weight))
        anchors[code] = list(np.sum(use_anchor * area, axis=(1, 2)) / area.sum())
    fields["bs_ps_Pa"] = old_r4(horizontal(ps) / 100) * 100
    fields["bs_q"] = np.zeros(SHAPE)
    with np.load(args.candidates, allow_pickle=False) as z:
        require(
            np.array_equal(z["latitude_south_first_deg"][::-1], lat)
            and np.array_equal(z["longitude_east_deg"], lon),
            "Candidate horizontal axes differ",
        )
        require(
            np.max(abs(z["digitized_sigma_full_surface_to_top"] - SIGMA)) <= 5e-6,
            "Candidate nominal sigma levels differ",
        )
        q = z[CANDIDATE]
        require(
            q.shape == SHAPE and np.isfinite(q).all() and np.min(q) >= 0 and np.max(q) > 0,
            "Invalid candidate heating",
        )
        raw_q_sha = sha_array(q)
        fields["forcing_T"] = old_r4(q[:, ::-1, :])

    # The archive comparison is a common single-precision decoded physical input.
    # Forcing K/s; other forcing is identically zero as is basic humidity.
    for key in ("forcing_vor", "forcing_div"):
        fields[key] = np.zeros(SHAPE)
    for key in ("forcing_dlnps", "forcing_ps_Pa_s"):
        fields[key] = np.zeros(SHAPE[1:])

    hashes = {key: sha_array(fields[key]) for key in PHYS_KEYS}
    match = hashes == PINNED
    require(
        match or args.allow_new_input,
        "Quantized data differ from the reference. Do not reuse its comparison; "
        "use --allow-new-input only for a separately identified sensitivity.",
    )
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    out = args.output / "input.npz"
    np.savez_compressed(out, **fields)
    save_json(
        args.output / "prepared.json",
        dict(
            schema="openlbm-june2022-input-v1",
            script_sha256=sha_file(__file__),
            source_pressure=p_id,
            source_surface=s_id,
            source_bounds_utc=["2022-06-01T00:00:00Z", "2022-07-01T00:00:00Z"],
            candidate_member=CANDIDATE,
            candidate_file_sha256=sha_file(args.candidates),
            candidate_raw_sha256_le_f8_south_first=raw_q_sha,
            input_npz_sha256=sha_file(out),
            physical_sha256_le_f8=hashes,
            matches_tested_physical_input_bytes=match,
            axes_sha256_le_f8={k: sha_array(fields[k]) for k in GRID_KEYS},
            anchor_coslat_area_approx=anchors,
            constants=CONSTANTS,
            thermal_peak_K_day=float(fields["forcing_T"].max() * DAY),
            days=30,
            dt_seconds=DT,
            nominal_steps=30 * DAY // DT,
        ),
    )


def runtime_dispatch(model):
    require(os.environ.get("OPENLBM_SIMD") is None, "Unset OPENLBM_SIMD for this case")
    core = model._core
    require(core.has_avx2_analysis_panels_enabled, "Missing actual analysis-panel status")
    require(
        getattr(core, "has_avx2_analysis_packed_enabled", False),
        "Missing actual packed-analysis status",
    )
    packed = bool(core.avx2_analysis_packed_enabled())
    require(not packed, "Unexpected opt-in packed analysis")
    return dict(
        OPENLBM_SIMD=None,
        avx2_analysis_panels_enabled=bool(core.avx2_analysis_panels_enabled()),
        avx2_analysis_packed_enabled=packed,
    )


def run(args):
    require(os.environ.get("OPENLBM_SIMD") is None, "Unset OPENLBM_SIMD for this case")
    import openlbm
    from openlbm import DryLBM
    from openlbm.legacy_tintgr import LegacyTintgrDry

    require(args.days in (1, 30), "Use a one-day smoke or full 30-day case")
    prep = json.loads((args.prepared / "prepared.json").read_text())
    data_path = args.prepared / "input.npz"
    require(
        prep["schema"] == "openlbm-june2022-input-v1"
        and sha_file(data_path) == prep["input_npz_sha256"],
        "Prepared input checksum differs",
    )
    with np.load(data_path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    hashes = {k: sha_array(d[k]) for k in PHYS_KEYS}
    require(hashes == prep["physical_sha256_le_f8"], "Physical input identity mismatch")
    require(hashes == PINNED or args.allow_new_input, "Not the tested common physical input")
    require(
        all(np.array_equal(d[k], v) for k, v in grid().items()), "Input axes/configuration differ"
    )
    require(
        not any(
            np.any(d[k])
            for k in ("bs_q", "forcing_vor", "forcing_div", "forcing_dlnps", "forcing_ps_Pa_s")
        ),
        "Dry thermal-only case required",
    )

    # A fixed historical compatibility run is deliberately NOT default dry mode.
    thermal = 1 / (np.array([0.5, 0.5, 0.5, 5.0] + [30.0] * 14 + [1.0, 0.5]) * DAY)
    momentum = thermal + (
        1 + np.tanh((-8000 * np.log(SIGMA) + 8000 * np.log(SIGMA[-1])) / 7000)
    ) / (30 * DAY)
    cfg = dict(
        truncation=42,
        nlev=20,
        nlat=64,
        nlon=128,
        sigma=SIGMA,
        sigma_half=HALF,
        vertical_scheme="arakawa_suarez",
        hdiff_momentum_mode="historical_shifted",
        hdiff_order=2,
        hdiff_efold_sec=7197.12,
        pi_damping=0.0,
        physical_constants=CONSTANTS,
        transient_only=True,
        num_threads=1,
        rayleigh_vor=momentum,
        rayleigh_div=momentum,
        newtonian_T=thermal,
    )
    args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    outputs = {}
    with DryLBM(**cfg) as model:
        physical = model.get_physical_config()
        expected = dict(
            schema_version=1,
            **CONSTANTS,
            hdiff_order=2,
            hdiff_efold_sec=7197.12,
            hdiff_momentum_mode=2,
            pi_damping=0.0,
            vertical_scheme=2,
            transient_only=True,
        )
        require(
            physical == expected and model.num_threads == 1, "Actual physical configuration differs"
        )
        damping = model.get_damping_profiles()
        require(
            all(
                np.array_equal(damping[k], x)
                for k, x in (
                    ("rayleigh_vor", momentum),
                    ("rayleigh_div", momentum),
                    ("newtonian_T", thermal),
                )
            ),
            "Actual physical damping differs",
        )
        dispatch = runtime_dispatch(model)
        require(
            np.array_equal(model.sigma, SIGMA)
            and np.array_equal(model.sigma_half, HALF)
            and np.allclose(model.lat[::-1], d["lat_north_to_south"], atol=5e-6, rtol=0)
            and np.allclose(model.lon, d["lon"], atol=5e-6, rtol=0),
            "Unexpected native grid",
        )
        # Model API north/south convention is opposite to file/old GT3 convention.
        basic = {
            k: np.ascontiguousarray(d[x][..., ::-1, :])
            for k, x in [("u", "bs_u"), ("v", "bs_v"), ("T", "bs_T"), ("ps", "bs_ps_Pa")]
        }
        model.set_basic_state(**basic, spectral_truncate=False)
        require(
            not model.spectral_truncate
            and all(np.array_equal(model.get_basic_state()[k], v) for k, v in basic.items()),
            "Raw basic-state readback differs",
        )
        packed = model.state_grid_to_spec(T=np.ascontiguousarray(d["forcing_T"][:, ::-1, :]))
        blocks = packed.reshape(61, model.nmodes)
        require(
            not np.any(blocks[:40]) and not np.any(blocks[-1]) and np.any(blocks[40:60]),
            "Packed forcing not strictly thermal-only",
        )
        operation_calls = 0
        apply = model.apply_operator

        def counted(state):
            nonlocal operation_calls
            result = apply(state)
            operation_calls += 1
            return result

        model.apply_operator = counted
        historical = LegacyTintgrDry(
            model,
            dt=DT,
            f_spec=packed,
            historic_ke=True,
            vor_tau_days=1000.0,
            div_tau_days=1000.0,
            temperature_tau_days=1000.0,
        )
        full_diagnostics = args.diagnostics
        diagnostic_clock = []
        days = historical.days(total_days=args.days, diagnostics=full_diagnostics)
        for i, day in enumerate(days):
            require(
                operation_calls == (i + 1) * DAY // DT + 2, "Wrong historical operator-call count"
            )
            require(
                day.day_index == i
                and day.sample_count == (71 if i == 0 else 72)
                and day.duration_seconds == day.sample_count * DT
                and day.nominal_midpoint_seconds == i * DAY + DAY // 2,
                "Historical daily aggregation clock differs",
            )
            f = {k: getattr(day, k)[..., ::-1, :].copy() for k in ("u", "v", "T", "ps_Pa")}
            if full_diagnostics:
                require(
                    day.psi_chi_sample_count == 2 * day.sample_count
                    and day.psi_chi_duration_seconds == 2 * day.duration_seconds,
                    "Historical paired potential aggregation differs",
                )
                for key, attr in (
                    ("w_Pa_s", "W"),
                    ("z_m", "Z"),
                    ("psi_m2_s", "psi"),
                    ("chi_m2_s", "chi"),
                ):
                    value = getattr(day, attr)
                    require(value is not None and value.shape == f["T"].shape, "Missing diagnostic")
                    f[key] = value[..., ::-1, :].copy()
                diagnostic_clock.append(
                    dict(
                        day_index=i,
                        psi_chi_sample_count=day.psi_chi_sample_count,
                        psi_chi_duration_seconds=day.psi_chi_duration_seconds,
                    )
                )
            require(all(np.isfinite(a).all() for a in f.values()), "Non-finite response")
            name = f"day-{i + 1:02d}.npz"
            np.savez_compressed(args.output / name, **f)
            outputs[name] = sha_file(args.output / name)
        checkpoint = historical.checkpoint(day.terminal_history)
        require(
            checkpoint.bootstrap_stages == 2 and checkpoint.nominal_step == args.days * DAY // DT,
            "Wrong historical startup or endpoint",
        )
        name = "terminal-two-level.npz"
        np.savez_compressed(
            args.output / name,
            **{
                k: getattr(checkpoint, k)
                for k in (
                    "current_spec",
                    "previous_spec",
                    "current_pressure_anomaly_pa",
                    "previous_pressure_anomaly_pa",
                )
            },
        )
        outputs[name] = sha_file(args.output / name)
        model.apply_operator = apply
        # Explicit physical GA/GB states (not daily means), north-first.
        terminal = {}
        for tag, spec, pa in (
            ("GA", checkpoint.current_spec, checkpoint.current_pressure_anomaly_pa),
            ("GB", checkpoint.previous_spec, checkpoint.previous_pressure_anomaly_pa),
        ):
            x = spec.reshape(61, model.nmodes)
            u, v = model.vordiv_to_uv(x[:20], x[20:40])
            temperature = model.spec_to_grid_3d(x[40:60])
            for var, a in (("U", u), ("V", v), ("T", temperature), ("PS", pa)):
                require(np.isfinite(a).all(), "Non-finite terminal field")
                terminal[tag + var] = a[..., ::-1, :].copy()
        name = "terminal-physical.npz"
        np.savez_compressed(args.output / name, **terminal)
        outputs[name] = sha_file(args.output / name)
        dispatch_after = runtime_dispatch(model)
        require(dispatch_after == dispatch, "Native dispatch changed")
        name = "grid.npz"
        np.savez_compressed(args.output / name, **{k: d[k] for k in GRID_KEYS})
        outputs[name] = sha_file(args.output / name)
        receipt = dict(
            schema="openlbm-june2022-example-run-v1",
            input_npz_sha256=sha_file(data_path),
            physical_sha256_le_f8=hashes,
            matches_tested_physical_input_bytes=hashes == PINNED,
            package_version=openlbm.__version__,
            native_version=model.version,
            native_library_sha256=sha_file(model._core.path),
            configuration=physical,
            runtime_dispatch_before=dispatch,
            runtime_dispatch_after=dispatch_after,
            native_num_threads=model.num_threads,
            script_sha256=sha_file(__file__),
            actual_operator_calls=operation_calls,
            native_basic_sha256={k: sha_array(v) for k, v in model.get_basic_state().items()},
            damping_sha256={k: sha_array(v) for k, v in model.get_damping_profiles().items()},
            raw_basic_projection=False,
            packed_forcing_sha256_le_f8=sha_array(packed),
            historic_ke=True,
            vertical_diffusion_days=1000.0,
            nominal_steps=checkpoint.nominal_step,
            bootstrap_stages=checkpoint.bootstrap_stages,
            days=args.days,
            nominal_day_seconds=DAY,
            step_seconds=DT,
            first_day_samples=71,
            later_day_samples=72,
            first_day_averaging_seconds=71 * DT,
            outputs=outputs,
            scope="OpenLBM-only run, not an old/new comparison or exact paper reproduction",
        )
    if full_diagnostics:
        receipt["dry_diagnostic_units"] = {
            "w_Pa_s": "Pa s-1",
            "z_m": "m",
            "psi_m2_s": "m2 s-1",
            "chi_m2_s": "m2 s-1",
        }
        receipt["paired_potential_clock"] = diagnostic_clock
    save_json(args.output / "run.json", receipt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    a = commands.add_parser(
        "prepare", help="Validate source files and build fixed native dry input"
    )
    for key in ("pressure", "surface", "candidates", "output"):
        a.add_argument("--" + key, type=Path, required=True)
    a.add_argument("--allow-new-input", action="store_true")
    a.set_defaults(func=prepare)
    a = commands.add_parser("run", help="Run current OpenLBM on prepared native input")
    for key in ("prepared", "output"):
        a.add_argument("--" + key, type=Path, required=True)
    a.add_argument("--days", type=int, choices=(1, 30), default=1)
    a.add_argument(
        "--diagnostics",
        action="store_true",
        help="Include historical psi/chi, full-level pressure velocity W and height Z",
    )
    a.add_argument("--allow-new-input", action="store_true")
    a.set_defaults(func=run)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
