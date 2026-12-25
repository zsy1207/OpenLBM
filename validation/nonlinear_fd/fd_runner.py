#!/usr/bin/env python3
# Mathematical Unicode operators intentionally preserve the reviewed docstrings.
# ruff: noqa: RUF002
"""Post-freeze, independent low-T finite-difference validation entry.

No native run on import, --plan or --self-test. --execute requires an explicit
verified local build lock and a fresh output directory. The owner must authorize
the research run after review; this script cannot attest that PR review is over.
"""

from __future__ import annotations  # noqa: I001

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

# Process-local environment, before NumPy or OpenMP can initialize.
for name in (
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ["OMP_DYNAMIC"] = "FALSE"

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ORACLE = (HERE / "nonlinear_reference.py").resolve()
ADAPTER = (HERE / "adapter_preparation.py").resolve()
PRECOND_BYTES = 64 << 20  # physical apply never uses it; explicit and bounded.
R_TOL = 1e-7
ABS_FLOORS = {"vor": 1e-18, "div": 1e-18, "temp": 1e-12, "pi": 1e-14}
UNITS = {"vor": "s^-2", "div": "s^-2", "temp": "K s^-1", "pi": "s^-1"}
EPS = (0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125, 0.001, 0.0003, 0.0001, 1e-5, 1e-6, 1e-7)
DIRECTIONS = ("vor", "div", "temp", "pi", "mixed", "pi_mean")
SEED = 1031
# This is a predeclared validation proposal; not an empirical tolerance claim.
# Values may be revised only from a documented independent roundoff/truncation
# analysis before a subsequent, separate manifest/run, not inside a failed run.
POLICY = dict(
    relative_tolerance=R_TOL,
    absolute_floors=ABS_FLOORS,
    epsilon=list(EPS),
    roundoff_factor=64,
    roundoff_budget_fraction=0.25,
    minimum_adjacent_passes=2,
    central_order_range=[1.5, 2.5],
    central_order_resolution_multiplier=10.0,
    order_model="independent analytic atmospheric cubic coefficient",
    resolved_cubic_vector_relative_max=0.1,
    zero_cubic_drift="sum of existing field budgets",
    mixed_requires_at_least_one_resolved_cubic_triplet=True,
    order_signal="independent cubic-bearing centered term difference; raw total and degree<=2 drift checked",  # noqa: E501
    cubic_bearing_roundoff="sum of individual cubic-bearing F term magnitudes",
    cubic_bearing_terms=[
        "vertical_momentum_advection",
        "vertical_temperature",
        "adiabatic_temperature",
    ],
)
FIELDS = tuple(ABS_FLOORS)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require_hash(value, n, label):
    if not isinstance(value, str) or re.fullmatch(f"[0-9a-f]{{{n}}}", value) is None:
        raise ValueError(f"missing/invalid locked {label}")
    return value


def load_json(path):
    def reject_nonfinite(token):
        raise ValueError(f"nonfinite JSON token {token}")

    def unique(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError(f"duplicate JSON key {k}")
            d[k] = v
        return d

    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        parse_constant=reject_nonfinite,
        object_pairs_hook=unique,
    )


def check_manifest(m):
    if not isinstance(m, dict) or m.get("schema_version") != 1:
        raise ValueError("unsupported FD lock manifest version")
    if m.get("ready_after_pr_review") is not True:
        raise ValueError("no approved post-review build lock")
    for name, n in (
        ("git_commit", 40),
        ("git_tree", 40),
        ("native_sha256", 64),
        ("oracle_sha256", 64),
        ("adapter_sha256", 64),
        ("runner_sha256", 64),
        ("build_record_sha256", 64),
    ):
        require_hash(m.get(name), n, name)
    for name in ("repo", "library", "build_record"):
        if not isinstance(m.get(name), str) or not m[name] or not Path(m[name]).is_absolute():
            raise ValueError(f"{name} must be an explicit absolute local path")
    if m.get("suite") not in ("smoke", "core", "quadrature"):
        raise ValueError("suite must be explicitly smoke, core, or quadrature")
    if m.get("policy") != POLICY:
        raise ValueError("manifest must lock this exact predeclared FD policy")
    return m


def git(repo, *args):
    env = os.environ.copy()
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_OPTIONAL_LOCKS="0")
    # Ignore local hooks, external diff, LFS filters or scripts; only metadata
    # and raw tracked files are read. Never git fetch, checkout or build.
    return subprocess.run(  # noqa: S603, UP022
        ["git", "-C", str(repo), *args],  # noqa: S607
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        timeout=30,
    ).stdout


def verified_file(path, expected, label):
    p = Path(path).resolve(strict=True)
    if not p.is_file() or sha(p) != expected:
        raise ValueError(f"{label} SHA mismatch")
    return p


def verify_lock(m):
    check_manifest(m)
    repo = Path(m["repo"]).resolve(strict=True)
    if Path(git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve() != repo:
        raise ValueError("repo must be exactly the frozen source root")
    if git(repo, "rev-parse", "HEAD").decode().strip() != m["git_commit"]:
        raise ValueError("working HEAD differs from locked reviewed commit")
    if git(repo, "rev-parse", "HEAD^{tree}").decode().strip() != m["git_tree"]:
        raise ValueError("tracked tree differs from locked tree")
    # No tracked changes or untracked import shadowing. An ignored build
    # directory is allowed; the exact binary is independently hashed.
    if git(repo, "status", "--porcelain=v1", "--untracked-files=all"):
        raise ValueError("checkout is not clean; use a fresh reviewed checkout")
    lib = verified_file(m["library"], m["native_sha256"], "native library")
    record = verified_file(m["build_record"], m["build_record_sha256"], "build record")
    br = load_json(record)
    for key in ("git_commit", "git_tree", "native_sha256"):
        if br.get(key) != m[key]:
            raise ValueError(f"build record mismatch at {key}")
    if not br.get("toolchain") or not br.get("build_options"):
        raise ValueError("build record must include compiler/toolchain and build options")
    verified_file(ORACLE, m["oracle_sha256"], "independent nonlinear reference")
    verified_file(ADAPTER, m["adapter_sha256"], "independent adapter")
    verified_file(__file__, m["runner_sha256"], "FD runner")
    package = repo / "python/openlbm"
    # Verify all source-package Python byte streams before import; reject
    # unexpected ignored .py/.pyc/.so that could shadow a tracked module.
    tracked = {
        p.decode()
        for p in git(repo, "ls-tree", "-r", "--name-only", "HEAD", "python/openlbm").splitlines()
        if p
    }
    found = {
        p.relative_to(repo).as_posix()
        for p in package.rglob("*")
        if p.is_file()
        and ("__pycache__" not in p.parts)
        and p.suffix in (".py", ".pyc", ".so", ".pyd")
    }
    expected = {p for p in tracked if Path(p).suffix in (".py", ".pyc", ".so", ".pyd")}
    if (
        found != expected
        or not {"python/openlbm/__init__.py", "python/openlbm/model.py", "python/openlbm/core.py"}
        <= found
    ):
        raise ValueError("unexpected or missing package source/binary; use fresh source checkout")
    source_hashes = {}
    for rel in sorted(found):
        local = repo / rel
        if local.resolve() != local:
            raise ValueError("symlinked package source not accepted")
        raw = git(repo, "show", "HEAD:" + rel)
        if local.read_bytes() != raw:
            raise ValueError(f"Python source differs from exact locked Git blob: {rel}")
        source_hashes[rel] = sha(local)
    # Refuse stale pycache, even if ignored; do not delete any user files.
    if any(package.rglob("__pycache__")):
        raise ValueError("use fresh checkout without __pycache__")
    return repo, lib, br, source_hashes


def load_drafts():
    for name, path in (("nonlinear_reference", ORACLE), ("adapter_preparation", ADAPTER)):
        if name in sys.modules and Path(sys.modules[name].__file__).resolve() != path:
            raise RuntimeError(f"unexpected imported module {name}")
        sys.path.insert(0, str(path.parent))
    ref = importlib.import_module("nonlinear_reference")
    ad = importlib.import_module("adapter_preparation")
    if Path(ref.__file__).resolve() != ORACLE or Path(ad.__file__).resolve() != ADAPTER:
        raise RuntimeError("independent module import path mismatch")
    return ref, ad


def case_plan(ad, suite):
    @dataclass(frozen=True)
    class Planned:
        case_id: str
        cfg: object
        base: str
        path: str
        pair: str | None = None

    def config(t, reverse, scheme, damped, quadrature_factor=1, momentum="shifted", power=2):
        if t == 3:
            sigma = (0.08, 0.34, 0.85)
            half = (0.0, 0.2, 0.6, 1.0)
            nlat, nlon = 8, 16
        elif t == 7:
            sigma = (0.05, 0.2, 0.45, 0.72, 0.92)
            half = (0.0, 0.12, 0.32, 0.58, 0.84, 1.0)
            nlat, nlon = 16, 32
        else:
            raise ValueError("unsupported tiny verification truncation")
        rv = tuple((1.2 + v) * 1e-6 if damped else 0.0 for v in sigma)
        rd = tuple((2.3 + 0.7 * v) * 1e-6 if damped else 0.0 for v in sigma)
        rt = tuple((1.5 + 0.5 * v) * 1e-5 if damped else 0.0 for v in sigma)
        if reverse:
            sigma, half, rv, rd, rt = (a[::-1] for a in (sigma, half, rv, rd, rt))
        return ad.CaseConfig(
            t,
            nlat * quadrature_factor,
            nlon * quadrature_factor,
            sigma,
            half,
            scheme,
            rv,
            rd,
            rt,
            pi_damping=1e-6 if damped else 0.0,
            hdiff_order=power,
            hdiff_efold_sec=43200.0 if damped else 0.0,
            momentum_mode=momentum,
        )

    cases = []
    if suite == "smoke":
        for k, base, path, reverse, scheme, damped, momentum in (
            ("riso", "rest_iso", "rest", False, "simmons_burridge", False, "shifted"),
            ("rstrat", "rest_strat", "rest", True, "legacy_midpoint", True, "legacy"),
            ("zonal", "zonal", "projected", False, "simmons_burridge", True, "shifted"),
            ("asym", "asymmetric", "projected", False, "simmons_burridge", False, "shifted"),
            ("raw", "asymmetric", "representable_raw", True, "legacy_midpoint", False, "shifted"),
        ):
            cases.append(
                Planned(
                    "T3_" + k,
                    config(
                        3,
                        reverse,
                        scheme,
                        damped,
                        momentum=momentum,
                        power=(4 if momentum == "legacy" else 2),
                    ),
                    base,
                    path,
                )
            )
    elif suite == "core":
        for t in (3, 7):
            for reverse in (False, True):
                for scheme in ("simmons_burridge", "legacy_midpoint"):
                    for damped in (False, True):
                        c = config(t, reverse, scheme, damped, momentum="shifted", power=2)
                        for base, path in (
                            ("rest_iso", "rest"),
                            ("rest_strat", "rest"),
                            ("zonal", "projected"),
                            ("asymmetric", "projected"),
                            ("asymmetric", "representable_raw"),
                        ):
                            case_id = f"T{t}_{'bottom' if reverse else 'top'}_{scheme}_{int(damped)}_{base}_{path}"  # noqa: E501
                            cases.append(Planned(case_id, c, base, path))
        # Separate diffusion controls: change only the declared scheme or
        # order relative to a damped, ordinary asymmetric SB core case.
        for momentum, power in (("legacy", 2), ("shifted", 1), ("shifted", 4), ("legacy", 4)):
            cases.append(
                Planned(
                    f"T3_diffusion_{momentum}_p{power}",
                    config(3, False, "simmons_burridge", True, momentum=momentum, power=power),
                    "asymmetric",
                    "projected",
                )
            )
    elif suite == "quadrature":
        for t in (3, 7):
            for base, path in (("zonal", "projected"), ("asymmetric", "projected")):
                group = f"T{t}_{base}"
                for fac in (1, 2):
                    cases.append(
                        Planned(
                            f"{group}_grid{fac}",
                            config(t, False, "simmons_burridge", False, fac),
                            base,
                            path,
                            group,
                        )
                    )
    else:
        raise ValueError("unknown suite")
    return cases


def direction_names(suite):
    # Explicit individual spherical-mode controls in the smallest smoke run,
    # including the imaginary-column sign, thermal mean and pure m=0.
    return (
        DIRECTIONS + ("vor_m1_im", "div_m0_n1", "temp_mean", "pi_m1_re")  # noqa: RUF005
        if suite == "smoke"
        else DIRECTIONS
    )


def make_direction(ad, S, cfg, name):
    if name in DIRECTIONS:
        # Same physically indexed perturbation for reversed user layer order.
        if cfg.sigma[0] > cfg.sigma[-1]:
            canonical = replace(
                cfg,
                sigma=cfg.sigma[::-1],
                half=cfg.half[::-1],
                rv=cfg.rv[::-1],
                rd=cfg.rd[::-1],
                rt=cfg.rt[::-1],
            )
            h = ad.direction(canonical, name, SEED)
            return S(h.vor[::-1].copy(), h.div[::-1].copy(), h.temp[::-1].copy(), h.pi.copy())
        return ad.direction(cfg, name, SEED)
    sphere, _ = cfg.geometry()
    h = S.zeros(cfg.K, sphere.nmodes)
    k = int(np.argmin(np.abs(np.asarray(cfg.sigma) - 0.34)))
    if name == "vor_m1_im":
        h.vor[k, sphere.idx(1, 1, True)] = math.sqrt(2.0) / sphere.radius
    elif name == "div_m0_n1":
        h.div[k, sphere.idx(0, 1)] = math.sqrt(2.0) / sphere.radius
    elif name == "temp_mean":
        h.temp[k, 0] = 1.0
    elif name == "pi_m1_re":
        h.pi[sphere.idx(1, 1)] = 1e-3
    else:
        raise ValueError("unknown direction")
    return h


def quant(ref, state, ad):
    """Area×actual layer thickness RMS, and grid Linf. No mixed-unit norm."""
    sph, col = ref.sphere, ref.column
    ds = col.from_tb(col.ds)
    out = {}
    for field in FIELDS:
        g = sph.synth(getattr(state, field))
        bylayer = ad.rms_grid(g, sph.weight)
        if field == "pi":
            rms = float(bylayer)
        else:
            scale = float(np.max(bylayer))
            rms = scale * math.sqrt(float(ds @ ((bylayer / scale) ** 2))) if scale else 0.0
        peak = float(np.max(np.abs(g)))
        if not math.isfinite(rms) or not math.isfinite(peak):
            raise FloatingPointError("nonfinite metric")
        out[field] = {"rms": rms, "linf": peak}
    return out


def subst(ref, S, base, d, eps):
    return S.unpack(base.pack() + eps * d.pack(), ref.column.nlev, ref.sphere.nmodes)


def diff(ref, S, a, b, scale=1.0):
    p = (a.pack() - b.pack()) * scale
    if not np.all(np.isfinite(p)):
        raise FloatingPointError("nonfinite difference")
    return S.unpack(p, ref.column.nlev, ref.sphere.nmodes)


def classify(r, n, e, roundoff, field):
    limits = {q: ABS_FLOORS[field] + R_TOL * r[q] for q in ("rms", "linf")}
    reliable = all(roundoff[q] <= POLICY["roundoff_budget_fraction"] * limits[q] for q in limits)
    passed = reliable and all(e[q] <= limits[q] for q in limits)
    return dict(
        SI_unit=UNITS[field],
        reference=r,
        native=n,
        error=e,
        limit=limits,
        roundoff_estimate=roundoff,
        relative={q: e[q] / r[q] if r[q] > ABS_FLOORS[field] else None for q in limits},
        reference_near_zero={q: r[q] <= ABS_FLOORS[field] for q in limits},
        reliable=reliable,
        passed=passed,
    )


def physical_mass(ref, state, tendency):
    """Area-mean Pa/s of projected pressure tendency and raw mass flux."""
    sph = ref.sphere
    pg = sph.synth(state.pi)
    ps = 100000.0 * np.exp(pg)
    projected = sph.synth(tendency.total.pi)
    raw = -tendency.diagnostics["column_mass"] - ref.damping.pi_damping * pg

    def one(v):
        f = ps * v
        mean = float(f @ sph.weight)
        absolute = float(np.abs(f) @ sph.weight)
        return {
            "mean_Pa_per_s": mean,
            "abs_mean_Pa_per_s": absolute,
            "relative_flux_imbalance": abs(mean) / absolute if absolute > 1e-15 else None,
            "near_zero_flux": absolute <= 1e-15,
        }

    return dict(projected=one(projected), unprojected=one(raw))


def order_diagnostics(records, ref, S, fds, ad):
    """Central FD differences on consecutive exact halving triplets only."""
    out = {f: [] for f in FIELDS}
    for i in range(len(records) - 2):
        a, b, c = records[i : i + 3]
        if not (
            math.isclose(a["epsilon"], 2 * b["epsilon"], rel_tol=1e-13)
            and math.isclose(b["epsilon"], 2 * c["epsilon"], rel_tol=1e-13)
        ):
            continue
        d1 = quant(ref, diff(ref, S, fds[i], fds[i + 1]), ad)
        d2 = quant(ref, diff(ref, S, fds[i + 1], fds[i + 2]), ad)
        for f in FIELDS:
            r1 = (
                a["fields"][f]["roundoff_estimate"]["rms"]
                + b["fields"][f]["roundoff_estimate"]["rms"]
            )
            r2 = (
                b["fields"][f]["roundoff_estimate"]["rms"]
                + c["fields"][f]["roundoff_estimate"]["rms"]
            )
            u, v = d1[f]["rms"], d2[f]["rms"]
            resolved = u > 10 * r1 and v > 10 * r2 and u > 0 and v > 0
            slope = math.log2(u / v) if resolved else None
            out[f].append(
                dict(
                    epsilon_triplet=[a["epsilon"], b["epsilon"], c["epsilon"]],
                    difference_1=u,
                    difference_2=v,
                    resolved=resolved,
                    observed_order=slope,
                )
            )
    flags = {}
    for f, rows in out.items():
        resolved = [r for r in rows if r["resolved"]]
        flags[f] = dict(
            resolved_count=len(resolved),
            consistent=(not resolved or all(1.5 <= r["observed_order"] <= 2.5 for r in resolved)),
            interpretation="resolved cubic term"
            if resolved
            else "linear/quadratic or roundoff-limited",
        )
    return out, flags


def atmospheric_cubic_coefficient(ref, S, h):
    """Exact epsilon^3 coefficient of independent dry F(B+epsilon h).

    This is NOT a linearization and does not use native L. Only the
    bilinear pressure advection A_hh times h in sigma advection or
    adiabatic conversion is cubic; every other nonlinear term has degree
    <=2. Independent dense layer mass/face and sphere formulas suffice.
    """
    sph, col = ref.sphere, ref.column
    K, nm = col.nlev, sph.nmodes
    if (not np.any(h.pi[1:])) or (not np.any(h.vor) and not np.any(h.div)):
        # Structural zero (e.g. pure temperature, pure pressure or
        # pure wind), not a measured small number or a fitted slope.
        return S.zeros(K, nm)
    vor, div, T = (col.to_tb(np.asarray(x)) for x in (h.vor, h.div, h.temp))
    u, v = sph.velocity(vor, div)
    pix, piy = sph.grad(h.pi)
    ahh = u * pix + v * piy
    _, _, _, scaled, wp2 = col.mass_diagnostics(np.zeros_like(ahh), ahh)
    Tg = sph.synth(T)
    advu, advv, advt = (col.vertical_advection(x, scaled) for x in (u, v, Tg))
    return S(
        col.from_tb(sph.curl(-advu, -advv)),
        col.from_tb(sph.divergence(-advu, -advv)),
        col.from_tb(sph.project(-advt + (col.r_gas / ref.cp) * Tg * wp2)),
        np.zeros(nm),
    )


def analytic_order_diagnostics(records, ref, S, fds, ad, cubic, bearing=None, remainder=None):
    """Proven cubic identity on cubic-bearing centered term differences.

    The cubic-bearing subset is exactly the two vertical advections and
    adiabatic thermodynamic conversion. Hydrostatic geopotential, kinetic
    energy, pressure reference/departure, absolute vorticity, horizontal T,
    column mass and linear damping have degree <=2. Their centered
    derivative is constant in exact arithmetic. Testing order on the
    bearing subset avoids subtracting almost equal total derivatives after
    projection of huge purely linear scalar fields. The *total* FD vs
    native gate is unchanged. Additionally test total−predicted, bearing−
    predicted, and noncubic zero drift against the original combined field
    budgets at every reliable exact halving triplet.
    """
    separate = bearing is not None
    if separate and remainder is None:
        raise ValueError("missing degree<=2 FD terms")
    if not separate:
        bearing = fds
        remainder = [S.zeros(ref.column.nlev, ref.sphere.nmodes) for _ in fds]
    out = {f: [] for f in FIELDS}
    magnitude = quant(ref, cubic, ad)
    exact_zero = {f: not np.any(getattr(cubic, f)) for f in FIELDS}
    K, nm = ref.column.nlev, ref.sphere.nmodes
    for i in range(len(records) - 2):
        a, b, c = records[i : i + 3]
        ea, eb, ec = (r["epsilon"] for r in (a, b, c))
        if not (
            math.isclose(ea, 2 * eb, rel_tol=1e-13) and math.isclose(eb, 2 * ec, rel_tol=1e-13)
        ):
            continue
        t1 = diff(ref, S, fds[i], fds[i + 1])
        t2 = diff(ref, S, fds[i + 1], fds[i + 2])
        d1 = diff(ref, S, bearing[i], bearing[i + 1])
        d2 = diff(ref, S, bearing[i + 1], bearing[i + 2])
        r01 = diff(ref, S, remainder[i], remainder[i + 1])
        r02 = diff(ref, S, remainder[i + 1], remainder[i + 2])
        p1 = S.unpack((ea * ea - eb * eb) * cubic.pack(), K, nm)
        p2 = S.unpack((eb * eb - ec * ec) * cubic.pack(), K, nm)
        obs1, obs2 = quant(ref, d1, ad), quant(ref, d2, ad)
        total1, total2 = quant(ref, t1, ad), quant(ref, t2, ad)
        rem1, rem2 = quant(ref, r01, ad), quant(ref, r02, ad)
        pred1, pred2 = quant(ref, p1, ad), quant(ref, p2, ad)
        err1, err2 = quant(ref, diff(ref, S, d1, p1), ad), quant(ref, diff(ref, S, d2, p2), ad)
        terr1, terr2 = quant(ref, diff(ref, S, t1, p1), ad), quant(ref, diff(ref, S, t2, p2), ad)
        for f in FIELDS:

            def rou(z, q):
                return (
                    z["cubic_bearing_roundoff"][f][q]  # noqa: B023
                    if separate
                    else z["fields"][f]["roundoff_estimate"][q]  # noqa: B023
                )

            r1 = {q: rou(a, q) + rou(b, q) for q in ("rms", "linf")}
            r2 = {q: rou(b, q) + rou(c, q) for q in ("rms", "linf")}
            lim1 = {q: a["fields"][f]["limit"][q] + b["fields"][f]["limit"][q] for q in r1}
            lim2 = {q: b["fields"][f]["limit"][q] + c["fields"][f]["limit"][q] for q in r2}
            rel1 = {q: err1[f][q] / pred1[f][q] if pred1[f][q] > 0 else None for q in r1}
            rel2 = {q: err2[f][q] / pred2[f][q] if pred2[f][q] > 0 else None for q in r2}
            reliable = all(z["fields"][f]["reliable"] for z in (a, b, c))
            resolved = not exact_zero[f] and all(
                pred1[f][q] > 10 * r1[q]
                and pred2[f][q] > 10 * r2[q]
                and pred1[f][q] > 0
                and pred2[f][q] > 0
                for q in r1
            )
            u, v = obs1[f]["rms"], obs2[f]["rms"]
            slope = math.log2(u / v) if resolved and u > 0 and v > 0 else None
            poly_ok = not resolved or (
                slope is not None
                and 1.5 <= slope <= 2.5
                and all(rel1[q] <= 0.1 and rel2[q] <= 0.1 for q in r1)
            )
            drift_ok = not reliable or all(
                max(err1[f][q], terr1[f][q], rem1[f][q]) <= lim1[q]
                and max(err2[f][q], terr2[f][q], rem2[f][q]) <= lim2[q]
                for q in r1
            )
            out[f].append(
                dict(
                    epsilon_triplet=[ea, eb, ec],
                    analytic_cubic_zero=exact_zero[f],
                    resolved=resolved,
                    observed_order=slope,
                    cubic_bearing_difference_1=obs1[f],
                    cubic_bearing_difference_2=obs2[f],
                    total_difference_1=total1[f],
                    total_difference_2=total2[f],
                    degree_le2_difference_1=rem1[f],
                    degree_le2_difference_2=rem2[f],
                    predicted_difference_1=pred1[f],
                    predicted_difference_2=pred2[f],
                    polynomial_error_1=err1[f],
                    polynomial_error_2=err2[f],
                    total_minus_predicted_1=terr1[f],
                    total_minus_predicted_2=terr2[f],
                    relative_polynomial_error_1=rel1,
                    relative_polynomial_error_2=rel2,
                    roundoff_estimate_1=r1,
                    roundoff_estimate_2=r2,
                    original_budget_sum_1=lim1,
                    original_budget_sum_2=lim2,
                    reliable=reliable,
                    polynomial_consistent=poly_ok,
                    drift_within_original_budget=drift_ok,
                )
            )
    flags = {}
    for f, rows in out.items():
        count = sum(a["resolved"] for a in rows)
        flags[f] = dict(
            resolved_count=count,
            analytic_cubic_zero=exact_zero[f],
            cubic_coefficient_magnitude=magnitude[f],
            consistent=all(
                a["polynomial_consistent"] and a["drift_within_original_budget"] for a in rows
            ),
            interpretation=(
                "analytically degree <=2; no order-2 slope required"
                if exact_zero[f]
                else "resolved independent cubic-bearing difference"
                if count
                else "analytically nonzero cubic, below cancellation resolution"
            ),
        )
    return out, flags


def compare_sweep(
    ref, S, B, h, native, ad, *, mass=True, cubic=None, term_split=False, order_arrays=None
):
    """No production calls here. Native is an already frozen comparison vector."""
    K, nm = ref.column.nlev, ref.sphere.nmodes
    f0 = ref.tendency(B, diagnostics=mass)
    mag0 = quant(ref, f0.total, ad)
    m_native = quant(ref, native, ad)
    records = []
    fds = []
    native_vec = native.pack()
    bearing_fds = []
    degree2_fds = []
    cubic_names = tuple(POLICY["cubic_bearing_terms"])
    if term_split:
        if cubic is None or not all(k in f0.terms for k in cubic_names):
            raise ValueError("independent atmosphere cubic term split unavailable")
        base_bearing = {k: quant(ref, f0.terms[k], ad) for k in cubic_names}
    if mass:
        base_mass = physical_mass(ref, B, f0)
        ps = 100000.0 * np.exp(ref.sphere.synth(B.pi))
        pip = ref.sphere.synth(h.pi)
        pf0 = ref.sphere.synth(f0.total.pi)
        native_mass = float((ps * (ref.sphere.synth(native.pi) + pip * pf0)) @ ref.sphere.weight)
    else:
        base_mass = native_mass = None
    for eps in EPS:
        bplus = subst(ref, S, B, h, eps)
        bminus = subst(ref, S, B, h, -eps)
        plus = ref.tendency(bplus, diagnostics=mass)
        minus = ref.tendency(bminus, diagnostics=mass)
        fd = diff(ref, S, plus.total, minus.total, 1 / (2 * eps))
        qfd = quant(ref, fd, ad)
        qerr = quant(ref, diff(ref, S, fd, native), ad)
        qp = quant(ref, plus.total, ad)
        qm = quant(ref, minus.total, ad)
        # Cancellation estimate, heuristic, not a proof of error bounds;
        # points near it are ineligible for the required pass pair.
        rou = {
            f: {
                q: float(64 * np.finfo(float).eps * (qp[f][q] + qm[f][q] + mag0[f][q]) / eps)
                for q in ("rms", "linf")
            }
            for f in FIELDS
        }
        fields = {f: classify(qfd[f], m_native[f], qerr[f], rou[f], f) for f in FIELDS}
        fremainder = S.unpack(plus.total.pack() - f0.total.pack() - eps * native_vec, K, nm)
        tdiff = {
            name: diff(ref, S, value, minus.terms[name], 1 / (2 * eps))
            for name, value in plus.terms.items()
        }
        termsum = S.unpack(np.sum(np.stack([v.pack() for v in tdiff.values()]), axis=0), K, nm)
        record = dict(
            epsilon=eps,
            fields=fields,
            all_pass=all(a["passed"] for a in fields.values()),
            forward_remainder=quant(ref, fremainder, ad),
            forward_remainder_over_eps2=quant(ref, S.unpack(fremainder.pack() / eps**2, K, nm), ad),
            term_fd_magnitude={name: quant(ref, v, ad) for name, v in tdiff.items()},
            total_vs_sum_term_roundoff=quant(ref, diff(ref, S, fd, termsum), ad),
        )
        if term_split:
            bearing = S.unpack(
                np.sum(np.stack([tdiff[k].pack() for k in cubic_names]), axis=0), K, nm
            )
            degree2 = S.unpack(
                np.sum(
                    np.stack([v.pack() for k, v in tdiff.items() if k not in cubic_names]), axis=0
                ),
                K,
                nm,
            )
            bearing_fds.append(bearing)
            degree2_fds.append(degree2)
            pm = {k: quant(ref, plus.terms[k], ad) for k in cubic_names}
            mmag = {k: quant(ref, minus.terms[k], ad) for k in cubic_names}
            record["cubic_bearing_roundoff"] = {
                f: {
                    q: float(
                        64
                        * np.finfo(float).eps
                        * sum(
                            pm[k][f][q] + mmag[k][f][q] + base_bearing[k][f][q] for k in cubic_names
                        )
                        / eps
                    )
                    for q in ("rms", "linf")
                }
                for f in FIELDS
            }
            record["cubic_bearing_fd_magnitude"] = quant(ref, bearing, ad)
            record["degree_le2_fd_magnitude"] = quant(ref, degree2, ad)
        if mass:
            mp = physical_mass(ref, bplus, plus)
            mm = physical_mass(ref, bminus, minus)
            central_mass = {
                mode: (mp[mode]["mean_Pa_per_s"] - mm[mode]["mean_Pa_per_s"]) / (2 * eps)
                for mode in ("projected", "unprojected")
            }
            projected_tangent = float(
                (ps * (ref.sphere.synth(fd.pi) + pip * pf0)) @ ref.sphere.weight
            )
            # No forced zero criterion for a projected nonlinear mass equation:
            # exp(pi) and projected products are not band-limited. No claim of
            # conservation for damping, either. Report same-convention tangent.
            mass_limit = float(np.max(ps)) * fields["pi"]["limit"]["linf"]
            flux_scale = float(
                (np.abs(ps * (ref.sphere.synth(native.pi) + pip * pf0))) @ ref.sphere.weight
            )
            mass_diff = native_mass - projected_tangent
            mass_pass = abs(mass_diff) <= mass_limit + 64 * np.finfo(float).eps * flux_scale
            record["mass"] = dict(
                central_mass=central_mass,
                oracle_projected_tangent_Pa_per_s=projected_tangent,
                native_projected_tangent_Pa_per_s=native_mass,
                difference_Pa_per_s=mass_diff,
                comparison_bound_Pa_per_s=mass_limit,
                same_convention_pass=bool(mass_pass),
                projected_native_flux_scale_Pa_per_s=flux_scale,
                relative_native_oracle_difference=abs(mass_diff) / flux_scale
                if flux_scale > 1e-15
                else None,
                # Mask any zero-mass-conservation assertion: only
                # undamped unprojected identity is mathematically
                # relevant, and quadrature still needs a study.
                mass_conservation_mask={
                    "damping_active": ref.damping.pi_damping != 0.0,
                    "projected_zero_test": False,
                    "unprojected_continuous_zero_expected": ref.damping.pi_damping == 0.0,
                },
            )
            record["all_pass"] = record["all_pass"] and bool(mass_pass)
        # Fail before committing a nonfinite/nonserializable partial result.
        json.dumps(record, allow_nan=False)
        records.append(record)
        fds.append(fd)
    pairs = [
        i for i in range(len(records) - 1) if records[i]["all_pass"] and records[i + 1]["all_pass"]
    ]
    od, of = (
        order_diagnostics(records, ref, S, fds, ad)
        if cubic is None
        else analytic_order_diagnostics(
            records,
            ref,
            S,
            fds,
            ad,
            cubic,
            bearing_fds if term_split else None,
            degree2_fds if term_split else None,
        )
    )
    if term_split and order_arrays is not None:
        order_arrays["cubic_bearing_fd"] = np.stack([x.pack() for x in bearing_fds])
        order_arrays["degree_le2_fd"] = np.stack([x.pack() for x in degree2_fds])
    ok = bool(pairs) and all(v["consistent"] for v in of.values())
    # Choose a *predeclared, deterministic* first pair, never best fit.
    pair = [records[pairs[0]]["epsilon"], records[pairs[0] + 1]["epsilon"]] if pairs else None
    chosen = fds[pairs[0] + 1] if pairs else None
    result = dict(
        passed=ok,
        common_adjacent_pass_pair=pair,
        central_order=od,
        central_order_status=of,
        epsilon_results=records,
        base_mass=base_mass,
        interpretation="projected pressure mass diagnostic; not steady compatibility or gauge test",
    )
    return result, chosen, fds


def write_json(path, object):
    # JSON has no NaN/Inf. Write atomically inside the new, run-owned dir.
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(object, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def checkpoint_case(out, report, case_result):
    """Atomically persist only this case; large completed cases are not rewritten.

    The complete run.json has the original schema and final content. If a
    direction/case fails, also persist the complete current report immediately.
    Each replacement leaves the prior version intact if interrupted.
    """
    root = out / "checkpoint"
    root.mkdir(exist_ok=True)
    # Header contains no growing case list. Native version can change from
    # None to the observed version after creating the first model.
    write_json(root / "header.json", {k: v for k, v in report.items() if k != "cases"})
    index = len(report["cases"]) - 1
    if index < 0 or report["cases"][index] is not case_result:
        raise RuntimeError("checkpoint must be the last active case")
    write_json(root / f"case-{index:04d}.json", case_result)
    if case_result["status"] == "fail" or any(
        d["passed"] is False for d in case_result["directions"]
    ):
        # Never leave an observed acceptance failure only in a partial shard.
        write_json(out / "run.json", report)


def recover_checkpoint(out):
    """Read valid atomic shards after interruption; NEVER infer a completed pass."""
    root = out / "checkpoint"
    header = load_json(root / "header.json")
    paths = sorted(root.glob("case-*.json"))
    if "cases" in header or not paths:
        raise ValueError("no valid incremental case checkpoint")
    cases = []
    ids = set()
    for index, p in enumerate(paths):
        if p.name != f"case-{index:04d}.json":
            raise ValueError("missing or unexpected case checkpoint")
        c = load_json(p)
        if (
            c["case_id"] in ids
            or c["status"] not in ("started", "pass", "fail")
            or not isinstance(c["directions"], list)
        ):
            raise ValueError("invalid case checkpoint")
        # A previously completed case must precede the final in-progress case.
        if cases and cases[-1]["status"] == "started":
            raise ValueError("nonfinal case incomplete")
        ids.add(c["case_id"])
        cases.append(c)
    # A shard may contain all passed cases if interrupted before final lock
    # and serialization; recovery can never turn that into acceptance.
    return {
        **header,
        "status": "partial_checkpoint",
        "cases": cases,
        "recovery_note": "diagnostic only; no completed run or final source-lock assertion",
    }


def assert_public_constants(pkg, lib):
    import ctypes

    binding = pkg.OpenLBMLib(str(lib))
    if not binding.has_config_v2:
        raise RuntimeError("frozen library lacks public sized V2 config")
    cfg = pkg.OpenLBMConfigV2()
    rc = binding.lib.openlbm_default_config_v2(ctypes.byref(cfg), ctypes.sizeof(cfg), 3, 3)
    if (
        rc
        or cfg.struct_size != ctypes.sizeof(cfg)
        or cfg.abi_version != pkg.OPENLBM_CONFIG_V2_ABI_VERSION
    ):
        raise RuntimeError("public V2 defaults/binding layout mismatch")
    expected = {
        "radius": 6371000.0,
        "omega": 7.292115e-5,
        "gravity": 9.80665,
        "r_gas": 287.05,
        "cp": 1004.64,
        "p_ref": 100000.0,
    }
    actual = {k: float(getattr(cfg, k)) for k in expected}
    if actual != expected:
        raise RuntimeError(f"native SI defaults differ: {actual}")
    return dict(
        constants=actual, abi_version=int(cfg.abi_version), struct_size=int(cfg.struct_size)
    )


def native_run(m, out, report):
    repo, lib, br, source_hashes = verify_lock(m)
    refmod, ad = load_drafts()
    if any(key == "openlbm" or key.startswith("openlbm.") for key in sys.modules):
        raise RuntimeError("OpenLBM already imported; execute in a fresh process")
    sys.path.insert(0, str(repo / "python"))
    pkg = importlib.import_module("openlbm")
    for name, mod in list(sys.modules.items()):
        if name == "openlbm" or name.startswith("openlbm."):
            if not hasattr(mod, "__file__") or Path(mod.__file__).resolve().relative_to(
                repo / "python/openlbm"
            ).as_posix() not in {
                Path(p).relative_to("python/openlbm").as_posix() for p in source_hashes
            }:
                raise RuntimeError(f"unexpected loaded OpenLBM module {name}")
    public_config = assert_public_constants(pkg, lib)
    report["provenance"] = {
        "public_native_config": public_config,
        "manifest": m,
        "build_record": br,
        "python_source_sha256": source_hashes,
        "python": sys.version,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "env_threads": {
            k: os.environ[k]
            for k in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS")
        },
        "precond_max_bytes": PRECOND_BYTES,
        "native_library_loaded_path": str(lib),
        "native_version": None,
    }
    report["cases"] = []
    pair_cache = {}
    for case in case_plan(ad, m["suite"]):
        cfg = case.cfg
        case_result = dict(
            case_id=case.case_id,
            base_kind=case.base,
            path=case.path,
            config=asdict(cfg),
            status="started",
            directions=[],
        )
        report["cases"].append(case_result)
        checkpoint_case(out, report, case_result)
        arrays = {}
        with pkg.DryLBM(
            **cfg.native_kwargs(), lib_path=str(lib), precond_max_bytes=PRECOND_BYTES
        ) as model:
            report["provenance"]["native_version"] = model.version
            sphere, col = cfg.geometry()
            case_result["basis_gate_max_abs"] = ad.assert_basis_against_public_transforms(
                model, sphere
            )
            target = ad.synthetic_base(cfg, case.base)
            B, ref, reconstruction = ad.configure_case(model, cfg, target, path=case.path)
            case_result["effective_base_reconstruction"] = reconstruction
            arrays.update(
                base_requested=target.pack(),
                base_effective=B.pack(),
                T_star_user=col.from_tb(ref.T_star),
                sigma=np.array(cfg.sigma),
                sigma_half=np.array(cfg.half),
                lat_deg=np.rad2deg(np.arcsin(sphere.mu)),
                lon_deg=np.rad2deg(sphere.lon),
                gaussian_weights=sphere.lat_weights.copy(),
            )
            for k, v in model.get_basic_state().items():
                arrays["base_grid_" + k] = v
            diagnostics = ref.tendency(B).diagnostics
            case_result["base_active_features"] = {
                name: float(np.max(np.abs(diagnostics[name])))
                for name in ("omega_over_p_tb", "scaled_face_sigma_dot_tb", "M_tb", "u_tb", "v_tb")
            }
            if case.base == "asymmetric" and (
                case_result["base_active_features"]["omega_over_p_tb"] <= 1e-12
                or case_result["base_active_features"]["scaled_face_sigma_dot_tb"] <= 1e-12
            ):
                raise RuntimeError("asymmetric case has vacuous vertical/adiabatic base dynamics")
            for name in direction_names(m["suite"]):
                h = make_direction(ad, refmod.State, cfg, name)
                y = ad.native_physical_action(
                    model, cfg, h
                )  # one physical L per h; NEVER solve/gauge
                cubic = atmospheric_cubic_coefficient(ref, refmod.State, h)
                separated = {}
                rec, chosen, fds = compare_sweep(
                    ref,
                    refmod.State,
                    B,
                    h,
                    y,
                    ad,
                    cubic=cubic,
                    term_split=True,
                    order_arrays=separated,
                )
                for key, value in separated.items():
                    arrays[name + "_" + key] = value
                if name == "mixed":
                    resolved = sum(
                        v["resolved_count"] for v in rec["central_order_status"].values()
                    )
                    rec["mixed_cubic_resolved_count"] = resolved
                    if resolved == 0:
                        rec["passed"] = False
                        rec["mixed_cubic_failure"] = (
                            "test failed to resolve an independently predicted cubic contribution"
                        )
                rec.update(direction=name, seed=SEED)
                if name == "pi_mean" and cfg.pi_damping == 0:
                    # Explicit null gauge in the physical action. This does
                    # not remove an output n=0 log-pressure tendency in general.
                    q = quant(ref, y, ad)
                    rec["uniform_pi_null"] = {k: q[k] for k in FIELDS}
                    if not all(q[k]["linf"] <= ABS_FLOORS[k] for k in FIELDS):
                        rec["passed"] = False
                case_result["directions"].append(rec)
                arrays[name + "_direction"] = h.pack()
                arrays[name + "_analytic_cubic"] = cubic.pack()
                arrays[name + "_native"] = y.pack()
                arrays[name + "_oracle_eps"] = np.stack([x.pack() for x in fds])
                if chosen is not None:
                    arrays[name + "_oracle_selected"] = chosen.pack()
                if case.pair:
                    # Quadrature comparisons use a fixed epsilon common to
                    # both grids, not individually chosen favorable points.
                    i = EPS.index(0.00625)
                    key = (case.pair, name)
                    if key not in pair_cache:
                        pair_cache[key] = (B.pack(), h.pack(), y.pack(), fds[i].pack())
                    else:
                        b1, h1, y1, f1 = pair_cache[key]
                        np.testing.assert_array_equal(h1, h.pack())
                        old_base = refmod.State.unpack(b1, cfg.K, sphere.nmodes)
                        # Base state units, not tendency units and not one
                        # enormous temperature coefficient hiding wind error.
                        qb0 = quant(ref, old_base, ad)
                        qbe = quant(ref, diff(ref, refmod.State, B, old_base), ad)
                        base_absolute = {"vor": 1e-16, "div": 1e-16, "temp": 1e-8, "pi": 1e-12}
                        if any(
                            qbe[k][q] > base_absolute[k] + 2e-11 * qb0[k][q]
                            for k in FIELDS
                            for q in ("rms", "linf")
                        ):
                            raise ValueError(
                                "oversampling changed effective base materially per field"
                            )
                        rec["quadrature_base_difference"] = qbe
                        metrics = {}
                        for label, first, second in (
                            ("native", y1, y.pack()),
                            ("oracle_at_fixed_eps", f1, fds[i].pack()),
                        ):
                            a = refmod.State.unpack(first, cfg.K, sphere.nmodes)
                            b = refmod.State.unpack(second, cfg.K, sphere.nmodes)
                            qa, qb, qe = (
                                quant(ref, a, ad),
                                quant(ref, b, ad),
                                quant(ref, diff(ref, refmod.State, a, b), ad),
                            )
                            metrics[label] = {
                                k: classify(qa[k], qb[k], qe[k], {"rms": 0.0, "linf": 0.0}, k)
                                for k in FIELDS
                            }
                        rec["quadrature_comparison"] = metrics
                        if not all(v["passed"] for d in metrics.values() for v in d.values()):
                            rec["passed"] = False
                checkpoint_case(out, report, case_result)
        case_result["status"] = (
            "pass" if all(d["passed"] for d in case_result["directions"]) else "fail"
        )
        file = out / (case.case_id + ".npz")
        np.savez_compressed(file, **arrays)
        case_result["arrays"] = {"file": file.name, "sha256": sha(file)}
        checkpoint_case(out, report, case_result)
    # Detect changed reviewed source/native/draft across run; no stale verdict.
    if (
        sha(lib) != m["native_sha256"]
        or sha(ORACLE) != m["oracle_sha256"]
        or sha(ADAPTER) != m["adapter_sha256"]
        or sha(__file__) != m["runner_sha256"]
        or git(repo, "rev-parse", "HEAD").decode().strip() != m["git_commit"]
    ):
        raise RuntimeError("frozen input changed during FD run")
    if git(repo, "status", "--porcelain=v1", "--untracked-files=all"):
        raise RuntimeError("source changed during FD run")
    return all(c["status"] == "pass" for c in report["cases"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", choices=("smoke", "core", "quadrature"))
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--execute", action="store_true")
    group.add_argument("--recover-checkpoint", type=Path, metavar="RUN_DIRECTORY")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.recover_checkpoint:
        if a.manifest or a.output:
            p.error("recovery only reads the specified run directory")
        print(json.dumps(recover_checkpoint(a.recover_checkpoint), indent=2, allow_nan=False))
        return 0
    if a.self_test or a.plan:
        if a.manifest or a.output:
            p.error("plan/self-test never load an execution manifest or output path")
        refmod, ad = load_drafts()
        if a.self_test:
            from selftest_runner import run

            run(sys.modules[__name__], refmod, ad)
        else:
            print(
                json.dumps(
                    [
                        dict(
                            case_id=c.case_id,
                            config=asdict(c.cfg),
                            base=c.base,
                            path=c.path,
                            pair=c.pair,
                            directions=direction_names(a.plan),
                        )
                        for c in case_plan(ad, a.plan)
                    ],
                    indent=2,
                    allow_nan=False,
                )
            )
        return 0
    if not a.manifest or not a.output:
        p.error("--execute requires approved lock manifest and fresh output directory")
    # Do not implicitly create parent folders or overwrite/collide with results.
    a.output.mkdir(exist_ok=False)
    report = {
        "status": "started",
        "policy": POLICY,
        "tendency_units": UNITS,
        "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(a.output / "run.json", report)
    exitcode = 2
    try:
        m = load_json(a.manifest)
        report["manifest_sha256"] = sha(a.manifest)
        ok = native_run(m, a.output, report)
        report["status"] = "pass" if ok else "failed_acceptance"
        exitcode = 0 if ok else 2
    except Exception as exc:  # noqa: BLE001
        report.update(
            status="failed_execution", failure={"type": type(exc).__name__, "message": str(exc)}
        )
    report["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        write_json(a.output / "run.json", report)
    except (TypeError, ValueError, OverflowError) as exc:
        # Preserve the last valid checkpoint and emit a minimal failure JSON
        # if an unexpected nonfinite/nonserializable record cannot be encoded.
        last = a.output / "run.json"
        previous = a.output / "previous_valid_checkpoint.json"
        if last.exists():
            last.replace(previous)
        write_json(
            last,
            {
                "status": "failed_execution",
                "policy": POLICY,
                "failure": {"type": "ReportSerializationFailure", "message": str(exc)},
                "partial_checkpoint": previous.name if previous.exists() else None,
                "incremental_checkpoint": "checkpoint"
                if (a.output / "checkpoint" / "header.json").exists()
                else None,
            },
        )
        exitcode = 2
    return exitcode


if __name__ == "__main__":
    raise SystemExit(main())
