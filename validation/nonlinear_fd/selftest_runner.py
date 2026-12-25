# Standalone assert-based tests, intentionally matching the project test-assert convention.
# ruff: noqa: S101
"""Pure synthetic runner tests. Never construct OpenLBM or run atmospheric FD."""

from dataclasses import replace  # noqa: I001
import copy
import math
from pathlib import Path
import sys
import numpy as np


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected fail-closed validation")


def run(runner, refmod, ad):
    S = refmod.State
    assert "openlbm" not in sys.modules
    # Manifest schema tests use literal paths/hashes only. No real file access.
    placeholder = Path(Path(__file__).resolve().anchor) / "placeholder"
    literal = dict(
        schema_version=1,
        ready_after_pr_review=True,
        repo=str(placeholder / "not-a-repo"),
        library=str(placeholder / "never-load.so"),
        build_record=str(placeholder / "never-read.json"),
        git_commit="a" * 40,
        git_tree="b" * 40,
        native_sha256="c" * 64,
        oracle_sha256="d" * 64,
        adapter_sha256="e" * 64,
        runner_sha256="f" * 64,
        build_record_sha256="1" * 64,
        suite="smoke",
        policy=copy.deepcopy(runner.POLICY),
    )
    runner.check_manifest(literal)
    for changed in (
        {"ready_after_pr_review": False},
        {"git_commit": "main"},
        {"native_sha256": None},
        {"library": "relative/lib.so"},
        {"suite": "T170"},
        {"policy": {}},
    ):
        rejects(lambda: runner.check_manifest(literal | changed))  # noqa: B023
    # Literal policy math: inactive zero and spurious signal, active
    # agreement; a roundoff-dominated point cannot be accepted.
    zero = {"rms": 0.0, "linf": 0.0}
    assert runner.classify(zero, zero, zero, zero, "pi")["passed"]
    noise = {"rms": 1e-9, "linf": 1e-9}
    assert not runner.classify(zero, noise, noise, zero, "pi")["passed"]
    a = {"rms": 0.7, "linf": 0.8}
    e = {"rms": 1e-9, "linf": 2e-9}
    assert runner.classify(a, a, e, zero, "temp")["passed"]
    assert not runner.classify(a, a, e, a, "temp")["passed"]

    smoke = runner.case_plan(ad, "smoke")
    core = runner.case_plan(ad, "core")
    quad = runner.case_plan(ad, "quadrature")
    assert (len(smoke), len(core), len(quad)) == (5, 84, 8)
    all_ids = [c.case_id for c in smoke + core + quad]
    assert len(set(all_ids)) == len(all_ids)
    cfg = smoke[0].cfg
    sph, col = cfg.geometry()
    K, nm = cfg.K, sph.nmodes
    rev = replace(
        cfg,
        sigma=cfg.sigma[::-1],
        half=cfg.half[::-1],
        rv=cfg.rv[::-1],
        rd=cfg.rd[::-1],
        rt=cfg.rt[::-1],
    )
    for name in runner.direction_names("smoke"):
        hd = runner.make_direction(ad, S, cfg, name)
        hr = runner.make_direction(ad, S, rev, name)
        for field in ("vor", "div", "temp"):
            np.testing.assert_array_equal(getattr(hd, field), getattr(hr, field)[::-1])
        np.testing.assert_array_equal(hd.pi, hr.pi)
    assert runner.make_direction(ad, S, cfg, "pi_mean").pi[0] == 1e-3
    assert np.count_nonzero(runner.make_direction(ad, S, cfg, "vor_m1_im").pack()) == 1

    # A fake polynomial tendency with known exact analytic derivative,
    # unrelated to atmospheric physics. Tests epsilon sweeps, pair selection,
    # order classifier, nonsteady pressure product term, and negative case.
    from types import SimpleNamespace

    class Toy:
        sphere = sph
        column = col
        damping = SimpleNamespace(pi_damping=0.0)

        def tendency(self, state, diagnostics=True):
            q = state.pack()
            y = S.unpack(q + q * q + q * q * q, K, nm)
            # Literal toy pressure tendency (not a conservation law).
            diag = {"column_mass": -sph.synth(y.pi)} if diagnostics else {}
            return refmod.Tendency(y, {"toy": y}, diag)

    B = S.zeros(K, nm)
    B.pi[0] = 0.5
    h = S.zeros(K, nm)
    h.pi[0] = 0.25
    y = S.zeros(K, nm)
    y.pi[0] = (1 + 2 * 0.5 + 3 * 0.5**2) * 0.25
    result, best, fds = runner.compare_sweep(Toy(), S, B, h, y, ad)
    assert result["passed"] and best is not None
    assert result["central_order_status"]["pi"]["resolved_count"] > 0
    assert result["central_order_status"]["pi"]["consistent"]
    assert len(fds) == len(runner.EPS)
    # Must include nonsteady pi_h * F_pi(B), not just the L(h) term.
    expected = 100000.0 * math.exp(0.5) * (y.pi[0] + 0.25 * (0.5 + 0.5**2 + 0.5**3))
    first = result["epsilon_results"][0]["mass"]
    np.testing.assert_allclose(first["native_projected_tangent_Pa_per_s"], expected, rtol=2e-14)
    assert not first["mass_conservation_mask"]["projected_zero_test"]
    bad = S.unpack(y.pack(), K, nm)
    bad.pi[0] += 0.001
    failure, _, _ = runner.compare_sweep(Toy(), S, B, h, bad, ad, mass=False)
    assert not failure["passed"] and failure["common_adjacent_pass_pair"] is None
    # The new polynomial oracle gate also applies to a known literal toy C3.
    cubic = S.zeros(K, nm)
    cubic.pi[0] = h.pi[0] ** 3
    result2, _, _ = runner.compare_sweep(Toy(), S, B, h, y, ad, cubic=cubic)
    assert result2["passed"] and result2["central_order_status"]["pi"]["resolved_count"] > 0
    # Physical structural zero is checked algebraically, independent of native.
    ref = refmod.DrySigmaReference(sph, col, T_star=np.array([230.0, 250.0, 280.0]))
    for kind in ("vor", "div", "temp", "pi", "pi_mean", "temp_mean", "pi_m1_re"):
        hh = runner.make_direction(ad, S, cfg, kind)
        assert np.count_nonzero(runner.atmospheric_cubic_coefficient(ref, S, hh).pack()) == 0
    hh = runner.make_direction(ad, S, cfg, "mixed")
    assert np.count_nonzero(runner.atmospheric_cubic_coefficient(ref, S, hh).pack()) > 0
    print("Analytic cubic gate literal toy and atmospheric structural-zero directions PASS")

    # Pure toy polynomial with explicitly separated degree-3 and
    # degree-<=2 terms exercises the revised independent term identity.
    class SplitToy(Toy):
        def tendency(self, state, diagnostics=True):
            q = state.pack()
            y = S.unpack(q + q * q + q * q * q, K, nm)
            z = S.zeros(K, nm)
            terms = {
                "vertical_momentum_advection": S.unpack(q * q * q, K, nm),
                "vertical_temperature": z,
                "adiabatic_temperature": z,
                "other": S.unpack(q + q * q, K, nm),
            }
            return refmod.Tendency(
                y, terms, {"column_mass": -sph.synth(y.pi)} if diagnostics else {}
            )

    save = {}
    result3, _, _ = runner.compare_sweep(
        SplitToy(), S, B, h, y, ad, cubic=cubic, term_split=True, order_arrays=save
    )
    assert result3["passed"] and result3["central_order_status"]["pi"]["resolved_count"] > 0
    assert set(save) == {"cubic_bearing_fd", "degree_le2_fd"}
    print("Separated polynomial toy: total + cubic-bearing + noncubic drift gates PASS")
    # JSON must succeed using strict finite encoding.
    import json

    json.dumps(result, allow_nan=False)
    json.dumps(failure, allow_nan=False)
    assert "openlbm" not in sys.modules
    print("literal manifest 6 negative paths, policy zero/active/roundoff, plans 5/84/8 PASS")
    print(
        "both sigma orders exact perturbation packing, toy cubic order and nonsteady pressure term PASS"  # noqa: E501
    )
    print("injected wrong tangent rejected; strict failure/success JSON serializable PASS")
    print("No production import, native action, formal atmospheric FD, or lab access.")
