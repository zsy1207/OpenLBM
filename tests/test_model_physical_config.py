"""Tests for the proposed resolved config readback and fixed basic-state lifetime."""

import ctypes
import warnings

import numpy as np
import pytest
from openlbm import DryLBM
from openlbm.core import OpenLBMConfigV2, VerticalScheme

_FIELDS = {"radius", "omega", "gravity", "r_gas", "cp", "p_ref"}
_EXPLICIT = {
    "radius": 6300000.0,
    "omega": 6.9e-5,
    "gravity": 9.7,
    "r_gas": 287.5,
    "cp": 1003.25,
    "p_ref": 102000.0,
}


def test_physical_config_default_native_and_detached():
    with DryLBM(truncation=2, nlev=2, num_threads=1) as m:
        # The independent construction defaults are read directly via the
        # actual native V2 function, not copied from Python constants.
        cfg = OpenLBMConfigV2()
        m._check(
            m._lib.openlbm_default_config_v2(
                ctypes.byref(cfg), ctypes.sizeof(cfg), m.truncation, m.nlev
            )
        )
        got = m.get_physical_config()
        assert got["schema_version"] == 1
        assert got["transient_only"] is False
        assert got["vertical_scheme"] == int(m.vertical_scheme)
        assert got["hdiff_momentum_mode"] == int(m.hdiff_momentum_mode)
        for key in _FIELDS | {"hdiff_order", "hdiff_efold_sec", "pi_damping"}:
            assert got[key] == getattr(cfg, key)
        got["radius"] = 1.0
        assert m.get_physical_config()["radius"] == cfg.radius
        assert m.basic_state_revision == 0


@pytest.mark.parametrize("transient", [False, True])
def test_explicit_constants_actual_geometry_operator_and_damping(transient):
    s = np.array([0.15, 0.65])
    h = np.array([0.0, 0.35, 1.0])
    options = {
        "truncation": 3,
        "nlev": 2,
        "sigma": s,
        "sigma_half": h,
        "num_threads": 1,
        "vertical_scheme": VerticalScheme.ARAKAWA_SUAREZ,
        "hdiff_order": 3,
        "hdiff_efold_sec": 12345.0,
        "pi_damping": 1e-7,
        "transient_only": transient,
        "rayleigh_vor": np.array([2e-6, 3e-6]),
        "rayleigh_div": np.array([4e-6, 5e-6]),
        "newtonian_T": np.array([6e-6, 7e-6]),
    }
    args = _EXPLICIT.copy()
    with DryLBM(**options, physical_constants=args) as a:
        args["radius"] = 1.0
        cfg = a.get_physical_config()
        assert cfg["schema_version"] == 1 and cfg["transient_only"] is transient
        assert {k: cfg[k] for k in _FIELDS} == _EXPLICIT
        assert cfg["hdiff_order"] == 3 and cfg["hdiff_efold_sec"] == 12345.0
        assert cfg["pi_damping"] == 1e-7
        np.testing.assert_array_equal(a.get_basic_state()["ps"], _EXPLICIT["p_ref"])
        # Independent Exner hydrostatic coefficients from actual custom R/cp.
        cp = _EXPLICIT["cp"]
        kappa = _EXPLICIT["r_gas"] / cp
        full = s**kappa
        half = h**kappa
        alpha = (half[1:] - full) / full
        beta = (full - half[:-1]) / full
        expected = np.array([[cp * alpha[0], cp * (alpha[1] + beta[1])], [0.0, cp * alpha[1]]])
        np.testing.assert_allclose(a.hydro_G, expected, rtol=2e-13, atol=1e-13)
        drag = a.get_damping_profiles()
        np.testing.assert_array_equal(drag["rayleigh_vor"], options["rayleigh_vor"])
        # Radius changes actual spectral derivative/velocity, not just a
        # Python label. Same vorticity coefficient yields U proportional a.
        vor = np.zeros((a.nlev, a.nmodes))
        vor[:, 1] = 1e-6
        div = np.zeros_like(vor)
        u, v = a.vordiv_to_uv(vor, div)
        with DryLBM(
            **options,
            physical_constants={**_EXPLICIT, "radius": 2 * _EXPLICIT["radius"]},
        ) as b:
            u2, v2 = b.vordiv_to_uv(vor, div)
            np.testing.assert_allclose(u2, 2 * u, rtol=2e-13, atol=1e-14)
            np.testing.assert_allclose(v2, 2 * v, rtol=2e-13, atol=1e-14)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"radius": 6370000.0},
        {**_EXPLICIT, "unrecognized": 1.0},
        {**_EXPLICIT, "radius": True},
        {**_EXPLICIT, "omega": np.inf},
        {**_EXPLICIT, "cp": np.nan},
        {**_EXPLICIT, "r_gas": 0.0},
        {**_EXPLICIT, "gravity": -1.0},
        {**_EXPLICIT, "radius": "6370000"},
    ],
)
def test_reject_ambiguous_or_invalid_physical_mapping(bad):
    with pytest.raises((ValueError, TypeError)):
        DryLBM(truncation=2, nlev=2, num_threads=1, physical_constants=bad)


def test_basic_revision_only_successful_mutation_and_close():
    m = DryLBM(truncation=2, nlev=2, num_threads=1)
    try:
        assert m.basic_state_revision == 0
        old_config = m.get_physical_config()
        m.set_basic_state_rest(T0_profile=np.array([230.0, 280.0]), ps0=96000.0)
        assert m.basic_state_revision == 1
        b = m.get_basic_state()
        assert m.basic_state_revision == 1
        m.apply_operator(np.zeros(m.state_size))
        assert m.basic_state_revision == 1
        # Ordinary shape validation must leave the genuine configured state
        # and revision unchanged, and not silently consume one generation.
        with pytest.raises(ValueError):
            m.set_basic_state(T=np.ones((1, 1, 1)))
        assert m.basic_state_revision == 1
        m.set_basic_state(**b)
        assert m.basic_state_revision == 2
        m.set_basic_state(**b, spectral_truncate=True)
        assert m.basic_state_revision == 3 and m.spectral_truncate is True
        m.truncate_basic_state()
        assert m.basic_state_revision == 4 and m.spectral_truncate is True
        assert m.get_physical_config() == old_config
    finally:
        m.close()
    with pytest.raises(RuntimeError, match="closed"):
        m.get_physical_config()
    with pytest.raises(RuntimeError, match="closed"):
        _ = m.basic_state_revision


@pytest.mark.parametrize("omega", [0.0, -7.3e-5])
def test_explicit_finite_rotation_direction(omega):
    with DryLBM(
        truncation=2,
        nlev=1,
        num_threads=1,
        physical_constants={**_EXPLICIT, "omega": omega},
    ) as m:
        assert m.get_physical_config()["omega"] == omega
        assert np.isfinite(m.apply_operator(np.zeros(m.state_size))).all()


def test_explicit_omega_changes_actual_coriolis_tendency():
    # Same synthetic dry rest state, same spectral perturbation, only real
    # native rotation direction changes. Isolate its odd contribution.
    results = []
    for omega in (-6.9e-5, 0.0, 6.9e-5):
        with DryLBM(
            truncation=3,
            nlev=2,
            num_threads=1,
            transient_only=True,
            physical_constants={**_EXPLICIT, "omega": omega},
        ) as m:
            x = np.zeros((3 * m.nlev + 1, m.nmodes))
            x[: m.nlev, 2] = 1e-6
            results.append(m.apply_operator(x.ravel()))
    negative, zero, positive = results
    delta = positive - zero
    assert np.linalg.norm(delta) > 0
    np.testing.assert_allclose(delta, zero - negative, rtol=2e-13, atol=1e-22)


def test_checked_revision_warnings_rollback_and_commit():
    # The native checked path aborts without committing when sub-truncation
    # exceeds the warning threshold. A warning promoted to an error still
    # leaves the exact old state and revision, whereas the accepted explicit
    # fallback commits once, not twice.
    with DryLBM(truncation=3, nlev=2, num_threads=1) as m:
        assert m._core.has_set_basic_state_grid_checked
        before = m.get_basic_state()
        phi = np.deg2rad(m.lat)[None, :, None]
        lam = np.deg2rad(m.lon)[None, None, :]
        unresolved = before["T"] + 3 * np.cos(phi) ** 4 * np.cos(4 * lam)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with pytest.raises(UserWarning, match="sub-truncation"):
                m.set_basic_state(T=unresolved)
        assert m.basic_state_revision == 0
        np.testing.assert_array_equal(m.get_basic_state()["T"], before["T"])
        with pytest.warns(UserWarning, match="sub-truncation"):
            m.set_basic_state(T=unresolved)
        assert m.basic_state_revision == 1
        np.testing.assert_array_equal(m.get_basic_state()["T"], unresolved)
        # No-warning native checked commit still increments exactly once.
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            m.set_basic_state(**before)
        assert m.basic_state_revision == 2
        bad = before["ps"].copy()
        bad[0, 0] = -1.0
        with pytest.raises(RuntimeError):
            m.set_basic_state(ps=bad)
        assert m.basic_state_revision == 2
        np.testing.assert_array_equal(m.get_basic_state()["ps"], before["ps"])
