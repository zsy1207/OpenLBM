# Standalone assert-based tests, intentionally matching the project test-assert convention.
# ruff: noqa: S101
"""Synthetic boundary checks only; no OpenLBM module or native library."""

from types import SimpleNamespace  # noqa: F401, I001
import math
import sys
import numpy as np
from nonlinear_reference import State, Tendency
from adapter_preparation import (
    CaseConfig,
    assert_geometry,
    capture_effective_base,
    checked_state,
    configure_case,
    input_grids,
    synthetic_base,
    direction,
    field_metrics,
    central_tangent,
    P_REF,
)

assert "openlbm" not in sys.modules


class ReadbackOnly:
    """An intentionally minimal dummy of the frozen public getter contract."""

    def __init__(self, cfg, sph, col):
        self.truncation = cfg.degree
        self.nlat = cfg.nlat
        self.nlon = cfg.nlon
        self.nlev = cfg.K
        self.nmodes = sph.nmodes
        self.state_size = (3 * cfg.K + 1) * sph.nmodes
        self.lat = np.rad2deg(np.arcsin(sph.mu))
        self.lon = np.rad2deg(sph.lon)
        self.gauss_weights = sph.lat_weights.copy()
        self.sigma = np.array(cfg.sigma)
        self.sigma_half = np.array(cfg.half)
        self.dsigma = np.abs(np.diff(self.sigma_half))
        self.vertical_scheme = 0 if cfg.scheme == "simmons_burridge" else 1
        self.hdiff_momentum_mode = 0 if cfg.momentum_mode == "shifted" else 1
        self.hdiff_efold_sec = cfg.hdiff_efold_sec
        self._d = dict(
            rayleigh_vor=np.array(cfg.rv),
            rayleigh_div=np.array(cfg.rd),
            newtonian_T=np.array(cfg.rt),
        )
        self._set = False

    @property
    def hydro_G(self):
        raise AssertionError("production G access forbidden")

    @property
    def omega_W(self):
        raise AssertionError("production W access forbidden")

    def get_damping_profiles(self):
        return self._d.copy()

    def get_basic_state(self):
        return {k: a.copy() for k, a in self._b.items()}

    def set_basic_state(self, u, v, T, ps, *, spectral_truncate):
        self._set = spectral_truncate
        self._b = dict(u=u.copy(), v=v.copy(), T=T.copy(), ps=ps.copy())

    def set_basic_state_rest(self, T, ps):
        self._set = "rest"
        sh = (self.nlev, self.nlat, self.nlon)
        self._b = dict(
            u=np.zeros(sh),
            v=np.zeros(sh),
            T=np.broadcast_to(np.asarray(T)[:, None, None], sh).copy(),
            ps=np.full(sh[1:], ps),
        )

    def apply_operator(self, *args):
        raise AssertionError("native action forbidden in preparation selftest")

    def spec_to_grid_2d(self, *args):
        raise AssertionError("native transform forbidden")

    def grid_to_spec_2d(self, *args):
        raise AssertionError("native transform forbidden")

    def vordiv_to_uv(self, *args):
        raise AssertionError("native transform forbidden")

    def uv_to_vordiv(self, *args):
        raise AssertionError("native transform forbidden")


def rejects(fn):
    try:
        fn()
    except (ValueError, AssertionError):
        return
    raise AssertionError("expected rejection")


def cfg_for(descending, scheme):
    s = (0.08, 0.34, 0.85)
    h = (0.0, 0.2, 0.6, 1.0)
    rv = (1e-6, 2e-6, 3e-6)
    rd = (4e-6, 5e-6, 6e-6)
    rt = (2e-5, 1e-5, 3e-5)
    if descending:
        s, h, rv, rd, rt = (x[::-1] for x in (s, h, rv, rd, rt))
    return CaseConfig(
        3, 8, 16, s, h, scheme, rv, rd, rt, pi_damping=1e-6, hdiff_order=4, hdiff_efold_sec=86400.0
    )


max_recovered = 0.0
counts = 0
for reverse in (False, True):
    for scheme in ("simmons_burridge", "legacy_midpoint"):
        cfg = cfg_for(reverse, scheme)
        sph, col = cfg.geometry()
        model = ReadbackOnly(cfg, sph, col)
        assert_geometry(model, cfg, sph, col)
        for kind, path in (
            ("rest_iso", "rest"),
            ("rest_strat", "rest"),
            ("zonal", "projected"),
            ("asymmetric", "projected"),
            ("asymmetric", "representable_raw"),
        ):
            exact = synthetic_base(cfg, kind)
            recovered, ref, info = configure_case(model, cfg, exact, path=path)
            assert (
                model._set == {"rest": "rest", "projected": True, "representable_raw": False}[path]
            )
            np.testing.assert_allclose(recovered.vor, exact.vor, rtol=3e-12, atol=2e-20)
            np.testing.assert_allclose(recovered.div, exact.div, rtol=3e-12, atol=2e-20)
            np.testing.assert_allclose(recovered.temp, exact.temp, rtol=3e-12, atol=3e-11)
            np.testing.assert_allclose(recovered.pi, exact.pi, rtol=3e-12, atol=3e-14)
            np.testing.assert_allclose(
                col.from_tb(ref.T_star), exact.temp[:, 0], atol=1e-11, rtol=1e-13
            )
            for info_k in info.values():
                max_recovered = max(max_recovered, float(np.max(info_k["linf_abs"])))
            counts += 1
        # Verify no inappropriate projection of significantly non-bandlimited raw T.
        lat_mu = np.sin(np.deg2rad(model.lat))
        model._b["T"][0] += (
            2.0 * np.cos(5 * np.deg2rad(model.lon))[None, :] * (1 - lat_mu**2)[:, None]
        )
        rejects(lambda: capture_effective_base(model, cfg, sph, col))  # noqa: B023
        model._b = input_grids(synthetic_base(cfg, "asymmetric"), sph, cfg.K)
        model._b["ps"][0, 0] = 0.1
        rejects(lambda: capture_effective_base(model, cfg, sph, col))  # noqa: B023
        model._b = input_grids(synthetic_base(cfg, "asymmetric"), sph, cfg.K)
        model.lon += 0.25
        rejects(lambda: assert_geometry(model, cfg, sph, col))  # noqa: B023
        model.lon -= 0.25
        model._d["rayleigh_vor"] = model._d["rayleigh_vor"][::-1]
        rejects(lambda: assert_geometry(model, cfg, sph, col))  # noqa: B023

# Manual flat coefficient offsets, not a round trip alone.
cfg = cfg_for(False, "simmons_burridge")
sph, col = cfg.geometry()
K, nm = cfg.K, sph.nmodes
s = State.zeros(K, nm)
s.vor[0, 2] = 11.0
s.div[1, 5] = -22.0
s.temp[2, 7] = 33.0
s.pi[4] = 0.019
p = checked_state(s, K, nm)
expected = np.zeros((3 * K + 1) * nm)
expected[[2, (K + 1) * nm + 5, (2 * K + 2) * nm + 7, 3 * K * nm + 4]] = [11, -22, 33, 0.019]
np.testing.assert_array_equal(p, expected)
np.testing.assert_array_equal(State.unpack(p, K, nm).pack(), expected)
assert sph.idx(0, 3) == 3 and sph.idx(1, 2) == 6 and sph.idx(1, 2, True) == 7
s.vor[0, 0] = 1e-310
rejects(lambda: checked_state(s, K, nm))
assert direction(cfg, "pi_mean").pi[0] == 0.001
for name in ("vor", "div", "temp", "pi", "mixed", "pi_mean"):
    d = direction(cfg, name)
    checked_state(d, K, nm)
    assert np.count_nonzero(d.pack())
    np.testing.assert_array_equal(d.pack(), direction(cfg, name).pack())

# Independent manual pressure ratio: pi is log pressure, not Pa/ps0.
p_state = State.zeros(K, nm)
p_state.temp[:, 0] = 260
p_state.pi[0] = math.log(1.1)
np.testing.assert_allclose(input_grids(p_state, sph, K)["ps"], 1.1 * P_REF, rtol=3e-15)


# Synthetic polynomial test of the central-difference wrapper only, not the
# atmospheric nonlinear tendency or native apply.
class Polynomial:
    sphere = sph
    column = col

    def tendency(self, state, diagnostics=False):
        q = state.pack()
        t = State.unpack(q + q * q + q * q * q, K, nm)
        return Tendency(t, {"toy": t})


B = State.zeros(K, nm)
B.pi[0] = 0.5
d = State.zeros(K, nm)
d.pi[0] = 0.25
for eps in (0.1, 0.05):
    c, terms = central_tangent(Polynomial(), B, d, eps)
    expected_tangent = (1 + 2 * 0.5 + 3 * 0.5**2) * 0.25 + eps**2 * 0.25**3
    np.testing.assert_allclose(c.pi[0], expected_tangent, rtol=1e-13)
    np.testing.assert_array_equal(c.pack(), terms["toy"].pack())
metrics = field_metrics(
    Polynomial(), State.zeros(K, nm), d, dict(vor=1e-15, div=1e-15, temp=1e-10, pi=1e-9)
)
assert metrics["vor"]["near_zero_rms_pass"]
assert metrics["pi"]["relative_rms"] is None and not metrics["pi"]["near_zero_rms_pass"]
assert np.isclose(metrics["pi"]["error_rms"], 0.25)
print(f"adapter synthetic readback: {counts} cases (2 orders × 2 schemes × 5 paths)")  # noqa: RUF001
print(f"largest reconstruction absolute (mixed units; only descriptive): {max_recovered:.5g}")
print(
    "exact flat offsets, explicit damping, bad coordinates/rates, raw out-of-band, pressure, toy central and zero metrics PASS"  # noqa: E501
)
assert "openlbm" not in sys.modules
print("no OpenLBM import, no production transforms or operators, no formal FD/case run")
