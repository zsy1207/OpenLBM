"""Tests for quadratic-grid detection/warnings and opt-in basic-state truncation."""

from __future__ import annotations

import ctypes
import warnings

import numpy as np
import openlbm.core as core
import pytest
from openlbm import DryLBM
from openlbm.core import get_lib


def _make_t21_wavenumber25_wind(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    nlev: int,
    amplitude_ms: float = 10.0,
) -> np.ndarray:
    """Construct a pure sub-truncation (m=25 > T=21) basic-state zonal wind."""
    lat_rad = np.deg2rad(lat_deg)
    lon_rad = np.deg2rad(lon_deg)
    u_2d = amplitude_ms * (np.cos(lat_rad)[:, None] ** 2) * np.cos(25.0 * lon_rad)[None, :]
    return np.ascontiguousarray(
        np.broadcast_to(u_2d[None, :, :], (nlev, len(lat_deg), len(lon_deg)))
    )


def _make_wavenumber4_temp_perturbation(
    model: DryLBM,
    amplitude_k: float = 1.0,
) -> np.ndarray:
    """Construct a resolved m=4 temperature perturbation whose advection by m=25 wind aliases to m=21."""
    lat_rad = np.deg2rad(model.lat)
    lon_rad = np.deg2rad(model.lon)
    t_2d = amplitude_k * (np.cos(lat_rad)[:, None] ** 4) * np.sin(4.0 * lon_rad)[None, :]
    t_3d = np.ascontiguousarray(
        np.broadcast_to(t_2d[None, :, :], (model.nlev, model.nlat, model.nlon))
    )
    return model.state_grid_to_spec(T=t_3d)


def test_c_api_is_grid_quadratic_and_null_handle() -> None:
    lib = get_lib().lib
    assert lib.openlbm_is_grid_quadratic(None) == 0
    assert lib.openlbm_truncate_basic_state(None) == -1

    with DryLBM(truncation=21, nlev=5) as m_quad:
        assert lib.openlbm_is_grid_quadratic(m_quad._handle) == 1
        assert m_quad.is_quadratic_grid is True

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM(truncation=14, nlev=5, nlat=16, nlon=32) as m_lin:
            assert lib.openlbm_is_grid_quadratic(m_lin._handle) == 0
            assert m_lin.is_quadratic_grid is False
    assert any(issubclass(w.category, UserWarning) for w in caught)


def test_linear_grid_t14_warns_with_quadratic_minimum() -> None:
    with pytest.warns(UserWarning) as record:
        with DryLBM(truncation=14, nlev=5, nlat=16, nlon=32) as model:
            assert model.is_quadratic_grid is False
            assert model.nlat == 16
            assert model.nlon == 32

    assert len(record) == 1
    msg = str(record[0].message)
    assert "(16, 32)" in msg
    assert "(22, 64)" in msg
    assert "T14" in msg


@pytest.mark.parametrize(
    ("truncation", "nlat", "nlon", "expected_quad"),
    [
        (14, 22, 64, True),  # Exact minimum valid quadratic Gaussian grid for T14
        (14, 16, 64, False),  # Quadratic in lon, linear in lat
        (14, 22, 32, False),  # Quadratic in lat, linear in lon
        (21, 32, 64, True),  # Standard T21 quadratic grid
        (42, 64, 128, True),  # Standard T42 quadratic grid
        (15, 24, 64, True),  # T15: 3*15+1=46 -> min even nlat=24, min pow2 nlon=64
        (15, 22, 64, False),  # 2*22=44 < 46
    ],
)
def test_quadratic_grid_boundary_conditions(
    truncation: int,
    nlat: int,
    nlon: int,
    expected_quad: bool,
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM(truncation=truncation, nlev=3, nlat=nlat, nlon=nlon) as model:
            assert model.is_quadratic_grid is expected_quad

    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    if expected_quad:
        assert user_warnings == []
    else:
        assert len(user_warnings) == 1
        assert f"({nlat}, {nlon})" in str(user_warnings[0].message)


def test_t21_wavenumber25_subtruncation_warning_and_spurious_heating_removal() -> None:
    """T21 m=25 basic-state wind emits UserWarning and spurious heating; truncation eliminates both."""
    with DryLBM(truncation=21, nlev=5) as model:
        u_m25 = _make_t21_wavenumber25_wind(model.lat, model.lon, model.nlev, amplitude_ms=10.0)
        v_zero = np.zeros_like(u_m25)
        T_rest = model.get_basic_state()["T"]
        ps_rest = model.get_basic_state()["ps"]

        x_spec = _make_wavenumber4_temp_perturbation(model, amplitude_k=1.0)

        # Reference resting-state tendency for the same perturbation
        y_rest_spec = model.apply_operator(x_spec)
        y_rest_T = model.state_spec_to_grid(y_rest_spec)["T"]

        # 1. Default set_basic_state: leaves raw fields intact and emits sub-truncation UserWarning
        with pytest.warns(UserWarning, match=r"sub-truncation.*T21"):
            model.set_basic_state(u=u_m25, v=v_zero, T=T_rest, ps=ps_rest)

        # Raw fields remain bit-for-bit unchanged by default
        bs_raw = model.get_basic_state()
        np.testing.assert_array_equal(bs_raw["u"], u_m25)
        np.testing.assert_array_equal(bs_raw["v"], v_zero)
        np.testing.assert_array_equal(bs_raw["T"], T_rest)
        np.testing.assert_array_equal(bs_raw["ps"], ps_rest)

        # Untruncated m=25 wind introduces large spurious heating (O(1) K/day)
        y_raw_spec = model.apply_operator(x_spec)
        y_raw_T = model.state_spec_to_grid(y_raw_spec)["T"]
        spurious_raw_k_per_day = float(np.max(np.abs(y_raw_T - y_rest_T))) * 86400.0
        assert spurious_raw_k_per_day > 0.5, (
            f"Expected large spurious heating, got {spurious_raw_k_per_day}"
        )

        # 2. Calling truncate_basic_state() eliminates spurious heating to < 1e-12 K/day
        model.truncate_basic_state()
        y_trunc_spec = model.apply_operator(x_spec)
        y_trunc_T = model.state_spec_to_grid(y_trunc_spec)["T"]
        spurious_trunc_k_per_day = float(np.max(np.abs(y_trunc_T - y_rest_T))) * 86400.0
        assert spurious_trunc_k_per_day < 1e-12, (
            f"Expected < 1e-12 K/day after truncate_basic_state(), got {spurious_trunc_k_per_day:.3e}"
        )
        assert float(np.max(np.abs(model.get_basic_state()["u"]))) < 1e-12

        # 3. Calling set_basic_state(..., spectral_truncate=True) emits no warning and eliminates heating
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.set_basic_state(u=u_m25, v=v_zero, T=T_rest, ps=ps_rest, spectral_truncate=True)
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []

        y_opt_spec = model.apply_operator(x_spec)
        y_opt_T = model.state_spec_to_grid(y_opt_spec)["T"]
        spurious_opt_k_per_day = float(np.max(np.abs(y_opt_T - y_rest_T))) * 86400.0
        assert spurious_opt_k_per_day < 1e-12, (
            f"Expected < 1e-12 K/day with spectral_truncate=True, got {spurious_opt_k_per_day:.3e}"
        )


def test_subtruncation_warning_suppression_and_clean_wind() -> None:
    with DryLBM(truncation=21, nlev=5) as model:
        u_m25 = _make_t21_wavenumber25_wind(model.lat, model.lon, model.nlev, amplitude_ms=5.0)

        # warn_subtruncation=False suppresses the warning while keeping raw fields
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.set_basic_state(u=u_m25, warn_subtruncation=False)
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []
        np.testing.assert_array_equal(model.get_basic_state()["u"], u_m25)

        # Sub-truncation power in v only also triggers the warning
        with pytest.warns(UserWarning, match=r"sub-truncation"):
            model.set_basic_state(v=u_m25)

        # Already-truncated wind (solid-body rotation u = 15 * cos(lat)) emits no warning
        lat_rad = np.deg2rad(model.lat)
        u_clean = np.ascontiguousarray(
            np.broadcast_to(
                (15.0 * np.cos(lat_rad))[None, :, None], (model.nlev, model.nlat, model.nlon)
            )
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.set_basic_state(u=u_clean)
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []


def test_truncate_basic_state_projects_T_and_pi_and_handles_rest_state() -> None:
    """Verify truncate_basic_state projects u, v, T, pi -> ps = p_ref * exp(pi) and is safe on rest state."""
    with DryLBM(truncation=21, nlev=5) as model:
        # Safe no-op on resting basic state
        bs_rest_before = model.get_basic_state()
        model.truncate_basic_state()
        bs_rest_after = model.get_basic_state()
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(bs_rest_after[key], bs_rest_before[key])

        # Non-rest basic state with m=25 sub-truncation perturbations in T and ps
        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        env = np.cos(lat_rad)[:, None] ** 2
        m25 = env * np.cos(25.0 * lon_rad)[None, :]
        m2 = env * np.cos(2.0 * lon_rad)[None, :]

        T_in = bs_rest_before["T"] + 5.0 * m2[None, :, :] + 10.0 * m25[None, :, :]
        pi_in = 0.01 * m2 + 0.02 * m25
        ps_in = 100000.0 * np.exp(pi_in)

        model.set_basic_state(T=T_in, ps=ps_in, spectral_truncate=True)
        bs_trunc = model.get_basic_state()

        # Re-truncating must be idempotent to machine precision
        T_expected = model.spec_to_grid_3d(model.grid_to_spec_3d(T_in))
        pi_expected = model.spec_to_grid_2d(model.grid_to_spec_2d(pi_in))
        ps_expected = 100000.0 * np.exp(pi_expected)

        np.testing.assert_allclose(bs_trunc["T"], T_expected, rtol=1e-13, atol=1e-12)
        np.testing.assert_allclose(bs_trunc["ps"], ps_expected, rtol=1e-13, atol=1e-9)


def test_v01_library_without_new_symbols_fallback_and_truncation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loading a v0.1 library lacking the new C symbols works with Python grid fallback and errors only on truncation."""
    real_path, real_cdll = core.load_library()
    missing_symbols = {
        "openlbm_is_grid_quadratic",
        "openlbm_set_basic_state_grid_ex",
        "openlbm_set_basic_state_grid_checked",
        "openlbm_prepare_basic_state_grid_checked",
        "openlbm_commit_prepared_basic_state",
        "openlbm_free_prepared_basic_state",
        "openlbm_truncate_basic_state",
    }

    class _V01CDLLProxy:
        def __init__(self, inner: ctypes.CDLL) -> None:
            self._inner = inner

        def __getattr__(self, name: str):
            if name in missing_symbols:
                raise AttributeError(f"undefined symbol: {name}")
            return getattr(self._inner, name)

    monkeypatch.setattr(ctypes, "CDLL", lambda _path: _V01CDLLProxy(real_cdll))

    # 1. OpenLBMLib loads cleanly and feature-detects all new symbols as absent
    wrapper = core.OpenLBMLib(real_path)
    assert wrapper.has_is_grid_quadratic is False
    assert wrapper.has_set_basic_state_grid_ex is False
    assert wrapper.has_set_basic_state_grid_checked is False
    assert wrapper.has_staged_basic_state_grid_checked is False
    assert wrapper.has_truncate_basic_state is False

    # 2. Quadratic grid (T21 default 32x64) -> True via Python fallback, no warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with DryLBM(truncation=21, nlev=5, lib_path=real_path) as model:
            assert model.is_quadratic_grid is True

            # Normal basic-state assignment (spectral_truncate=False) works cleanly
            lat_rad = np.deg2rad(model.lat)
            u_clean = np.ascontiguousarray(
                np.broadcast_to(
                    (10.0 * np.cos(lat_rad))[None, :, None], (model.nlev, model.nlat, model.nlon)
                )
            )
            model.set_basic_state(u=u_clean)
            np.testing.assert_array_equal(model.get_basic_state()["u"], u_clean)

            # Sub-truncation warning still works without the new C symbols
            u_m25 = _make_t21_wavenumber25_wind(model.lat, model.lon, model.nlev, amplitude_ms=5.0)
            with pytest.warns(UserWarning, match=r"sub-truncation.*T21"):
                model.set_basic_state(u=u_m25)
            np.testing.assert_array_equal(model.get_basic_state()["u"], u_m25)

            x_spec = _make_wavenumber4_temp_perturbation(model, amplitude_k=1.0)
            y_before = model.apply_operator(x_spec)

            # Explicit truncation via truncate_basic_state() raises actionable NotImplementedError
            with pytest.raises(NotImplementedError, match=r"openlbm_truncate_basic_state"):
                model.truncate_basic_state()

            # Explicit truncation via set_basic_state(..., spectral_truncate=True) raises before mutating state
            with pytest.raises(NotImplementedError, match=r"openlbm_set_basic_state_grid_ex"):
                model.set_basic_state(u=u_clean, spectral_truncate=True)
            np.testing.assert_array_equal(model.get_basic_state()["u"], u_m25)
            np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

    assert [w for w in caught if issubclass(w.category, UserWarning)] == []

    # 3. Non-quadratic grid (T14 16x32) -> False via Python fallback, emits expected UserWarning
    with pytest.warns(UserWarning) as record:
        with DryLBM(truncation=14, nlev=5, nlat=16, nlon=32, lib_path=real_path) as m_lin:
            assert m_lin.is_quadratic_grid is False
    assert len(record) == 1
    msg = str(record[0].message)
    assert "(16, 32)" in msg
    assert "(22, 64)" in msg
    assert "T14" in msg

    # 4. Quadratic boundary checks via Python fallback
    for truncation, nlat, nlon, expected_quad in (
        (14, 22, 64, True),
        (14, 16, 64, False),
        (14, 22, 32, False),
    ):
        with warnings.catch_warnings(record=True) as boundary_caught:
            warnings.simplefilter("always")
            with DryLBM(
                truncation=truncation, nlev=3, nlat=nlat, nlon=nlon, lib_path=real_path
            ) as m:
                assert m.is_quadratic_grid is expected_quad
        boundary_warnings = [w for w in boundary_caught if issubclass(w.category, UserWarning)]
        assert len(boundary_warnings) == (0 if expected_quad else 1)


def test_set_basic_state_spectral_truncate_transactional_on_failed_projection() -> None:
    """Failed explicit spectral projection leaves previous basic-state arrays and apply_operator output unchanged."""
    lib = get_lib().lib
    assert lib.openlbm_set_basic_state_grid_ex(None, None, None, None, None, 1) == -1

    with DryLBM(truncation=21, nlev=5) as model:
        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        env = np.cos(lat_rad)[:, None] ** 2

        # Establish a non-trivial previous basic state
        u_prev = np.ascontiguousarray(
            np.broadcast_to(
                (12.0 * np.cos(lat_rad))[None, :, None], (model.nlev, model.nlat, model.nlon)
            )
        )
        v_prev = np.ascontiguousarray(
            np.broadcast_to(
                (2.0 * env * np.sin(2.0 * lon_rad)[None, :])[None, :, :],
                (model.nlev, model.nlat, model.nlon),
            )
        )
        T_prev = (
            model.get_basic_state()["T"] + 3.0 * (env * np.cos(2.0 * lon_rad)[None, :])[None, :, :]
        )
        ps_prev = 100000.0 * np.exp(0.005 * env * np.cos(lon_rad)[None, :])

        model.set_basic_state(u=u_prev, v=v_prev, T=T_prev, ps=ps_prev, spectral_truncate=True)
        bs_before = {k: v.copy() for k, v in model.get_basic_state().items()}

        x_spec = _make_wavenumber4_temp_perturbation(model, amplitude_k=1.0)
        y_before = model.apply_operator(x_spec)
        assert np.all(np.isfinite(y_before))
        assert float(np.linalg.norm(y_before)) > 0.0

        # Build a valid finite strictly-positive ps whose hemispheric step causes Gibbs overshoot
        # in spectrally truncated pi = ln(ps / p_ref), making p_ref * exp(pi_trunc) overflow to +inf.
        u_bad = np.full_like(u_prev, 25.0)
        v_bad = np.full_like(v_prev, -4.0)
        T_bad = T_prev + 15.0
        ps_bad = np.full((model.nlat, model.nlon), 1.0, dtype=np.float64)
        ps_bad[: model.nlat // 2, :] = 1e307

        # 1. Single-commit set_basic_state(..., spectral_truncate=True) must fail transactionally on overflow
        with pytest.raises(
            RuntimeError, match=r"spectrally projected ps must be finite and strictly positive"
        ):
            model.set_basic_state(u=u_bad, v=v_bad, T=T_bad, ps=ps_bad, spectral_truncate=True)

        bs_after = model.get_basic_state()
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(bs_after[key], bs_before[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

        # 2. Gibbs undershoot to underflowed ps == 0.0 must also fail transactionally
        ps_underflow = np.full((model.nlat, model.nlon), 1e5, dtype=np.float64)
        ps_underflow[: model.nlat // 2, :] = 1e-305
        with pytest.raises(
            RuntimeError, match=r"spectrally projected ps must be finite and strictly positive"
        ):
            model.set_basic_state(
                u=u_bad, v=v_bad, T=T_bad, ps=ps_underflow, spectral_truncate=True
            )

        bs_after_underflow = model.get_basic_state()
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(bs_after_underflow[key], bs_before[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

        # 3. Standalone truncate_basic_state() on an already-set raw basic state must also be transactional
        model.set_basic_state(
            u=u_bad,
            v=v_bad,
            T=T_bad,
            ps=ps_bad,
            spectral_truncate=False,
            warn_subtruncation=False,
        )
        bs_raw = {k: v.copy() for k, v in model.get_basic_state().items()}
        y_raw = model.apply_operator(x_spec)

        with pytest.raises(
            RuntimeError, match=r"spectrally projected ps must be finite and strictly positive"
        ):
            model.truncate_basic_state()

        bs_after_trunc_fail = model.get_basic_state()
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(bs_after_trunc_fail[key], bs_raw[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_raw)


@pytest.mark.parametrize("ps_const", [0.25, 1e-6])
def test_opt_in_projection_preserves_positive_sub_1pa_constant_pressure(ps_const: float) -> None:
    """Opt-in spectral projection leaves a valid positive constant ps < 1 Pa unchanged (n=0 mode)."""
    with DryLBM(truncation=21, nlev=5) as model:
        ps_in = np.full((model.nlat, model.nlon), ps_const, dtype=np.float64)

        # 1. Single-commit set_basic_state(..., spectral_truncate=True) preserves sub-1 Pa constant field
        model.set_basic_state(ps=ps_in, spectral_truncate=True)
        bs_opt = model.get_basic_state()
        np.testing.assert_allclose(bs_opt["ps"], ps_in, rtol=1e-11, atol=0.0)

        # 2. Raw set_basic_state followed by standalone truncate_basic_state() also preserves sub-1 Pa field
        model.set_basic_state(ps=ps_in, spectral_truncate=False, warn_subtruncation=False)
        np.testing.assert_array_equal(model.get_basic_state()["ps"], ps_in)
        model.truncate_basic_state()
        np.testing.assert_allclose(model.get_basic_state()["ps"], ps_in, rtol=1e-11, atol=0.0)


@pytest.mark.parametrize("overflow_field", ["u", "v", "T"])
def test_opt_in_projection_large_finite_input_fft_overflow_rolls_back(overflow_field: str) -> None:
    """Large finite u/v/T (~1e308) that overflow unnormalized FFT sums must fail and roll back state & operator."""
    with DryLBM(truncation=21, nlev=5) as model:
        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        env = np.cos(lat_rad)[:, None] ** 2

        u_prev = np.ascontiguousarray(
            np.broadcast_to(
                (12.0 * np.cos(lat_rad))[None, :, None], (model.nlev, model.nlat, model.nlon)
            )
        )
        v_prev = np.ascontiguousarray(
            np.broadcast_to(
                (2.0 * env * np.sin(2.0 * lon_rad)[None, :])[None, :, :],
                (model.nlev, model.nlat, model.nlon),
            )
        )
        T_prev = (
            model.get_basic_state()["T"] + 3.0 * (env * np.cos(2.0 * lon_rad)[None, :])[None, :, :]
        )
        ps_prev = 100000.0 * np.exp(0.005 * env * np.cos(lon_rad)[None, :])

        model.set_basic_state(u=u_prev, v=v_prev, T=T_prev, ps=ps_prev, spectral_truncate=True)
        bs_before = {k: v.copy() for k, v in model.get_basic_state().items()}

        x_spec = _make_wavenumber4_temp_perturbation(model, amplitude_k=1.0)
        y_before = model.apply_operator(x_spec)
        assert np.all(np.isfinite(y_before))
        assert float(np.linalg.norm(y_before)) > 0.0

        huge = np.full((model.nlev, model.nlat, model.nlon), 1e308, dtype=np.float64)
        kwargs = {
            "u": u_prev.copy(),
            "v": v_prev.copy(),
            "T": T_prev.copy(),
            "ps": ps_prev.copy(),
        }
        kwargs[overflow_field] = huge

        expected_pattern = (
            r"spectrally projected (u|v) must be finite"
            if overflow_field in ("u", "v")
            else r"spectrally projected T must be finite"
        )

        # 1. Single-commit set_basic_state(..., spectral_truncate=True) must reject and roll back
        with pytest.raises(RuntimeError, match=expected_pattern):
            model.set_basic_state(**kwargs, spectral_truncate=True)

        bs_after = model.get_basic_state()
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(bs_after[key], bs_before[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

        # 2. Standalone truncate_basic_state() on an already-set raw huge T field must also roll back
        if overflow_field == "T":
            model.set_basic_state(**kwargs, spectral_truncate=False, warn_subtruncation=False)
            bs_raw = {k: v.copy() for k, v in model.get_basic_state().items()}
            y_raw = model.apply_operator(x_spec)

            with pytest.raises(RuntimeError, match=expected_pattern):
                model.truncate_basic_state()

            bs_after_trunc = model.get_basic_state()
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_array_equal(bs_after_trunc[key], bs_raw[key])
            np.testing.assert_array_equal(
                model.apply_operator(x_spec).view(np.uint64),
                y_raw.view(np.uint64),
            )


def test_raw_subtruncation_warning_as_error_preserves_state_and_operator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When UserWarning is treated as error or diagnostic fails, raw set_basic_state preserves old state/operator."""
    with DryLBM(truncation=21, nlev=5) as model:
        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        env = np.cos(lat_rad)[:, None] ** 2

        u_prev = np.ascontiguousarray(
            np.broadcast_to(
                (12.0 * np.cos(lat_rad))[None, :, None], (model.nlev, model.nlat, model.nlon)
            )
        )
        v_prev = np.ascontiguousarray(
            np.broadcast_to(
                (2.0 * env * np.sin(2.0 * lon_rad)[None, :])[None, :, :],
                (model.nlev, model.nlat, model.nlon),
            )
        )
        T_prev = (
            model.get_basic_state()["T"] + 3.0 * (env * np.cos(2.0 * lon_rad)[None, :])[None, :, :]
        )
        ps_prev = 100000.0 * np.exp(0.005 * env * np.cos(lon_rad)[None, :])

        model.set_basic_state(u=u_prev, v=v_prev, T=T_prev, ps=ps_prev, spectral_truncate=True)
        bs_before = {k: v.copy() for k, v in model.get_basic_state().items()}

        x_spec = _make_wavenumber4_temp_perturbation(model, amplitude_k=1.0)
        y_before = model.apply_operator(x_spec)
        assert np.all(np.isfinite(y_before))
        assert float(np.linalg.norm(y_before)) > 0.0

        u_m25 = _make_t21_wavenumber25_wind(model.lat, model.lon, model.nlev, amplitude_ms=10.0)
        v_new = v_prev + 1.5
        T_new = T_prev + 4.0
        ps_new = ps_prev * 0.99

        # 1. With warnings escalated to errors, set_basic_state rejects before committing native state
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with pytest.raises(UserWarning, match=r"sub-truncation.*T21"):
                model.set_basic_state(
                    u=u_m25,
                    v=v_new,
                    T=T_new,
                    ps=ps_new,
                    spectral_truncate=False,
                    warn_subtruncation=True,
                )

        bs_after_warn_err = model.get_basic_state()
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(bs_after_warn_err[key], bs_before[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

        # 2. Invalid input (e.g. non-positive ps) alongside m=25 wind still raises C API RuntimeError without warning
        ps_bad = ps_new.copy()
        ps_bad[0, 0] = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with pytest.raises(RuntimeError, match=r"ps must be finite and strictly positive"):
                model.set_basic_state(
                    u=u_m25,
                    v=v_new,
                    T=T_new,
                    ps=ps_bad,
                    spectral_truncate=False,
                    warn_subtruncation=True,
                )

        bs_after_bad_ps = model.get_basic_state()
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(bs_after_bad_ps[key], bs_before[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

        # 3a. Diagnostic failure on the default C++ staged prepare path preserves state/operator
        def _fail_checked_setter(*_args: object) -> int:
            raise RuntimeError(
                "OpenLBM C API error (code=-1): simulated diagnostic allocation failure"
            )

        with monkeypatch.context() as mp:
            mp.setattr(model._lib, "openlbm_prepare_basic_state_grid_checked", _fail_checked_setter)
            with pytest.raises(RuntimeError, match="simulated diagnostic allocation failure"):
                model.set_basic_state(
                    u=u_m25,
                    v=v_new,
                    T=T_new,
                    ps=ps_new,
                    spectral_truncate=False,
                    warn_subtruncation=True,
                )

        bs_after_oom = model.get_basic_state()
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(bs_after_oom[key], bs_before[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

        # 3a-legacy. Diagnostic failure on the legacy C++ checked-setter fallback preserves state/operator
        with monkeypatch.context() as mp:
            mp.setattr(model._core, "has_staged_basic_state_grid_checked", False)
            mp.setattr(model._lib, "openlbm_set_basic_state_grid_checked", _fail_checked_setter)
            with pytest.raises(RuntimeError, match="simulated diagnostic allocation failure"):
                model.set_basic_state(
                    u=u_m25,
                    v=v_new,
                    T=T_new,
                    ps=ps_new,
                    spectral_truncate=False,
                    warn_subtruncation=True,
                )

        bs_after_legacy_oom = model.get_basic_state()
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(bs_after_legacy_oom[key], bs_before[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

        # 3b. Diagnostic failure on the v0.1 Python fallback path also preserves state/operator
        def _fail_uv_to_vordiv(_u: np.ndarray, _v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            raise RuntimeError(
                "OpenLBM C API error (code=-1): simulated diagnostic allocation failure"
            )

        with monkeypatch.context() as mp:
            mp.setattr(model._core, "has_staged_basic_state_grid_checked", False)
            mp.setattr(model._core, "has_set_basic_state_grid_checked", False)
            mp.setattr(model, "uv_to_vordiv", _fail_uv_to_vordiv)
            with pytest.raises(RuntimeError, match="simulated diagnostic allocation failure"):
                model.set_basic_state(
                    u=u_m25,
                    v=v_new,
                    T=T_new,
                    ps=ps_new,
                    spectral_truncate=False,
                    warn_subtruncation=True,
                )

        bs_after_fallback_oom = model.get_basic_state()
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(bs_after_fallback_oom[key], bs_before[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)


def test_subtruncation_warning_for_temperature_and_surface_pressure() -> None:
    """Sub-truncation m=25 power in T only, ps only, and combined (u, v, T, ps) emits a single UserWarning."""
    with DryLBM(truncation=21, nlev=5) as model:
        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        env = np.cos(lat_rad)[:, None] ** 2
        m25 = env * np.cos(25.0 * lon_rad)[None, :]
        m2 = env * np.cos(2.0 * lon_rad)[None, :]

        bs_rest = model.get_basic_state()
        T_m25 = bs_rest["T"] + 5.0 * m25[None, :, :]
        ps_m25 = 100000.0 * np.exp(0.02 * m25)
        u_m25 = _make_t21_wavenumber25_wind(model.lat, model.lon, model.nlev, amplitude_ms=10.0)
        v_m25 = _make_t21_wavenumber25_wind(model.lat, model.lon, model.nlev, amplitude_ms=5.0)

        # 1. T-only sub-truncation emits a single UserWarning mentioning T=
        with pytest.warns(UserWarning, match=r"sub-truncation power beyond T21.*T=") as rec_t:
            model.set_basic_state(T=T_m25)
        assert len(rec_t) == 1
        assert "spectral_truncate=True" in str(rec_t[0].message)
        assert "truncate_basic_state()" in str(rec_t[0].message)
        np.testing.assert_array_equal(model.get_basic_state()["T"], T_m25)

        # T-only with warn_subtruncation=False suppresses warning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.set_basic_state(T=T_m25, warn_subtruncation=False)
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []

        # 2. ps-only sub-truncation emits a single UserWarning mentioning ps=
        with pytest.warns(UserWarning, match=r"sub-truncation power beyond T21.*ps=") as rec_ps:
            model.set_basic_state(ps=ps_m25)
        assert len(rec_ps) == 1
        assert "spectral_truncate=True" in str(rec_ps[0].message)
        assert "truncate_basic_state()" in str(rec_ps[0].message)
        np.testing.assert_array_equal(model.get_basic_state()["ps"], ps_m25)

        # ps-only with warn_subtruncation=False suppresses warning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.set_basic_state(ps=ps_m25, warn_subtruncation=False)
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []

        # 3. Combined (u, v, T, ps) emits a single consolidated UserWarning listing all provided fields
        with pytest.warns(UserWarning, match=r"sub-truncation power beyond T21") as rec_all:
            model.set_basic_state(u=u_m25, v=v_m25, T=T_m25, ps=ps_m25)
        assert len(rec_all) == 1
        msg_all = str(rec_all[0].message)
        for field_label in ("u=", "v=", "T=", "ps="):
            assert field_label in msg_all

        # Combined with warn_subtruncation=False emits no warning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.set_basic_state(u=u_m25, v=v_m25, T=T_m25, ps=ps_m25, warn_subtruncation=False)
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []

        # 4. Clean resolved (m=2) T and ps (in log-pressure space) emit no warnings
        T_clean = bs_rest["T"] + 5.0 * m2[None, :, :]
        ps_clean = 100000.0 * np.exp(0.02 * m2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.set_basic_state(T=T_clean, ps=ps_clean)
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []

        # 5. Already-truncated T and ps (from spectral_truncate=True) emit no warnings when re-applied
        model.set_basic_state(T=T_m25, ps=ps_m25, spectral_truncate=True)
        bs_trunc = model.get_basic_state()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.set_basic_state(T=bs_trunc["T"], ps=bs_trunc["ps"])
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []


def test_subtruncation_warning_silent_on_uniform_T_and_ps_with_roundoff_noise() -> None:
    """Isothermal T (varying only vertically) and constant ps with ~1e-14 roundoff noise must not warn."""
    with DryLBM(truncation=21, nlev=5) as model:
        rng = np.random.default_rng(12345)
        bs_rest = model.get_basic_state()

        # Vertically varying isothermal T with ~1e-14 relative floating-point noise
        T_iso = bs_rest["T"] * (1.0 + 1e-14 * rng.standard_normal(bs_rest["T"].shape))
        # Constant ps with ~1e-14 relative floating-point noise
        ps_const = 100000.0 * (1.0 + 1e-14 * rng.standard_normal(bs_rest["ps"].shape))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.set_basic_state(T=T_iso)
            model.set_basic_state(ps=ps_const)
            model.set_basic_state(T=T_iso, ps=ps_const)
            # Zero T and unit ps=1.0 Pa (log_ps == 0) must not divide by zero or warn
            model.set_basic_state(
                T=np.zeros_like(bs_rest["T"]),
                ps=np.ones_like(bs_rest["ps"]),
            )
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []


def test_raw_subtruncation_warning_as_error_for_T_and_ps_preserves_state() -> None:
    """Escalating T/ps sub-truncation UserWarning to error or passing invalid T/ps preserves previous state."""
    with DryLBM(truncation=21, nlev=5) as model:
        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        env = np.cos(lat_rad)[:, None] ** 2
        m2 = env * np.cos(2.0 * lon_rad)[None, :]
        m25 = env * np.cos(25.0 * lon_rad)[None, :]

        T_prev = model.get_basic_state()["T"] + 3.0 * m2[None, :, :]
        ps_prev = 100000.0 * np.exp(0.005 * m2)
        model.set_basic_state(T=T_prev, ps=ps_prev, spectral_truncate=True)
        bs_before = {k: v.copy() for k, v in model.get_basic_state().items()}

        x_spec = _make_wavenumber4_temp_perturbation(model, amplitude_k=1.0)
        y_before = model.apply_operator(x_spec)

        T_m25 = T_prev + 8.0 * m25[None, :, :]
        ps_m25 = 100000.0 * np.exp(0.02 * m25)

        # 1. T-only warning escalated to error preserves state and operator
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with pytest.raises(UserWarning, match=r"sub-truncation power beyond T21.*T="):
                model.set_basic_state(T=T_m25)
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(model.get_basic_state()[key], bs_before[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

        # 2. ps-only warning escalated to error preserves state and operator
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with pytest.raises(UserWarning, match=r"sub-truncation power beyond T21.*ps="):
                model.set_basic_state(ps=ps_m25)
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(model.get_basic_state()[key], bs_before[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

        # 3. Non-finite T bypasses warning and raises ValueError without mutating state
        T_nan = T_m25.copy()
        T_nan[0, 0, 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with pytest.raises(ValueError, match=r"non-finite"):
                model.set_basic_state(T=T_nan, ps=ps_m25)
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(model.get_basic_state()[key], bs_before[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

        # 4. Non-positive ps bypasses warning and raises C API RuntimeError without mutating state
        ps_neg = ps_m25.copy()
        ps_neg[0, 0] = -10.0
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with pytest.raises(RuntimeError, match=r"ps must be finite and strictly positive"):
                model.set_basic_state(T=T_m25, ps=ps_neg)
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(model.get_basic_state()[key], bs_before[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)


def test_default_set_basic_state_performs_zero_python_spectral_transforms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default DryLBM.set_basic_state uses C++ checked setter with zero Python spectral transforms."""
    with DryLBM(truncation=21, nlev=5) as model:
        assert model._core.has_set_basic_state_grid_checked is True

        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        env = np.cos(lat_rad)[:, None] ** 2
        m2 = env * np.cos(2.0 * lon_rad)[None, :]
        m25 = env * np.cos(25.0 * lon_rad)[None, :]

        bs_rest = model.get_basic_state()
        u_raw = np.ascontiguousarray(
            np.broadcast_to(
                (15.0 * np.cos(lat_rad))[None, :, None], (model.nlev, model.nlat, model.nlon)
            )
        )
        v_raw = np.ascontiguousarray(
            np.broadcast_to(
                (3.0 * env * np.sin(2.0 * lon_rad)[None, :])[None, :, :],
                (model.nlev, model.nlat, model.nlon),
            )
        )
        T_clean = bs_rest["T"] + 5.0 * m2[None, :, :]
        ps_clean = 100000.0 * np.exp(0.02 * m2)
        ps_sub1_clean = 0.5 * np.exp(0.02 * m2)
        model.set_basic_state(u=u_raw, v=v_raw, T=T_clean, ps=ps_clean, spectral_truncate=True)
        bs_clean = model.get_basic_state()
        u_clean = bs_clean["u"].copy()
        v_clean = bs_clean["v"].copy()

        u_m25 = _make_t21_wavenumber25_wind(model.lat, model.lon, model.nlev, amplitude_ms=10.0)
        T_m25 = bs_rest["T"] + 5.0 * m25[None, :, :]
        ps_m25 = 100000.0 * np.exp(0.02 * m25)
        ps_sub1_m25 = 0.5 * np.exp(0.02 * m25)

        called: list[str] = []
        for fn_name in (
            "uv_to_vordiv",
            "vordiv_to_uv",
            "grid_to_spec_3d",
            "spec_to_grid_3d",
            "grid_to_spec_2d",
            "spec_to_grid_2d",
        ):

            def _make_trap(name: str):
                def _trap(*_args: object, **_kwargs: object) -> None:
                    called.append(name)
                    raise AssertionError(f"Unexpected Python spectral transform call: {name}")

                return _trap

            monkeypatch.setattr(model, fn_name, _make_trap(fn_name))

        # 1. Resolved full state, partial subsets, uniform/zero, and sub-1 Pa resolved fields
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.set_basic_state(u=u_clean, v=v_clean, T=T_clean, ps=ps_clean)
            model.set_basic_state(u=u_raw)
            model.set_basic_state(T=T_clean)
            model.set_basic_state(ps=ps_clean)
            model.set_basic_state(ps=ps_sub1_clean)
            model.set_basic_state(T=np.zeros_like(T_clean), ps=np.ones_like(ps_clean))
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []
        assert called == []

        # 2. Unresolved fields still warn and commit without any Python spectral transforms
        with pytest.warns(UserWarning, match=r"sub-truncation power beyond T21"):
            model.set_basic_state(u=u_m25, T=T_m25, ps=ps_m25)
        np.testing.assert_array_equal(model.get_basic_state()["u"], u_m25)
        np.testing.assert_array_equal(model.get_basic_state()["T"], T_m25)
        np.testing.assert_array_equal(model.get_basic_state()["ps"], ps_m25)
        assert called == []

        # 3. Unresolved sub-1 Pa ps warns properly via C++ fallback path
        with pytest.warns(UserWarning, match=r"sub-truncation power beyond T21.*ps="):
            model.set_basic_state(ps=ps_sub1_m25)
        np.testing.assert_array_equal(model.get_basic_state()["ps"], ps_sub1_m25)
        assert called == []


def test_cpp_subtruncation_residuals_match_python_and_c_api_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C++ openlbm_set_basic_state_grid_checked residuals match Python and handle C ABI edge cases."""
    with DryLBM(truncation=21, nlev=5) as model:
        lib = model._lib
        h = model._require_handle()
        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        env = np.cos(lat_rad)[:, None] ** 2
        m25 = env * np.cos(25.0 * lon_rad)[None, :]

        bs_rest = model.get_basic_state()
        u_m25 = _make_t21_wavenumber25_wind(model.lat, model.lon, model.nlev, amplitude_ms=10.0)
        v_m25 = _make_t21_wavenumber25_wind(model.lat, model.lon, model.nlev, amplitude_ms=5.0)
        T_m25 = bs_rest["T"] + 5.0 * m25[None, :, :]
        ps_m25 = 100000.0 * np.exp(0.02 * m25)
        ps_sub1_m25 = 0.5 * np.exp(0.02 * m25)

        # Compare warning text formatted by C++ path vs Python fallback path
        with pytest.warns(UserWarning) as rec_cpp:
            model.set_basic_state(u=u_m25, v=v_m25, T=T_m25, ps=ps_m25)
        with monkeypatch.context() as mp:
            mp.setattr(model._core, "has_staged_basic_state_grid_checked", False)
            mp.setattr(model._core, "has_set_basic_state_grid_checked", False)
            with pytest.warns(UserWarning) as rec_py:
                model.set_basic_state(u=u_m25, v=v_m25, T=T_m25, ps=ps_m25)
        assert str(rec_cpp[0].message) == str(rec_py[0].message)

        # Sub-1 Pa ps warning matches Python fallback too
        with pytest.warns(UserWarning) as rec_cpp_sub1:
            model.set_basic_state(ps=ps_sub1_m25)
        with monkeypatch.context() as mp:
            mp.setattr(model._core, "has_staged_basic_state_grid_checked", False)
            mp.setattr(model._core, "has_set_basic_state_grid_checked", False)
            with pytest.warns(UserWarning) as rec_py_sub1:
                model.set_basic_state(ps=ps_sub1_m25)
        assert str(rec_cpp_sub1[0].message) == str(rec_py_sub1[0].message)

        # Direct C API edge cases: null handle and invalid warn_threshold
        assert (
            lib.openlbm_set_basic_state_grid_checked(
                None, None, None, None, None, 1e-6, 1, None, None
            )
            == -1
        )
        assert (
            lib.openlbm_set_basic_state_grid_checked(h, None, None, None, None, -1.0, 1, None, None)
            == -1
        )
        assert (
            lib.openlbm_set_basic_state_grid_checked(
                h, None, None, None, None, float("nan"), 1, None, None
            )
            == -1
        )

        # abort_on_exceed=0 commits even when exceeded; NULL out pointers are allowed
        bs_prev = {k: v.copy() for k, v in model.get_basic_state().items()}
        u_ptr = u_m25.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        exceeded = ctypes.c_int(0)
        res = (ctypes.c_double * 4)()
        assert (
            lib.openlbm_set_basic_state_grid_checked(
                h, u_ptr, None, None, None, 1e-6, 1, res, ctypes.byref(exceeded)
            )
            == 0
        )
        assert exceeded.value == 1
        assert res[0] > 1e-6
        assert res[1] == 0.0 and res[2] == 0.0 and res[3] == 0.0
        np.testing.assert_array_equal(model.get_basic_state()["u"], bs_prev["u"])

        assert (
            lib.openlbm_set_basic_state_grid_checked(
                h, u_ptr, None, None, None, 1e-6, 0, None, None
            )
            == 0
        )
        np.testing.assert_array_equal(model.get_basic_state()["u"], u_m25)


def test_weak_pressure_modes_centered_residual_and_roundoff_threshold_across_backgrounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Centered log(ps) projection preserves #127 classification for weak resolved/unresolved modes."""
    with DryLBM(truncation=6, nlev=3) as model:
        lib = model._lib
        h = model._require_handle()
        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        env = np.cos(lat_rad)[:, None] ** 2
        resolved_m2 = env * np.cos(2.0 * lon_rad)[None, :]
        unresolved_m8 = env * np.cos(8.0 * lon_rad)[None, :]

        # Exact regression case from PR review: T6/L3 resolved m=2 with 70,000 Pa background
        # and 1e-8 modulation must remain silent even under warnings-as-errors.
        ps_weak_resolved = np.ascontiguousarray(
            70000.0 * np.exp(1e-8 * resolved_m2), dtype=np.float64
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            model.set_basic_state(
                ps=ps_weak_resolved, spectral_truncate=False, warn_subtruncation=True
            )
        np.testing.assert_array_equal(model.get_basic_state()["ps"], ps_weak_resolved)

        # Weak unresolved m=8 with 70,000 Pa background and 1e-8 modulation must still warn.
        ps_weak_unresolved = np.ascontiguousarray(
            70000.0 * np.exp(1e-8 * unresolved_m8), dtype=np.float64
        )
        with pytest.warns(UserWarning, match=r"sub-truncation power beyond T6.*ps="):
            model.set_basic_state(
                ps=ps_weak_unresolved, spectral_truncate=False, warn_subtruncation=True
            )

        # Matrix across backgrounds, amplitudes (below and above roundoff-aware threshold),
        # and resolved vs unresolved modes: exact classification parity with Python #127 reference.
        backgrounds = (0.5, 1.0, 100.0, 50000.0, 70000.0, 100000.0, 101325.0)
        amplitudes = (0.0, 1e-13, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-5, 1e-2)
        modes = (
            ("resolved", resolved_m2),
            ("unresolved", unresolved_m8),
        )
        res = (ctypes.c_double * 4)()
        exceeded = ctypes.c_int(0)

        for mode_name, pattern in modes:
            for bg in backgrounds:
                for amp in amplitudes:
                    ps = np.ascontiguousarray(bg * np.exp(amp * pattern), dtype=np.float64)

                    # Centered Python reference (#127)
                    log_ps = np.log(ps)
                    pi_anom = log_ps - np.mean(log_ps)
                    log_ps_norm = float(np.linalg.norm(log_ps))
                    pi_anom_norm = float(np.linalg.norm(pi_anom))
                    if pi_anom_norm > 1e-12 * max(log_ps_norm, 1.0):
                        pi_trunc = model.spec_to_grid_2d(model.grid_to_spec_2d(pi_anom))
                        rel_ref = float(np.linalg.norm(pi_trunc - pi_anom)) / pi_anom_norm
                    else:
                        rel_ref = 0.0
                    ref_exceeded = rel_ref > 1e-6

                    rc = lib.openlbm_set_basic_state_grid_checked(
                        h,
                        None,
                        None,
                        None,
                        ps.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                        1e-6,
                        1,
                        res,
                        ctypes.byref(exceeded),
                    )
                    assert rc == 0
                    assert bool(exceeded.value != 0) is ref_exceeded, (
                        f"Classification mismatch for {mode_name} bg={bg} amp={amp}: "
                        f"cpp={res[3]:.6e} ({exceeded.value}) vs ref={rel_ref:.6e} ({ref_exceeded})"
                    )
                    if mode_name == "resolved" and (amp == 0.0 or amp >= 1e-8):
                        assert exceeded.value == 0, (
                            f"False warning on resolved mode bg={bg} amp={amp}: rel_ps={res[3]:.6e}"
                        )
                    if mode_name == "unresolved" and amp >= 1e-8:
                        assert exceeded.value == 1, (
                            f"Missed warning on unresolved mode bg={bg} amp={amp}: rel_ps={res[3]:.6e}"
                        )
                    if pi_anom_norm <= 1e-12 * max(log_ps_norm, 1.0):
                        assert res[3] == 0.0
                        assert exceeded.value == 0
                    else:
                        assert res[3] == pytest.approx(rel_ref, rel=1e-6, abs=1e-8)

        # End-to-end DryLBM.set_basic_state parity between C++ checked path and Python fallback
        # on weak unresolved pressure (warning text matches).
        with pytest.warns(UserWarning) as rec_cpp:
            model.set_basic_state(ps=ps_weak_unresolved)
        with monkeypatch.context() as mp:
            mp.setattr(model._core, "has_staged_basic_state_grid_checked", False)
            mp.setattr(model._core, "has_set_basic_state_grid_checked", False)
            with pytest.warns(UserWarning) as rec_py:
                model.set_basic_state(ps=ps_weak_unresolved)
        assert str(rec_cpp[0].message) == str(rec_py[0].message)


def test_checked_setter_preserves_lazy_resting_memory_and_rollback() -> None:
    """Default checked DryLBM.set_basic_state preserves lazy resting-BTD memory and rollback semantics."""
    with DryLBM(truncation=15, nlev=5, num_threads=1, pi_damping=1e-6) as model:
        assert model._core.has_set_basic_state_grid_checked is True

        mem_rest_cold = model.memory_bytes
        bs_rest = {k: v.copy() for k, v in model.get_basic_state().items()}
        x_spec = _make_wavenumber4_temp_perturbation(model, amplitude_k=1e-2)
        y_rest = model.apply_operator(x_spec)
        assert model.memory_bytes == mem_rest_cold

        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        env = np.cos(lat_rad)[:, None] ** 2
        m2 = env * np.cos(2.0 * lon_rad)[None, :]
        m20 = env * np.cos(20.0 * lon_rad)[None, :]

        u_resolved = np.ascontiguousarray(
            np.broadcast_to(
                (10.0 * np.cos(lat_rad))[None, :, None], (model.nlev, model.nlat, model.nlon)
            )
        )
        T_resolved = bs_rest["T"] + 3.0 * m2[None, :, :]
        ps_resolved = 100000.0 * np.exp(0.005 * m2)
        u_unresolved = np.ascontiguousarray(
            np.broadcast_to((10.0 * m20)[None, :, :], (model.nlev, model.nlat, model.nlon))
        )

        # 1. Ordinary rejections on cold resting handle preserve lazy memory, state, and operator
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with pytest.raises(UserWarning, match=r"sub-truncation power beyond T15.*u="):
                model.set_basic_state(u=u_unresolved)
        assert model.memory_bytes == mem_rest_cold
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(model.get_basic_state()[key], bs_rest[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_rest)

        ps_neg = ps_resolved.copy()
        ps_neg[0, 0] = -10.0
        with pytest.raises(RuntimeError, match=r"ps must be finite and strictly positive"):
            model.set_basic_state(u=u_resolved, T=T_resolved, ps=ps_neg)
        assert model.memory_bytes == mem_rest_cold
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(model.get_basic_state()[key], bs_rest[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_rest)

        T_nan = T_resolved.copy()
        T_nan[0, 0, 0] = np.nan
        with pytest.raises(ValueError, match=r"non-finite"):
            model.set_basic_state(u=u_resolved, T=T_nan, ps=ps_resolved)
        assert model.memory_bytes == mem_rest_cold
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(model.get_basic_state()[key], bs_rest[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_rest)

        # 2. Normal successful checked-path commit (silent under warnings-as-errors)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            model.set_basic_state(u=u_resolved, T=T_resolved, ps=ps_resolved)
        assert model.memory_bytes > mem_rest_cold
        bs_3d = {k: v.copy() for k, v in model.get_basic_state().items()}
        np.testing.assert_array_equal(bs_3d["u"], u_resolved)
        np.testing.assert_array_equal(bs_3d["T"], T_resolved)
        np.testing.assert_array_equal(bs_3d["ps"], ps_resolved)
        y_3d = model.apply_operator(x_spec)
        assert not np.array_equal(y_3d, y_rest)
        _, info_3d = model.solve_steady_spec(x_spec, tol=1e-12, max_iter=50, restart=20)
        assert info_3d.converged
        assert info_3d.rel_residual < 1e-12
        mem_3d = model.memory_bytes

        # 3. Ordinary rejection on committed 3D handle rolls back cleanly
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with pytest.raises(UserWarning, match=r"sub-truncation power beyond T15.*u="):
                model.set_basic_state(u=u_unresolved)
        assert model.memory_bytes == mem_3d
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(model.get_basic_state()[key], bs_3d[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_3d)

        with pytest.raises(RuntimeError, match=r"ps must be finite and strictly positive"):
            model.set_basic_state(ps=ps_neg)
        assert model.memory_bytes == mem_3d
        for key in ("u", "v", "T", "ps"):
            np.testing.assert_array_equal(model.get_basic_state()[key], bs_3d[key])
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_3d)

        # 4. Returning to resting state drops back to exact cold lazy footprint
        model.set_basic_state_rest()
        assert model.memory_bytes == mem_rest_cold
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_rest)
        assert model.memory_bytes == mem_rest_cold

        # First resting solve lazily materializes BTD; subsequent rejection preserves it
        _, info_rest = model.solve_steady_spec(x_spec, tol=1e-12, max_iter=50, restart=20)
        assert info_rest.converged
        assert info_rest.rel_residual < 1e-12
        mem_rest_warm = model.memory_bytes
        assert mem_rest_warm > mem_rest_cold

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            with pytest.raises(UserWarning, match=r"sub-truncation power beyond T15.*u="):
                model.set_basic_state(u=u_unresolved)
        assert model.memory_bytes == mem_rest_warm
        np.testing.assert_array_equal(model.apply_operator(x_spec), y_rest)


def test_staged_basic_state_avoids_duplicate_retry_and_frees_on_warning_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Staged prepare-commit avoids retrying openlbm_set_basic_state_grid_ex and preserves state on warning error."""
    with DryLBM(truncation=15, nlev=5, num_threads=1, pi_damping=1e-6) as model:
        assert model._core.has_staged_basic_state_grid_checked is True

        lat_rad = np.deg2rad(model.lat)
        lon_rad = np.deg2rad(model.lon)
        env = np.cos(lat_rad)[:, None] ** 2
        m20 = env * np.cos(20.0 * lon_rad)[None, :]
        u_resolved = np.ascontiguousarray(
            np.broadcast_to(
                (10.0 * np.cos(lat_rad))[None, :, None], (model.nlev, model.nlat, model.nlon)
            )
        )
        u_unresolved = np.ascontiguousarray(
            np.broadcast_to((10.0 * m20)[None, :, :], (model.nlev, model.nlat, model.nlon))
        )

        # Spy on C API calls
        calls: list[str] = []
        orig_prepare = model._lib.openlbm_prepare_basic_state_grid_checked
        orig_commit = model._lib.openlbm_commit_prepared_basic_state
        orig_free = model._lib.openlbm_free_prepared_basic_state
        orig_ex = model._lib.openlbm_set_basic_state_grid_ex
        orig_grid = model._lib.openlbm_set_basic_state_grid

        def _spy(name: str, fn):
            def _wrapped(*args):
                calls.append(name)
                return fn(*args)

            return _wrapped

        with monkeypatch.context() as mp:
            mp.setattr(
                model._lib,
                "openlbm_prepare_basic_state_grid_checked",
                _spy("prepare", orig_prepare),
            )
            mp.setattr(
                model._lib, "openlbm_commit_prepared_basic_state", _spy("commit", orig_commit)
            )
            mp.setattr(model._lib, "openlbm_free_prepared_basic_state", _spy("free", orig_free))
            mp.setattr(model._lib, "openlbm_set_basic_state_grid_ex", _spy("set_ex", orig_ex))
            mp.setattr(model._lib, "openlbm_set_basic_state_grid", _spy("set_grid", orig_grid))

            # 1. Resolved basic state commits immediately in prepare without commit/free/retry
            model.set_basic_state(u=u_resolved, spectral_truncate=False, warn_subtruncation=True)
            assert calls == ["prepare"]
            np.testing.assert_array_equal(model.get_basic_state()["u"], u_resolved)

            # Capture committed state, operator output, memory, and metadata
            bs_before = {k: v.copy() for k, v in model.get_basic_state().items()}
            x_spec = _make_wavenumber4_temp_perturbation(model, amplitude_k=1e-2)
            y_before = model.apply_operator(x_spec)
            mem_before = model.memory_bytes
            rev_before = model._basic_state_revision
            trunc_before = model.spectral_truncate

            # 2. Warning escalated to error: prepare + free only, no commit or retry, all state intact
            calls.clear()
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                with pytest.raises(UserWarning, match=r"sub-truncation power beyond T15.*u="):
                    model.set_basic_state(
                        u=u_unresolved, spectral_truncate=False, warn_subtruncation=True
                    )
            assert calls == ["prepare", "free"]
            assert model.memory_bytes == mem_before
            assert model._basic_state_revision == rev_before
            assert model.spectral_truncate is trunc_before
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_array_equal(model.get_basic_state()[key], bs_before[key])
            np.testing.assert_array_equal(model.apply_operator(x_spec), y_before)

            # 3. Unresolved basic state with warning allowed: prepare -> warn -> commit -> free (no retry)
            calls.clear()
            with pytest.warns(UserWarning, match=r"sub-truncation power beyond T15.*u="):
                model.set_basic_state(
                    u=u_unresolved, spectral_truncate=False, warn_subtruncation=True
                )
            assert calls == ["prepare", "commit", "free"]
            assert "set_ex" not in calls
            assert "set_grid" not in calls
            assert model._basic_state_revision == rev_before + 1
            assert model.spectral_truncate is False
            np.testing.assert_array_equal(model.get_basic_state()["u"], u_unresolved)
            assert not np.array_equal(model.apply_operator(x_spec), y_before)


def test_staged_basic_state_c_api_validation_and_error_cases() -> None:
    """Direct C API tests for null, double-commit, and mismatched-handle staged commits."""
    with (
        DryLBM(truncation=15, nlev=5, num_threads=1, pi_damping=1e-6) as model_a,
        DryLBM(truncation=15, nlev=5, num_threads=1, pi_damping=1e-6) as model_b,
    ):
        lib = model_a._lib
        ha = model_a._require_handle()
        hb = model_b._require_handle()

        lat_rad = np.deg2rad(model_a.lat)
        lon_rad = np.deg2rad(model_a.lon)
        env = np.cos(lat_rad)[:, None] ** 2
        m20 = env * np.cos(20.0 * lon_rad)[None, :]
        u_unresolved = np.ascontiguousarray(
            np.broadcast_to((10.0 * m20)[None, :, :], (model_a.nlev, model_a.nlat, model_a.nlon))
        )
        u_ptr = u_unresolved.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

        # Freeing NULL is a safe no-op
        lib.openlbm_free_prepared_basic_state(None)

        # Invalid arguments to prepare
        staged = ctypes.c_void_p(0x1234)
        assert (
            lib.openlbm_prepare_basic_state_grid_checked(
                None, None, None, None, None, 1e-6, None, None, ctypes.byref(staged)
            )
            == -1
        )
        assert staged.value is None

        assert (
            lib.openlbm_prepare_basic_state_grid_checked(
                ha, None, None, None, None, 1e-6, None, None, None
            )
            == -1
        )
        assert (
            lib.openlbm_prepare_basic_state_grid_checked(
                ha, None, None, None, None, -1.0, None, None, ctypes.byref(staged)
            )
            == -1
        )
        assert staged.value is None
        assert (
            lib.openlbm_prepare_basic_state_grid_checked(
                ha, None, None, None, None, float("nan"), None, None, ctypes.byref(staged)
            )
            == -1
        )
        assert staged.value is None

        # Null prepared handle commit is rejected with handle error
        bs_a_before = {k: v.copy() for k, v in model_a.get_basic_state().items()}
        bs_b_before = {k: v.copy() for k, v in model_b.get_basic_state().items()}
        assert lib.openlbm_commit_prepared_basic_state(ha, None) == -1
        assert "must not be NULL" in lib.openlbm_last_error(ha).decode("utf-8")
        assert lib.openlbm_commit_prepared_basic_state(None, None) == -1

        # Stage unresolved field on handle A
        res = (ctypes.c_double * 4)()
        exceeded = ctypes.c_int(0)
        staged = ctypes.c_void_p()
        try:
            assert (
                lib.openlbm_prepare_basic_state_grid_checked(
                    ha,
                    u_ptr,
                    None,
                    None,
                    None,
                    1e-6,
                    res,
                    ctypes.byref(exceeded),
                    ctypes.byref(staged),
                )
                == 0
            )
            assert exceeded.value == 1
            assert res[0] > 1e-6
            assert staged.value is not None
            # Handle A is still untouched before commit
            np.testing.assert_array_equal(model_a.get_basic_state()["u"], bs_a_before["u"])

            # Mismatched handle B must reject commit without corrupting B or consuming staged
            assert lib.openlbm_commit_prepared_basic_state(hb, staged) == -1
            assert "different handle" in lib.openlbm_last_error(hb).decode("utf-8")
            np.testing.assert_array_equal(model_b.get_basic_state()["u"], bs_b_before["u"])
            np.testing.assert_array_equal(model_a.get_basic_state()["u"], bs_a_before["u"])

            # Valid commit on handle A succeeds
            assert lib.openlbm_commit_prepared_basic_state(ha, staged) == 0
            np.testing.assert_array_equal(model_a.get_basic_state()["u"], u_unresolved)

            # Double-commit on already-committed staged handle is rejected and leaves A intact
            assert lib.openlbm_commit_prepared_basic_state(ha, staged) == -1
            assert "already been committed" in lib.openlbm_last_error(ha).decode("utf-8")
            np.testing.assert_array_equal(model_a.get_basic_state()["u"], u_unresolved)
        finally:
            if staged.value:
                lib.openlbm_free_prepared_basic_state(staged)

        # Failed first valid commit (underflowing derived ps0 during finish_basic_state_diagnostics)
        # preserves handle state/operator and consumes the staged handle (single-use).
        bs_a_before_fail = {k: v.copy() for k, v in model_a.get_basic_state().items()}
        x_spec = _make_wavenumber4_temp_perturbation(model_a, amplitude_k=1e-2)
        y_a_before_fail = model_a.apply_operator(x_spec)
        ps_subnormal = np.full(
            (model_a.nlat, model_a.nlon), np.nextafter(0.0, 1.0), dtype=np.float64
        )
        ps_subnormal_ptr = ps_subnormal.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        staged_fail = ctypes.c_void_p()
        exceeded_fail = ctypes.c_int(0)
        try:
            assert (
                lib.openlbm_prepare_basic_state_grid_checked(
                    ha,
                    u_ptr,
                    None,
                    None,
                    ps_subnormal_ptr,
                    1e-6,
                    None,
                    ctypes.byref(exceeded_fail),
                    ctypes.byref(staged_fail),
                )
                == 0
            )
            assert exceeded_fail.value == 1
            assert staged_fail.value is not None

            assert lib.openlbm_commit_prepared_basic_state(ha, staged_fail) == -1
            assert "derived ps0 must be finite and strictly positive" in lib.openlbm_last_error(
                ha
            ).decode("utf-8")
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_array_equal(model_a.get_basic_state()[key], bs_a_before_fail[key])
            np.testing.assert_array_equal(model_a.apply_operator(x_spec), y_a_before_fail)

            # Subsequent commit attempt must be rejected because the failed first valid commit
            # consumed the stage.
            assert lib.openlbm_commit_prepared_basic_state(ha, staged_fail) == -1
            assert "already been committed or consumed" in lib.openlbm_last_error(ha).decode(
                "utf-8"
            )
            for key in ("u", "v", "T", "ps"):
                np.testing.assert_array_equal(model_a.get_basic_state()[key], bs_a_before_fail[key])
            np.testing.assert_array_equal(model_a.apply_operator(x_spec), y_a_before_fail)
        finally:
            if staged_fail.value:
                lib.openlbm_free_prepared_basic_state(staged_fail)

    # Freeing a staged handle after its owning OpenLBMHandle has been destroyed is safe.
    staged_after_destroy = ctypes.c_void_p()
    exceeded_after_destroy = ctypes.c_int(0)
    with DryLBM(truncation=15, nlev=5, num_threads=1, pi_damping=1e-6) as temp_model:
        temp_lib = temp_model._lib
        temp_h = temp_model._require_handle()
        lat_rad = np.deg2rad(temp_model.lat)
        lon_rad = np.deg2rad(temp_model.lon)
        env = np.cos(lat_rad)[:, None] ** 2
        m20 = env * np.cos(20.0 * lon_rad)[None, :]
        u_temp = np.ascontiguousarray(
            np.broadcast_to(
                (10.0 * m20)[None, :, :], (temp_model.nlev, temp_model.nlat, temp_model.nlon)
            )
        )
        u_temp_ptr = u_temp.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        assert (
            temp_lib.openlbm_prepare_basic_state_grid_checked(
                temp_h,
                u_temp_ptr,
                None,
                None,
                None,
                1e-6,
                None,
                ctypes.byref(exceeded_after_destroy),
                ctypes.byref(staged_after_destroy),
            )
            == 0
        )
        assert exceeded_after_destroy.value == 1
        assert staged_after_destroy.value is not None
    # temp_model handle is now destroyed; freeing staged_after_destroy must remain safe
    temp_lib.openlbm_free_prepared_basic_state(staged_after_destroy)
