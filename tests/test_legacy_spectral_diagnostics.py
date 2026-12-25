"""Analytic, independent scalar/vector harmonic and dry archive tests."""

import json

import numpy as np
import pytest

from validation.legacy_alignment.compare_daily_spectra import compare_files
from validation.legacy_alignment.spectral_diagnostics import GaussianSpectra, spectral_summary


@pytest.fixture(params=[False, True])
def sphere(request):
    mu, w = np.polynomial.legendre.leggauss(12)
    if request.param:
        mu, w = mu[::-1], w[::-1]
    lat = np.rad2deg(np.arcsin(mu))
    lon = 17 + np.arange(32) * 360 / 32
    basis = GaussianSpectra(lat, lon, w, 8)
    lam = np.deg2rad(lon)[None, :]
    st = mu[:, None]
    ct = np.sqrt(1 - st * st)
    return basis, st, ct, lam


def test_scalar_closed_modes(sphere):
    s, st, ct, lam = sphere
    field = (
        2
        + 3 * np.sqrt(3) * st
        - 4 * np.sqrt(1.5) * ct * np.cos(lam)
        + 5 * np.sqrt(15 / 8) * ct**2 * np.sin(2 * lam)
    )
    c = s.scalar(field)
    expected = np.zeros((9, 9), dtype=complex)
    expected[0, 0] = 2
    expected[1, 0] = 3
    expected[1, 1] = 2
    expected[2, 2] = -2.5j
    np.testing.assert_allclose(c, expected, atol=2e-14, rtol=0)
    np.testing.assert_allclose(
        s.degree_power(c).sum(), s.area_mean_square(field), rtol=2e-14, atol=0
    )


def test_tangent_vector_modes(sphere):
    s, st, ct, lam = sphere
    # Two unitarily normalized degree-one harmonics, with known scale and phase.
    u = -np.sqrt(1.5) * ct + np.sqrt(0.75) * np.sin(lam)
    v = np.sqrt(1.5) * ct + np.sqrt(0.75) * st * np.cos(lam)
    pol, tor = s.wind(u, v)
    p = np.zeros((9, 9), dtype=complex)
    t = np.zeros_like(p)
    p[1, 0] = 1
    p[1, 1] = 0.5
    t[1, 0] = 1
    np.testing.assert_allclose(pol, p, atol=1e-14, rtol=0)
    np.testing.assert_allclose(tor, t, atol=1e-14, rtol=0)
    expected = s.area_mean_square(u) + s.area_mean_square(v)
    np.testing.assert_allclose(
        s.degree_power(pol).sum() + s.degree_power(tor).sum(), expected, rtol=1e-14, atol=0
    )


def _data(sphere, scale=1.0):
    s, st, ct, lam = sphere
    u = -np.sqrt(1.5) * ct + np.sqrt(0.75) * np.sin(lam)
    v = np.sqrt(1.5) * ct + np.sqrt(0.75) * st * np.cos(lam)
    T = 2 + np.sqrt(3) * st - 2 * np.sqrt(1.5) * ct * np.cos(lam)
    ps = 300 + 50 * np.sqrt(3) * st * np.ones_like(lam)
    k = np.array([0.4, 1.05])[None, :, None, None]
    day = np.array([1.0, 0.83])[:, None, None, None]
    return dict(
        u=scale * u[None, None] * k * day,
        v=scale * v[None, None] * k * day,
        T=scale * T[None, None] * k * day,
        ps_Pa=scale * ps[None] * day[:, 0],
        sigma=np.array([0.75, 0.25]),
        sigma_half=np.array([1.0, 0.5, 0.0]),
        lat_north_to_south=s.latitude,
        lon=s.longitude,
        gaussian_weights=s.weights,
        day_sample_count=np.array([71, 72]),
        day_duration_seconds=np.array([85200, 86400]),
        time_midpoint_seconds=np.array([43200, 129600]),
    )


def test_paired_native_archive(sphere, tmp_path):
    old = _data(sphere)
    new = _data(sphere, 1.25)
    ref = tmp_path / "a.npz"
    est = tmp_path / "b.npz"
    dest = tmp_path / "output"
    np.savez_compressed(ref, **old)
    np.savez_compressed(est, **new)
    result = compare_files(ref, est, 8, dest)
    assert json.loads((dest / "summary.json").read_text())["day_count"] == 2
    for family in result["families"].values():
        assert family["all_days"]["relative_l2"] == pytest.approx(0.25, abs=5e-15)
        assert family["all_days"]["amplitude_ratio"] == pytest.approx(1.25, abs=5e-15)
    for typ in result["retained_spectrum_fraction"].values():
        for c in typ.values():
            assert c["all_days_fraction"] == pytest.approx(1.0, abs=2e-14)
    with np.load(dest / "spectral_power.npz", allow_pickle=False) as q:
        np.testing.assert_array_equal(q["sigma"], old["sigma"])
        assert q["T_error_power"].shape == (2, 2, 9)
        assert q["ps_Pa_reference_power"].shape == (2, 9)
    with pytest.raises(ValueError, match="overwrite"):
        compare_files(ref, est, 8, dest)
    with pytest.raises(ValueError, match="limit"):
        compare_files(ref, est, 8, tmp_path / "limited", max_input_bytes=128)
    assert not (tmp_path / "limited").exists()
    new["time_midpoint_seconds"][0] += 1
    np.savez_compressed(est, **new)
    with pytest.raises(ValueError, match="clock"):
        compare_files(ref, est, 8, tmp_path / "mismatch")
    assert not (tmp_path / "mismatch").exists()


def test_zero_reference_and_weights():
    r = np.zeros((2, 3))
    e = np.zeros((2, 3))
    e[:, 1] = 4
    q = spectral_summary(
        dict(reference_power=r, estimate_power=e, error_power=e),
        [(0, 0), (1, 2)],
        time_weights=[1e308, 1e308],
    )
    assert q["all_days"]["relative_l2"] is None
    assert q["all_days"]["absolute_rms"] == 2.0
    assert q["all_days"]["bands"][1]["error_share"] == 1.0


def test_non_gaussian_or_aliased_grid(sphere):
    s, *_ = sphere
    with pytest.raises(ValueError, match="Gaussian"):
        GaussianSpectra(s.latitude + 1e-4, s.longitude, s.weights, 8)
    with pytest.raises(ValueError, match="quadrature"):
        GaussianSpectra(s.latitude, s.longitude[:16], s.weights, 8)


def test_every_mode_against_existing_independent_dense_reference():
    # The existing low-degree FD oracle uses explicit polynomial
    # differentiation and full real spherical matrices without the
    # Condon-Shortley phase, unlike this FFT/Legendre recurrence.
    from validation.nonlinear_fd.nonlinear_reference import DenseSphere

    t, Y, X = 7, 12, 32
    dense = DenseSphere(t, Y, X, radius=1.0)
    diag = GaussianSpectra(
        np.rad2deg(np.arcsin(dense.mu)), np.rad2deg(dense.lon), dense.lat_weights, t
    )
    rng = np.random.default_rng(175)
    x = rng.normal(size=(2, dense.nmodes))
    vor = rng.normal(size=x.shape)
    div = rng.normal(size=x.shape)
    vor[:, 0] = 0.0
    div[:, 0] = 0.0
    grid = dense.synth(x).reshape(2, Y, X)
    u, v = dense.velocity(vor, div)
    pol, tor = diag.wind(u.reshape(2, Y, X), v.reshape(2, Y, X))
    scalar = diag.scalar(grid)

    def expected(a):
        coeff = np.zeros((2, t + 1, t + 1), dtype=np.complex128)
        for m in range(t + 1):
            for n in range(m, t + 1):
                r = dense.idx(m, n)
                coeff[:, n, m] = (-1) ** m * (a[:, r] + (1j * a[:, r + 1] if m else 0.0))
        return coeff

    root = np.sqrt(dense.mode_n * (dense.mode_n + 1.0))
    root[0] = 1.0
    np.testing.assert_allclose(scalar, expected(x), rtol=2e-13, atol=3e-14)
    np.testing.assert_allclose(pol, expected(-div / root), rtol=2e-13, atol=3e-14)
    np.testing.assert_allclose(tor, expected(-vor / root), rtol=2e-13, atol=3e-14)


def test_integer_fields_convert_before_difference(sphere, tmp_path):
    # Difference must be formed in real float64, not overflow in the input
    # integer dtype. A purely uniform scalar is an exact degree-zero mode.
    old = _data(sphere)
    new = _data(sphere)
    for data, val in ((old, np.iinfo(np.int64).min + 1), (new, np.iinfo(np.int64).max)):
        data["T"] = np.full(data["T"].shape, val, dtype=np.int64)
    a, b, d = (tmp_path / p for p in ("a.npz", "b.npz", "result"))
    np.savez_compressed(a, **old)
    np.savez_compressed(b, **new)
    got = compare_files(a, b, 8, d)["families"]["T"]["all_days"]
    assert got["relative_l2"] == pytest.approx(2.0, abs=2e-14)


def test_archive_npy_header_preflight(sphere, tmp_path):
    import io
    import zipfile

    old = _data(sphere)
    a = tmp_path / "a.npz"
    np.savez_compressed(a, **old)
    b = tmp_path / "b.npz"
    # A normal truncated array file with a valid declared shape and only
    # an incomplete payload must be rejected before loading fields.
    raw = io.BytesIO()
    np.save(raw, old["u"], allow_pickle=False)
    member = raw.getvalue()[:-8]
    with zipfile.ZipFile(a) as inp, zipfile.ZipFile(b, "w") as out:
        for item in inp.infolist():
            out.writestr(item.filename, member if item.filename == "u.npy" else inp.read(item))
    with pytest.raises(ValueError, match="declared NPY shape/size"):
        compare_files(a, b, 8, tmp_path / "no-output")
    assert not (tmp_path / "no-output").exists()


def test_grid_caps_and_unsigned_clock(sphere, tmp_path):
    basis, *_ = sphere
    with pytest.raises(ValueError, match="bounds"):
        GaussianSpectra(np.arange(1025), basis.longitude, np.ones(1025), 8)
    with pytest.raises(ValueError, match="bounds"):
        GaussianSpectra(basis.latitude, np.arange(2049), basis.weights, 8)
    data = _data(sphere)
    data["time_midpoint_seconds"] = np.array([129600, 43200], dtype=np.uint64)
    a = tmp_path / "a.npz"
    np.savez_compressed(a, **data)
    with pytest.raises(ValueError, match="sample"):
        compare_files(a, a, 8, tmp_path / "no-output")
