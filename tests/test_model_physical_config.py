"""Tests for the proposed resolved config readback and fixed basic-state lifetime."""

import ctypes
import datetime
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


@pytest.mark.parametrize("fmt", ["netcdf", "xarray"])
def test_custom_constants_export_warning_and_explicit_reimport(fmt, tmp_path):
    # Non-resting native basic state ensures the comparison checks the same
    # numerical operator path, not a rest-state optimization versus raw input.
    with DryLBM(truncation=3, nlev=2, num_threads=1, physical_constants=_EXPLICIT) as m:
        lat = np.deg2rad(m.lat)[None, :, None]
        lon = np.deg2rad(m.lon)[None, None, :]
        sigma = m.sigma[:, None, None]
        shape = (m.nlev, m.nlat, m.nlon)
        T = np.broadcast_to(222 + 62 * sigma + 3 * np.cos(lat) * np.cos(lon), shape).copy()
        u = np.broadcast_to(8 * np.cos(lat) + 2 * np.cos(lat) * np.cos(lon), shape).copy()
        ps = 98000 + 600 * np.cos(lat[0]) * np.sin(lon[0])
        m.set_basic_state(u=u, T=T, ps=ps, warn_subtruncation=False)
        probe = np.zeros(m.state_size)
        probe[1] = 1e-5
        expected = m.apply_operator(probe)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            if fmt == "netcdf":
                source = m.to_netcdf(tmp_path / "model.nc")
                load = DryLBM.from_netcdf
            else:
                source = m.to_xarray()
                load = DryLBM.from_xarray
        if fmt == "netcdf":
            from netCDF4 import Dataset

            with Dataset(source) as f:
                assert not _FIELDS.intersection(f.ncattrs())
                for key, expected_val in _EXPLICIT.items():
                    assert float(f.getncattr(f"physical_constants_{key}")) == expected_val
        else:
            assert not _FIELDS.intersection(source.attrs)
            for key, expected_val in _EXPLICIT.items():
                assert float(source.attrs[f"physical_constants_{key}"]) == expected_val
        with load(source, num_threads=1, warn_subtruncation=False) as restored:
            assert restored.get_physical_config() == m.get_physical_config()
            for key, value in m.get_basic_state().items():
                np.testing.assert_array_equal(restored.get_basic_state()[key], value)
            np.testing.assert_array_equal(restored.apply_operator(probe), expected)


def test_default_and_explicit_native_defaults_export_without_constant_warning(tmp_path):
    from netCDF4 import Dataset

    prefixed_fields = {f"physical_constants_{k}" for k in _FIELDS}
    with DryLBM(truncation=3, nlev=2, num_threads=1) as default:
        constants = {k: default.get_physical_config()[k] for k in _FIELDS}
    for explicit in (None, constants):
        with DryLBM(truncation=3, nlev=2, num_threads=1, physical_constants=explicit) as model:
            with warnings.catch_warnings(record=True) as records:
                warnings.simplefilter("always", UserWarning)
                ds = model.to_xarray()
                nc_path = model.to_netcdf(tmp_path / "default.nc")
            assert not any("physical_constants" in str(w.message) for w in records)
            assert not prefixed_fields.intersection(ds.attrs)
            with Dataset(nc_path) as f:
                assert not prefixed_fields.intersection(f.ncattrs())


def test_grib_constant_warning_even_for_legacy_compatible_grid(tmp_path):
    pytest.importorskip("eccodes")
    with DryLBM(
        truncation=3,
        nlev=2,
        num_threads=1,
        vertical_scheme="legacy_midpoint",
        hdiff_momentum_mode="legacy",
        physical_constants=_EXPLICIT,
    ) as model:
        with pytest.warns(
            UserWarning, match="GRIB2 output does not store custom physical_constants"
        ) as rec:
            model.to_grib(tmp_path / "custom.grib2")
        msg = str(rec[0].message)
        assert "NetCDF4/xarray also do not persist custom physical_constants" not in msg
        assert "lossless model configuration" not in msg
        assert "to_netcdf()/to_xarray()" in msg
        assert (
            "supported vertical-grid, damping/hyper-diffusion, and custom physical_constants" in msg
        )


def test_custom_constants_warning_as_error_prevents_export_mutation(tmp_path):
    path = tmp_path / "custom.nc"
    with DryLBM(truncation=3, nlev=2, num_threads=1, physical_constants=_EXPLICIT) as model:
        before = model.get_basic_state()
        rev = model.basic_state_revision
        cfg = model.get_physical_config()
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            written = model.to_netcdf(path)
            ds = model.to_xarray()
        assert written == path and path.exists()
        assert model.basic_state_revision == rev
        assert model.get_physical_config() == cfg
        for key, value in before.items():
            np.testing.assert_array_equal(model.get_basic_state()[key], value)
        with (
            DryLBM.from_netcdf(path, num_threads=1) as from_nc,
            DryLBM.from_xarray(ds, num_threads=1) as from_xr,
        ):
            assert from_nc.get_physical_config() == cfg
            assert from_xr.get_physical_config() == cfg


@pytest.mark.parametrize("fmt", ["netcdf", "xarray"])
def test_persisted_physical_constants_caller_override_precedence(fmt, tmp_path):
    override = {
        "radius": 3389500.0,
        "omega": 7.0882e-5,
        "gravity": 3.72076,
        "r_gas": 191.0,
        "cp": 735.0,
        "p_ref": 610.0,
    }
    with DryLBM(truncation=3, nlev=2, num_threads=1) as earth_default:
        earth_constants = {k: earth_default.get_physical_config()[k] for k in _FIELDS}

    with DryLBM(truncation=3, nlev=2, num_threads=1, physical_constants=_EXPLICIT) as m:
        if fmt == "netcdf":
            source = m.to_netcdf(tmp_path / "override.nc")
            load = DryLBM.from_netcdf
        else:
            source = m.to_xarray()
            load = DryLBM.from_xarray

    with (
        load(source, num_threads=1, physical_constants=override) as overridden,
        load(source, num_threads=1, physical_constants=None) as explicit_none,
    ):
        assert {k: overridden.get_physical_config()[k] for k in _FIELDS} == override
        assert {k: explicit_none.get_physical_config()[k] for k in _FIELDS} == earth_constants


@pytest.mark.parametrize("fmt", ["netcdf", "xarray"])
@pytest.mark.parametrize("omega", [0.0, -7.3e-5])
def test_persisted_physical_constants_non_rotating_and_retrograde_omega(fmt, omega, tmp_path):
    constants = {**_EXPLICIT, "omega": omega}
    with DryLBM(truncation=3, nlev=2, num_threads=1, physical_constants=constants) as m:
        m.set_basic_state(**m.get_basic_state(), warn_subtruncation=False)
        probe = np.zeros(m.state_size)
        probe[2] = 1e-6
        expected = m.apply_operator(probe)
        if fmt == "netcdf":
            source = m.to_netcdf(tmp_path / f"omega_{omega}.nc")
            load = DryLBM.from_netcdf
        else:
            source = m.to_xarray()
            load = DryLBM.from_xarray
        with load(source, num_threads=1) as restored:
            assert restored.get_physical_config() == m.get_physical_config()
            assert restored.get_physical_config()["omega"] == omega
            np.testing.assert_array_equal(restored.apply_operator(probe), expected)


@pytest.mark.parametrize("fmt", ["netcdf", "xarray"])
def test_persisted_physical_constants_partial_attrs_rejected_unless_overridden(fmt, tmp_path):
    from netCDF4 import Dataset

    with DryLBM(truncation=3, nlev=2, num_threads=1, physical_constants=_EXPLICIT) as m:
        if fmt == "netcdf":
            source = m.to_netcdf(tmp_path / "partial.nc")
            with Dataset(source, "a") as f:
                f.delncattr("physical_constants_p_ref")
            load = DryLBM.from_netcdf
        else:
            source = m.to_xarray()
            del source.attrs["physical_constants_p_ref"]
            load = DryLBM.from_xarray

    with pytest.raises(ValueError, match="Incomplete persisted physical_constants"):
        load(source, num_threads=1)

    with load(source, num_threads=1, physical_constants=_EXPLICIT) as overridden:
        assert {k: overridden.get_physical_config()[k] for k in _FIELDS} == _EXPLICIT


@pytest.mark.parametrize("fmt", ["netcdf", "xarray"])
@pytest.mark.parametrize(
    ("bad_field", "bad_value"),
    [
        ("radius", 0.0),
        ("gravity", -1.0),
        ("cp", float("nan")),
        ("omega", float("inf")),
        ("r_gas", "287.5"),
    ],
)
def test_persisted_physical_constants_invalid_attrs_rejected_unless_overridden(
    fmt, bad_field, bad_value, tmp_path
):
    from netCDF4 import Dataset

    with DryLBM(truncation=3, nlev=2, num_threads=1, physical_constants=_EXPLICIT) as m:
        if fmt == "netcdf":
            source = m.to_netcdf(tmp_path / f"invalid_{bad_field}.nc")
            with Dataset(source, "a") as f:
                f.setncattr(f"physical_constants_{bad_field}", bad_value)
            load = DryLBM.from_netcdf
        else:
            source = m.to_xarray()
            source.attrs[f"physical_constants_{bad_field}"] = bad_value
            load = DryLBM.from_xarray

    with pytest.raises(ValueError):
        load(source, num_threads=1)

    with load(source, num_threads=1, physical_constants=_EXPLICIT) as overridden:
        assert {k: overridden.get_physical_config()[k] for k in _FIELDS} == _EXPLICIT


@pytest.mark.parametrize(
    "bad_bool",
    [True, False, np.bool_(True), np.array(True), np.array(False)],
)
def test_persisted_physical_constants_bool_attr_rejected_in_xarray(bad_bool):
    with DryLBM(truncation=3, nlev=2, num_threads=1, physical_constants=_EXPLICIT) as m:
        ds = m.to_xarray()
    ds.attrs["physical_constants_p_ref"] = bad_bool
    with pytest.raises(ValueError, match="not bool"):
        DryLBM.from_xarray(ds, num_threads=1)
    with DryLBM.from_xarray(ds, num_threads=1, physical_constants=_EXPLICIT) as overridden:
        assert {k: overridden.get_physical_config()[k] for k in _FIELDS} == _EXPLICIT


@pytest.mark.parametrize(
    "bad_value",
    [
        6300000.0 + 0j,
        6300000.0 + 1j,
        np.complex64(6300000.0 + 0j),
        np.complex128(6300000.0 + 1j),
        np.array(6300000.0 + 1j),
        np.array([6300000.0]),
        np.ma.array(6300000.0, mask=True),
        np.timedelta64(6300000, "s"),
        np.timedelta64(6300000, "ns"),
        np.timedelta64("NaT", "s"),
        np.array(np.timedelta64(6300000, "s")),
        np.array(np.timedelta64(6300000, "ns")),
        np.array(np.timedelta64(6300000, "s"), dtype=object),
        np.ma.array(np.timedelta64(6300000, "ns"), mask=False),
        np.datetime64("2020-01-01"),
        np.array(np.datetime64("2020-01-01T00:00:00", "ns")),
        datetime.timedelta(seconds=6300000),
        None,
    ],
)
def test_persisted_physical_constants_non_real_attr_rejected_in_xarray(bad_value):
    with DryLBM(truncation=3, nlev=2, num_threads=1, physical_constants=_EXPLICIT) as m:
        ds = m.to_xarray()
    ds.attrs["physical_constants_radius"] = bad_value
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="finite real scalar"):
            DryLBM.from_xarray(ds, num_threads=1)
    with DryLBM.from_xarray(ds, num_threads=1, physical_constants=_EXPLICIT) as overridden:
        assert {k: overridden.get_physical_config()[k] for k in _FIELDS} == _EXPLICIT


@pytest.mark.parametrize(
    "bad_temporal",
    [
        np.timedelta64(6300000, "s"),
        np.timedelta64(6300000, "ns"),
        np.datetime64("2020-01-01"),
    ],
)
def test_direct_physical_constants_rejects_temporal_scalars(bad_temporal):
    bad_constants = {**_EXPLICIT, "radius": bad_temporal}
    with pytest.raises(TypeError, match="real scalar"):
        DryLBM(truncation=3, nlev=2, num_threads=1, physical_constants=bad_constants)


def test_persisted_physical_constants_zero_dim_real_scalar_accepted_in_xarray():
    with DryLBM(truncation=3, nlev=2, num_threads=1, physical_constants=_EXPLICIT) as m:
        expected_cfg = m.get_physical_config()
        ds = m.to_xarray()
    for key, val in _EXPLICIT.items():
        ds.attrs[f"physical_constants_{key}"] = np.array(val, dtype=np.float64)
    ds.attrs["physical_constants_radius"] = np.array(int(_EXPLICIT["radius"]), dtype=np.int64)
    with DryLBM.from_xarray(ds, num_threads=1) as restored:
        assert restored.get_physical_config() == expected_cfg


@pytest.mark.parametrize("fmt", ["netcdf", "xarray"])
def test_legacy_earth_file_without_physical_constants_attrs_loads_defaults(fmt, tmp_path):
    with DryLBM(truncation=3, nlev=2, num_threads=1) as earth:
        expected_cfg = earth.get_physical_config()
        if fmt == "netcdf":
            source = earth.to_netcdf(tmp_path / "earth.nc")
            load = DryLBM.from_netcdf
        else:
            source = earth.to_xarray()
            load = DryLBM.from_xarray
    with load(source, num_threads=1) as restored:
        assert restored.get_physical_config() == expected_cfg
