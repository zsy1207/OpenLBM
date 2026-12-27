"""Direct unit tests for internal historical dry model pinning helpers."""

from __future__ import annotations

import numpy as np
import pytest
from openlbm import DryLBM, HdiffMomentumMode, VerticalScheme
from openlbm._legacy_pinning import (
    PinnedDryModel,
    _config,
    _revision,
    pin_legacy_dry_model,
    require_pinned_model,
    verify_arakawa_suarez_matrices,
)
from openlbm.legacy_aim import LegacyAIMDry
from openlbm.legacy_tintgr import (
    LegacyTintgrDry,
    _avx2_analysis_panels_enabled,
    historical_dry_gravity_split,
)
from openlbm.legacy_tintgr import (
    _config as tintgr_config,
)
from openlbm.legacy_tintgr import (
    _revision as tintgr_revision,
)


def _historical_model() -> DryLBM:
    sigma = np.array([0.86, 0.51, 0.14])
    sigma_half = np.array([1.0, 0.70, 0.30, 0.0])
    model = DryLBM(
        truncation=3,
        nlev=3,
        sigma=sigma,
        sigma_half=sigma_half,
        num_threads=1,
        vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ,
        hdiff_order=2,
        hdiff_efold_sec=86400.0,
        hdiff_momentum_mode=HdiffMomentumMode.HISTORICAL_SHIFTED,
        pi_damping=0.0,
        transient_only=True,
    )
    temp = np.broadcast_to(220.0 + 50.0 * model.sigma[:, None, None], (3, model.nlat, model.nlon))
    ps = np.full((model.nlat, model.nlon), 100_000.0)
    u = np.zeros_like(temp)
    v = np.zeros_like(temp)
    model.set_basic_state(u=u, v=v, T=temp.copy(), ps=ps, warn_subtruncation=False)
    return model


def test_legacy_tintgr_reexports_private_helpers():
    assert tintgr_config is _config
    assert tintgr_revision is _revision
    assert callable(_avx2_analysis_panels_enabled)


def test_pin_legacy_dry_model_snapshot_and_validation(monkeypatch):
    with pytest.raises(TypeError, match="DryLBM"):
        pin_legacy_dry_model(object())  # type: ignore[arg-type]

    with (
        DryLBM(
            truncation=3,
            nlev=3,
            num_threads=1,
            vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ,
            hdiff_momentum_mode=HdiffMomentumMode.SHIFTED,
            transient_only=True,
        ) as modern,
        pytest.raises(ValueError, match="historical_shifted"),
    ):
        pin_legacy_dry_model(modern)

    with _historical_model() as model:
        pinned = pin_legacy_dry_model(model)
        assert isinstance(pinned, PinnedDryModel)
        assert pinned.model is model
        assert pinned.revision == model.basic_state_revision
        assert pinned.version == model.version
        assert pinned.projection is model.spectral_truncate
        assert pinned.dimensions == (
            model.truncation,
            model.nlev,
            model.nlat,
            model.nlon,
            model.nmodes,
            model.state_size,
        )
        assert all(not arr.flags.writeable for arr in pinned.geometry.values())

        # Cached geometry mismatch must fail closed.
        orig_sigma = model.sigma.copy()
        model.sigma[0] += 1e-4
        try:
            with pytest.raises(ValueError, match="geometry"):
                pin_legacy_dry_model(model)
        finally:
            model.sigma[:] = orig_sigma

        # Non-boolean spectral_truncate uses caller-selected exception type.
        monkeypatch.setattr(model, "spectral_truncate", 1)
        with pytest.raises(ValueError, match="projection"):
            pin_legacy_dry_model(model, projection_error=ValueError)
        with pytest.raises(TypeError, match="projection"):
            pin_legacy_dry_model(model, projection_error=TypeError)
        monkeypatch.undo()

        # Packed dry state layout mismatch uses caller-selected error message.
        monkeypatch.setattr(model, "_read_native_geometry", lambda: pinned.geometry)
        monkeypatch.setattr(model, "state_size", model.nmodes)
        with pytest.raises(ValueError, match="custom layout error"):
            pin_legacy_dry_model(model, layout_error_message="custom layout error")


def test_verify_arakawa_suarez_matrices_and_tolerances():
    with _historical_model() as model:
        pinned = pin_legacy_dry_model(model)
        H, _M, _g, ds, _tb = historical_dry_gravity_split(
            model.sigma,
            model.sigma_half,
            model.get_basic_state()["T"],
            r_gas=pinned.config["r_gas"],
            cp=pinned.config["cp"],
        )
        r_gas = float(pinned.config["r_gas"])
        verify_arakawa_suarez_matrices(H, ds, pinned.geometry, r_gas=r_gas)

        bad_H = H.copy()
        bad_H[0, 0] += 1e-9
        with pytest.raises(ValueError, match="hydro mismatch"):
            verify_arakawa_suarez_matrices(
                bad_H,
                ds,
                pinned.geometry,
                r_gas=r_gas,
                hydro_message="hydro mismatch",
            )

        bad_ds = ds.copy()
        bad_ds[0] += 1e-10
        with pytest.raises(ValueError, match="thickness mismatch"):
            verify_arakawa_suarez_matrices(
                H,
                bad_ds,
                pinned.geometry,
                r_gas=r_gas,
                thickness_message="thickness mismatch",
            )

        bad_geometry = dict(pinned.geometry)
        bad_W = pinned.geometry["omega_W"].copy()
        bad_W[0, 0] += 1e-9
        bad_geometry["omega_W"] = bad_W
        with pytest.raises(ValueError, match="adjoint mismatch"):
            verify_arakawa_suarez_matrices(
                H,
                ds,
                bad_geometry,
                r_gas=r_gas,
                adjoint_message="adjoint mismatch",
            )


def test_require_pinned_model_detects_all_drift_paths(monkeypatch):
    with _historical_model() as model:
        pinned = pin_legacy_dry_model(model)
        require_pinned_model(pinned, message="pinned model changed")

        # 1. Geometry mutation
        orig_sigma = model.sigma.copy()
        model.sigma[0] += 1e-4
        try:
            with pytest.raises(ValueError, match="changed"):
                require_pinned_model(pinned, message="pinned model changed")
        finally:
            model.sigma[:] = orig_sigma

        # 2. Config drift
        orig_get_cfg = model.get_physical_config
        monkeypatch.setattr(
            model,
            "get_physical_config",
            lambda: {**orig_get_cfg(), "radius": float(pinned.config["radius"]) + 1.0},
        )
        with pytest.raises(ValueError, match="changed"):
            require_pinned_model(pinned, message="pinned model changed")
        monkeypatch.undo()

        # 3. Version drift
        monkeypatch.setattr(DryLBM, "version", property(lambda _self: "drifted-version"))
        with pytest.raises(ValueError, match="changed"):
            require_pinned_model(pinned, message="pinned model changed")
        monkeypatch.undo()

        # 4. Projection drift
        monkeypatch.setattr(model, "spectral_truncate", not pinned.projection)
        with pytest.raises(ValueError, match="changed"):
            require_pinned_model(pinned, message="pinned model changed")
        monkeypatch.undo()

        # 5. Dimension drift
        monkeypatch.setattr(model, "nlon", pinned.dimensions[3] + 1)
        with pytest.raises(ValueError, match="changed"):
            require_pinned_model(pinned, message="pinned model changed")
        monkeypatch.undo()

        # 6. Extra check failure
        with pytest.raises(ValueError, match="extra flag changed"):
            require_pinned_model(
                pinned,
                message="extra flag changed",
                extra_checks=(lambda _model: False,),
            )

        # 7. Basic-state revision drift
        model.set_basic_state_rest()
        with pytest.raises(ValueError, match="changed"):
            require_pinned_model(pinned, message="pinned model changed")


def test_legacy_aim_and_tintgr_preserve_projection_errors_and_avx2_guard(monkeypatch):
    with _historical_model() as model:
        monkeypatch.setattr(model, "spectral_truncate", "invalid")
        with pytest.raises(ValueError, match="projection"):
            LegacyAIMDry(
                model,
                delta=2400.0,
                classic_omit_cross_ke=True,
                subtract_arithmetic_temperature_mean=True,
            )
        with pytest.raises(TypeError, match="projection"):
            LegacyTintgrDry(
                model,
                delta=1200,
                f_spec=np.zeros(model.state_size),
                historic_ke=True,
            )
        monkeypatch.undo()

        stepper = LegacyTintgrDry(
            model,
            delta=1200,
            f_spec=np.zeros(model.state_size),
            historic_ke=True,
        )
        stepper._require_fixed()
        monkeypatch.setattr(
            "openlbm.legacy_tintgr._avx2_analysis_panels_enabled",
            lambda _model: not stepper._avx2_analysis_panels,
        )
        with pytest.raises(ValueError, match="changed"):
            stepper._require_fixed()
