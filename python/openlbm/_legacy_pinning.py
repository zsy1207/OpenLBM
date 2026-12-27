"""Internal historical dry model pinning, matrix checks, and drift guards.

Legacy dry diagnostics and steppers require an immutable snapshot of the
verified DryLBM construction config, basic-state revision, native geometry
readback, and packed dry state layout. Sharing these checks keeps LegacyAIMDry
and LegacyTintgrDry synchronized without altering public APIs or native ABI.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from .core import HdiffMomentumMode, VerticalScheme
from .legacy_history import _copy_f64, _readonly
from .model import DryLBM


def _config(model: object) -> dict[str, int | float | bool]:
    """Require actual immutable construction readback, not caller guesses."""
    if not isinstance(model, DryLBM):
        raise TypeError("historical dry integration requires an actual DryLBM model")
    cfg = model.get_physical_config()
    if cfg.get("schema_version") != 1 or not isinstance(cfg.get("transient_only"), bool):
        raise ValueError("historical dry integration requires verified construction config v1")
    keys = (
        "radius",
        "omega",
        "gravity",
        "r_gas",
        "cp",
        "p_ref",
        "hdiff_order",
        "hdiff_efold_sec",
        "hdiff_momentum_mode",
        "pi_damping",
        "vertical_scheme",
    )
    if not isinstance(cfg, Mapping) or not all(key in cfg for key in keys):
        raise ValueError("incomplete verified model configuration")
    values: dict[str, int | float | bool] = {
        "schema_version": 1,
        "transient_only": cfg["transient_only"],
    }
    for key in keys:
        val = cfg[key]
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, Real) or not math.isfinite(val):
            raise ValueError(f"invalid model configuration value {key}")
        if key in ("hdiff_order", "hdiff_momentum_mode", "vertical_scheme"):
            if not isinstance(val, Integral):
                raise ValueError(f"{key} requires an integer readback")
            values[key] = int(val)
        else:
            values[key] = float(val)
    if any(values[k] <= 0.0 for k in ("radius", "gravity", "r_gas", "cp", "p_ref")):
        raise ValueError("physical configuration must be positive")
    if values["hdiff_order"] < 0:
        raise ValueError(
            f"hdiff_order must be >= 0, got {values['hdiff_order']!r}; "
            "construct DryLBM with a nonnegative integer hdiff_order"
        )
    if values["vertical_scheme"] != VerticalScheme.ARAKAWA_SUAREZ:
        actual_scheme = int(values["vertical_scheme"])
        try:
            scheme_desc = f"VerticalScheme.{VerticalScheme(actual_scheme).name} ({actual_scheme})"
        except ValueError:
            scheme_desc = repr(actual_scheme)
        raise ValueError(
            f"vertical_scheme must be VerticalScheme.ARAKAWA_SUAREZ, got {scheme_desc}; "
            "construct DryLBM with vertical_scheme=VerticalScheme.ARAKAWA_SUAREZ"
        )
    if values["hdiff_momentum_mode"] != HdiffMomentumMode.HISTORICAL_SHIFTED:
        actual_mode = int(values["hdiff_momentum_mode"])
        try:
            mode_desc = f"HdiffMomentumMode.{HdiffMomentumMode(actual_mode).name} ({actual_mode})"
        except ValueError:
            mode_desc = repr(actual_mode)
        raise ValueError(
            f"hdiff_momentum_mode must be HdiffMomentumMode.HISTORICAL_SHIFTED "
            f"('historical_shifted'), got {mode_desc}; "
            "construct DryLBM with hdiff_momentum_mode='historical_shifted'"
        )
    if values["pi_damping"] != 0.0:
        raise ValueError(
            f"pi_damping must be 0.0, got {values['pi_damping']!r}; "
            "construct DryLBM with pi_damping=0.0"
        )
    if not getattr(model, "is_quadratic_grid", False):
        nlat = getattr(model, "nlat", None)
        nlon = getattr(model, "nlon", None)
        trunc = getattr(model, "truncation", None)
        raise ValueError(
            f"is_quadratic_grid must be True, got False "
            f"(truncation={trunc!r}, nlat={nlat!r}, nlon={nlon!r}); "
            "construct DryLBM with a quadratic Gaussian grid "
            "(2*nlat >= 3*truncation+1 and nlon >= 3*truncation+1, or omit nlat/nlon)"
        )
    return values


def _revision(model: object) -> int:
    rev = getattr(model, "basic_state_revision", None)
    if isinstance(rev, (bool, np.bool_)) or not isinstance(rev, Integral) or rev < 0:
        raise ValueError("historical dry integration requires model basic-state revision readback")
    return int(rev)


def _model_dimensions(model: DryLBM) -> tuple[int, int, int, int, int, int]:
    return (
        model.truncation,
        model.nlev,
        model.nlat,
        model.nlon,
        model.nmodes,
        model.state_size,
    )


@dataclass(frozen=True, slots=True)
class PinnedDryModel:
    """Immutable snapshot of pinned historical dry DryLBM configuration and geometry."""

    model: DryLBM
    config: dict[str, int | float | bool]
    revision: int
    version: str
    projection: bool
    geometry: dict[str, np.ndarray]
    dimensions: tuple[int, int, int, int, int, int]


def pin_legacy_dry_model(
    model: DryLBM,
    *,
    projection_error: type[Exception] = ValueError,
    layout_error_message: str = "unexpected dry state layout",
) -> PinnedDryModel:
    """Pin config, revision, projection, read-only native geometry, and dry state layout."""
    cfg = _config(model)
    revision = _revision(model)
    projection = getattr(model, "spectral_truncate", None)
    if not isinstance(projection, bool):
        raise projection_error("model must report effective basic-state projection")
    version = model.version
    # The model's public coordinate arrays are cached Python values.
    # Require an actual native readback at construction and catch later
    # unsupported edits without making ordinary public arrays immutable.
    geometry = {
        key: _readonly(_copy_f64(value, key))
        for key, value in model._read_native_geometry().items()
    }
    if any(not np.array_equal(getattr(model, key), value) for key, value in geometry.items()):
        raise ValueError("cached model geometry differs from actual native geometry")
    dimensions = _model_dimensions(model)
    if dimensions[-1] != (3 * dimensions[1] + 1) * dimensions[4]:
        raise ValueError(layout_error_message)
    return PinnedDryModel(
        model=model,
        config=cfg,
        revision=revision,
        version=version,
        projection=projection,
        geometry=geometry,
        dimensions=dimensions,
    )


def verify_arakawa_suarez_matrices(
    H: np.ndarray,
    ds: np.ndarray,
    geometry: Mapping[str, np.ndarray],
    *,
    r_gas: float,
    hydro_message: str = "historical hydrostatic and actual native matrices disagree",
    thickness_message: str = "historical and native layer thickness disagree",
    adjoint_message: str = "historical and native AS adjoint coefficients disagree",
) -> None:
    """Validate Arakawa-Suarez hydrostatic, thickness, and adjoint matrices against geometry."""
    if not np.allclose(H, geometry["hydro_G"], rtol=3e-13, atol=1e-13):
        raise ValueError(hydro_message)
    if not np.allclose(ds, geometry["dsigma"], rtol=2e-14, atol=0.0):
        raise ValueError(thickness_message)
    expected_W = (H.T * ds[None, :]) / (r_gas * ds[:, None])
    if not np.allclose(expected_W, geometry["omega_W"], rtol=3e-13, atol=1e-13):
        raise ValueError(adjoint_message)


def require_pinned_model(
    pinned: PinnedDryModel,
    *,
    message: str,
    extra_checks: Sequence[Callable[[DryLBM], bool]] = (),
) -> None:
    """Fail closed if any pinned model config, revision, geometry, or extra invariant drifted."""
    model = pinned.model
    if (
        _revision(model) != pinned.revision
        or _config(model) != pinned.config
        or model.version != pinned.version
        or model.spectral_truncate is not pinned.projection
        or pinned.dimensions != _model_dimensions(model)
        or any(
            not np.array_equal(getattr(model, key), value) for key, value in pinned.geometry.items()
        )
        or any(not check(model) for check in extra_checks)
    ):
        raise ValueError(message)
