"""OpenLBM: High-performance C++20/Python Dry Linear Baroclinic Model."""

from __future__ import annotations

import importlib
import warnings
from typing import TYPE_CHECKING, Any

from .core import (
    GridSizingMode,
    HdiffMomentumMode,
    ResidualNorm,
    SolverType,
    TimeScheme,
    VerticalScheme,
)

if TYPE_CHECKING:
    from . import reanalysis
    from .io import (
        convert_fields_to_si,
        from_xarray,
        read_grib,
        read_netcdf,
        to_xarray,
        write_grib,
        write_netcdf,
    )
    from .model import DryLBM, SolveInfo
    from .reanalysis import (
        interpolate_hybrid_to_sigma,
        interpolate_pressure_to_sigma,
        prepare_basic_state,
        regrid_horizontal_to_gaussian,
    )

__version__ = "1.0.1"

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "DryLBM": (".model", "DryLBM"),
    "SolveInfo": (".model", "SolveInfo"),
    "read_netcdf": (".io", "read_netcdf"),
    "write_netcdf": (".io", "write_netcdf"),
    "read_grib": (".io", "read_grib"),
    "write_grib": (".io", "write_grib"),
    "to_xarray": (".io", "to_xarray"),
    "from_xarray": (".io", "from_xarray"),
    "convert_fields_to_si": (".io", "convert_fields_to_si"),
    "reanalysis": (".reanalysis", None),
    "prepare_basic_state": (".reanalysis", "prepare_basic_state"),
    "regrid_horizontal_to_gaussian": (".reanalysis", "regrid_horizontal_to_gaussian"),
    "interpolate_pressure_to_sigma": (".reanalysis", "interpolate_pressure_to_sigma"),
    "interpolate_hybrid_to_sigma": (".reanalysis", "interpolate_hybrid_to_sigma"),
}

_DEPRECATED_CORE_EXPORTS = frozenset(
    {
        "OPENLBM_CONFIG_V2_ABI_VERSION",
        "OpenLBMConfig",
        "OpenLBMConfigV2",
        "OpenLBMSolveInfo",
        "OpenLBMSolveInfoEx",
        "OpenLBMResidualDiagnostics",
        "OpenLBMLib",
        "find_library",
    }
)

__all__ = [
    "DryLBM",
    "SolveInfo",
    "SolverType",
    "ResidualNorm",
    "TimeScheme",
    "HdiffMomentumMode",
    "VerticalScheme",
    "GridSizingMode",
    "OPENLBM_CONFIG_V2_ABI_VERSION",
    "OpenLBMConfig",
    "OpenLBMConfigV2",
    "OpenLBMSolveInfo",
    "OpenLBMSolveInfoEx",
    "OpenLBMResidualDiagnostics",
    "OpenLBMLib",
    "find_library",
    "read_netcdf",
    "write_netcdf",
    "read_grib",
    "write_grib",
    "to_xarray",
    "from_xarray",
    "convert_fields_to_si",
    "reanalysis",
    "prepare_basic_state",
    "regrid_horizontal_to_gaussian",
    "interpolate_pressure_to_sigma",
    "interpolate_hybrid_to_sigma",
    "__version__",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        module = importlib.import_module(module_name, __name__)
        value: Any = module if attr_name is None else getattr(module, attr_name)
        globals()[name] = value
        return value
    if name in _DEPRECATED_CORE_EXPORTS:
        from . import core

        warnings.warn(
            f"Importing {name!r} from 'openlbm' is deprecated and will be removed in a future "
            f"release; import it from 'openlbm.core' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
