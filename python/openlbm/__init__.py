"""OpenLBM: High-performance C++20/Python Dry Linear Baroclinic Model."""

import warnings
from typing import Any

from . import reanalysis
from .core import (
    HdiffMomentumMode,
    ResidualNorm,
    SolverType,
    TimeScheme,
    VerticalScheme,
)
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

__version__ = "0.2.0"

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
    return sorted(__all__)
