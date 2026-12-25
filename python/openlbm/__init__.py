"""OpenLBM: High-performance C++20/Python Dry Linear Baroclinic Model."""

from .core import (
    OPENLBM_CONFIG_V2_ABI_VERSION,
    HdiffMomentumMode,
    OpenLBMConfig,
    OpenLBMConfigV2,
    OpenLBMLib,
    OpenLBMResidualDiagnostics,
    OpenLBMSolveInfo,
    OpenLBMSolveInfoEx,
    ResidualNorm,
    SolverType,
    TimeScheme,
    VerticalScheme,
    find_library,
)
from .io import from_xarray, read_grib, read_netcdf, to_xarray, write_grib, write_netcdf
from .model import DryLBM, SolveInfo

__version__ = "0.2.0"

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
    "__version__",
]
