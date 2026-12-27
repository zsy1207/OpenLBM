"""OpenLBM: High-performance C++20/Python Dry Linear Baroclinic Model."""

from . import reanalysis
from .core import (
    OPENLBM_CONFIG_V2_ABI_VERSION,
    GridSizingMode,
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
