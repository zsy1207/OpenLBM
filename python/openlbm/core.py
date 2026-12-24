"""Low-level ctypes bindings to the C++20 ``libopenlbm.so`` shared library."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
from enum import IntEnum
from pathlib import Path
from typing import Any, Optional


class SolverType(IntEnum):
    """Steady linear solver selection for L(x) + f = 0."""

    GMRES = 0
    BICGSTAB = 1


class TimeScheme(IntEnum):
    """Time-integration scheme selection for dx/dt = L(x) + f."""

    SEMI_IMPLICIT = 0
    RK4 = 1


class OpenLBMConfig(ctypes.Structure):
    """C ABI mirror of ``struct OpenLBMConfig`` in ``c_api.hpp``."""

    _fields_ = [
        ("truncation", ctypes.c_int),
        ("nlat", ctypes.c_int),
        ("nlon", ctypes.c_int),
        ("nlev", ctypes.c_int),
        ("sigma", ctypes.POINTER(ctypes.c_double)),
        ("radius", ctypes.c_double),
        ("omega", ctypes.c_double),
        ("gravity", ctypes.c_double),
        ("r_gas", ctypes.c_double),
        ("cp", ctypes.c_double),
        ("p_ref", ctypes.c_double),
        ("hdiff_order", ctypes.c_int),
        ("hdiff_efold_sec", ctypes.c_double),
        ("rayleigh_vor", ctypes.POINTER(ctypes.c_double)),
        ("rayleigh_div", ctypes.POINTER(ctypes.c_double)),
        ("newtonian_T", ctypes.POINTER(ctypes.c_double)),
        ("pi_damping", ctypes.c_double),
        ("num_threads", ctypes.c_int),
    ]


class OpenLBMSolveInfo(ctypes.Structure):
    """C ABI mirror of ``struct OpenLBMSolveInfo`` in ``c_api.hpp``."""

    _fields_ = [
        ("converged", ctypes.c_int),
        ("iterations", ctypes.c_int),
        ("matvecs", ctypes.c_int),
        ("rel_residual", ctypes.c_double),
        ("abs_residual", ctypes.c_double),
        ("elapsed_sec", ctypes.c_double),
    ]


def find_library() -> Path:
    """Locate ``libopenlbm.so`` via ``OPENLBM_LIB``, build dir, or package dir."""
    env_lib = os.environ.get("OPENLBM_LIB")
    if env_lib:
        p = Path(env_lib)
        if p.exists():
            return p
        raise FileNotFoundError(f"OPENLBM_LIB points to non-existent file: {p}")

    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    local_candidates = [
        repo_root / "build" / "libopenlbm.so",
        pkg_dir / "libopenlbm.so",
        repo_root / "cpp" / "build" / "libopenlbm.so",
        repo_root / "cpp" / "libopenlbm.so",
        repo_root / "libopenlbm.so",
    ]
    existing_local = [p for p in local_candidates if p.exists()]
    if existing_local:
        # In editable installs, prefer the most recently built shared library
        # so a fresh `make` into build/libopenlbm.so is never shadowed by a stale copy.
        return max(existing_local, key=lambda p: p.stat().st_mtime_ns)

    system_candidates = [
        Path("/usr/local/lib/libopenlbm.so"),
        Path("/usr/lib/libopenlbm.so"),
    ]
    for path in system_candidates:
        if path.exists():
            return path
    found = ctypes.util.find_library("openlbm")
    if found:
        return Path(found)
    searched = [str(p) for p in (*local_candidates, *system_candidates)]
    raise FileNotFoundError(
        "Could not locate libopenlbm.so. Build the C++ core (e.g. `make` at the project root) "
        f"or set OPENLBM_LIB. Searched: {searched}"
    )


class OpenLBMLib:
    """Bound ctypes interface to ``libopenlbm.so``."""

    def __init__(self, lib_path: Optional[str | Path] = None) -> None:
        path = Path(lib_path) if lib_path is not None else find_library()
        self.path = path
        self.lib = ctypes.CDLL(str(path))
        self._set_precond_max_bytes: Any = None
        self._get_precond_max_bytes: Any = None
        self._bind()

    def _bind_optional(self, name: str, argtypes: list[Any], restype: Any) -> Any:
        fn = getattr(self.lib, name, None)
        if fn is None:
            return None
        fn.argtypes = argtypes
        fn.restype = restype
        return fn

    def set_precond_max_bytes(self, handle: int, max_bytes: int) -> int:
        """Lazily bind and call ``openlbm_set_precond_max_bytes``."""
        fn = self._set_precond_max_bytes
        if fn is None:
            fn = self._bind_optional(
                "openlbm_set_precond_max_bytes",
                [ctypes.c_void_p, ctypes.c_size_t],
                ctypes.c_int,
            )
            if fn is None:
                raise RuntimeError(
                    f"Loaded OpenLBM native library ({self.path}) does not export "
                    "'openlbm_set_precond_max_bytes'; rebuild or upgrade libopenlbm.so "
                    "to configure precond_max_bytes."
                )
            self._set_precond_max_bytes = fn
        return int(fn(handle, max_bytes))

    def get_precond_max_bytes(self, handle: int) -> int:
        """Lazily bind and call ``openlbm_get_precond_max_bytes``."""
        fn = self._get_precond_max_bytes
        if fn is None:
            fn = self._bind_optional(
                "openlbm_get_precond_max_bytes",
                [ctypes.c_void_p],
                ctypes.c_size_t,
            )
            if fn is None:
                raise RuntimeError(
                    f"Loaded OpenLBM native library ({self.path}) does not export "
                    "'openlbm_get_precond_max_bytes'; rebuild or upgrade libopenlbm.so."
                )
            self._get_precond_max_bytes = fn
        return int(fn(handle))

    def _bind(self) -> None:
        lib = self.lib
        c_vp = ctypes.c_void_p
        c_i = ctypes.c_int
        c_d = ctypes.c_double
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_sz = ctypes.c_size_t
        c_cp = ctypes.c_char_p
        cfg_p = ctypes.POINTER(OpenLBMConfig)
        info_p = ctypes.POINTER(OpenLBMSolveInfo)

        # Lifecycle & metadata
        lib.openlbm_default_config.argtypes = [cfg_p, c_i, c_i]
        lib.openlbm_default_config.restype = None

        lib.openlbm_create.argtypes = [cfg_p]
        lib.openlbm_create.restype = c_vp

        lib.openlbm_destroy.argtypes = [c_vp]
        lib.openlbm_destroy.restype = None

        lib.openlbm_last_error.argtypes = [c_vp]
        lib.openlbm_last_error.restype = c_cp

        lib.openlbm_version.argtypes = []
        lib.openlbm_version.restype = c_cp

        lib.openlbm_memory_bytes.argtypes = [c_vp]
        lib.openlbm_memory_bytes.restype = c_sz

        # Dimension & grid queries
        for fn in (
            "openlbm_get_truncation",
            "openlbm_get_nlat",
            "openlbm_get_nlon",
            "openlbm_get_nlev",
            "openlbm_get_nmodes",
            "openlbm_get_state_size",
        ):
            getattr(lib, fn).argtypes = [c_vp]
            getattr(lib, fn).restype = c_i

        lib.openlbm_get_grid.argtypes = [c_vp, c_dp, c_dp, c_dp, c_dp]
        lib.openlbm_get_grid.restype = c_i

        lib.openlbm_get_damping_profiles.argtypes = [c_vp, c_dp, c_dp, c_dp]
        lib.openlbm_get_damping_profiles.restype = c_i

        # Basic state
        lib.openlbm_set_basic_state_rest.argtypes = [c_vp, c_dp, c_d]
        lib.openlbm_set_basic_state_rest.restype = c_i

        lib.openlbm_set_basic_state_grid.argtypes = [c_vp, c_dp, c_dp, c_dp, c_dp]
        lib.openlbm_set_basic_state_grid.restype = c_i

        lib.openlbm_get_basic_state_grid.argtypes = [c_vp, c_dp, c_dp, c_dp, c_dp]
        lib.openlbm_get_basic_state_grid.restype = c_i

        # Spectral transforms & state packing
        for fn in (
            "openlbm_grid_to_spec_2d",
            "openlbm_spec_to_grid_2d",
            "openlbm_grid_to_spec_3d",
            "openlbm_spec_to_grid_3d",
        ):
            getattr(lib, fn).argtypes = [c_vp, c_dp, c_dp]
            getattr(lib, fn).restype = c_i

        lib.openlbm_uv_to_vordiv.argtypes = [c_vp, c_dp, c_dp, c_dp, c_dp]
        lib.openlbm_uv_to_vordiv.restype = c_i

        lib.openlbm_vordiv_to_uv.argtypes = [c_vp, c_dp, c_dp, c_dp, c_dp]
        lib.openlbm_vordiv_to_uv.restype = c_i

        lib.openlbm_state_grid_to_spec.argtypes = [c_vp, c_dp, c_dp, c_dp, c_dp, c_i, c_dp]
        lib.openlbm_state_grid_to_spec.restype = c_i

        lib.openlbm_state_spec_to_grid.argtypes = [c_vp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp]
        lib.openlbm_state_spec_to_grid.restype = c_i

        # Operator & solvers
        lib.openlbm_apply_operator.argtypes = [c_vp, c_dp, c_dp]
        lib.openlbm_apply_operator.restype = c_i

        lib.openlbm_solve_steady_spec.argtypes = [c_vp, c_dp, c_dp, c_d, c_i, c_i, c_i, info_p]
        lib.openlbm_solve_steady_spec.restype = c_i

        lib.openlbm_solve_steady_grid.argtypes = [
            c_vp,
            c_dp, c_dp, c_dp, c_dp, c_i,
            c_d, c_i, c_i, c_i,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
            info_p,
        ]
        lib.openlbm_solve_steady_grid.restype = c_i

        lib.openlbm_integrate_spec.argtypes = [c_vp, c_dp, c_dp, c_d, c_i, c_i, c_dp, info_p]
        lib.openlbm_integrate_spec.restype = c_i

        lib.openlbm_integrate_grid.argtypes = [
            c_vp,
            c_dp, c_dp, c_dp, c_dp, c_i,
            c_d, c_i, c_i,
            c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
            info_p,
        ]
        lib.openlbm_integrate_grid.restype = c_i


_LIB_SINGLETON: Optional[OpenLBMLib] = None


def get_lib(lib_path: Optional[str | Path] = None) -> OpenLBMLib:
    """Return a cached :class:`OpenLBMLib` instance."""
    global _LIB_SINGLETON
    if lib_path is not None:
        return OpenLBMLib(lib_path)
    if _LIB_SINGLETON is None:
        _LIB_SINGLETON = OpenLBMLib()
    return _LIB_SINGLETON
