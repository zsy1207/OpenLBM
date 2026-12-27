"""Low-level ctypes bindings to the C++20 OpenLBM shared library."""

from __future__ import annotations

import ctypes
import ctypes.util
import operator
import os
import sys
import sysconfig
import threading
from enum import IntEnum
from pathlib import Path
from typing import Any

_SIZE_T_MAX: int = (1 << (ctypes.sizeof(ctypes.c_size_t) * 8)) - 1


def _validate_size_t(value: Any, name: str, *, min_value: int = 0) -> int:
    np_mod = sys.modules.get("numpy")
    if isinstance(value, bool) or (np_mod is not None and isinstance(value, np_mod.bool_)):
        raise ValueError(f"{name} must be an integer, not bool")
    try:
        iv = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}") from exc
    if iv < min_value or iv > _SIZE_T_MAX:
        raise ValueError(f"{name} must be an integer in [{min_value}, {_SIZE_T_MAX}], got {iv}")
    return iv


class SolverType(IntEnum):
    """Steady linear solver selection for L(x) + f = 0."""

    GMRES = 0
    BICGSTAB = 1
    GMRES_LOWMEM = 2
    GCRODR = 3


class ResidualNorm(IntEnum):
    """Convergence residual norm used to gate steady-state solves against ``tol``."""

    ENERGY_SCALED = 0
    UNSCALED = 1


class TimeScheme(IntEnum):
    """Time-integration scheme selection for dx/dt = L(x) + f."""

    SEMI_IMPLICIT = 0
    RK4 = 1


class HdiffMomentumMode(IntEnum):
    """Momentum (vorticity/divergence) horizontal hyper-diffusion convention."""

    SHIFTED = 0
    LEGACY = 1
    HISTORICAL_SHIFTED = 2


class VerticalScheme(IntEnum):
    """Vertical sigma-coordinate discretization scheme selection."""

    SIMMONS_BURRIDGE = 0
    LEGACY_MIDPOINT = 1
    ARAKAWA_SUAREZ = 2


class GridSizingMode(IntEnum):
    """Automatic default Gaussian grid sizing policy when ``nlat=0`` or ``nlon=0``."""

    SMOOTH = 0
    LEGACY_POW2 = 1


OPENLBM_CONFIG_V2_ABI_VERSION = 2


class OpenLBMConfig(ctypes.Structure):
    """C ABI mirror of frozen v0.1 ``struct OpenLBMConfig`` in ``c_api.hpp``."""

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


class OpenLBMConfigV2(ctypes.Structure):
    """C ABI mirror of coordinated versioned/sized ``struct OpenLBMConfigV2`` in ``c_api.hpp``."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("abi_version", ctypes.c_uint32),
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
        ("sigma_half", ctypes.POINTER(ctypes.c_double)),
        ("vertical_scheme", ctypes.c_int),
        ("allow_aliased_grid", ctypes.c_int),
        ("hdiff_momentum_mode", ctypes.c_int),
        ("_reserved_grid_sizing_pad", ctypes.c_int),
        ("grid_sizing_mode", ctypes.c_int),
    ]


class _OpenLBMConfigV2PreHdiff(ctypes.Structure):
    """Pre-``hdiff_momentum_mode`` (#34/#35, 160-byte on 64-bit) prefix of ``OpenLBMConfigV2``."""

    _fields_ = OpenLBMConfigV2._fields_[:-3]


OPENLBM_CONFIG_V2_PRE_HDIFF_SIZE = ctypes.sizeof(_OpenLBMConfigV2PreHdiff)


class _OpenLBMConfigV2PreGridSizing(ctypes.Structure):
    """Pre-``grid_sizing_mode`` (168-byte on 64-bit) prefix of ``OpenLBMConfigV2``."""

    _fields_ = OpenLBMConfigV2._fields_[:-2]


OPENLBM_CONFIG_V2_PRE_GRID_SIZING_SIZE = ctypes.sizeof(_OpenLBMConfigV2PreGridSizing)


class OpenLBMSolveInfo(ctypes.Structure):
    """C ABI mirror of ``struct OpenLBMSolveInfo`` (v0.1 ABI) in ``c_api.hpp``."""

    _fields_ = [
        ("converged", ctypes.c_int),
        ("iterations", ctypes.c_int),
        ("matvecs", ctypes.c_int),
        ("rel_residual", ctypes.c_double),
        ("abs_residual", ctypes.c_double),
        ("elapsed_sec", ctypes.c_double),
    ]


class OpenLBMSolveInfoEx(ctypes.Structure):
    """C ABI mirror of sized ``struct OpenLBMSolveInfoEx`` in ``c_api.hpp``."""

    _fields_ = [
        ("struct_size", ctypes.c_size_t),
        ("converged", ctypes.c_int),
        ("iterations", ctypes.c_int),
        ("matvecs", ctypes.c_int),
        ("rel_residual", ctypes.c_double),
        ("abs_residual", ctypes.c_double),
        ("elapsed_sec", ctypes.c_double),
        ("pinned_converged", ctypes.c_int),
        ("pinned_rel_residual", ctypes.c_double),
        ("pinned_abs_residual", ctypes.c_double),
    ]


class OpenLBMResidualDiagnostics(ctypes.Structure):
    """C ABI mirror of ``struct OpenLBMResidualDiagnostics`` in ``c_api.hpp``."""

    _fields_ = [
        ("rel_scaled", ctypes.c_double),
        ("abs_scaled", ctypes.c_double),
        ("rel_unscaled", ctypes.c_double),
        ("abs_unscaled", ctypes.c_double),
        ("rel_scaled_vor", ctypes.c_double),
        ("rel_scaled_div", ctypes.c_double),
        ("rel_scaled_T", ctypes.c_double),
        ("rel_scaled_pi", ctypes.c_double),
        ("abs_scaled_vor", ctypes.c_double),
        ("abs_scaled_div", ctypes.c_double),
        ("abs_scaled_T", ctypes.c_double),
        ("abs_scaled_pi", ctypes.c_double),
    ]


def _is_windows(platform: str | None = None) -> bool:
    """Return True when targeting Windows."""
    plat = sys.platform if platform is None else platform
    return plat == "win32"


def _library_filenames(platform: str | None = None) -> tuple[str, ...]:
    """Map ``sys.platform`` to platform-specific OpenLBM shared-library filenames."""
    plat = sys.platform if platform is None else platform
    if _is_windows(plat):
        return ("openlbm.dll", "libopenlbm.dll")
    if plat == "darwin":
        return ("libopenlbm.dylib",)
    return ("libopenlbm.so",)


def find_library() -> Path:
    """Locate the native ``openlbm`` shared library via ``OPENLBM_LIB``, build dir, or package dir."""  # noqa: E501
    env_lib = os.environ.get("OPENLBM_LIB")
    if env_lib:
        p = Path(env_lib)
        if p.exists():
            return p
        raise FileNotFoundError(f"OPENLBM_LIB points to non-existent file: {p}")

    lib_names = _library_filenames()
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent

    # An installed wheel is not a source checkout merely because its package
    # directory has two parents. Only real source/editable layouts may search
    # project build directories and choose a library by modification time.
    is_source_checkout = (
        pkg_dir == repo_root / "python" / "openlbm"
        and (repo_root / "pyproject.toml").is_file()
        and (repo_root / "CMakeLists.txt").is_file()
        and (repo_root / "cpp" / "src" / "c_api.cpp").is_file()
    )
    if is_source_checkout:
        # Include scikit-build-core editable redirect paths only in a source tree.
        pkg_dirs = [pkg_dir]
        pkg_mod = sys.modules.get(__package__ or "openlbm")
        if pkg_mod is not None and hasattr(pkg_mod, "__path__"):
            mod_paths = [Path(entry).resolve() for entry in pkg_mod.__path__]
            if pkg_dir in mod_paths:
                for entry_path in mod_paths:
                    if entry_path not in pkg_dirs:
                        pkg_dirs.append(entry_path)

        local_dirs = [
            repo_root / "build",
            repo_root / "build" / "Release",
            repo_root / "build" / "RelWithDebInfo",
            repo_root / "build" / "Debug",
            *pkg_dirs,
            repo_root / "cpp" / "build",
            repo_root / "cpp" / "build" / "Release",
            repo_root / "cpp" / "build" / "RelWithDebInfo",
            repo_root / "cpp" / "build" / "Debug",
            repo_root / "cpp",
            repo_root,
        ]
        local_candidates = [d / name for d in local_dirs for name in lib_names]
        existing_local = [p for p in local_candidates if p.is_file()]
        if existing_local:
            return max(existing_local, key=lambda p: p.stat().st_mtime_ns)
    else:
        # A conventional wheel owns its bundled library. Do not let unrelated
        # sibling builds or extra package paths silently replace it.
        local_candidates = [pkg_dir / name for name in lib_names]
        for path in local_candidates:
            if path.is_file():
                return path

    installed_candidates: list[Path] = []
    for scheme_key in ("platlib", "purelib"):
        site_dir = sysconfig.get_path(scheme_key)
        if site_dir:
            for name in lib_names:
                cand = Path(site_dir) / "openlbm" / name
                if cand not in installed_candidates:
                    installed_candidates.append(cand)
    for path in installed_candidates:
        if path.exists():
            return path

    system_candidates: list[Path] = []
    if not _is_windows():
        system_candidates = [Path("/usr/local/lib") / name for name in lib_names] + [
            Path("/usr/lib") / name for name in lib_names
        ]
    for path in system_candidates:
        if path.exists():
            return path

    found = ctypes.util.find_library("openlbm")
    if found:
        return Path(found)
    searched = [str(p) for p in (*local_candidates, *installed_candidates, *system_candidates)]
    expected = " or ".join(lib_names)
    raise FileNotFoundError(
        f"Could not locate {expected}. Build/install OpenLBM "
        "(e.g. `pip install .` or `cmake -S . -B build && cmake --build build --config Release`) "
        f"or set OPENLBM_LIB. Searched: {searched}"
    )


def load_library(
    lib_path: str | Path | None = None,
) -> tuple[Path, ctypes.CDLL]:
    """Resolve and load the OpenLBM shared library for the current platform.

    On Windows, temporarily registers the resolved DLL's parent directory via
    :func:`os.add_dll_directory` while calling :class:`ctypes.CDLL` so
    dependent runtime DLLs are discoverable without mutating ``PATH`` or
    leaking process-wide DLL search directories.
    """
    path = Path(lib_path) if lib_path is not None else find_library()
    dll_dir_handle = None
    if _is_windows():
        add_dll_directory = getattr(os, "add_dll_directory", None)
        if add_dll_directory is not None:
            parent_dir = path.resolve().parent
            if parent_dir.exists():
                dll_dir_handle = add_dll_directory(str(parent_dir))
    try:
        lib = ctypes.CDLL(str(path))
    finally:
        if dll_dir_handle is not None:
            close = getattr(dll_dir_handle, "close", None)
            if callable(close):
                close()
    return path, lib


class OpenLBMLib:
    """Bound ctypes interface to the native ``openlbm`` shared library."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        self.path, self.lib = load_library(lib_path)
        self._set_precond_max_bytes: Any = None
        self._get_precond_max_bytes: Any = None
        self.has_config_v2: bool = False
        self.has_create_v2_transient: bool = False
        self.has_vertical_grid: bool = False
        self.has_hdiff_momentum_mode: bool = False
        self.has_grid_sizing_mode: bool = False
        self.has_avx2_analysis_panels_enabled: bool = False
        self.has_avx2_analysis_packed_enabled: bool = False
        self.has_get_num_threads: bool = False
        self.has_solve_steady_spec_ex: bool = False
        self.has_solve_steady_grid_ex: bool = False
        self.has_solve_steady_spec_with_norm: bool = False
        self.has_solve_steady_grid_with_norm: bool = False
        self.has_compute_residual_diagnostics: bool = False
        self.has_integrate_spec_ex: bool = False
        self.has_integrate_grid_ex: bool = False
        self.has_integrate_skips_null_info: bool = False
        self.has_solve_info_ex: bool = False
        self.has_is_grid_quadratic: bool = False
        self.has_set_basic_state_grid_ex: bool = False
        self.has_set_basic_state_grid_checked: bool = False
        self.has_staged_basic_state_grid_checked: bool = False
        self.has_truncate_basic_state: bool = False
        self.has_supports_solver_type: bool = False
        self._experimental_weak_ft_lock = threading.Lock()
        self._experimental_weak_ft_checked = False
        self._experimental_weak_ft_fn = None
        self._bind()

    def _bind_optional(
        self,
        name: str,
        argtypes: list[Any],
        restype: Any,
    ) -> bool:
        """Bind an optional symbol if exported by the loaded library."""
        fn = getattr(self.lib, name, None)
        if fn is None:
            return False
        fn.argtypes = argtypes
        fn.restype = restype
        return True

    def set_precond_max_bytes(self, handle: int, max_bytes: int) -> int:
        """Lazily bind and call ``openlbm_set_precond_max_bytes``.

        ``max_bytes`` must be an integer in ``[0, SIZE_MAX]`` (``0`` resets to
        the native 1 GiB default). The cap bounds the persistent
        single-precision tables of the zonal-mean preconditioner for
        non-resting basic states (level operators, dense Schur blocks and
        block-tridiagonal tail);
        it does not bound baseline Thomas block-tridiagonal tables,
        gravity-wave/IMEX matrices, persistent/transient per-thread workspaces
        or peak build/apply/transform/preconditioner scratch (``ws_``,
        ``precond_ws_pool_``, ``TeamScratchLease``), transactional rebuild
        candidates, grid/basic-state buffers, or GMRES Arnoldi basis vectors.
        """
        validated = _validate_size_t(max_bytes, "max_bytes", min_value=0)
        fn = self._set_precond_max_bytes
        if fn is None:
            if not self._bind_optional(
                "openlbm_set_precond_max_bytes",
                [ctypes.c_void_p, ctypes.c_size_t],
                ctypes.c_int,
            ):
                raise RuntimeError(
                    f"Loaded OpenLBM native library ({self.path}) does not export "
                    "'openlbm_set_precond_max_bytes'; rebuild or upgrade libopenlbm.so "
                    "to configure precond_max_bytes."
                )
            fn = self.lib.openlbm_set_precond_max_bytes
            self._set_precond_max_bytes = fn
        return int(fn(handle, validated))

    def get_precond_max_bytes(self, handle: int) -> int:
        """Lazily bind and call ``openlbm_get_precond_max_bytes``."""
        fn = self._get_precond_max_bytes
        if fn is None:
            if not self._bind_optional(
                "openlbm_get_precond_max_bytes",
                [ctypes.c_void_p],
                ctypes.c_size_t,
            ):
                raise RuntimeError(
                    f"Loaded OpenLBM native library ({self.path}) does not export "
                    "'openlbm_get_precond_max_bytes'; rebuild or upgrade libopenlbm.so."
                )
            fn = self.lib.openlbm_get_precond_max_bytes
            self._get_precond_max_bytes = fn
        return int(fn(handle))

    def get_experimental_weak_ft_damping_profiles_fn(self):
        """Lazily bind ``openlbm_experimental_weak_ft_damping_profiles`` if exported."""
        if self._experimental_weak_ft_checked:
            return self._experimental_weak_ft_fn
        with self._experimental_weak_ft_lock:
            if not self._experimental_weak_ft_checked:
                fn = getattr(self.lib, "openlbm_experimental_weak_ft_damping_profiles", None)
                if fn is not None:
                    c_i = ctypes.c_int
                    c_dp = ctypes.POINTER(ctypes.c_double)
                    fn.argtypes = [c_i, c_dp, c_dp, c_dp, c_dp, c_dp]
                    fn.restype = c_i
                self._experimental_weak_ft_fn = fn
                self._experimental_weak_ft_checked = True
        return self._experimental_weak_ft_fn

    @property
    def has_experimental_weak_ft_damping(self) -> bool:
        """Whether the loaded native library exports the experimental weak-FT damping symbol."""
        return self.get_experimental_weak_ft_damping_profiles_fn() is not None

    def supports_solver_type(self, solver_type: SolverType | int) -> bool:
        """Return whether the loaded native library supports ``solver_type``.

        Older v0.1 libraries lacking ``openlbm_supports_solver_type`` only support
        ``SolverType.GMRES`` and ``SolverType.BICGSTAB``; probing prevents silent
        fallback to default GMRES for newer opt-in modes such as ``GMRES_LOWMEM``
        and ``GCRODR``.
        """
        code = int(solver_type)
        if self.has_supports_solver_type:
            return bool(self.lib.openlbm_supports_solver_type(code))
        return code in (int(SolverType.GMRES), int(SolverType.BICGSTAB))

    def integrate_skips_null_info(self) -> bool:
        """Return whether native ``openlbm_integrate_spec*`` skips trailing residual on NULL info.

        Older native libraries lacking ``openlbm_integrate_skips_null_info`` still
        execute the trailing ``op.apply`` residual evaluation even when ``info`` is
        ``NULL``, so chunked trajectory drivers must retain the info-producing path
        to keep matvec counters truthful.
        """
        if self.has_integrate_skips_null_info:
            return bool(self.lib.openlbm_integrate_skips_null_info())
        return False

    def avx2_analysis_panels_enabled(self) -> bool:
        """Return whether opt-in AVX2+FMA horizontal-reduction analysis panels are active.

        Older native libraries lacking ``openlbm_avx2_analysis_panels_enabled`` do
        not implement the opt-in AVX2+FMA analysis panel path, so this returns
        ``False`` to preserve default checkpoint fingerprints.
        """
        if self.has_avx2_analysis_panels_enabled:
            return bool(self.lib.openlbm_avx2_analysis_panels_enabled())
        return False

    def avx2_analysis_packed_enabled(self) -> bool:
        """Return whether opt-in AVX2+FMA exact-order packed analysis is active.

        Older native libraries lacking ``openlbm_avx2_analysis_packed_enabled`` do
        not implement the opt-in AVX2+FMA packed analysis path, so this returns
        ``False`` to preserve default checkpoint fingerprints.
        """
        if self.has_avx2_analysis_packed_enabled:
            return bool(self.lib.openlbm_avx2_analysis_packed_enabled())
        return False

    def _bind(self) -> None:
        lib = self.lib
        c_vp = ctypes.c_void_p
        c_i = ctypes.c_int
        c_ip = ctypes.POINTER(ctypes.c_int)
        c_d = ctypes.c_double
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_sz = ctypes.c_size_t
        c_cp = ctypes.c_char_p
        cfg_p = ctypes.POINTER(OpenLBMConfig)
        cfg_v2_p = ctypes.POINTER(OpenLBMConfigV2)
        info_p = ctypes.POINTER(OpenLBMSolveInfo)
        info_ex_p = ctypes.POINTER(OpenLBMSolveInfoEx)
        diag_p = ctypes.POINTER(OpenLBMResidualDiagnostics)

        # Lifecycle & metadata
        lib.openlbm_default_config.argtypes = [cfg_p, c_i, c_i]
        lib.openlbm_default_config.restype = None

        lib.openlbm_create.argtypes = [cfg_p]
        lib.openlbm_create.restype = c_vp

        has_default_v2 = self._bind_optional(
            "openlbm_default_config_v2", [cfg_v2_p, c_sz, c_i, c_i], c_i
        )
        has_create_v2 = self._bind_optional("openlbm_create_v2", [cfg_v2_p], c_vp)
        self.has_config_v2 = has_default_v2 and has_create_v2
        self.has_create_v2_transient = self._bind_optional(
            "openlbm_create_v2_transient", [cfg_v2_p], c_vp
        )

        lib.openlbm_destroy.argtypes = [c_vp]
        lib.openlbm_destroy.restype = None

        lib.openlbm_last_error.argtypes = [c_vp]
        lib.openlbm_last_error.restype = c_cp

        lib.openlbm_version.argtypes = []
        lib.openlbm_version.restype = c_cp

        self.has_avx2_analysis_panels_enabled = self._bind_optional(
            "openlbm_avx2_analysis_panels_enabled", [], c_i
        )
        self.has_avx2_analysis_packed_enabled = self._bind_optional(
            "openlbm_avx2_analysis_packed_enabled", [], c_i
        )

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

        self.has_is_grid_quadratic = self._bind_optional("openlbm_is_grid_quadratic", [c_vp], c_i)

        lib.openlbm_get_grid.argtypes = [c_vp, c_dp, c_dp, c_dp, c_dp]
        lib.openlbm_get_grid.restype = c_i

        self.has_vertical_grid = self._bind_optional(
            "openlbm_get_vertical_grid", [c_vp, c_dp, c_dp, c_dp, c_dp], c_i
        )

        self.has_hdiff_momentum_mode = self._bind_optional(
            "openlbm_get_hdiff_momentum_mode", [c_vp], c_i
        )

        self.has_grid_sizing_mode = self._bind_optional("openlbm_get_grid_sizing_mode", [c_vp], c_i)

        self.has_get_num_threads = self._bind_optional("openlbm_get_num_threads", [c_vp], c_i)

        lib.openlbm_get_damping_profiles.argtypes = [c_vp, c_dp, c_dp, c_dp]
        lib.openlbm_get_damping_profiles.restype = c_i

        # Basic state
        lib.openlbm_set_basic_state_rest.argtypes = [c_vp, c_dp, c_d]
        lib.openlbm_set_basic_state_rest.restype = c_i

        lib.openlbm_set_basic_state_grid.argtypes = [c_vp, c_dp, c_dp, c_dp, c_dp]
        lib.openlbm_set_basic_state_grid.restype = c_i

        self.has_set_basic_state_grid_ex = self._bind_optional(
            "openlbm_set_basic_state_grid_ex", [c_vp, c_dp, c_dp, c_dp, c_dp, c_i], c_i
        )

        self.has_set_basic_state_grid_checked = self._bind_optional(
            "openlbm_set_basic_state_grid_checked",
            [c_vp, c_dp, c_dp, c_dp, c_dp, c_d, c_i, c_dp, c_ip],
            c_i,
        )

        c_vpp = ctypes.POINTER(c_vp)
        has_prepare_basic_state_grid_checked = self._bind_optional(
            "openlbm_prepare_basic_state_grid_checked",
            [c_vp, c_dp, c_dp, c_dp, c_dp, c_d, c_dp, c_ip, c_vpp],
            c_i,
        )
        has_commit_prepared_basic_state = self._bind_optional(
            "openlbm_commit_prepared_basic_state",
            [c_vp, c_vp],
            c_i,
        )
        has_free_prepared_basic_state = self._bind_optional(
            "openlbm_free_prepared_basic_state",
            [c_vp],
            None,
        )
        self.has_staged_basic_state_grid_checked = (
            has_prepare_basic_state_grid_checked
            and has_commit_prepared_basic_state
            and has_free_prepared_basic_state
        )

        lib.openlbm_get_basic_state_grid.argtypes = [c_vp, c_dp, c_dp, c_dp, c_dp]
        lib.openlbm_get_basic_state_grid.restype = c_i

        self.has_truncate_basic_state = self._bind_optional(
            "openlbm_truncate_basic_state", [c_vp], c_i
        )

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

        self.has_supports_solver_type = self._bind_optional(
            "openlbm_supports_solver_type", [c_i], c_i
        )

        lib.openlbm_solve_steady_spec.argtypes = [c_vp, c_dp, c_dp, c_d, c_i, c_i, c_i, info_p]
        lib.openlbm_solve_steady_spec.restype = c_i

        self.has_solve_steady_spec_ex = self._bind_optional(
            "openlbm_solve_steady_spec_ex",
            [c_vp, c_dp, c_dp, c_d, c_i, c_i, c_i, info_ex_p],
            c_i,
        )

        self.has_solve_steady_spec_with_norm = self._bind_optional(
            "openlbm_solve_steady_spec_with_norm",
            [c_vp, c_dp, c_dp, c_d, c_i, c_i, c_i, c_i, info_ex_p],
            c_i,
        )

        self.has_compute_residual_diagnostics = self._bind_optional(
            "openlbm_compute_residual_diagnostics",
            [c_vp, c_dp, c_dp, diag_p],
            c_i,
        )

        lib.openlbm_solve_steady_grid.argtypes = [
            c_vp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_i,
            c_d,
            c_i,
            c_i,
            c_i,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            info_p,
        ]
        lib.openlbm_solve_steady_grid.restype = c_i

        self.has_solve_steady_grid_ex = self._bind_optional(
            "openlbm_solve_steady_grid_ex",
            [
                c_vp,
                c_dp,
                c_dp,
                c_dp,
                c_dp,
                c_i,
                c_d,
                c_i,
                c_i,
                c_i,
                c_dp,
                c_dp,
                c_dp,
                c_dp,
                c_dp,
                c_dp,
                info_ex_p,
            ],
            c_i,
        )

        self.has_solve_steady_grid_with_norm = self._bind_optional(
            "openlbm_solve_steady_grid_with_norm",
            [
                c_vp,
                c_dp,
                c_dp,
                c_dp,
                c_dp,
                c_i,
                c_d,
                c_i,
                c_i,
                c_i,
                c_i,
                c_dp,
                c_dp,
                c_dp,
                c_dp,
                c_dp,
                c_dp,
                info_ex_p,
                diag_p,
            ],
            c_i,
        )

        lib.openlbm_integrate_spec.argtypes = [c_vp, c_dp, c_dp, c_d, c_i, c_i, c_dp, info_p]
        lib.openlbm_integrate_spec.restype = c_i

        self.has_integrate_spec_ex = self._bind_optional(
            "openlbm_integrate_spec_ex",
            [c_vp, c_dp, c_dp, c_d, c_i, c_i, c_dp, info_ex_p],
            c_i,
        )

        self.has_integrate_skips_null_info = self._bind_optional(
            "openlbm_integrate_skips_null_info", [], c_i
        )

        lib.openlbm_integrate_grid.argtypes = [
            c_vp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_i,
            c_d,
            c_i,
            c_i,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            c_dp,
            info_p,
        ]
        lib.openlbm_integrate_grid.restype = c_i

        self.has_integrate_grid_ex = self._bind_optional(
            "openlbm_integrate_grid_ex",
            [
                c_vp,
                c_dp,
                c_dp,
                c_dp,
                c_dp,
                c_i,
                c_d,
                c_i,
                c_i,
                c_dp,
                c_dp,
                c_dp,
                c_dp,
                c_dp,
                c_dp,
                info_ex_p,
            ],
            c_i,
        )

        self.has_solve_info_ex = (
            self.has_solve_steady_spec_ex
            and self.has_solve_steady_grid_ex
            and self.has_integrate_spec_ex
            and self.has_integrate_grid_ex
        )


_LIB_SINGLETON: OpenLBMLib | None = None


def get_lib(lib_path: str | Path | None = None) -> OpenLBMLib:
    """Return a cached :class:`OpenLBMLib` instance."""
    global _LIB_SINGLETON  # noqa: PLW0603
    if lib_path is not None:
        return OpenLBMLib(lib_path)
    if _LIB_SINGLETON is None:
        _LIB_SINGLETON = OpenLBMLib()
    return _LIB_SINGLETON
