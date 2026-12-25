"""Legacy LBM (ln_solver2.2) dense-matrix baseline model and live DGESV scaling probe.

Legacy dry LBM constructs the full dense N x N REAL*8 linear operator matrix L
column-by-column, writes/reads it to unformatted Fortran binary files, and solves
L x = f via LAPACK DGESV (O(N^3) FLOPs, O(N^2) memory).

Dry-LBM problem dimensions (matching ln_solver2.2):
  - T21L20: 483 active real spectral modes x (3*20 + 1) = 29,463 DOFs
            Dense matrix = 29,463^2 * 8 B = 6.945 GB (6.468 GiB)
            DGESV FLOPs  = (2/3) * N^3    = 1.705e13 FLOPs (17.05 TFLOPs)
  - T42L20: 1,848 active real spectral modes x (3*20 + 1) = 112,728 DOFs
            Dense matrix = 112,728^2 * 8 B = 101.66 GB (94.68 GiB)
            DGESV FLOPs  = (2/3) * N^3     = 9.550e14 FLOPs (955.0 TFLOPs)
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import dataclasses
import sys
import time

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

import numpy as np


@dataclasses.dataclass(frozen=True)
class LegacySpec:
    name: str
    truncation: int
    n_levels: int
    n_lon: int
    n_lat: int
    n_modes: int

    @property
    def n_dof(self) -> int:
        return self.n_modes * (3 * self.n_levels + 1)

    @property
    def dense_matrix_bytes(self) -> int:
        # REAL*8 (8 bytes per entry)
        return self.n_dof * self.n_dof * 8

    @property
    def dense_matrix_mb(self) -> float:
        return self.dense_matrix_bytes / (1024.0 * 1024.0)

    @property
    def dense_matrix_gb_decimal(self) -> float:
        return self.dense_matrix_bytes / 1e9

    @property
    def dgesv_flops(self) -> float:
        # Standard LU factorization + triangular solve FLOP count: (2/3) N^3 + 2 N^2
        n = float(self.n_dof)
        return (2.0 / 3.0) * (n**3) + 2.0 * (n**2)


LEGACY_SPECS: dict[str, LegacySpec] = {
    "T7L5": LegacySpec(
        name="T7L5",
        truncation=7,
        n_levels=5,
        n_lon=24,
        n_lat=12,
        n_modes=63,
    ),
    "T10L10": LegacySpec(
        name="T10L10",
        truncation=10,
        n_levels=10,
        n_lon=32,
        n_lat=16,
        n_modes=120,
    ),
    "T21L20": LegacySpec(
        name="T21L20",
        truncation=21,
        n_levels=20,
        n_lon=64,
        n_lat=32,
        n_modes=483,
    ),
    "T42L20": LegacySpec(
        name="T42L20",
        truncation=42,
        n_levels=20,
        n_lon=128,
        n_lat=64,
        n_modes=1848,
    ),
}


def _get_windows_peak_rss_mb() -> float:
    """Query current process PeakWorkingSetSize in MiB via Windows PSAPI."""

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("PageFaultCount", ctypes.c_uint32),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return 0.0
    try:
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = win_dll("kernel32", use_last_error=True)
        psapi = win_dll("psapi", use_last_error=True)
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.argtypes = []
        get_current_process.restype = ctypes.wintypes.HANDLE
        get_process_memory_info = psapi.GetProcessMemoryInfo
        get_process_memory_info.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.wintypes.DWORD,
        ]
        get_process_memory_info.restype = ctypes.wintypes.BOOL
        handle = get_current_process()
        if get_process_memory_info(handle, ctypes.byref(counters), counters.cb):
            return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def get_peak_rss_mb() -> float:
    """Return current process peak RSS in MiB across Linux, macOS, and Windows.

    On Linux, reads `/proc/self/status` VmHWM rather than `getrusage(RUSAGE_SELF).ru_maxrss`
    because Linux `ru_maxrss` can inherit the parent process's pre-exec high-water
    mark across `fork+exec` (e.g. after a parent ran a large LAPACK DGESV probe).
    On Windows, queries `GetProcessMemoryInfo` via `ctypes`.
    On macOS and other POSIX systems, uses `resource.getrusage` (scaling bytes on
    macOS and KiB on other POSIX platforms).
    """
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        kb = float(line.split()[1])
                        return kb / 1024.0
        except OSError:
            pass

    if sys.platform == "win32":
        return _get_windows_peak_rss_mb()

    if resource is not None:
        maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            # ru_maxrss is in bytes on macOS
            return maxrss / (1024.0 * 1024.0)
        # ru_maxrss is in KiB on Linux and other POSIX systems
        return maxrss / 1024.0

    return 0.0


@dataclasses.dataclass
class DenseLUProbeResult:
    n: int
    elapsed_sec: float
    gflops: float
    matrix_mb: float
    residual_rel: float


def run_dense_lu_probe(sizes: list[int] | None = None, seed: int = 42) -> list[DenseLUProbeResult]:
    """Run live LAPACK DGESV (via numpy.linalg.solve) on scaled dense systems.

    Measures real host GFLOP/s and memory scaling so projected legacy DGESV times
    at T21L20 (N=29,463) and T42L20 (N=112,728) reflect this exact CPU/BLAS stack.
    """
    if sizes is None:
        sizes = [512, 1024, 2048, 3072]

    rng = np.random.default_rng(seed)
    results: list[DenseLUProbeResult] = []

    # Warmup small solve so BLAS threadpool is initialized
    a_w = np.eye(128, dtype=np.float64) + 0.01 * rng.standard_normal((128, 128))
    b_w = rng.standard_normal(128)
    np.linalg.solve(a_w, b_w)

    for n in sizes:
        # Diagonally dominant dense matrix so solve is well-conditioned
        A = rng.standard_normal((n, n)).astype(np.float64)
        A[np.diag_indices(n)] += np.sqrt(float(n)) * 2.0
        b = rng.standard_normal(n).astype(np.float64)

        t0 = time.perf_counter()
        x = np.linalg.solve(A, b)
        elapsed = time.perf_counter() - t0

        res = np.linalg.norm(A @ x - b) / np.linalg.norm(b)
        flops = (2.0 / 3.0) * (float(n) ** 3) + 2.0 * (float(n) ** 2)
        gflops = (flops / elapsed) / 1e9
        matrix_mb = (n * n * 8) / (1024.0 * 1024.0)

        results.append(
            DenseLUProbeResult(
                n=n,
                elapsed_sec=elapsed,
                gflops=gflops,
                matrix_mb=matrix_mb,
                residual_rel=float(res),
            )
        )
        del A, b, x

    return results


def project_legacy_dgesv(
    spec: LegacySpec,
    measured_gflops: float,
    column_apply_sec: float | None = None,
) -> dict[str, float]:
    """Project legacy dense-matrix steady solve cost from measured host DGESV GFLOP/s.

    Note: This projection is conservative — it estimates ONLY the LAPACK DGESV
    factorization + solve time (plus optional column-by-column matrix assembly time
    if column_apply_sec is provided) and omits legacy Fortran binary disk I/O
    (~6.94 GB write + read at T21L20, ~101.7 GB at T42L20).
    """
    dgesv_sec = spec.dgesv_flops / (measured_gflops * 1e9)
    assembly_sec = spec.n_dof * column_apply_sec if column_apply_sec is not None else 0.0
    return {
        "n_dof": float(spec.n_dof),
        "dense_matrix_gb": spec.dense_matrix_gb_decimal,
        "dense_matrix_mib": spec.dense_matrix_mb,
        "dgesv_tflops": spec.dgesv_flops / 1e12,
        "measured_dgesv_gflops": measured_gflops,
        "projected_dgesv_sec": dgesv_sec,
        "projected_assembly_sec": assembly_sec,
        "projected_total_sec": dgesv_sec + assembly_sec,
    }


if __name__ == "__main__":
    probes = run_dense_lu_probe()
    peak_gflops = max(p.gflops for p in probes)
    print("Live dense LAPACK DGESV probe on host:")
    for p in probes:
        print(
            f"  N={p.n:5d}: {p.elapsed_sec:7.4f} s | {p.gflops:6.2f} GFLOP/s | "
            f"matrix={p.matrix_mb:6.1f} MiB | rel_res={p.residual_rel:.2e}"
        )
    print(f"Peak measured DGESV throughput (conservative upper bound): {peak_gflops:.2f} GFLOP/s")
    for key, spec in LEGACY_SPECS.items():
        proj = project_legacy_dgesv(spec, peak_gflops)
        print(
            f"  {key} (N={spec.n_dof:,}): matrix={proj['dense_matrix_gb']:.2f} GB "
            f"({proj['dense_matrix_mib']:.0f} MiB), "
            f"DGESV={proj['dgesv_tflops']:.2f} TFLOPs -> {proj['projected_dgesv_sec']:.1f} s"
        )
