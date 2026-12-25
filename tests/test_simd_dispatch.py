"""Tests for runtime CPUID AVX2+FMA dispatch, SSE2 fallback, and ISA isolation."""

from __future__ import annotations

import bisect
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PYTHON_DIR = str(_REPO_ROOT / "python")

_WORKER_CODE = r"""
import json
import numpy as np
import openlbm

model = openlbm.DryLBM(truncation=21, nlev=5)
lat = np.deg2rad(model.lat)
lon = np.deg2rad(model.lon)
sigma = model.sigma
nlev, nlat, nlon = len(sigma), len(lat), len(lon)

# Smooth zonal jet basic state
u = np.zeros((nlev, nlat, nlon), dtype=np.float64)
v = np.zeros((nlev, nlat, nlon), dtype=np.float64)
T = np.zeros((nlev, nlat, nlon), dtype=np.float64)
ps = np.full((nlat, nlon), 100000.0, dtype=np.float64)
for k, s in enumerate(sigma):
    vert = np.sin(np.pi * s)
    for j, phi in enumerate(lat):
        u[k, j, :] = 25.0 * vert * (np.sin(2.0 * phi) ** 2)
        T[k, j, :] = 260.0 - 15.0 * (np.sin(phi) ** 2)

model.set_basic_state(u=u, v=v, T=T, ps=ps, spectral_truncate=True)

# Localized tropical heating forcing
forcing = np.zeros((nlev, nlat, nlon), dtype=np.float64)
for k, s in enumerate(sigma):
    vert = np.sin(np.pi * s)
    for j, phi in enumerate(lat):
        lat_part = np.exp(-((phi / np.deg2rad(15.0)) ** 2))
        for i, lam in enumerate(lon):
            lon_part = np.exp(-(((lam - np.pi) / np.deg2rad(30.0)) ** 2))
            forcing[k, j, i] = 1e-5 * vert * lat_part * lon_part

res_gmres = model.solve_steady(
    forcing_T=forcing, solver="gmres", tol=1e-10, max_iter=200, restart=40
)
res_bicg = model.solve_steady(
    forcing_T=forcing, solver="bicgstab", tol=1e-10, max_iter=200
)
res_int = model.integrate(forcing_T=forcing, dt=1800.0, nsteps=4)

out = {
    "gmres_converged": bool(res_gmres["info"].converged),
    "gmres_rel_residual": float(res_gmres["info"].rel_residual),
    "gmres_T": res_gmres["T"].ravel().tolist(),
    "gmres_u": res_gmres["u"].ravel().tolist(),
    "bicg_converged": bool(res_bicg["info"].converged),
    "bicg_rel_residual": float(res_bicg["info"].rel_residual),
    "bicg_T": res_bicg["T"].ravel().tolist(),
    "int_T": res_int["T"].ravel().tolist(),
}
print(json.dumps(out))
"""


def _run_worker(simd_env: str) -> dict:
    env = os.environ.copy()
    env["OPENLBM_SIMD"] = simd_env
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_PYTHON_DIR}{os.pathsep}{existing}" if existing else _PYTHON_DIR
    proc = subprocess.run(
        [sys.executable, "-c", _WORKER_CODE],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_simd_dispatch_auto_vs_sse2_parity():
    """Default AVX2+FMA path and forced OPENLBM_SIMD=sse2 must agree tightly."""
    res_auto = _run_worker("auto")
    res_sse2 = _run_worker("sse2")

    assert res_auto["gmres_converged"]
    assert res_sse2["gmres_converged"]
    assert res_auto["gmres_rel_residual"] <= 1e-10
    assert res_sse2["gmres_rel_residual"] <= 1e-10

    assert res_auto["bicg_converged"]
    assert res_sse2["bicg_converged"]
    assert res_auto["bicg_rel_residual"] <= 1e-10
    assert res_sse2["bicg_rel_residual"] <= 1e-10

    for key, rtol in [
        ("gmres_T", 1e-9),
        ("gmres_u", 1e-9),
        ("bicg_T", 1e-9),
        ("int_T", 1e-12),
    ]:
        a = np.asarray(res_auto[key], dtype=np.float64)
        b = np.asarray(res_sse2[key], dtype=np.float64)
        rel_l2 = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
        assert rel_l2 < rtol, f"{key} relative L2 diff {rel_l2:.3e} >= {rtol:.3e}"


def _elf_build_id(lib_path: Path) -> str | None:
    readelf = shutil.which("readelf")
    if readelf is None:
        return None
    proc = subprocess.run(
        [readelf, "-n", str(lib_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    m = re.search(r"Build ID:\s*([0-9a-fA-F]+)", proc.stdout)
    return m.group(1).lower() if m else None


def _has_symtab(lib_path: Path) -> bool:
    nm = shutil.which("nm")
    if nm is not None:
        proc = subprocess.run(
            [nm, "--defined-only", str(lib_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0 and bool(proc.stdout.strip())
    readelf = shutil.which("readelf")
    if readelf is not None:
        proc = subprocess.run(
            [readelf, "-S", str(lib_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0 and ".symtab" in proc.stdout
    return True


def _resolve_disassembly_target(lib_path: Path) -> tuple[Path, bool]:
    """Return (path, has_full_symtab), preferring an unstripped build with matching Build ID."""
    if _has_symtab(lib_path):
        return lib_path, True

    build_dir = _REPO_ROOT / "build"
    if build_dir.is_dir():
        target_id = _elf_build_id(lib_path)
        if target_id is not None:
            for candidate in sorted(build_dir.rglob(lib_path.name)):
                if (
                    candidate.is_file()
                    and _has_symtab(candidate)
                    and _elf_build_id(candidate) == target_id
                ):
                    return candidate, True
    return lib_path, False


def _collect_dynsym_ranges(lib_path: Path) -> list[tuple[int, int, str]]:
    nm = shutil.which("nm")
    if nm is None:
        pytest.skip("nm not available to inspect stripped shared library symbol ranges")
    nm_out = subprocess.check_output(
        [nm, "-D", "-S", "-C", "--defined-only", str(lib_path)],
        text=True,
    )
    ranges: list[tuple[int, int, str]] = []
    for line in nm_out.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4 and parts[2] in ("T", "W", "t", "w"):
            addr = int(parts[0], 16)
            size = int(parts[1], 16)
            if size > 0:
                ranges.append((addr, addr + size, parts[3]))
    ranges.sort()
    return ranges


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"),
    reason="Linux x86-64 objdump ISA isolation check",
)
def test_x86_64_disassembly_isa_isolation():
    """Verify zero VEX/YMM/FMA leakage outside openlbm::kernels::avx2 when dual-ISA is built."""
    objdump = shutil.which("objdump")
    if objdump is None:
        pytest.skip("objdump not available")

    import openlbm

    loaded_path = Path(openlbm.find_library())
    target_path, has_full_symtab = _resolve_disassembly_target(loaded_path)
    disasm = subprocess.check_output([objdump, "-d", "-C", str(target_path)], text=True)
    if "openlbm::kernels::avx2::" not in disasm:
        pytest.skip("Loaded library is a single-ISA build (e.g., OPENLBM_NATIVE_ARCH=ON)")

    ymm_re = re.compile(r"\bymm\d+\b")
    fma_re = re.compile(r"^vf(?:n)?m(?:add|sub)\d*(?:pd|ps|sd|ss)$")
    stats: dict[str, list[int]] = {}

    if has_full_symtab:
        fn_re = re.compile(r"^[0-9a-f]+ <(.+)>:$")
        current_fn = None
        for line in disasm.splitlines():
            m = fn_re.match(line)
            if m:
                current_fn = m.group(1)
                stats[current_fn] = [0, 0, 0]  # ymm, fma, vex_mnemonic
                continue
            if current_fn and "\t" in line:
                parts = line.split("\t")
                if len(parts) >= 3:
                    insn = parts[2].strip()
                    if not insn:
                        continue
                    mnemonic = insn.split()[0]
                    if ymm_re.search(insn):
                        stats[current_fn][0] += 1
                    if fma_re.match(mnemonic):
                        stats[current_fn][1] += 1
                    if mnemonic.startswith("v"):
                        stats[current_fn][2] += 1
    else:
        # Stripped shared libraries (e.g. scikit-build-core wheels/editable installs without
        # a matching unstripped build artifact) omit STB_LOCAL symbols, so objdump attributes
        # local AVX2 helpers in gaps between exported symbols to the preceding dynamic symbol.
        # Restrict instruction attribution to each dynamic symbol's exact [addr, addr + size).
        sym_ranges = _collect_dynsym_ranges(target_path)
        assert sym_ranges, f"No defined dynamic code symbols found in {target_path}"
        starts = [s[0] for s in sym_ranges]
        for _, _, name in sym_ranges:
            stats.setdefault(name, [0, 0, 0])
        insn_re = re.compile(r"^\s*([0-9a-f]+):\t[^\t]+\t(.+)$")
        for line in disasm.splitlines():
            m = insn_re.match(line)
            if not m:
                continue
            pc = int(m.group(1), 16)
            idx = bisect.bisect_right(starts, pc) - 1
            if idx < 0:
                continue
            _, end, name = sym_ranges[idx]
            if pc >= end:
                continue
            insn = m.group(2).strip()
            if not insn:
                continue
            mnemonic = insn.split()[0]
            if ymm_re.search(insn):
                stats[name][0] += 1
            if fma_re.match(mnemonic):
                stats[name][1] += 1
            if mnemonic.startswith("v"):
                stats[name][2] += 1

    # Zero VEX/YMM/FMA instructions outside openlbm::kernels::avx2::*
    leaks = [
        (fn, counts)
        for fn, counts in stats.items()
        if "openlbm::kernels::avx2::" not in fn and any(counts)
    ]
    assert not leaks, f"Unexpected VEX/YMM/FMA instructions outside avx2 namespace: {leaks[:5]}"

    # Hot AVX2+FMA kernels must emit both 256-bit YMM and FMA instructions.
    # In a stripped binary, local/inlined helpers (split_lu_factor) and OpenMP outlined
    # bodies (apply_linear_gw_impl._omp_fn.*) have no dynamic symbol entry.
    required_avx2_kernels = (
        [
            "vordiv_to_uv_batch_impl",
            "g2s_batch_impl",
            "s2g_batch_impl",
            "curl_div_batch_impl",
            "split_lu_factor",
            "split_lu_solve",
            "zonal_preconditioner_apply",
            "solve_bicgstab_ex_impl",
            "apply_linear_gw_impl",
        ]
        if has_full_symtab
        else [
            "vordiv_to_uv_batch_impl",
            "g2s_batch_impl",
            "s2g_batch_impl",
            "curl_div_batch_impl",
            "split_lu_solve",
            "zonal_preconditioner_apply",
            "zonal_preconditioner_build_wavenumber",
            "apply_phase2_tile_impl",
            "solve_bicgstab_ex_impl",
        ]
    )
    for kernel in required_avx2_kernels:
        matches = [
            counts
            for fn, counts in stats.items()
            if "openlbm::kernels::avx2::" in fn and kernel in fn
        ]
        assert matches, f"Missing avx2 kernel symbol for {kernel}"
        total_ymm = sum(c[0] for c in matches)
        total_fma = sum(c[1] for c in matches)
        assert total_ymm > 0, f"Expected YMM instructions in avx2::{kernel}"
        assert total_fma > 0, f"Expected FMA instructions in avx2::{kernel}"
