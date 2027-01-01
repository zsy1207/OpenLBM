"""Tests for runtime CPUID AVX2+FMA dispatch, SSE2 fallback, and ISA isolation."""

from __future__ import annotations

import bisect
import hashlib
import importlib.util
import json
import os
import platform
import re
import shlex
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
    "avx2_analysis_panels_enabled": bool(
        model._core.has_avx2_analysis_panels_enabled
        and model._lib.openlbm_avx2_analysis_panels_enabled()
    ),
    "avx2_analysis_packed_enabled": bool(
        model._core.has_avx2_analysis_packed_enabled
        and model._lib.openlbm_avx2_analysis_packed_enabled()
    ),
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


def _run_worker(simd_env: str | None) -> dict:
    env = os.environ.copy()
    if simd_env is None:
        env.pop("OPENLBM_SIMD", None)
    else:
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
    """Default AVX2+FMA panels path, explicit overrides, and forced sse2 must agree tightly."""
    res_default = _run_worker(None)
    res_auto = _run_worker("auto")
    res_sse2 = _run_worker("sse2")
    res_panels = _run_worker("avx2-fma-panels")
    res_packed = _run_worker("avx2-fma-packed")
    res_legacy = _run_worker("avx2-fma-legacy")

    assert (
        res_default["avx2_analysis_panels_enabled"]
        == res_auto["avx2_analysis_panels_enabled"]
        == res_panels["avx2_analysis_panels_enabled"]
    )
    assert not res_sse2["avx2_analysis_panels_enabled"]
    assert not res_packed["avx2_analysis_panels_enabled"]
    assert not res_legacy["avx2_analysis_panels_enabled"]
    assert not res_default["avx2_analysis_packed_enabled"]
    assert not res_auto["avx2_analysis_packed_enabled"]
    assert not res_sse2["avx2_analysis_packed_enabled"]
    assert not res_panels["avx2_analysis_packed_enabled"]
    assert not res_legacy["avx2_analysis_packed_enabled"]
    assert res_packed["avx2_analysis_packed_enabled"] == res_panels["avx2_analysis_panels_enabled"]

    for res in (res_default, res_auto, res_sse2, res_panels, res_packed, res_legacy):
        assert res["gmres_converged"]
        assert res["gmres_rel_residual"] <= 1e-10
        assert res["bicg_converged"]
        assert res["bicg_rel_residual"] <= 1e-10

    for key in ("gmres_T", "gmres_u", "bicg_T", "int_T"):
        assert np.array_equal(
            np.asarray(res_default[key], dtype=np.float64),
            np.asarray(res_auto[key], dtype=np.float64),
        ), f"unset default differed from OPENLBM_SIMD=auto on {key}"
        assert np.array_equal(
            np.asarray(res_default[key], dtype=np.float64),
            np.asarray(res_panels[key], dtype=np.float64),
        ), f"unset default differed from OPENLBM_SIMD=avx2-fma-panels on {key}"

    for label, candidate in (
        ("auto", res_auto),
        ("avx2-fma-panels", res_panels),
        ("avx2-fma-packed", res_packed),
        ("avx2-fma-legacy", res_legacy),
    ):
        for key, rtol in [
            ("gmres_T", 1e-9),
            ("gmres_u", 1e-9),
            ("bicg_T", 1e-9),
            ("int_T", 1e-12),
        ]:
            a = np.asarray(candidate[key], dtype=np.float64)
            b = np.asarray(res_sse2[key], dtype=np.float64)
            rel_l2 = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
            assert rel_l2 < rtol, f"{label} {key} relative L2 diff {rel_l2:.3e} >= {rtol:.3e}"
            if label != "auto":
                c = np.asarray(res_default[key], dtype=np.float64)
                rel_l2_def = float(np.linalg.norm(a - c) / max(np.linalg.norm(c), 1e-30))
                assert rel_l2_def < rtol, (
                    f"{label} {key} relative L2 diff vs default {rel_l2_def:.3e} >= {rtol:.3e}"
                )


_AVX2_SECTION_NAME = ".text.openlbm.avx2"
_YMM_RE = re.compile(r"\bymm\d+\b")
_FMA_RE = re.compile(r"^vf(?:n)?m(?:add|sub)\d*(?:pd|ps|sd|ss)$")
_PACKED_PD_FMA_RE = re.compile(r"^vf(?:n)?madd\d*pd$")
_SCALAR_231SD_FMA_RE = re.compile(r"^vf(?:n)?madd231sd$")
_JUMP_TARGET_RE = re.compile(r"^j[a-z]+\s+([0-9a-f]+)\b")
_INSN_RE = re.compile(r"^\s*([0-9a-f]+):\t[^\t]+\t(.+)$")
_SECTION_RE = re.compile(
    r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+[0-9a-f]+\s+(\S+)"
)
_SYMTAB_RE = re.compile(r"^\s*\[\s*\d+\]\s+\.symtab\b")


def _read_exec_sections(
    readelf: str, lib_path: Path
) -> tuple[dict[str, tuple[int, int, int, int]], bool]:
    """Return ({section_name: (vaddr, end_vaddr, file_offset, size)}, has_symtab)."""
    sh_out = subprocess.check_output([readelf, "-SW", str(lib_path)], text=True)
    exec_sections: dict[str, tuple[int, int, int, int]] = {}
    has_symtab = False
    for line in sh_out.splitlines():
        if _SYMTAB_RE.match(line):
            has_symtab = True
        m = _SECTION_RE.match(line)
        if not m:
            continue
        name = m.group(1)
        vaddr = int(m.group(2), 16)
        offset = int(m.group(3), 16)
        size = int(m.group(4), 16)
        flags = m.group(5)
        if "X" in flags:
            exec_sections[name] = (vaddr, vaddr + size, offset, size)
    return exec_sections, has_symtab


def _read_exec_section_hashes(readelf: str, lib_path: Path) -> dict[str, tuple[int, str]]:
    """Return {section_name: (size, sha256)} for raw bytes of every executable section."""
    exec_sections, _ = _read_exec_sections(readelf, lib_path)
    raw = lib_path.read_bytes()
    hashes: dict[str, tuple[int, str]] = {}
    for name, (_, _, offset, size) in sorted(exec_sections.items()):
        chunk = raw[offset : offset + size]
        assert len(chunk) == size, f"Truncated section {name} in {lib_path}"
        hashes[name] = (size, hashlib.sha256(chunk).hexdigest())
    return hashes


def _collect_nm_ranges(nm: str, lib_path: Path, *, dynamic: bool) -> list[tuple[int, int, str]]:
    cmd = [nm, "-S", "-C", "--defined-only"]
    if dynamic:
        cmd.insert(1, "-D")
    cmd.append(str(lib_path))
    nm_out = subprocess.check_output(cmd, text=True)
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


def _audit_elf_isa_isolation(
    lib_path: Path,
    objdump: str,
    readelf: str,
    nm: str,
) -> dict[str, tuple[int, int, int, int]]:
    """Audit 100% of executable ELF sections directly on the shipped (stripped or unstripped) DSO."""
    exec_sections, has_symtab = _read_exec_sections(readelf, lib_path)
    assert ".text" in exec_sections, f"Missing .text section in {lib_path}"

    dynsym_ranges = _collect_nm_ranges(nm, lib_path, dynamic=True)
    symtab_ranges = _collect_nm_ranges(nm, lib_path, dynamic=False) if has_symtab else []
    avx2_dynsyms = [
        (start, end, name)
        for start, end, name in dynsym_ranges
        if "openlbm::kernels::avx2::" in name
    ]
    avx2_symtab = [
        (start, end, name)
        for start, end, name in symtab_ranges
        if "openlbm::kernels::avx2::" in name
    ]

    if _AVX2_SECTION_NAME not in exec_sections:
        if not avx2_dynsyms and not avx2_symtab:
            pytest.skip("Loaded library is a single-ISA build (e.g., OPENLBM_NATIVE_ARCH=ON)")
        pytest.fail(
            f"{lib_path} contains openlbm::kernels::avx2::* symbols without dedicated "
            f"{_AVX2_SECTION_NAME} ELF section"
        )

    avx2_start, avx2_end, _, _ = exec_sections[_AVX2_SECTION_NAME]
    assert avx2_end > avx2_start, f"{_AVX2_SECTION_NAME} section is empty in {lib_path}"

    # Verify exported dynamic symbol boundaries without requiring internal AVX2
    # kernels to be exported (compatible with -fvisibility=hidden).
    assert dynsym_ranges, f"No exported dynamic function symbols found in {lib_path}"
    misplaced_avx2 = [
        name for start, end, name in avx2_dynsyms if not (avx2_start <= start and end <= avx2_end)
    ]
    assert not misplaced_avx2, (
        f"Exported avx2 symbols outside {_AVX2_SECTION_NAME}: {misplaced_avx2[:5]}"
    )
    non_avx2_in_avx2_sec = [
        name
        for start, end, name in dynsym_ranges
        if "openlbm::kernels::avx2::" not in name and start < avx2_end and end > avx2_start
    ]
    assert not non_avx2_in_avx2_sec, (
        f"Non-avx2 symbols placed inside {_AVX2_SECTION_NAME}: {non_avx2_in_avx2_sec[:5]}"
    )

    # When pre-strip .symtab is present, verify all local/global AVX2 symbols live
    # inside .text.openlbm.avx2 and no baseline/dispatch symbols overlap it.
    if has_symtab:
        assert avx2_symtab, f"No openlbm::kernels::avx2::* symbols found in .symtab of {lib_path}"
        misplaced_local_avx2 = [
            name
            for start, end, name in avx2_symtab
            if not (avx2_start <= start and end <= avx2_end)
        ]
        assert not misplaced_local_avx2, (
            f"Local/global avx2 symbols outside {_AVX2_SECTION_NAME}: {misplaced_local_avx2[:5]}"
        )
        baseline_in_avx2_sec = [
            name
            for start, end, name in symtab_ranges
            if (
                "openlbm::kernels::baseline::" in name
                or "cpu_supports_avx2_fma" in name
                or "use_avx2_fma" in name
            )
            and start < avx2_end
            and end > avx2_start
        ]
        assert not baseline_in_avx2_sec, (
            f"Baseline/dispatch symbols placed inside {_AVX2_SECTION_NAME}: "
            f"{baseline_in_avx2_sec[:5]}"
        )

    # Audit every executable section instruction-by-instruction (no .symtab required).
    section_counts: dict[str, tuple[int, int, int, int]] = {}
    avx2_syms_for_stats = avx2_symtab if avx2_symtab else avx2_dynsyms
    avx2_starts = [s[0] for s in avx2_syms_for_stats]
    avx2_kernel_stats: dict[str, list[int]] = {
        name: [0, 0, 0] for _, _, name in avx2_syms_for_stats
    }
    avx2_kernel_insns: dict[str, list[tuple[int, str]]] = {
        name: [] for _, _, name in avx2_syms_for_stats
    }

    for sec_name in sorted(exec_sections):
        disasm = subprocess.check_output(
            [objdump, "-d", "-j", sec_name, str(lib_path)],
            text=True,
        )
        total = ymm = fma = vex = 0
        for line in disasm.splitlines():
            m = _INSN_RE.match(line)
            if not m:
                continue
            insn = m.group(2).strip()
            if not insn:
                continue
            total += 1
            mnemonic = insn.split()[0]
            has_ymm = bool(_YMM_RE.search(insn))
            has_fma = bool(_FMA_RE.match(mnemonic))
            has_vex = mnemonic.startswith("v")
            if has_ymm:
                ymm += 1
            if has_fma:
                fma += 1
            if has_vex:
                vex += 1
            if sec_name == _AVX2_SECTION_NAME and avx2_starts:
                pc = int(m.group(1), 16)
                idx = bisect.bisect_right(avx2_starts, pc) - 1
                if idx >= 0:
                    _, end, sym_name = avx2_syms_for_stats[idx]
                    if pc < end:
                        avx2_kernel_insns[sym_name].append((pc, insn))
                        if has_ymm:
                            avx2_kernel_stats[sym_name][0] += 1
                        if has_fma:
                            avx2_kernel_stats[sym_name][1] += 1
                        if has_vex:
                            avx2_kernel_stats[sym_name][2] += 1
        section_counts[sec_name] = (total, ymm, fma, vex)

    # Zero VEX/YMM/FMA instructions across 100% of executable bytes outside .text.openlbm.avx2.
    leaks = {
        sec: counts
        for sec, counts in section_counts.items()
        if sec != _AVX2_SECTION_NAME and any(counts[1:])
    }
    assert not leaks, (
        f"Unexpected VEX/YMM/FMA instructions outside {_AVX2_SECTION_NAME} in {lib_path}: {leaks}"
    )

    assert section_counts[".text"][0] > 0, (
        f"Expected executable instructions in .text of {lib_path}"
    )

    # .text.openlbm.avx2 itself must emit 256-bit YMM and FMA instructions.
    avx2_total, avx2_ymm, avx2_fma, _ = section_counts[_AVX2_SECTION_NAME]
    assert avx2_total > 0 and avx2_ymm > 0 and avx2_fma > 0, (
        f"Expected YMM+FMA instructions in {_AVX2_SECTION_NAME}, got {section_counts[_AVX2_SECTION_NAME]}"
    )

    if avx2_syms_for_stats:
        required_avx2_entrypoints = [
            "vordiv_to_uv_batch_impl",
            "g2s_batch_impl",
            "s2g_batch_impl",
            "curl_div_batch_impl",
            "zonal_preconditioner_apply",
            "zonal_preconditioner_build_wavenumber",
            "apply_phase2_tile_impl",
            "apply_phase4_tile_impl",
            "advance_rest_impl",
            "factor_btd_impl",
            "update_basis_tile_4way_impl",
            "float_basis_combine_tile_impl",
            "solve_bicgstab_ex_impl",
        ]
        for kernel in required_avx2_entrypoints:
            matches = [counts for fn, counts in avx2_kernel_stats.items() if kernel in fn]
            assert matches, f"Missing avx2 kernel symbol for {kernel} in {lib_path}"

        # Non-OpenMP-outlined hot kernels must emit both 256-bit YMM and FMA directly inside
        # their symbol extents (OpenMP-parallel wrappers may outline loop bodies into
        # local ._omp_fn.* helpers inside .text.openlbm.avx2, already counted above).
        for kernel in (
            "zonal_preconditioner_apply",
            "zonal_preconditioner_build_wavenumber",
            "apply_phase2_tile_impl",
            "apply_phase4_tile_impl",
            "update_basis_tile_4way_impl",
            "float_basis_combine_tile_impl",
            "solve_bicgstab_ex_impl",
        ):
            matches = [counts for fn, counts in avx2_kernel_stats.items() if kernel in fn]
            assert sum(c[0] for c in matches) > 0, f"Expected YMM instructions in avx2::{kernel}"
            assert sum(c[1] for c in matches) > 0, f"Expected FMA instructions in avx2::{kernel}"

        # Guard against GCC -floop-unroll-and-jam breaking inner-loop AVX2 vectorization
        # in basis tile kernels (falling back to scalar vfnmadd231sd / vfmadd231sd loops).
        avx2_sym_bounds = {name: (start, end) for start, end, name in avx2_syms_for_stats}
        for kernel in ("update_basis_tile_4way_impl", "float_basis_combine_tile_impl"):
            sym_matches = [fn for fn in avx2_kernel_insns if kernel in fn]
            assert sym_matches, f"Missing avx2 kernel symbol for {kernel} in {lib_path}"
            packed_pd_ymm_count = 0
            scalar_231sd_loops: list[tuple[str, str, str]] = []
            for fn in sym_matches:
                sym_start, _ = avx2_sym_bounds[fn]
                insns = avx2_kernel_insns[fn]
                for pc, insn in insns:
                    mnemonic = insn.split()[0]
                    if _YMM_RE.search(insn) and _PACKED_PD_FMA_RE.match(mnemonic):
                        packed_pd_ymm_count += 1
                    jm = _JUMP_TARGET_RE.match(insn)
                    if jm:
                        target = int(jm.group(1), 16)
                        if sym_start <= target < pc:
                            body = [bi for bpc, bi in insns if target <= bpc <= pc]
                            has_scalar_231sd = any(
                                _SCALAR_231SD_FMA_RE.match(bi.split()[0]) for bi in body
                            )
                            has_packed_pd_ymm = any(
                                _YMM_RE.search(bi) and _PACKED_PD_FMA_RE.match(bi.split()[0])
                                for bi in body
                            )
                            if has_scalar_231sd and not has_packed_pd_ymm:
                                scalar_231sd_loops.append((fn, hex(target), hex(pc)))
            assert packed_pd_ymm_count > 0, (
                f"Expected packed 256-bit vfnmadd*pd/vfmadd*pd YMM instructions in avx2::{kernel}"
            )
            assert not scalar_231sd_loops, (
                f"Unexpected scalar vfnmadd231sd/vfmadd231sd loop in avx2::{kernel}: "
                f"{scalar_231sd_loops}"
            )

    return section_counts


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"),
    reason="Linux x86-64 objdump ISA isolation check",
)
def test_x86_64_disassembly_isa_isolation(tmp_path: Path):
    """Verify zero VEX/YMM/FMA leakage outside .text.openlbm.avx2 on both shipped and stripped DSOs."""
    objdump = shutil.which("objdump")
    readelf = shutil.which("readelf")
    nm = shutil.which("nm")
    if objdump is None or readelf is None or nm is None:
        if os.environ.get("CI") or os.environ.get("OPENLBM_REQUIRE_ISA_AUDIT") == "1":
            pytest.fail(
                "ISA isolation audit proof unavailable: binutils (objdump/readelf/nm) not found"
            )
        pytest.skip("binutils (objdump/readelf/nm) not available")

    import openlbm

    loaded_path = Path(openlbm.find_library())
    loaded_counts = _audit_elf_isa_isolation(loaded_path, objdump, readelf, nm)
    loaded_hashes = _read_exec_section_hashes(readelf, loaded_path)

    # Explicitly strip a copy with --strip-all and confirm every executable section's
    # raw bytes and full-section ISA audit counts are identical with zero leaks.
    strip_bin = shutil.which("strip")
    if strip_bin is not None:
        stripped_copy = tmp_path / loaded_path.name
        shutil.copy2(loaded_path, stripped_copy)
        subprocess.run([strip_bin, "--strip-all", str(stripped_copy)], check=True)
        _, has_symtab = _read_exec_sections(readelf, stripped_copy)
        assert not has_symtab, f"Expected strip --strip-all to remove .symtab from {stripped_copy}"
        stripped_hashes = _read_exec_section_hashes(readelf, stripped_copy)
        assert stripped_hashes == loaded_hashes
        stripped_counts = _audit_elf_isa_isolation(stripped_copy, objdump, readelf, nm)
        assert stripped_counts == loaded_counts


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"),
    reason="Linux x86-64 compile_commands and elevated-CXXFLAGS ISA isolation checks",
)
def test_cmake_portable_x86_64_compile_commands_and_elevated_cxxflags(tmp_path: Path):
    """Portable x86-64 builds must enforce baseline x86-64 even under elevated CXXFLAGS."""
    cmake = shutil.which("cmake")
    objdump = shutil.which("objdump")
    readelf = shutil.which("readelf")
    nm = shutil.which("nm")
    if cmake is None or objdump is None or readelf is None or nm is None:
        if os.environ.get("CI") or os.environ.get("OPENLBM_REQUIRE_ISA_AUDIT") == "1":
            pytest.fail("cmake and binutils (objdump/readelf/nm) are required for ISA flag audit")
        pytest.skip("cmake or binutils not available")

    build_dir = tmp_path / "elevated-v3-build"
    env = os.environ.copy()
    env["CXXFLAGS"] = "-march=x86-64-v3 -mavx2 -mfma"
    subprocess.run(
        [
            cmake,
            "-S",
            str(_REPO_ROOT),
            "-B",
            str(build_dir),
            "-DSKBUILD=OFF",
            "-DBUILD_TESTING=OFF",
            "-DOPENLBM_BUILD_STATIC=OFF",
            "-DOPENLBM_NATIVE_ARCH=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        ],
        env=env,
        check=True,
    )

    compile_commands_path = build_dir / "compile_commands.json"
    assert compile_commands_path.is_file(), f"Missing {compile_commands_path}"
    entries = json.loads(compile_commands_path.read_text(encoding="utf-8"))
    assert entries, "compile_commands.json is empty"

    baseline_checked = 0
    avx2_checked = 0
    for entry in entries:
        src_name = Path(entry["file"]).name
        tokens = shlex.split(entry["command"])
        march_flags = [t for t in tokens if t.startswith("-march=")]
        assert march_flags and march_flags[-1] == "-march=x86-64", (
            f"Expected final -march=x86-64 for {src_name}, got {march_flags}"
        )
        march_idx = max(i for i, t in enumerate(tokens) if t == "-march=x86-64")
        if src_name.endswith("_avx2.cpp"):
            avx2_checked += 1
            if src_name == "ordered_kernels_avx2.cpp":
                contract = [t for t in tokens if t.startswith("-ffp-contract=")]
                assert contract and contract[-1] == "-ffp-contract=off", (
                    f"Expected separate rounding for ordered kernels, got {contract}"
                )
            for flag in ("-mavx2", "-mfma", "-fno-lto"):
                assert flag in tokens[march_idx + 1 :], (
                    f"Expected {flag} after -march=x86-64 for {src_name}: {tokens}"
                )
        else:
            baseline_checked += 1
            tail = tokens[march_idx + 1 :]
            for flag in ("-mno-sse3", "-mno-avx", "-mno-avx2", "-mno-fma"):
                assert flag in tail, f"Expected {flag} after -march=x86-64 for {src_name}: {tokens}"
            for forbidden in ("-mavx", "-mavx2", "-mfma", "-march=native"):
                assert forbidden not in tail, (
                    f"Unexpected {forbidden} in baseline TU {src_name}: {tokens}"
                )

    assert baseline_checked == 13, f"Expected 13 baseline TUs, checked {baseline_checked}"
    assert avx2_checked == 7, f"Expected 7 AVX2 TUs, checked {avx2_checked}"

    # Build libopenlbm.so under elevated CXXFLAGS and verify full-section ELF ISA isolation.
    subprocess.run(
        [cmake, "--build", str(build_dir), "--target", "openlbm", "--parallel"],
        env=env,
        check=True,
    )
    built_lib = build_dir / "libopenlbm.so"
    assert built_lib.is_file(), f"Missing built library {built_lib}"
    _audit_elf_isa_isolation(built_lib, objdump, readelf, nm)


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"),
    reason="Linux x86-64 hidden-visibility ISA isolation and wheel audit check",
)
def test_x86_64_hidden_visibility_isa_isolation_and_wheel_audit(tmp_path: Path, monkeypatch):
    """Hidden internal AVX2 symbols must pass pre-strip, byte-identity, and stripped wheel audits."""
    cmake = shutil.which("cmake")
    objdump = shutil.which("objdump")
    readelf = shutil.which("readelf")
    nm = shutil.which("nm")
    strip_bin = shutil.which("strip")
    if any(tool is None for tool in (cmake, objdump, readelf, nm, strip_bin)):
        if os.environ.get("CI") or os.environ.get("OPENLBM_REQUIRE_ISA_AUDIT") == "1":
            pytest.fail("cmake and binutils (objdump/readelf/nm/strip) are required for ISA audit")
        pytest.skip("cmake or binutils not available")
    assert cmake and objdump and readelf and nm and strip_bin

    build_dir = tmp_path / "hidden-vis-build"
    subprocess.run(
        [
            cmake,
            "-S",
            str(_REPO_ROOT),
            "-B",
            str(build_dir),
            "-DSKBUILD=OFF",
            "-DBUILD_TESTING=OFF",
            "-DOPENLBM_BUILD_STATIC=OFF",
            "-DOPENLBM_NATIVE_ARCH=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CXX_VISIBILITY_PRESET=hidden",
            "-DCMAKE_VISIBILITY_INLINES_HIDDEN=ON",
        ],
        check=True,
    )
    subprocess.run(
        [cmake, "--build", str(build_dir), "--target", "openlbm", "--parallel"],
        check=True,
    )
    prestrip_lib = build_dir / "libopenlbm.so"
    assert prestrip_lib.is_file(), f"Missing built library {prestrip_lib}"

    # Verify private symbol policy: zero internal AVX2 symbols are exported dynamically,
    # while public C ABI entry points remain exported.
    dynsym_names = [name for _, _, name in _collect_nm_ranges(nm, prestrip_lib, dynamic=True)]
    assert "openlbm_create" in dynsym_names
    assert not any("openlbm::kernels::avx2::" in name for name in dynsym_names)

    # Pre-strip library has .symtab with local AVX2 symbols all inside .text.openlbm.avx2.
    _, prestrip_has_symtab = _read_exec_sections(readelf, prestrip_lib)
    assert prestrip_has_symtab, f"Expected pre-strip .symtab in {prestrip_lib}"
    prestrip_counts = _audit_elf_isa_isolation(prestrip_lib, objdump, readelf, nm)
    prestrip_hashes = _read_exec_section_hashes(readelf, prestrip_lib)

    # Strip the library and verify exact executable-section byte identity plus both
    # test and manylinux release wheel audits pass without exported private symbols.
    stripped_lib = tmp_path / "libopenlbm.so"
    shutil.copy2(prestrip_lib, stripped_lib)
    subprocess.run([strip_bin, "--strip-all", str(stripped_lib)], check=True)
    _, stripped_has_symtab = _read_exec_sections(readelf, stripped_lib)
    assert not stripped_has_symtab, (
        f"Expected strip --strip-all to remove .symtab from {stripped_lib}"
    )

    stripped_hashes = _read_exec_section_hashes(readelf, stripped_lib)
    assert stripped_hashes == prestrip_hashes
    stripped_counts = _audit_elf_isa_isolation(stripped_lib, objdump, readelf, nm)
    assert stripped_counts == prestrip_counts

    script = _REPO_ROOT / ".github" / "scripts" / "repair_manylinux_wheel.py"
    monkeypatch.syspath_prepend(str(script.parent))
    spec = importlib.util.spec_from_file_location("repair_manylinux_wheel_hidden_test", script)
    assert spec is not None and spec.loader is not None
    wheel_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wheel_mod)

    wheel_summary = wheel_mod.audit_x86_64_isa_isolation(stripped_lib)
    assert wheel_summary["avx2_section"] == _AVX2_SECTION_NAME
    assert wheel_summary["non_avx2_leaks"] == 0
    assert wheel_summary["avx2_ymm_instructions"] > 0
    assert wheel_summary["avx2_fma_instructions"] > 0


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"),
    reason="Linux x86-64 GNU gold linker compatibility check",
)
def test_cmake_gold_linker_compatibility_and_skbuild_fail_closed(tmp_path: Path):
    """GNU gold must succeed on standalone builds, fail closed on SKBUILD, and invalidate cache."""
    cmake = shutil.which("cmake")
    ctest = shutil.which("ctest")
    ld_gold = shutil.which("ld.gold")
    if cmake is None or ctest is None or ld_gold is None:
        pytest.skip("cmake, ctest, or ld.gold not available")

    # 1. Standalone Linux build with GNU gold skips the unsupported INSERT AFTER
    #    linker script, links libopenlbm.so, and passes cpp_simd_dispatch_test.
    gold_build_dir = tmp_path / "gold-standalone-build"
    cfg_gold = subprocess.run(
        [
            cmake,
            "-S",
            str(_REPO_ROOT),
            "-B",
            str(gold_build_dir),
            "-DSKBUILD=OFF",
            "-DBUILD_TESTING=ON",
            "-DOPENLBM_BUILD_STATIC=OFF",
            "-DOPENLBM_NATIVE_ARCH=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=gold",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "continuing standalone build without dedicated .text.openlbm.avx2" in cfg_gold.stdout

    subprocess.run(
        [
            cmake,
            "--build",
            str(gold_build_dir),
            "--target",
            "openlbm",
            "cpp_simd_dispatch_test",
            "--parallel",
        ],
        check=True,
    )
    gold_lib = gold_build_dir / "libopenlbm.so"
    assert gold_lib.is_file(), f"Missing built library {gold_lib}"

    subprocess.run(
        [
            ctest,
            "--test-dir",
            str(gold_build_dir),
            "--output-on-failure",
            "-R",
            "^cpp_simd_dispatch_test",
        ],
        check=True,
    )

    # 2. Re-configuring the same standalone build directory for a wheel build
    #    (SKBUILD=ON) must still fail closed even though the reused cache holds
    #    OPENLBM_REQUIRE_AVX2_SECTION=OFF from the standalone configure.
    cfg_reused_skbuild = subprocess.run(
        [
            cmake,
            "-S",
            str(_REPO_ROOT),
            "-B",
            str(gold_build_dir),
            "-DSKBUILD=ON",
            "-DOPENLBM_NATIVE_ARCH=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=gold",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cfg_reused_skbuild.returncode != 0, (
        "Expected reused standalone build dir reconfigured with SKBUILD=ON + -fuse-ld=gold to fail"
    )
    reused_err = cfg_reused_skbuild.stdout + "\n" + cfg_reused_skbuild.stderr
    assert "SKBUILD" in reused_err
    assert "GNU ld" in reused_err and "LLD" in reused_err

    # 3. Re-configuring the same build directory back to standalone with default
    #    linker flags must invalidate the cached probe result and re-enable
    #    .text.openlbm.avx2.
    readelf = shutil.which("readelf")
    if readelf is not None:
        gold_sections, _ = _read_exec_sections(readelf, gold_lib)
        assert _AVX2_SECTION_NAME not in gold_sections

        subprocess.run(
            [
                cmake,
                "-S",
                str(_REPO_ROOT),
                "-B",
                str(gold_build_dir),
                "-DSKBUILD=OFF",
                "-DBUILD_TESTING=OFF",
                "-DOPENLBM_BUILD_STATIC=OFF",
                "-DOPENLBM_NATIVE_ARCH=OFF",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_SHARED_LINKER_FLAGS=",
            ],
            check=True,
        )
        subprocess.run(
            [cmake, "--build", str(gold_build_dir), "--target", "openlbm", "--parallel"],
            check=True,
        )
        reconfigured_sections, _ = _read_exec_sections(readelf, gold_lib)
        assert _AVX2_SECTION_NAME in reconfigured_sections

    # 4. Fresh wheel builds (SKBUILD=ON) must fail closed at CMake configure time
    #    when the linker rejects the script, and standalone builds with explicit
    #    OPENLBM_REQUIRE_AVX2_SECTION=ON must likewise fail closed.
    skbuild_gold_dir = tmp_path / "gold-skbuild-build"
    cfg_skbuild = subprocess.run(
        [
            cmake,
            "-S",
            str(_REPO_ROOT),
            "-B",
            str(skbuild_gold_dir),
            "-DSKBUILD=ON",
            "-DOPENLBM_NATIVE_ARCH=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=gold",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cfg_skbuild.returncode != 0, "Expected SKBUILD=ON + -fuse-ld=gold to fail at configure"
    combined_err = cfg_skbuild.stdout + "\n" + cfg_skbuild.stderr
    assert "SKBUILD" in combined_err
    assert "GNU ld" in combined_err and "LLD" in combined_err

    cfg_standalone_strict = subprocess.run(
        [
            cmake,
            "-S",
            str(_REPO_ROOT),
            "-B",
            str(tmp_path / "gold-standalone-strict-build"),
            "-DSKBUILD=OFF",
            "-DOPENLBM_REQUIRE_AVX2_SECTION=ON",
            "-DOPENLBM_NATIVE_ARCH=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=gold",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cfg_standalone_strict.returncode != 0, (
        "Expected SKBUILD=OFF + OPENLBM_REQUIRE_AVX2_SECTION=ON + -fuse-ld=gold to fail"
    )
    strict_err = cfg_standalone_strict.stdout + "\n" + cfg_standalone_strict.stderr
    assert "OPENLBM_REQUIRE_AVX2_SECTION=ON" in strict_err
    assert "GNU ld" in strict_err and "LLD" in strict_err


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"),
    reason="Linux x86-64 Ninja Multi-Config linker validation check",
)
def test_cmake_ninja_multi_config_release_linker_validation(tmp_path: Path):
    """Ninja Multi-Config must probe Release-specific linker flags independently."""
    cmake = shutil.which("cmake")
    ninja = shutil.which("ninja")
    ld_gold = shutil.which("ld.gold")
    if cmake is None or ninja is None or ld_gold is None:
        pytest.skip("cmake, ninja, or ld.gold not available")

    # 1. Standalone Ninja Multi-Config with Release-only GNU gold must omit the
    #    unsupported linker script only for Release while keeping it for Debug,
    #    and building --config Release must succeed.
    mc_dir = tmp_path / "ninja-mc-build"
    cfg_standalone = subprocess.run(
        [
            cmake,
            "-G",
            "Ninja Multi-Config",
            "-S",
            str(_REPO_ROOT),
            "-B",
            str(mc_dir),
            "-DSKBUILD=OFF",
            "-DBUILD_TESTING=OFF",
            "-DOPENLBM_BUILD_STATIC=OFF",
            "-DOPENLBM_NATIVE_ARCH=OFF",
            "-DCMAKE_SHARED_LINKER_FLAGS_RELEASE=-fuse-ld=gold",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Release" in cfg_standalone.stdout
    assert (
        "continuing standalone build without dedicated .text.openlbm.avx2" in cfg_standalone.stdout
    )

    debug_link_flags = "\n".join(
        line
        for line in (mc_dir / "CMakeFiles" / "impl-Debug.ninja")
        .read_text(encoding="utf-8")
        .splitlines()
        if "LINK_FLAGS =" in line
    )
    release_link_flags = "\n".join(
        line
        for line in (mc_dir / "CMakeFiles" / "impl-Release.ninja")
        .read_text(encoding="utf-8")
        .splitlines()
        if "LINK_FLAGS =" in line
    )
    assert "openlbm_avx2_section.ld" in debug_link_flags
    assert "openlbm_avx2_section.ld" not in release_link_flags
    assert "-fuse-ld=gold" in release_link_flags

    subprocess.run(
        [
            cmake,
            "--build",
            str(mc_dir),
            "--config",
            "Release",
            "--target",
            "openlbm",
            "--parallel",
        ],
        check=True,
    )
    release_lib = mc_dir / "Release" / "libopenlbm.so"
    assert release_lib.is_file(), f"Missing built library {release_lib}"
    readelf = shutil.which("readelf")
    if readelf is not None:
        release_sections, _ = _read_exec_sections(readelf, release_lib)
        assert _AVX2_SECTION_NAME not in release_sections

    # 2. Re-configuring the same multi-config build directory for a wheel build
    #    (SKBUILD=ON) with Release-only GNU gold must fail closed at configure time.
    cfg_reused_skbuild = subprocess.run(
        [
            cmake,
            "-S",
            str(_REPO_ROOT),
            "-B",
            str(mc_dir),
            "-DSKBUILD=ON",
            "-DOPENLBM_NATIVE_ARCH=OFF",
            "-DCMAKE_SHARED_LINKER_FLAGS_RELEASE=-fuse-ld=gold",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cfg_reused_skbuild.returncode != 0, (
        "Expected reused Ninja Multi-Config dir with SKBUILD=ON + Release gold to fail"
    )
    reused_err = cfg_reused_skbuild.stdout + "\n" + cfg_reused_skbuild.stderr
    assert "Release" in reused_err
    assert "SKBUILD" in reused_err
    assert "GNU ld" in reused_err and "LLD" in reused_err

    # 3. Fresh Ninja Multi-Config wheel configure with Release-only GNU gold
    #    (empty CMAKE_BUILD_TYPE) must also fail closed at configure time.
    cfg_fresh_skbuild = subprocess.run(
        [
            cmake,
            "-G",
            "Ninja Multi-Config",
            "-S",
            str(_REPO_ROOT),
            "-B",
            str(tmp_path / "ninja-mc-skbuild-gold"),
            "-DSKBUILD=ON",
            "-DOPENLBM_NATIVE_ARCH=OFF",
            "-DCMAKE_SHARED_LINKER_FLAGS_RELEASE=-fuse-ld=gold",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cfg_fresh_skbuild.returncode != 0, (
        "Expected fresh Ninja Multi-Config SKBUILD=ON + Release gold to fail at configure"
    )
    fresh_err = cfg_fresh_skbuild.stdout + "\n" + cfg_fresh_skbuild.stderr
    assert "Release" in fresh_err
    assert "SKBUILD" in fresh_err
    assert "GNU ld" in fresh_err and "LLD" in fresh_err

    # 4. Clearing Release gold flags in the multi-config build directory must
    #    invalidate the Release probe cache, allow SKBUILD=ON configure, and
    #    emit .text.openlbm.avx2 in Release/libopenlbm.so.
    subprocess.run(
        [
            cmake,
            "-S",
            str(_REPO_ROOT),
            "-B",
            str(mc_dir),
            "-DSKBUILD=ON",
            "-DOPENLBM_NATIVE_ARCH=OFF",
            "-DCMAKE_SHARED_LINKER_FLAGS_RELEASE=",
        ],
        check=True,
    )
    subprocess.run(
        [
            cmake,
            "--build",
            str(mc_dir),
            "--config",
            "Release",
            "--target",
            "openlbm",
            "--parallel",
        ],
        check=True,
    )
    if readelf is not None:
        reconfigured_sections, _ = _read_exec_sections(readelf, release_lib)
        assert _AVX2_SECTION_NAME in reconfigured_sections


def _load_windows_pe_audit_module():
    script = _REPO_ROOT / ".github" / "scripts" / "verify_windows_wheel_runtime.py"
    spec = importlib.util.spec_from_file_location("verify_windows_wheel_runtime_simd_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _require_windows_pe_audit_deps() -> None:
    missing: list[str] = []
    for pkg in ("pefile", "capstone"):
        if importlib.util.find_spec(pkg) is None:
            missing.append(pkg)
    if missing:
        msg = f"Windows x86-64 PE ISA isolation audit requires {', '.join(missing)}"
        if os.environ.get("CI") or os.environ.get("OPENLBM_REQUIRE_ISA_AUDIT") == "1":
            pytest.fail(msg)
        pytest.skip(msg)


def _coff_exec_section_sizes(obj_path: Path) -> dict[str, int]:
    """Return {section_name: total_raw_bytes} for executable COFF sections in a .obj file."""
    import struct

    data = obj_path.read_bytes()
    if len(data) < 20:
        raise AssertionError(f"Truncated COFF object: {obj_path}")
    machine, nsec, _, sym_off, nsyms, opt_hdr_sz, _ = struct.unpack_from("<HHIIIHH", data, 0)
    assert machine == 0x8664, f"Expected AMD64 COFF object for {obj_path}, got 0x{machine:x}"
    strtab_off = sym_off + nsyms * 18 if sym_off and nsyms else 0
    sizes: dict[str, int] = {}
    sec_off = 20 + opt_hdr_sz
    for i in range(nsec):
        raw_name, _vsz, _vaddr, rsz, _rptr, _, _, _, _, chars = struct.unpack_from(
            "<8sIIIIIIHHI", data, sec_off + i * 40
        )
        if not (chars & 0x20000000):
            continue
        name = raw_name.rstrip(b"\x00").decode("ascii", errors="replace")
        if name.startswith("/") and strtab_off:
            idx = int(name[1:])
            end = data.find(b"\x00", strtab_off + idx)
            name = data[strtab_off + idx : end].decode("ascii", errors="replace")
        sizes[name] = sizes.get(name, 0) + rsz
    return sizes


@pytest.mark.skipif(
    sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"),
    reason="Windows x86-64 PE disassembly ISA isolation check",
)
def test_windows_x86_64_disassembly_isa_isolation():
    """Verify loaded openlbm.dll isolates baseline in .lbmbase and AVX2+FMA in .lbmavx2."""
    _require_windows_pe_audit_deps()
    import openlbm

    loaded_path = Path(openlbm.find_library()).resolve()
    assert loaded_path.is_file(), f"Missing loaded Windows DLL: {loaded_path}"

    audit_mod = _load_windows_pe_audit_module()
    summary = audit_mod.audit_pe_x86_64_isa_isolation(
        loaded_path.read_bytes(), require_exact_c_exports=False
    )
    assert summary["base_section"] == ".lbmbase"
    assert summary["avx2_section"] == ".lbmavx2"
    assert ".text" in summary["exec_sections"]
    assert ".lbmbase" in summary["exec_sections"]
    assert ".lbmavx2" in summary["exec_sections"]
    assert ".lbmbase" in summary["audited_sections"]
    assert ".lbmavx2" in summary["audited_sections"]
    assert summary["unverified_sections"] == [".text"]
    assert summary["crt_text_mode"] in ("static-crt-isolated", "dynamic-crt-isolated")
    assert summary["audit_scope"] == "project-sections-only"
    assert summary["coverage_status"] == "partial-project-sections-only"
    assert summary["exec_bytes_audited"] > 0
    assert summary["exec_bytes_unverified"] == summary["exec_section_bytes"][".text"] > 0
    assert summary["exec_bytes_total"] == (
        summary["exec_bytes_audited"] + summary["exec_bytes_unverified"]
    )
    assert summary["exec_bytes_decoded"] == summary["exec_bytes_audited"]
    assert summary["exec_bytes_decoded"] < summary["exec_bytes_total"]
    assert summary["exec_bytes_skipped"] == 0
    assert summary["exec_bytes_uncovered"] == 0
    assert summary["base_instructions"] > 0
    assert summary["avx2_instructions"] > 0
    assert summary["avx2_ymm_instructions"] > 0
    assert summary["avx2_fma_instructions"] > 0
    assert summary["non_avx2_leaks"] == 0


@pytest.mark.skipif(
    sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"),
    reason="Windows x86-64 elevated-CXXFLAGS PE ISA isolation check",
)
def test_windows_cmake_portable_x86_64_elevated_cxxflags(tmp_path: Path):
    """Portable Windows x86-64 builds must strip/guard elevated CXXFLAGS=/arch:AVX2."""
    _require_windows_pe_audit_deps()
    cmake = shutil.which("cmake")
    if cmake is None:
        if os.environ.get("CI") or os.environ.get("OPENLBM_REQUIRE_ISA_AUDIT") == "1":
            pytest.fail("cmake is required for Windows elevated-CXXFLAGS PE ISA audit")
        pytest.skip("cmake not available")

    build_dir = tmp_path / "elevated-avx2-build"
    env = os.environ.copy()
    env["CXXFLAGS"] = "/arch:AVX2"
    cfg_cmd = [
        cmake,
        "-S",
        str(_REPO_ROOT),
        "-B",
        str(build_dir),
        "-DSKBUILD=OFF",
        "-DBUILD_TESTING=OFF",
        "-DOPENLBM_BUILD_STATIC=OFF",
        "-DOPENLBM_NATIVE_ARCH=OFF",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if env.get("CMAKE_CXX_COMPILER_LAUNCHER"):
        cfg_cmd.append("-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded")
    subprocess.run(cfg_cmd, env=env, check=True)
    subprocess.run(
        [
            cmake,
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--target",
            "openlbm",
            "--parallel",
        ],
        env=env,
        check=True,
    )
    candidates = [build_dir / "Release" / "openlbm.dll", build_dir / "openlbm.dll"]
    built_dll = next((p for p in candidates if p.is_file()), None)
    assert built_dll is not None, f"Missing built openlbm.dll in {candidates}"

    # Verify all AVX2 COFF object files emit executable bytes strictly in .lbmavx2
    # (zero executable bytes leaked into .text/.text$*).
    avx2_objs = sorted(build_dir.rglob("*_avx2.cpp.obj"))
    if not avx2_objs:
        avx2_objs = sorted(build_dir.rglob("*_avx2.obj"))
    expected = {
        "spectral_kernels_avx2",
        "spectral_panels_avx2",
        "spectral_packed_avx2",
        "zonal_preconditioner_kernels_avx2",
        "operator_kernels_avx2",
        "ordered_kernels_avx2",
        "solver_kernels_avx2",
    }
    assert sorted(obj.stem.removesuffix(".cpp") for obj in avx2_objs) == sorted(expected)
    misplaced = {}
    for obj_path in avx2_objs:
        sec_sizes = _coff_exec_section_sizes(obj_path)
        avx2_bytes = sum(
            sz
            for name, sz in sec_sizes.items()
            if name == ".lbmavx2" or name.startswith(".lbmavx2$")
        )
        non_avx2_bytes = {
            name: sz
            for name, sz in sec_sizes.items()
            if sz > 0 and not (name == ".lbmavx2" or name.startswith(".lbmavx2$"))
        }
        assert avx2_bytes > 0, f"Expected .lbmavx2 code in {obj_path}, got {sec_sizes}"
        if non_avx2_bytes:
            misplaced[obj_path.name] = non_avx2_bytes
    assert not misplaced, f"AVX2 objects emitted executable bytes outside .lbmavx2: {misplaced}"

    # Standalone -DSKBUILD=OFF builds use dynamic CRT (/MD), where MSVC still
    # statically links msvcrt/msvcprt vectorized_algorithms into .text while
    # isolating all OpenLBM baseline code in .lbmbase and AVX2 code in .lbmavx2.
    audit_mod = _load_windows_pe_audit_module()
    summary = audit_mod.audit_pe_x86_64_isa_isolation(
        built_dll.read_bytes(), require_exact_c_exports=False
    )
    assert summary["base_section"] == ".lbmbase"
    assert summary["avx2_section"] == ".lbmavx2"
    assert summary["crt_text_mode"] == "dynamic-crt-isolated"
    assert ".text" not in summary["audited_sections"]
    assert ".lbmbase" in summary["audited_sections"]
    assert ".lbmavx2" in summary["audited_sections"]
    assert summary["unverified_sections"] == [".text"]
    assert summary["audit_scope"] == "project-sections-only"
    assert summary["coverage_status"] == "partial-project-sections-only"
    assert summary["exec_bytes_audited"] > 0
    assert summary["exec_bytes_unverified"] == summary["exec_section_bytes"][".text"] > 0
    assert summary["exec_bytes_total"] == (
        summary["exec_bytes_audited"] + summary["exec_bytes_unverified"]
    )
    assert summary["exec_bytes_decoded"] == summary["exec_bytes_audited"]
    assert summary["exec_bytes_decoded"] < summary["exec_bytes_total"]
    assert summary["exec_bytes_skipped"] == 0
    assert summary["exec_bytes_uncovered"] == 0
    assert summary["base_instructions"] > 0
    assert summary["non_avx2_leaks"] == 0
    assert summary["avx2_ymm_instructions"] > 0
    assert summary["avx2_fma_instructions"] > 0


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"),
    reason="Linux x86-64 GNU CMake compile_commands scoping check",
)
def test_cmake_native_arch_unroll_jam_scoped_to_gnu_x86_64(tmp_path: Path):
    """OPENLBM_NATIVE_ARCH -fno-loop-unroll-and-jam must apply only to GNU x86-64, not ARM64."""
    cmake = shutil.which("cmake")
    gxx = shutil.which("g++")
    if cmake is None or gxx is None:
        pytest.skip("cmake or g++ not available")

    def _configure_and_read(build_name: str, extra_args: list[str]) -> list[dict]:
        build_dir = tmp_path / build_name
        subprocess.run(
            [
                cmake,
                "-S",
                str(_REPO_ROOT),
                "-B",
                str(build_dir),
                "-DSKBUILD=OFF",
                "-DBUILD_TESTING=OFF",
                "-DOPENLBM_BUILD_STATIC=OFF",
                "-DOPENLBM_NATIVE_ARCH=ON",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                f"-DCMAKE_CXX_COMPILER={gxx}",
                *extra_args,
            ],
            check=True,
        )
        compile_commands_path = build_dir / "compile_commands.json"
        assert compile_commands_path.is_file(), f"Missing {compile_commands_path}"
        entries = json.loads(compile_commands_path.read_text(encoding="utf-8"))
        assert entries, "compile_commands.json is empty"
        return entries

    # Native GNU x86-64: flag applies exclusively to solver_kernels.cpp.
    x86_entries = _configure_and_read("native-gnu-x86_64", [])
    x86_flagged = [
        Path(e["file"]).name
        for e in x86_entries
        if "-fno-loop-unroll-and-jam" in shlex.split(e["command"])
    ]
    assert x86_flagged == ["solver_kernels.cpp"], (
        f"Expected -fno-loop-unroll-and-jam only on solver_kernels.cpp for native GNU x86-64, "
        f"got {x86_flagged}"
    )

    # Simulated ARM64 native GNU: flag must not be added to solver_kernels.cpp or any other TU.
    arm64_entries = _configure_and_read(
        "native-gnu-arm64",
        ["-D_openlbm_target_is_x86_64=0", "-D_openlbm_target_is_arm64=1"],
    )
    arm64_flagged = [
        Path(e["file"]).name
        for e in arm64_entries
        if "-fno-loop-unroll-and-jam" in shlex.split(e["command"])
    ]
    assert arm64_flagged == [], (
        f"Unexpected -fno-loop-unroll-and-jam on ARM64 native build: {arm64_flagged}"
    )
    arm64_solver = [
        shlex.split(e["command"])
        for e in arm64_entries
        if Path(e["file"]).name == "solver_kernels.cpp"
    ]
    assert len(arm64_solver) == 1
    assert "-mcpu=native" in arm64_solver[0]


_ZONAL_CUTOFF_WORKER = r"""
import json
import numpy as np
import openlbm

def make_model(num_threads: int = 4):
    model = openlbm.DryLBM(truncation=21, nlev=5, num_threads=num_threads)
    lat = np.deg2rad(model.lat)
    lon = np.deg2rad(model.lon)
    sigma = model.sigma
    nlev, nlat, nlon = len(sigma), len(lat), len(lon)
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
    forcing = np.zeros((nlev, nlat, nlon), dtype=np.float64)
    for k, s in enumerate(sigma):
        vert = np.sin(np.pi * s)
        for j, phi in enumerate(lat):
            lat_part = np.exp(-((phi / np.deg2rad(15.0)) ** 2))
            for i, lam in enumerate(lon):
                lon_part = np.exp(-(((lam - np.pi) / np.deg2rad(30.0)) ** 2))
                forcing[k, j, i] = 1e-5 * vert * lat_part * lon_part
    return model, forcing

model, forcing = make_model(num_threads=4)
# Exercise full cutoff (n_schur = T), low-budget cutoff change (finish_cutoff_change),
# and restore back to full cutoff on 4 threads.
model._check(model._core.set_precond_max_bytes(model._handle, 64 << 20))
r_full = model.solve_steady(
    forcing_T=forcing, solver="gmres", tol=1e-10, max_iter=200, restart=40,
)
model._check(model._core.set_precond_max_bytes(model._handle, 2 << 20))
r_low = model.solve_steady(
    forcing_T=forcing, solver="gmres", tol=1e-10, max_iter=200, restart=40,
)
model._check(model._core.set_precond_max_bytes(model._handle, 64 << 20))
r_restored = model.solve_steady(
    forcing_T=forcing, solver="gmres", tol=1e-10, max_iter=200, restart=40,
)
out = {
    "full_converged": bool(r_full["info"].converged),
    "low_converged": bool(r_low["info"].converged),
    "restored_converged": bool(r_restored["info"].converged),
    "full_T": r_full["T"].ravel().tolist(),
    "low_T": r_low["T"].ravel().tolist(),
    "restored_T": r_restored["T"].ravel().tolist(),
}
print(json.dumps(out))
"""


def test_zonal_build_parity_and_cutoff_transitions():
    """Multi-threaded ZonalPreconditioner builds and cutoff transitions must agree across ISAs."""

    def _run(simd: str, schur_cutoff: str | None = None) -> dict:
        env = os.environ.copy()
        env["OPENLBM_SIMD"] = simd
        if schur_cutoff is None:
            env.pop("OPENLBM_SCHUR_CUTOFF", None)
        else:
            env["OPENLBM_SCHUR_CUTOFF"] = schur_cutoff
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{_PYTHON_DIR}{os.pathsep}{existing}" if existing else _PYTHON_DIR
        proc = subprocess.run(
            [sys.executable, "-c", _ZONAL_CUTOFF_WORKER],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    # Exercise both default (n_schur = T) with cutoff transitions and n_schur = 0 (zero pool slots).
    for cutoff_env in (None, "0", "1", "21"):
        res_auto = _run("auto", cutoff_env)
        res_sse2 = _run("sse2", cutoff_env)
        for key in ("full_converged", "low_converged", "restored_converged"):
            assert res_auto[key], f"auto failed to converge for cutoff={cutoff_env} ({key})"
            assert res_sse2[key], f"sse2 failed to converge for cutoff={cutoff_env} ({key})"
        for key in ("full_T", "low_T", "restored_T"):
            a = np.asarray(res_auto[key], dtype=np.float64)
            b = np.asarray(res_sse2[key], dtype=np.float64)
            rel_l2 = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
            assert rel_l2 < 1e-9, (
                f"cutoff={cutoff_env} {key} auto vs sse2 rel_l2={rel_l2:.3e} >= 1e-9"
            )
        # Restoring back to full budget must match initial full-budget solve tightly.
        a_init = np.asarray(res_auto["full_T"], dtype=np.float64)
        a_rest = np.asarray(res_auto["restored_T"], dtype=np.float64)
        rel_rest = float(np.linalg.norm(a_init - a_rest) / max(np.linalg.norm(a_init), 1e-30))
        assert rel_rest < 1e-10, f"cutoff={cutoff_env} restored solve drifted: {rel_rest:.3e}"


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="Linux /proc/self/status VmHWM isolated peak-memory regression check",
)
def test_zonal_build_pooled_dense_scratch_bounds_peak_memory():
    """Paired isolated peak-memory regression: 4-thread build must share the 2-slot dense pool.

    Comparing VmHWM deltas strictly across solve_steady_spec() in isolated 1-, 2-, and 4-thread
    subprocesses cancels Python/NumPy/allocator startup and retained-table differences. With the
    2-slot tiered dense scratch pool:
      - 4t vs 2t adds only 2 non-dense per-worker BuildScratch buffers (~4 MiB) and 0 extra FP64
        dense buffers (unpooled would add 2 * ~11.9 MiB = ~24 MiB -> ~28 MiB total).
      - 4t vs 1t adds only 1 tiered dense slot (~11.4 MiB) + 3 non-dense BuildScratch (~6.5 MiB)
        = ~18 MiB (unpooled would add 3 * ~11.9 MiB = ~36 MiB -> ~42 MiB total).
      - Retained native handle memory_bytes delta stays unchanged across thread counts aside from
        small per-worker spectral scratch (< 1 MiB).
    """
    worker = r"""
import json
import sys
import numpy as np
import openlbm

num_threads = int(sys.argv[1])

def read_hwm_mib() -> float:
    with open("/proc/self/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split(":", 1)[1].strip().split()[0]) / 1024.0
    raise RuntimeError("VmHWM not found in /proc/self/status")

with openlbm.DryLBM(truncation=42, nlev=20, num_threads=num_threads) as model:
    lat = np.deg2rad(model.lat)
    sigma = model.sigma
    nlev, nlat, nlon = len(sigma), len(lat), len(model.lon)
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
    f = np.zeros(model.state_size, dtype=np.float64)
    f[2 * model.nlev * model.nmodes + 5] = 1e-6

    hwm_before = read_hwm_mib()
    mem_before = model.memory_bytes
    model.solve_steady_spec(f, solver="gmres", tol=1e-2, max_iter=1, restart=1)
    hwm_after = read_hwm_mib()
    mem_after = model.memory_bytes

print(
    json.dumps(
        {
            "hwm_delta_mib": hwm_after - hwm_before,
            "mem_delta_mib": (mem_after - mem_before) / (1024.0 * 1024.0),
        }
    )
)
"""

    def _measure(simd: str, num_threads: int) -> dict[str, float]:
        env = os.environ.copy()
        env["OPENLBM_SIMD"] = simd
        env.pop("OPENLBM_SCHUR_CUTOFF", None)
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{_PYTHON_DIR}{os.pathsep}{existing}" if existing else _PYTHON_DIR
        proc = subprocess.run(
            [sys.executable, "-c", worker, str(num_threads)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    for simd in ("auto", "sse2"):
        m1 = _measure(simd, 1)
        m2 = _measure(simd, 2)
        m4 = _measure(simd, 4)

        # Retained native memory must match across thread counts (only small worker scratch differs).
        assert abs(m4["mem_delta_mib"] - m1["mem_delta_mib"]) < 1.0, (
            f"simd={simd}: retained memory_bytes delta drifted between 1t and 4t: "
            f"1t={m1['mem_delta_mib']:.2f} MiB, 4t={m4['mem_delta_mib']:.2f} MiB"
        )
        assert abs(m4["mem_delta_mib"] - m2["mem_delta_mib"]) < 1.0, (
            f"simd={simd}: retained memory_bytes delta drifted between 2t and 4t: "
            f"2t={m2['mem_delta_mib']:.2f} MiB, 4t={m4['mem_delta_mib']:.2f} MiB"
        )

        # 4t vs 2t must NOT add per-thread FP64 dense buffers (~4.2 MiB actual vs ~28 MiB unpooled).
        delta_4_vs_2 = m4["hwm_delta_mib"] - m2["hwm_delta_mib"]
        assert delta_4_vs_2 < 14.0, (
            f"simd={simd}: 4t vs 2t isolated VmHWM delta={delta_4_vs_2:.2f} MiB >= 14.0 MiB "
            f"(2t={m2['hwm_delta_mib']:.2f}, 4t={m4['hwm_delta_mib']:.2f})"
        )

        # 4t vs 1t must stay bounded by 1 extra tiered dense slot + 3 worker scratches
        # (~18 MiB actual vs ~42 MiB unpooled).
        delta_4_vs_1 = m4["hwm_delta_mib"] - m1["hwm_delta_mib"]
        assert delta_4_vs_1 < 28.0, (
            f"simd={simd}: 4t vs 1t isolated VmHWM delta={delta_4_vs_1:.2f} MiB >= 28.0 MiB "
            f"(1t={m1['hwm_delta_mib']:.2f}, 4t={m4['hwm_delta_mib']:.2f})"
        )
