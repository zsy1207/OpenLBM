"""Deterministic unit and bounded-memory regression tests for BasisSlabStorage and panel CGS2."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "cpp" / "include"

_CPP_DRIVER = r"""
#include "openlbm/basis_slab.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline double dot_ref(const double* OPENLBM_RESTRICT a, const double* OPENLBM_RESTRICT b, std::size_t n) noexcept {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline double norm2_ref(const double* a, std::size_t n) noexcept {
    return std::sqrt(dot_ref(a, a, n));
}

struct CheckStats {
    double max_orth_err = 0.0;
    double max_norm_err = 0.0;
    double max_det_w_diff = 0.0;
    double max_det_h_diff = 0.0;
    double det_norm_diff = 0.0;
    double max_acc_err = 0.0;
    double max_acc_det_diff = 0.0;
};

CheckStats run_orth_and_determinism_check(std::size_t N_acc, int m, std::size_t max_vecs_hint, std::uint64_t seed) {
    using openlbm::BasisSlabStorage;
    using openlbm::CGS2_TILE_BLK;

    CheckStats st;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    BasisSlabStorage V(N_acc, max_vecs_hint);
    std::vector<double> tile_sq((N_acc + CGS2_TILE_BLK - 1) / CGS2_TILE_BLK, 0.0);
    std::vector<double> h_col(static_cast<std::size_t>(m + 2), 0.0);
    std::vector<double> dh_tmp(static_cast<std::size_t>(m + 2), 0.0);

    for (int j = 0; j < m; ++j) {
        std::vector<double> w(N_acc);
        for (std::size_t t = 0; t < N_acc; ++t) w[t] = dist(rng);
        if (j > 0) {
            // Inject strong component along V[0..j-1] to trigger DGKS reorthogonalization
            for (int k = 0; k < j; ++k) {
                const double* vk = V[static_cast<std::size_t>(k)];
                const double c = (k == 0) ? 1e4 : 10.0;
                for (std::size_t t = 0; t < N_acc; ++t) w[t] += c * vk[t];
            }
            double wn = openlbm::cgs2_orthogonalize(V, j - 1, w.data(), h_col.data(), dh_tmp.data(), tile_sq.data(), N_acc);
            double wn_ref = norm2_ref(w.data(), N_acc);
            st.max_norm_err = std::max(st.max_norm_err, std::abs(wn - wn_ref) / std::max(wn_ref, 1e-30));
            for (int k = 0; k < j; ++k) {
                double d = std::abs(dot_ref(w.data(), V[static_cast<std::size_t>(k)], N_acc)) / std::max(wn, 1e-30);
                st.max_orth_err = std::max(st.max_orth_err, d);
            }
            double* vj = V.ensure(static_cast<std::size_t>(j));
            const double inv = 1.0 / wn;
            for (std::size_t t = 0; t < N_acc; ++t) vj[t] = w[t] * inv;
        } else {
            double wn = norm2_ref(w.data(), N_acc);
            double* v0 = V.ensure(0);
            const double inv = 1.0 / wn;
            for (std::size_t t = 0; t < N_acc; ++t) v0[t] = w[t] * inv;
        }
    }

    // 1-thread vs 4-thread bit-determinism for CGS2 (with DGKS triggered)
    std::vector<double> w_src(N_acc);
    for (std::size_t t = 0; t < N_acc; ++t) {
        w_src[t] = dist(rng) + 1e3 * V[0][t] - 5e2 * V[static_cast<std::size_t>(m - 1)][t];
    }
    std::vector<double> w1 = w_src, w4 = w_src;
    std::vector<double> h1(static_cast<std::size_t>(m + 1), 0.0);
    std::vector<double> h4(static_cast<std::size_t>(m + 1), 0.0);

#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    double n1 = openlbm::cgs2_orthogonalize(V, m - 1, w1.data(), h1.data(), dh_tmp.data(), tile_sq.data(), N_acc);
#ifdef _OPENMP
    omp_set_num_threads(4);
#endif
    double n4 = openlbm::cgs2_orthogonalize(V, m - 1, w4.data(), h4.data(), dh_tmp.data(), tile_sq.data(), N_acc);

    st.det_norm_diff = std::abs(n1 - n4);
    for (std::size_t t = 0; t < N_acc; ++t) st.max_det_w_diff = std::max(st.max_det_w_diff, std::abs(w1[t] - w4[t]));
    for (int i = 0; i < m; ++i) st.max_det_h_diff = std::max(st.max_det_h_diff, std::abs(h1[i] - h4[i]));

    // Arnoldi accumulation accuracy & bit-determinism
    std::vector<double> y(static_cast<std::size_t>(m));
    for (int i = 0; i < m; ++i) y[static_cast<std::size_t>(i)] = dist(rng);
    std::vector<double> out1(N_acc), out4(N_acc), out_ref(N_acc, 0.0);
    for (int i = 0; i < m; ++i) {
        const double* vi = V[static_cast<std::size_t>(i)];
        for (std::size_t t = 0; t < N_acc; ++t) out_ref[t] += y[static_cast<std::size_t>(i)] * vi[t];
    }
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    openlbm::accumulate_arnoldi_combination(V, y.data(), m, out1.data(), N_acc);
#ifdef _OPENMP
    omp_set_num_threads(4);
#endif
    openlbm::accumulate_arnoldi_combination(V, y.data(), m, out4.data(), N_acc);

    for (std::size_t t = 0; t < N_acc; ++t) {
        st.max_acc_err = std::max(st.max_acc_err, std::abs(out4[t] - out_ref[t]));
        st.max_acc_det_diff = std::max(st.max_acc_det_diff, std::abs(out1[t] - out4[t]));
    }
    return st;
}

}  // namespace

int main() {
    using openlbm::BasisSlabStorage;

    // 1. Lazy allocation, demand-capped slabs, 64-byte alignment, and within-slab contiguity
    bool alignment_ok = true;
    bool contiguity_ok = true;
    bool lazy_ok = true;
    bool demand_cap_ok = true;
    {
        const std::size_t N_small = 1029;  // intentionally not a multiple of 8
        BasisSlabStorage V(N_small);
        lazy_ok &= (V.num_slabs() == 0 && V.capacity() == 0);
        double* v0 = V.ensure(0);
        lazy_ok &= (V.num_slabs() == 1 && V.capacity() == 32);
        double* v31 = V.ensure(31);
        lazy_ok &= (V.num_slabs() == 1);
        double* v32 = V.ensure(32);
        lazy_ok &= (V.num_slabs() == 2 && V.capacity() == 64);

        for (std::size_t i = 0; i <= 32; ++i) {
            double* vi = V.ensure(i);
            alignment_ok &= (reinterpret_cast<std::uintptr_t>(vi) % 64 == 0);
        }
        contiguity_ok &= (static_cast<std::size_t>(v31 - v0) == 31 * V.stride());
        (void)v32;

        // Demand-capped storage (e.g. max_iter=restart=2 -> max_vecs=3)
        BasisSlabStorage V_cap(N_small, 3);
        demand_cap_ok &= (V_cap.num_slabs() == 0 && V_cap.capacity() == 0);
        double* c0 = V_cap.ensure(0);
        double* c2 = V_cap.ensure(2);
        demand_cap_ok &= (V_cap.num_slabs() == 1 && V_cap.slab_size(0) == 3 && V_cap.capacity() == 3);
        demand_cap_ok &= (static_cast<std::size_t>(c2 - c0) == 2 * V_cap.stride());
        // Growing past initial demand hint falls back to minimal 1-vector slabs
        double* c3 = V_cap.ensure(3);
        demand_cap_ok &= (V_cap.num_slabs() == 2 && V_cap.slab_size(1) == 1 && V_cap.capacity() == 4);
        alignment_ok &= (reinterpret_cast<std::uintptr_t>(c3) % 64 == 0);
    }

    // 1b. Checked arithmetic (std::length_error) and safe move semantics
    bool checked_arith_ok = true;
    bool move_semantics_ok = true;
    {
        auto throws_length_error = [](auto&& fn) -> bool {
            try {
                fn();
                return false;
            } catch (const std::length_error&) {
                return true;
            } catch (...) {
                return false;
            }
        };

        const std::size_t sz_max = std::numeric_limits<std::size_t>::max();
        checked_arith_ok &= (BasisSlabStorage::aligned_stride(0) == BasisSlabStorage::ALIGN_DOUBLES);
        checked_arith_ok &= (
            BasisSlabStorage::aligned_stride(BasisSlabStorage::MAX_STRIDE_DOUBLES)
            == BasisSlabStorage::MAX_STRIDE_DOUBLES
        );
        checked_arith_ok &= throws_length_error([&] { (void)BasisSlabStorage::aligned_stride(sz_max); });
        checked_arith_ok &= throws_length_error([&] { (void)BasisSlabStorage::aligned_stride(sz_max - 3); });
        checked_arith_ok &= throws_length_error([&] {
            (void)BasisSlabStorage::aligned_stride(BasisSlabStorage::MAX_STRIDE_DOUBLES + 1);
        });
        checked_arith_ok &= throws_length_error([&] {
            BasisSlabStorage bad_ctor(sz_max);
            (void)bad_ctor.stride();
        });
        checked_arith_ok &= throws_length_error([&] {
            BasisSlabStorage bad_ctor(BasisSlabStorage::MAX_STRIDE_DOUBLES + 1);
            (void)bad_ctor.stride();
        });

        BasisSlabStorage V_ovf(16);
        checked_arith_ok &= throws_length_error([&] { (void)V_ovf.ensure(sz_max); });
        checked_arith_ok &= throws_length_error([&] {
            const std::size_t vec_bytes = V_ovf.stride() * sizeof(double);
            const std::size_t too_many = BasisSlabStorage::MAX_ALLOC_BYTES / vec_bytes;
            (void)V_ovf.ensure(too_many);
        });
        checked_arith_ok &= (V_ovf.capacity() == 0 && V_ovf.num_slabs() == 0);

        // Slab-byte multiplication overflow check: 2 vectors of MAX_STRIDE_DOUBLES exceed MAX_ALLOC_BYTES
        BasisSlabStorage V_huge(BasisSlabStorage::MAX_STRIDE_DOUBLES);
        checked_arith_ok &= throws_length_error([&] { (void)V_huge.ensure(1); });
        checked_arith_ok &= (V_huge.capacity() == 0 && V_huge.num_slabs() == 0);

        // Move constructor resets moved-from capacity & slabs and allows safe reuse
        BasisSlabStorage V_src(32, 4);
        double* p0 = V_src.ensure(0);
        p0[0] = 42.5;
        BasisSlabStorage V_dst(std::move(V_src));
        move_semantics_ok &= (V_src.capacity() == 0 && V_src.num_slabs() == 0);
        move_semantics_ok &= (V_dst.capacity() == 4 && V_dst.num_slabs() == 1 && V_dst[0][0] == 42.5);
        double* p_reused = V_src.ensure(0);
        p_reused[0] = 7.25;
        move_semantics_ok &= (V_src.capacity() == 4 && V_src.num_slabs() == 1 && V_src[0][0] == 7.25);

        // Move assignment resets moved-from capacity & slabs
        BasisSlabStorage V_asgn(16, 2);
        V_asgn = std::move(V_dst);
        move_semantics_ok &= (V_dst.capacity() == 0 && V_dst.num_slabs() == 0);
        move_semantics_ok &= (V_asgn.capacity() == 4 && V_asgn.num_slabs() == 1 && V_asgn[0][0] == 42.5);
        double* p_reused2 = V_dst.ensure(0);
        p_reused2[0] = -3.5;
        move_semantics_ok &= (V_dst.capacity() == 4 && V_dst.num_slabs() == 1 && V_dst[0][0] == -3.5);

        // Negative j defensive contract on cgs2_orthogonalize
        std::vector<double> w_neg = {3.0, 4.0};
        double n_neg = openlbm::cgs2_orthogonalize(V_asgn, -1, w_neg.data(), nullptr, nullptr, nullptr, 2);
        checked_arith_ok &= (std::abs(n_neg - 5.0) < 1e-14 && w_neg[0] == 3.0 && w_neg[1] == 4.0);
    }

    // 2. Orthogonality accuracy (including forced DGKS 2nd pass) and 1-vs-4 thread bit-determinism
    //    Test both standard 32-vector slabs and small variable-sized slabs crossing panel boundaries.
    CheckStats s_std = run_orth_and_determinism_check(4099, 45, 45, 12345ULL);
    CheckStats s_var = run_orth_and_determinism_check(1539, 37, 5, 67890ULL);

    std::printf("{\n");
    std::printf("  \"alignment_ok\": %s,\n", alignment_ok ? "true" : "false");
    std::printf("  \"contiguity_ok\": %s,\n", contiguity_ok ? "true" : "false");
    std::printf("  \"lazy_ok\": %s,\n", lazy_ok ? "true" : "false");
    std::printf("  \"demand_cap_ok\": %s,\n", demand_cap_ok ? "true" : "false");
    std::printf("  \"checked_arith_ok\": %s,\n", checked_arith_ok ? "true" : "false");
    std::printf("  \"move_semantics_ok\": %s,\n", move_semantics_ok ? "true" : "false");
    std::printf("  \"max_orth_err\": %.6e,\n", std::max(s_std.max_orth_err, s_var.max_orth_err));
    std::printf("  \"max_norm_err\": %.6e,\n", std::max(s_std.max_norm_err, s_var.max_norm_err));
    std::printf("  \"max_det_w_diff\": %.6e,\n", std::max(s_std.max_det_w_diff, s_var.max_det_w_diff));
    std::printf("  \"max_det_h_diff\": %.6e,\n", std::max(s_std.max_det_h_diff, s_var.max_det_h_diff));
    std::printf("  \"det_norm_diff\": %.6e,\n", std::max(s_std.det_norm_diff, s_var.det_norm_diff));
    std::printf("  \"max_acc_err\": %.6e,\n", std::max(s_std.max_acc_err, s_var.max_acc_err));
    std::printf("  \"max_acc_det_diff\": %.6e\n", std::max(s_std.max_acc_det_diff, s_var.max_acc_det_diff));
    std::printf("}\n");
    return 0;
}
"""


def _build_cpp_driver_command(src: Path, exe: Path) -> list[str]:
    """Build a GNU- or MSVC-compatible C++20/OpenMP compile command for the test driver."""
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        cxx = env_cxx
    elif sys.platform == "win32":
        cxx = next((c for c in ("cl", "g++", "clang++") if shutil.which(c)), "cl")
    else:
        cxx = "g++"

    if shutil.which(cxx) is None:
        pytest.skip(f"C++ compiler '{cxx}' not available on PATH")

    cxx_name = Path(cxx).name.lower()
    if cxx_name in {"cl", "cl.exe"}:
        return [
            cxx,
            "/nologo",
            "/std:c++20",
            "/O2",
            "/EHsc",
            "/W4",
            "/openmp",
            f"/I{INCLUDE_DIR}",
            str(src),
            f"/Fe:{exe}",
        ]

    arch_flag = "-mcpu=native" if platform.machine().lower() in {"aarch64", "arm64"} else "-march=native"
    return [
        cxx,
        "-std=c++20",
        "-O3",
        arch_flag,
        "-fopenmp",
        "-Wall",
        "-Wextra",
        "-ffp-contract=fast",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-fcx-limited-range",
        f"-I{INCLUDE_DIR}",
        str(src),
        "-o",
        str(exe),
    ]


def test_basis_slab_cgs2_correctness_and_determinism() -> None:
    """Verify BasisSlabStorage alignment, demand capping, checked arithmetic, moves, CGS2 accuracy, and 1-vs-4 bit-determinism."""
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "test_cgs2_slab.cpp"
        exe_name = "test_cgs2_slab.exe" if sys.platform == "win32" else "test_cgs2_slab"
        exe = Path(tmpdir) / exe_name
        src.write_text(_CPP_DRIVER, encoding="utf-8")

        compile_cmd = _build_cpp_driver_command(src, exe)
        comp = subprocess.run(compile_cmd, capture_output=True, text=True)
        assert comp.returncode == 0, f"Compilation failed:\n{comp.stderr}"

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "4"
        run = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
        assert run.returncode == 0, f"C++ test driver failed:\n{run.stderr}"

        data = json.loads(run.stdout)
        assert data["alignment_ok"] is True, "Basis vectors must be 64-byte cache-line aligned"
        assert data["contiguity_ok"] is True, "Vectors within a slab must be contiguous at stride"
        assert data["lazy_ok"] is True, "Slabs must be allocated lazily on demand"
        assert data["demand_cap_ok"] is True, "Slabs must respect demand cap and minimal growth"
        assert data["checked_arith_ok"] is True, "Checked arithmetic must throw std::length_error on overflow"
        assert data["move_semantics_ok"] is True, "Moved-from BasisSlabStorage must reset capacity and allow reuse"

        assert data["max_orth_err"] < 1e-13, f"Orthogonality error too large: {data['max_orth_err']}"
        assert data["max_norm_err"] < 1e-13, f"Fused norm error too large: {data['max_norm_err']}"

        # Strict bit-for-bit determinism across 1 vs 4 OpenMP threads
        assert data["max_det_w_diff"] == 0.0, f"CGS2 w not bit-deterministic: {data['max_det_w_diff']}"
        assert data["max_det_h_diff"] == 0.0, f"CGS2 h not bit-deterministic: {data['max_det_h_diff']}"
        assert data["det_norm_diff"] == 0.0, f"CGS2 norm not bit-deterministic: {data['det_norm_diff']}"

        assert data["max_acc_err"] < 1e-13, f"Arnoldi accumulation error too large: {data['max_acc_err']}"
        assert data["max_acc_det_diff"] == 0.0, (
            f"Arnoldi accumulation not bit-deterministic: {data['max_acc_det_diff']}"
        )


@pytest.mark.parametrize("max_iter,restart", [(2, 2), (100, 30)])
def test_gmres_bounded_memory_rlimit_as(max_iter: int, restart: int) -> None:
    """Verify GMRES succeeds under tight RLIMIT_AS via demand-capped slabs and OOM fallback."""
    if not Path("/proc/self/status").exists():
        pytest.skip("RLIMIT_AS bounded-memory test requires Linux /proc/self/status")

    child_code = f"""
import json
import resource
import numpy as np
from openlbm import DryLBM, SolverType

def get_vm_bytes():
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmSize:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmSize not found")

with DryLBM(truncation=21, nlev=20) as model:
    model.set_basic_state_rest()
    dlon = ((model.lon - 120.0 + 180.0) % 360.0) - 180.0
    h = np.exp(-0.5 * (model.lat[:, None] / 10.0) ** 2 - 0.5 * (dlon[None, :] / 25.0) ** 2)
    v = np.sin(np.pi * np.clip(model.sigma, 0.0, 1.0))
    Q = (2.0 / 86400.0) * v[:, None, None] * h[None, :, :]
    f_spec = model.state_grid_to_spec(T=Q)

    N = model.state_size
    budget_bytes = 24 * N * 8
    vm_now = get_vm_bytes()
    _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (vm_now + budget_bytes, hard))

    x_spec, info = model.solve_steady_spec(
        f_spec, tol=1e-8, max_iter={max_iter}, restart={restart}, solver=SolverType.GMRES
    )
    res = model.apply_operator(x_spec) + f_spec
    true_rel = float(np.linalg.norm(res) / np.linalg.norm(f_spec))
    print(json.dumps({{
        "converged": bool(info.converged),
        "iterations": int(info.iterations),
        "true_rel_residual": true_rel,
    }}))
"""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", child_code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"Bounded-memory solve (max_iter={max_iter}, restart={restart}) failed:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    out = json.loads(proc.stdout.strip())
    assert out["converged"] is True
    assert out["iterations"] == 1
    assert out["true_rel_residual"] < 1e-12
