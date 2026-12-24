"""Regression and microbenchmark tests for BasisSlabStorage and cache-blocked panel CGS2."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "cpp" / "include"

_CPP_DRIVER = r"""
#include "openlbm/basis_slab.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline double dot_legacy(const double* __restrict__ a, const double* __restrict__ b, std::size_t n) noexcept {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline double norm2_legacy(const double* a, std::size_t n) noexcept {
    return std::sqrt(dot_legacy(a, a, n));
}

double cgs2_legacy(
    const std::vector<std::vector<double>>& V,
    int j,
    std::vector<double>& w,
    double* __restrict__ h_col,
    double* __restrict__ dh_tmp,
    std::size_t N
) noexcept {
    constexpr std::size_t BLK = 256;
    const std::size_t nblk = (N + BLK - 1) / BLK;
    double* __restrict__ wp = w.data();
    const double w_norm0 = norm2_legacy(wp, N);

    #pragma omp parallel if (j >= 3)
    {
        #pragma omp for schedule(static)
        for (int i = 0; i <= j; ++i) {
            h_col[i] = dot_legacy(wp, V[static_cast<std::size_t>(i)].data(), N);
        }
        #pragma omp for schedule(static)
        for (std::size_t blk = 0; blk < nblk; ++blk) {
            const std::size_t b = blk * BLK;
            const std::size_t len = std::min(BLK, N - b);
            double* __restrict__ wb = wp + b;
            for (int i = 0; i <= j; ++i) {
                const double hi = h_col[i];
                const double* __restrict__ vi = V[static_cast<std::size_t>(i)].data() + b;
                for (std::size_t t = 0; t < len; ++t) {
                    wb[t] -= hi * vi[t];
                }
            }
        }
    }

    double w_norm1 = norm2_legacy(wp, N);
    if (w_norm1 < 0.7 * w_norm0) {
        #pragma omp parallel if (j >= 3)
        {
            #pragma omp for schedule(static)
            for (int i = 0; i <= j; ++i) {
                const double dh = dot_legacy(wp, V[static_cast<std::size_t>(i)].data(), N);
                dh_tmp[i] = dh;
                h_col[i] += dh;
            }
            #pragma omp for schedule(static)
            for (std::size_t blk = 0; blk < nblk; ++blk) {
                const std::size_t b = blk * BLK;
                const std::size_t len = std::min(BLK, N - b);
                double* __restrict__ wb = wp + b;
                for (int i = 0; i <= j; ++i) {
                    const double dhi = dh_tmp[i];
                    const double* __restrict__ vi = V[static_cast<std::size_t>(i)].data() + b;
                    for (std::size_t t = 0; t < len; ++t) {
                        wb[t] -= dhi * vi[t];
                    }
                }
            }
        }
        w_norm1 = norm2_legacy(wp, N);
    }
    return w_norm1;
}

}  // namespace

int main() {
    using openlbm::BasisSlabStorage;
    using openlbm::CGS2_TILE_BLK;

    // 1. Lazy allocation, 64-byte alignment, and within-slab contiguity
    bool alignment_ok = true;
    bool contiguity_ok = true;
    bool lazy_ok = true;
    {
        const std::size_t N_small = 1029;  // intentionally not a multiple of 8
        BasisSlabStorage V(N_small);
        lazy_ok &= (V.num_slabs() == 0);
        double* v0 = V.ensure(0);
        lazy_ok &= (V.num_slabs() == 1);
        double* v31 = V.ensure(31);
        lazy_ok &= (V.num_slabs() == 1);
        double* v32 = V.ensure(32);
        lazy_ok &= (V.num_slabs() == 2);

        for (std::size_t i = 0; i <= 32; ++i) {
            double* vi = V.ensure(i);
            alignment_ok &= (reinterpret_cast<std::uintptr_t>(vi) % 64 == 0);
        }
        contiguity_ok &= (static_cast<std::size_t>(v31 - v0) == 31 * V.stride());
        (void)v32;
    }

    // 2. Orthogonality accuracy (including forced DGKS 2nd pass) and 1-vs-4 thread bit-determinism
    double max_orth_err = 0.0;
    double max_norm_err = 0.0;
    double max_det_w_diff = 0.0;
    double max_det_h_diff = 0.0;
    double det_norm_diff = 0.0;
    double max_acc_err = 0.0;
    double max_acc_det_diff = 0.0;
    {
        const std::size_t N_acc = 4099;
        const int m = 45;
        std::mt19937_64 rng(12345);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);

        BasisSlabStorage V(N_acc);
        std::vector<double> tile_sq((N_acc + CGS2_TILE_BLK - 1) / CGS2_TILE_BLK, 0.0);
        std::vector<double> h_col(m + 2, 0.0), dh_tmp(m + 2, 0.0);

        // Build orthonormal basis via cgs2_orthogonalize
        for (int j = 0; j < m; ++j) {
            std::vector<double> w(N_acc);
            for (std::size_t t = 0; t < N_acc; ++t) w[t] = dist(rng);
            if (j > 0) {
                // Inject strong component along V[0..j-1] to trigger DGKS reorthogonalization
                for (int k = 0; k < j; ++k) {
                    const double* vk = V[k];
                    const double c = (k == 0) ? 1e4 : 10.0;
                    for (std::size_t t = 0; t < N_acc; ++t) w[t] += c * vk[t];
                }
                double wn = openlbm::cgs2_orthogonalize(V, j - 1, w.data(), h_col.data(), dh_tmp.data(), tile_sq.data(), N_acc);
                double wn_ref = norm2_legacy(w.data(), N_acc);
                max_norm_err = std::max(max_norm_err, std::abs(wn - wn_ref) / std::max(wn_ref, 1e-30));
                for (int k = 0; k < j; ++k) {
                    double d = std::abs(dot_legacy(w.data(), V[k], N_acc)) / std::max(wn, 1e-30);
                    max_orth_err = std::max(max_orth_err, d);
                }
                double* vj = V.ensure(j);
                const double inv = 1.0 / wn;
                for (std::size_t t = 0; t < N_acc; ++t) vj[t] = w[t] * inv;
            } else {
                double wn = norm2_legacy(w.data(), N_acc);
                double* v0 = V.ensure(0);
                const double inv = 1.0 / wn;
                for (std::size_t t = 0; t < N_acc; ++t) v0[t] = w[t] * inv;
            }
        }

        // 1-thread vs 4-thread bit-determinism for CGS2 (with DGKS triggered)
        std::vector<double> w_src(N_acc);
        for (std::size_t t = 0; t < N_acc; ++t) {
            w_src[t] = dist(rng) + 1e3 * V[0][t] - 5e2 * V[m - 1][t];
        }
        std::vector<double> w1 = w_src, w4 = w_src;
        std::vector<double> h1(m + 1, 0.0), h4(m + 1, 0.0);

#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
        double n1 = openlbm::cgs2_orthogonalize(V, m - 1, w1.data(), h1.data(), dh_tmp.data(), tile_sq.data(), N_acc);
#ifdef _OPENMP
        omp_set_num_threads(4);
#endif
        double n4 = openlbm::cgs2_orthogonalize(V, m - 1, w4.data(), h4.data(), dh_tmp.data(), tile_sq.data(), N_acc);

        det_norm_diff = std::abs(n1 - n4);
        for (std::size_t t = 0; t < N_acc; ++t) max_det_w_diff = std::max(max_det_w_diff, std::abs(w1[t] - w4[t]));
        for (int i = 0; i < m; ++i) max_det_h_diff = std::max(max_det_h_diff, std::abs(h1[i] - h4[i]));

        // Arnoldi accumulation accuracy & bit-determinism
        std::vector<double> y(m);
        for (int i = 0; i < m; ++i) y[i] = dist(rng);
        std::vector<double> out1(N_acc), out4(N_acc), out_ref(N_acc, 0.0);
        for (int i = 0; i < m; ++i) {
            const double* vi = V[i];
            for (std::size_t t = 0; t < N_acc; ++t) out_ref[t] += y[i] * vi[t];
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
            max_acc_err = std::max(max_acc_err, std::abs(out4[t] - out_ref[t]));
            max_acc_det_diff = std::max(max_acc_det_diff, std::abs(out1[t] - out4[t]));
        }
    }

    // 3. Microbenchmark at T42L20 size N=112,789 for j=59, 399, 739 (4 threads)
#ifdef _OPENMP
    omp_set_num_threads(4);
#endif
    const std::size_t N = 112789;
    const int max_j = 739;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    std::vector<std::vector<double>> V_old(max_j + 1, std::vector<double>(N));
    BasisSlabStorage V_new(N);
    for (int i = 0; i <= max_j; ++i) {
        double* vn = V_new.ensure(i);
        for (std::size_t t = 0; t < N; ++t) {
            const double val = dist(rng) * 1e-3;
            V_old[i][t] = val;
            vn[t] = val;
        }
    }
    std::vector<double> w_init(N);
    for (std::size_t t = 0; t < N; ++t) w_init[t] = dist(rng);

    std::vector<double> h_col(max_j + 2), dh_tmp(max_j + 2);
    std::vector<double> tile_sq((N + CGS2_TILE_BLK - 1) / CGS2_TILE_BLK);

    std::printf("{\n");
    std::printf("  \"alignment_ok\": %s,\n", alignment_ok ? "true" : "false");
    std::printf("  \"contiguity_ok\": %s,\n", contiguity_ok ? "true" : "false");
    std::printf("  \"lazy_ok\": %s,\n", lazy_ok ? "true" : "false");
    std::printf("  \"max_orth_err\": %.6e,\n", max_orth_err);
    std::printf("  \"max_norm_err\": %.6e,\n", max_norm_err);
    std::printf("  \"max_det_w_diff\": %.6e,\n", max_det_w_diff);
    std::printf("  \"max_det_h_diff\": %.6e,\n", max_det_h_diff);
    std::printf("  \"det_norm_diff\": %.6e,\n", det_norm_diff);
    std::printf("  \"max_acc_err\": %.6e,\n", max_acc_err);
    std::printf("  \"max_acc_det_diff\": %.6e,\n", max_acc_det_diff);
    std::printf("  \"bench\": [\n");

    const int js[3] = {59, 399, 739};
    for (int idx = 0; idx < 3; ++idx) {
        const int j = js[idx];
        const int reps = (j < 100) ? 10 : 3;

        // Warmup
        {
            auto w = w_init;
            cgs2_legacy(V_old, j, w, h_col.data(), dh_tmp.data(), N);
            w = w_init;
            openlbm::cgs2_orthogonalize(V_new, j, w.data(), h_col.data(), dh_tmp.data(), tile_sq.data(), N);
        }

        double t_old_ms = 0.0;
        double t_new_ms = 0.0;
        for (int r = 0; r < reps; ++r) {
            auto w = w_init;
            auto t0 = std::chrono::steady_clock::now();
            cgs2_legacy(V_old, j, w, h_col.data(), dh_tmp.data(), N);
            auto t1 = std::chrono::steady_clock::now();
            t_old_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

            w = w_init;
            t0 = std::chrono::steady_clock::now();
            openlbm::cgs2_orthogonalize(V_new, j, w.data(), h_col.data(), dh_tmp.data(), tile_sq.data(), N);
            t1 = std::chrono::steady_clock::now();
            t_new_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        t_old_ms /= reps;
        t_new_ms /= reps;
        std::printf(
            "    {\"j\": %d, \"old_ms\": %.4f, \"new_ms\": %.4f, \"speedup\": %.4f}%s\n",
            j, t_old_ms, t_new_ms, t_old_ms / t_new_ms, (idx < 2 ? "," : "")
        );
    }
    std::printf("  ]\n}\n");
    return 0;
}
"""


def test_basis_slab_cgs2_correctness_determinism_and_speedup() -> None:
    """Verify BasisSlabStorage alignment, lazy alloc, CGS2 accuracy/determinism, and speedup."""
    arch_flag = "-mcpu=native" if platform.machine() == "aarch64" else "-march=native"
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "test_cgs2_slab.cpp"
        exe = Path(tmpdir) / "test_cgs2_slab"
        src.write_text(_CPP_DRIVER, encoding="utf-8")

        compile_cmd = [
            os.environ.get("CXX", "g++"),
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

        # Verify contiguous slab panel CGS2 reduces per-call latency at j=59, 399, 739
        by_j = {row["j"]: row for row in data["bench"]}
        for j in (59, 399, 739):
            row = by_j[j]
            assert row["new_ms"] < row["old_ms"], (
                f"Expected slab panel CGS2 faster than legacy at j={j}: "
                f"new={row['new_ms']:.3f}ms vs old={row['old_ms']:.3f}ms"
            )
