#!/usr/bin/env python3
"""Opt-in microbenchmark comparing legacy disjoint V vs BasisSlabStorage panel CGS2.

Allocates two 740 x 112,789 double basis arrays (~1.25 GiB) and measures per-call
orthogonalization latency at T42L20 state size (N=112,789) for j=59, 399, 739.

Run manually:
    python3 benchmarks/benchmark_cgs2_slab.py
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "cpp" / "include"

_CPP_BENCH = r"""
#include "openlbm/basis_slab.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline double dot_legacy(const double* OPENLBM_RESTRICT a, const double* OPENLBM_RESTRICT b, std::size_t n) noexcept {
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
    double* OPENLBM_RESTRICT h_col,
    double* OPENLBM_RESTRICT dh_tmp,
    std::size_t N
) noexcept {
    constexpr std::size_t BLK = 256;
    const std::size_t nblk = (N == 0) ? 0 : (N - 1) / BLK + 1;
    const std::ptrdiff_t nblk_signed = static_cast<std::ptrdiff_t>(nblk);
    double* OPENLBM_RESTRICT wp = w.data();
    const double w_norm0 = norm2_legacy(wp, N);

    #pragma omp parallel if (j >= 3)
    {
        #pragma omp for schedule(static)
        for (int i = 0; i <= j; ++i) {
            h_col[i] = dot_legacy(wp, V[static_cast<std::size_t>(i)].data(), N);
        }
        #pragma omp for schedule(static)
        for (std::ptrdiff_t blk = 0; blk < nblk_signed; ++blk) {
            const std::size_t b = static_cast<std::size_t>(blk) * BLK;
            const std::size_t len = std::min(BLK, N - b);
            double* OPENLBM_RESTRICT wb = wp + b;
            for (int i = 0; i <= j; ++i) {
                const double hi = h_col[i];
                const double* OPENLBM_RESTRICT vi = V[static_cast<std::size_t>(i)].data() + b;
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
            for (std::ptrdiff_t blk = 0; blk < nblk_signed; ++blk) {
                const std::size_t b = static_cast<std::size_t>(blk) * BLK;
                const std::size_t len = std::min(BLK, N - b);
                double* OPENLBM_RESTRICT wb = wp + b;
                for (int i = 0; i <= j; ++i) {
                    const double dhi = dh_tmp[i];
                    const double* OPENLBM_RESTRICT vi = V[static_cast<std::size_t>(i)].data() + b;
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

    const std::size_t N = 112789;
    const int max_j = 739;
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    std::vector<std::vector<double>> V_old(max_j + 1, std::vector<double>(N));
    BasisSlabStorage V_new(N, static_cast<std::size_t>(max_j + 1));
    for (int i = 0; i <= max_j; ++i) {
        double* vn = V_new.ensure(static_cast<std::size_t>(i));
        for (std::size_t t = 0; t < N; ++t) {
            const double val = dist(rng) * 1e-3;
            V_old[static_cast<std::size_t>(i)][t] = val;
            vn[t] = val;
        }
    }
    std::vector<double> w_init(N);
    for (std::size_t t = 0; t < N; ++t) w_init[t] = dist(rng);

    std::vector<double> h_col(max_j + 2), dh_tmp(max_j + 2);
    std::vector<double> tile_sq((N + CGS2_TILE_BLK - 1) / CGS2_TILE_BLK);

    std::printf("{\n  \"N\": %zu,\n  \"bench\": [\n", N);
    const int js[3] = {59, 399, 739};
    for (int idx = 0; idx < 3; ++idx) {
        const int j = js[idx];
        const int reps = (j < 100) ? 10 : 3;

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


def main() -> None:
    arch_flag = "-mcpu=native" if platform.machine() == "aarch64" else "-march=native"
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "bench_cgs2_slab.cpp"
        exe = Path(tmpdir) / "bench_cgs2_slab"
        src.write_text(_CPP_BENCH, encoding="utf-8")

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
        subprocess.run(compile_cmd, check=True)

        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "4")
        run = subprocess.run([str(exe)], env=env, check=True, capture_output=True, text=True)
        data = json.loads(run.stdout)
        print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
