#ifndef OPENLBM_KERNEL_IMPL_NS
#error "OPENLBM_KERNEL_IMPL_NS must be defined before including solver_kernels_impl.hpp"
#endif

#include "kernels/solver_kernels.hpp"

#include <cmath>
#include <cstddef>
#if !defined(__GNUC__) && !defined(__clang__)
#include <memory>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm::kernels::OPENLBM_KERNEL_IMPL_NS {

namespace {

template <std::size_t Align, typename T>
inline T* assume_aligned_ptr(T* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<T*>(__builtin_assume_aligned(p, Align));
#else
    return std::assume_aligned<Align>(p);
#endif
}

template <bool Subtract>
inline void update_basis_tile_4way(
    const double* const* V_cols,
    const double* OPENLBM_RESTRICT coeffs,
    int count,
    double* OPENLBM_RESTRICT wb,
    std::size_t b,
    std::size_t len
) noexcept {
    wb = assume_aligned_ptr<kSolverCacheLineBytes>(wb);
    const int n4 = count / 4;
    for (int g = 0; g < n4; ++g) {
        const int i0 = g * 4;
        const double c0 = coeffs[i0 + 0];
        const double c1 = coeffs[i0 + 1];
        const double c2 = coeffs[i0 + 2];
        const double c3 = coeffs[i0 + 3];
        const double* OPENLBM_RESTRICT v0 = assume_aligned_ptr<kSolverCacheLineBytes>(V_cols[i0 + 0] + b);
        const double* OPENLBM_RESTRICT v1 = assume_aligned_ptr<kSolverCacheLineBytes>(V_cols[i0 + 1] + b);
        const double* OPENLBM_RESTRICT v2 = assume_aligned_ptr<kSolverCacheLineBytes>(V_cols[i0 + 2] + b);
        const double* OPENLBM_RESTRICT v3 = assume_aligned_ptr<kSolverCacheLineBytes>(V_cols[i0 + 3] + b);
        for (std::size_t t = 0; t < len; ++t) {
            if constexpr (Subtract) {
                wb[t] = wb[t] - c0 * v0[t] - c1 * v1[t] - c2 * v2[t] - c3 * v3[t];
            } else {
                wb[t] = wb[t] + c0 * v0[t] + c1 * v1[t] + c2 * v2[t] + c3 * v3[t];
            }
        }
    }
    for (int i = n4 * 4; i < count; ++i) {
        const double ci = coeffs[i];
        const double* OPENLBM_RESTRICT vi = assume_aligned_ptr<kSolverCacheLineBytes>(V_cols[i] + b);
        for (std::size_t t = 0; t < len; ++t) {
            if constexpr (Subtract) {
                wb[t] -= ci * vi[t];
            } else {
                wb[t] += ci * vi[t];
            }
        }
    }
}

inline double dot1_simd(const double* OPENLBM_RESTRICT a, const double* OPENLBM_RESTRICT b, std::size_t n) noexcept {
    a = assume_aligned_ptr<kSolverCacheLineBytes>(a);
    b = assume_aligned_ptr<kSolverCacheLineBytes>(b);
    double s = 0.0;
    #if defined(_OPENMP) && !defined(_MSC_VER)
    #pragma omp simd reduction(+:s)
    #endif
    for (std::size_t t = 0; t < n; ++t) {
        s += a[t] * b[t];
    }
    return s;
}

inline void dot4_simd(
    const double* OPENLBM_RESTRICT w,
    const double* OPENLBM_RESTRICT v0,
    const double* OPENLBM_RESTRICT v1,
    const double* OPENLBM_RESTRICT v2,
    const double* OPENLBM_RESTRICT v3,
    std::size_t n,
    double& out0,
    double& out1,
    double& out2,
    double& out3
) noexcept {
    w  = assume_aligned_ptr<kSolverCacheLineBytes>(w);
    v0 = assume_aligned_ptr<kSolverCacheLineBytes>(v0);
    v1 = assume_aligned_ptr<kSolverCacheLineBytes>(v1);
    v2 = assume_aligned_ptr<kSolverCacheLineBytes>(v2);
    v3 = assume_aligned_ptr<kSolverCacheLineBytes>(v3);
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    #if defined(_OPENMP) && !defined(_MSC_VER)
    #pragma omp simd reduction(+:s0, s1, s2, s3)
    #endif
    for (std::size_t t = 0; t < n; ++t) {
        const double wt = w[t];
        s0 += v0[t] * wt;
        s1 += v1[t] * wt;
        s2 += v2[t] * wt;
        s3 += v3[t] * wt;
    }
    out0 = s0;
    out1 = s1;
    out2 = s2;
    out3 = s3;
}

}  // namespace

// Bit-deterministic fused OpenMP-parallel 4-way blocked CGS2 with DGKS selective
// reorthogonalization and fused vnext normalization.
// Uses fixed-tile deterministic reductions and 4-way register-blocked dot/axpy kernels
// over 64-byte aligned contiguous slabs, guaranteeing 1-vs-N thread bit-determinism.
double cgs2_orthogonalize_and_normalize(
    const double* const* V_cols,
    int j,
    double* OPENLBM_RESTRICT wp,
    double* OPENLBM_RESTRICT vnext,
    double* OPENLBM_RESTRICT h_col,
    double* OPENLBM_RESTRICT dh_tmp,
    double* OPENLBM_RESTRICT tile_sq0,
    double* OPENLBM_RESTRICT tile_sq,
    std::size_t N,
    [[maybe_unused]] int nthreads
) noexcept {
    const std::ptrdiff_t nblk = static_cast<std::ptrdiff_t>((N == 0) ? 0 : (1 + (N - 1) / kSolverBasisTileSize));
    const int ncols = j + 1;
    const int n4 = ncols / 4;

    double w_norm0 = 0.0;
    double w_norm1 = 0.0;
    bool need_reorth = false;

    #pragma omp parallel num_threads(nthreads) if (nthreads > 1 && (j >= 3 || N >= 4096))
    {
        // Step 1: Compute initial tile norms ||w||_2^2 (read-only on wp)
        #pragma omp for schedule(static) nowait
        for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
            const std::size_t blk_u = static_cast<std::size_t>(blk);
            const std::size_t b = blk_u * kSolverBasisTileSize;
            const std::size_t len = (kSolverBasisTileSize < (N - b)) ? kSolverBasisTileSize : (N - b);
            const double* OPENLBM_RESTRICT wb = wp + b;
            tile_sq0[blk_u] = dot1_simd(wb, wb, len);
        }

        // Step 2: Pass 1 dot products h_col[i] = V[i]^T w (read-only on wp)
        if (ncols >= 16) {
            #pragma omp for schedule(static) nowait
            for (int g = 0; g < n4; ++g) {
                const int i0 = g * 4;
                double s0, s1, s2, s3;
                dot4_simd(wp, V_cols[i0 + 0], V_cols[i0 + 1], V_cols[i0 + 2], V_cols[i0 + 3], N, s0, s1, s2, s3);
                h_col[i0 + 0] = s0;
                h_col[i0 + 1] = s1;
                h_col[i0 + 2] = s2;
                h_col[i0 + 3] = s3;
            }
            #pragma omp single
            {
                for (int i = n4 * 4; i < ncols; ++i) {
                    h_col[i] = dot1_simd(wp, V_cols[i], N);
                }
            }
        } else {
            #pragma omp for schedule(static)
            for (int i = 0; i < ncols; ++i) {
                h_col[i] = dot1_simd(wp, V_cols[i], N);
            }
        }

        // Step 3: Deterministic reduction for w_norm0 (overlaps with Step 4, synced at Step 4 barrier)
        #pragma omp single nowait
        {
            double s = 0.0;
            for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
                s += tile_sq0[static_cast<std::size_t>(blk)];
            }
            w_norm0 = std::sqrt(s);
        }

        // Step 4: Pass 1 cache-tiled 4-way update w -= sum h_col[i]*V[i] + fused tile norm^2
        #pragma omp for schedule(static)
        for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
            const std::size_t blk_u = static_cast<std::size_t>(blk);
            const std::size_t b = blk_u * kSolverBasisTileSize;
            const std::size_t len = (kSolverBasisTileSize < (N - b)) ? kSolverBasisTileSize : (N - b);
            double* OPENLBM_RESTRICT wb = wp + b;
            update_basis_tile_4way<true>(V_cols, h_col, ncols, wb, b, len);
            tile_sq[blk_u] = dot1_simd(wb, wb, len);
        }

        // Step 5: Deterministic DGKS norm check
        #pragma omp single
        {
            double s = 0.0;
            for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
                s += tile_sq[static_cast<std::size_t>(blk)];
            }
            w_norm1 = std::sqrt(s);
            need_reorth = (w_norm1 < 0.7 * w_norm0);
        }

        // Step 6: Optional Pass 2 reorthogonalization
        if (need_reorth) {
            if (ncols >= 16) {
                #pragma omp for schedule(static) nowait
                for (int g = 0; g < n4; ++g) {
                    const int i0 = g * 4;
                    double s0, s1, s2, s3;
                    dot4_simd(wp, V_cols[i0 + 0], V_cols[i0 + 1], V_cols[i0 + 2], V_cols[i0 + 3], N, s0, s1, s2, s3);
                    dh_tmp[i0 + 0] = s0;
                    dh_tmp[i0 + 1] = s1;
                    dh_tmp[i0 + 2] = s2;
                    dh_tmp[i0 + 3] = s3;
                    h_col[i0 + 0] += s0;
                    h_col[i0 + 1] += s1;
                    h_col[i0 + 2] += s2;
                    h_col[i0 + 3] += s3;
                }
                #pragma omp single
                {
                    for (int i = n4 * 4; i < ncols; ++i) {
                        const double dh = dot1_simd(wp, V_cols[i], N);
                        dh_tmp[i] = dh;
                        h_col[i] += dh;
                    }
                }
            } else {
                #pragma omp for schedule(static)
                for (int i = 0; i < ncols; ++i) {
                    const double dh = dot1_simd(wp, V_cols[i], N);
                    dh_tmp[i] = dh;
                    h_col[i] += dh;
                }
            }

            #pragma omp for schedule(static)
            for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
                const std::size_t blk_u = static_cast<std::size_t>(blk);
                const std::size_t b = blk_u * kSolverBasisTileSize;
                const std::size_t len = (kSolverBasisTileSize < (N - b)) ? kSolverBasisTileSize : (N - b);
                double* OPENLBM_RESTRICT wb = wp + b;
                update_basis_tile_4way<true>(V_cols, dh_tmp, ncols, wb, b, len);
                tile_sq[blk_u] = dot1_simd(wb, wb, len);
            }

            #pragma omp single
            {
                double s = 0.0;
                for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
                    s += tile_sq[static_cast<std::size_t>(blk)];
                }
                w_norm1 = std::sqrt(s);
            }
        }

        // Step 7: Fused vnext normalization (or zero-fill on lucky breakdown)
        if (vnext) {
            if (w_norm1 > 1e-300) {
                const double inv_h = 1.0 / w_norm1;
                #pragma omp for schedule(static)
                for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b = static_cast<std::size_t>(blk) * kSolverBasisTileSize;
                    const std::size_t len = (kSolverBasisTileSize < (N - b)) ? kSolverBasisTileSize : (N - b);
                    double* OPENLBM_RESTRICT vn = assume_aligned_ptr<kSolverCacheLineBytes>(vnext + b);
                    const double* OPENLBM_RESTRICT wb = assume_aligned_ptr<kSolverCacheLineBytes>(wp + b);
                    for (std::size_t t = 0; t < len; ++t) {
                        vn[t] = wb[t] * inv_h;
                    }
                }
            } else {
                #pragma omp for schedule(static)
                for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b = static_cast<std::size_t>(blk) * kSolverBasisTileSize;
                    const std::size_t len = (kSolverBasisTileSize < (N - b)) ? kSolverBasisTileSize : (N - b);
                    double* OPENLBM_RESTRICT vn = assume_aligned_ptr<kSolverCacheLineBytes>(vnext + b);
                    for (std::size_t t = 0; t < len; ++t) {
                        vn[t] = 0.0;
                    }
                }
            }
        }
    }
    return w_norm1;
}

void accumulate_basis_linear_comb(
    const double* const* V_cols,
    const double* OPENLBM_RESTRICT coeffs,
    int count,
    double* OPENLBM_RESTRICT w,
    std::size_t N,
    [[maybe_unused]] int nthreads
) noexcept {
    const std::ptrdiff_t nblk_omp = static_cast<std::ptrdiff_t>((N == 0) ? 0 : (1 + (N - 1) / kSolverBasisTileSize));
    #pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && (count >= 4 || N >= 4096))
    for (std::ptrdiff_t blk = 0; blk < nblk_omp; ++blk) {
        const std::size_t b = static_cast<std::size_t>(blk) * kSolverBasisTileSize;
        const std::size_t len = (kSolverBasisTileSize < (N - b)) ? kSolverBasisTileSize : (N - b);
        double* OPENLBM_RESTRICT wb = assume_aligned_ptr<kSolverCacheLineBytes>(w + b);
        for (std::size_t t = 0; t < len; ++t) {
            wb[t] = 0.0;
        }
        update_basis_tile_4way<false>(V_cols, coeffs, count, wb, b, len);
    }
}

}  // namespace openlbm::kernels::OPENLBM_KERNEL_IMPL_NS
