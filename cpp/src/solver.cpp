#include "openlbm/solver.hpp"
#include "harmonic_ritz.hpp"
#include "omp_bounds.hpp"
#include "openlbm/portability.hpp"
#include "slab_basis.hpp"
#include "solve_info_detail.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm {

namespace {

using detail::AlignedPtr;
using detail::alloc_aligned_doubles;
using detail::checked_add_size;
using detail::checked_mul_size;
using detail::compute_gcrodr_budget;
using detail::compute_gmres_budget;
using detail::compute_harmonic_ritz_recycle;
using detail::GcroDrBudget;
using detail::GmresBudget;
using detail::HarmonicRitzResult;
using detail::kBasisTileSize;
using detail::kCacheLineBytes;
using detail::SlabBasis;

inline double dot(const double* OPENLBM_RESTRICT a, const double* OPENLBM_RESTRICT b,
                  std::size_t n) noexcept {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

inline double norm2(const double* a, std::size_t n) noexcept {
    double max_abs = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = std::abs(a[i]);
        if (std::isnan(v)) return v;
        if (v > max_abs) max_abs = v;
    }
    if (max_abs == 0.0 || std::isinf(max_abs)) {
        return max_abs;
    }
    if (max_abs >= 1e-100 && max_abs <= 1e100) {
        return std::sqrt(dot(a, a, n));
    }
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double r = a[i] / max_abs;
        sum_sq += r * r;
    }
    return max_abs * std::sqrt(sum_sq);
}

inline void axpy(double alpha, const double* OPENLBM_RESTRICT x, double* OPENLBM_RESTRICT y,
                 std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

inline void update_basis_tile_4way(const SlabBasis& V, const double* OPENLBM_RESTRICT coeffs,
                                   int count, double* OPENLBM_RESTRICT wb, std::size_t b,
                                   std::size_t len) noexcept {
    wb = std::assume_aligned<kCacheLineBytes>(wb);
    const int n4 = count / 4;
    for (int g = 0; g < n4; ++g) {
        const int i0 = g * 4;
        const double c0 = coeffs[i0 + 0];
        const double c1 = coeffs[i0 + 1];
        const double c2 = coeffs[i0 + 2];
        const double c3 = coeffs[i0 + 3];
        const double* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(i0 + 0) + b);
        const double* OPENLBM_RESTRICT v1 = std::assume_aligned<kCacheLineBytes>(V.col(i0 + 1) + b);
        const double* OPENLBM_RESTRICT v2 = std::assume_aligned<kCacheLineBytes>(V.col(i0 + 2) + b);
        const double* OPENLBM_RESTRICT v3 = std::assume_aligned<kCacheLineBytes>(V.col(i0 + 3) + b);
        for (std::size_t t = 0; t < len; ++t) {
            wb[t] = wb[t] - c0 * v0[t] - c1 * v1[t] - c2 * v2[t] - c3 * v3[t];
        }
    }
    for (int i = n4 * 4; i < count; ++i) {
        const double ci = coeffs[i];
        const double* OPENLBM_RESTRICT vi = std::assume_aligned<kCacheLineBytes>(V.col(i) + b);
        for (std::size_t t = 0; t < len; ++t) {
            wb[t] -= ci * vi[t];
        }
    }
}

// out[q] = V[q]^T w and out_v[q] = V[q]^T v over one tile, four basis columns at a time.
inline void dot_basis_tile(const SlabBasis& V, int count, const double* OPENLBM_RESTRICT w,
                           const double* OPENLBM_RESTRICT v, std::size_t b, std::size_t len,
                           double* OPENLBM_RESTRICT out, double* OPENLBM_RESTRICT out_v) noexcept {
    w = std::assume_aligned<kCacheLineBytes>(w);
    v = std::assume_aligned<kCacheLineBytes>(v);
    int q = 0;
    for (; q + 4 <= count; q += 4) {
        const double* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
        const double* OPENLBM_RESTRICT v1 = std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
        const double* OPENLBM_RESTRICT v2 = std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
        const double* OPENLBM_RESTRICT v3 = std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        double r0 = 0.0, r1 = 0.0, r2 = 0.0, r3 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0, s1, s2, s3, r0, r1, r2, r3)
#endif
        for (std::size_t t = 0; t < len; ++t) {
            const double wt = w[t];
            const double vt = v[t];
            s0 += v0[t] * wt;
            s1 += v1[t] * wt;
            s2 += v2[t] * wt;
            s3 += v3[t] * wt;
            r0 += v0[t] * vt;
            r1 += v1[t] * vt;
            r2 += v2[t] * vt;
            r3 += v3[t] * vt;
        }
        out[q] = s0;
        out[q + 1] = s1;
        out[q + 2] = s2;
        out[q + 3] = s3;
        out_v[q] = r0;
        out_v[q + 1] = r1;
        out_v[q + 2] = r2;
        out_v[q + 3] = r3;
    }
    for (; q < count; ++q) {
        const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
        double s = 0.0, r = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s, r)
#endif
        for (std::size_t t = 0; t < len; ++t) {
            s += vq[t] * w[t];
            r += vq[t] * v[t];
        }
        out[q] = s;
        out_v[q] = r;
    }
}

// Single-precision column store on top of SlabBasis.
class FloatBasis {
public:
    FloatBasis(std::size_t n, int requested_slab_cols, int max_cols)
        : store_((n + 1) / 2, requested_slab_cols, max_cols) {}

    float* ensure_col(int j) {
        float* p = reinterpret_cast<float*>(store_.ensure_col(j));
        if (cols_.size() <= static_cast<std::size_t>(j))
            cols_.resize(static_cast<std::size_t>(j) + 1);
        cols_[static_cast<std::size_t>(j)] = p;
        return p;
    }

    const float* col(int j) const noexcept { return cols_[static_cast<std::size_t>(j)]; }

    float* col(int j) noexcept { return cols_[static_cast<std::size_t>(j)]; }

    // out[0..len) = sum_{i < count} c[i] * column_i[b .. b + len), accumulated in double
    void combine_tile(const double* c, int count, std::size_t b, std::size_t len,
                      double* OPENLBM_RESTRICT out) const noexcept {
        std::fill_n(out, len, 0.0);
        int i = 0;
        for (; i + 4 <= count; i += 4) {
            const float* OPENLBM_RESTRICT z0 = cols_[static_cast<std::size_t>(i)] + b;
            const float* OPENLBM_RESTRICT z1 = cols_[static_cast<std::size_t>(i) + 1] + b;
            const float* OPENLBM_RESTRICT z2 = cols_[static_cast<std::size_t>(i) + 2] + b;
            const float* OPENLBM_RESTRICT z3 = cols_[static_cast<std::size_t>(i) + 3] + b;
            const double c0 = c[i], c1 = c[i + 1], c2 = c[i + 2], c3 = c[i + 3];
            for (std::size_t t = 0; t < len; ++t) {
                out[t] += c0 * z0[t] + c1 * z1[t] + c2 * z2[t] + c3 * z3[t];
            }
        }
        for (; i < count; ++i) {
            const float* OPENLBM_RESTRICT zi = cols_[static_cast<std::size_t>(i)] + b;
            for (std::size_t t = 0; t < len; ++t)
                out[t] += c[i] * zi[t];
        }
    }

private:
    SlabBasis store_;
    std::vector<float*> cols_;
};

inline double norm2_sq_tile(const double* OPENLBM_RESTRICT a, std::size_t n) noexcept {
    a = std::assume_aligned<kCacheLineBytes>(a);
    double s = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s)
#endif
    for (std::size_t t = 0; t < n; ++t)
        s += a[t] * a[t];
    return s;
}

// Modified Gram-Schmidt in inverse compact WY form (Swirydowicz et al. 2021,
// doi:10.1002/nla.2343): the sequential MGS coefficients are h = (I + L)^{-1} V^T w with
// L the strictly lower triangle of V^T V. Row j of L is computed in the same sweep as V^T w,
// so one step reads the basis twice (one fused dot-product sweep and one update sweep), and
// GMRES keeps the backward stability of MGS (Paige, Rozloznik & Strakos 2006).
// All reductions add fixed row tiles in a fixed order: results do not depend on the number
// of threads.
class BasisOrthogonalizer {
public:
    explicit BasisOrthogonalizer(std::size_t n, int num_threads = 0, double reorth_tol = 1e-2)
        : n_(n), nblk_(static_cast<std::ptrdiff_t>((n + kBasisTileSize - 1) / kBasisTileSize)),
          num_threads_(num_threads), reorth_tol_(reorth_tol),
          tile_sq0_(static_cast<std::size_t>(nblk_)), tile_sq_(static_cast<std::size_t>(nblk_)) {}

    // Preallocate partial_, coef_, and gram_ once to their checked maximum sizes for
    // bounded-budget solvers (e.g., opt-in GCRO-DR), avoiding mid-solve vector capacity
    // growth and concurrent old/new reallocation buffers.
    void preallocate(int max_m, int max_k = 0) {
        const std::size_t m_sz = static_cast<std::size_t>(std::max(0, max_m));
        const std::size_t k_sz = static_cast<std::size_t>(std::max(0, max_k));
        const std::size_t nblk_u = static_cast<std::size_t>(nblk_);
        const std::size_t step_cols = checked_mul_size(2, m_sz);
        const std::size_t rec_cols =
            (k_sz >= 2) ? ((k_sz % 2 == 0) ? checked_mul_size(k_sz / 2, k_sz - 1)
                                           : checked_mul_size(k_sz, (k_sz - 1) / 2))
                        : 0;
        const std::size_t max_partial =
            checked_mul_size(std::max(step_cols, std::max(rec_cols, k_sz)), nblk_u);
        if (partial_.size() < max_partial) {
            partial_.assign(max_partial, 0.0);
        }
        if (coef_.size() < m_sz) {
            coef_.assign(m_sz, 0.0);
        }
        if (gram_.size() < m_sz) {
            gram_.resize(m_sz);
        }
        for (std::size_t p = 0; p < m_sz; ++p) {
            if (gram_[p].capacity() < p) {
                gram_[p].reserve(p);
            }
        }
    }

    // Orthogonalize w against V[0..j]; h receives j + 1 coefficients. Returns ||w|| after
    // orthogonalization. The caller stores a next direction only if it will be used.
    // Must be called for j = 0, 1, 2, ... of each Arnoldi cycle.
    double step(const SlabBasis& V, int j, double* w, double* h) {
        const std::size_t ncols = static_cast<std::size_t>(j) + 1;
        if (gram_.size() < ncols) gram_.resize(ncols);
        gram_[static_cast<std::size_t>(j)].resize(static_cast<std::size_t>(j));
        coef_.resize(ncols);
        if (partial_.size() <
            checked_mul_size(checked_mul_size(2, ncols), static_cast<std::size_t>(nblk_))) {
            // Grow geometrically: j increases by one per call
            const std::size_t grow_cols = std::max<std::size_t>(64, checked_mul_size(2, ncols));
            partial_.resize(
                checked_mul_size(checked_mul_size(2, grow_cols), static_cast<std::size_t>(nblk_)));
        }

        double norm0 = 0.0;
        double norm1 = 0.0;
        dots(V, j, w, norm0);
        std::fill_n(h, ncols, 0.0);
        update(V, j, w, h, norm1);
        // Severe cancellation leaves w with few correct digits: orthogonalize it once more
        if (norm1 < reorth_tol_ * norm0) {
            double unused = 0.0;
            dots(V, j, w, unused);
            update(V, j, w, h, norm1);
        }
        return norm1;
    }

    // Refresh strictly lower-triangular Gram entries V[p]^T V[q] (0 <= q < p < k_cur)
    // for recycled columns stored in V[0..k_cur-1], using fixed-order tile reductions.
    // Returns max_{q < p} |V[p]^T V[q]| so callers can detect loss of orthogonality.
    double init_recycled(const SlabBasis& V, int k_cur) {
        if (k_cur <= 0) return 0.0;
        const std::size_t k_sz = static_cast<std::size_t>(k_cur);
        if (gram_.size() < k_sz) gram_.resize(k_sz);
        for (int p = 0; p < k_cur; ++p) {
            gram_[static_cast<std::size_t>(p)].assign(static_cast<std::size_t>(p), 0.0);
        }
        if (k_cur <= 1) return 0.0;
        const std::size_t n_pairs = (k_sz % 2 == 0) ? checked_mul_size(k_sz / 2, k_sz - 1)
                                                    : checked_mul_size(k_sz, (k_sz - 1) / 2);
        const std::size_t req_partial = checked_mul_size(n_pairs, static_cast<std::size_t>(nblk_));
        if (partial_.size() < req_partial) {
            partial_.resize(req_partial);
        }
        double* partial = partial_.data();
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads_);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && n_ >= 4096)
        {
#pragma omp for schedule(static)
            for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
                const std::size_t blk_u = static_cast<std::size_t>(blk);
                const std::size_t b = blk_u * kBasisTileSize;
                const std::size_t len = std::min(kBasisTileSize, n_ - b);
                double* out = partial + n_pairs * blk_u;
                std::size_t idx = 0;
                for (int p = 1; p < k_cur; ++p) {
                    const double* OPENLBM_RESTRICT vp =
                        std::assume_aligned<kCacheLineBytes>(V.col(p) + b);
                    for (int q = 0; q < p; ++q) {
                        const double* OPENLBM_RESTRICT vq =
                            std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
                        double s = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s)
#endif
                        for (std::size_t t = 0; t < len; ++t) {
                            s += vp[t] * vq[t];
                        }
                        out[idx++] = s;
                    }
                }
            }
#pragma omp for schedule(static)
            for (std::ptrdiff_t p = 1; p < static_cast<std::ptrdiff_t>(k_cur); ++p) {
                const std::size_t row_off =
                    static_cast<std::size_t>(p) * static_cast<std::size_t>(p - 1) / 2;
                double* row = gram_[static_cast<std::size_t>(p)].data();
                for (int q = 0; q < static_cast<int>(p); ++q) {
                    double s = 0.0;
                    for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
                        s += partial[n_pairs * static_cast<std::size_t>(blk) + row_off +
                                     static_cast<std::size_t>(q)];
                    }
                    row[q] = s;
                }
            }
        }
        double max_off = 0.0;
        for (int p = 1; p < k_cur; ++p) {
            for (int q = 0; q < p; ++q) {
                max_off = std::max(
                    max_off,
                    std::abs(gram_[static_cast<std::size_t>(p)][static_cast<std::size_t>(q)]));
            }
        }
        return max_off;
    }

    // Deflate r against recycled orthonormal columns V[0..k_cur-1] using fixed-order tile
    // reductions and inverse-compact-WY MGS projection. Accumulates projection coefficients
    // into coeffs[0..k_cur-1] (which is zero-initialized) and returns ||r||_2 after deflation.
    double deflate(const SlabBasis& V, int k_cur, double* r, double* coeffs) {
        std::fill_n(coeffs, static_cast<std::size_t>(k_cur), 0.0);
        if (k_cur <= 0) return norm2(r, n_);
        const std::size_t k_sz = static_cast<std::size_t>(k_cur);
        coef_.resize(k_sz);
        const std::size_t nblk_u = static_cast<std::size_t>(nblk_);
        const std::size_t req_partial = checked_mul_size(k_sz, nblk_u);
        if (partial_.size() < req_partial) {
            const std::size_t grow_cols = std::max<std::size_t>(64, checked_mul_size(2, k_sz));
            partial_.resize(checked_mul_size(grow_cols, nblk_u));
        }

        double norm0 = 0.0;
        double norm1 = 0.0;
        double* partial = partial_.data();
        double* c = coef_.data();
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads_);

        for (int pass = 0; pass < 2; ++pass) {
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && n_ >= 4096)
            {
#pragma omp for schedule(static)
                for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
                    const std::size_t blk_u = static_cast<std::size_t>(blk);
                    const std::size_t b = blk_u * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, n_ - b);
                    double* out = partial + k_sz * blk_u;
                    const double* OPENLBM_RESTRICT rb = r + b;
                    for (int q = 0; q < k_cur; ++q) {
                        const double* OPENLBM_RESTRICT vq =
                            std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
                        double s = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s)
#endif
                        for (std::size_t t = 0; t < len; ++t) {
                            s += vq[t] * rb[t];
                        }
                        out[q] = s;
                    }
                    double sq = 0.0;
                    for (std::size_t t = 0; t < len; ++t) {
                        sq += rb[t] * rb[t];
                    }
                    tile_sq0_[blk_u] = sq;
                }
#pragma omp for schedule(static)
                for (std::ptrdiff_t q = 0; q < static_cast<std::ptrdiff_t>(k_cur); ++q) {
                    double s = 0.0;
                    for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
                        s += partial[k_sz * static_cast<std::size_t>(blk) +
                                     static_cast<std::size_t>(q)];
                    }
                    c[q] = s;
                }
            }
            const double norm_before = std::sqrt(sum(tile_sq0_));
            for (std::size_t p = 1; p < k_sz; ++p) {
                const double* lp = gram_[p].data();
                double s = c[p];
                for (std::size_t q = 0; q < p; ++q)
                    s -= lp[q] * c[q];
                c[p] = s;
            }
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_ >= 4096)
            for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
                const std::size_t blk_u = static_cast<std::size_t>(blk);
                const std::size_t b = blk_u * kBasisTileSize;
                const std::size_t len = std::min(kBasisTileSize, n_ - b);
                double* rb = r + b;
                for (int q = 0; q < k_cur; ++q) {
                    const double cq = c[q];
                    const double* OPENLBM_RESTRICT vq =
                        std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
                    for (std::size_t t = 0; t < len; ++t) {
                        rb[t] -= cq * vq[t];
                    }
                }
                double sq = 0.0;
                for (std::size_t t = 0; t < len; ++t) {
                    sq += rb[t] * rb[t];
                }
                tile_sq_[blk_u] = sq;
            }
            for (int q = 0; q < k_cur; ++q) {
                coeffs[q] += c[q];
            }
            norm1 = std::sqrt(sum(tile_sq_));
            if (pass == 0) {
                norm0 = norm_before;
                if (!(norm1 < reorth_tol_ * norm0 && norm1 > 0.0)) {
                    break;
                }
            }
        }
        return norm1;
    }

    void store_next(const double* w, double norm, double* vnext) const noexcept {
        const double inv = (norm > 1e-300) ? 1.0 / norm : 0.0;
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads_);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_ >= 4096)
        for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
            const std::size_t b = static_cast<std::size_t>(blk) * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, n_ - b);
            for (std::size_t t = b; t < b + len; ++t)
                vnext[t] = w[t] * inv;
        }
    }

private:
    // coef_ = (I + L)^{-1} V^T w; also refreshes row j of L and the norm of w
    void dots(const SlabBasis& V, int j, const double* w, double& norm) {
        const std::size_t ncols = static_cast<std::size_t>(j) + 1;
        const double* vj = V.col(j);
        double* partial = partial_.data();
        double* row = gram_[static_cast<std::size_t>(j)].data();
        double* c = coef_.data();
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads_);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && n_ >= 4096)
        {
#pragma omp for schedule(static)
            for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
                const std::size_t blk_u = static_cast<std::size_t>(blk);
                const std::size_t b = blk_u * kBasisTileSize;
                const std::size_t len = std::min(kBasisTileSize, n_ - b);
                double* out = partial + 2 * ncols * blk_u;
                dot_basis_tile(V, j + 1, w + b, vj + b, b, len, out, out + ncols);
                tile_sq0_[blk_u] = norm2_sq_tile(w + b, len);
            }
#pragma omp for schedule(static)
            for (std::ptrdiff_t q = 0; q <= static_cast<std::ptrdiff_t>(j); ++q) {
                double s = 0.0, r = 0.0;
                for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
                    const double* p = partial + 2 * ncols * static_cast<std::size_t>(blk) + q;
                    s += p[0];
                    r += p[ncols];
                }
                c[q] = s;
                if (q < j) row[q] = r;
            }
        }
        norm = std::sqrt(sum(tile_sq0_));
        for (std::size_t p = 1; p < ncols; ++p) {
            const double* lp = gram_[p].data();
            double s = c[p];
            for (std::size_t q = 0; q < p; ++q)
                s -= lp[q] * c[q];
            c[p] = s;
        }
    }

    // w -= V * coef_, h += coef_
    void update(const SlabBasis& V, int j, double* w, double* h, double& norm) {
        const double* c = coef_.data();
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads_);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_ >= 4096)
        for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
            const std::size_t blk_u = static_cast<std::size_t>(blk);
            const std::size_t b = blk_u * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, n_ - b);
            update_basis_tile_4way(V, c, j + 1, w + b, b, len);
            tile_sq_[blk_u] = norm2_sq_tile(w + b, len);
        }
        for (int q = 0; q <= j; ++q)
            h[q] += c[q];
        norm = std::sqrt(sum(tile_sq_));
    }

    static double sum(const std::vector<double>& v) noexcept {
        double s = 0.0;
        for (double x : v)
            s += x;
        return s;
    }

    std::size_t n_;
    std::ptrdiff_t nblk_;
    int num_threads_ = 0;
    double reorth_tol_ = 1e-2;
    std::vector<double> tile_sq0_, tile_sq_;
    std::vector<double> partial_, coef_;
    std::vector<std::vector<double>> gram_; // row p: V[p]^T V[q] for q < p
};

// x += scale * sum_{i < count} coeffs[i] * U[i], tiled deterministically across OpenMP threads.
inline void axpy_basis_tiled(const SlabBasis& U, const double* coeffs, int count, double scale,
                             double* x, std::size_t N, int num_threads = 0) noexcept {
    if (count <= 0) return;
    const std::ptrdiff_t nblk =
        static_cast<std::ptrdiff_t>((N + kBasisTileSize - 1) / kBasisTileSize);
    [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 4096)
    for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
        const std::size_t b = static_cast<std::size_t>(blk) * kBasisTileSize;
        const std::size_t len = std::min(kBasisTileSize, N - b);
        double* xb = x + b;
        for (int i = 0; i < count; ++i) {
            const double ci = scale * coeffs[i];
            const double* OPENLBM_RESTRICT ui = std::assume_aligned<kCacheLineBytes>(U.col(i) + b);
            for (std::size_t t = 0; t < len; ++t) {
                xb[t] += ci * ui[t];
            }
        }
    }
}

// Compute cross inner products W[r]^T Z[ut_off + c] (r < nw, c < k_cur) and column norms
// ||Z[ut_off + c]||_2 using fixed-order tiled reductions and 4-way column blocking for
// OpenMP thread-count determinism and cache efficiency. Uses caller-owned partial_scratch.
inline void compute_basis_cross_dots(const SlabBasis& W, int nw, const FloatBasis& Z, int ut_off,
                                     int k_cur, std::size_t N, std::vector<double>& partial_scratch,
                                     std::vector<double>& out_dots,
                                     std::vector<double>& out_ut_norms, int num_threads = 0) {
    if (nw <= 0 || k_cur <= 0) {
        out_dots.clear();
        out_ut_norms.clear();
        return;
    }
    const std::size_t nw_sz = static_cast<std::size_t>(nw);
    const std::size_t k_sz = static_cast<std::size_t>(k_cur);
    const std::size_t dots_sz = checked_mul_size(nw_sz, k_sz);
    out_dots.assign(dots_sz, 0.0);
    out_ut_norms.assign(k_sz, 0.0);

    const std::ptrdiff_t nblk =
        static_cast<std::ptrdiff_t>((N + kBasisTileSize - 1) / kBasisTileSize);
    const std::size_t per_blk = checked_mul_size(checked_add_size(nw_sz, 1), k_sz);
    const std::size_t req_partial = checked_mul_size(per_blk, static_cast<std::size_t>(nblk));
    if (partial_scratch.size() < req_partial) {
        partial_scratch.resize(req_partial);
    }
    double* pdata = partial_scratch.data();

    [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && N >= 4096)
    {
#pragma omp for schedule(static)
        for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
            const std::size_t blk_u = static_cast<std::size_t>(blk);
            const std::size_t b = blk_u * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, N - b);
            double* out = pdata + per_blk * blk_u;

            for (int c = 0; c < k_cur; ++c) {
                const float* OPENLBM_RESTRICT utc = Z.col(ut_off + c) + b;
                double nsq = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : nsq)
#endif
                for (std::size_t t = 0; t < len; ++t) {
                    const double v = static_cast<double>(utc[t]);
                    nsq += v * v;
                }
                out[dots_sz + static_cast<std::size_t>(c)] = nsq;
            }

            int c = 0;
            for (; c + 4 <= k_cur; c += 4) {
                const float* OPENLBM_RESTRICT u0 = Z.col(ut_off + c + 0) + b;
                const float* OPENLBM_RESTRICT u1 = Z.col(ut_off + c + 1) + b;
                const float* OPENLBM_RESTRICT u2 = Z.col(ut_off + c + 2) + b;
                const float* OPENLBM_RESTRICT u3 = Z.col(ut_off + c + 3) + b;
                for (int r = 0; r < nw; ++r) {
                    const double* OPENLBM_RESTRICT wr =
                        std::assume_aligned<kCacheLineBytes>(W.col(r) + b);
                    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0, s1, s2, s3)
#endif
                    for (std::size_t t = 0; t < len; ++t) {
                        const double wt = wr[t];
                        s0 += wt * static_cast<double>(u0[t]);
                        s1 += wt * static_cast<double>(u1[t]);
                        s2 += wt * static_cast<double>(u2[t]);
                        s3 += wt * static_cast<double>(u3[t]);
                    }
                    double* dst =
                        out + static_cast<std::size_t>(r) * k_sz + static_cast<std::size_t>(c);
                    dst[0] = s0;
                    dst[1] = s1;
                    dst[2] = s2;
                    dst[3] = s3;
                }
            }
            for (; c < k_cur; ++c) {
                const float* OPENLBM_RESTRICT uc = Z.col(ut_off + c) + b;
                for (int r = 0; r < nw; ++r) {
                    const double* OPENLBM_RESTRICT wr =
                        std::assume_aligned<kCacheLineBytes>(W.col(r) + b);
                    double s = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s)
#endif
                    for (std::size_t t = 0; t < len; ++t) {
                        s += wr[t] * static_cast<double>(uc[t]);
                    }
                    out[static_cast<std::size_t>(r) * k_sz + static_cast<std::size_t>(c)] = s;
                }
            }
        }
#pragma omp for schedule(static)
        for (std::ptrdiff_t idx = 0; idx < static_cast<std::ptrdiff_t>(per_blk); ++idx) {
            double s = 0.0;
            for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
                s += pdata[per_blk * static_cast<std::size_t>(blk) + static_cast<std::size_t>(idx)];
            }
            const std::size_t u_idx = static_cast<std::size_t>(idx);
            if (u_idx < dots_sz) {
                out_dots[u_idx] = s;
            } else {
                out_ut_norms[u_idx - dots_sz] = std::sqrt(s);
            }
        }
    }
}

inline void accum_double_col_tile(double* tile_buf, const double* OPENLBM_RESTRICT src,
                                  const double* coeffs, int k_out, std::size_t len) noexcept {
    int c = 0;
    for (; c + 4 <= k_out; c += 4) {
        const double c0 = coeffs[c + 0], c1 = coeffs[c + 1], c2 = coeffs[c + 2], c3 = coeffs[c + 3];
        double* OPENLBM_RESTRICT d0 = tile_buf + static_cast<std::size_t>(c + 0) * len;
        double* OPENLBM_RESTRICT d1 = tile_buf + static_cast<std::size_t>(c + 1) * len;
        double* OPENLBM_RESTRICT d2 = tile_buf + static_cast<std::size_t>(c + 2) * len;
        double* OPENLBM_RESTRICT d3 = tile_buf + static_cast<std::size_t>(c + 3) * len;
        for (std::size_t t = 0; t < len; ++t) {
            const double v = src[t];
            d0[t] += c0 * v;
            d1[t] += c1 * v;
            d2[t] += c2 * v;
            d3[t] += c3 * v;
        }
    }
    for (; c < k_out; ++c) {
        const double cc = coeffs[c];
        double* OPENLBM_RESTRICT dc = tile_buf + static_cast<std::size_t>(c) * len;
        for (std::size_t t = 0; t < len; ++t) {
            dc[t] += cc * src[t];
        }
    }
}

inline void accum_float_col_tile(double* tile_buf, const float* OPENLBM_RESTRICT src,
                                 const double* coeffs, int k_out, std::size_t len) noexcept {
    int c = 0;
    for (; c + 4 <= k_out; c += 4) {
        const double c0 = coeffs[c + 0], c1 = coeffs[c + 1], c2 = coeffs[c + 2], c3 = coeffs[c + 3];
        double* OPENLBM_RESTRICT d0 = tile_buf + static_cast<std::size_t>(c + 0) * len;
        double* OPENLBM_RESTRICT d1 = tile_buf + static_cast<std::size_t>(c + 1) * len;
        double* OPENLBM_RESTRICT d2 = tile_buf + static_cast<std::size_t>(c + 2) * len;
        double* OPENLBM_RESTRICT d3 = tile_buf + static_cast<std::size_t>(c + 3) * len;
        for (std::size_t t = 0; t < len; ++t) {
            const double v = static_cast<double>(src[t]);
            d0[t] += c0 * v;
            d1[t] += c1 * v;
            d2[t] += c2 * v;
            d3[t] += c3 * v;
        }
    }
    for (; c < k_out; ++c) {
        const double cc = coeffs[c];
        double* OPENLBM_RESTRICT dc = tile_buf + static_cast<std::size_t>(c) * len;
        for (std::size_t t = 0; t < len; ++t) {
            dc[t] += cc * static_cast<double>(src[t]);
        }
    }
}

// In-place tile-by-tile update of the recycled GCRO-DR bases.
// Ut_k reuses the unused tail Z[m_init - k .. m_init - 1] (disjoint from Z[0 .. p_steps - 1]
// on every cycle >= 2), saving k_max float columns of memory.
// Worker tile buffers are preallocated on the caller side (worker_scratch) so no heap
// allocations occur inside the OpenMP parallel region.
// Order of updates:
//   1. U_new  = [U_old, Z[0..p-1]] * S_eff          -> U[0 .. k_new - 1]
//   2. Ut_new = [Z[old_ut_off..], V[k_cur..]] * S_eff -> Z[new_ut_off .. m_init - 1]
//   3. C_new  = V[0 .. m_cur] * Q_new               -> V[0 .. k_new - 1]
inline void update_gcrodr_bases(SlabBasis& V, FloatBasis& Z, SlabBasis& U, int m_init, int k_cur,
                                int p_steps, int k_new, const std::vector<double>& Q_new,
                                const std::vector<double>& S_eff, std::size_t N, int nthreads,
                                std::vector<double>& worker_scratch) {
    const int old_ut_off = m_init - k_cur;
    const int new_ut_off = m_init - k_new;
    // Allocate/ensure destination columns and worker scratch before entering OpenMP regions.
    for (int c = 0; c < k_new; ++c) {
        (void)U.ensure_col(c);
        (void)Z.ensure_col(new_ut_off + c);
    }
    const int eff_threads = std::max(1, nthreads);
    const std::size_t per_thread_elems =
        checked_mul_size(static_cast<std::size_t>(k_new), kBasisTileSize);
    const std::size_t req_scratch =
        checked_mul_size(static_cast<std::size_t>(eff_threads), per_thread_elems);
    if (worker_scratch.size() < req_scratch) {
        worker_scratch.resize(req_scratch);
    }
    double* scratch_base = worker_scratch.data();

    const int m_cur = k_cur + p_steps;
    const int nw = m_cur + 1;
    const std::ptrdiff_t nblk =
        static_cast<std::ptrdiff_t>((N + kBasisTileSize - 1) / kBasisTileSize);

#pragma omp parallel num_threads(eff_threads) if (eff_threads > 1 && N >= 4096)
    {
        const int tid =
#ifdef _OPENMP
            omp_get_thread_num();
#else
            0;
#endif
        double* tile_buf = scratch_base + static_cast<std::size_t>(tid) * per_thread_elems;

        // 1. U_new = [U_old, Z[0..p-1]] * S_eff -> U[0 .. k_new - 1]
        // Must run before Ut_new overwrites Z[new_ut_off .. m_init - 1] on Cycle 1.
#pragma omp for schedule(static)
        for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
            const std::size_t b = static_cast<std::size_t>(blk) * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, N - b);
            std::fill_n(tile_buf, static_cast<std::size_t>(k_new) * len, 0.0);
            for (int r = 0; r < k_cur; ++r) {
                accum_double_col_tile(tile_buf, std::assume_aligned<kCacheLineBytes>(U.col(r) + b),
                                      S_eff.data() + static_cast<std::size_t>(r) *
                                                         static_cast<std::size_t>(k_new),
                                      k_new, len);
            }
            for (int j = 0; j < p_steps; ++j) {
                accum_float_col_tile(tile_buf, Z.col(j) + b,
                                     S_eff.data() + static_cast<std::size_t>(k_cur + j) *
                                                        static_cast<std::size_t>(k_new),
                                     k_new, len);
            }
            for (int c = 0; c < k_new; ++c) {
                double* dst = std::assume_aligned<kCacheLineBytes>(U.col(c) + b);
                const double* src = tile_buf + static_cast<std::size_t>(c) * len;
                std::copy_n(src, len, dst);
            }
        }

        // 2. Ut_new = [Z[old_ut_off..], V[k_cur..]] * S_eff -> Z[new_ut_off .. m_init - 1]
        // Must run before C_new overwrites V[0 .. k_new - 1].
#pragma omp for schedule(static)
        for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
            const std::size_t b = static_cast<std::size_t>(blk) * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, N - b);
            std::fill_n(tile_buf, static_cast<std::size_t>(k_new) * len, 0.0);
            for (int r = 0; r < k_cur; ++r) {
                accum_float_col_tile(tile_buf, Z.col(old_ut_off + r) + b,
                                     S_eff.data() + static_cast<std::size_t>(r) *
                                                        static_cast<std::size_t>(k_new),
                                     k_new, len);
            }
            for (int j = 0; j < p_steps; ++j) {
                accum_double_col_tile(tile_buf,
                                      std::assume_aligned<kCacheLineBytes>(V.col(k_cur + j) + b),
                                      S_eff.data() + static_cast<std::size_t>(k_cur + j) *
                                                         static_cast<std::size_t>(k_new),
                                      k_new, len);
            }
            for (int c = 0; c < k_new; ++c) {
                float* dst = Z.col(new_ut_off + c) + b;
                const double* src = tile_buf + static_cast<std::size_t>(c) * len;
                for (std::size_t t = 0; t < len; ++t) {
                    dst[t] = static_cast<float>(src[t]);
                }
            }
        }

        // 3. C_new = V[0 .. m_cur] * Q_new -> V[0 .. k_new - 1]
#pragma omp for schedule(static)
        for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
            const std::size_t b = static_cast<std::size_t>(blk) * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, N - b);
            std::fill_n(tile_buf, static_cast<std::size_t>(k_new) * len, 0.0);
            for (int r = 0; r < nw; ++r) {
                accum_double_col_tile(tile_buf, std::assume_aligned<kCacheLineBytes>(V.col(r) + b),
                                      Q_new.data() + static_cast<std::size_t>(r) *
                                                         static_cast<std::size_t>(k_new),
                                      k_new, len);
            }
            for (int c = 0; c < k_new; ++c) {
                double* dst = std::assume_aligned<kCacheLineBytes>(V.col(c) + b);
                const double* src = tile_buf + static_cast<std::size_t>(c) * len;
                std::copy_n(src, len, dst);
            }
        }
    }
}

// Physical nondimensionalization weights D_L for Krylov inner products and
// energy-scaled convergence norms: balances vor/div [s^-2], T [K s^-1], and
// pi [s^-1] equations to O(1) dry-energy units.
// Orientation-independent: dsigma[k] and T_ref[k] follow each physical sigma level,
// and the surface-pressure sound-speed scale c_ref = sqrt(R * T_ref(sigma_max))
// uses the lowest (largest-sigma) model level g.top_to_bot.back() regardless of
// whether sigma is stored surface-to-top or top-to-bottom.
struct EquationScale {
    std::vector<double> w;
    std::vector<double> inv_w;
    int num_threads = 0;

    explicit EquationScale(const Grid& g, const LinearOperator& op)
        : w(static_cast<std::size_t>(g.state_size), 1.0),
          inv_w(static_cast<std::size_t>(g.state_size), 1.0), num_threads(op.num_threads()) {
        const int K = g.nlev;
        const int T = g.T;
        const int nm = g.nmodes;
        const BasicState* bs = op.basic_state();

        std::vector<double> T_ref(static_cast<std::size_t>(K), 250.0);
        if (bs && bs->T0.size() == static_cast<std::size_t>(K)) {
            for (int k = 0; k < K; ++k) {
                T_ref[k] = std::max(bs->T0[k], 100.0);
            }
        }
        const int k_sfc = g.top_to_bot.empty() ? 0 : g.top_to_bot.back();
        const double c_ref =
            std::sqrt(g.r_gas * T_ref[static_cast<std::size_t>(k_sfc)]); // ~287 m/s at surface

        for (int m = 0; m <= T; ++m) {
            const int ncomp = (m == 0) ? 1 : 2;
            const double m_wt = (m == 0) ? 1.0 : std::sqrt(2.0);
            for (int n = m; n <= T; ++n) {
                const int ridx0 = g.real_idx(m, n);
                const double inv_kn = (n >= 1) ? (g.radius / std::sqrt(g.n_np1[n])) : g.radius;
                for (int c = 0; c < ncomp; ++c) {
                    const int idx = ridx0 + c;
                    for (int k = 0; k < K; ++k) {
                        const double ds_wt = std::sqrt(std::max(g.dsigma[k], 1e-6));
                        const double w_mom = m_wt * ds_wt * inv_kn;
                        const double w_T = m_wt * ds_wt * std::sqrt(g.cp / T_ref[k]);
                        const std::size_t ov =
                            static_cast<std::size_t>(k) * static_cast<std::size_t>(nm) +
                            static_cast<std::size_t>(idx);
                        const std::size_t od =
                            (static_cast<std::size_t>(K) + static_cast<std::size_t>(k)) *
                                static_cast<std::size_t>(nm) +
                            static_cast<std::size_t>(idx);
                        const std::size_t ot =
                            (2 * static_cast<std::size_t>(K) + static_cast<std::size_t>(k)) *
                                static_cast<std::size_t>(nm) +
                            static_cast<std::size_t>(idx);
                        w[ov] = w_mom;
                        inv_w[ov] = 1.0 / w_mom;
                        w[od] = w_mom;
                        inv_w[od] = 1.0 / w_mom;
                        w[ot] = w_T;
                        inv_w[ot] = 1.0 / w_T;
                    }
                    const double w_pi = m_wt * c_ref;
                    const std::size_t opi =
                        3 * static_cast<std::size_t>(K) * static_cast<std::size_t>(nm) +
                        static_cast<std::size_t>(idx);
                    w[opi] = w_pi;
                    inv_w[opi] = 1.0 / w_pi;
                }
            }
        }
    }

    void scale(const double* OPENLBM_RESTRICT in, double* OPENLBM_RESTRICT out,
               std::size_t N) const noexcept {
        const double* OPENLBM_RESTRICT wp = w.data();
        const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(N);
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n >= 16384)
        for (std::ptrdiff_t i = 0; i < n; ++i)
            out[i] = in[i] * wp[i];
    }

    void unscale(const double* OPENLBM_RESTRICT in, double* OPENLBM_RESTRICT out,
                 std::size_t N) const noexcept {
        const double* OPENLBM_RESTRICT iwp = inv_w.data();
        const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(N);
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n >= 16384)
        for (std::ptrdiff_t i = 0; i < n; ++i)
            out[i] = in[i] * iwp[i];
    }
};

inline void fill_solve_info(OpenLBMSolveInfoEx* info, int converged, int iterations, int matvecs,
                            double rel_residual, double abs_residual, double elapsed_sec,
                            int pinned_converged, double pinned_rel_residual,
                            double pinned_abs_residual) noexcept {
    if (!info) return;
    info->struct_size = sizeof(OpenLBMSolveInfoEx);
    info->converged = converged;
    info->iterations = iterations;
    info->matvecs = matvecs;
    info->rel_residual = rel_residual;
    info->abs_residual = abs_residual;
    info->elapsed_sec = elapsed_sec;
    info->pinned_converged = pinned_converged;
    info->pinned_rel_residual = pinned_rel_residual;
    info->pinned_abs_residual = pinned_abs_residual;
}

enum class KrylovRhsStatus {
    Ready,
    ZeroForcing,
    InvalidRhs,
};

inline KrylovRhsStatus init_krylov_rhs(const double* OPENLBM_RESTRICT f_spec,
                                       const EquationScale& eq, std::size_t N,
                                       double* OPENLBM_RESTRICT b, double* OPENLBM_RESTRICT b_sc,
                                       double& b_norm, double& b_sc_norm) noexcept {
    bool has_nonzero = false;
    for (std::size_t i = 0; i < N; ++i) {
        const double fi = f_spec[i];
        if (fi != 0.0) {
            has_nonzero = true;
        }
        b[i] = -fi;
    }
    if (!has_nonzero) {
        std::fill_n(b_sc, N, 0.0);
        b_norm = 0.0;
        b_sc_norm = 0.0;
        return KrylovRhsStatus::ZeroForcing;
    }
    b_norm = norm2(b, N);
    eq.scale(b, b_sc, N);
    b_sc_norm = norm2(b_sc, N);
    if (!std::isfinite(b_norm) || !std::isfinite(b_sc_norm) || b_norm <= 0.0 || b_sc_norm <= 0.0) {
        return KrylovRhsStatus::InvalidRhs;
    }
    return KrylovRhsStatus::Ready;
}

inline void apply_scaled_precond(const EquationScale& eq, const LinearOperator& op,
                                 const double* in, double* precond_out, double* out,
                                 double* scratch, std::size_t N, int& matvecs) {
    eq.unscale(in, scratch, N);
    op.apply_preconditioner(scratch, precond_out);
    op.apply_steady(precond_out, scratch);
    eq.scale(scratch, out, N);
    ++matvecs;
}

// Note: work and res_out may alias (e.g., in-place u_tmp in solve_bicgstab).
inline void eval_physical_and_pinned_residuals(const EquationScale& eq, const LinearOperator& op,
                                               const double* x, const double* b, double b_norm,
                                               double b_sc_norm, bool use_unscaled,
                                               std::size_t pi0_off, double pin_rate, double* work,
                                               double* res_out, std::size_t N, int& matvecs,
                                               double& phys_abs_res, double& phys_rel_res,
                                               double& pinned_abs_res, double& pinned_rel_res) {
    op.apply(x, work);
    ++matvecs;
    if (use_unscaled) {
        for (std::size_t i = 0; i < N; ++i) {
            res_out[i] = b[i] - work[i];
        }
        phys_abs_res = norm2(res_out, N);
        phys_rel_res = phys_abs_res / b_norm;
        if (pin_rate > 0.0) {
            res_out[pi0_off] += pin_rate * x[pi0_off];
            pinned_abs_res = norm2(res_out, N);
            pinned_rel_res = pinned_abs_res / b_norm;
        } else {
            pinned_abs_res = phys_abs_res;
            pinned_rel_res = phys_rel_res;
        }
    } else {
        // Save raw physical pi0 residual before res_out overwrites work (work and res_out may
        // alias) so the gauge-pin cancellation happens in raw units before energy scaling.
        const double pi0_raw_phys =
            (pin_rate > 0.0 && pi0_off < N) ? (b[pi0_off] - work[pi0_off]) : 0.0;
        const double* wp = eq.w.data();
        for (std::size_t i = 0; i < N; ++i) {
            res_out[i] = wp[i] * (b[i] - work[i]);
        }
        phys_abs_res = norm2(res_out, N);
        phys_rel_res = phys_abs_res / b_sc_norm;
        if (pin_rate > 0.0) {
            res_out[pi0_off] = wp[pi0_off] * (pi0_raw_phys + pin_rate * x[pi0_off]);
            pinned_abs_res = norm2(res_out, N);
            pinned_rel_res = pinned_abs_res / b_sc_norm;
        } else {
            pinned_abs_res = phys_abs_res;
            pinned_rel_res = phys_rel_res;
        }
    }
}

} // namespace

void solve_gmres_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                    double* x_spec, double tol, int max_iter, int restart, OpenLBMSolveInfoEx* info,
                    int residual_norm) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t N = static_cast<std::size_t>(grid.state_size);

    if (!std::isfinite(tol)) {
        throw std::invalid_argument("solve_gmres: tol must be finite");
    }
    if (residual_norm != OPENLBM_NORM_ENERGY_SCALED && residual_norm != OPENLBM_NORM_UNSCALED) {
        throw std::invalid_argument("solve_gmres: invalid residual_norm");
    }
    const bool use_unscaled = (residual_norm == OPENLBM_NORM_UNSCALED);
    if (tol <= 0.0) tol = 1e-8;
    if (max_iter <= 0) max_iter = 200;
    if (restart <= 0) restart = 30;
    restart = std::min(restart, max_iter);

    std::fill(x_spec, x_spec + N, 0.0);

    // Solve D_L * L(x) = D_L * b where b = -f, with right preconditioner M^{-1} D_L^{-1}
    const EquationScale eq(grid, op);
    std::vector<double> b(N);
    std::vector<double> r(N);
    double b_norm = 0.0;
    double b_sc_norm = 0.0;
    const KrylovRhsStatus rhs_status =
        init_krylov_rhs(f_spec, eq, N, b.data(), r.data(), b_norm, b_sc_norm);
    if (rhs_status == KrylovRhsStatus::ZeroForcing) {
        fill_solve_info(info, 1, 0, 0, 0.0, 0.0, 0.0, 1, 0.0, 0.0);
        return;
    }
    if (rhs_status == KrylovRhsStatus::InvalidRhs) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double abs_rhs = use_unscaled ? b_norm : b_sc_norm;
        fill_solve_info(info, 0, 0, 0, nan, abs_rhs, 0.0, 0, nan, abs_rhs);
        return;
    }

    const double inner_trigger_tol = use_unscaled ? (tol * 0.05) : tol;

    // Flexible GMRES: the preconditioner works in single precision, so M^{-1}(V y) differs
    // from the combination of the stored vectors M^{-1} v_j by O(1e-7) relative errors that
    // would decouple the true residual from its Arnoldi estimate. Z keeps those vectors.
    // The preconditioner of a resting state works in double precision and needs no Z.
    const bool flexible = !(op.basic_state() && op.basic_state()->is_rest);

    // Memory-bounded maximum subspace and LGMRES(m, k_aug) augmentation depth (Baker, Jessup &
    // Manteuffel 2005): V [double], Z [float] (when flexible), retained (Z_aug, W_aug) pairs,
    // quadratic H and Gram matrices, and orthogonalizer partial_ workspace together stay below
    // kMaxKrylovBytes, and never exceed the Krylov dimension N. Slabs and augmentation vectors
    // are allocated lazily, so the memory is only used by solves that need those iterations/cycles.
    const GmresBudget budget = compute_gmres_budget(N, restart, flexible);
    const int m_mem_cap = budget.m_mem_cap;
    const int m_init = std::max(1, std::min(restart, m_mem_cap));
    const int m_cap = std::max(1, std::min(max_iter, m_mem_cap));
    const int k_aug = budget.k_aug;
    std::vector<double> z(N);
    std::vector<double> dx(N);
    std::vector<double> u_tmp(N);
    AlignedPtr w_buf = alloc_aligned_doubles(N);
    double* w = w_buf.get();

    BasisOrthogonalizer orthogonalizer(N, op.num_threads());
    const std::ptrdiff_t nblk =
        static_cast<std::ptrdiff_t>((N + kBasisTileSize - 1) / kBasisTileSize);

    // Slab-allocated 64-byte aligned Arnoldi basis. Resting-state solves normally
    // converge in one iteration: avoid reserving a whole restart-width slab for
    // them, while still allowing every Krylov column up to m_cap on demand.
    // Non-resting states retain their existing chunk size and OOM fallback.
    const int slab_cols = flexible ? m_init : 1;
    SlabBasis V(N, slab_cols, m_cap);
    FloatBasis Z(N, m_init, m_cap);

    std::vector<std::vector<double>> Z_aug;
    std::vector<std::vector<double>> W_aug;
    int n_aug = 0;

    // Column-major Hessenberg H[j] has length j + 2
    std::vector<std::vector<double>> H;
    std::vector<double> cs;
    std::vector<double> sn;
    std::vector<double> g;
    std::vector<double> y_sol;

    int total_iter = 0;
    int matvecs = 0;
    const std::size_t pi0_off = static_cast<std::size_t>(3 * grid.nlev) * grid.nmodes;
    const double pin_rate = op.steady_pi0_pinning_rate();
    double phys_abs_res = use_unscaled ? b_norm : b_sc_norm;
    double phys_rel_res = 1.0;
    double pinned_abs_res = use_unscaled ? b_norm : b_sc_norm;
    double pinned_rel_res = 1.0;
    double beta = b_sc_norm;

    while (total_iter < max_iter && beta > 0.0 && std::isfinite(beta)) {
        double* v0 = V.ensure_col(0);
        // Direct division also handles subnormal beta without overflowing 1/beta.
        for (std::size_t i = 0; i < N; ++i)
            v0[i] = r[i] / beta;

        int m_cur = std::min(m_init, m_cap);
        int m_arnoldi = std::max(1, m_cur - n_aug);

        H.clear();
        cs.clear();
        sn.clear();
        g.assign(1, beta);

        int j = 0;
        while (j < m_cur && total_iter < max_iter) {
            if (j < m_arnoldi) {
                const double* vj = V.col(j);
                eq.unscale(vj, u_tmp.data(), N);
                op.apply_preconditioner(u_tmp.data(), z.data());
                if (flexible) {
                    // Round before applying L so that column j of L Z matches the stored vector
                    float* zj = Z.ensure_col(j);
                    double* zd = z.data();
                    [[maybe_unused]] const int nthreads =
                        detail::omp_capped_team_size(op.num_threads());
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 16384)
                    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(N); ++i) {
                        zj[i] = static_cast<float>(zd[i]);
                        zd[i] = zj[i];
                    }
                }
                op.apply_steady(z.data(), u_tmp.data());
                eq.scale(u_tmp.data(), w, N);
                ++matvecs;
                ++total_iter;
            } else {
                const int p = j - m_arnoldi;
                const double* wp_aug = W_aug[static_cast<std::size_t>(p)].data();
                std::copy(wp_aug, wp_aug + N, w);
            }

            H.emplace_back(static_cast<std::size_t>(j) + 2, 0.0);
            double* h_col = H[static_cast<std::size_t>(j)].data();
            const double h_next = orthogonalizer.step(V, j, w, h_col);
            h_col[j + 1] = h_next;

            // Apply previous Givens rotations to column j of H
            for (int i = 0; i < j; ++i) {
                const double h1 = h_col[i];
                const double h2 = h_col[i + 1];
                h_col[i] = cs[i] * h1 + sn[i] * h2;
                h_col[i + 1] = -sn[i] * h1 + cs[i] * h2;
            }

            // Compute new Givens rotation
            const double hj = h_col[j];
            const double hj1 = h_col[j + 1];
            const double denom = std::hypot(hj, hj1);
            double cj = 1.0, sj = 0.0;
            if (denom > 0.0) {
                cj = hj / denom;
                sj = hj1 / denom;
            }
            cs.push_back(cj);
            sn.push_back(sj);
            h_col[j] = cj * hj + sj * hj1;
            h_col[j + 1] = 0.0;

            const double gj = g[static_cast<std::size_t>(j)];
            g[static_cast<std::size_t>(j)] = cj * gj;
            g.push_back(-sj * gj);

            ++j;
            if (!std::isfinite(g[static_cast<std::size_t>(j)]) || !std::isfinite(h_next) ||
                !std::isfinite(denom) ||
                std::abs(g[static_cast<std::size_t>(j)]) / b_sc_norm <= inner_trigger_tol) {
                break;
            }

            // Extend the Krylov space in steps of `restart` while memory allows: discarding the
            // basis would lose the superlinear phase of convergence. An estimate that is already
            // below tol but not below inner_trigger_tol (unscaled norm) may have stagnated at
            // rounding level; then continue from the true residual instead.
            if (j == m_arnoldi && total_iter < max_iter && m_cur < m_cap) {
                const double cur_res = std::abs(g[static_cast<std::size_t>(j)]);
                if (cur_res / b_sc_norm > tol || cur_res > 0.02 * beta) {
                    const int step_grow = std::min(m_init, m_cap - m_cur);
                    m_cur += step_grow;
                    m_arnoldi += step_grow;
                }
            }

            // A converged, exhausted, or restarting cycle never reads V[j].
            // Only normalize/allocate it after the stop and extension decisions.
            if (j < m_cur && total_iter < max_iter) {
                orthogonalizer.store_next(w, h_next, V.ensure_col(j));
            }
        }

        // Back-substitution for upper-triangular H[0..j-1][0..j-1] y = g[0..j-1]
        y_sol.assign(static_cast<std::size_t>(j), 0.0);
        for (int i = j - 1; i >= 0; --i) {
            double s = g[static_cast<std::size_t>(i)];
            for (int k = i + 1; k < j; ++k) {
                s -= H[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] *
                     y_sol[static_cast<std::size_t>(k)];
            }
            const double diag = H[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)];
            y_sol[static_cast<std::size_t>(i)] = (std::abs(diag) > 1e-300) ? (s / diag) : 0.0;
        }

        // Accumulate dx = M^{-1} V[:, 0..j_arn-1] * y + sum_p y[m_arn+p] * Z_aug[p]
        const int j_arn = std::min(j, m_arnoldi);
        if (flexible) {
            [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(op.num_threads());
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 4096)
            for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
                const std::size_t b0 = static_cast<std::size_t>(blk) * kBasisTileSize;
                const std::size_t len = std::min(kBasisTileSize, N - b0);
                Z.combine_tile(y_sol.data(), j_arn, b0, len, dx.data() + b0);
            }
        } else if (j_arn == 1) {
            // z is still the first preconditioned basis vector. An exact
            // resting-state preconditioner typically needs just this column.
            for (std::size_t i = 0; i < N; ++i)
                dx[i] = y_sol[0] * z[i];
        } else {
            std::fill(z.begin(), z.end(), 0.0);
            for (int i = 0; i < j_arn; ++i) {
                axpy(y_sol[static_cast<std::size_t>(i)], V.col(i), z.data(), N);
            }
            eq.unscale(z.data(), u_tmp.data(), N);
            op.apply_preconditioner(u_tmp.data(), dx.data());
        }
        for (int i = m_arnoldi; i < j; ++i) {
            const int p = i - m_arnoldi;
            axpy(y_sol[static_cast<std::size_t>(i)], Z_aug[static_cast<std::size_t>(p)].data(),
                 dx.data(), N);
        }
        axpy(1.0, dx.data(), x_spec, N);

        // One physical matvec per cycle provides both diagnostics and
        // the next pinned residual. No additional final matvec is needed.
        eval_physical_and_pinned_residuals(
            eq, op, x_spec, b.data(), b_norm, b_sc_norm, use_unscaled, pi0_off, pin_rate, w,
            use_unscaled ? u_tmp.data() : w, N, matvecs, phys_abs_res, phys_rel_res, pinned_abs_res,
            pinned_rel_res);
        if (pinned_rel_res <= tol || !std::isfinite(pinned_rel_res) || total_iter == max_iter) {
            break;
        }
        // The energy-scaled path has already placed the next residual in w.
        if (use_unscaled) eq.scale(u_tmp.data(), w, N);

        // LGMRES uses the difference of the old and new scaled residuals.
        if (k_aug > 0) {
            const double dx_norm = norm2(dx.data(), N);
            if (dx_norm > 1e-300) {
                const double inv_dx = 1.0 / dx_norm;
                if (n_aug == k_aug) {
                    std::rotate(Z_aug.begin(), Z_aug.begin() + 1, Z_aug.end());
                    std::rotate(W_aug.begin(), W_aug.begin() + 1, W_aug.end());
                    --n_aug;
                }
                if (static_cast<int>(Z_aug.size()) <= n_aug) {
                    Z_aug.emplace_back(N);
                    W_aug.emplace_back(N);
                }
                double* zslot = Z_aug[static_cast<std::size_t>(n_aug)].data();
                double* wslot = W_aug[static_cast<std::size_t>(n_aug)].data();
                for (std::size_t i = 0; i < N; ++i) {
                    zslot[i] = dx[i] * inv_dx;
                    wslot[i] = (r[i] - w[i]) * inv_dx;
                }
                ++n_aug;
            }
        }
        std::copy_n(w, N, r.data());
        beta = use_unscaled ? norm2(r.data(), N) : pinned_abs_res;
    }

    const int pinned_converged = (std::isfinite(pinned_rel_res) && pinned_rel_res <= tol) ? 1 : 0;
    const int phys_converged = (std::isfinite(phys_rel_res) && phys_rel_res <= tol) ? 1 : 0;

    const auto t1 = std::chrono::steady_clock::now();
    fill_solve_info(info, phys_converged, total_iter, matvecs, phys_rel_res, phys_abs_res,
                    std::chrono::duration<double>(t1 - t0).count(), pinned_converged,
                    pinned_rel_res, pinned_abs_res);
}

void solve_gmres_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                    double* x_spec, double tol, int max_iter, int restart,
                    OpenLBMSolveInfoEx* info) {
    solve_gmres_ex(grid, op, f_spec, x_spec, tol, max_iter, restart, info, OPENLBM_NORM_UNSCALED);
}

void solve_gmres(const Grid& grid, const LinearOperator& op, const double* f_spec, double* x_spec,
                 double tol, int max_iter, int restart, OpenLBMSolveInfo* info, int residual_norm) {
    OpenLBMSolveInfoEx full_info{};
    solve_gmres_ex(grid, op, f_spec, x_spec, tol, max_iter, restart, info ? &full_info : nullptr,
                   residual_norm);
    detail::copy_solve_info_v1(full_info, info);
}

void solve_gmres(const Grid& grid, const LinearOperator& op, const double* f_spec, double* x_spec,
                 double tol, int max_iter, int restart, OpenLBMSolveInfo* info) {
    solve_gmres(grid, op, f_spec, x_spec, tol, max_iter, restart, info, OPENLBM_NORM_UNSCALED);
}

void solve_gcrodr_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                     double* x_spec, double tol, int max_iter, int restart,
                     OpenLBMSolveInfoEx* info, int residual_norm) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t N = static_cast<std::size_t>(grid.state_size);

    if (!std::isfinite(tol)) {
        throw std::invalid_argument("solve_gcrodr: tol must be finite");
    }
    if (residual_norm != OPENLBM_NORM_ENERGY_SCALED && residual_norm != OPENLBM_NORM_UNSCALED) {
        throw std::invalid_argument("solve_gcrodr: invalid residual_norm");
    }
    const bool use_unscaled = (residual_norm == OPENLBM_NORM_UNSCALED);
    if (tol <= 0.0) tol = 1e-8;
    if (max_iter <= 0) max_iter = 200;
    if (restart <= 0) restart = 30;
    restart = std::min(restart, max_iter);

    std::fill(x_spec, x_spec + N, 0.0);

    // Solve D_L * L(x) = D_L * b where b = -f, with right preconditioner M^{-1} D_L^{-1}
    const EquationScale eq(grid, op);
    std::vector<double> b(N);
    std::vector<double> r(N);
    double b_norm = 0.0;
    double b_sc_norm = 0.0;
    const KrylovRhsStatus rhs_status =
        init_krylov_rhs(f_spec, eq, N, b.data(), r.data(), b_norm, b_sc_norm);
    if (rhs_status == KrylovRhsStatus::ZeroForcing) {
        fill_solve_info(info, 1, 0, 0, 0.0, 0.0, 0.0, 1, 0.0, 0.0);
        return;
    }
    if (rhs_status == KrylovRhsStatus::InvalidRhs) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double abs_rhs = use_unscaled ? b_norm : b_sc_norm;
        fill_solve_info(info, 0, 0, 0, nan, abs_rhs, 0.0, 0, nan, abs_rhs);
        return;
    }

    const double inner_trigger_tol = use_unscaled ? (tol * 0.05) : tol;
    const bool flexible = !(op.basic_state() && op.basic_state()->is_rest);
    const int nthreads = detail::omp_capped_team_size(op.num_threads());

    // Opt-in bounded-restart Flexible GCRO-DR (Parks et al. 2006; Carvalho et al. 2011):
    // each cycle is strictly bounded under kMaxGcroDrKrylovBytes (128 MiB), accounting for
    // Krylov bases V/Z/U, orthogonalizer & cross-dot scratch, dense Hessenberg & harmonic Ritz
    // workspace, and caller-preallocated nthreads-scaled worker scratch. Fails closed if even
    // the minimum-width (m = 1) allocation exceeds 128 MiB.
    const GcroDrBudget budget =
        compute_gcrodr_budget(N, restart, flexible, static_cast<std::size_t>(nthreads));
    if (!budget.fits_budget || budget.m_mem_cap < 1) {
        throw std::runtime_error(
            "solve_gcrodr: minimum-width (m=1) Krylov allocation exceeds 128 MiB budget");
    }
    const int m_mem_cap = budget.m_mem_cap;
    const int m_init = std::max(1, std::min(restart, m_mem_cap));
    const int k_max = std::min(budget.k_recycle, std::max(0, m_mem_cap - 1));
    const std::size_t m_sum =
        checked_add_size(static_cast<std::size_t>(m_init), static_cast<std::size_t>(k_max));
    const int m_total = static_cast<int>(
        std::max<std::size_t>(1, std::min({m_sum, static_cast<std::size_t>(max_iter),
                                           static_cast<std::size_t>(m_mem_cap)})));
    const int v_max_cols =
        static_cast<int>(checked_add_size(static_cast<std::size_t>(m_total), k_max > 0 ? 1 : 0));

    std::vector<double> z(N);
    std::vector<double> dx(N);
    std::vector<double> u_tmp(N);
    AlignedPtr w_buf = alloc_aligned_doubles(N);
    double* w = w_buf.get();

    BasisOrthogonalizer orthogonalizer(N, op.num_threads(), /*reorth_tol=*/0.1);
    orthogonalizer.preallocate(m_total, flexible ? k_max : 0);
    const std::ptrdiff_t nblk =
        static_cast<std::ptrdiff_t>((N + kBasisTileSize - 1) / kBasisTileSize);

    const int slab_cols = flexible ? m_init : 1;
    SlabBasis V(N, slab_cols, v_max_cols);
    FloatBasis Z(N, m_init, m_total);
    SlabBasis U(N, std::max(1, k_max), std::max(1, k_max));
    int k_cur = 0;

    // Checked maximum upfront preallocation for caller-owned recycling scratch buffers so
    // vectors never grow or hold concurrent old/new buffers across cycles or inside OpenMP.
    std::vector<double> cross_partial;
    std::vector<double> worker_scratch;
    if (flexible && k_max > 0) {
        const std::size_t k_max_sz = static_cast<std::size_t>(k_max);
        const std::size_t max_cross_per_blk =
            checked_mul_size(checked_add_size(static_cast<std::size_t>(m_total), 2), k_max_sz);
        cross_partial.assign(checked_mul_size(max_cross_per_blk, static_cast<std::size_t>(nblk)),
                             0.0);
        const std::size_t max_worker_elems =
            checked_mul_size(static_cast<std::size_t>(std::max(1, nthreads)),
                             checked_mul_size(k_max_sz, kBasisTileSize));
        worker_scratch.assign(max_worker_elems, 0.0);
    }

    const std::size_t m_total_sz = static_cast<std::size_t>(m_total);
    std::vector<std::vector<double>> H;
    std::vector<std::vector<double>> H_raw;
    std::vector<std::vector<double>> B_cols;
    H.reserve(m_total_sz);
    if (k_max > 0) {
        H_raw.reserve(m_total_sz);
        B_cols.reserve(m_total_sz);
    }
    std::vector<double> ortho_col(checked_add_size(m_total_sz, 1), 0.0);
    std::vector<double> cs;
    std::vector<double> sn;
    std::vector<double> g;
    std::vector<double> y_sol;
    cs.reserve(m_total_sz);
    sn.reserve(m_total_sz);
    g.reserve(checked_add_size(m_total_sz, 1));
    y_sol.reserve(m_total_sz);

    int total_iter = 0;
    int matvecs = 0;
    const std::size_t pi0_off = static_cast<std::size_t>(3 * grid.nlev) * grid.nmodes;
    const double pin_rate = op.steady_pi0_pinning_rate();
    double phys_abs_res = use_unscaled ? b_norm : b_sc_norm;
    double phys_rel_res = 1.0;
    double pinned_abs_res = use_unscaled ? b_norm : b_sc_norm;
    double pinned_rel_res = 1.0;
    double beta = b_sc_norm;

    while (total_iter < max_iter && beta > 0.0 && std::isfinite(beta)) {
        if (k_cur > 0) {
            const double max_orth_err = orthogonalizer.init_recycled(V, k_cur);
            if (!std::isfinite(max_orth_err) || max_orth_err > 1e-6) {
                k_cur = 0;
            }
        }
        if (k_cur > 0) {
            std::vector<double> c_def(static_cast<std::size_t>(k_cur), 0.0);
            beta = orthogonalizer.deflate(V, k_cur, r.data(), c_def.data());
            axpy_basis_tiled(U, c_def.data(), k_cur, 1.0, x_spec, N, op.num_threads());
            if (!std::isfinite(beta) || beta <= 0.0) {
                eval_physical_and_pinned_residuals(
                    eq, op, x_spec, b.data(), b_norm, b_sc_norm, use_unscaled, pi0_off, pin_rate, w,
                    use_unscaled ? u_tmp.data() : w, N, matvecs, phys_abs_res, phys_rel_res,
                    pinned_abs_res, pinned_rel_res);
                if (pinned_rel_res <= tol || !std::isfinite(pinned_rel_res) ||
                    total_iter == max_iter) {
                    break;
                }
                if (use_unscaled) eq.scale(u_tmp.data(), w, N);
                std::copy_n(w, N, r.data());
                beta = use_unscaled ? norm2(r.data(), N) : pinned_abs_res;
                k_cur = 0;
                continue;
            }
        }

        double* v0 = V.ensure_col(k_cur);
        for (std::size_t i = 0; i < N; ++i)
            v0[i] = r[i] / beta;

        const int p_max = std::max(1, std::min({m_init, m_total - k_cur, max_iter - total_iter}));

        H.clear();
        H_raw.clear();
        B_cols.clear();
        cs.clear();
        sn.clear();
        g.assign(1, beta);

        int j = 0;
        while (j < p_max && total_iter < max_iter) {
            const double* vj = V.col(k_cur + j);
            eq.unscale(vj, u_tmp.data(), N);
            op.apply_preconditioner(u_tmp.data(), z.data());
            if (flexible) {
                float* zj = Z.ensure_col(j);
                double* zd = z.data();
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 16384)
                for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(N); ++i) {
                    zj[i] = static_cast<float>(zd[i]);
                    zd[i] = zj[i];
                }
            }
            op.apply_steady(z.data(), u_tmp.data());
            eq.scale(u_tmp.data(), w, N);
            ++matvecs;
            ++total_iter;

            const double h_next = orthogonalizer.step(V, k_cur + j, w, ortho_col.data());

            if (k_cur > 0) {
                B_cols.emplace_back(ortho_col.begin(),
                                    ortho_col.begin() + static_cast<std::ptrdiff_t>(k_cur));
            }
            H.emplace_back(checked_add_size(static_cast<std::size_t>(j), 2), 0.0);
            double* h_col = H[static_cast<std::size_t>(j)].data();
            for (int i = 0; i <= j; ++i) {
                h_col[i] = ortho_col[static_cast<std::size_t>(k_cur + i)];
            }
            h_col[j + 1] = h_next;
            if (k_max > 0) {
                H_raw.emplace_back(h_col, h_col + static_cast<std::ptrdiff_t>(j) + 2);
            }

            for (int i = 0; i < j; ++i) {
                const double h1 = h_col[i];
                const double h2 = h_col[i + 1];
                h_col[i] = cs[i] * h1 + sn[i] * h2;
                h_col[i + 1] = -sn[i] * h1 + cs[i] * h2;
            }

            const double hj = h_col[j];
            const double hj1 = h_col[j + 1];
            const double denom = std::hypot(hj, hj1);
            double cj = 1.0, sj = 0.0;
            if (denom > 0.0) {
                cj = hj / denom;
                sj = hj1 / denom;
            }
            cs.push_back(cj);
            sn.push_back(sj);
            h_col[j] = cj * hj + sj * hj1;
            h_col[j + 1] = 0.0;

            const double gj = g[static_cast<std::size_t>(j)];
            g[static_cast<std::size_t>(j)] = cj * gj;
            g.push_back(-sj * gj);

            ++j;
            if (!std::isfinite(g[static_cast<std::size_t>(j)]) || !std::isfinite(h_next) ||
                !std::isfinite(denom) ||
                std::abs(g[static_cast<std::size_t>(j)]) / b_sc_norm <= inner_trigger_tol) {
                break;
            }

            if (total_iter < max_iter && (j < p_max || (j == p_max && flexible && k_max > 0))) {
                orthogonalizer.store_next(w, h_next, V.ensure_col(k_cur + j));
            }
        }

        y_sol.assign(static_cast<std::size_t>(j), 0.0);
        for (int i = j - 1; i >= 0; --i) {
            double s = g[static_cast<std::size_t>(i)];
            for (int k = i + 1; k < j; ++k) {
                s -= H[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] *
                     y_sol[static_cast<std::size_t>(k)];
            }
            const double diag = H[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)];
            y_sol[static_cast<std::size_t>(i)] = (std::abs(diag) > 1e-300) ? (s / diag) : 0.0;
        }

        if (flexible) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 4096)
            for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
                const std::size_t b0 = static_cast<std::size_t>(blk) * kBasisTileSize;
                const std::size_t len = std::min(kBasisTileSize, N - b0);
                Z.combine_tile(y_sol.data(), j, b0, len, dx.data() + b0);
            }
        } else if (j == 1 && k_cur == 0) {
            for (std::size_t i = 0; i < N; ++i)
                dx[i] = y_sol[0] * z[i];
        } else {
            std::fill(z.begin(), z.end(), 0.0);
            for (int i = 0; i < j; ++i) {
                axpy(y_sol[static_cast<std::size_t>(i)], V.col(k_cur + i), z.data(), N);
            }
            eq.unscale(z.data(), u_tmp.data(), N);
            op.apply_preconditioner(u_tmp.data(), dx.data());
        }
        std::vector<double> by(static_cast<std::size_t>(k_cur), 0.0);
        if (k_cur > 0) {
            for (int col = 0; col < j; ++col) {
                const double yc = y_sol[static_cast<std::size_t>(col)];
                const auto& bcol = B_cols[static_cast<std::size_t>(col)];
                for (int q = 0; q < k_cur; ++q) {
                    by[static_cast<std::size_t>(q)] += bcol[static_cast<std::size_t>(q)] * yc;
                }
            }
            axpy_basis_tiled(U, by.data(), k_cur, -1.0, dx.data(), N, op.num_threads());
        }
        axpy(1.0, dx.data(), x_spec, N);

        eval_physical_and_pinned_residuals(
            eq, op, x_spec, b.data(), b_norm, b_sc_norm, use_unscaled, pi0_off, pin_rate, w,
            use_unscaled ? u_tmp.data() : w, N, matvecs, phys_abs_res, phys_rel_res, pinned_abs_res,
            pinned_rel_res);
        if (pinned_rel_res <= tol || !std::isfinite(pinned_rel_res) || total_iter == max_iter) {
            break;
        }
        if (use_unscaled) eq.scale(u_tmp.data(), w, N);
        const double true_sc_res = use_unscaled ? norm2(w, N) : pinned_abs_res;
        const double givens_sc_res = std::abs(g[static_cast<std::size_t>(j)]);

        const bool basis_drifted =
            (k_cur > 0) && (true_sc_res > 10.0 * std::max(givens_sc_res, 1e-12 * b_sc_norm));

        if (basis_drifted) {
            k_cur = 0;
        } else if (flexible && k_max > 0 && j == p_max && k_cur + j >= 2) {
            const int m_cur = k_cur + j;
            const int mp1 = m_cur + 1;
            const std::size_t m_cur_sz = static_cast<std::size_t>(m_cur);
            const std::size_t mp1_sz = checked_add_size(m_cur_sz, 1);
            const std::size_t gm_elems = checked_mul_size(mp1_sz, m_cur_sz);
            std::vector<double> d_scale(static_cast<std::size_t>(k_cur), 1.0);
            std::vector<double> G_m(gm_elems, 0.0);
            std::vector<double> M_m(gm_elems, 0.0);

            if (k_cur > 0) {
                std::vector<double> cross_dots;
                std::vector<double> ut_norms;
                compute_basis_cross_dots(V, mp1, Z, m_total - k_cur, k_cur, N, cross_partial,
                                         cross_dots, ut_norms, op.num_threads());
                for (int c = 0; c < k_cur; ++c) {
                    const double nrm = ut_norms[static_cast<std::size_t>(c)];
                    d_scale[static_cast<std::size_t>(c)] =
                        (nrm > 1e-300 && std::isfinite(nrm)) ? (1.0 / nrm) : 1.0;
                    G_m[static_cast<std::size_t>(c) * m_cur_sz + static_cast<std::size_t>(c)] =
                        d_scale[static_cast<std::size_t>(c)];
                }
                for (int r_idx = 0; r_idx < mp1; ++r_idx) {
                    for (int c = 0; c < k_cur; ++c) {
                        M_m[static_cast<std::size_t>(r_idx) * m_cur_sz +
                            static_cast<std::size_t>(c)] =
                            cross_dots[static_cast<std::size_t>(r_idx) *
                                           static_cast<std::size_t>(k_cur) +
                                       static_cast<std::size_t>(c)] *
                            d_scale[static_cast<std::size_t>(c)];
                    }
                }
            }
            for (int col = 0; col < j; ++col) {
                const int gc = k_cur + col;
                if (k_cur > 0) {
                    const auto& bcol = B_cols[static_cast<std::size_t>(col)];
                    for (int q = 0; q < k_cur; ++q) {
                        G_m[static_cast<std::size_t>(q) * m_cur_sz + static_cast<std::size_t>(gc)] =
                            bcol[static_cast<std::size_t>(q)];
                    }
                }
                const auto& hraw = H_raw[static_cast<std::size_t>(col)];
                for (int r_idx = 0; r_idx <= col + 1; ++r_idx) {
                    G_m[static_cast<std::size_t>(k_cur + r_idx) * m_cur_sz +
                        static_cast<std::size_t>(gc)] = hraw[static_cast<std::size_t>(r_idx)];
                }
                M_m[static_cast<std::size_t>(gc) * m_cur_sz + static_cast<std::size_t>(gc)] = 1.0;
            }

            const HarmonicRitzResult hr = compute_harmonic_ritz_recycle(G_m, M_m, m_cur, k_max);
            bool recycle_ok = (hr.k_actual > 0);
            std::vector<double> S_eff;
            if (recycle_ok) {
                S_eff = hr.S_new;
                double seff_max = 0.0;
                for (int r_idx = 0; r_idx < m_cur; ++r_idx) {
                    const double ds =
                        (r_idx < k_cur) ? d_scale[static_cast<std::size_t>(r_idx)] : 1.0;
                    for (int c = 0; c < hr.k_actual; ++c) {
                        double& entry = S_eff[static_cast<std::size_t>(r_idx) *
                                                  static_cast<std::size_t>(hr.k_actual) +
                                              static_cast<std::size_t>(c)];
                        entry *= ds;
                        if (!std::isfinite(entry)) {
                            recycle_ok = false;
                        } else {
                            seff_max = std::max(seff_max, std::abs(entry));
                        }
                    }
                }
                if (seff_max > 1e4) {
                    recycle_ok = false;
                }
            }
            if (recycle_ok) {
                update_gcrodr_bases(V, Z, U, m_total, k_cur, j, hr.k_actual, hr.Q_new, S_eff, N,
                                    nthreads, worker_scratch);
                k_cur = hr.k_actual;
            } else {
                k_cur = 0;
            }
        }

        std::copy_n(w, N, r.data());
        beta = true_sc_res;
    }

    const int pinned_converged = (std::isfinite(pinned_rel_res) && pinned_rel_res <= tol) ? 1 : 0;
    const int phys_converged = (std::isfinite(phys_rel_res) && phys_rel_res <= tol) ? 1 : 0;

    const auto t1 = std::chrono::steady_clock::now();
    fill_solve_info(info, phys_converged, total_iter, matvecs, phys_rel_res, phys_abs_res,
                    std::chrono::duration<double>(t1 - t0).count(), pinned_converged,
                    pinned_rel_res, pinned_abs_res);
}

void solve_gcrodr_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                     double* x_spec, double tol, int max_iter, int restart,
                     OpenLBMSolveInfoEx* info) {
    solve_gcrodr_ex(grid, op, f_spec, x_spec, tol, max_iter, restart, info, OPENLBM_NORM_UNSCALED);
}

void solve_bicgstab_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                       double* x_spec, double tol, int max_iter, OpenLBMSolveInfoEx* info,
                       int residual_norm) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t N = static_cast<std::size_t>(grid.state_size);

    if (!std::isfinite(tol)) {
        throw std::invalid_argument("solve_bicgstab: tol must be finite");
    }
    if (residual_norm != OPENLBM_NORM_ENERGY_SCALED && residual_norm != OPENLBM_NORM_UNSCALED) {
        throw std::invalid_argument("solve_bicgstab: invalid residual_norm");
    }
    const bool use_unscaled = (residual_norm == OPENLBM_NORM_UNSCALED);
    if (tol <= 0.0) tol = 1e-8;
    if (max_iter <= 0) max_iter = 200;

    std::fill(x_spec, x_spec + N, 0.0);
    const EquationScale eq(grid, op);
    std::vector<double> b(N);
    std::vector<double> r(N);
    double b_norm = 0.0;
    double b_sc_norm = 0.0;
    const KrylovRhsStatus rhs_status =
        init_krylov_rhs(f_spec, eq, N, b.data(), r.data(), b_norm, b_sc_norm);
    if (rhs_status == KrylovRhsStatus::ZeroForcing) {
        fill_solve_info(info, 1, 0, 0, 0.0, 0.0, 0.0, 1, 0.0, 0.0);
        return;
    }
    if (rhs_status == KrylovRhsStatus::InvalidRhs) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double abs_rhs = use_unscaled ? b_norm : b_sc_norm;
        fill_solve_info(info, 0, 0, 0, nan, abs_rhs, 0.0, 0, nan, abs_rhs);
        return;
    }

    const double trigger_tol = use_unscaled ? (tol * 0.05) : tol;

    // Normalize Krylov residuals by b_sc_norm so dot products stay O(1) even for
    // tiny forcing magnitudes whose squared norm would otherwise underflow.
    for (double& value : r)
        value /= b_sc_norm;
    const std::vector<double> r_hat = r;
    std::vector<double> p(N, 0.0);
    std::vector<double> v(N, 0.0);
    std::vector<double> s(N, 0.0);
    std::vector<double> t(N, 0.0);
    std::vector<double> y(N, 0.0);
    std::vector<double> z(N, 0.0);
    std::vector<double> u_tmp(N, 0.0);

    const std::size_t pi0_off =
        static_cast<std::size_t>(3 * grid.nlev) * static_cast<std::size_t>(grid.nmodes);
    const double pin_rate = op.steady_pi0_pinning_rate();

    double rho = 1.0, alpha = 1.0, omega = 1.0;
    int iter = 0;
    int matvecs = 0;
    int pinned_converged = 0;
    double phys_abs_res = use_unscaled ? b_norm : b_sc_norm;
    double phys_rel_res = 1.0;
    double pinned_abs_res = use_unscaled ? b_norm : b_sc_norm;
    double pinned_rel_res = 1.0;

    auto eval_residuals = [&]() {
        eval_physical_and_pinned_residuals(eq, op, x_spec, b.data(), b_norm, b_sc_norm,
                                           use_unscaled, pi0_off, pin_rate, u_tmp.data(),
                                           u_tmp.data(), N, matvecs, phys_abs_res, phys_rel_res,
                                           pinned_abs_res, pinned_rel_res);
    };

    for (int k = 1; k <= max_iter; ++k) {
        iter = k;
        const double rho_new = dot(r_hat.data(), r.data(), N);
        if (std::abs(rho_new) < 1e-300) break;

        if (k == 1) {
            p = r;
        } else {
            const double beta = (rho_new / rho) * (alpha / omega);
            for (std::size_t i = 0; i < N; ++i) {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
        }
        rho = rho_new;

        apply_scaled_precond(eq, op, p.data(), y.data(), v.data(), u_tmp.data(), N, matvecs);

        const double rv = dot(r_hat.data(), v.data(), N);
        if (std::abs(rv) < 1e-300) break;
        alpha = rho / rv;

        for (std::size_t i = 0; i < N; ++i) {
            s[i] = r[i] - alpha * v[i];
        }
        axpy(alpha * b_sc_norm, y.data(), x_spec, N);
        if (norm2(s.data(), N) <= trigger_tol) {
            eval_residuals();
            if (std::isfinite(pinned_rel_res) && pinned_rel_res <= tol) {
                pinned_converged = 1;
                break;
            }
        }

        apply_scaled_precond(eq, op, s.data(), z.data(), t.data(), u_tmp.data(), N, matvecs);

        const double tt = dot(t.data(), t.data(), N);
        if (tt < 1e-300) break;
        omega = dot(t.data(), s.data(), N) / tt;

        const double omega_scaled = omega * b_sc_norm;
        for (std::size_t i = 0; i < N; ++i) {
            x_spec[i] += omega_scaled * z[i];
            r[i] = s[i] - omega * t[i];
        }

        if (norm2(r.data(), N) <= trigger_tol) {
            eval_residuals();
            if (std::isfinite(pinned_rel_res) && pinned_rel_res <= tol) {
                pinned_converged = 1;
                break;
            }
        }
        if (std::abs(omega) < 1e-300) break;
    }

    if (!pinned_converged) {
        eval_residuals();
        if (std::isfinite(pinned_rel_res) && pinned_rel_res <= tol) {
            pinned_converged = 1;
        }
    }
    const int phys_converged = (std::isfinite(phys_rel_res) && phys_rel_res <= tol) ? 1 : 0;

    const auto t1 = std::chrono::steady_clock::now();
    fill_solve_info(info, phys_converged, iter, matvecs, phys_rel_res, phys_abs_res,
                    std::chrono::duration<double>(t1 - t0).count(), pinned_converged,
                    pinned_rel_res, pinned_abs_res);
}

void solve_bicgstab_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                       double* x_spec, double tol, int max_iter, OpenLBMSolveInfoEx* info) {
    solve_bicgstab_ex(grid, op, f_spec, x_spec, tol, max_iter, info, OPENLBM_NORM_UNSCALED);
}

void solve_bicgstab(const Grid& grid, const LinearOperator& op, const double* f_spec,
                    double* x_spec, double tol, int max_iter, OpenLBMSolveInfo* info,
                    int residual_norm) {
    OpenLBMSolveInfoEx full_info{};
    solve_bicgstab_ex(grid, op, f_spec, x_spec, tol, max_iter, info ? &full_info : nullptr,
                      residual_norm);
    detail::copy_solve_info_v1(full_info, info);
}

void solve_bicgstab(const Grid& grid, const LinearOperator& op, const double* f_spec,
                    double* x_spec, double tol, int max_iter, OpenLBMSolveInfo* info) {
    solve_bicgstab(grid, op, f_spec, x_spec, tol, max_iter, info, OPENLBM_NORM_UNSCALED);
}

void compute_residual_diagnostics(const Grid& grid, const LinearOperator& op, const double* f_spec,
                                  const double* x_spec, OpenLBMResidualDiagnostics* diag) {
    if (!diag) return;
    const std::size_t N = static_cast<std::size_t>(grid.state_size);
    const std::size_t K = static_cast<std::size_t>(grid.nlev);
    const std::size_t nm = static_cast<std::size_t>(grid.nmodes);

    const EquationScale eq(grid, op);
    std::vector<double> r(N);
    std::vector<double> r_sc(N);
    std::vector<double> f_sc(N);

    op.apply(x_spec, r.data());
    for (std::size_t i = 0; i < N; ++i)
        r[i] += f_spec[i];

    eq.scale(r.data(), r_sc.data(), N);
    eq.scale(f_spec, f_sc.data(), N);

    bool has_nonzero_f = false;
    for (std::size_t i = 0; i < N; ++i) {
        if (f_spec[i] != 0.0) {
            has_nonzero_f = true;
            break;
        }
    }

    const double f_norm = norm2(f_spec, N);
    const double f_sc_norm = norm2(f_sc.data(), N);

    const double abs_unscaled = norm2(r.data(), N);
    const double abs_scaled = norm2(r_sc.data(), N);

    const std::size_t block3d = K * nm;
    const double abs_vor = norm2(r_sc.data(), block3d);
    const double abs_div = norm2(r_sc.data() + block3d, block3d);
    const double abs_T = norm2(r_sc.data() + 2 * block3d, block3d);
    const double abs_pi = norm2(r_sc.data() + 3 * block3d, nm);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const bool valid_f_sc = std::isfinite(f_sc_norm) && f_sc_norm > 0.0;
    const bool valid_f_raw = std::isfinite(f_norm) && f_norm > 0.0;

    diag->abs_scaled = abs_scaled;
    diag->rel_scaled = valid_f_sc ? (abs_scaled / f_sc_norm) : (has_nonzero_f ? nan : abs_scaled);
    diag->abs_unscaled = abs_unscaled;
    diag->rel_unscaled =
        valid_f_raw ? (abs_unscaled / f_norm) : (has_nonzero_f ? nan : abs_unscaled);

    diag->abs_scaled_vor = abs_vor;
    diag->abs_scaled_div = abs_div;
    diag->abs_scaled_T = abs_T;
    diag->abs_scaled_pi = abs_pi;

    diag->rel_scaled_vor = valid_f_sc ? (abs_vor / f_sc_norm) : (has_nonzero_f ? nan : abs_vor);
    diag->rel_scaled_div = valid_f_sc ? (abs_div / f_sc_norm) : (has_nonzero_f ? nan : abs_div);
    diag->rel_scaled_T = valid_f_sc ? (abs_T / f_sc_norm) : (has_nonzero_f ? nan : abs_T);
    diag->rel_scaled_pi = valid_f_sc ? (abs_pi / f_sc_norm) : (has_nonzero_f ? nan : abs_pi);
}

void integrate_time_ex(const Grid& grid, const LinearOperator& op, const double* x0_spec,
                       const double* f_spec, double dt, int nsteps, int scheme, double* x_out_spec,
                       OpenLBMSolveInfoEx* info) {
    if (!std::isfinite(dt) || dt <= 0.0 || nsteps < 0) {
        throw std::invalid_argument("integrate_time: dt must be finite and > 0, and nsteps >= 0");
    }
    if (scheme != OPENLBM_SCHEME_SEMI_IMPLICIT && scheme != OPENLBM_SCHEME_RK4) {
        throw std::invalid_argument(
            "integrate_time: scheme must be OPENLBM_SCHEME_SEMI_IMPLICIT (0) or "
            "OPENLBM_SCHEME_RK4 (1)");
    }

    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t N = static_cast<std::size_t>(grid.state_size);

    std::vector<double> x;
    if (x0_spec) {
        x.assign(x0_spec, x0_spec + N);
    } else {
        x.resize(N, 0.0);
    }

    // The first stage tendency can also hold the trailing residual. Zero-step
    // calls without diagnostics need no stage buffers.
    std::vector<double> Lx;
    if (nsteps > 0 || info) {
        Lx.resize(N);
    }

    int matvecs = 0;
    if (nsteps > 0 && scheme == OPENLBM_SCHEME_RK4) {
        auto& k1 = Lx;
        std::vector<double> k2(N), k3(N), k4(N), tmp(N);
        for (int step = 0; step < nsteps; ++step) {
            op.apply(x.data(), k1.data());
            if (f_spec) axpy(1.0, f_spec, k1.data(), N);

            for (std::size_t i = 0; i < N; ++i)
                tmp[i] = x[i] + 0.5 * dt * k1[i];
            op.apply(tmp.data(), k2.data());
            if (f_spec) axpy(1.0, f_spec, k2.data(), N);

            for (std::size_t i = 0; i < N; ++i)
                tmp[i] = x[i] + 0.5 * dt * k2[i];
            op.apply(tmp.data(), k3.data());
            if (f_spec) axpy(1.0, f_spec, k3.data(), N);

            for (std::size_t i = 0; i < N; ++i)
                tmp[i] = x[i] + dt * k3[i];
            op.apply(tmp.data(), k4.data());
            if (f_spec) axpy(1.0, f_spec, k4.data(), N);

            const double dt6 = dt / 6.0;
            for (std::size_t i = 0; i < N; ++i) {
                x[i] += dt6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
            matvecs += 4;
        }
    } else if (nsteps > 0) {
        // IMEX Crank-Nicolson (predictor-corrector):
        // Split L = L0 (stiff gravity waves + damping) + L_exp (Coriolis + advection).
        // Track half_dt_L0 = 0.5*dt*L0(x) directly from (I - 0.5*dt*L0) x_sol = rhs
        // as x_sol - rhs to avoid dividing by half_dt (and amplifying cancellation at small dt).
        // After step 0 consumes the initial half_dt_L0, that buffer is reused for L(x_pred)
        // so each step executes two fused O(N) passes instead of four.
        const double half_dt = 0.5 * dt;
        const std::ptrdiff_t N_s = static_cast<std::ptrdiff_t>(N);
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size();
        std::vector<double> half_dt_L0(N, 0.0), rhs(N), x_pred(N);
        if (x0_spec) {
            op.apply_linear_gw(x.data(), half_dt_L0.data());
#pragma omp parallel for num_threads(nthreads) schedule(static) if (N >= 4096)
            for (std::ptrdiff_t i = 0; i < N_s; ++i) {
                half_dt_L0[static_cast<std::size_t>(i)] *= half_dt;
            }
        }
        for (int step = 0; step < nsteps; ++step) {
            op.apply(x.data(), Lx.data());
            ++matvecs;

            // Predictor: (I - 0.5*dt*L0) x_pred = x + dt*(L_exp(x) + f) + 0.5*dt*L0(x)
            //                                   = x + dt*(L(x) + f) - 0.5*dt*L0(x)
            // For step > 0, fuse algebraic recovery h0 = x - rhs (from the previous step's
            // corrector solve) directly into forming the predictor RHS.
            if (step == 0) {
                if (f_spec) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (N >= 4096)
                    for (std::ptrdiff_t i = 0; i < N_s; ++i) {
                        const std::size_t iu = static_cast<std::size_t>(i);
                        rhs[iu] = x[iu] + dt * (Lx[iu] + f_spec[iu]) - half_dt_L0[iu];
                    }
                } else {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (N >= 4096)
                    for (std::ptrdiff_t i = 0; i < N_s; ++i) {
                        const std::size_t iu = static_cast<std::size_t>(i);
                        rhs[iu] = x[iu] + dt * Lx[iu] - half_dt_L0[iu];
                    }
                }
            } else {
                if (f_spec) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (N >= 4096)
                    for (std::ptrdiff_t i = 0; i < N_s; ++i) {
                        const std::size_t iu = static_cast<std::size_t>(i);
                        const double h0 = x[iu] - rhs[iu];
                        rhs[iu] = x[iu] + dt * (Lx[iu] + f_spec[iu]) - h0;
                    }
                } else {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (N >= 4096)
                    for (std::ptrdiff_t i = 0; i < N_s; ++i) {
                        const std::size_t iu = static_cast<std::size_t>(i);
                        const double h0 = x[iu] - rhs[iu];
                        rhs[iu] = x[iu] + dt * Lx[iu] - h0;
                    }
                }
            }
            op.solve_imex_step(half_dt, rhs.data(), x_pred.data());

            // Corrector: (I - 0.5*dt*L0) x_{n+1} = x + 0.5*dt*(L_exp(x) + L_exp(x_pred)) + dt*f +
            // 0.5*dt*L0(x)
            //                                    = x + 0.5*dt*(L(x) + L(x_pred)) + dt*f -
            //                                    0.5*dt*L0(x_pred)
            // Keep predictor rhs intact for fused recovery h0 = x_pred - rhs; reuse half_dt_L0
            // to hold L(x_pred).
            op.apply(x_pred.data(), half_dt_L0.data());
            ++matvecs;

            if (f_spec) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (N >= 4096)
                for (std::ptrdiff_t i = 0; i < N_s; ++i) {
                    const std::size_t iu = static_cast<std::size_t>(i);
                    const double h0 = x_pred[iu] - rhs[iu];
                    rhs[iu] = x[iu] + half_dt * (Lx[iu] + half_dt_L0[iu]) + dt * f_spec[iu] - h0;
                }
            } else {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (N >= 4096)
                for (std::ptrdiff_t i = 0; i < N_s; ++i) {
                    const std::size_t iu = static_cast<std::size_t>(i);
                    const double h0 = x_pred[iu] - rhs[iu];
                    rhs[iu] = x[iu] + half_dt * (Lx[iu] + half_dt_L0[iu]) - h0;
                }
            }
            op.solve_imex_step(half_dt, rhs.data(), x.data());
        }
    }

    std::copy(x.begin(), x.end(), x_out_spec);

    // Trailing tendency residual uses the raw (unscaled) Euclidean 2-norm ||L(x) + f||_2
    // (and ||L(x) + f||_2 / ||f||_2 when ||f||_2 > 0; otherwise rel_res = abs_res = ||L(x)||_2).
    // Evaluating whenever info != nullptr keeps f_spec == nullptr (unforced) consistent with
    // explicit zero forcing and direct operator evaluation L(x).
    double abs_res = 0.0;
    double rel_res = 0.0;
    if (info) {
        op.apply(x.data(), Lx.data());
        ++matvecs;
        if (f_spec) {
            for (std::size_t i = 0; i < N; ++i)
                Lx[i] += f_spec[i];
        }
        abs_res = norm2(Lx.data(), N);
        const double fn = f_spec ? norm2(f_spec, N) : 0.0;
        rel_res = (fn > 0.0) ? (abs_res / fn) : abs_res;
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (info) {
        bool all_finite = std::isfinite(abs_res) && std::isfinite(rel_res);
        if (all_finite) {
            for (std::size_t i = 0; i < N; ++i) {
                if (!std::isfinite(x[i])) {
                    all_finite = false;
                    break;
                }
            }
        }
        const int conv = all_finite ? 1 : 0;
        fill_solve_info(info, conv, nsteps, matvecs, rel_res, abs_res,
                        std::chrono::duration<double>(t1 - t0).count(), conv, rel_res, abs_res);
    }
}

void integrate_time(const Grid& grid, const LinearOperator& op, const double* x0_spec,
                    const double* f_spec, double dt, int nsteps, int scheme, double* x_out_spec,
                    OpenLBMSolveInfo* info) {
    OpenLBMSolveInfoEx full_info{};
    integrate_time_ex(grid, op, x0_spec, f_spec, dt, nsteps, scheme, x_out_spec,
                      info ? &full_info : nullptr);
    detail::copy_solve_info_v1(full_info, info);
}

} // namespace openlbm
