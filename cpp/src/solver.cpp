#include "openlbm/solver.hpp"
#include "harmonic_ritz.hpp"
#include "krylov_workspace.hpp"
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

namespace detail {
struct KrylovWorkspaceAccess {
    static KrylovWorkspacePool& pool(const LinearOperator& op) {
        std::lock_guard<std::mutex> lock(op.scratch_pool_mutex_);
        if (!op.krylov_pool_) {
            op.krylov_pool_ = std::make_shared<KrylovWorkspacePool>();
        }
        return *op.krylov_pool_;
    }
};
} // namespace detail

namespace {

using detail::AlignedPtr;
using detail::alloc_aligned_doubles;
using detail::compute_gcrodr_budget;
using detail::compute_gmres_budget;
using detail::compute_gmres_lowmem_budget;
using detail::DenseMatrix;
using detail::FloatBasis;
using detail::FloatSlabBasis;
using detail::gcrodr_recycle_depth;
using detail::GcroDrBudget;
using detail::GmresBudget;
using detail::HarmonicRitzResult;
using detail::kArnoldiBlockSize;
using detail::kBasisTileSize;
using detail::kCacheLineBytes;
using detail::kMaxGcroDrKrylovBytes;
using detail::KrylovWorkspace;
using detail::KrylovWorkspaceAccess;
using detail::KrylovWorkspaceLease;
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

constexpr int kArnoldiBlockThreshold = 8;
constexpr std::size_t kArnoldiBlockMinN = 16384;
constexpr double kFloatBasisRefreshRatio = 1e-6;
constexpr double kReorthRatio = 0.5;

inline float safe_unit_to_float(double val) noexcept {
    constexpr double kMinNormal = static_cast<double>(std::numeric_limits<float>::min());
    if (!std::isfinite(val)) return 0.0f;
    if (std::abs(val) < kMinNormal) return 0.0f;
    return static_cast<float>(val);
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

// out[q] = V[q]^T w over one tile, four basis columns at a time.
inline void dot_basis_tile_single(const SlabBasis& V, int count, const double* OPENLBM_RESTRICT w,
                                  std::size_t b, std::size_t len,
                                  double* OPENLBM_RESTRICT out) noexcept {
    w = std::assume_aligned<kCacheLineBytes>(w);
    int q = 0;
    for (; q + 4 <= count; q += 4) {
        const double* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
        const double* OPENLBM_RESTRICT v1 = std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
        const double* OPENLBM_RESTRICT v2 = std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
        const double* OPENLBM_RESTRICT v3 = std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0, s1, s2, s3)
#endif
        for (std::size_t t = 0; t < len; ++t) {
            const double wt = w[t];
            s0 += v0[t] * wt;
            s1 += v1[t] * wt;
            s2 += v2[t] * wt;
            s3 += v3[t] * wt;
        }
        out[q] = s0;
        out[q + 1] = s1;
        out[q + 2] = s2;
        out[q + 3] = s3;
    }
    for (; q < count; ++q) {
        const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
        double s = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s)
#endif
        for (std::size_t t = 0; t < len; ++t) {
            s += vq[t] * w[t];
        }
        out[q] = s;
    }
}

// Single-precision 64-byte aligned column store on top of FloatSlabBasis for GMRES / low-memory
// GMRES.
class GmresFloatBasis {
public:
    GmresFloatBasis(std::size_t n, int requested_slab_cols, int max_cols)
        : store_(n, requested_slab_cols, max_cols) {}

    float* ensure_col(int j) { return store_.ensure_col(j); }
    const float* col(int j) const noexcept { return store_.col(j); }

    // out[0..len) = sum_{i < count} c[i] * column_i[b .. b + len), accumulated in double
    void combine_tile(const double* c, int count, std::size_t b, std::size_t len,
                      double* OPENLBM_RESTRICT out) const noexcept {
        std::fill_n(out, len, 0.0);
        int i = 0;
        for (; i + 4 <= count; i += 4) {
            const float* OPENLBM_RESTRICT z0 =
                std::assume_aligned<kCacheLineBytes>(store_.col(i) + b);
            const float* OPENLBM_RESTRICT z1 =
                std::assume_aligned<kCacheLineBytes>(store_.col(i + 1) + b);
            const float* OPENLBM_RESTRICT z2 =
                std::assume_aligned<kCacheLineBytes>(store_.col(i + 2) + b);
            const float* OPENLBM_RESTRICT z3 =
                std::assume_aligned<kCacheLineBytes>(store_.col(i + 3) + b);
            const double c0 = c[i], c1 = c[i + 1], c2 = c[i + 2], c3 = c[i + 3];
            for (std::size_t t = 0; t < len; ++t) {
                out[t] += c0 * static_cast<double>(z0[t]) + c1 * static_cast<double>(z1[t]) +
                          c2 * static_cast<double>(z2[t]) + c3 * static_cast<double>(z3[t]);
            }
        }
        for (; i < count; ++i) {
            const float* OPENLBM_RESTRICT zi =
                std::assume_aligned<kCacheLineBytes>(store_.col(i) + b);
            const double ci = c[i];
            for (std::size_t t = 0; t < len; ++t)
                out[t] += ci * static_cast<double>(zi[t]);
        }
    }

private:
    FloatSlabBasis store_;
};

// Tile dot products: out[p * count + q] = V[q][b..b+len)^T W[p][b..b+len) in FP64,
// reading each float32 tile of V once across all s vectors.
inline void dot_float_basis_tile_s(const FloatSlabBasis& V, int count, double* const* W, int s,
                                   std::size_t b, std::size_t len,
                                   double* OPENLBM_RESTRICT out) noexcept {
    if (s == 4) {
        const double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
        const double* OPENLBM_RESTRICT w1 = std::assume_aligned<kCacheLineBytes>(W[1] + b);
        const double* OPENLBM_RESTRICT w2 = std::assume_aligned<kCacheLineBytes>(W[2] + b);
        const double* OPENLBM_RESTRICT w3 = std::assume_aligned<kCacheLineBytes>(W[3] + b);
        double* OPENLBM_RESTRICT o0 = out;
        double* OPENLBM_RESTRICT o1 = out + count;
        double* OPENLBM_RESTRICT o2 = out + 2 * count;
        double* OPENLBM_RESTRICT o3 = out + 3 * count;
        for (int q = 0; q < count; ++q) {
            const float* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0, s1, s2, s3)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                const double vd = static_cast<double>(vq[t]);
                s0 += vd * w0[t];
                s1 += vd * w1[t];
                s2 += vd * w2[t];
                s3 += vd * w3[t];
            }
            o0[q] = s0;
            o1[q] = s1;
            o2[q] = s2;
            o3[q] = s3;
        }
        return;
    }

    if (s == 1) {
        const double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
        int q = 0;
        for (; q + 4 <= count; q += 4) {
            const float* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const float* OPENLBM_RESTRICT v1 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
            const float* OPENLBM_RESTRICT v2 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
            const float* OPENLBM_RESTRICT v3 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0, s1, s2, s3)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                const double wt = w0[t];
                s0 += static_cast<double>(v0[t]) * wt;
                s1 += static_cast<double>(v1[t]) * wt;
                s2 += static_cast<double>(v2[t]) * wt;
                s3 += static_cast<double>(v3[t]) * wt;
            }
            out[q] = s0;
            out[q + 1] = s1;
            out[q + 2] = s2;
            out[q + 3] = s3;
        }
        for (; q < count; ++q) {
            const float* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            double s0 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                s0 += static_cast<double>(vq[t]) * w0[t];
            }
            out[q] = s0;
        }
        return;
    }

    // s == 2 or s == 3
    for (int q = 0; q < count; ++q) {
        const float* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
        if (s == 2) {
            const double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
            const double* OPENLBM_RESTRICT w1 = std::assume_aligned<kCacheLineBytes>(W[1] + b);
            double s0 = 0.0, s1 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0, s1)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                const double vd = static_cast<double>(vq[t]);
                s0 += vd * w0[t];
                s1 += vd * w1[t];
            }
            out[q] = s0;
            out[count + q] = s1;
        } else {
            const double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
            const double* OPENLBM_RESTRICT w1 = std::assume_aligned<kCacheLineBytes>(W[1] + b);
            const double* OPENLBM_RESTRICT w2 = std::assume_aligned<kCacheLineBytes>(W[2] + b);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0, s1, s2)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                const double vd = static_cast<double>(vq[t]);
                s0 += vd * w0[t];
                s1 += vd * w1[t];
                s2 += vd * w2[t];
            }
            out[q] = s0;
            out[count + q] = s1;
            out[2 * count + q] = s2;
        }
    }
}

// Tile update: W[p][b..b+len) -= sum_{q < count} C[p * count + q] * V[q][b..b+len) in FP64,
// reading each float32 tile of V once across all s vectors.
inline void update_float_basis_tile_s(const FloatSlabBasis& V, const double* OPENLBM_RESTRICT C,
                                      int count, double* const* W, int s, std::size_t b,
                                      std::size_t len) noexcept {
    if (s == 4) {
        int q = 0;
        for (; q + 4 <= count; q += 4) {
            const float* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const float* OPENLBM_RESTRICT v1 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
            const float* OPENLBM_RESTRICT v2 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
            const float* OPENLBM_RESTRICT v3 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
            for (int p = 0; p < 4; ++p) {
                double* OPENLBM_RESTRICT wp = std::assume_aligned<kCacheLineBytes>(W[p] + b);
                const double* cp =
                    C + static_cast<std::size_t>(p) * static_cast<std::size_t>(count) + q;
                const double c0 = cp[0], c1 = cp[1], c2 = cp[2], c3 = cp[3];
                for (std::size_t t = 0; t < len; ++t) {
                    wp[t] = wp[t] - c0 * static_cast<double>(v0[t]) -
                            c1 * static_cast<double>(v1[t]) - c2 * static_cast<double>(v2[t]) -
                            c3 * static_cast<double>(v3[t]);
                }
            }
        }
        for (; q < count; ++q) {
            const float* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const double cq0 = C[q];
            const double cq1 = C[count + q];
            const double cq2 = C[2 * count + q];
            const double cq3 = C[3 * count + q];
            double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
            double* OPENLBM_RESTRICT w1 = std::assume_aligned<kCacheLineBytes>(W[1] + b);
            double* OPENLBM_RESTRICT w2 = std::assume_aligned<kCacheLineBytes>(W[2] + b);
            double* OPENLBM_RESTRICT w3 = std::assume_aligned<kCacheLineBytes>(W[3] + b);
            for (std::size_t t = 0; t < len; ++t) {
                const double vd = static_cast<double>(vq[t]);
                w0[t] -= cq0 * vd;
                w1[t] -= cq1 * vd;
                w2[t] -= cq2 * vd;
                w3[t] -= cq3 * vd;
            }
        }
        return;
    }

    if (s == 1) {
        double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
        int q = 0;
        for (; q + 4 <= count; q += 4) {
            const float* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const float* OPENLBM_RESTRICT v1 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
            const float* OPENLBM_RESTRICT v2 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
            const float* OPENLBM_RESTRICT v3 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
            const double c0 = C[q], c1 = C[q + 1], c2 = C[q + 2], c3 = C[q + 3];
            for (std::size_t t = 0; t < len; ++t) {
                w0[t] = w0[t] - c0 * static_cast<double>(v0[t]) - c1 * static_cast<double>(v1[t]) -
                        c2 * static_cast<double>(v2[t]) - c3 * static_cast<double>(v3[t]);
            }
        }
        for (; q < count; ++q) {
            const float* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const double cq = C[q];
            for (std::size_t t = 0; t < len; ++t) {
                w0[t] -= cq * static_cast<double>(vq[t]);
            }
        }
        return;
    }

    // s == 2 or s == 3
    for (int q = 0; q < count; ++q) {
        const float* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
        if (s == 2) {
            double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
            double* OPENLBM_RESTRICT w1 = std::assume_aligned<kCacheLineBytes>(W[1] + b);
            const double cq0 = C[q], cq1 = C[count + q];
            for (std::size_t t = 0; t < len; ++t) {
                const double vd = static_cast<double>(vq[t]);
                w0[t] -= cq0 * vd;
                w1[t] -= cq1 * vd;
            }
        } else {
            double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
            double* OPENLBM_RESTRICT w1 = std::assume_aligned<kCacheLineBytes>(W[1] + b);
            double* OPENLBM_RESTRICT w2 = std::assume_aligned<kCacheLineBytes>(W[2] + b);
            const double cq0 = C[q], cq1 = C[count + q], cq2 = C[2 * count + q];
            for (std::size_t t = 0; t < len; ++t) {
                const double vd = static_cast<double>(vq[t]);
                w0[t] -= cq0 * vd;
                w1[t] -= cq1 * vd;
                w2[t] -= cq2 * vd;
            }
        }
    }
}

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
    explicit BasisOrthogonalizer(std::size_t n, int num_threads = 0)
        : n_(n), nblk_(static_cast<std::ptrdiff_t>((n + kBasisTileSize - 1) / kBasisTileSize)),
          num_threads_(num_threads), tile_sq0_(static_cast<std::size_t>(nblk_)),
          tile_sq_(static_cast<std::size_t>(nblk_)) {}

    // Preallocate exact-capacity orthogonalization buffers for up to max_cols columns
    // so GCRO-DR never triggers geometric std::vector growth or temporary old/new buffers
    // during Arnoldi steps.
    void reserve_max_cols(int max_cols) {
        if (max_cols <= 0) return;
        const std::size_t max_u = static_cast<std::size_t>(max_cols);
        const std::size_t nblk_u = static_cast<std::size_t>(nblk_);
        const std::size_t partial_elems =
            detail::checked_mul_size(detail::checked_mul_size(2, max_u), nblk_u);
        if (partial_.size() < partial_elems) {
            partial_.resize(partial_elems);
        }
        coef_.reserve(max_u);
        gram_.reserve(max_u);
        if (gram_.size() < max_u) {
            gram_.resize(max_u);
        }
        for (std::size_t p = 0; p < max_u; ++p) {
            gram_[p].reserve(p);
        }
    }

    void reset_orthonormal_prefix(int k) {
        const std::size_t ku = static_cast<std::size_t>(k);
        if (gram_.size() < ku) gram_.resize(ku);
        for (std::size_t p = 0; p < ku; ++p) {
            gram_[p].assign(p, 0.0);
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
        if (partial_.size() < 2 * ncols * static_cast<std::size_t>(nblk_)) {
            // Grow geometrically: j increases by one per call
            partial_.resize(2 * std::max<std::size_t>(64, 2 * ncols) *
                            static_cast<std::size_t>(nblk_));
        }

        double norm0 = 0.0;
        double norm1 = 0.0;
        dots(V, j, w, norm0);
        std::fill_n(h, ncols, 0.0);
        update(V, j, w, h, norm1);
        // Severe cancellation leaves w with few correct digits: orthogonalize it once more
        if (norm1 < 1e-2 * norm0) {
            double unused = 0.0;
            dots(V, j, w, unused);
            update(V, j, w, h, norm1);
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
    std::vector<double> tile_sq0_, tile_sq_;
    std::vector<double> partial_, coef_;
    std::vector<std::vector<double>> gram_; // row p: V[p]^T V[q] for q < p
};

// Blocked s-step orthogonalizer for float32-stored basis V with FP64 accumulation.
// Streaming s=4 vectors at once cuts V reads to 0.5 float32 passes per Arnoldi step
// (2 bytes/elem/step vs 16 bytes/elem/step in FP64 two-pass MGS), with selective DGKS
// reorthogonalization only for columns experiencing cancellation. All reductions sum
// fixed row tiles in ascending order for OpenMP thread-count determinism.
class FloatBasisOrthogonalizer {
public:
    explicit FloatBasisOrthogonalizer(std::size_t n, int num_threads = 0)
        : n_(n), nblk_(static_cast<std::ptrdiff_t>((n + kBasisTileSize - 1) / kBasisTileSize)),
          num_threads_(num_threads),
          tile_sq0_(static_cast<std::size_t>(kArnoldiBlockSize) * static_cast<std::size_t>(nblk_)),
          tile_sq1_(static_cast<std::size_t>(kArnoldiBlockSize) * static_cast<std::size_t>(nblk_)),
          tile_dot_(static_cast<std::size_t>(nblk_)) {}

    // Orthogonalize W[0..s-1] against V[0..count-1] in FP64, writing coefficients
    // C_out[p * count + q] = projection of W[p] onto V[q]. Returns true if severe
    // cancellation occurred in any column (caller may reduce block size for stiff systems).
    bool orthogonalize_block(const FloatSlabBasis& V, int count, double* const* W, int s,
                             std::vector<double>& C_out) {
        const std::size_t ncols = static_cast<std::size_t>(count);
        const std::size_t su = static_cast<std::size_t>(s);
        C_out.assign(su * ncols, 0.0);
        if (count <= 0 || s <= 0) return false;

        ensure_partial_capacity(su * ncols);
        double norm0[kArnoldiBlockSize]{};
        double norm1[kArnoldiBlockSize]{};
        dots_block(V, count, W, s, C_out.data(), norm0);
        update_block(V, count, W, s, C_out.data(), norm1);

        int reorth_idx[kArnoldiBlockSize]{};
        double* W_sub[kArnoldiBlockSize]{};
        int ns = 0;
        bool severe_cancel = false;
        for (int p = 0; p < s; ++p) {
            if (norm0[p] > 0.0 && norm1[p] < kReorthRatio * norm0[p]) {
                reorth_idx[ns] = p;
                W_sub[ns] = W[p];
                ++ns;
                if (norm1[p] < 1e-3 * norm0[p]) {
                    severe_cancel = true;
                }
            }
        }
        if (ns > 0) {
            corr_.assign(static_cast<std::size_t>(ns) * ncols, 0.0);
            double unused[kArnoldiBlockSize]{};
            dots_block(V, count, W_sub, ns, corr_.data(), unused);
            update_block(V, count, W_sub, ns, corr_.data(), unused);
            for (int r = 0; r < ns; ++r) {
                double* dst = C_out.data() + static_cast<std::size_t>(reorth_idx[r]) * ncols;
                const double* src = corr_.data() + static_cast<std::size_t>(r) * ncols;
                for (std::size_t q = 0; q < ncols; ++q) {
                    dst[q] += src[q];
                }
            }
        }
        return severe_cancel;
    }

    double dot_det(const double* a, const double* b) {
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads_);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_ >= 4096)
        for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
            const std::size_t blk_u = static_cast<std::size_t>(blk);
            const std::size_t off = blk_u * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, n_ - off);
            const double* OPENLBM_RESTRICT ap = std::assume_aligned<kCacheLineBytes>(a + off);
            const double* OPENLBM_RESTRICT bp = std::assume_aligned<kCacheLineBytes>(b + off);
            double s = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                s += ap[t] * bp[t];
            }
            tile_dot_[blk_u] = s;
        }
        return sum_vec(tile_dot_.data(), static_cast<std::size_t>(nblk_));
    }

    double dot_float_det(const float* a, const double* b) {
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads_);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_ >= 4096)
        for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
            const std::size_t blk_u = static_cast<std::size_t>(blk);
            const std::size_t off = blk_u * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, n_ - off);
            const float* OPENLBM_RESTRICT ap = std::assume_aligned<kCacheLineBytes>(a + off);
            const double* OPENLBM_RESTRICT bp = std::assume_aligned<kCacheLineBytes>(b + off);
            double s = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                s += static_cast<double>(ap[t]) * bp[t];
            }
            tile_dot_[blk_u] = s;
        }
        return sum_vec(tile_dot_.data(), static_cast<std::size_t>(nblk_));
    }

    double norm_det(const double* a) {
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads_);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_ >= 4096)
        for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
            const std::size_t blk_u = static_cast<std::size_t>(blk);
            const std::size_t off = blk_u * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, n_ - off);
            tile_dot_[blk_u] = norm2_sq_tile(a + off, len);
        }
        const double sq = sum_vec(tile_dot_.data(), static_cast<std::size_t>(nblk_));
        if (sq > 0.0 && std::isfinite(sq)) {
            return std::sqrt(sq);
        }
        return norm2(a, n_);
    }

    void axpy_det(double alpha, const double* x, double* y) const noexcept {
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads_);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_ >= 4096)
        for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
            const std::size_t off = static_cast<std::size_t>(blk) * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, n_ - off);
            const double* OPENLBM_RESTRICT xp = std::assume_aligned<kCacheLineBytes>(x + off);
            double* OPENLBM_RESTRICT yp = std::assume_aligned<kCacheLineBytes>(y + off);
            for (std::size_t t = 0; t < len; ++t) {
                yp[t] += alpha * xp[t];
            }
        }
    }

    void axpy_float(double alpha, const float* x, double* y) const noexcept {
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads_);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_ >= 4096)
        for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
            const std::size_t off = static_cast<std::size_t>(blk) * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, n_ - off);
            const float* OPENLBM_RESTRICT xp = std::assume_aligned<kCacheLineBytes>(x + off);
            double* OPENLBM_RESTRICT yp = std::assume_aligned<kCacheLineBytes>(y + off);
            for (std::size_t t = 0; t < len; ++t) {
                yp[t] += alpha * static_cast<double>(xp[t]);
            }
        }
    }

    void store_next(const double* w, double norm, float* vnext) const noexcept {
        if (!(norm > 0.0) || !std::isfinite(norm)) {
            std::fill_n(vnext, n_, 0.0f);
            return;
        }
        const bool use_inv = (norm >= 1e-300 && norm <= 1e300);
        const double inv = use_inv ? (1.0 / norm) : 0.0;
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads_);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_ >= 4096)
        for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
            const std::size_t off = static_cast<std::size_t>(blk) * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, n_ - off);
            if (use_inv) {
                for (std::size_t t = off; t < off + len; ++t) {
                    vnext[t] = safe_unit_to_float(w[t] * inv);
                }
            } else {
                for (std::size_t t = off; t < off + len; ++t) {
                    vnext[t] = safe_unit_to_float(w[t] / norm);
                }
            }
        }
    }

private:
    void ensure_partial_capacity(std::size_t entries_per_blk) {
        const std::size_t needed = entries_per_blk * static_cast<std::size_t>(nblk_);
        if (partial_.size() < needed) {
            const std::size_t grow_entries = std::max<std::size_t>(256, 2 * entries_per_blk);
            partial_.resize(grow_entries * static_cast<std::size_t>(nblk_));
        }
    }

    void dots_block(const FloatSlabBasis& V, int count, double* const* W, int s, double* C,
                    double* norms) {
        const std::size_t ncols = static_cast<std::size_t>(count);
        const std::size_t stride_blk = static_cast<std::size_t>(s) * ncols;
        const std::size_t nblk_u = static_cast<std::size_t>(nblk_);
        double* partial = partial_.data();
        double* sq0 = tile_sq0_.data();
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads_);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && n_ >= 4096)
        {
#pragma omp for schedule(static)
            for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
                const std::size_t blk_u = static_cast<std::size_t>(blk);
                const std::size_t b = blk_u * kBasisTileSize;
                const std::size_t len = std::min(kBasisTileSize, n_ - b);
                double* out = partial + stride_blk * blk_u;
                dot_float_basis_tile_s(V, count, W, s, b, len, out);
                for (int p = 0; p < s; ++p) {
                    sq0[static_cast<std::size_t>(p) * nblk_u + blk_u] =
                        norm2_sq_tile(W[p] + b, len);
                }
            }
            const std::ptrdiff_t total_c = static_cast<std::ptrdiff_t>(stride_blk);
            constexpr std::ptrdiff_t kChunkC = 64;
            const std::ptrdiff_t nchunks = (total_c + kChunkC - 1) / kChunkC;
#pragma omp for schedule(static)
            for (std::ptrdiff_t ch = 0; ch < nchunks; ++ch) {
                const std::size_t idx0 = static_cast<std::size_t>(ch * kChunkC);
                const std::size_t idx1 =
                    std::min(stride_blk, idx0 + static_cast<std::size_t>(kChunkC));
                for (std::size_t idx = idx0; idx < idx1; ++idx) {
                    C[idx] = 0.0;
                }
                for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
                    const double* src = partial + stride_blk * static_cast<std::size_t>(blk);
                    for (std::size_t idx = idx0; idx < idx1; ++idx) {
                        C[idx] += src[idx];
                    }
                }
            }
        }
        for (int p = 0; p < s; ++p) {
            const double sq = sum_vec(sq0 + static_cast<std::size_t>(p) * nblk_u, nblk_u);
            norms[p] = (sq > 0.0 && std::isfinite(sq)) ? std::sqrt(sq) : norm2(W[p], n_);
        }
    }

    void update_block(const FloatSlabBasis& V, int count, double* const* W, int s, const double* C,
                      double* norms) {
        const std::size_t nblk_u = static_cast<std::size_t>(nblk_);
        double* sq1 = tile_sq1_.data();
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads_);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_ >= 4096)
        for (std::ptrdiff_t blk = 0; blk < nblk_; ++blk) {
            const std::size_t blk_u = static_cast<std::size_t>(blk);
            const std::size_t b = blk_u * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, n_ - b);
            update_float_basis_tile_s(V, C, count, W, s, b, len);
            for (int p = 0; p < s; ++p) {
                sq1[static_cast<std::size_t>(p) * nblk_u + blk_u] = norm2_sq_tile(W[p] + b, len);
            }
        }
        for (int p = 0; p < s; ++p) {
            const double sq = sum_vec(sq1 + static_cast<std::size_t>(p) * nblk_u, nblk_u);
            norms[p] = (sq > 0.0 && std::isfinite(sq)) ? std::sqrt(sq) : norm2(W[p], n_);
        }
    }

    static double sum_vec(const double* v, std::size_t count) noexcept {
        double s = 0.0;
        for (std::size_t i = 0; i < count; ++i)
            s += v[i];
        return s;
    }

    std::size_t n_;
    std::ptrdiff_t nblk_;
    int num_threads_ = 0;
    std::vector<double> tile_sq0_, tile_sq1_, tile_dot_;
    std::vector<double> partial_, corr_;
};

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

// Project r onto the orthogonal complement of C_k = V[0..k-1] in fixed tile-summation order.
// Accumulates c_out = C_k^T r_orig, updates r <- r - C_k c_out (with one reorthogonalization
// pass on cancellation), and returns ||r||_2 after projection.
// Requires r to be kCacheLineBytes-aligned (satisfied by ws.r_buf / local_r_buf) and all scratch
// vectors to be preallocated to at least the checked maximum capacity (no dynamic growth).
inline double project_out_recycled(const SlabBasis& V, int k, double* r, std::size_t N,
                                   std::ptrdiff_t nblk, int num_threads, std::vector<double>& c_out,
                                   std::vector<double>& c_step, std::vector<double>& partial,
                                   std::vector<double>& tile_sq) {
    const std::size_t ku = static_cast<std::size_t>(k);
    const std::size_t nblk_u = static_cast<std::size_t>(nblk);
    const std::size_t needed_partial = detail::checked_mul_size(ku, nblk_u);
    if (partial.size() < needed_partial || tile_sq.size() < nblk_u || c_out.capacity() < ku ||
        c_step.capacity() < ku) {
        throw std::logic_error("project_out_recycled: preallocated scratch capacity exceeded");
    }
    c_out.assign(ku, 0.0);
    c_step.assign(ku, 0.0);
    auto do_pass = [&](double& norm_before, double& norm_after) {
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && N >= 4096)
        {
#pragma omp for schedule(static)
            for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
                const std::size_t blk_u = static_cast<std::size_t>(blk);
                const std::size_t b = blk_u * kBasisTileSize;
                const std::size_t len = std::min(kBasisTileSize, N - b);
                dot_basis_tile_single(V, k, r + b, b, len, partial.data() + ku * blk_u);
                tile_sq[blk_u] = norm2_sq_tile(r + b, len);
            }
#pragma omp for schedule(static)
            for (std::ptrdiff_t q = 0; q < static_cast<std::ptrdiff_t>(k); ++q) {
                double s = 0.0;
                for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
                    s += partial[ku * static_cast<std::size_t>(blk) + static_cast<std::size_t>(q)];
                }
                c_step[static_cast<std::size_t>(q)] = s;
            }
        }
        double sq0 = 0.0;
        for (std::size_t i = 0; i < nblk_u; ++i)
            sq0 += tile_sq[i];
        norm_before = std::sqrt(sq0);

#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 4096)
        for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
            const std::size_t blk_u = static_cast<std::size_t>(blk);
            const std::size_t b = blk_u * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, N - b);
            update_basis_tile_4way(V, c_step.data(), k, r + b, b, len);
            tile_sq[blk_u] = norm2_sq_tile(r + b, len);
        }
        double sq1 = 0.0;
        for (std::size_t i = 0; i < nblk_u; ++i)
            sq1 += tile_sq[i];
        norm_after = std::sqrt(sq1);
        for (std::size_t q = 0; q < ku; ++q)
            c_out[q] += c_step[q];
    };

    double norm0 = 0.0;
    double norm1 = 0.0;
    do_pass(norm0, norm1);
    if (norm1 < 0.5 * norm0 && norm1 > 0.0) {
        double unused = 0.0;
        do_pass(unused, norm1);
    }
    return norm1;
}

// Compute M_cross = W_{m+1}^T * [V_tilde_k, V_{0..j-1}] ((m+1) x m) in fixed tile-summation order.
inline void build_cross_matrix(const SlabBasis& V, const FloatBasis& V_tilde, int k_old, int j_cur,
                               std::size_t N, std::ptrdiff_t nblk, int num_threads,
                               DenseMatrix& M_cross, std::vector<double>& partial) {
    const int m = k_old + j_cur;
    M_cross = DenseMatrix(m + 1, m, 0.0);
    // Right block: W_{m+1}^T * V_{0..j-1} = [0_{k x j}; I_j; 0_{1 x j}]
    for (int j = 0; j < j_cur; ++j) {
        M_cross(k_old + j, k_old + j) = 1.0;
    }
    if (k_old <= 0) return;

    const std::size_t ku = static_cast<std::size_t>(k_old);
    const std::size_t nblk_u = static_cast<std::size_t>(nblk);
    const std::size_t needed = detail::checked_mul_size(nblk_u, ku);
    if (partial.size() < needed) {
        throw std::logic_error("build_cross_matrix: preallocated scratch capacity exceeded");
    }

    [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads);
    for (int i = 0; i < m + 1; ++i) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 4096)
        for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
            const std::size_t blk_u = static_cast<std::size_t>(blk);
            const std::size_t b = blk_u * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, N - b);
            const double* OPENLBM_RESTRICT vi = std::assume_aligned<kCacheLineBytes>(V.col(i) + b);
            double* dst_row = partial.data() + blk_u * ku;
            int r = 0;
            for (; r + 4 <= k_old; r += 4) {
                const float* OPENLBM_RESTRICT vt0 = V_tilde.col(r) + b;
                const float* OPENLBM_RESTRICT vt1 = V_tilde.col(r + 1) + b;
                const float* OPENLBM_RESTRICT vt2 = V_tilde.col(r + 2) + b;
                const float* OPENLBM_RESTRICT vt3 = V_tilde.col(r + 3) + b;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0, s1, s2, s3)
#endif
                for (std::size_t t = 0; t < len; ++t) {
                    const double vit = vi[t];
                    s0 += vit * static_cast<double>(vt0[t]);
                    s1 += vit * static_cast<double>(vt1[t]);
                    s2 += vit * static_cast<double>(vt2[t]);
                    s3 += vit * static_cast<double>(vt3[t]);
                }
                dst_row[static_cast<std::size_t>(r)] = s0;
                dst_row[static_cast<std::size_t>(r + 1)] = s1;
                dst_row[static_cast<std::size_t>(r + 2)] = s2;
                dst_row[static_cast<std::size_t>(r + 3)] = s3;
            }
            for (; r < k_old; ++r) {
                const float* OPENLBM_RESTRICT vtr = V_tilde.col(r) + b;
                double s = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s)
#endif
                for (std::size_t t = 0; t < len; ++t) {
                    s += vi[t] * static_cast<double>(vtr[t]);
                }
                dst_row[static_cast<std::size_t>(r)] = s;
            }
        }
        for (int r = 0; r < k_old; ++r) {
            double s = 0.0;
            const std::size_t ru = static_cast<std::size_t>(r);
            for (std::size_t blk_u = 0; blk_u < nblk_u; ++blk_u) {
                s += partial[blk_u * ku + ru];
            }
            M_cross(i, r) = s;
        }
    }
}

// Tiled OpenMP in-place update of recycled bases at restart with zero O(N*k) allocations:
//   C_new      = W_{m+1} * Q_C            -> V.col(0..k_new-1)      [FP64]
//   U_new      = Z_hat * P_k              -> Z.col(0..k_new-1)      [FP32]
//   Vtilde_new = [V_tilde, V_arn] * P_k   -> V_tilde.col(0..k_new-1)[FP32]
// Reads each source column once per tile and accumulates 4-way into caller-preallocated
// per-thread output tiles (zero heap allocations inside the OpenMP parallel region).
inline void update_recycled_bases_inplace(SlabBasis& V, FloatBasis& Z, FloatBasis& V_tilde,
                                          int k_old, int j_cur, const HarmonicRitzResult& hr,
                                          std::size_t N, std::ptrdiff_t nblk, int budgeted_nthreads,
                                          std::vector<double>& recycle_scratch) {
    const int m = k_old + j_cur;
    const int k_new = hr.k_eff;
    for (int r = 0; r < k_new; ++r) {
        (void)V_tilde.ensure_col(r);
    }

    const int nthreads = (N >= 4096) ? std::max(1, budgeted_nthreads) : 1;
    const std::size_t slot_elems =
        detail::checked_mul_size(kBasisTileSize, static_cast<std::size_t>(k_new));
    const std::size_t per_thread_elems = detail::checked_mul_size(3, slot_elems);
    const std::size_t total_scratch_elems =
        detail::checked_mul_size(static_cast<std::size_t>(nthreads), per_thread_elems);
    if (recycle_scratch.size() < total_scratch_elems) {
        throw std::logic_error(
            "update_recycled_bases_inplace: preallocated scratch capacity exceeded");
    }
    double* const scratch_base = recycle_scratch.data();

#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && N >= 4096)
    {
#ifdef _OPENMP
        const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
#else
        const std::size_t tid = 0;
#endif
        double* const c_tile = scratch_base + tid * per_thread_elems;
        double* const u_tile = c_tile + slot_elems;
        double* const vt_tile = u_tile + slot_elems;

#pragma omp for schedule(static)
        for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
            const std::size_t blk_u = static_cast<std::size_t>(blk);
            const std::size_t b = blk_u * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, N - b);
            const std::size_t tile_elems = len * static_cast<std::size_t>(k_new);
            std::fill_n(c_tile, tile_elems, 0.0);
            std::fill_n(u_tile, tile_elems, 0.0);
            std::fill_n(vt_tile, tile_elems, 0.0);

            // C_new = V(0..m) * Q_C, and Vtilde_new += V(k_old..m-1) * P_k(k_old..m-1, :)
            for (int i = 0; i <= m; ++i) {
                const double* OPENLBM_RESTRICT vi =
                    std::assume_aligned<kCacheLineBytes>(V.col(i) + b);
                const bool in_varn = (i >= k_old && i < m);
                int r = 0;
                for (; r + 4 <= k_new; r += 4) {
                    const double q0 = hr.Q_C(i, r), q1 = hr.Q_C(i, r + 1), q2 = hr.Q_C(i, r + 2),
                                 q3 = hr.Q_C(i, r + 3);
                    double* OPENLBM_RESTRICT c0 = c_tile + static_cast<std::size_t>(r) * len;
                    double* OPENLBM_RESTRICT c1 = c0 + len;
                    double* OPENLBM_RESTRICT c2 = c1 + len;
                    double* OPENLBM_RESTRICT c3 = c2 + len;
                    if (in_varn) {
                        const double p0 = hr.P_k(i, r), p1 = hr.P_k(i, r + 1),
                                     p2 = hr.P_k(i, r + 2), p3 = hr.P_k(i, r + 3);
                        double* OPENLBM_RESTRICT vt0 = vt_tile + static_cast<std::size_t>(r) * len;
                        double* OPENLBM_RESTRICT vt1 = vt0 + len;
                        double* OPENLBM_RESTRICT vt2 = vt1 + len;
                        double* OPENLBM_RESTRICT vt3 = vt2 + len;
                        for (std::size_t t = 0; t < len; ++t) {
                            const double vit = vi[t];
                            c0[t] += q0 * vit;
                            c1[t] += q1 * vit;
                            c2[t] += q2 * vit;
                            c3[t] += q3 * vit;
                            vt0[t] += p0 * vit;
                            vt1[t] += p1 * vit;
                            vt2[t] += p2 * vit;
                            vt3[t] += p3 * vit;
                        }
                    } else {
                        for (std::size_t t = 0; t < len; ++t) {
                            const double vit = vi[t];
                            c0[t] += q0 * vit;
                            c1[t] += q1 * vit;
                            c2[t] += q2 * vit;
                            c3[t] += q3 * vit;
                        }
                    }
                }
                for (; r < k_new; ++r) {
                    const double qr = hr.Q_C(i, r);
                    double* OPENLBM_RESTRICT cr = c_tile + static_cast<std::size_t>(r) * len;
                    if (in_varn) {
                        const double pr = hr.P_k(i, r);
                        double* OPENLBM_RESTRICT vtr = vt_tile + static_cast<std::size_t>(r) * len;
                        for (std::size_t t = 0; t < len; ++t) {
                            const double vit = vi[t];
                            cr[t] += qr * vit;
                            vtr[t] += pr * vit;
                        }
                    } else {
                        for (std::size_t t = 0; t < len; ++t) {
                            cr[t] += qr * vi[t];
                        }
                    }
                }
            }

            // U_new = Z(0..m-1) * P_k
            for (int i = 0; i < m; ++i) {
                const float* OPENLBM_RESTRICT zi = Z.col(i) + b;
                int r = 0;
                for (; r + 4 <= k_new; r += 4) {
                    const double p0 = hr.P_k(i, r), p1 = hr.P_k(i, r + 1), p2 = hr.P_k(i, r + 2),
                                 p3 = hr.P_k(i, r + 3);
                    double* OPENLBM_RESTRICT u0 = u_tile + static_cast<std::size_t>(r) * len;
                    double* OPENLBM_RESTRICT u1 = u0 + len;
                    double* OPENLBM_RESTRICT u2 = u1 + len;
                    double* OPENLBM_RESTRICT u3 = u2 + len;
                    for (std::size_t t = 0; t < len; ++t) {
                        const double zit = static_cast<double>(zi[t]);
                        u0[t] += p0 * zit;
                        u1[t] += p1 * zit;
                        u2[t] += p2 * zit;
                        u3[t] += p3 * zit;
                    }
                }
                for (; r < k_new; ++r) {
                    const double pr = hr.P_k(i, r);
                    double* OPENLBM_RESTRICT ur = u_tile + static_cast<std::size_t>(r) * len;
                    for (std::size_t t = 0; t < len; ++t) {
                        ur[t] += pr * static_cast<double>(zi[t]);
                    }
                }
            }

            // Vtilde_new += V_tilde(0..k_old-1) * P_k(0..k_old-1, :)
            for (int i = 0; i < k_old; ++i) {
                const float* OPENLBM_RESTRICT vti = V_tilde.col(i) + b;
                int r = 0;
                for (; r + 4 <= k_new; r += 4) {
                    const double p0 = hr.P_k(i, r), p1 = hr.P_k(i, r + 1), p2 = hr.P_k(i, r + 2),
                                 p3 = hr.P_k(i, r + 3);
                    double* OPENLBM_RESTRICT vt0 = vt_tile + static_cast<std::size_t>(r) * len;
                    double* OPENLBM_RESTRICT vt1 = vt0 + len;
                    double* OPENLBM_RESTRICT vt2 = vt1 + len;
                    double* OPENLBM_RESTRICT vt3 = vt2 + len;
                    for (std::size_t t = 0; t < len; ++t) {
                        const double vtit = static_cast<double>(vti[t]);
                        vt0[t] += p0 * vtit;
                        vt1[t] += p1 * vtit;
                        vt2[t] += p2 * vtit;
                        vt3[t] += p3 * vtit;
                    }
                }
                for (; r < k_new; ++r) {
                    const double pr = hr.P_k(i, r);
                    double* OPENLBM_RESTRICT vtr = vt_tile + static_cast<std::size_t>(r) * len;
                    for (std::size_t t = 0; t < len; ++t) {
                        vtr[t] += pr * static_cast<double>(vti[t]);
                    }
                }
            }

            // Write back into the first k_new columns of V, Z, and V_tilde
            for (int r = 0; r < k_new; ++r) {
                const double* cr = c_tile + static_cast<std::size_t>(r) * len;
                const double* ur = u_tile + static_cast<std::size_t>(r) * len;
                const double* vtr = vt_tile + static_cast<std::size_t>(r) * len;
                double* OPENLBM_RESTRICT vr_dst = V.col(r) + b;
                float* OPENLBM_RESTRICT zr_dst = Z.col(r) + b;
                float* OPENLBM_RESTRICT vtr_dst = V_tilde.col(r) + b;
                for (std::size_t t = 0; t < len; ++t) {
                    vr_dst[t] = cr[t];
                    zr_dst[t] = static_cast<float>(ur[t]);
                    vtr_dst[t] = static_cast<float>(vtr[t]);
                }
            }
        }
    }
}

} // namespace

void solve_gmres_impl(const Grid& grid, const LinearOperator& op, const double* f_spec,
                      double* x_spec, double tol, int max_iter, int restart,
                      OpenLBMSolveInfoEx* info, int residual_norm, bool low_memory) {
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
    const bool use_float_basis = low_memory && flexible;

    // Memory-bounded maximum subspace and LGMRES(m, k_aug) augmentation depth (Baker, Jessup &
    // Manteuffel 2005): default mode budgets FP64 V, FP32 Z (when flexible), retained
    // (Z_aug, W_aug) pairs, quadratic H and Gram matrices, and orthogonalizer partial_ workspace
    // under kMaxKrylovBytes (640 MiB); opt-in low-memory mode budgets FP32 V, FP32 Z, blocked
    // FP64 scratch, retained (Z_aug, W_aug) pairs, H, and FloatBasisOrthogonalizer workspace
    // under kMaxLowMemKrylovBytes (256 MiB). Neither ever exceeds the Krylov dimension N.
    const GmresBudget budget = low_memory ? compute_gmres_lowmem_budget(N, restart, flexible)
                                          : compute_gmres_budget(N, restart, flexible);
    const int m_mem_cap = budget.m_mem_cap;
    const int m_init = std::max(1, std::min(restart, m_mem_cap));
    const int m_cap = std::max(1, std::min(max_iter, m_mem_cap));
    const int k_aug = budget.k_aug;
    std::vector<double> z(N);
    std::vector<double> dx(N);
    std::vector<double> u_tmp(N);
    AlignedPtr w_buf = alloc_aligned_doubles(N);
    double* w = w_buf.get();

    const std::ptrdiff_t nblk =
        static_cast<std::ptrdiff_t>((N + kBasisTileSize - 1) / kBasisTileSize);

    // Slab-allocated 64-byte aligned Arnoldi basis.
    // Default mode (and resting-state solves in low-memory mode) stores V in FP64 SlabBasis;
    // opt-in low-memory flexible solves store V in FP32 FloatSlabBasis with blocked s=4
    // orthogonalization and outer FP64 residual refresh.
    const int slab_cols_d = flexible ? m_init : 1;
    SlabBasis V_d(use_float_basis ? 0 : N, use_float_basis ? 1 : slab_cols_d, m_cap);
    FloatSlabBasis V_f(use_float_basis ? N : 0, use_float_basis ? m_init : 1, m_cap);
    GmresFloatBasis Z(N, m_init, m_cap);
    BasisOrthogonalizer orthogonalizer_d(use_float_basis ? 0 : N, op.num_threads());
    FloatBasisOrthogonalizer orthogonalizer_f(use_float_basis ? N : 0, op.num_threads());

    // Aligned FP64 scratch for blocked s=4 Arnoldi (only allocated for low-memory flexible solves)
    AlignedPtr w_blk_buf[kArnoldiBlockSize];
    AlignedPtr q_blk_buf[kArnoldiBlockSize];
    double* w_blk_ptr[kArnoldiBlockSize]{};
    double* q_blk_ptr[kArnoldiBlockSize]{};
    if (use_float_basis) {
        w_blk_ptr[0] = w;
        for (int p = 1; p < kArnoldiBlockSize; ++p) {
            w_blk_buf[p] = alloc_aligned_doubles(N);
            w_blk_ptr[p] = w_blk_buf[p].get();
        }
        for (int p = 0; p < kArnoldiBlockSize; ++p) {
            q_blk_buf[p] = alloc_aligned_doubles(N);
            q_blk_ptr[p] = q_blk_buf[p].get();
        }
    }
    std::vector<double> block_C;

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
        if (use_float_basis) {
            orthogonalizer_f.store_next(r.data(), beta, V_f.ensure_col(0));
        } else {
            double* v0 = V_d.ensure_col(0);
            // Direct division also handles subnormal beta without overflowing 1/beta.
            for (std::size_t i = 0; i < N; ++i)
                v0[i] = r[i] / beta;
        }

        int m_cur = std::min(m_init, m_cap);
        int m_arnoldi = std::max(1, m_cur - n_aug);

        H.clear();
        cs.clear();
        sn.clear();
        g.assign(1, beta);

        int j = 0;
        bool refresh_only = false;
        if (!use_float_basis) {
            while (j < m_cur && total_iter < max_iter) {
                if (j < m_arnoldi) {
                    const double* vj = V_d.col(j);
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
                const double h_next = orthogonalizer_d.step(V_d, j, w, h_col);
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
                // basis would lose the superlinear phase of convergence. An estimate that is
                // already below tol but not below inner_trigger_tol (unscaled norm) may have
                // stagnated at rounding level; then continue from the true residual instead.
                if (j == m_arnoldi && total_iter < max_iter && m_cur < m_cap) {
                    const double cur_res = std::abs(g[static_cast<std::size_t>(j)]);
                    if (cur_res / b_sc_norm > tol || cur_res > 0.02 * beta) {
                        const int step_grow = std::min(m_init, m_cap - m_cur);
                        m_cur += step_grow;
                        m_arnoldi += step_grow;
                    }
                }

                if (j < m_cur && total_iter < max_iter) {
                    orthogonalizer_d.store_next(w, h_next, V_d.ensure_col(j));
                }
            }
        } else {
            bool stop_cycle = false;
            bool allow_blocking = (N >= kArnoldiBlockMinN);
            while (j < m_cur && total_iter < max_iter && !stop_cycle) {
                const int k = j;
                int actual_s = 0;

                if (k < m_arnoldi) {
                    const int max_s =
                        (allow_blocking && k >= kArnoldiBlockThreshold) ? kArnoldiBlockSize : 1;
                    const int s = std::min({max_s, m_arnoldi - k, max_iter - total_iter});
                    const float* vk = V_f.col(k);
                    {
                        double* q0 = q_blk_ptr[0];
                        [[maybe_unused]] const int nthreads =
                            detail::omp_capped_team_size(op.num_threads());
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 16384)
                        for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(N); ++i) {
                            q0[i] = static_cast<double>(vk[i]);
                        }
                    }

                    for (int p = 0; p < s; ++p) {
                        eq.unscale(q_blk_ptr[p], u_tmp.data(), N);
                        op.apply_preconditioner(u_tmp.data(), z.data());
                        // Round before applying L so that column k+p of L Z matches stored Z
                        float* zj = Z.ensure_col(k + p);
                        double* zd = z.data();
                        {
                            [[maybe_unused]] const int nthreads =
                                detail::omp_capped_team_size(op.num_threads());
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 16384)
                            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(N); ++i) {
                                zj[i] = static_cast<float>(zd[i]);
                                zd[i] = static_cast<double>(zj[i]);
                            }
                        }
                        op.apply_steady(z.data(), u_tmp.data());
                        eq.scale(u_tmp.data(), w_blk_ptr[p], N);
                        ++matvecs;
                        ++total_iter;
                        ++actual_s;

                        if (p + 1 < s) {
                            // Local MGS of w_blk[p] against q_blk[0..p] (<= 3 vectors in cache)
                            double* qnext = q_blk_ptr[p + 1];
                            std::copy_n(w_blk_ptr[p], N, qnext);
                            const double nw = orthogonalizer_f.norm_det(qnext);
                            for (int r_loc = 0; r_loc <= p; ++r_loc) {
                                const double alpha =
                                    orthogonalizer_f.dot_det(q_blk_ptr[r_loc], qnext);
                                orthogonalizer_f.axpy_det(-alpha, q_blk_ptr[r_loc], qnext);
                            }
                            double nq = orthogonalizer_f.norm_det(qnext);
                            if (nw > 0.0 && nq < kReorthRatio * nw) {
                                for (int r_loc = 0; r_loc <= p; ++r_loc) {
                                    const double alpha =
                                        orthogonalizer_f.dot_det(q_blk_ptr[r_loc], qnext);
                                    orthogonalizer_f.axpy_det(-alpha, q_blk_ptr[r_loc], qnext);
                                }
                                nq = orthogonalizer_f.norm_det(qnext);
                            }
                            if (!(nq > 1e-14 * nw) || !std::isfinite(nq)) {
                                break;
                            }
                            const double inv_nq = 1.0 / nq;
                            {
                                [[maybe_unused]] const int nthreads =
                                    detail::omp_capped_team_size(op.num_threads());
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 16384)
                                for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(N);
                                     ++i) {
                                    qnext[i] *= inv_nq;
                                }
                            }
                        }
                    }
                } else {
                    const int s = std::min(kArnoldiBlockSize, m_cur - k);
                    for (int p = 0; p < s; ++p) {
                        const int aug_idx = (k + p) - m_arnoldi;
                        const double* wp_aug = W_aug[static_cast<std::size_t>(aug_idx)].data();
                        std::copy_n(wp_aug, N, w_blk_ptr[p]);
                    }
                    actual_s = s;
                }

                // Block orthogonalize W[0..actual_s-1] against V_f[0..k]
                const int prev_cols = k + 1;
                const bool severe_cancel = orthogonalizer_f.orthogonalize_block(
                    V_f, prev_cols, w_blk_ptr, actual_s, block_C);
                if (severe_cancel && actual_s > 1) {
                    allow_blocking = false;
                }

                // Intra-block MGS against newly stored float32 V_f[k+1..k+p], Givens, and checks
                for (int p = 0; p < actual_s; ++p) {
                    const int col_idx = k + p;
                    H.emplace_back(static_cast<std::size_t>(col_idx) + 2, 0.0);
                    double* h_col = H[static_cast<std::size_t>(col_idx)].data();
                    const double* c_p = block_C.data() + static_cast<std::size_t>(p) *
                                                             static_cast<std::size_t>(prev_cols);
                    std::copy_n(c_p, static_cast<std::size_t>(prev_cols), h_col);

                    double* wp = w_blk_ptr[p];
                    if (p > 0) {
                        const double n0_loc = orthogonalizer_f.norm_det(wp);
                        for (int r_loc = 0; r_loc < p; ++r_loc) {
                            const float* vr = V_f.col(k + 1 + r_loc);
                            const double coeff = orthogonalizer_f.dot_float_det(vr, wp);
                            h_col[k + 1 + r_loc] = coeff;
                            orthogonalizer_f.axpy_float(-coeff, vr, wp);
                        }
                        const double n1_loc = orthogonalizer_f.norm_det(wp);
                        if (n0_loc > 0.0 && n1_loc < kReorthRatio * n0_loc) {
                            for (int r_loc = 0; r_loc < p; ++r_loc) {
                                const float* vr = V_f.col(k + 1 + r_loc);
                                const double coeff = orthogonalizer_f.dot_float_det(vr, wp);
                                h_col[k + 1 + r_loc] += coeff;
                                orthogonalizer_f.axpy_float(-coeff, vr, wp);
                            }
                        }
                    }

                    const double h_next = orthogonalizer_f.norm_det(wp);
                    h_col[col_idx + 1] = h_next;

                    for (int i = 0; i < col_idx; ++i) {
                        const double h1 = h_col[i];
                        const double h2 = h_col[i + 1];
                        h_col[i] = cs[i] * h1 + sn[i] * h2;
                        h_col[i + 1] = -sn[i] * h1 + cs[i] * h2;
                    }

                    const double hj = h_col[col_idx];
                    const double hj1 = h_col[col_idx + 1];
                    const double denom = std::hypot(hj, hj1);
                    double cj = 1.0, sj = 0.0;
                    if (denom > 0.0) {
                        cj = hj / denom;
                        sj = hj1 / denom;
                    }
                    cs.push_back(cj);
                    sn.push_back(sj);
                    h_col[col_idx] = cj * hj + sj * hj1;
                    h_col[col_idx + 1] = 0.0;

                    const double gj = g[static_cast<std::size_t>(col_idx)];
                    g[static_cast<std::size_t>(col_idx)] = cj * gj;
                    g.push_back(-sj * gj);

                    j = col_idx + 1;
                    const double cur_res = std::abs(g[static_cast<std::size_t>(j)]);
                    if (!std::isfinite(g[static_cast<std::size_t>(j)]) || !std::isfinite(h_next) ||
                        !std::isfinite(denom) || cur_res / b_sc_norm <= inner_trigger_tol) {
                        stop_cycle = true;
                        break;
                    }

                    // Outer FP64 residual refresh when float32 basis approaches single-precision
                    // orthogonality floor, so iterative refinement reaches tol <= 1e-9 / 1e-12.
                    if (cur_res <= kFloatBasisRefreshRatio * beta) {
                        refresh_only = true;
                        stop_cycle = true;
                        break;
                    }

                    if (j == m_arnoldi && total_iter < max_iter && m_cur < m_cap) {
                        if (cur_res / b_sc_norm > tol || cur_res > 0.02 * beta) {
                            const int step_grow = std::min(m_init, m_cap - m_cur);
                            m_cur += step_grow;
                            m_arnoldi += step_grow;
                        }
                    }

                    if ((p + 1 < actual_s) || (j < m_cur && total_iter < max_iter)) {
                        orthogonalizer_f.store_next(wp, h_next, V_f.ensure_col(j));
                    }
                }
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
                axpy(y_sol[static_cast<std::size_t>(i)], V_d.col(i), z.data(), N);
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
        if (((!refresh_only || !use_unscaled) && pinned_rel_res <= tol) ||
            !std::isfinite(pinned_rel_res) || total_iter == max_iter) {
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
                    double* x_spec, double tol, int max_iter, int restart, OpenLBMSolveInfoEx* info,
                    int residual_norm) {
    solve_gmres_impl(grid, op, f_spec, x_spec, tol, max_iter, restart, info, residual_norm,
                     /*low_memory=*/false);
}

void solve_gmres_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                    double* x_spec, double tol, int max_iter, int restart,
                    OpenLBMSolveInfoEx* info) {
    solve_gmres_ex(grid, op, f_spec, x_spec, tol, max_iter, restart, info, OPENLBM_NORM_UNSCALED);
}

void solve_gmres_lowmem_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                           double* x_spec, double tol, int max_iter, int restart,
                           OpenLBMSolveInfoEx* info, int residual_norm) {
    solve_gmres_impl(grid, op, f_spec, x_spec, tol, max_iter, restart, info, residual_norm,
                     /*low_memory=*/true);
}

void solve_gmres_lowmem_ex(const Grid& grid, const LinearOperator& op, const double* f_spec,
                           double* x_spec, double tol, int max_iter, int restart,
                           OpenLBMSolveInfoEx* info) {
    solve_gmres_lowmem_ex(grid, op, f_spec, x_spec, tol, max_iter, restart, info,
                          OPENLBM_NORM_UNSCALED);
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

    // Flexible GCRO-DR: the non-resting preconditioner works in single precision, so
    // M^{-1}(V y) differs from the combination of stored vectors M^{-1} v_j by O(1e-7) relative
    // errors that would decouple the true residual from its Arnoldi estimate. Z keeps those
    // vectors. The preconditioner of a resting state works in double precision and needs no Z.
    const bool flexible = !(op.basic_state() && op.basic_state()->is_rest);

    // Lease a thread-safe reusable Krylov workspace from LinearOperator for flexible solves
    // with an atomic peak-byte reservation under the pool mutex.
    // Resting-state solves preserve the minimal local fast path (slab_cols = 1, no Z/V_tilde,
    // no pooled memory retained on LinearOperator).
    KrylovWorkspaceLease ws_lease;
    std::vector<double> local_b, local_z, local_dx, local_u_tmp;
    AlignedPtr local_r_buf;
    AlignedPtr local_w_buf;
    std::unique_ptr<SlabBasis> local_V;

    const int op_num_threads = op.num_threads();
    const std::size_t recycle_nthreads =
        (N >= 4096)
            ? static_cast<std::size_t>(std::max(1, detail::omp_capped_team_size(op_num_threads)))
            : 1;

    int m_max = 0;
    int k_target = 0;
    int k_max_allowed = 0;
    if (flexible) {
        constexpr int kMaxFlexibleSubspaceCols = 200;
        ws_lease = KrylovWorkspaceLease::try_acquire(
            KrylovWorkspaceAccess::pool(op), [&](std::size_t headroom) noexcept -> std::size_t {
                const std::size_t eff_cap = std::min(kMaxGcroDrKrylovBytes, headroom);
                const GcroDrBudget b =
                    compute_gcrodr_budget(N, restart, /*flexible=*/true, eff_cap, recycle_nthreads);
                if (!b.fits_budget) {
                    return 0;
                }
                const int m_sel =
                    std::max(1, std::min({b.m_mem_cap, max_iter, kMaxFlexibleSubspaceCols}));
                const int kt_sel = gcrodr_recycle_depth(m_sel, /*flexible=*/true);
                const int km_sel = detail::gcrodr_max_recycle_depth(m_sel, /*flexible=*/true);
                const std::size_t peak = detail::gcrodr_krylov_bytes(
                    N, static_cast<std::size_t>(m_sel), /*flexible=*/true,
                    static_cast<std::size_t>(km_sel), recycle_nthreads);
                if (peak > eff_cap) {
                    return 0;
                }
                m_max = m_sel;
                k_target = kt_sel;
                k_max_allowed = km_sel;
                return peak;
            });
        if (!ws_lease.active()) {
            throw std::runtime_error(
                "solve_gcrodr: Krylov workspace pool lease budget unavailable; "
                "reduce concurrency or use solver='bicgstab'");
        }
    } else {
        const GcroDrBudget budget =
            compute_gcrodr_budget(N, restart, /*flexible=*/false, kMaxGcroDrKrylovBytes, 1);
        if (!budget.fits_budget) {
            throw std::runtime_error(
                "solve_gcrodr: state size exceeds GCRO-DR memory budget; use solver='bicgstab'");
        }
        m_max = std::max(1, std::min({restart, max_iter, budget.m_mem_cap}));
    }

    double* b = nullptr;
    double* r = nullptr;
    double* z = nullptr;
    double* dx = nullptr;
    double* u_tmp = nullptr;
    double* w = nullptr;
    SlabBasis* V_ptr = nullptr;
    FloatBasis* Z = nullptr;
    FloatBasis* V_tilde = nullptr;

    if (flexible) {
        KrylovWorkspace& ws = ws_lease.get();
        ws.prepare(N, /*flexible=*/true, m_max + 1, m_max + 1, m_max, k_max_allowed);
        b = ws.b.data();
        r = ws.r_buf.get();
        z = ws.z.data();
        dx = ws.dx.data();
        u_tmp = ws.u_tmp.data();
        w = ws.w_buf.get();
        V_ptr = ws.V.get();
        Z = ws.Z.get();
        V_tilde = ws.V_tilde.get();
    } else {
        local_b.resize(N);
        local_r_buf = alloc_aligned_doubles(N);
        local_z.resize(N);
        local_dx.resize(N);
        local_u_tmp.resize(N);
        local_w_buf = alloc_aligned_doubles(N);
        local_V = std::make_unique<SlabBasis>(N, /*requested_slab_cols=*/1, m_max);
        b = local_b.data();
        r = local_r_buf.get();
        z = local_z.data();
        dx = local_dx.data();
        u_tmp = local_u_tmp.data();
        w = local_w_buf.get();
        V_ptr = local_V.get();
    }

    // Solve D_L * L(x) = D_L * b where b = -f, with right preconditioner M^{-1} D_L^{-1}
    const EquationScale eq(grid, op);

    double b_norm = 0.0;
    double b_sc_norm = 0.0;
    const KrylovRhsStatus rhs_status = init_krylov_rhs(f_spec, eq, N, b, r, b_norm, b_sc_norm);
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

    BasisOrthogonalizer orthogonalizer(N, op_num_threads);
    orthogonalizer.reserve_max_cols(m_max);
    const std::ptrdiff_t nblk =
        static_cast<std::ptrdiff_t>((N + kBasisTileSize - 1) / kBasisTileSize);

    SlabBasis& V = *V_ptr;

    // Recycled subspace state across restarts:
    //   C_k     stored in V.col(0..k_cur-1) [FP64, orthonormal]
    //   U_k     stored in Z->col(0..k_cur-1) [FP32]
    //   Vtilde  stored in V_tilde->col(0..k_cur-1) [FP32]
    //   A * U_k = C_k * diag(D_k)
    // Preallocate all checked-maximum recycling projection and worker scratch once so no
    // std::vector grows dynamically or holds temporary old/new buffers across restarts.
    int k_cur = 0;
    std::vector<double> D_k;
    detail::GcroDrRecycleScratch rec_scratch(
        N, flexible ? static_cast<std::size_t>(k_max_allowed) : 0, recycle_nthreads);

    // Unrotated column-major blocks for the current cycle:
    //   B_cols[j][0..k_cur-1]   = C_k^T (A z_j)
    //   H_raw[j][0..j+1]        = V_{0..j+1}^T (A z_j)
    //   H_rot[j][0..j+1]        = Givens-rotated upper-triangular copy of H_raw
    const std::size_t m_max_u = static_cast<std::size_t>(m_max);
    std::vector<std::vector<double>> B_cols;
    std::vector<std::vector<double>> H_raw;
    std::vector<std::vector<double>> H_rot;
    std::vector<double> h_work;
    std::vector<double> cs;
    std::vector<double> sn;
    std::vector<double> g;
    std::vector<double> y2;
    std::vector<double> y_full;
    B_cols.reserve(m_max_u);
    H_raw.reserve(m_max_u);
    H_rot.reserve(m_max_u);
    h_work.reserve(m_max_u + 1);
    cs.reserve(m_max_u);
    sn.reserve(m_max_u);
    g.reserve(m_max_u + 1);
    y2.reserve(m_max_u);
    y_full.reserve(m_max_u);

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
        // Project current residual onto C_k^\perp when recycling is active.
        rec_scratch.c_proj.clear();
        if (k_cur > 0) {
            beta = project_out_recycled(V, k_cur, r, N, nblk, op_num_threads, rec_scratch.c_proj,
                                        rec_scratch.c_step, rec_scratch.proj_partial,
                                        rec_scratch.proj_tile_sq);
        }

        const int m_arn = std::max(1, m_max - k_cur);
        B_cols.clear();
        H_raw.clear();
        H_rot.clear();
        cs.clear();
        sn.clear();
        g.assign(1, beta);

        int j = 0;
        bool stored_next_v = false;
        if (beta > 0.0 && std::isfinite(beta)) {
            double* v0 = V.ensure_col(k_cur);
            // Direct division also handles subnormal beta without overflowing 1/beta.
            for (std::size_t i = 0; i < N; ++i)
                v0[i] = r[i] / beta;

            orthogonalizer.reset_orthonormal_prefix(k_cur);

            while (j < m_arn && total_iter < max_iter) {
                stored_next_v = false;
                const double* vj = V.col(k_cur + j);
                eq.unscale(vj, u_tmp, N);
                op.apply_preconditioner(u_tmp, z);
                if (flexible) {
                    // Round before applying L so that column (k_cur + j) of L Z matches stored Z
                    float* zj = Z->ensure_col(k_cur + j);
                    [[maybe_unused]] const int nthreads =
                        detail::omp_capped_team_size(op_num_threads);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 16384)
                    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(N); ++i) {
                        zj[i] = static_cast<float>(z[i]);
                        z[i] = zj[i];
                    }
                }
                op.apply_steady(z, u_tmp);
                eq.scale(u_tmp, w, N);
                ++matvecs;
                ++total_iter;

                const std::size_t full_col_idx = static_cast<std::size_t>(k_cur + j);
                h_work.assign(full_col_idx + 2, 0.0);
                const double h_next = orthogonalizer.step(V, k_cur + j, w, h_work.data());
                h_work[full_col_idx + 1] = h_next;

                // Split h_work into B_cols[j] (length k_cur) and H_raw[j] (length j + 2)
                if (k_cur > 0) {
                    B_cols.emplace_back(h_work.begin(), h_work.begin() + k_cur);
                }
                H_raw.emplace_back(h_work.begin() + k_cur, h_work.end());
                H_rot.emplace_back(H_raw.back());
                double* h_col = H_rot.back().data();

                // Apply previous Givens rotations to column j of H_rot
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
                const bool non_finite = !std::isfinite(g[static_cast<std::size_t>(j)]) ||
                                        !std::isfinite(h_next) || !std::isfinite(denom);
                const double cur_res = std::abs(g[static_cast<std::size_t>(j)]);
                const bool hit_tol = !non_finite && (cur_res / b_sc_norm <= inner_trigger_tol);
                const bool happy_breakdown = !non_finite && (h_next <= 1e-300);
                // When solving to an unscaled tolerance near rounding level, the scaled Givens
                // estimate may drop below tol without reaching inner_trigger_tol (0.05 * tol).
                // At restart boundaries, exit to check/restart from the true residual.
                const bool unscaled_refresh = !non_finite && use_unscaled && (j % restart == 0) &&
                                              (cur_res / b_sc_norm <= tol) &&
                                              (cur_res <= 0.02 * beta);

                // Store V[k_cur + j] if another Arnoldi step will run OR if we will need
                // W_{m+1} = [C_k, V_{0..j}] for harmonic Ritz recycling at restart.
                const bool need_next_v = (!non_finite && !hit_tol && !happy_breakdown &&
                                          !unscaled_refresh && total_iter < max_iter &&
                                          (j < m_arn || (k_target > 0 && k_cur + j > k_target)));
                if (need_next_v) {
                    orthogonalizer.store_next(w, h_next, V.ensure_col(k_cur + j));
                    stored_next_v = true;
                }

                if (non_finite || hit_tol || happy_breakdown || unscaled_refresh) {
                    break;
                }
            }
        }

        // Back-substitution for upper-triangular H_rot[0..j-1][0..j-1] y2 = g[0..j-1]
        y2.assign(static_cast<std::size_t>(j), 0.0);
        for (int i = j - 1; i >= 0; --i) {
            double s = g[static_cast<std::size_t>(i)];
            for (int l = i + 1; l < j; ++l) {
                s -= H_rot[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] *
                     y2[static_cast<std::size_t>(l)];
            }
            const double diag = H_rot[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)];
            y2[static_cast<std::size_t>(i)] = (std::abs(diag) > 1e-300) ? (s / diag) : 0.0;
        }

        // Combine recycled coefficients y1 = D_k^{-1} * (c_proj - B * y2) with y2
        const int m_total = k_cur + j;
        y_full.assign(static_cast<std::size_t>(m_total), 0.0);
        for (int i = 0; i < k_cur; ++i) {
            double s = rec_scratch.c_proj[static_cast<std::size_t>(i)];
            for (int l = 0; l < j; ++l) {
                s -= B_cols[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] *
                     y2[static_cast<std::size_t>(l)];
            }
            const double di = D_k[static_cast<std::size_t>(i)];
            y_full[static_cast<std::size_t>(i)] = (std::abs(di) > 1e-300) ? (s / di) : 0.0;
        }
        for (int l = 0; l < j; ++l) {
            y_full[static_cast<std::size_t>(k_cur + l)] = y2[static_cast<std::size_t>(l)];
        }

        // Accumulate dx = Z_hat[:, 0..m_total-1] * y_full
        if (flexible) {
            if (m_total > 0) {
                [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(op_num_threads);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 4096)
                for (std::ptrdiff_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b0 = static_cast<std::size_t>(blk) * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, N - b0);
                    Z->combine_tile(y_full.data(), m_total, b0, len, dx + b0);
                }
                axpy(1.0, dx, x_spec, N);
            }
        } else if (j == 1) {
            // z is still the first preconditioned basis vector. An exact
            // resting-state preconditioner typically needs just this column.
            const double y0 = y2[0];
            for (std::size_t i = 0; i < N; ++i)
                x_spec[i] += y0 * z[i];
        } else if (j > 0) {
            std::fill_n(z, N, 0.0);
            for (int i = 0; i < j; ++i) {
                axpy(y2[static_cast<std::size_t>(i)], V.col(i), z, N);
            }
            eq.unscale(z, u_tmp, N);
            op.apply_preconditioner(u_tmp, dx);
            axpy(1.0, dx, x_spec, N);
        }

        // One physical matvec per cycle provides both diagnostics and
        // the next pinned residual. No additional final matvec is needed.
        eval_physical_and_pinned_residuals(eq, op, x_spec, b, b_norm, b_sc_norm, use_unscaled,
                                           pi0_off, pin_rate, w, use_unscaled ? u_tmp : w, N,
                                           matvecs, phys_abs_res, phys_rel_res, pinned_abs_res,
                                           pinned_rel_res);
        if (pinned_rel_res <= tol || !std::isfinite(pinned_rel_res) || total_iter == max_iter) {
            break;
        }
        // The energy-scaled path has already placed the next residual in w.
        if (use_unscaled) eq.scale(u_tmp, w, N);

        std::copy_n(w, N, r);
        beta = use_unscaled ? norm2(r, N) : pinned_abs_res;

        // Harmonic Ritz subspace recycling for the next cycle.
        // Fall back cleanly to k_cur = 0 if j == 0 (no new Arnoldi steps), if V[k_cur + j]
        // was not stored, or if the projected pencil is degenerate/near-singular.
        const bool can_recycle =
            (flexible && k_target > 0 && j > 0 && (k_cur + j) > k_target && stored_next_v);
        if (can_recycle) {
            const int m_cur = k_cur + j;
            DenseMatrix G_m(m_cur + 1, m_cur, 0.0);
            for (int i = 0; i < k_cur; ++i) {
                G_m(i, i) = D_k[static_cast<std::size_t>(i)];
            }
            for (int l = 0; l < j; ++l) {
                for (int i = 0; i < k_cur; ++i) {
                    G_m(i, k_cur + l) =
                        B_cols[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)];
                }
                const auto& hcol = H_raw[static_cast<std::size_t>(l)];
                for (int i = 0; i <= l + 1; ++i) {
                    G_m(k_cur + i, k_cur + l) = hcol[static_cast<std::size_t>(i)];
                }
            }

            DenseMatrix M_cross;
            build_cross_matrix(V, *V_tilde, k_cur, j, N, nblk, op_num_threads, M_cross,
                               rec_scratch.cross_partial);

            HarmonicRitzResult hr;
            if (detail::compute_harmonic_ritz_update(G_m, M_cross, k_target, k_max_allowed, hr)) {
                update_recycled_bases_inplace(V, *Z, *V_tilde, k_cur, j, hr, N, nblk,
                                              static_cast<int>(recycle_nthreads),
                                              rec_scratch.recycle_scratch);
                k_cur = hr.k_eff;
                D_k = std::move(hr.D);
            } else {
                k_cur = 0;
                D_k.clear();
            }
        } else {
            k_cur = 0;
            D_k.clear();
        }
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
    std::vector<double> b_sc(N);
    double b_norm = 0.0;
    double b_sc_norm = 0.0;
    const KrylovRhsStatus rhs_status =
        init_krylov_rhs(f_spec, eq, N, b.data(), b_sc.data(), b_norm, b_sc_norm);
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
    std::vector<double> r = std::move(b_sc);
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
        [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(op.num_threads());
        std::vector<double> half_dt_L0(N, 0.0), rhs(N), x_pred(N);
        if (x0_spec) {
            op.apply_linear_gw(x.data(), half_dt_L0.data());
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 4096)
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
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 4096)
                    for (std::ptrdiff_t i = 0; i < N_s; ++i) {
                        const std::size_t iu = static_cast<std::size_t>(i);
                        rhs[iu] = x[iu] + dt * (Lx[iu] + f_spec[iu]) - half_dt_L0[iu];
                    }
                } else {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 4096)
                    for (std::ptrdiff_t i = 0; i < N_s; ++i) {
                        const std::size_t iu = static_cast<std::size_t>(i);
                        rhs[iu] = x[iu] + dt * Lx[iu] - half_dt_L0[iu];
                    }
                }
            } else {
                if (f_spec) {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 4096)
                    for (std::ptrdiff_t i = 0; i < N_s; ++i) {
                        const std::size_t iu = static_cast<std::size_t>(i);
                        const double h0 = x[iu] - rhs[iu];
                        rhs[iu] = x[iu] + dt * (Lx[iu] + f_spec[iu]) - h0;
                    }
                } else {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 4096)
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
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 4096)
                for (std::ptrdiff_t i = 0; i < N_s; ++i) {
                    const std::size_t iu = static_cast<std::size_t>(i);
                    const double h0 = x_pred[iu] - rhs[iu];
                    rhs[iu] = x[iu] + half_dt * (Lx[iu] + half_dt_L0[iu]) + dt * f_spec[iu] - h0;
                }
            } else {
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N >= 4096)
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
