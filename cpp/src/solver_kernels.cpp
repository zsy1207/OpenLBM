#ifndef OPENLBM_KERNEL_NAMESPACE
#define OPENLBM_KERNEL_NAMESPACE baseline
#endif

#include "baseline_isa_guard.hpp"

#include "omp_bounds.hpp"
#include "openlbm/portability.hpp"
#include "solver_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define OPENLBM_SOLVER_AVX2_FMA 1
#else
#define OPENLBM_SOLVER_AVX2_FMA 0
#endif

namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE {

using detail::FloatSlabBasis;
using detail::kCacheLineBytes;
using detail::SlabBasis;

static double dot_impl(const double* OPENLBM_RESTRICT a, const double* OPENLBM_RESTRICT b,
                       std::size_t n) noexcept {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

double norm2_impl(const double* a, std::size_t n) noexcept {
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
        return std::sqrt(dot_impl(a, a, n));
    }
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double r = a[i] / max_abs;
        sum_sq += r * r;
    }
    return max_abs * std::sqrt(sum_sq);
}

void axpy_impl(double alpha, const double* OPENLBM_RESTRICT x, double* OPENLBM_RESTRICT y,
               std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

void scale_vec_impl(const double* OPENLBM_RESTRICT in, const double* OPENLBM_RESTRICT weights,
                    double* OPENLBM_RESTRICT out, std::size_t n_sz, int num_threads) noexcept {
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(n_sz);
    [[maybe_unused]] const int nthreads = detail::omp_capped_team_size(num_threads);
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n >= 16384)
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        out[i] = in[i] * weights[i];
    }
}

double norm2_sq_tile_impl(const double* OPENLBM_RESTRICT a, std::size_t n) noexcept {
    a = std::assume_aligned<kCacheLineBytes>(a);
    double s = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s)
#endif
    for (std::size_t t = 0; t < n; ++t)
        s += a[t] * a[t];
    return s;
}

void dot_basis_tile_impl(const SlabBasis& V, int count, const double* OPENLBM_RESTRICT w,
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

void update_basis_tile_4way_impl(const SlabBasis& V, const double* OPENLBM_RESTRICT coeffs,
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

namespace {

#if OPENLBM_SOLVER_AVX2_FMA
inline double hsum256_pd(__m256d v) noexcept {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}
#endif

} // namespace

void dot_basis_tile_s_impl(const SlabBasis& V, int count, double* const* W, int s, std::size_t b,
                           std::size_t len, double* OPENLBM_RESTRICT out) noexcept {
    if (s <= 0 || count <= 0) return;
    const std::size_t stride = static_cast<std::size_t>(count);
#if OPENLBM_SOLVER_AVX2_FMA
    constexpr std::size_t kSubTile = 64;
#endif

    if (s == 4) {
        const double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
        const double* OPENLBM_RESTRICT w1 = std::assume_aligned<kCacheLineBytes>(W[1] + b);
        const double* OPENLBM_RESTRICT w2 = std::assume_aligned<kCacheLineBytes>(W[2] + b);
        const double* OPENLBM_RESTRICT w3 = std::assume_aligned<kCacheLineBytes>(W[3] + b);
        double* OPENLBM_RESTRICT o0 = out;
        double* OPENLBM_RESTRICT o1 = out + stride;
        double* OPENLBM_RESTRICT o2 = out + 2 * stride;
        double* OPENLBM_RESTRICT o3 = out + 3 * stride;
        int q = 0;
#if OPENLBM_SOLVER_AVX2_FMA
        const std::size_t vec_len = len & ~std::size_t{3};
        for (; q + 4 <= count; q += 4) {
            const double* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const double* OPENLBM_RESTRICT v1 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
            const double* OPENLBM_RESTRICT v2 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
            const double* OPENLBM_RESTRICT v3 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
            __m256d a00 = _mm256_setzero_pd(), a01 = _mm256_setzero_pd();
            __m256d a02 = _mm256_setzero_pd(), a03 = _mm256_setzero_pd();
            __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd();
            __m256d a12 = _mm256_setzero_pd(), a13 = _mm256_setzero_pd();
            __m256d a20 = _mm256_setzero_pd(), a21 = _mm256_setzero_pd();
            __m256d a22 = _mm256_setzero_pd(), a23 = _mm256_setzero_pd();
            __m256d a30 = _mm256_setzero_pd(), a31 = _mm256_setzero_pd();
            __m256d a32 = _mm256_setzero_pd(), a33 = _mm256_setzero_pd();
            for (std::size_t t0 = 0; t0 < vec_len; t0 += kSubTile) {
                const std::size_t tend = std::min(vec_len, t0 + kSubTile);
                for (std::size_t t = t0; t < tend; t += 4) {
                    const __m256d xw0 = _mm256_loadu_pd(w0 + t);
                    const __m256d xw1 = _mm256_loadu_pd(w1 + t);
                    const __m256d xv0 = _mm256_loadu_pd(v0 + t);
                    const __m256d xv1 = _mm256_loadu_pd(v1 + t);
                    const __m256d xv2 = _mm256_loadu_pd(v2 + t);
                    const __m256d xv3 = _mm256_loadu_pd(v3 + t);
                    a00 = _mm256_fmadd_pd(xv0, xw0, a00);
                    a01 = _mm256_fmadd_pd(xv1, xw0, a01);
                    a02 = _mm256_fmadd_pd(xv2, xw0, a02);
                    a03 = _mm256_fmadd_pd(xv3, xw0, a03);
                    a10 = _mm256_fmadd_pd(xv0, xw1, a10);
                    a11 = _mm256_fmadd_pd(xv1, xw1, a11);
                    a12 = _mm256_fmadd_pd(xv2, xw1, a12);
                    a13 = _mm256_fmadd_pd(xv3, xw1, a13);
                }
                for (std::size_t t = t0; t < tend; t += 4) {
                    const __m256d xw2 = _mm256_loadu_pd(w2 + t);
                    const __m256d xw3 = _mm256_loadu_pd(w3 + t);
                    const __m256d xv0 = _mm256_loadu_pd(v0 + t);
                    const __m256d xv1 = _mm256_loadu_pd(v1 + t);
                    const __m256d xv2 = _mm256_loadu_pd(v2 + t);
                    const __m256d xv3 = _mm256_loadu_pd(v3 + t);
                    a20 = _mm256_fmadd_pd(xv0, xw2, a20);
                    a21 = _mm256_fmadd_pd(xv1, xw2, a21);
                    a22 = _mm256_fmadd_pd(xv2, xw2, a22);
                    a23 = _mm256_fmadd_pd(xv3, xw2, a23);
                    a30 = _mm256_fmadd_pd(xv0, xw3, a30);
                    a31 = _mm256_fmadd_pd(xv1, xw3, a31);
                    a32 = _mm256_fmadd_pd(xv2, xw3, a32);
                    a33 = _mm256_fmadd_pd(xv3, xw3, a33);
                }
            }
            double s00 = hsum256_pd(a00), s01 = hsum256_pd(a01);
            double s02 = hsum256_pd(a02), s03 = hsum256_pd(a03);
            double s10 = hsum256_pd(a10), s11 = hsum256_pd(a11);
            double s12 = hsum256_pd(a12), s13 = hsum256_pd(a13);
            double s20 = hsum256_pd(a20), s21 = hsum256_pd(a21);
            double s22 = hsum256_pd(a22), s23 = hsum256_pd(a23);
            double s30 = hsum256_pd(a30), s31 = hsum256_pd(a31);
            double s32 = hsum256_pd(a32), s33 = hsum256_pd(a33);
            for (std::size_t t = vec_len; t < len; ++t) {
                const double wt0 = w0[t], wt1 = w1[t], wt2 = w2[t], wt3 = w3[t];
                const double vd0 = v0[t], vd1 = v1[t], vd2 = v2[t], vd3 = v3[t];
                s00 += vd0 * wt0;
                s01 += vd1 * wt0;
                s02 += vd2 * wt0;
                s03 += vd3 * wt0;
                s10 += vd0 * wt1;
                s11 += vd1 * wt1;
                s12 += vd2 * wt1;
                s13 += vd3 * wt1;
                s20 += vd0 * wt2;
                s21 += vd1 * wt2;
                s22 += vd2 * wt2;
                s23 += vd3 * wt2;
                s30 += vd0 * wt3;
                s31 += vd1 * wt3;
                s32 += vd2 * wt3;
                s33 += vd3 * wt3;
            }
            o0[q] = s00;
            o0[q + 1] = s01;
            o0[q + 2] = s02;
            o0[q + 3] = s03;
            o1[q] = s10;
            o1[q + 1] = s11;
            o1[q + 2] = s12;
            o1[q + 3] = s13;
            o2[q] = s20;
            o2[q + 1] = s21;
            o2[q + 2] = s22;
            o2[q + 3] = s23;
            o3[q] = s30;
            o3[q + 1] = s31;
            o3[q + 2] = s32;
            o3[q + 3] = s33;
        }
        for (; q < count; ++q) {
            const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            __m256d a0 = _mm256_setzero_pd();
            __m256d a1 = _mm256_setzero_pd();
            __m256d a2 = _mm256_setzero_pd();
            __m256d a3 = _mm256_setzero_pd();
            for (std::size_t t = 0; t < vec_len; t += 4) {
                const __m256d xv = _mm256_loadu_pd(vq + t);
                a0 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(w0 + t), a0);
                a1 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(w1 + t), a1);
                a2 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(w2 + t), a2);
                a3 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(w3 + t), a3);
            }
            double s0 = hsum256_pd(a0);
            double s1 = hsum256_pd(a1);
            double s2 = hsum256_pd(a2);
            double s3 = hsum256_pd(a3);
            for (std::size_t t = vec_len; t < len; ++t) {
                const double vd = vq[t];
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
#else
        for (; q < count; ++q) {
            const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0, s1, s2, s3)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                const double vd = vq[t];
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
#endif
        return;
    }

    if (s == 1) {
        const double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
        int q = 0;
#if OPENLBM_SOLVER_AVX2_FMA
        const std::size_t vec_len = len & ~std::size_t{3};
        for (; q + 4 <= count; q += 4) {
            const double* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const double* OPENLBM_RESTRICT v1 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
            const double* OPENLBM_RESTRICT v2 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
            const double* OPENLBM_RESTRICT v3 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
            __m256d a0 = _mm256_setzero_pd();
            __m256d a1 = _mm256_setzero_pd();
            __m256d a2 = _mm256_setzero_pd();
            __m256d a3 = _mm256_setzero_pd();
            for (std::size_t t = 0; t < vec_len; t += 4) {
                const __m256d xw = _mm256_loadu_pd(w0 + t);
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(v0 + t), xw, a0);
                a1 = _mm256_fmadd_pd(_mm256_loadu_pd(v1 + t), xw, a1);
                a2 = _mm256_fmadd_pd(_mm256_loadu_pd(v2 + t), xw, a2);
                a3 = _mm256_fmadd_pd(_mm256_loadu_pd(v3 + t), xw, a3);
            }
            double s0 = hsum256_pd(a0);
            double s1 = hsum256_pd(a1);
            double s2 = hsum256_pd(a2);
            double s3 = hsum256_pd(a3);
            for (std::size_t t = vec_len; t < len; ++t) {
                const double wt = w0[t];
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
            __m256d a0 = _mm256_setzero_pd();
            for (std::size_t t = 0; t < vec_len; t += 4) {
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(vq + t), _mm256_loadu_pd(w0 + t), a0);
            }
            double s0 = hsum256_pd(a0);
            for (std::size_t t = vec_len; t < len; ++t) {
                s0 += vq[t] * w0[t];
            }
            out[q] = s0;
        }
#else
        for (; q + 4 <= count; q += 4) {
            const double* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const double* OPENLBM_RESTRICT v1 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
            const double* OPENLBM_RESTRICT v2 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
            const double* OPENLBM_RESTRICT v3 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0, s1, s2, s3)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                const double wt = w0[t];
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
            double s0 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                s0 += vq[t] * w0[t];
            }
            out[q] = s0;
        }
#endif
        return;
    }

    if (s == 2) {
        const double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
        const double* OPENLBM_RESTRICT w1 = std::assume_aligned<kCacheLineBytes>(W[1] + b);
        double* OPENLBM_RESTRICT o0 = out;
        double* OPENLBM_RESTRICT o1 = out + stride;
        int q = 0;
#if OPENLBM_SOLVER_AVX2_FMA
        const std::size_t vec_len = len & ~std::size_t{3};
        for (; q + 4 <= count; q += 4) {
            const double* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const double* OPENLBM_RESTRICT v1 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
            const double* OPENLBM_RESTRICT v2 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
            const double* OPENLBM_RESTRICT v3 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
            __m256d a00 = _mm256_setzero_pd(), a01 = _mm256_setzero_pd();
            __m256d a02 = _mm256_setzero_pd(), a03 = _mm256_setzero_pd();
            __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd();
            __m256d a12 = _mm256_setzero_pd(), a13 = _mm256_setzero_pd();
            for (std::size_t t = 0; t < vec_len; t += 4) {
                const __m256d xw0 = _mm256_loadu_pd(w0 + t);
                const __m256d xw1 = _mm256_loadu_pd(w1 + t);
                const __m256d xv0 = _mm256_loadu_pd(v0 + t);
                const __m256d xv1 = _mm256_loadu_pd(v1 + t);
                const __m256d xv2 = _mm256_loadu_pd(v2 + t);
                const __m256d xv3 = _mm256_loadu_pd(v3 + t);
                a00 = _mm256_fmadd_pd(xv0, xw0, a00);
                a01 = _mm256_fmadd_pd(xv1, xw0, a01);
                a02 = _mm256_fmadd_pd(xv2, xw0, a02);
                a03 = _mm256_fmadd_pd(xv3, xw0, a03);
                a10 = _mm256_fmadd_pd(xv0, xw1, a10);
                a11 = _mm256_fmadd_pd(xv1, xw1, a11);
                a12 = _mm256_fmadd_pd(xv2, xw1, a12);
                a13 = _mm256_fmadd_pd(xv3, xw1, a13);
            }
            double s00 = hsum256_pd(a00), s01 = hsum256_pd(a01);
            double s02 = hsum256_pd(a02), s03 = hsum256_pd(a03);
            double s10 = hsum256_pd(a10), s11 = hsum256_pd(a11);
            double s12 = hsum256_pd(a12), s13 = hsum256_pd(a13);
            for (std::size_t t = vec_len; t < len; ++t) {
                const double wt0 = w0[t], wt1 = w1[t];
                const double vd0 = v0[t], vd1 = v1[t], vd2 = v2[t], vd3 = v3[t];
                s00 += vd0 * wt0;
                s01 += vd1 * wt0;
                s02 += vd2 * wt0;
                s03 += vd3 * wt0;
                s10 += vd0 * wt1;
                s11 += vd1 * wt1;
                s12 += vd2 * wt1;
                s13 += vd3 * wt1;
            }
            o0[q] = s00;
            o0[q + 1] = s01;
            o0[q + 2] = s02;
            o0[q + 3] = s03;
            o1[q] = s10;
            o1[q + 1] = s11;
            o1[q + 2] = s12;
            o1[q + 3] = s13;
        }
        for (; q < count; ++q) {
            const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            __m256d a0 = _mm256_setzero_pd();
            __m256d a1 = _mm256_setzero_pd();
            for (std::size_t t = 0; t < vec_len; t += 4) {
                const __m256d xv = _mm256_loadu_pd(vq + t);
                a0 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(w0 + t), a0);
                a1 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(w1 + t), a1);
            }
            double s0 = hsum256_pd(a0);
            double s1 = hsum256_pd(a1);
            for (std::size_t t = vec_len; t < len; ++t) {
                const double vd = vq[t];
                s0 += vd * w0[t];
                s1 += vd * w1[t];
            }
            o0[q] = s0;
            o1[q] = s1;
        }
#else
        for (; q < count; ++q) {
            const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            double s0 = 0.0, s1 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0, s1)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                const double vd = vq[t];
                s0 += vd * w0[t];
                s1 += vd * w1[t];
            }
            o0[q] = s0;
            o1[q] = s1;
        }
#endif
        return;
    }

    // s == 3
    {
        const double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
        const double* OPENLBM_RESTRICT w1 = std::assume_aligned<kCacheLineBytes>(W[1] + b);
        const double* OPENLBM_RESTRICT w2 = std::assume_aligned<kCacheLineBytes>(W[2] + b);
        double* OPENLBM_RESTRICT o0 = out;
        double* OPENLBM_RESTRICT o1 = out + stride;
        double* OPENLBM_RESTRICT o2 = out + 2 * stride;
        int q = 0;
#if OPENLBM_SOLVER_AVX2_FMA
        const std::size_t vec_len = len & ~std::size_t{3};
        for (; q + 4 <= count; q += 4) {
            const double* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const double* OPENLBM_RESTRICT v1 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
            const double* OPENLBM_RESTRICT v2 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
            const double* OPENLBM_RESTRICT v3 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
            __m256d a00 = _mm256_setzero_pd(), a01 = _mm256_setzero_pd();
            __m256d a02 = _mm256_setzero_pd(), a03 = _mm256_setzero_pd();
            __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd();
            __m256d a12 = _mm256_setzero_pd(), a13 = _mm256_setzero_pd();
            __m256d a20 = _mm256_setzero_pd(), a21 = _mm256_setzero_pd();
            __m256d a22 = _mm256_setzero_pd(), a23 = _mm256_setzero_pd();
            for (std::size_t t0 = 0; t0 < vec_len; t0 += kSubTile) {
                const std::size_t tend = std::min(vec_len, t0 + kSubTile);
                for (std::size_t t = t0; t < tend; t += 4) {
                    const __m256d xw0 = _mm256_loadu_pd(w0 + t);
                    const __m256d xw1 = _mm256_loadu_pd(w1 + t);
                    const __m256d xv0 = _mm256_loadu_pd(v0 + t);
                    const __m256d xv1 = _mm256_loadu_pd(v1 + t);
                    const __m256d xv2 = _mm256_loadu_pd(v2 + t);
                    const __m256d xv3 = _mm256_loadu_pd(v3 + t);
                    a00 = _mm256_fmadd_pd(xv0, xw0, a00);
                    a01 = _mm256_fmadd_pd(xv1, xw0, a01);
                    a02 = _mm256_fmadd_pd(xv2, xw0, a02);
                    a03 = _mm256_fmadd_pd(xv3, xw0, a03);
                    a10 = _mm256_fmadd_pd(xv0, xw1, a10);
                    a11 = _mm256_fmadd_pd(xv1, xw1, a11);
                    a12 = _mm256_fmadd_pd(xv2, xw1, a12);
                    a13 = _mm256_fmadd_pd(xv3, xw1, a13);
                }
                for (std::size_t t = t0; t < tend; t += 4) {
                    const __m256d xw2 = _mm256_loadu_pd(w2 + t);
                    a20 = _mm256_fmadd_pd(_mm256_loadu_pd(v0 + t), xw2, a20);
                    a21 = _mm256_fmadd_pd(_mm256_loadu_pd(v1 + t), xw2, a21);
                    a22 = _mm256_fmadd_pd(_mm256_loadu_pd(v2 + t), xw2, a22);
                    a23 = _mm256_fmadd_pd(_mm256_loadu_pd(v3 + t), xw2, a23);
                }
            }
            double s00 = hsum256_pd(a00), s01 = hsum256_pd(a01);
            double s02 = hsum256_pd(a02), s03 = hsum256_pd(a03);
            double s10 = hsum256_pd(a10), s11 = hsum256_pd(a11);
            double s12 = hsum256_pd(a12), s13 = hsum256_pd(a13);
            double s20 = hsum256_pd(a20), s21 = hsum256_pd(a21);
            double s22 = hsum256_pd(a22), s23 = hsum256_pd(a23);
            for (std::size_t t = vec_len; t < len; ++t) {
                const double wt0 = w0[t], wt1 = w1[t], wt2 = w2[t];
                const double vd0 = v0[t], vd1 = v1[t], vd2 = v2[t], vd3 = v3[t];
                s00 += vd0 * wt0;
                s01 += vd1 * wt0;
                s02 += vd2 * wt0;
                s03 += vd3 * wt0;
                s10 += vd0 * wt1;
                s11 += vd1 * wt1;
                s12 += vd2 * wt1;
                s13 += vd3 * wt1;
                s20 += vd0 * wt2;
                s21 += vd1 * wt2;
                s22 += vd2 * wt2;
                s23 += vd3 * wt2;
            }
            o0[q] = s00;
            o0[q + 1] = s01;
            o0[q + 2] = s02;
            o0[q + 3] = s03;
            o1[q] = s10;
            o1[q + 1] = s11;
            o1[q + 2] = s12;
            o1[q + 3] = s13;
            o2[q] = s20;
            o2[q + 1] = s21;
            o2[q + 2] = s22;
            o2[q + 3] = s23;
        }
        for (; q < count; ++q) {
            const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            __m256d a0 = _mm256_setzero_pd();
            __m256d a1 = _mm256_setzero_pd();
            __m256d a2 = _mm256_setzero_pd();
            for (std::size_t t = 0; t < vec_len; t += 4) {
                const __m256d xv = _mm256_loadu_pd(vq + t);
                a0 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(w0 + t), a0);
                a1 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(w1 + t), a1);
                a2 = _mm256_fmadd_pd(xv, _mm256_loadu_pd(w2 + t), a2);
            }
            double s0 = hsum256_pd(a0);
            double s1 = hsum256_pd(a1);
            double s2 = hsum256_pd(a2);
            for (std::size_t t = vec_len; t < len; ++t) {
                const double vd = vq[t];
                s0 += vd * w0[t];
                s1 += vd * w1[t];
                s2 += vd * w2[t];
            }
            o0[q] = s0;
            o1[q] = s1;
            o2[q] = s2;
        }
#else
        for (; q < count; ++q) {
            const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0, s1, s2)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                const double vd = vq[t];
                s0 += vd * w0[t];
                s1 += vd * w1[t];
                s2 += vd * w2[t];
            }
            o0[q] = s0;
            o1[q] = s1;
            o2[q] = s2;
        }
#endif
    }
}

void update_basis_tile_s_impl(const SlabBasis& V, const double* OPENLBM_RESTRICT C, int count,
                              double* const* W, int s, std::size_t b, std::size_t len) noexcept {
    if (s <= 0 || count <= 0) return;
    const std::size_t stride = static_cast<std::size_t>(count);
#if OPENLBM_SOLVER_AVX2_FMA
    constexpr std::size_t kSubTile = 64;
#endif

    if (s == 4) {
        double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
        double* OPENLBM_RESTRICT w1 = std::assume_aligned<kCacheLineBytes>(W[1] + b);
        double* OPENLBM_RESTRICT w2 = std::assume_aligned<kCacheLineBytes>(W[2] + b);
        double* OPENLBM_RESTRICT w3 = std::assume_aligned<kCacheLineBytes>(W[3] + b);
        int q = 0;
#if OPENLBM_SOLVER_AVX2_FMA
        const std::size_t vec_len = len & ~std::size_t{3};
        double* ws[4] = {w0, w1, w2, w3};
        for (; q + 4 <= count; q += 4) {
            const double* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const double* OPENLBM_RESTRICT v1 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
            const double* OPENLBM_RESTRICT v2 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
            const double* OPENLBM_RESTRICT v3 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
            const std::size_t qu = static_cast<std::size_t>(q);
            for (std::size_t t0 = 0; t0 < vec_len; t0 += kSubTile) {
                const std::size_t tend = std::min(vec_len, t0 + kSubTile);
                for (int p = 0; p < 4; ++p) {
                    const double* cp = C + static_cast<std::size_t>(p) * stride + qu;
                    const __m256d c0 = _mm256_set1_pd(cp[0]);
                    const __m256d c1 = _mm256_set1_pd(cp[1]);
                    const __m256d c2 = _mm256_set1_pd(cp[2]);
                    const __m256d c3 = _mm256_set1_pd(cp[3]);
                    double* OPENLBM_RESTRICT wp = ws[p];
                    for (std::size_t t = t0; t < tend; t += 4) {
                        __m256d xw = _mm256_loadu_pd(wp + t);
                        xw = _mm256_fnmadd_pd(c0, _mm256_loadu_pd(v0 + t), xw);
                        xw = _mm256_fnmadd_pd(c1, _mm256_loadu_pd(v1 + t), xw);
                        xw = _mm256_fnmadd_pd(c2, _mm256_loadu_pd(v2 + t), xw);
                        xw = _mm256_fnmadd_pd(c3, _mm256_loadu_pd(v3 + t), xw);
                        _mm256_storeu_pd(wp + t, xw);
                    }
                }
            }
            for (std::size_t t = vec_len; t < len; ++t) {
                const double vd0 = v0[t], vd1 = v1[t], vd2 = v2[t], vd3 = v3[t];
                for (int p = 0; p < 4; ++p) {
                    const double* cp = C + static_cast<std::size_t>(p) * stride + qu;
                    ws[p][t] = ws[p][t] - cp[0] * vd0 - cp[1] * vd1 - cp[2] * vd2 - cp[3] * vd3;
                }
            }
        }
        for (; q < count; ++q) {
            const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const std::size_t qu = static_cast<std::size_t>(q);
            const double sc0 = C[qu];
            const double sc1 = C[stride + qu];
            const double sc2 = C[2 * stride + qu];
            const double sc3 = C[3 * stride + qu];
            const __m256d c0 = _mm256_set1_pd(sc0);
            const __m256d c1 = _mm256_set1_pd(sc1);
            const __m256d c2 = _mm256_set1_pd(sc2);
            const __m256d c3 = _mm256_set1_pd(sc3);
            for (std::size_t t = 0; t < vec_len; t += 4) {
                const __m256d xv = _mm256_loadu_pd(vq + t);
                _mm256_storeu_pd(w0 + t, _mm256_fnmadd_pd(c0, xv, _mm256_loadu_pd(w0 + t)));
                _mm256_storeu_pd(w1 + t, _mm256_fnmadd_pd(c1, xv, _mm256_loadu_pd(w1 + t)));
                _mm256_storeu_pd(w2 + t, _mm256_fnmadd_pd(c2, xv, _mm256_loadu_pd(w2 + t)));
                _mm256_storeu_pd(w3 + t, _mm256_fnmadd_pd(c3, xv, _mm256_loadu_pd(w3 + t)));
            }
            for (std::size_t t = vec_len; t < len; ++t) {
                const double vd = vq[t];
                w0[t] -= sc0 * vd;
                w1[t] -= sc1 * vd;
                w2[t] -= sc2 * vd;
                w3[t] -= sc3 * vd;
            }
        }
#else
        for (; q < count; ++q) {
            const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const std::size_t qu = static_cast<std::size_t>(q);
            const double cq0 = C[qu];
            const double cq1 = C[stride + qu];
            const double cq2 = C[2 * stride + qu];
            const double cq3 = C[3 * stride + qu];
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (std::size_t t = 0; t < len; ++t) {
                const double vd = vq[t];
                w0[t] -= cq0 * vd;
                w1[t] -= cq1 * vd;
                w2[t] -= cq2 * vd;
                w3[t] -= cq3 * vd;
            }
        }
#endif
        return;
    }

    if (s == 1) {
        double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
#if OPENLBM_SOLVER_AVX2_FMA
        const std::size_t vec_len = len & ~std::size_t{3};
        int q = 0;
        for (; q + 4 <= count; q += 4) {
            const double* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const double* OPENLBM_RESTRICT v1 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
            const double* OPENLBM_RESTRICT v2 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
            const double* OPENLBM_RESTRICT v3 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
            const double sc0 = C[q];
            const double sc1 = C[q + 1];
            const double sc2 = C[q + 2];
            const double sc3 = C[q + 3];
            const __m256d c0 = _mm256_set1_pd(sc0);
            const __m256d c1 = _mm256_set1_pd(sc1);
            const __m256d c2 = _mm256_set1_pd(sc2);
            const __m256d c3 = _mm256_set1_pd(sc3);
            for (std::size_t t = 0; t < vec_len; t += 4) {
                __m256d xw = _mm256_loadu_pd(w0 + t);
                xw = _mm256_fnmadd_pd(c0, _mm256_loadu_pd(v0 + t), xw);
                xw = _mm256_fnmadd_pd(c1, _mm256_loadu_pd(v1 + t), xw);
                xw = _mm256_fnmadd_pd(c2, _mm256_loadu_pd(v2 + t), xw);
                xw = _mm256_fnmadd_pd(c3, _mm256_loadu_pd(v3 + t), xw);
                _mm256_storeu_pd(w0 + t, xw);
            }
            for (std::size_t t = vec_len; t < len; ++t) {
                w0[t] = w0[t] - sc0 * v0[t] - sc1 * v1[t] - sc2 * v2[t] - sc3 * v3[t];
            }
        }
        for (; q < count; ++q) {
            const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const double sc = C[q];
            const __m256d cv = _mm256_set1_pd(sc);
            for (std::size_t t = 0; t < vec_len; t += 4) {
                _mm256_storeu_pd(
                    w0 + t, _mm256_fnmadd_pd(cv, _mm256_loadu_pd(vq + t), _mm256_loadu_pd(w0 + t)));
            }
            for (std::size_t t = vec_len; t < len; ++t) {
                w0[t] -= sc * vq[t];
            }
        }
#else
        update_basis_tile_4way_impl(V, C, count, w0, b, len);
#endif
        return;
    }

    if (s == 2) {
        double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
        double* OPENLBM_RESTRICT w1 = std::assume_aligned<kCacheLineBytes>(W[1] + b);
        int q = 0;
#if OPENLBM_SOLVER_AVX2_FMA
        const std::size_t vec_len = len & ~std::size_t{3};
        double* ws[2] = {w0, w1};
        for (; q + 4 <= count; q += 4) {
            const double* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const double* OPENLBM_RESTRICT v1 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
            const double* OPENLBM_RESTRICT v2 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
            const double* OPENLBM_RESTRICT v3 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
            const std::size_t qu = static_cast<std::size_t>(q);
            for (std::size_t t0 = 0; t0 < vec_len; t0 += kSubTile) {
                const std::size_t tend = std::min(vec_len, t0 + kSubTile);
                for (int p = 0; p < 2; ++p) {
                    const double* cp = C + static_cast<std::size_t>(p) * stride + qu;
                    const __m256d c0 = _mm256_set1_pd(cp[0]);
                    const __m256d c1 = _mm256_set1_pd(cp[1]);
                    const __m256d c2 = _mm256_set1_pd(cp[2]);
                    const __m256d c3 = _mm256_set1_pd(cp[3]);
                    double* OPENLBM_RESTRICT wp = ws[p];
                    for (std::size_t t = t0; t < tend; t += 4) {
                        __m256d xw = _mm256_loadu_pd(wp + t);
                        xw = _mm256_fnmadd_pd(c0, _mm256_loadu_pd(v0 + t), xw);
                        xw = _mm256_fnmadd_pd(c1, _mm256_loadu_pd(v1 + t), xw);
                        xw = _mm256_fnmadd_pd(c2, _mm256_loadu_pd(v2 + t), xw);
                        xw = _mm256_fnmadd_pd(c3, _mm256_loadu_pd(v3 + t), xw);
                        _mm256_storeu_pd(wp + t, xw);
                    }
                }
            }
            for (std::size_t t = vec_len; t < len; ++t) {
                const double vd0 = v0[t], vd1 = v1[t], vd2 = v2[t], vd3 = v3[t];
                for (int p = 0; p < 2; ++p) {
                    const double* cp = C + static_cast<std::size_t>(p) * stride + qu;
                    ws[p][t] = ws[p][t] - cp[0] * vd0 - cp[1] * vd1 - cp[2] * vd2 - cp[3] * vd3;
                }
            }
        }
        for (; q < count; ++q) {
            const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const std::size_t qu = static_cast<std::size_t>(q);
            const double sc0 = C[qu];
            const double sc1 = C[stride + qu];
            const __m256d c0 = _mm256_set1_pd(sc0);
            const __m256d c1 = _mm256_set1_pd(sc1);
            for (std::size_t t = 0; t < vec_len; t += 4) {
                const __m256d xv = _mm256_loadu_pd(vq + t);
                _mm256_storeu_pd(w0 + t, _mm256_fnmadd_pd(c0, xv, _mm256_loadu_pd(w0 + t)));
                _mm256_storeu_pd(w1 + t, _mm256_fnmadd_pd(c1, xv, _mm256_loadu_pd(w1 + t)));
            }
            for (std::size_t t = vec_len; t < len; ++t) {
                const double vd = vq[t];
                w0[t] -= sc0 * vd;
                w1[t] -= sc1 * vd;
            }
        }
#else
        for (; q < count; ++q) {
            const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const std::size_t qu = static_cast<std::size_t>(q);
            const double cq0 = C[qu];
            const double cq1 = C[stride + qu];
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (std::size_t t = 0; t < len; ++t) {
                const double vd = vq[t];
                w0[t] -= cq0 * vd;
                w1[t] -= cq1 * vd;
            }
        }
#endif
        return;
    }

    // s == 3
    {
        double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
        double* OPENLBM_RESTRICT w1 = std::assume_aligned<kCacheLineBytes>(W[1] + b);
        double* OPENLBM_RESTRICT w2 = std::assume_aligned<kCacheLineBytes>(W[2] + b);
        int q = 0;
#if OPENLBM_SOLVER_AVX2_FMA
        const std::size_t vec_len = len & ~std::size_t{3};
        double* ws[3] = {w0, w1, w2};
        for (; q + 4 <= count; q += 4) {
            const double* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const double* OPENLBM_RESTRICT v1 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
            const double* OPENLBM_RESTRICT v2 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
            const double* OPENLBM_RESTRICT v3 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
            const std::size_t qu = static_cast<std::size_t>(q);
            for (std::size_t t0 = 0; t0 < vec_len; t0 += kSubTile) {
                const std::size_t tend = std::min(vec_len, t0 + kSubTile);
                for (int p = 0; p < 3; ++p) {
                    const double* cp = C + static_cast<std::size_t>(p) * stride + qu;
                    const __m256d c0 = _mm256_set1_pd(cp[0]);
                    const __m256d c1 = _mm256_set1_pd(cp[1]);
                    const __m256d c2 = _mm256_set1_pd(cp[2]);
                    const __m256d c3 = _mm256_set1_pd(cp[3]);
                    double* OPENLBM_RESTRICT wp = ws[p];
                    for (std::size_t t = t0; t < tend; t += 4) {
                        __m256d xw = _mm256_loadu_pd(wp + t);
                        xw = _mm256_fnmadd_pd(c0, _mm256_loadu_pd(v0 + t), xw);
                        xw = _mm256_fnmadd_pd(c1, _mm256_loadu_pd(v1 + t), xw);
                        xw = _mm256_fnmadd_pd(c2, _mm256_loadu_pd(v2 + t), xw);
                        xw = _mm256_fnmadd_pd(c3, _mm256_loadu_pd(v3 + t), xw);
                        _mm256_storeu_pd(wp + t, xw);
                    }
                }
            }
            for (std::size_t t = vec_len; t < len; ++t) {
                const double vd0 = v0[t], vd1 = v1[t], vd2 = v2[t], vd3 = v3[t];
                for (int p = 0; p < 3; ++p) {
                    const double* cp = C + static_cast<std::size_t>(p) * stride + qu;
                    ws[p][t] = ws[p][t] - cp[0] * vd0 - cp[1] * vd1 - cp[2] * vd2 - cp[3] * vd3;
                }
            }
        }
        for (; q < count; ++q) {
            const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const std::size_t qu = static_cast<std::size_t>(q);
            const double sc0 = C[qu];
            const double sc1 = C[stride + qu];
            const double sc2 = C[2 * stride + qu];
            const __m256d c0 = _mm256_set1_pd(sc0);
            const __m256d c1 = _mm256_set1_pd(sc1);
            const __m256d c2 = _mm256_set1_pd(sc2);
            for (std::size_t t = 0; t < vec_len; t += 4) {
                const __m256d xv = _mm256_loadu_pd(vq + t);
                _mm256_storeu_pd(w0 + t, _mm256_fnmadd_pd(c0, xv, _mm256_loadu_pd(w0 + t)));
                _mm256_storeu_pd(w1 + t, _mm256_fnmadd_pd(c1, xv, _mm256_loadu_pd(w1 + t)));
                _mm256_storeu_pd(w2 + t, _mm256_fnmadd_pd(c2, xv, _mm256_loadu_pd(w2 + t)));
            }
            for (std::size_t t = vec_len; t < len; ++t) {
                const double vd = vq[t];
                w0[t] -= sc0 * vd;
                w1[t] -= sc1 * vd;
                w2[t] -= sc2 * vd;
            }
        }
#else
        for (; q < count; ++q) {
            const double* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const std::size_t qu = static_cast<std::size_t>(q);
            const double cq0 = C[qu];
            const double cq1 = C[stride + qu];
            const double cq2 = C[2 * stride + qu];
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (std::size_t t = 0; t < len; ++t) {
                const double vd = vq[t];
                w0[t] -= cq0 * vd;
                w1[t] -= cq1 * vd;
                w2[t] -= cq2 * vd;
            }
        }
#endif
    }
}

void float_basis_combine_tile_impl(const FloatSlabBasis& store, const double* c, int count,
                                   std::size_t b, std::size_t len,
                                   double* OPENLBM_RESTRICT out) noexcept {
    std::fill_n(out, len, 0.0);
    int i = 0;
    for (; i + 4 <= count; i += 4) {
        const float* OPENLBM_RESTRICT z0 = std::assume_aligned<kCacheLineBytes>(store.col(i) + b);
        const float* OPENLBM_RESTRICT z1 =
            std::assume_aligned<kCacheLineBytes>(store.col(i + 1) + b);
        const float* OPENLBM_RESTRICT z2 =
            std::assume_aligned<kCacheLineBytes>(store.col(i + 2) + b);
        const float* OPENLBM_RESTRICT z3 =
            std::assume_aligned<kCacheLineBytes>(store.col(i + 3) + b);
        const double c0 = c[i], c1 = c[i + 1], c2 = c[i + 2], c3 = c[i + 3];
        for (std::size_t t = 0; t < len; ++t) {
            out[t] += c0 * static_cast<double>(z0[t]) + c1 * static_cast<double>(z1[t]) +
                      c2 * static_cast<double>(z2[t]) + c3 * static_cast<double>(z3[t]);
        }
    }
    for (; i < count; ++i) {
        const float* OPENLBM_RESTRICT zi = std::assume_aligned<kCacheLineBytes>(store.col(i) + b);
        const double ci = c[i];
        for (std::size_t t = 0; t < len; ++t)
            out[t] += ci * static_cast<double>(zi[t]);
    }
}

namespace {

inline float safe_unit_to_float(double val) noexcept {
    constexpr double kMinNormal = static_cast<double>(std::numeric_limits<float>::min());
    if (!std::isfinite(val)) return 0.0f;
    if (std::abs(val) < kMinNormal) return 0.0f;
    return static_cast<float>(val);
}

inline void update_float_basis_tile_4col(double* OPENLBM_RESTRICT wp,
                                         const float* OPENLBM_RESTRICT v0,
                                         const float* OPENLBM_RESTRICT v1,
                                         const float* OPENLBM_RESTRICT v2,
                                         const float* OPENLBM_RESTRICT v3, double c0, double c1,
                                         double c2, double c3, std::size_t len) noexcept {
    wp = std::assume_aligned<kCacheLineBytes>(wp);
    v0 = std::assume_aligned<kCacheLineBytes>(v0);
    v1 = std::assume_aligned<kCacheLineBytes>(v1);
    v2 = std::assume_aligned<kCacheLineBytes>(v2);
    v3 = std::assume_aligned<kCacheLineBytes>(v3);
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
    for (std::size_t t = 0; t < len; ++t) {
        wp[t] = wp[t] - c0 * static_cast<double>(v0[t]) - c1 * static_cast<double>(v1[t]) -
                c2 * static_cast<double>(v2[t]) - c3 * static_cast<double>(v3[t]);
    }
}

} // namespace

void dot_float_basis_tile_s_impl(const FloatSlabBasis& V, int count, double* const* W, int s,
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

void update_float_basis_tile_s_impl(const FloatSlabBasis& V, const double* OPENLBM_RESTRICT C,
                                    int count, double* const* W, int s, std::size_t b,
                                    std::size_t len) noexcept {
    if (s == 4) {
        const std::size_t stride = static_cast<std::size_t>(count);
        double* OPENLBM_RESTRICT w0 = std::assume_aligned<kCacheLineBytes>(W[0] + b);
        double* OPENLBM_RESTRICT w1 = std::assume_aligned<kCacheLineBytes>(W[1] + b);
        double* OPENLBM_RESTRICT w2 = std::assume_aligned<kCacheLineBytes>(W[2] + b);
        double* OPENLBM_RESTRICT w3 = std::assume_aligned<kCacheLineBytes>(W[3] + b);
        int q = 0;
        for (; q + 4 <= count; q += 4) {
            const float* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const float* OPENLBM_RESTRICT v1 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 1) + b);
            const float* OPENLBM_RESTRICT v2 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 2) + b);
            const float* OPENLBM_RESTRICT v3 =
                std::assume_aligned<kCacheLineBytes>(V.col(q + 3) + b);
            const std::size_t qu = static_cast<std::size_t>(q);
            const double* c0 = C + qu;
            const double* c1 = C + stride + qu;
            const double* c2 = C + 2 * stride + qu;
            const double* c3 = C + 3 * stride + qu;
            update_float_basis_tile_4col(w0, v0, v1, v2, v3, c0[0], c0[1], c0[2], c0[3], len);
            update_float_basis_tile_4col(w1, v0, v1, v2, v3, c1[0], c1[1], c1[2], c1[3], len);
            update_float_basis_tile_4col(w2, v0, v1, v2, v3, c2[0], c2[1], c2[2], c2[3], len);
            update_float_basis_tile_4col(w3, v0, v1, v2, v3, c3[0], c3[1], c3[2], c3[3], len);
        }
        for (; q < count; ++q) {
            const float* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const std::size_t qu = static_cast<std::size_t>(q);
            const double cq0 = C[qu];
            const double cq1 = C[stride + qu];
            const double cq2 = C[2 * stride + qu];
            const double cq3 = C[3 * stride + qu];
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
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
            update_float_basis_tile_4col(w0, v0, v1, v2, v3, C[q], C[q + 1], C[q + 2], C[q + 3],
                                         len);
        }
        for (; q < count; ++q) {
            const float* OPENLBM_RESTRICT vq = std::assume_aligned<kCacheLineBytes>(V.col(q) + b);
            const double cq = C[q];
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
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
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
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
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (std::size_t t = 0; t < len; ++t) {
                const double vd = static_cast<double>(vq[t]);
                w0[t] -= cq0 * vd;
                w1[t] -= cq1 * vd;
                w2[t] -= cq2 * vd;
            }
        }
    }
}

double dot_tile_impl(const double* OPENLBM_RESTRICT a, const double* OPENLBM_RESTRICT b,
                     std::size_t len) noexcept {
    a = std::assume_aligned<kCacheLineBytes>(a);
    b = std::assume_aligned<kCacheLineBytes>(b);
    double s = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s)
#endif
    for (std::size_t t = 0; t < len; ++t) {
        s += a[t] * b[t];
    }
    return s;
}

double dot_float_tile_impl(const float* OPENLBM_RESTRICT a, const double* OPENLBM_RESTRICT b,
                           std::size_t len) noexcept {
    a = std::assume_aligned<kCacheLineBytes>(a);
    b = std::assume_aligned<kCacheLineBytes>(b);
    double s = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s)
#endif
    for (std::size_t t = 0; t < len; ++t) {
        s += static_cast<double>(a[t]) * b[t];
    }
    return s;
}

void axpy_tile_impl(double alpha, const double* OPENLBM_RESTRICT x, double* OPENLBM_RESTRICT y,
                    std::size_t len) noexcept {
    x = std::assume_aligned<kCacheLineBytes>(x);
    y = std::assume_aligned<kCacheLineBytes>(y);
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
    for (std::size_t t = 0; t < len; ++t) {
        y[t] += alpha * x[t];
    }
}

void axpy_float_tile_impl(double alpha, const float* OPENLBM_RESTRICT x, double* OPENLBM_RESTRICT y,
                          std::size_t len) noexcept {
    x = std::assume_aligned<kCacheLineBytes>(x);
    y = std::assume_aligned<kCacheLineBytes>(y);
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
    for (std::size_t t = 0; t < len; ++t) {
        y[t] += alpha * static_cast<double>(x[t]);
    }
}

void store_float_unit_tile_impl(const double* OPENLBM_RESTRICT w, double norm, double inv,
                                bool use_inv, float* OPENLBM_RESTRICT vnext,
                                std::size_t len) noexcept {
    vnext = std::assume_aligned<kCacheLineBytes>(vnext);
    if (use_inv) {
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
        for (std::size_t t = 0; t < len; ++t) {
            vnext[t] = safe_unit_to_float(w[t] * inv);
        }
    } else {
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
        for (std::size_t t = 0; t < len; ++t) {
            vnext[t] = safe_unit_to_float(w[t] / norm);
        }
    }
}

#if OPENLBM_SOLVER_AVX2_FMA
namespace {

inline double hsum_avx2(__m256d v) noexcept {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d sum2 = _mm_add_pd(lo, hi);
    const __m128d hi64 = _mm_unpackhi_pd(sum2, sum2);
    return _mm_cvtsd_f64(_mm_add_sd(sum2, hi64));
}

} // namespace
#endif

void gcrodr_cross_dot_tile_impl(const SlabBasis& V, int n_v_cols, const FloatSlabBasis& V_tilde,
                                int k_old, std::size_t b, std::size_t len,
                                double* OPENLBM_RESTRICT dst) noexcept {
    if (n_v_cols <= 0 || k_old <= 0 || len == 0) {
        return;
    }
    const std::size_t ku = static_cast<std::size_t>(k_old);
#if OPENLBM_SOLVER_AVX2_FMA
    const std::size_t len4 = len & ~static_cast<std::size_t>(3);
#endif
    int i = 0;
    for (; i + 4 <= n_v_cols; i += 4) {
        const double* OPENLBM_RESTRICT v0 = std::assume_aligned<kCacheLineBytes>(V.col(i) + b);
        const double* OPENLBM_RESTRICT v1 = std::assume_aligned<kCacheLineBytes>(V.col(i + 1) + b);
        const double* OPENLBM_RESTRICT v2 = std::assume_aligned<kCacheLineBytes>(V.col(i + 2) + b);
        const double* OPENLBM_RESTRICT v3 = std::assume_aligned<kCacheLineBytes>(V.col(i + 3) + b);
        double* OPENLBM_RESTRICT d0 = dst + static_cast<std::size_t>(i) * ku;
        double* OPENLBM_RESTRICT d1 = d0 + ku;
        double* OPENLBM_RESTRICT d2 = d1 + ku;
        double* OPENLBM_RESTRICT d3 = d2 + ku;

        int r = 0;
#if OPENLBM_SOLVER_AVX2_FMA
        // 4x3 register blocking uses 12 accumulators + 3 converted float vectors + 1 double vector
        // = 16 YMM registers, avoiding stack spills in the inner loop.
        for (; r + 3 <= k_old; r += 3) {
            const float* OPENLBM_RESTRICT vt0 =
                std::assume_aligned<kCacheLineBytes>(V_tilde.col(r) + b);
            const float* OPENLBM_RESTRICT vt1 =
                std::assume_aligned<kCacheLineBytes>(V_tilde.col(r + 1) + b);
            const float* OPENLBM_RESTRICT vt2 =
                std::assume_aligned<kCacheLineBytes>(V_tilde.col(r + 2) + b);
            __m256d a00 = _mm256_setzero_pd(), a01 = _mm256_setzero_pd(), a02 = _mm256_setzero_pd();
            __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd(), a12 = _mm256_setzero_pd();
            __m256d a20 = _mm256_setzero_pd(), a21 = _mm256_setzero_pd(), a22 = _mm256_setzero_pd();
            __m256d a30 = _mm256_setzero_pd(), a31 = _mm256_setzero_pd(), a32 = _mm256_setzero_pd();
            for (std::size_t t = 0; t < len4; t += 4) {
                const __m256d f0 = _mm256_cvtps_pd(_mm_load_ps(vt0 + t));
                const __m256d f1 = _mm256_cvtps_pd(_mm_load_ps(vt1 + t));
                const __m256d f2 = _mm256_cvtps_pd(_mm_load_ps(vt2 + t));

                const __m256d x0 = _mm256_load_pd(v0 + t);
                a00 = _mm256_fmadd_pd(x0, f0, a00);
                a01 = _mm256_fmadd_pd(x0, f1, a01);
                a02 = _mm256_fmadd_pd(x0, f2, a02);

                const __m256d x1 = _mm256_load_pd(v1 + t);
                a10 = _mm256_fmadd_pd(x1, f0, a10);
                a11 = _mm256_fmadd_pd(x1, f1, a11);
                a12 = _mm256_fmadd_pd(x1, f2, a12);

                const __m256d x2 = _mm256_load_pd(v2 + t);
                a20 = _mm256_fmadd_pd(x2, f0, a20);
                a21 = _mm256_fmadd_pd(x2, f1, a21);
                a22 = _mm256_fmadd_pd(x2, f2, a22);

                const __m256d x3 = _mm256_load_pd(v3 + t);
                a30 = _mm256_fmadd_pd(x3, f0, a30);
                a31 = _mm256_fmadd_pd(x3, f1, a31);
                a32 = _mm256_fmadd_pd(x3, f2, a32);
            }
            double s00 = hsum_avx2(a00), s01 = hsum_avx2(a01), s02 = hsum_avx2(a02);
            double s10 = hsum_avx2(a10), s11 = hsum_avx2(a11), s12 = hsum_avx2(a12);
            double s20 = hsum_avx2(a20), s21 = hsum_avx2(a21), s22 = hsum_avx2(a22);
            double s30 = hsum_avx2(a30), s31 = hsum_avx2(a31), s32 = hsum_avx2(a32);
            for (std::size_t t = len4; t < len; ++t) {
                const double f0 = static_cast<double>(vt0[t]);
                const double f1 = static_cast<double>(vt1[t]);
                const double f2 = static_cast<double>(vt2[t]);
                const double x0 = v0[t];
                const double x1 = v1[t];
                const double x2 = v2[t];
                const double x3 = v3[t];
                s00 += x0 * f0;
                s01 += x0 * f1;
                s02 += x0 * f2;
                s10 += x1 * f0;
                s11 += x1 * f1;
                s12 += x1 * f2;
                s20 += x2 * f0;
                s21 += x2 * f1;
                s22 += x2 * f2;
                s30 += x3 * f0;
                s31 += x3 * f1;
                s32 += x3 * f2;
            }
            const std::size_t ru = static_cast<std::size_t>(r);
            d0[ru] += s00;
            d0[ru + 1] += s01;
            d0[ru + 2] += s02;
            d1[ru] += s10;
            d1[ru + 1] += s11;
            d1[ru + 2] += s12;
            d2[ru] += s20;
            d2[ru + 1] += s21;
            d2[ru + 2] += s22;
            d3[ru] += s30;
            d3[ru + 1] += s31;
            d3[ru + 2] += s32;
        }
        if (r + 2 <= k_old) {
            const float* OPENLBM_RESTRICT vt0 =
                std::assume_aligned<kCacheLineBytes>(V_tilde.col(r) + b);
            const float* OPENLBM_RESTRICT vt1 =
                std::assume_aligned<kCacheLineBytes>(V_tilde.col(r + 1) + b);
            __m256d a00 = _mm256_setzero_pd(), a01 = _mm256_setzero_pd();
            __m256d a10 = _mm256_setzero_pd(), a11 = _mm256_setzero_pd();
            __m256d a20 = _mm256_setzero_pd(), a21 = _mm256_setzero_pd();
            __m256d a30 = _mm256_setzero_pd(), a31 = _mm256_setzero_pd();
            for (std::size_t t = 0; t < len4; t += 4) {
                const __m256d f0 = _mm256_cvtps_pd(_mm_load_ps(vt0 + t));
                const __m256d f1 = _mm256_cvtps_pd(_mm_load_ps(vt1 + t));
                const __m256d x0 = _mm256_load_pd(v0 + t);
                a00 = _mm256_fmadd_pd(x0, f0, a00);
                a01 = _mm256_fmadd_pd(x0, f1, a01);
                const __m256d x1 = _mm256_load_pd(v1 + t);
                a10 = _mm256_fmadd_pd(x1, f0, a10);
                a11 = _mm256_fmadd_pd(x1, f1, a11);
                const __m256d x2 = _mm256_load_pd(v2 + t);
                a20 = _mm256_fmadd_pd(x2, f0, a20);
                a21 = _mm256_fmadd_pd(x2, f1, a21);
                const __m256d x3 = _mm256_load_pd(v3 + t);
                a30 = _mm256_fmadd_pd(x3, f0, a30);
                a31 = _mm256_fmadd_pd(x3, f1, a31);
            }
            double s00 = hsum_avx2(a00), s01 = hsum_avx2(a01);
            double s10 = hsum_avx2(a10), s11 = hsum_avx2(a11);
            double s20 = hsum_avx2(a20), s21 = hsum_avx2(a21);
            double s30 = hsum_avx2(a30), s31 = hsum_avx2(a31);
            for (std::size_t t = len4; t < len; ++t) {
                const double f0 = static_cast<double>(vt0[t]);
                const double f1 = static_cast<double>(vt1[t]);
                s00 += v0[t] * f0;
                s01 += v0[t] * f1;
                s10 += v1[t] * f0;
                s11 += v1[t] * f1;
                s20 += v2[t] * f0;
                s21 += v2[t] * f1;
                s30 += v3[t] * f0;
                s31 += v3[t] * f1;
            }
            const std::size_t ru = static_cast<std::size_t>(r);
            d0[ru] += s00;
            d0[ru + 1] += s01;
            d1[ru] += s10;
            d1[ru + 1] += s11;
            d2[ru] += s20;
            d2[ru + 1] += s21;
            d3[ru] += s30;
            d3[ru + 1] += s31;
            r += 2;
        }
        if (r < k_old) {
            const float* OPENLBM_RESTRICT vtr =
                std::assume_aligned<kCacheLineBytes>(V_tilde.col(r) + b);
            __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
            __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
            for (std::size_t t = 0; t < len4; t += 4) {
                const __m256d fr = _mm256_cvtps_pd(_mm_load_ps(vtr + t));
                a0 = _mm256_fmadd_pd(_mm256_load_pd(v0 + t), fr, a0);
                a1 = _mm256_fmadd_pd(_mm256_load_pd(v1 + t), fr, a1);
                a2 = _mm256_fmadd_pd(_mm256_load_pd(v2 + t), fr, a2);
                a3 = _mm256_fmadd_pd(_mm256_load_pd(v3 + t), fr, a3);
            }
            double s0 = hsum_avx2(a0), s1 = hsum_avx2(a1);
            double s2 = hsum_avx2(a2), s3 = hsum_avx2(a3);
            for (std::size_t t = len4; t < len; ++t) {
                const double fr = static_cast<double>(vtr[t]);
                s0 += v0[t] * fr;
                s1 += v1[t] * fr;
                s2 += v2[t] * fr;
                s3 += v3[t] * fr;
            }
            const std::size_t ru = static_cast<std::size_t>(r);
            d0[ru] += s0;
            d1[ru] += s1;
            d2[ru] += s2;
            d3[ru] += s3;
        }
#else
        for (; r + 2 <= k_old; r += 2) {
            const float* OPENLBM_RESTRICT vt0 =
                std::assume_aligned<kCacheLineBytes>(V_tilde.col(r) + b);
            const float* OPENLBM_RESTRICT vt1 =
                std::assume_aligned<kCacheLineBytes>(V_tilde.col(r + 1) + b);
            double s00 = 0.0, s01 = 0.0;
            double s10 = 0.0, s11 = 0.0;
            double s20 = 0.0, s21 = 0.0;
            double s30 = 0.0, s31 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s00, s01, s10, s11, s20, s21, s30, s31)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                const double f0 = static_cast<double>(vt0[t]);
                const double f1 = static_cast<double>(vt1[t]);
                const double x0 = v0[t];
                const double x1 = v1[t];
                const double x2 = v2[t];
                const double x3 = v3[t];
                s00 += x0 * f0;
                s01 += x0 * f1;
                s10 += x1 * f0;
                s11 += x1 * f1;
                s20 += x2 * f0;
                s21 += x2 * f1;
                s30 += x3 * f0;
                s31 += x3 * f1;
            }
            const std::size_t ru = static_cast<std::size_t>(r);
            d0[ru] += s00;
            d0[ru + 1] += s01;
            d1[ru] += s10;
            d1[ru + 1] += s11;
            d2[ru] += s20;
            d2[ru + 1] += s21;
            d3[ru] += s30;
            d3[ru + 1] += s31;
        }
        for (; r < k_old; ++r) {
            const float* OPENLBM_RESTRICT vtr =
                std::assume_aligned<kCacheLineBytes>(V_tilde.col(r) + b);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s0, s1, s2, s3)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                const double fr = static_cast<double>(vtr[t]);
                s0 += v0[t] * fr;
                s1 += v1[t] * fr;
                s2 += v2[t] * fr;
                s3 += v3[t] * fr;
            }
            const std::size_t ru = static_cast<std::size_t>(r);
            d0[ru] += s0;
            d1[ru] += s1;
            d2[ru] += s2;
            d3[ru] += s3;
        }
#endif
    }
    for (; i < n_v_cols; ++i) {
        const double* OPENLBM_RESTRICT vi = std::assume_aligned<kCacheLineBytes>(V.col(i) + b);
        double* OPENLBM_RESTRICT di = dst + static_cast<std::size_t>(i) * ku;
        int r = 0;
        for (; r + 4 <= k_old; r += 4) {
            const float* OPENLBM_RESTRICT vt0 =
                std::assume_aligned<kCacheLineBytes>(V_tilde.col(r) + b);
            const float* OPENLBM_RESTRICT vt1 =
                std::assume_aligned<kCacheLineBytes>(V_tilde.col(r + 1) + b);
            const float* OPENLBM_RESTRICT vt2 =
                std::assume_aligned<kCacheLineBytes>(V_tilde.col(r + 2) + b);
            const float* OPENLBM_RESTRICT vt3 =
                std::assume_aligned<kCacheLineBytes>(V_tilde.col(r + 3) + b);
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
            const std::size_t ru = static_cast<std::size_t>(r);
            di[ru] += s0;
            di[ru + 1] += s1;
            di[ru + 2] += s2;
            di[ru + 3] += s3;
        }
        for (; r < k_old; ++r) {
            const float* OPENLBM_RESTRICT vtr =
                std::assume_aligned<kCacheLineBytes>(V_tilde.col(r) + b);
            double s = 0.0;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd reduction(+ : s)
#endif
            for (std::size_t t = 0; t < len; ++t) {
                s += vi[t] * static_cast<double>(vtr[t]);
            }
            di[static_cast<std::size_t>(r)] += s;
        }
    }
}

namespace {

constexpr std::size_t kPanelRows = 8;

inline void pack_double_basis_tile(const SlabBasis& src, int ncols, std::size_t b, std::size_t len,
                                   double* OPENLBM_RESTRICT pack_buf) noexcept {
    const std::size_t ncols_u = static_cast<std::size_t>(ncols);
    for (int i = 0; i < ncols; ++i) {
        const double* OPENLBM_RESTRICT col = std::assume_aligned<kCacheLineBytes>(src.col(i) + b);
        const std::size_t col_off = static_cast<std::size_t>(i) * kPanelRows;
        std::size_t t0 = 0;
        for (; t0 + kPanelRows <= len; t0 += kPanelRows) {
            double* OPENLBM_RESTRICT dst = pack_buf + t0 * ncols_u + col_off;
#if OPENLBM_SOLVER_AVX2_FMA
            const __m256d v0 = _mm256_load_pd(col + t0);
            const __m256d v1 = _mm256_load_pd(col + t0 + 4);
            _mm256_storeu_pd(dst, v0);
            _mm256_storeu_pd(dst + 4, v1);
#else
            for (std::size_t k = 0; k < kPanelRows; ++k) {
                dst[k] = col[t0 + k];
            }
#endif
        }
        if (t0 < len) {
            const std::size_t rem = len - t0;
            double* OPENLBM_RESTRICT dst = pack_buf + t0 * ncols_u + col_off;
            for (std::size_t k = 0; k < rem; ++k) {
                dst[k] = col[t0 + k];
            }
            for (std::size_t k = rem; k < kPanelRows; ++k) {
                dst[k] = 0.0;
            }
        }
    }
}

inline void pack_float_basis_tile(const FloatSlabBasis& src, int ncols, std::size_t b,
                                  std::size_t len, double* OPENLBM_RESTRICT pack_buf) noexcept {
    const std::size_t ncols_u = static_cast<std::size_t>(ncols);
    for (int i = 0; i < ncols; ++i) {
        const float* OPENLBM_RESTRICT col = std::assume_aligned<kCacheLineBytes>(src.col(i) + b);
        const std::size_t col_off = static_cast<std::size_t>(i) * kPanelRows;
        std::size_t t0 = 0;
        for (; t0 + kPanelRows <= len; t0 += kPanelRows) {
            double* OPENLBM_RESTRICT dst = pack_buf + t0 * ncols_u + col_off;
#if OPENLBM_SOLVER_AVX2_FMA
            const __m128 f0 = _mm_load_ps(col + t0);
            const __m128 f1 = _mm_load_ps(col + t0 + 4);
            _mm256_storeu_pd(dst, _mm256_cvtps_pd(f0));
            _mm256_storeu_pd(dst + 4, _mm256_cvtps_pd(f1));
#else
            for (std::size_t k = 0; k < kPanelRows; ++k) {
                dst[k] = static_cast<double>(col[t0 + k]);
            }
#endif
        }
        if (t0 < len) {
            const std::size_t rem = len - t0;
            double* OPENLBM_RESTRICT dst = pack_buf + t0 * ncols_u + col_off;
            for (std::size_t k = 0; k < rem; ++k) {
                dst[k] = static_cast<double>(col[t0 + k]);
            }
            for (std::size_t k = rem; k < kPanelRows; ++k) {
                dst[k] = 0.0;
            }
        }
    }
}

template <bool Accumulate>
inline void gemm_packed_8x4(const double* OPENLBM_RESTRICT pack_buf, int pack_ncols, int i_start,
                            int i_end, const double* OPENLBM_RESTRICT B, std::size_t b_stride,
                            int k_new, std::size_t len,
                            double* OPENLBM_RESTRICT out_tile) noexcept {
    const std::size_t pack_ncols_u = static_cast<std::size_t>(pack_ncols);

    for (std::size_t t0 = 0; t0 < len; t0 += kPanelRows) {
        const double* OPENLBM_RESTRICT panel = pack_buf + t0 * pack_ncols_u;
        const bool full_panel = (t0 + kPanelRows <= len);
        const std::size_t rem = full_panel ? kPanelRows : (len - t0);

        int r = 0;
        for (; r + 4 <= k_new; r += 4) {
            double* OPENLBM_RESTRICT c0 = out_tile + static_cast<std::size_t>(r) * len + t0;
            double* OPENLBM_RESTRICT c1 = c0 + len;
            double* OPENLBM_RESTRICT c2 = c1 + len;
            double* OPENLBM_RESTRICT c3 = c2 + len;
#if OPENLBM_SOLVER_AVX2_FMA
            if (full_panel) {
                __m256d a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;
                if constexpr (Accumulate) {
                    a0_lo = _mm256_loadu_pd(c0);
                    a0_hi = _mm256_loadu_pd(c0 + 4);
                    a1_lo = _mm256_loadu_pd(c1);
                    a1_hi = _mm256_loadu_pd(c1 + 4);
                    a2_lo = _mm256_loadu_pd(c2);
                    a2_hi = _mm256_loadu_pd(c2 + 4);
                    a3_lo = _mm256_loadu_pd(c3);
                    a3_hi = _mm256_loadu_pd(c3 + 4);
                } else {
                    a0_lo = _mm256_setzero_pd();
                    a0_hi = _mm256_setzero_pd();
                    a1_lo = _mm256_setzero_pd();
                    a1_hi = _mm256_setzero_pd();
                    a2_lo = _mm256_setzero_pd();
                    a2_hi = _mm256_setzero_pd();
                    a3_lo = _mm256_setzero_pd();
                    a3_hi = _mm256_setzero_pd();
                }
                for (int i = i_start; i < i_end; ++i) {
                    const double* a_ptr = panel + static_cast<std::size_t>(i) * kPanelRows;
                    const double* b_row =
                        B + static_cast<std::size_t>(i) * b_stride + static_cast<std::size_t>(r);
                    const __m256d p_lo = _mm256_loadu_pd(a_ptr);
                    const __m256d p_hi = _mm256_loadu_pd(a_ptr + 4);
                    const __m256d b0 = _mm256_broadcast_sd(b_row);
                    const __m256d b1 = _mm256_broadcast_sd(b_row + 1);
                    const __m256d b2 = _mm256_broadcast_sd(b_row + 2);
                    const __m256d b3 = _mm256_broadcast_sd(b_row + 3);
                    a0_lo = _mm256_fmadd_pd(p_lo, b0, a0_lo);
                    a0_hi = _mm256_fmadd_pd(p_hi, b0, a0_hi);
                    a1_lo = _mm256_fmadd_pd(p_lo, b1, a1_lo);
                    a1_hi = _mm256_fmadd_pd(p_hi, b1, a1_hi);
                    a2_lo = _mm256_fmadd_pd(p_lo, b2, a2_lo);
                    a2_hi = _mm256_fmadd_pd(p_hi, b2, a2_hi);
                    a3_lo = _mm256_fmadd_pd(p_lo, b3, a3_lo);
                    a3_hi = _mm256_fmadd_pd(p_hi, b3, a3_hi);
                }
                _mm256_storeu_pd(c0, a0_lo);
                _mm256_storeu_pd(c0 + 4, a0_hi);
                _mm256_storeu_pd(c1, a1_lo);
                _mm256_storeu_pd(c1 + 4, a1_hi);
                _mm256_storeu_pd(c2, a2_lo);
                _mm256_storeu_pd(c2 + 4, a2_hi);
                _mm256_storeu_pd(c3, a3_lo);
                _mm256_storeu_pd(c3 + 4, a3_hi);
            } else {
                alignas(32) double tmp[4][kPanelRows] = {};
                if constexpr (Accumulate) {
                    for (std::size_t k = 0; k < rem; ++k) {
                        tmp[0][k] = c0[k];
                        tmp[1][k] = c1[k];
                        tmp[2][k] = c2[k];
                        tmp[3][k] = c3[k];
                    }
                }
                __m256d a0_lo = _mm256_load_pd(tmp[0]);
                __m256d a0_hi = _mm256_load_pd(tmp[0] + 4);
                __m256d a1_lo = _mm256_load_pd(tmp[1]);
                __m256d a1_hi = _mm256_load_pd(tmp[1] + 4);
                __m256d a2_lo = _mm256_load_pd(tmp[2]);
                __m256d a2_hi = _mm256_load_pd(tmp[2] + 4);
                __m256d a3_lo = _mm256_load_pd(tmp[3]);
                __m256d a3_hi = _mm256_load_pd(tmp[3] + 4);
                for (int i = i_start; i < i_end; ++i) {
                    const double* a_ptr = panel + static_cast<std::size_t>(i) * kPanelRows;
                    const double* b_row =
                        B + static_cast<std::size_t>(i) * b_stride + static_cast<std::size_t>(r);
                    const __m256d p_lo = _mm256_loadu_pd(a_ptr);
                    const __m256d p_hi = _mm256_loadu_pd(a_ptr + 4);
                    const __m256d b0 = _mm256_broadcast_sd(b_row);
                    const __m256d b1 = _mm256_broadcast_sd(b_row + 1);
                    const __m256d b2 = _mm256_broadcast_sd(b_row + 2);
                    const __m256d b3 = _mm256_broadcast_sd(b_row + 3);
                    a0_lo = _mm256_fmadd_pd(p_lo, b0, a0_lo);
                    a0_hi = _mm256_fmadd_pd(p_hi, b0, a0_hi);
                    a1_lo = _mm256_fmadd_pd(p_lo, b1, a1_lo);
                    a1_hi = _mm256_fmadd_pd(p_hi, b1, a1_hi);
                    a2_lo = _mm256_fmadd_pd(p_lo, b2, a2_lo);
                    a2_hi = _mm256_fmadd_pd(p_hi, b2, a2_hi);
                    a3_lo = _mm256_fmadd_pd(p_lo, b3, a3_lo);
                    a3_hi = _mm256_fmadd_pd(p_hi, b3, a3_hi);
                }
                _mm256_store_pd(tmp[0], a0_lo);
                _mm256_store_pd(tmp[0] + 4, a0_hi);
                _mm256_store_pd(tmp[1], a1_lo);
                _mm256_store_pd(tmp[1] + 4, a1_hi);
                _mm256_store_pd(tmp[2], a2_lo);
                _mm256_store_pd(tmp[2] + 4, a2_hi);
                _mm256_store_pd(tmp[3], a3_lo);
                _mm256_store_pd(tmp[3] + 4, a3_hi);
                for (std::size_t k = 0; k < rem; ++k) {
                    c0[k] = tmp[0][k];
                    c1[k] = tmp[1][k];
                    c2[k] = tmp[2][k];
                    c3[k] = tmp[3][k];
                }
            }
#else
            double acc0[kPanelRows] = {};
            double acc1[kPanelRows] = {};
            double acc2[kPanelRows] = {};
            double acc3[kPanelRows] = {};
            if constexpr (Accumulate) {
                for (std::size_t k = 0; k < rem; ++k) {
                    acc0[k] = c0[k];
                    acc1[k] = c1[k];
                    acc2[k] = c2[k];
                    acc3[k] = c3[k];
                }
            }
            for (int i = i_start; i < i_end; ++i) {
                const double* a_ptr = panel + static_cast<std::size_t>(i) * kPanelRows;
                const double* b_row =
                    B + static_cast<std::size_t>(i) * b_stride + static_cast<std::size_t>(r);
                const double b0 = b_row[0];
                const double b1 = b_row[1];
                const double b2 = b_row[2];
                const double b3 = b_row[3];
                for (std::size_t k = 0; k < kPanelRows; ++k) {
                    const double ak = a_ptr[k];
                    acc0[k] += ak * b0;
                    acc1[k] += ak * b1;
                    acc2[k] += ak * b2;
                    acc3[k] += ak * b3;
                }
            }
            for (std::size_t k = 0; k < rem; ++k) {
                c0[k] = acc0[k];
                c1[k] = acc1[k];
                c2[k] = acc2[k];
                c3[k] = acc3[k];
            }
#endif
        }

        for (; r < k_new; ++r) {
            double* OPENLBM_RESTRICT cr = out_tile + static_cast<std::size_t>(r) * len + t0;
#if OPENLBM_SOLVER_AVX2_FMA
            if (full_panel) {
                __m256d a_lo = Accumulate ? _mm256_loadu_pd(cr) : _mm256_setzero_pd();
                __m256d a_hi = Accumulate ? _mm256_loadu_pd(cr + 4) : _mm256_setzero_pd();
                for (int i = i_start; i < i_end; ++i) {
                    const double* a_ptr = panel + static_cast<std::size_t>(i) * kPanelRows;
                    const double* b_ptr =
                        B + static_cast<std::size_t>(i) * b_stride + static_cast<std::size_t>(r);
                    const __m256d p_lo = _mm256_loadu_pd(a_ptr);
                    const __m256d p_hi = _mm256_loadu_pd(a_ptr + 4);
                    const __m256d br = _mm256_broadcast_sd(b_ptr);
                    a_lo = _mm256_fmadd_pd(p_lo, br, a_lo);
                    a_hi = _mm256_fmadd_pd(p_hi, br, a_hi);
                }
                _mm256_storeu_pd(cr, a_lo);
                _mm256_storeu_pd(cr + 4, a_hi);
            } else {
                alignas(32) double tmp[kPanelRows] = {};
                if constexpr (Accumulate) {
                    for (std::size_t k = 0; k < rem; ++k) {
                        tmp[k] = cr[k];
                    }
                }
                __m256d a_lo = _mm256_load_pd(tmp);
                __m256d a_hi = _mm256_load_pd(tmp + 4);
                for (int i = i_start; i < i_end; ++i) {
                    const double* a_ptr = panel + static_cast<std::size_t>(i) * kPanelRows;
                    const double* b_ptr =
                        B + static_cast<std::size_t>(i) * b_stride + static_cast<std::size_t>(r);
                    const __m256d p_lo = _mm256_loadu_pd(a_ptr);
                    const __m256d p_hi = _mm256_loadu_pd(a_ptr + 4);
                    const __m256d br = _mm256_broadcast_sd(b_ptr);
                    a_lo = _mm256_fmadd_pd(p_lo, br, a_lo);
                    a_hi = _mm256_fmadd_pd(p_hi, br, a_hi);
                }
                _mm256_store_pd(tmp, a_lo);
                _mm256_store_pd(tmp + 4, a_hi);
                for (std::size_t k = 0; k < rem; ++k) {
                    cr[k] = tmp[k];
                }
            }
#else
            double acc[kPanelRows] = {};
            if constexpr (Accumulate) {
                for (std::size_t k = 0; k < rem; ++k) {
                    acc[k] = cr[k];
                }
            }
            for (int i = i_start; i < i_end; ++i) {
                const double* a_ptr = panel + static_cast<std::size_t>(i) * kPanelRows;
                const double br =
                    B[static_cast<std::size_t>(i) * b_stride + static_cast<std::size_t>(r)];
                for (std::size_t k = 0; k < kPanelRows; ++k) {
                    acc[k] += a_ptr[k] * br;
                }
            }
            for (std::size_t k = 0; k < rem; ++k) {
                cr[k] = acc[k];
            }
#endif
        }
    }
}

inline void gcrodr_update_recycled_subtile_packed(
    SlabBasis& V, FloatSlabBasis& Z, FloatSlabBasis& V_tilde, int k_old, int m, int k_new,
    const double* OPENLBM_RESTRICT Q_C, std::size_t qc_stride, const double* OPENLBM_RESTRICT P_k,
    std::size_t pk_stride, std::size_t sub_b, std::size_t sub_len, double* OPENLBM_RESTRICT c_tile,
    double* OPENLBM_RESTRICT u_tile, double* OPENLBM_RESTRICT vt_tile,
    double* OPENLBM_RESTRICT pack_buf) noexcept {
    // Phase 1: Pack V(0..m) once into contiguous MR=8 micro-panels, then compute
    //   c_tile  = V(0..m) * Q_C
    //   vt_tile = V(k_old..m-1) * P_k(k_old..m-1, :)
    pack_double_basis_tile(V, m + 1, sub_b, sub_len, pack_buf);
    gemm_packed_8x4<false>(pack_buf, m + 1, 0, m + 1, Q_C, qc_stride, k_new, sub_len, c_tile);
    gemm_packed_8x4<false>(pack_buf, m + 1, k_old, m, P_k, pk_stride, k_new, sub_len, vt_tile);

    // Phase 2: Pack Z(0..m-1) once (FP32 -> FP64) and compute u_tile = Z(0..m-1) * P_k.
    if (m > 0) {
        pack_float_basis_tile(Z, m, sub_b, sub_len, pack_buf);
        gemm_packed_8x4<false>(pack_buf, m, 0, m, P_k, pk_stride, k_new, sub_len, u_tile);
    } else {
        std::fill_n(u_tile, sub_len * static_cast<std::size_t>(k_new), 0.0);
    }

    // Phase 3: Pack V_tilde(0..k_old-1) once (FP32 -> FP64) and accumulate
    //   vt_tile += V_tilde(0..k_old-1) * P_k(0..k_old-1, :)
    if (k_old > 0) {
        pack_float_basis_tile(V_tilde, k_old, sub_b, sub_len, pack_buf);
        gemm_packed_8x4<true>(pack_buf, k_old, 0, k_old, P_k, pk_stride, k_new, sub_len, vt_tile);
    }

    // Phase 4: Write c_tile, u_tile, and vt_tile back once into V, Z, and V_tilde.
    for (int r = 0; r < k_new; ++r) {
        const double* OPENLBM_RESTRICT cr = c_tile + static_cast<std::size_t>(r) * sub_len;
        const double* OPENLBM_RESTRICT ur = u_tile + static_cast<std::size_t>(r) * sub_len;
        const double* OPENLBM_RESTRICT vtr = vt_tile + static_cast<std::size_t>(r) * sub_len;
        double* OPENLBM_RESTRICT vr_dst = std::assume_aligned<kCacheLineBytes>(V.col(r) + sub_b);
        float* OPENLBM_RESTRICT zr_dst = std::assume_aligned<kCacheLineBytes>(Z.col(r) + sub_b);
        float* OPENLBM_RESTRICT vtr_dst =
            std::assume_aligned<kCacheLineBytes>(V_tilde.col(r) + sub_b);
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
        for (std::size_t t = 0; t < sub_len; ++t) {
            vr_dst[t] = cr[t];
            zr_dst[t] = static_cast<float>(ur[t]);
            vtr_dst[t] = static_cast<float>(vtr[t]);
        }
    }
}

template <std::size_t FixedLen>
inline void gcrodr_update_recycled_subtile_compact(
    SlabBasis& V, FloatSlabBasis& Z, FloatSlabBasis& V_tilde, int k_old, int m, int k_new,
    const double* OPENLBM_RESTRICT Q_C, std::size_t qc_stride, const double* OPENLBM_RESTRICT P_k,
    std::size_t pk_stride, std::size_t sub_b, std::size_t dynamic_len,
    double* OPENLBM_RESTRICT c_tile, double* OPENLBM_RESTRICT u_tile,
    double* OPENLBM_RESTRICT vt_tile) noexcept {
    const std::size_t sub_len = (FixedLen > 0) ? FixedLen : dynamic_len;
    const std::size_t panel_elems = sub_len * static_cast<std::size_t>(k_new);
    std::fill_n(c_tile, panel_elems, 0.0);
    std::fill_n(u_tile, panel_elems, 0.0);
    std::fill_n(vt_tile, panel_elems, 0.0);

    // C_new = V(0..m) * Q_C; Vtilde_new += V(k_old..m-1) * P_k(k_old..m-1, :)
    for (int i = 0; i <= m; ++i) {
        const double* OPENLBM_RESTRICT vi = std::assume_aligned<kCacheLineBytes>(V.col(i) + sub_b);
        const double* OPENLBM_RESTRICT q_row = Q_C + static_cast<std::size_t>(i) * qc_stride;
        const bool in_varn = (i >= k_old && i < m);
        const double* OPENLBM_RESTRICT p_row =
            in_varn ? (P_k + static_cast<std::size_t>(i) * pk_stride) : nullptr;
        int r = 0;
        for (; r + 4 <= k_new; r += 4) {
            const double q0 = q_row[r], q1 = q_row[r + 1], q2 = q_row[r + 2], q3 = q_row[r + 3];
            double* OPENLBM_RESTRICT c0 = c_tile + static_cast<std::size_t>(r) * sub_len;
            double* OPENLBM_RESTRICT c1 = c0 + sub_len;
            double* OPENLBM_RESTRICT c2 = c1 + sub_len;
            double* OPENLBM_RESTRICT c3 = c2 + sub_len;
            if (in_varn) {
                const double p0 = p_row[r], p1 = p_row[r + 1], p2 = p_row[r + 2], p3 = p_row[r + 3];
                double* OPENLBM_RESTRICT vt0 = vt_tile + static_cast<std::size_t>(r) * sub_len;
                double* OPENLBM_RESTRICT vt1 = vt0 + sub_len;
                double* OPENLBM_RESTRICT vt2 = vt1 + sub_len;
                double* OPENLBM_RESTRICT vt3 = vt2 + sub_len;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
                for (std::size_t t = 0; t < sub_len; ++t) {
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
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
                for (std::size_t t = 0; t < sub_len; ++t) {
                    const double vit = vi[t];
                    c0[t] += q0 * vit;
                    c1[t] += q1 * vit;
                    c2[t] += q2 * vit;
                    c3[t] += q3 * vit;
                }
            }
        }
        for (; r < k_new; ++r) {
            const double qr = q_row[r];
            double* OPENLBM_RESTRICT cr = c_tile + static_cast<std::size_t>(r) * sub_len;
            if (in_varn) {
                const double pr = p_row[r];
                double* OPENLBM_RESTRICT vtr = vt_tile + static_cast<std::size_t>(r) * sub_len;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
                for (std::size_t t = 0; t < sub_len; ++t) {
                    const double vit = vi[t];
                    cr[t] += qr * vit;
                    vtr[t] += pr * vit;
                }
            } else {
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
                for (std::size_t t = 0; t < sub_len; ++t) {
                    cr[t] += qr * vi[t];
                }
            }
        }
    }

    // U_new = Z(0..m-1) * P_k
    for (int i = 0; i < m; ++i) {
        const float* OPENLBM_RESTRICT zi = std::assume_aligned<kCacheLineBytes>(Z.col(i) + sub_b);
        const double* OPENLBM_RESTRICT p_row = P_k + static_cast<std::size_t>(i) * pk_stride;
        int r = 0;
        for (; r + 4 <= k_new; r += 4) {
            const double p0 = p_row[r], p1 = p_row[r + 1], p2 = p_row[r + 2], p3 = p_row[r + 3];
            double* OPENLBM_RESTRICT u0 = u_tile + static_cast<std::size_t>(r) * sub_len;
            double* OPENLBM_RESTRICT u1 = u0 + sub_len;
            double* OPENLBM_RESTRICT u2 = u1 + sub_len;
            double* OPENLBM_RESTRICT u3 = u2 + sub_len;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (std::size_t t = 0; t < sub_len; ++t) {
                const double zit = static_cast<double>(zi[t]);
                u0[t] += p0 * zit;
                u1[t] += p1 * zit;
                u2[t] += p2 * zit;
                u3[t] += p3 * zit;
            }
        }
        for (; r < k_new; ++r) {
            const double pr = p_row[r];
            double* OPENLBM_RESTRICT ur = u_tile + static_cast<std::size_t>(r) * sub_len;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (std::size_t t = 0; t < sub_len; ++t) {
                ur[t] += pr * static_cast<double>(zi[t]);
            }
        }
    }

    // Vtilde_new += V_tilde(0..k_old-1) * P_k(0..k_old-1, :)
    for (int i = 0; i < k_old; ++i) {
        const float* OPENLBM_RESTRICT vti =
            std::assume_aligned<kCacheLineBytes>(V_tilde.col(i) + sub_b);
        const double* OPENLBM_RESTRICT p_row = P_k + static_cast<std::size_t>(i) * pk_stride;
        int r = 0;
        for (; r + 4 <= k_new; r += 4) {
            const double p0 = p_row[r], p1 = p_row[r + 1], p2 = p_row[r + 2], p3 = p_row[r + 3];
            double* OPENLBM_RESTRICT vt0 = vt_tile + static_cast<std::size_t>(r) * sub_len;
            double* OPENLBM_RESTRICT vt1 = vt0 + sub_len;
            double* OPENLBM_RESTRICT vt2 = vt1 + sub_len;
            double* OPENLBM_RESTRICT vt3 = vt2 + sub_len;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (std::size_t t = 0; t < sub_len; ++t) {
                const double vtit = static_cast<double>(vti[t]);
                vt0[t] += p0 * vtit;
                vt1[t] += p1 * vtit;
                vt2[t] += p2 * vtit;
                vt3[t] += p3 * vtit;
            }
        }
        for (; r < k_new; ++r) {
            const double pr = p_row[r];
            double* OPENLBM_RESTRICT vtr = vt_tile + static_cast<std::size_t>(r) * sub_len;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (std::size_t t = 0; t < sub_len; ++t) {
                vtr[t] += pr * static_cast<double>(vti[t]);
            }
        }
    }

    // Write back into the first k_new columns of V, Z, and V_tilde
    for (int r = 0; r < k_new; ++r) {
        const double* OPENLBM_RESTRICT cr = c_tile + static_cast<std::size_t>(r) * sub_len;
        const double* OPENLBM_RESTRICT ur = u_tile + static_cast<std::size_t>(r) * sub_len;
        const double* OPENLBM_RESTRICT vtr = vt_tile + static_cast<std::size_t>(r) * sub_len;
        double* OPENLBM_RESTRICT vr_dst = std::assume_aligned<kCacheLineBytes>(V.col(r) + sub_b);
        float* OPENLBM_RESTRICT zr_dst = std::assume_aligned<kCacheLineBytes>(Z.col(r) + sub_b);
        float* OPENLBM_RESTRICT vtr_dst =
            std::assume_aligned<kCacheLineBytes>(V_tilde.col(r) + sub_b);
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
        for (std::size_t t = 0; t < sub_len; ++t) {
            vr_dst[t] = cr[t];
            zr_dst[t] = static_cast<float>(ur[t]);
            vtr_dst[t] = static_cast<float>(vtr[t]);
        }
    }
}

} // namespace

void gcrodr_update_recycled_tile_impl(
    SlabBasis& V, FloatSlabBasis& Z, FloatSlabBasis& V_tilde, int k_old, int m, int k_new,
    const double* OPENLBM_RESTRICT Q_C, int qc_cols, const double* OPENLBM_RESTRICT P_k,
    int pk_cols, std::size_t b, std::size_t len, double* OPENLBM_RESTRICT c_tile,
    double* OPENLBM_RESTRICT u_tile, double* OPENLBM_RESTRICT vt_tile,
    double* OPENLBM_RESTRICT pack_buf) noexcept {
    if (k_new <= 0 || len == 0) return;

    using detail::kRecycleSubTileSize;
    const std::size_t qc_stride = static_cast<std::size_t>(qc_cols);
    const std::size_t pk_stride = static_cast<std::size_t>(pk_cols);

    std::size_t sub_off = 0;
    if (pack_buf != nullptr) {
        for (; sub_off + kRecycleSubTileSize <= len; sub_off += kRecycleSubTileSize) {
            gcrodr_update_recycled_subtile_packed(V, Z, V_tilde, k_old, m, k_new, Q_C, qc_stride,
                                                  P_k, pk_stride, b + sub_off, kRecycleSubTileSize,
                                                  c_tile, u_tile, vt_tile, pack_buf);
        }
        if (sub_off < len) {
            gcrodr_update_recycled_subtile_packed(V, Z, V_tilde, k_old, m, k_new, Q_C, qc_stride,
                                                  P_k, pk_stride, b + sub_off, len - sub_off,
                                                  c_tile, u_tile, vt_tile, pack_buf);
        }
        return;
    }

    for (; sub_off + kRecycleSubTileSize <= len; sub_off += kRecycleSubTileSize) {
        gcrodr_update_recycled_subtile_compact<kRecycleSubTileSize>(
            V, Z, V_tilde, k_old, m, k_new, Q_C, qc_stride, P_k, pk_stride, b + sub_off,
            kRecycleSubTileSize, c_tile, u_tile, vt_tile);
    }
    if (sub_off < len) {
        gcrodr_update_recycled_subtile_compact<0>(V, Z, V_tilde, k_old, m, k_new, Q_C, qc_stride,
                                                  P_k, pk_stride, b + sub_off, len - sub_off,
                                                  c_tile, u_tile, vt_tile);
    }
}

detail::BicgstabKernelResult solve_bicgstab_ex_impl(const detail::BicgstabKernelArgs& args) {
    const std::size_t N = args.N;
    const double* OPENLBM_RESTRICT b = args.b;
    const double* OPENLBM_RESTRICT r_hat = args.r_hat;
    double* OPENLBM_RESTRICT r = args.r;
    double* OPENLBM_RESTRICT p = args.p;
    double* OPENLBM_RESTRICT v = args.v;
    double* OPENLBM_RESTRICT s = args.s;
    double* OPENLBM_RESTRICT t = args.t;
    double* OPENLBM_RESTRICT y = args.y;
    double* OPENLBM_RESTRICT z = args.z;
    double* OPENLBM_RESTRICT u_tmp = args.u_tmp;
    double* OPENLBM_RESTRICT x_spec = args.x_spec;

    detail::BicgstabKernelResult res;
    res.phys_abs_res = args.use_unscaled ? args.b_norm : args.b_sc_norm;
    res.phys_rel_res = 1.0;
    res.pinned_abs_res = args.use_unscaled ? args.b_norm : args.b_sc_norm;
    res.pinned_rel_res = 1.0;

    const int num_threads = args.op.num_threads();
    auto apply_scaled_precond = [&](const double* in, double* precond_out, double* out) {
        scale_vec_impl(in, args.eq_inv_w, u_tmp, N, num_threads);
        args.op.apply_preconditioner(u_tmp, precond_out);
        args.op.apply_steady(precond_out, u_tmp);
        scale_vec_impl(u_tmp, args.eq_w, out, N, num_threads);
        ++res.matvecs;
    };

    auto eval_residuals = [&]() {
        detail::eval_physical_and_pinned_residuals(
            args.eq_w, args.op, x_spec, b, args.b_norm, args.b_sc_norm, args.use_unscaled,
            args.pi0_off, args.pin_rate, u_tmp, u_tmp, N, res.matvecs, res.phys_abs_res,
            res.phys_rel_res, res.pinned_abs_res, res.pinned_rel_res, norm2_impl);
    };

    double rho = 1.0, alpha = 1.0, omega = 1.0;

    for (int k = 1; k <= args.max_iter; ++k) {
        res.iter = k;
        const double rho_new = dot_impl(r_hat, r, N);
        if (std::abs(rho_new) < 1e-300) break;

        if (k == 1) {
            std::copy_n(r, N, p);
        } else {
            const double beta = (rho_new / rho) * (alpha / omega);
            for (std::size_t i = 0; i < N; ++i) {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
        }
        rho = rho_new;

        apply_scaled_precond(p, y, v);

        const double rv = dot_impl(r_hat, v, N);
        if (std::abs(rv) < 1e-300) break;
        alpha = rho / rv;

        for (std::size_t i = 0; i < N; ++i) {
            s[i] = r[i] - alpha * v[i];
        }
        axpy_impl(alpha * args.b_sc_norm, y, x_spec, N);
        if (norm2_impl(s, N) <= args.trigger_tol) {
            eval_residuals();
            if (std::isfinite(res.pinned_rel_res) && res.pinned_rel_res <= args.tol) {
                res.pinned_converged = 1;
                break;
            }
        }

        apply_scaled_precond(s, z, t);

        const double tt = dot_impl(t, t, N);
        if (tt < 1e-300) break;
        omega = dot_impl(t, s, N) / tt;

        const double omega_scaled = omega * args.b_sc_norm;
        for (std::size_t i = 0; i < N; ++i) {
            x_spec[i] += omega_scaled * z[i];
            r[i] = s[i] - omega * t[i];
        }

        if (norm2_impl(r, N) <= args.trigger_tol) {
            eval_residuals();
            if (std::isfinite(res.pinned_rel_res) && res.pinned_rel_res <= args.tol) {
                res.pinned_converged = 1;
                break;
            }
        }
        if (std::abs(omega) < 1e-300) break;
    }

    if (!res.pinned_converged) {
        eval_residuals();
        if (std::isfinite(res.pinned_rel_res) && res.pinned_rel_res <= args.tol) {
            res.pinned_converged = 1;
        }
    }
    return res;
}

} // namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE
