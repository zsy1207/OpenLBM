#ifndef OPENLBM_SPLIT_COMPLEX_DENSE_HPP
#define OPENLBM_SPLIT_COMPLEX_DENSE_HPP

// Dense complex kernels on split storage used by the zonal-mean preconditioner.
//
// A complex rows x cols matrix with leading dimension ld is stored column by column, each
// column as ld real parts followed by ld imaginary parts:
//   Re A(i, j) = a[2 * j * ld + i],   Im A(i, j) = a[(2 * j + 1) * ld + i].
// Complex vectors are a pair of real arrays (re, im). Every inner loop is then a unit-stride
// real multiply-add, which compilers vectorize without shuffles or reductions.
// ld is a multiple of kPad; padding rows must hold zeros and may be swept freely.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

#include "openlbm/portability.hpp"

namespace openlbm::detail {

constexpr int kSplitPad = 8;
constexpr int kSplitBlock = 32;    // LU panel width
constexpr int kSplitRowTile = 128; // row tile of the trailing update (keeps panels in L1/L2)

constexpr int split_ld(int n) noexcept {
    return (n + kSplitPad - 1) / kSplitPad * kSplitPad;
}

constexpr std::size_t split_size(int rows, int cols) noexcept {
    return 2 * static_cast<std::size_t>(split_ld(rows)) * static_cast<std::size_t>(cols);
}

} // namespace openlbm::detail

#ifdef OPENLBM_KERNEL_NAMESPACE
namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE {
using openlbm::detail::kSplitBlock;
using openlbm::detail::kSplitPad;
using openlbm::detail::kSplitRowTile;
using openlbm::detail::split_ld;
using openlbm::detail::split_size;
#else
namespace openlbm::detail {
#endif

// y (+)= A(:, 0:NC) * x for NC consecutive columns; a points at the first row to update.
template <int NC, bool Accumulate = true, typename R>
inline void split_axpy_columns(int len, const R* OPENLBM_RESTRICT a, std::size_t ld, const R* xr,
                               const R* xi, R* OPENLBM_RESTRICT yr,
                               R* OPENLBM_RESTRICT yi) noexcept {
    static_assert(NC == 1 || NC == 4);
    const R* OPENLBM_RESTRICT r0 = a;
    const R* OPENLBM_RESTRICT i0 = a + ld;
    const R xr0 = xr[0], xi0 = xi[0];
    if constexpr (NC == 1) {
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
        for (int t = 0; t < len; ++t) {
            const R dr = r0[t] * xr0 - i0[t] * xi0;
            const R di = r0[t] * xi0 + i0[t] * xr0;
            if constexpr (Accumulate) {
                yr[t] += dr;
                yi[t] += di;
            } else {
                yr[t] = dr;
                yi[t] = di;
            }
        }
    } else {
        const R* OPENLBM_RESTRICT r1 = a + 2 * ld;
        const R* OPENLBM_RESTRICT i1 = a + 3 * ld;
        const R* OPENLBM_RESTRICT r2 = a + 4 * ld;
        const R* OPENLBM_RESTRICT i2 = a + 5 * ld;
        const R* OPENLBM_RESTRICT r3 = a + 6 * ld;
        const R* OPENLBM_RESTRICT i3 = a + 7 * ld;
        const R xr1 = xr[1], xi1 = xi[1], xr2 = xr[2], xi2 = xi[2], xr3 = xr[3], xi3 = xi[3];
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
        for (int t = 0; t < len; ++t) {
            const R dr = r0[t] * xr0 - i0[t] * xi0 + r1[t] * xr1 - i1[t] * xi1 + r2[t] * xr2 -
                         i2[t] * xi2 + r3[t] * xr3 - i3[t] * xi3;
            const R di = r0[t] * xi0 + i0[t] * xr0 + r1[t] * xi1 + i1[t] * xr1 + r2[t] * xi2 +
                         i2[t] * xr2 + r3[t] * xi3 + i3[t] * xr3;
            if constexpr (Accumulate) {
                yr[t] += dr;
                yi[t] += di;
            } else {
                yr[t] = dr;
                yi[t] = di;
            }
        }
    }
}

// y += sign * A * x for a rows x cols block whose first element is a (row offset included).
template <typename R>
inline void split_gemv(int rows, int cols, const R* a, std::size_t ld, const R* xr, const R* xi,
                       R* yr, R* yi, R sign = R(1)) noexcept {
    int j = 0;
    for (; j + 4 <= cols; j += 4) {
        const R cr[4] = {sign * xr[j], sign * xr[j + 1], sign * xr[j + 2], sign * xr[j + 3]};
        const R ci[4] = {sign * xi[j], sign * xi[j + 1], sign * xi[j + 2], sign * xi[j + 3]};
        split_axpy_columns<4>(rows, a + 2 * static_cast<std::size_t>(j) * ld, ld, cr, ci, yr, yi);
    }
    for (; j < cols; ++j) {
        const R cr = sign * xr[j];
        const R ci = sign * xi[j];
        split_axpy_columns<1>(rows, a + 2 * static_cast<std::size_t>(j) * ld, ld, &cr, &ci, yr, yi);
    }
}

// y = sign * A * x (overwrites y without requiring caller zero-fill; x and y must not alias).
template <typename R>
inline void split_gemv_assign(int rows, int cols, const R* a, std::size_t ld, const R* xr,
                              const R* xi, R* yr, R* yi, R sign = R(1)) noexcept {
    if (cols <= 0) {
        std::fill_n(yr, rows, R(0));
        std::fill_n(yi, rows, R(0));
        return;
    }
    int j = 0;
    if (cols >= 4) {
        const R cr[4] = {sign * xr[0], sign * xr[1], sign * xr[2], sign * xr[3]};
        const R ci[4] = {sign * xi[0], sign * xi[1], sign * xi[2], sign * xi[3]};
        split_axpy_columns<4, false>(rows, a, ld, cr, ci, yr, yi);
        j = 4;
    } else {
        const R cr = sign * xr[0];
        const R ci = sign * xi[0];
        split_axpy_columns<1, false>(rows, a, ld, &cr, &ci, yr, yi);
        j = 1;
    }
    for (; j + 4 <= cols; j += 4) {
        const R cr[4] = {sign * xr[j], sign * xr[j + 1], sign * xr[j + 2], sign * xr[j + 3]};
        const R ci[4] = {sign * xi[j], sign * xi[j + 1], sign * xi[j + 2], sign * xi[j + 3]};
        split_axpy_columns<4, true>(rows, a + 2 * static_cast<std::size_t>(j) * ld, ld, cr, ci, yr,
                                    yi);
    }
    for (; j < cols; ++j) {
        const R cr = sign * xr[j];
        const R ci = sign * xi[j];
        split_axpy_columns<1, true>(rows, a + 2 * static_cast<std::size_t>(j) * ld, ld, &cr, &ci,
                                    yr, yi);
    }
}

// C += sign * A * B with A rows x inner, B inner x cols; tiled over rows of A and C.
template <typename R>
inline void split_gemm(int rows, int cols, int inner, const R* a, std::size_t lda, const R* b,
                       std::size_t ldb, R* c, std::size_t ldc, R sign = R(1)) noexcept {
    for (int i0 = 0; i0 < rows; i0 += kSplitRowTile) {
        const int len = std::min(kSplitRowTile, rows - i0);
        for (int j = 0; j < cols; ++j) {
            const R* bj = b + 2 * static_cast<std::size_t>(j) * ldb;
            R* cj = c + 2 * static_cast<std::size_t>(j) * ldc + i0;
            split_gemv(len, inner, a + i0, lda, bj, bj + ldb, cj, cj + ldc, sign);
        }
    }
}

// In-place LU with partial pivoting: P A = L U, perm[i] = source row of row i.
// Each kSplitBlock diagonal block of L and U is replaced by its inverse, so that solves
// reduce to matrix-vector products. Returns false if a pivot vanished or was not finite
// (tiny pivots are replaced to keep the factors usable as an approximate inverse).
template <typename R> bool split_lu_factor(int n, R* a, std::size_t ld, int* perm) noexcept {
    const auto col = [&](int j) noexcept { return a + 2 * static_cast<std::size_t>(j) * ld; };
    const auto swap_rows = [&](int j0, int j1, int p, int q) noexcept {
        for (int j = j0; j < j1; ++j) {
            R* c = col(j);
            std::swap(c[p], c[q]);
            std::swap(c[ld + p], c[ld + q]);
        }
    };
    bool ok = true;
    int swaps[kSplitBlock];
    R tr[kSplitBlock], ti[kSplitBlock];
    const int nrow = static_cast<int>(ld);
    for (int i = 0; i < n; ++i)
        perm[i] = i;

    for (int p = 0; p < n; p += kSplitBlock) {
        const int pb = std::min(kSplitBlock, n - p);
        const int pe = p + pb;

        // Unblocked panel factorization
        for (int k = p; k < pe; ++k) {
            R* ck = col(k);
            int piv = k;
            R best = R(-1);
            for (int i = k; i < n; ++i) {
                const R mag = ck[i] * ck[i] + ck[ld + i] * ck[ld + i];
                if (mag > best) {
                    best = mag;
                    piv = i;
                }
            }
            swaps[k - p] = piv;
            if (piv != k) {
                swap_rows(p, pe, k, piv);
                std::swap(perm[k], perm[piv]);
            }
            if (!(best > R(1e-30))) {
                ok = false;
                ck[k] = R(1e-15);
                ck[ld + k] = R(0);
                best = R(1e-30);
            }
            const R dr = ck[k] / best;
            const R di = -ck[ld + k] / best;
            for (int i = k + 1; i < n; ++i) {
                const R re = ck[i] * dr - ck[ld + i] * di;
                const R im = ck[i] * di + ck[ld + i] * dr;
                ck[i] = re;
                ck[ld + i] = im;
            }
            for (int j = k + 1; j < pe; ++j) {
                R* cj = col(j);
                const R xr = -cj[k];
                const R xi = -cj[ld + k];
                split_axpy_columns<1>(nrow - (k + 1), ck + k + 1, ld, &xr, &xi, cj + k + 1,
                                      cj + ld + k + 1);
            }
        }
        for (int k = p; k < pe; ++k) {
            const int piv = swaps[k - p];
            if (piv == k) continue;
            swap_rows(0, p, k, piv);
            swap_rows(pe, n, k, piv);
        }

        // Invert the unit lower triangle in place (strictly lower part), column by column
        for (int j = pe - 1; j >= p; --j) {
            // Column j of L^{-1}: -Linv(j+1:, j+1:) * L(j+1:, j)
            R* cj = col(j);
            const int len = pe - j - 1;
            for (int i = 0; i < len; ++i) {
                tr[i] = -cj[j + 1 + i];
                ti[i] = -cj[ld + j + 1 + i];
                cj[j + 1 + i] = tr[i];
                cj[ld + j + 1 + i] = ti[i];
            }
            for (int c = 0; c + 1 < len; ++c) {
                const R* cc = col(j + 1 + c) + j + 2 + c;
                split_axpy_columns<1>(len - c - 1, cc, ld, &tr[c], &ti[c], cj + j + 2 + c,
                                      cj + ld + j + 2 + c);
            }
        }
        // Invert the upper triangle in place (diagonal included)
        for (int j = p; j < pe; ++j) {
            R* cj = col(j);
            const R mag = cj[j] * cj[j] + cj[ld + j] * cj[ld + j];
            const R dr = cj[j] / mag;
            const R di = -cj[ld + j] / mag;
            const int len = j - p;
            for (int i = 0; i < len; ++i) {
                const R ur = cj[p + i], ui = cj[ld + p + i];
                tr[i] = -(ur * dr - ui * di);
                ti[i] = -(ur * di + ui * dr);
                cj[p + i] = R(0);
                cj[ld + p + i] = R(0);
            }
            for (int c = 0; c < len; ++c) {
                split_axpy_columns<1>(c + 1, col(p + c) + p, ld, &tr[c], &ti[c], cj + p,
                                      cj + ld + p);
            }
            cj[j] = dr;
            cj[ld + j] = di;
        }

        // U12 = L11^{-1} A12, then trailing update A22 -= L21 * U12
        for (int j = pe; j < n; ++j) {
            R* cj = col(j);
            for (int i = 0; i < pb; ++i) {
                tr[i] = cj[p + i];
                ti[i] = cj[ld + p + i];
            }
            for (int c = 0; c + 1 < pb; ++c) {
                split_axpy_columns<1>(pb - c - 1, col(p + c) + p + c + 1, ld, &tr[c], &ti[c],
                                      cj + p + c + 1, cj + ld + p + c + 1);
            }
        }
        if (pe < n) {
            split_gemm(nrow - pe, n - pe, pb, col(p) + pe, ld, col(pe) + p, ld, col(pe) + pe, ld,
                       R(-1));
        }
    }
    return ok;
}

// Solve A x = b with factors from split_lu_factor. x and work (each split_ld(n) long per
// component) must not alias; b is given in and the solution returned through (br, bi).
template <typename R>
void split_lu_solve(int n, const R* a, std::size_t ld, const int* perm, R* OPENLBM_RESTRICT br,
                    R* OPENLBM_RESTRICT bi, R* OPENLBM_RESTRICT xr,
                    R* OPENLBM_RESTRICT xi) noexcept {
    const auto col = [&](int j) noexcept { return a + 2 * static_cast<std::size_t>(j) * ld; };
    const int nrow = static_cast<int>(ld);
    for (int i = 0; i < n; ++i) {
        xr[i] = br[perm[i]];
        xi[i] = bi[perm[i]];
    }
    for (int i = n; i < nrow; ++i)
        xr[i] = xi[i] = R(0);

    R tr[kSplitBlock], ti[kSplitBlock];
    for (int p = 0; p < n; p += kSplitBlock) {
        const int pb = std::min(kSplitBlock, n - p);
        std::copy_n(xr + p, pb, tr);
        std::copy_n(xi + p, pb, ti);
        for (int c = 0; c + 1 < pb; ++c) {
            split_axpy_columns<1>(pb - c - 1, col(p + c) + p + c + 1, ld, &tr[c], &ti[c],
                                  xr + p + c + 1, xi + p + c + 1);
        }
        const int pe = p + pb;
        if (pe < n) {
            split_gemv(nrow - pe, pb, col(p) + pe, ld, xr + p, xi + p, xr + pe, xi + pe, R(-1));
        }
    }
    for (int p = (n - 1) / kSplitBlock * kSplitBlock; p >= 0; p -= kSplitBlock) {
        const int pb = std::min(kSplitBlock, n - p);
        std::copy_n(xr + p, pb, tr);
        std::copy_n(xi + p, pb, ti);
        std::fill_n(xr + p, pb, R(0));
        std::fill_n(xi + p, pb, R(0));
        for (int c = 0; c < pb; ++c) {
            split_axpy_columns<1>(c + 1, col(p + c) + p, ld, &tr[c], &ti[c], xr + p, xi + p);
        }
        if (p > 0) {
            split_gemv(p, pb, col(p), ld, xr + p, xi + p, xr, xi, R(-1));
        }
    }
    std::copy_n(xr, n, br);
    std::copy_n(xi, n, bi);
}

// inv = A^{-1} from the factors of A; inv has the storage layout of A.
template <typename R>
void split_lu_inverse(int n, const R* a, std::size_t ld, const int* perm, R* inv,
                      R* work) noexcept {
    std::fill_n(inv, 2 * ld * static_cast<std::size_t>(n), R(0));
    for (int j = 0; j < n; ++j) {
        R* cj = inv + 2 * static_cast<std::size_t>(j) * ld;
        cj[j] = R(1);
        split_lu_solve(n, a, ld, perm, cj, cj + ld, work, work + ld);
    }
}

#ifdef OPENLBM_KERNEL_NAMESPACE
} // namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE
#else
} // namespace openlbm::detail
#endif

#endif // OPENLBM_SPLIT_COMPLEX_DENSE_HPP
