#ifndef OPENLBM_PIVOTED_LU_HPP
#define OPENLBM_PIVOTED_LU_HPP

#include "openlbm/portability.hpp"

#include <cmath>
#include <complex>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace openlbm::detail {

// StoreInverse replaces U diagonal entries by their reciprocals for IMEX.
// Internal linkage keeps instantiations in their respective ISA sections.
template <bool StoreInverse = false, typename T>
static void lu_factor(int n, T* A, int* piv) noexcept {
    static_assert(std::is_same_v<T, double> || std::is_same_v<T, std::complex<double>>,
                  "lu_factor supports double and std::complex<double>");
    auto pivot_mag = [](T v) noexcept {
        if constexpr (std::is_same_v<T, double>) {
            return std::abs(v);
        } else {
            return std::norm(v);
        }
    };

    for (int i = 0; i < n; ++i)
        piv[i] = i;
    for (int k = 0; k < n; ++k) {
        int p = k;
        auto max_val = pivot_mag(A[static_cast<std::size_t>(k) * n + k]);
        for (int i = k + 1; i < n; ++i) {
            const auto v = pivot_mag(A[static_cast<std::size_t>(i) * n + k]);
            if (v > max_val) {
                max_val = v;
                p = i;
            }
        }
        if (p != k) {
            std::swap(piv[k], piv[p]);
            T* rk = A + static_cast<std::size_t>(k) * n;
            T* rp = A + static_cast<std::size_t>(p) * n;
            for (int j = 0; j < n; ++j) {
                std::swap(rk[j], rp[j]);
            }
        }
        T diag = A[static_cast<std::size_t>(k) * n + k];
        if constexpr (std::is_same_v<T, double>) {
            if (std::abs(diag) < 1e-30) {
                diag = (diag >= 0.0) ? 1e-30 : -1e-30;
                A[static_cast<std::size_t>(k) * n + k] = diag;
            }
        } else {
            if (std::abs(diag) < 1e-30) {
                diag = std::complex<double>(1e-30, 0.0);
                A[static_cast<std::size_t>(k) * n + k] = diag;
            }
        }
        const T inv_diag = T(1) / diag;
        if constexpr (StoreInverse) {
            // IMEX consumes this same double-precision reciprocal in each
            // back substitution. Later eliminations use only columns > k.
            A[static_cast<std::size_t>(k) * n + k] = inv_diag;
        }
        const T* OPENLBM_RESTRICT rk = A + static_cast<std::size_t>(k) * n;
        for (int i = k + 1; i < n; ++i) {
            T* OPENLBM_RESTRICT ri = A + static_cast<std::size_t>(i) * n;
            const T mult = ri[k] * inv_diag;
            ri[k] = mult;
            for (int j = k + 1; j < n; ++j) {
                ri[j] -= mult * rk[j];
            }
        }
    }
}

} // namespace openlbm::detail
#endif // OPENLBM_PIVOTED_LU_HPP
