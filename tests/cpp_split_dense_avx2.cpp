// The portable test runner checks CPU and OS support before calling this file.
#define OPENLBM_KERNEL_NAMESPACE schur_test_avx2
#include "split_complex_dense.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
using namespace openlbm::kernels::schur_test_avx2;

bool same_factorization(int n, int span) {
    const auto ld = static_cast<std::size_t>(split_ld(n));
    std::vector<float> dense(split_size(n, n));
    std::mt19937 rng(static_cast<unsigned>(n));
    std::uniform_real_distribution<float> random(-0.01F, 0.01F);
    for (int j = 0; j < n; ++j) {
        float* col = dense.data() + 2 * j * ld;
        for (int i = 0; i < n; ++i) {
            if (((i % span) ^ (j % span)) & 1) {
                col[i] = (i & 2) ? -0.0F : 0.0F;
                col[ld + i] = (j & 2) ? -0.0F : 0.0F;
            } else {
                col[i] = i == j ? 1.0F : random(rng);
                col[ld + i] = random(rng);
            }
        }
    }
    // Exercise row swaps, then break the pattern in a later block.
    dense[2] = 2.0F;
    dense[2 * ld * 65 + 66] = 1.5F;
    auto sparse = dense;
    std::vector<int> p(static_cast<std::size_t>(n)), q(p);
    return split_lu_factor(n, dense.data(), ld, p.data()) &&
           split_lu_factor(n, sparse.data(), ld, q.data(), span) && p == q &&
           std::memcmp(dense.data(), sparse.data(), dense.size() * sizeof(float)) == 0;
}

// All selected products retain a negative zero in a real accumulator.
// One omitted +0 changes it to +0 under round-to-nearest. This tests the
// replay path and also the separately grouped final three columns.
bool signed_zero_panel() {
    constexpr int rows = 16, cols = 67, ld = 32;
    std::vector<float> l(2 * ld * kSplitBlock), u(2 * ld * cols), c(2 * ld * cols, -0.0F);
    for (int k = 0; k < kSplitBlock; ++k) {
        std::fill_n(l.data() + 2 * k * ld, rows, 1.0F);
        std::fill_n(l.data() + (2 * k + 1) * ld, rows, -1.0F);
    }
    for (int j = 0; j < cols; ++j)
        u[2 * j * ld + 1 - j % 2] = -0.0F;
    auto expected = c;
    subtract_lu_panel(rows, cols, l.data(), u.data(), expected.data(), ld);
    if (!try_schur_panel(rows, cols, l.data(), u.data(), c.data(), ld, 0, 16) ||
        std::memcmp(c.data(), expected.data(), c.size() * sizeof(float)))
        return false;
    // Even a subnormal coefficient is a real coupling. Reject before
    // writing any column, including when the caller enables DAZ.
    u[2 * (cols - 4) * ld + 30] = std::numeric_limits<float>::denorm_min();
    return !try_schur_panel(rows, cols, l.data(), u.data(), c.data(), ld, 0, 16) &&
           std::memcmp(c.data(), expected.data(), c.size() * sizeof(float)) == 0;
}
} // namespace

bool test_schur_updates_avx2() {
    const auto saved = _mm_getcsr();
    constexpr unsigned flush = _MM_FLUSH_ZERO_ON | 0x40U;
    _mm_setcsr(saved & ~(_MM_ROUND_MASK | flush));
    const bool gradual = signed_zero_panel() && same_factorization(203, 17);
    _mm_setcsr((saved & ~_MM_ROUND_MASK) | flush);
    const bool flushed = signed_zero_panel() && same_factorization(258, 20);
    _mm_setcsr(saved);
    return gradual && flushed;
}
