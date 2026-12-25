#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

#include "slab_basis.hpp"

namespace {

constexpr int kMaxTrackedAllocs = 256;

struct TrackedAlloc {
    void* ptr = nullptr;
    std::size_t size = 0;
};

struct AllocTracker {
    bool active = false;

    // Metadata (unaligned operator new) fault injection
    int unaligned_calls = 0;
    int fail_unaligned_start = 0; // 1-based call index to start failing (0 = disabled)
    int fail_unaligned_count = 0;

    // Aligned slab (operator new[]) fault injection
    std::size_t fail_aligned_above_bytes = 0; // 0 = disabled

    // Live / peak aligned slab tracking
    std::size_t live_aligned_bytes = 0;
    std::size_t peak_aligned_bytes = 0;
    int aligned_alloc_count = 0;
    std::size_t aligned_alloc_sizes[kMaxTrackedAllocs]{};
    std::size_t live_before_alloc[kMaxTrackedAllocs]{};
    TrackedAlloc live_slots[kMaxTrackedAllocs]{};

    void reset() noexcept {
        active = false;
        unaligned_calls = 0;
        fail_unaligned_start = 0;
        fail_unaligned_count = 0;
        fail_aligned_above_bytes = 0;
        live_aligned_bytes = 0;
        peak_aligned_bytes = 0;
        aligned_alloc_count = 0;
        for (int i = 0; i < kMaxTrackedAllocs; ++i) {
            aligned_alloc_sizes[i] = 0;
            live_before_alloc[i] = 0;
            live_slots[i] = TrackedAlloc{};
        }
    }

    void record_aligned_alloc(void* ptr, std::size_t size) noexcept {
        if (!active) return;
        if (aligned_alloc_count < kMaxTrackedAllocs) {
            aligned_alloc_sizes[aligned_alloc_count] = size;
            live_before_alloc[aligned_alloc_count] = live_aligned_bytes;
        }
        ++aligned_alloc_count;
        live_aligned_bytes += size;
        if (live_aligned_bytes > peak_aligned_bytes) {
            peak_aligned_bytes = live_aligned_bytes;
        }
        for (int i = 0; i < kMaxTrackedAllocs; ++i) {
            if (live_slots[i].ptr == nullptr) {
                live_slots[i].ptr = ptr;
                live_slots[i].size = size;
                break;
            }
        }
    }

    void record_aligned_free(void* ptr) noexcept {
        if (!ptr) return;
        for (int i = 0; i < kMaxTrackedAllocs; ++i) {
            if (live_slots[i].ptr == ptr) {
                if (live_aligned_bytes >= live_slots[i].size) {
                    live_aligned_bytes -= live_slots[i].size;
                } else {
                    live_aligned_bytes = 0;
                }
                live_slots[i] = TrackedAlloc{};
                break;
            }
        }
    }
};

AllocTracker g_tracker;

struct ScopedTracker {
    ScopedTracker() noexcept {
        g_tracker.reset();
        g_tracker.active = true;
    }
    ~ScopedTracker() noexcept {
        g_tracker.active = false;
        g_tracker.fail_unaligned_start = 0;
        g_tracker.fail_unaligned_count = 0;
        g_tracker.fail_aligned_above_bytes = 0;
    }
};

void* aligned_alloc_impl(std::size_t size, std::size_t alignment) noexcept {
    const std::size_t min_align = std::max<std::size_t>(alignment, sizeof(void*));
    const std::size_t req_size = (size == 0) ? min_align : size;
#ifdef _MSC_VER
    return _aligned_malloc(req_size, min_align);
#else
    const std::size_t rem = req_size % min_align;
    const std::size_t padded = (rem == 0) ? req_size : (req_size + (min_align - rem));
    return std::aligned_alloc(min_align, padded);
#endif
}

void aligned_free_impl(void* ptr) noexcept {
    if (!ptr) return;
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        g_tracker.active = false;
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

} // namespace

#if defined(__has_attribute)
#if __has_attribute(noipa)
#define OPENLBM_TEST_NOINLINE __attribute__((noipa))
#elif __has_attribute(noinline)
#define OPENLBM_TEST_NOINLINE __attribute__((noinline))
#else
#define OPENLBM_TEST_NOINLINE
#endif
#elif defined(_MSC_VER)
#define OPENLBM_TEST_NOINLINE __declspec(noinline)
#else
#define OPENLBM_TEST_NOINLINE
#endif

// Prevent the compiler from inlining these test-local overrides (especially the
// one-line operator delete into std::free) at call sites such as std::vector
// growth, which otherwise triggers GCC 14+ -Wmismatched-new-delete when
// operator new remains out-of-line.
OPENLBM_TEST_NOINLINE void* operator new(std::size_t size) {
    if (g_tracker.active) {
        ++g_tracker.unaligned_calls;
        if (g_tracker.fail_unaligned_start > 0 &&
            g_tracker.unaligned_calls >= g_tracker.fail_unaligned_start &&
            g_tracker.unaligned_calls <
                g_tracker.fail_unaligned_start + g_tracker.fail_unaligned_count) {
            throw std::bad_alloc();
        }
    }
    void* ptr = std::malloc(size == 0 ? 1 : size);
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

OPENLBM_TEST_NOINLINE void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

OPENLBM_TEST_NOINLINE void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

OPENLBM_TEST_NOINLINE void* operator new[](std::size_t size, std::align_val_t al) {
    if (g_tracker.active && g_tracker.fail_aligned_above_bytes > 0 &&
        size > g_tracker.fail_aligned_above_bytes) {
        throw std::bad_alloc();
    }
    void* ptr = aligned_alloc_impl(size, static_cast<std::size_t>(al));
    if (!ptr) {
        throw std::bad_alloc();
    }
    g_tracker.record_aligned_alloc(ptr, size);
    return ptr;
}

OPENLBM_TEST_NOINLINE void operator delete[](void* ptr, std::align_val_t) noexcept {
    g_tracker.record_aligned_free(ptr);
    aligned_free_impl(ptr);
}

OPENLBM_TEST_NOINLINE void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept {
    g_tracker.record_aligned_free(ptr);
    aligned_free_impl(ptr);
}

int main() {
    using openlbm::detail::kCacheLineBytes;
    using openlbm::detail::SlabBasis;

    constexpr std::size_t kN = 100;

    // 1. Metadata reserve failure on slabs_.reserve() must release the 16-col slab before retrying
    // 8 cols.
    {
        ScopedTracker scope;
        SlabBasis basis(kN, /*requested_slab_cols=*/16, /*max_cols=*/64);
        const std::size_t col_bytes = basis.stride() * sizeof(double);

        g_tracker.fail_unaligned_start = 1;
        g_tracker.fail_unaligned_count = 1;

        double* col0 = basis.ensure_col(0);
        g_tracker.active = false;

        CHECK(col0 != nullptr);
        CHECK(reinterpret_cast<std::uintptr_t>(col0) % kCacheLineBytes == 0);
        CHECK(g_tracker.aligned_alloc_count == 2);
        CHECK(g_tracker.aligned_alloc_sizes[0] == 16 * col_bytes);
        CHECK(g_tracker.aligned_alloc_sizes[1] == 8 * col_bytes);
        CHECK(g_tracker.live_before_alloc[0] == 0);
        CHECK(g_tracker.live_before_alloc[1] == 0);
        CHECK(g_tracker.peak_aligned_bytes == 16 * col_bytes);
        CHECK(g_tracker.live_aligned_bytes == 8 * col_bytes);

        g_tracker.active = true;
        g_tracker.fail_unaligned_start = 0;
        g_tracker.fail_unaligned_count = 0;
        double* col7 = basis.ensure_col(7);
        g_tracker.active = false;
        CHECK(col7 == col0 + 7 * basis.stride());
        CHECK(g_tracker.aligned_alloc_count == 2);
    }
    CHECK(g_tracker.live_aligned_bytes == 0);

    // 2. Metadata reserve failure on col_ptrs_.reserve() (after slabs_.reserve() succeeds)
    // must also release the 16-col slab before retrying 8 cols.
    {
        ScopedTracker scope;
        SlabBasis basis(kN, /*requested_slab_cols=*/16, /*max_cols=*/64);
        const std::size_t col_bytes = basis.stride() * sizeof(double);

        g_tracker.fail_unaligned_start = 2;
        g_tracker.fail_unaligned_count = 1;

        double* col0 = basis.ensure_col(0);
        g_tracker.active = false;

        CHECK(col0 != nullptr);
        CHECK(reinterpret_cast<std::uintptr_t>(col0) % kCacheLineBytes == 0);
        CHECK(g_tracker.aligned_alloc_count == 2);
        CHECK(g_tracker.aligned_alloc_sizes[0] == 16 * col_bytes);
        CHECK(g_tracker.aligned_alloc_sizes[1] == 8 * col_bytes);
        CHECK(g_tracker.live_before_alloc[1] == 0);
        CHECK(g_tracker.peak_aligned_bytes == 16 * col_bytes);
        CHECK(g_tracker.live_aligned_bytes == 8 * col_bytes);
    }
    CHECK(g_tracker.live_aligned_bytes == 0);

    // 3. Persistent metadata reserve failure cascades 8 -> 4 -> 1 and propagates std::bad_alloc
    // without leaking any slab or overlapping live slabs across retries.
    {
        ScopedTracker scope;
        SlabBasis basis(kN, /*requested_slab_cols=*/8, /*max_cols=*/64);
        const std::size_t col_bytes = basis.stride() * sizeof(double);

        g_tracker.fail_unaligned_start = 1;
        g_tracker.fail_unaligned_count = 100;

        bool threw = false;
        try {
            (void)basis.ensure_col(0);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        g_tracker.active = false;

        CHECK(threw);
        CHECK(g_tracker.aligned_alloc_count == 3);
        CHECK(g_tracker.aligned_alloc_sizes[0] == 8 * col_bytes);
        CHECK(g_tracker.aligned_alloc_sizes[1] == 4 * col_bytes);
        CHECK(g_tracker.aligned_alloc_sizes[2] == 1 * col_bytes);
        CHECK(g_tracker.live_before_alloc[0] == 0);
        CHECK(g_tracker.live_before_alloc[1] == 0);
        CHECK(g_tracker.live_before_alloc[2] == 0);
        CHECK(g_tracker.peak_aligned_bytes == 8 * col_bytes);
        CHECK(g_tracker.live_aligned_bytes == 0);
    }

    // 4. Direct aligned slab allocation failure falls back cleanly from 16 -> 8 cols.
    {
        ScopedTracker scope;
        SlabBasis basis(kN, /*requested_slab_cols=*/16, /*max_cols=*/64);
        const std::size_t col_bytes = basis.stride() * sizeof(double);

        g_tracker.fail_aligned_above_bytes = 8 * col_bytes;

        double* col0 = basis.ensure_col(0);
        g_tracker.active = false;

        CHECK(col0 != nullptr);
        CHECK(reinterpret_cast<std::uintptr_t>(col0) % kCacheLineBytes == 0);
        CHECK(g_tracker.aligned_alloc_count == 1);
        CHECK(g_tracker.aligned_alloc_sizes[0] == 8 * col_bytes);
        CHECK(g_tracker.live_aligned_bytes == 8 * col_bytes);
    }
    CHECK(g_tracker.live_aligned_bytes == 0);

    // 5. A small requested chunk is not a cap on the number of Krylov columns.
    // Growth through thirteen one-column chunks preserves all existing aligned
    // pointers and values through the requested maximum.
    {
        ScopedTracker scope;
        SlabBasis basis(kN, /*requested_slab_cols=*/1, /*max_cols=*/13);
        const std::size_t col_bytes = basis.stride() * sizeof(double);
        double* cols[13]{};
        for (int j = 0; j < 13; ++j) {
            cols[j] = basis.ensure_col(j);
            cols[j][0] = static_cast<double>(j + 1);
            cols[j][kN - 1] = -static_cast<double>(j + 1);
        }
        g_tracker.active = false;
        for (int j = 0; j < 13; ++j) {
            CHECK(basis.col(j) == cols[j]);
            CHECK(reinterpret_cast<std::uintptr_t>(cols[j]) % kCacheLineBytes == 0);
            CHECK(cols[j][0] == static_cast<double>(j + 1));
            CHECK(cols[j][kN - 1] == -static_cast<double>(j + 1));
        }
        CHECK(g_tracker.aligned_alloc_count == 13);
        for (int j = 0; j < 13; ++j) {
            CHECK(g_tracker.aligned_alloc_sizes[j] == col_bytes);
        }
        CHECK(g_tracker.peak_aligned_bytes == 13 * col_bytes);
    }
    CHECK(g_tracker.live_aligned_bytes == 0);

    // 6. GMRES Krylov memory cap accounts for V, Z, quadratic H + gram_, and partial_ workspace,
    // and bounds m_mem_cap by Krylov dimension N.
    {
        using openlbm::detail::compute_gmres_mem_cap;
        using openlbm::detail::gmres_krylov_bytes;
        using openlbm::detail::kMaxKrylovBytes;

        // Small grid: T=4, nlev=1 -> nmodes = (4+1)^2 = 25, state_size = (3*1 + 1)*25 = 100
        constexpr std::size_t kSmallN = 100;
        const int cap_small_flex = compute_gmres_mem_cap(kSmallN, true);
        const int cap_small_rest = compute_gmres_mem_cap(kSmallN, false);
        CHECK(cap_small_flex == static_cast<int>(kSmallN));
        CHECK(cap_small_rest == static_cast<int>(kSmallN));
        CHECK(gmres_krylov_bytes(kSmallN, static_cast<std::size_t>(cap_small_flex), true) <=
              kMaxKrylovBytes);
        CHECK(gmres_krylov_bytes(kSmallN, static_cast<std::size_t>(cap_small_rest), false) <=
              kMaxKrylovBytes);

        // Medium grid: T=21, nlev=10 -> nmodes = (21+1)^2 = 484, state_size = (3*10 + 1)*484 =
        // 15004
        constexpr std::size_t kMedN = 15004;
        const int cap_med_flex = compute_gmres_mem_cap(kMedN, true);
        const int cap_med_rest = compute_gmres_mem_cap(kMedN, false);
        CHECK(cap_med_flex >= 1);
        CHECK(cap_med_flex < 3727); // strictly below old linear-only cap (3727)
        CHECK(cap_med_rest > cap_med_flex);
        CHECK(gmres_krylov_bytes(kMedN, static_cast<std::size_t>(cap_med_flex), true) <=
              kMaxKrylovBytes);
        CHECK(gmres_krylov_bytes(kMedN, static_cast<std::size_t>(cap_med_flex) + 1, true) >
              kMaxKrylovBytes);
        CHECK(gmres_krylov_bytes(kMedN, static_cast<std::size_t>(cap_med_rest), false) <=
              kMaxKrylovBytes);
        CHECK(gmres_krylov_bytes(kMedN, static_cast<std::size_t>(cap_med_rest) + 1, false) >
              kMaxKrylovBytes);

        // Very large grid where one column already exceeds kMaxKrylovBytes still returns >= 1
        constexpr std::size_t kHugeN = 100'000'000;
        CHECK(gmres_krylov_bytes(kHugeN, 1, true) > kMaxKrylovBytes);
        CHECK(compute_gmres_mem_cap(kHugeN, true) == 1);
        CHECK(compute_gmres_mem_cap(kHugeN, false) == 1);

        // Degenerate and overflow-prone inputs never overflow or return < 1
        CHECK(compute_gmres_mem_cap(0, true) == 1);
        CHECK(compute_gmres_mem_cap(1, true) == 1);
        CHECK(compute_gmres_mem_cap(std::numeric_limits<std::size_t>::max(), true) == 1);
        CHECK(compute_gmres_mem_cap(kMedN, true, 0) == 1);
    }

    // 7. LGMRES augmentation columns (Z_aug, W_aug) are budgeted alongside V, Z, H, gram_, and
    // partial_ across cycles: arithmetic regression for flexible T127/L20 (no large allocation)
    // and small-budget multi-cycle allocation-accounting regression.
    {
        using openlbm::detail::compute_gmres_budget;
        using openlbm::detail::gmres_aug_bytes;
        using openlbm::detail::gmres_krylov_bytes;
        using openlbm::detail::GmresBudget;
        using openlbm::detail::kBasisTileSize;
        using openlbm::detail::kMaxKrylovBytes;
        using openlbm::detail::lgmres_aug_depth;

        // Flexible T127/L20 grid: nmodes = (127+1)^2 = 16384, state_size = (3*20 + 1)*16384 =
        // 999424. Without augmentation budgeting, m = 55 leaves < 1 (Z_aug, W_aug) pair of
        // headroom. With joint budgeting, all retained structures stay <= kMaxKrylovBytes.
        constexpr std::size_t kT127L20N = 999424;
        const GmresBudget b_r30 = compute_gmres_budget(kT127L20N, /*restart=*/30, true);
        CHECK(b_r30.m_mem_cap < 55);
        CHECK(b_r30.k_aug == lgmres_aug_depth(std::min(30, b_r30.m_mem_cap)));
        CHECK(b_r30.k_aug == 6);
        CHECK(gmres_krylov_bytes(kT127L20N, static_cast<std::size_t>(b_r30.m_mem_cap), true,
                                 static_cast<std::size_t>(b_r30.k_aug)) <= kMaxKrylovBytes);
        CHECK(gmres_krylov_bytes(kT127L20N, static_cast<std::size_t>(b_r30.m_mem_cap) + 1, true,
                                 static_cast<std::size_t>(lgmres_aug_depth(
                                     std::min(30, b_r30.m_mem_cap + 1)))) > kMaxKrylovBytes);

        // Large restart saturates k_aug = 8 and stays within 640 MiB
        const GmresBudget b_r100 = compute_gmres_budget(kT127L20N, /*restart=*/100, true);
        CHECK(b_r100.k_aug == 8);
        CHECK(b_r100.m_mem_cap < b_r30.m_mem_cap);
        CHECK(gmres_krylov_bytes(kT127L20N, static_cast<std::size_t>(b_r100.m_mem_cap), true,
                                 static_cast<std::size_t>(b_r100.k_aug)) <= kMaxKrylovBytes);
        CHECK(gmres_krylov_bytes(kT127L20N, static_cast<std::size_t>(b_r100.m_mem_cap) + 1, true,
                                 static_cast<std::size_t>(lgmres_aug_depth(
                                     std::min(100, b_r100.m_mem_cap + 1)))) > kMaxKrylovBytes);

        // Small restart (< 10) has k_aug == 0 and incurs zero augmentation reservation overhead
        const GmresBudget b_r5 = compute_gmres_budget(kT127L20N, /*restart=*/5, true);
        CHECK(b_r5.k_aug == 0);
        CHECK(b_r5.m_mem_cap == 55);
        CHECK(gmres_krylov_bytes(kT127L20N, static_cast<std::size_t>(b_r5.m_mem_cap), true, 0) <=
              kMaxKrylovBytes);

        // Boundary transition at m_init = 10 where k_aug jumps from 0 to 2:
        // a tight budget that fits m = 9 (k_aug = 0) but not m = 10 (k_aug = 2) picks {9, 0}.
        constexpr std::size_t kSmallBudgetN = 512;
        const std::size_t bytes_m9_k0 = gmres_krylov_bytes(kSmallBudgetN, 9, true, 0);
        const std::size_t bytes_m10_k2 = gmres_krylov_bytes(kSmallBudgetN, 10, true, 2);
        CHECK(bytes_m9_k0 < bytes_m10_k2);
        const std::size_t tight_budget = bytes_m10_k2 - 1;
        const GmresBudget b_tight =
            compute_gmres_budget(kSmallBudgetN, /*restart=*/30, true, tight_budget);
        CHECK(b_tight.m_mem_cap == 9);
        CHECK(b_tight.k_aug == 0);
        CHECK(gmres_krylov_bytes(kSmallBudgetN, static_cast<std::size_t>(b_tight.m_mem_cap), true,
                                 static_cast<std::size_t>(b_tight.k_aug)) <= tight_budget);

        // Small-budget multi-cycle allocation-accounting regression:
        // Exercise V, Z (FloatBasis backing SlabBasis), retained Z_aug/W_aug with rotation,
        // H, gram_, and partial_ across k_aug + 3 full cycles and verify total retained bytes
        // stay within max_bytes after every cycle.
        constexpr std::size_t kMultiBudgetBytes = 256ULL << 10; // 256 KiB
        constexpr int kMultiRestart = 15;
        const GmresBudget b_multi =
            compute_gmres_budget(kSmallBudgetN, kMultiRestart, true, kMultiBudgetBytes);
        CHECK(b_multi.m_mem_cap >= kMultiRestart);
        CHECK(b_multi.k_aug == 3);
        const std::size_t predicted_bytes =
            gmres_krylov_bytes(kSmallBudgetN, static_cast<std::size_t>(b_multi.m_mem_cap), true,
                               static_cast<std::size_t>(b_multi.k_aug));
        CHECK(predicted_bytes <= kMultiBudgetBytes);

        {
            ScopedTracker scope;
            const int m_cap = b_multi.m_mem_cap;
            const int m_init = std::min(kMultiRestart, m_cap);
            SlabBasis V(kSmallBudgetN, m_init, m_cap);
            SlabBasis Z_store((kSmallBudgetN + 1) / 2, m_init, m_cap);
            std::vector<std::vector<double>> Z_aug;
            std::vector<std::vector<double>> W_aug;
            std::vector<std::vector<double>> H;
            std::vector<std::vector<double>> gram;
            std::vector<double> partial;
            const std::size_t nblk = (kSmallBudgetN + kBasisTileSize - 1) / kBasisTileSize;
            int n_aug = 0;

            for (int cycle = 0; cycle < b_multi.k_aug + 3; ++cycle) {
                H.clear();
                const int m_arnoldi = std::max(1, m_cap - n_aug);
                for (int j = 0; j < m_cap; ++j) {
                    (void)V.ensure_col(j);
                    if (j < m_arnoldi) {
                        (void)Z_store.ensure_col(j);
                    }
                    H.emplace_back(static_cast<std::size_t>(j) + 2, 0.0);
                    const std::size_t ncols = static_cast<std::size_t>(j) + 1;
                    if (gram.size() < ncols) gram.resize(ncols);
                    gram[static_cast<std::size_t>(j)].resize(static_cast<std::size_t>(j));
                    if (partial.size() < 2 * ncols * nblk) {
                        partial.resize(2 * std::max<std::size_t>(64, 2 * ncols) * nblk);
                    }
                }

                // Retain LGMRES augmentation pair at end of non-converged cycle (matching solver)
                if (b_multi.k_aug > 0) {
                    if (n_aug == b_multi.k_aug) {
                        std::rotate(Z_aug.begin(), Z_aug.begin() + 1, Z_aug.end());
                        std::rotate(W_aug.begin(), W_aug.begin() + 1, W_aug.end());
                        --n_aug;
                    }
                    if (static_cast<int>(Z_aug.size()) <= n_aug) {
                        Z_aug.emplace_back(kSmallBudgetN, 0.0);
                        W_aug.emplace_back(kSmallBudgetN, 0.0);
                    }
                    ++n_aug;
                }

                std::size_t h_elems = 0;
                for (const auto& col : H)
                    h_elems += col.size();
                std::size_t gram_elems = 0;
                for (const auto& row : gram)
                    gram_elems += row.size();
                std::size_t aug_elems = 0;
                for (const auto& v : Z_aug)
                    aug_elems += v.size();
                for (const auto& v : W_aug)
                    aug_elems += v.size();

                const std::size_t retained_bytes =
                    g_tracker.live_aligned_bytes +
                    (h_elems + gram_elems + partial.size() + aug_elems) * sizeof(double);
                CHECK(retained_bytes <= predicted_bytes);
                CHECK(retained_bytes <= kMultiBudgetBytes);
            }
            CHECK(static_cast<int>(Z_aug.size()) == b_multi.k_aug);
            CHECK(static_cast<int>(W_aug.size()) == b_multi.k_aug);
            CHECK(gmres_aug_bytes(kSmallBudgetN, static_cast<std::size_t>(b_multi.k_aug)) ==
                  static_cast<std::size_t>(b_multi.k_aug) * 2 * kSmallBudgetN * sizeof(double));
        }
        CHECK(g_tracker.live_aligned_bytes == 0);

        // Edge cases for compute_gmres_budget
        const GmresBudget b_zero_budget = compute_gmres_budget(kT127L20N, 30, true, 0);
        CHECK(b_zero_budget.m_mem_cap == 1 && b_zero_budget.k_aug == 0);
        const GmresBudget b_huge = compute_gmres_budget(100'000'000, 30, true);
        CHECK(b_huge.m_mem_cap == 1 && b_huge.k_aug == 0);
        const GmresBudget b_overflow =
            compute_gmres_budget(std::numeric_limits<std::size_t>::max(), 30, true);
        CHECK(b_overflow.m_mem_cap == 1 && b_overflow.k_aug == 0);
        const GmresBudget b_nonpos_restart = compute_gmres_budget(kSmallBudgetN, 0, true);
        CHECK(b_nonpos_restart.m_mem_cap == static_cast<int>(kSmallBudgetN) &&
              b_nonpos_restart.k_aug == 0);
    }

    // 8. FloatSlabBasis (4 bytes/element) preserves 64-byte alignment, half-size columns,
    // and OOM chunk fallback from 16 -> 8 columns.
    {
        ScopedTracker scope;
        openlbm::detail::FloatSlabBasis fbasis(kN, /*requested_slab_cols=*/16, /*max_cols=*/64);
        const std::size_t fcol_bytes = fbasis.stride() * sizeof(float);
        CHECK(fbasis.stride() % openlbm::detail::kAlignFloats == 0);
        CHECK(fcol_bytes < openlbm::detail::checked_align_up(kN, openlbm::detail::kAlignDoubles) *
                               sizeof(double));

        g_tracker.fail_aligned_above_bytes = 8 * fcol_bytes;

        float* fcol0 = fbasis.ensure_col(0);
        g_tracker.active = false;

        CHECK(fcol0 != nullptr);
        CHECK(reinterpret_cast<std::uintptr_t>(fcol0) % kCacheLineBytes == 0);
        CHECK(g_tracker.aligned_alloc_count == 1);
        CHECK(g_tracker.aligned_alloc_sizes[0] == 8 * fcol_bytes);
        CHECK(g_tracker.live_aligned_bytes == 8 * fcol_bytes);

        g_tracker.active = true;
        float* fcol7 = fbasis.ensure_col(7);
        g_tracker.active = false;
        CHECK(fcol7 == fcol0 + 7 * fbasis.stride());
        CHECK(reinterpret_cast<std::uintptr_t>(fcol7) % kCacheLineBytes == 0);
        CHECK(g_tracker.aligned_alloc_count == 1);
    }
    CHECK(g_tracker.live_aligned_bytes == 0);

    // 9. Opt-in low-memory GMRES budget accounts for actual aligned float32 V_f and Z,
    // blocked FP64 scratch (w_blk_buf[1..s-1], q_blk_buf[0..s-1]), quadratic H, LGMRES
    // augmentation pairs, and FloatBasisOrthogonalizer partial_/corr_/block_C/tile_* buffers
    // under kMaxLowMemKrylovBytes (256 MiB), bounded by Krylov dimension N.
    {
        using openlbm::detail::AlignedPtr;
        using openlbm::detail::alloc_aligned_doubles;
        using openlbm::detail::compute_gmres_lowmem_budget;
        using openlbm::detail::FloatSlabBasis;
        using openlbm::detail::gmres_lowmem_krylov_bytes;
        using openlbm::detail::GmresBudget;
        using openlbm::detail::kArnoldiBlockSize;
        using openlbm::detail::kBasisTileSize;
        using openlbm::detail::kMaxLowMemKrylovBytes;
        using openlbm::detail::lgmres_aug_depth;

        // Small grid: N=100 caps m_mem_cap at N
        constexpr std::size_t kSmallN = 100;
        const GmresBudget lm_small = compute_gmres_lowmem_budget(kSmallN, 30, true);
        CHECK(lm_small.m_mem_cap == static_cast<int>(kSmallN));
        CHECK(gmres_lowmem_krylov_bytes(kSmallN, static_cast<std::size_t>(lm_small.m_mem_cap), true,
                                        static_cast<std::size_t>(lm_small.k_aug)) <=
              kMaxLowMemKrylovBytes);

        // Flexible T42L20 (N=112,789) and T127L20 (N=999,424) stay strictly under 256 MiB
        constexpr std::size_t kT42L20N = 112789;
        const GmresBudget lm_t42 = compute_gmres_lowmem_budget(kT42L20N, 60, true);
        CHECK(lm_t42.m_mem_cap >= 1);
        CHECK(lm_t42.k_aug == lgmres_aug_depth(std::min(60, lm_t42.m_mem_cap)));
        CHECK(gmres_lowmem_krylov_bytes(kT42L20N, static_cast<std::size_t>(lm_t42.m_mem_cap), true,
                                        static_cast<std::size_t>(lm_t42.k_aug)) <=
              kMaxLowMemKrylovBytes);
        CHECK(gmres_lowmem_krylov_bytes(
                  kT42L20N, static_cast<std::size_t>(lm_t42.m_mem_cap) + 1, true,
                  static_cast<std::size_t>(lgmres_aug_depth(std::min(60, lm_t42.m_mem_cap + 1)))) >
              kMaxLowMemKrylovBytes);

        constexpr std::size_t kT127L20N = 999424;
        const GmresBudget lm_t127 = compute_gmres_lowmem_budget(kT127L20N, 30, true);
        CHECK(lm_t127.m_mem_cap >= 1);
        CHECK(gmres_lowmem_krylov_bytes(kT127L20N, static_cast<std::size_t>(lm_t127.m_mem_cap),
                                        true, static_cast<std::size_t>(lm_t127.k_aug)) <=
              kMaxLowMemKrylovBytes);
        CHECK(gmres_lowmem_krylov_bytes(
                  kT127L20N, static_cast<std::size_t>(lm_t127.m_mem_cap) + 1, true,
                  static_cast<std::size_t>(lgmres_aug_depth(std::min(30, lm_t127.m_mem_cap + 1)))) >
              kMaxLowMemKrylovBytes);

        // Multi-cycle retained-buffer allocation-accounting regression for low-memory flexible mode
        constexpr std::size_t kLmSmallN = 513; // non-multiple of 16 to test float/double padding
        constexpr std::size_t kLmBudgetBytes = 256ULL << 10; // 256 KiB
        constexpr int kLmRestart = 15;
        const GmresBudget lm_multi =
            compute_gmres_lowmem_budget(kLmSmallN, kLmRestart, true, kLmBudgetBytes);
        CHECK(lm_multi.m_mem_cap >= kLmRestart);
        CHECK(lm_multi.k_aug == 3);
        const std::size_t lm_predicted =
            gmres_lowmem_krylov_bytes(kLmSmallN, static_cast<std::size_t>(lm_multi.m_mem_cap), true,
                                      static_cast<std::size_t>(lm_multi.k_aug));
        CHECK(lm_predicted <= kLmBudgetBytes);

        {
            ScopedTracker scope;
            const int m_cap = lm_multi.m_mem_cap;
            const int m_init = std::min(kLmRestart, m_cap);
            FloatSlabBasis V_f(kLmSmallN, m_init, m_cap);
            FloatSlabBasis Z_f(kLmSmallN, m_init, m_cap);
            AlignedPtr w_blk[kArnoldiBlockSize - 1];
            AlignedPtr q_blk[kArnoldiBlockSize];
            for (int p = 0; p < kArnoldiBlockSize - 1; ++p)
                w_blk[p] = alloc_aligned_doubles(kLmSmallN);
            for (int p = 0; p < kArnoldiBlockSize; ++p)
                q_blk[p] = alloc_aligned_doubles(kLmSmallN);

            const std::size_t nblk = (kLmSmallN + kBasisTileSize - 1) / kBasisTileSize;
            std::vector<double> tile_sq0(static_cast<std::size_t>(kArnoldiBlockSize) * nblk, 0.0);
            std::vector<double> tile_sq1(static_cast<std::size_t>(kArnoldiBlockSize) * nblk, 0.0);
            std::vector<double> tile_dot(nblk, 0.0);
            std::vector<double> partial;
            std::vector<double> corr;
            std::vector<double> block_C;
            std::vector<std::vector<double>> Z_aug;
            std::vector<std::vector<double>> W_aug;
            std::vector<std::vector<double>> H;
            int n_aug = 0;

            for (int cycle = 0; cycle < lm_multi.k_aug + 3; ++cycle) {
                H.clear();
                const int m_arnoldi = std::max(1, m_cap - n_aug);
                for (int j = 0; j < m_cap; ++j) {
                    (void)V_f.ensure_col(j);
                    if (j < m_arnoldi) {
                        (void)Z_f.ensure_col(j);
                    }
                    H.emplace_back(static_cast<std::size_t>(j) + 2, 0.0);
                    const std::size_t entries = static_cast<std::size_t>(kArnoldiBlockSize) *
                                                (static_cast<std::size_t>(j) + 1);
                    if (partial.size() < entries * nblk) {
                        partial.resize(std::max<std::size_t>(256, 2 * entries) * nblk, 0.0);
                    }
                    corr.assign(entries, 0.0);
                    block_C.assign(entries, 0.0);
                }
                if (lm_multi.k_aug > 0) {
                    if (n_aug == lm_multi.k_aug) {
                        std::rotate(Z_aug.begin(), Z_aug.begin() + 1, Z_aug.end());
                        std::rotate(W_aug.begin(), W_aug.begin() + 1, W_aug.end());
                        --n_aug;
                    }
                    if (static_cast<int>(Z_aug.size()) <= n_aug) {
                        Z_aug.emplace_back(kLmSmallN, 0.0);
                        W_aug.emplace_back(kLmSmallN, 0.0);
                    }
                    ++n_aug;
                }

                std::size_t h_elems = 0;
                for (const auto& col : H)
                    h_elems += col.size();
                std::size_t aug_elems = 0;
                for (const auto& v : Z_aug)
                    aug_elems += v.size();
                for (const auto& v : W_aug)
                    aug_elems += v.size();

                const std::size_t retained_bytes =
                    g_tracker.live_aligned_bytes +
                    (h_elems + partial.size() + corr.size() + block_C.size() + tile_sq0.size() +
                     tile_sq1.size() + tile_dot.size() + aug_elems) *
                        sizeof(double);
                CHECK(retained_bytes <= lm_predicted);
                CHECK(retained_bytes <= kLmBudgetBytes);
            }
        }
        CHECK(g_tracker.live_aligned_bytes == 0);

        // Edge cases for compute_gmres_lowmem_budget
        const GmresBudget lm_zero = compute_gmres_lowmem_budget(kT127L20N, 30, true, 0);
        CHECK(lm_zero.m_mem_cap == 1 && lm_zero.k_aug == 0);
        const GmresBudget lm_overflow =
            compute_gmres_lowmem_budget(std::numeric_limits<std::size_t>::max(), 30, true);
        CHECK(lm_overflow.m_mem_cap == 1 && lm_overflow.k_aug == 0);
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All SlabBasis OOM tests passed.\n";
    return 0;
}
