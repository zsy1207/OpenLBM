#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

#include "harmonic_ritz.hpp"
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

    // 7. Default GMRES LGMRES augmentation budget remains 640 MiB (preserved from main).
    {
        using openlbm::detail::compute_gmres_budget;
        using openlbm::detail::gmres_aug_bytes;
        using openlbm::detail::gmres_krylov_bytes;
        using openlbm::detail::GmresBudget;
        using openlbm::detail::kMaxKrylovBytes;
        using openlbm::detail::lgmres_aug_depth;

        CHECK(kMaxKrylovBytes == (640ULL << 20));
        constexpr std::size_t kT42L20N = 112789;
        const GmresBudget b_t42 = compute_gmres_budget(kT42L20N, /*restart=*/60, true);
        CHECK(b_t42.m_mem_cap >= 60);
        CHECK(b_t42.k_aug == lgmres_aug_depth(60));
        CHECK(gmres_krylov_bytes(kT42L20N, 60, true, static_cast<std::size_t>(b_t42.k_aug)) <=
              kMaxKrylovBytes);
        CHECK(gmres_aug_bytes(kT42L20N, static_cast<std::size_t>(b_t42.k_aug)) > 0);

        const GmresBudget b_overflow =
            compute_gmres_budget(std::numeric_limits<std::size_t>::max(), 30, true);
        CHECK(b_overflow.m_mem_cap == 1 && b_overflow.k_aug == 0);
    }

    // 8. Opt-in GCRO-DR budget: V, Z, U, BasisOrthogonalizer, cross_partial, H/H_raw/B_cols,
    //    simultaneous harmonic Ritz dense buffers, and nthreads-scaled worker tile scratch
    //    are all accounted under the aligned 128 MiB kMaxGcroDrKrylovBytes cap.
    {
        using openlbm::detail::compute_gcrodr_budget;
        using openlbm::detail::gcrodr_krylov_bytes;
        using openlbm::detail::gcrodr_recycle_bytes;
        using openlbm::detail::gcrodr_recycle_depth;
        using openlbm::detail::GcroDrBudget;
        using openlbm::detail::kMaxGcroDrKrylovBytes;

        CHECK(kMaxGcroDrKrylovBytes == (128ULL << 20));

        // Flexible T42/L20 grid: N = 112,789, restart=60 fits under 128 MiB with k_recycle=35.
        constexpr std::size_t kT42L20N = 112789;
        const GcroDrBudget b_t42 = compute_gcrodr_budget(kT42L20N, /*restart=*/60, true, 4);
        CHECK(b_t42.fits_budget);
        CHECK(b_t42.m_mem_cap >= 60);
        CHECK(b_t42.k_recycle == 35);
        CHECK(gcrodr_krylov_bytes(kT42L20N, 60, true, 35, 4) <= kMaxGcroDrKrylovBytes);

        // Worker scratch and orthogonalizer partials scale monotonically with nthreads.
        const std::size_t bytes_1t = gcrodr_krylov_bytes(kT42L20N, 60, true, 35, 1);
        const std::size_t bytes_16t = gcrodr_krylov_bytes(kT42L20N, 60, true, 35, 16);
        CHECK(bytes_16t > bytes_1t);

        // Flexible T63/L20 grid: N = 249,856, restart=60 is clamped below 128 MiB.
        constexpr std::size_t kT63L20N = 249856;
        const GcroDrBudget b_t63 = compute_gcrodr_budget(kT63L20N, /*restart=*/60, true, 4);
        CHECK(b_t63.fits_budget);
        CHECK(b_t63.m_mem_cap < 60);
        CHECK(b_t63.k_recycle == gcrodr_recycle_depth(std::min(60, b_t63.m_mem_cap), true));
        CHECK(gcrodr_krylov_bytes(kT63L20N, static_cast<std::size_t>(b_t63.m_mem_cap), true,
                                  static_cast<std::size_t>(b_t63.k_recycle),
                                  4) <= kMaxGcroDrKrylovBytes);
        CHECK(gcrodr_krylov_bytes(kT63L20N, static_cast<std::size_t>(b_t63.m_mem_cap) + 1, true,
                                  static_cast<std::size_t>(gcrodr_recycle_depth(
                                      std::min(60, b_t63.m_mem_cap + 1), true)),
                                  4) > kMaxGcroDrKrylovBytes);

        // Non-flexible (resting state) uses k_recycle == 0.
        const GcroDrBudget b_rest = compute_gcrodr_budget(kT63L20N, /*restart=*/60, false, 4);
        CHECK(b_rest.fits_budget);
        CHECK(b_rest.k_recycle == 0);
        CHECK(b_rest.m_mem_cap > b_t63.m_mem_cap);

        // Small restart (< 3) has k_recycle == 0 and incurs zero recycle reservation overhead.
        constexpr std::size_t kT127L20N = 999424;
        const GcroDrBudget b_r2 = compute_gcrodr_budget(kT127L20N, /*restart=*/2, true, 4);
        CHECK(b_r2.fits_budget);
        CHECK(b_r2.k_recycle == 0);
        CHECK(b_r2.m_mem_cap >= 1);
        CHECK(gcrodr_krylov_bytes(kT127L20N, static_cast<std::size_t>(b_r2.m_mem_cap), true, 0,
                                  4) <= kMaxGcroDrKrylovBytes);

        // Boundary transition at m_init = 3 where k_recycle jumps from 0 to 2:
        constexpr std::size_t kSmallBudgetN = 512;
        const std::size_t bytes_m1_k0 = gcrodr_krylov_bytes(kSmallBudgetN, 1, true, 0, 1);
        const std::size_t bytes_m2_k0 = gcrodr_krylov_bytes(kSmallBudgetN, 2, true, 0, 1);
        const std::size_t bytes_m3_k2 = gcrodr_krylov_bytes(kSmallBudgetN, 3, true, 2, 1);
        CHECK(bytes_m1_k0 < bytes_m2_k0);
        CHECK(bytes_m2_k0 < bytes_m3_k2);
        // Exact minimum-width boundary: bytes_m1_k0 fits (m=1), bytes_m1_k0 - 1 fails closed.
        const GcroDrBudget b_m1_exact =
            compute_gcrodr_budget(kSmallBudgetN, /*restart=*/30, true, 1, bytes_m1_k0);
        CHECK(b_m1_exact.fits_budget && b_m1_exact.m_mem_cap == 1 && b_m1_exact.k_recycle == 0);
        const GcroDrBudget b_m1_under =
            compute_gcrodr_budget(kSmallBudgetN, /*restart=*/30, true, 1, bytes_m1_k0 - 1);
        CHECK(!b_m1_under.fits_budget && b_m1_under.m_mem_cap == 0 && b_m1_under.k_recycle == 0);
        const std::size_t tight_budget = bytes_m3_k2 - 1;
        const GcroDrBudget b_tight =
            compute_gcrodr_budget(kSmallBudgetN, /*restart=*/30, true, 1, tight_budget);
        CHECK(b_tight.fits_budget);
        CHECK(b_tight.m_mem_cap == 2);
        CHECK(b_tight.k_recycle == 0);
        CHECK(gcrodr_krylov_bytes(kSmallBudgetN, static_cast<std::size_t>(b_tight.m_mem_cap), true,
                                  static_cast<std::size_t>(b_tight.k_recycle), 1) <= tight_budget);

        // Small-budget multi-cycle slab-reuse regression:
        // V (m_init + 1 cols), Z (m_init cols), and U (k_recycle cols) reuse slabs across
        // cycles without reallocation and stay within max_bytes.
        constexpr std::size_t kMultiBudgetBytes = 512ULL << 10; // 512 KiB
        constexpr int kMultiRestart = 15;
        const GcroDrBudget b_multi =
            compute_gcrodr_budget(kSmallBudgetN, kMultiRestart, true, 2, kMultiBudgetBytes);
        CHECK(b_multi.fits_budget);
        CHECK(b_multi.m_mem_cap >= kMultiRestart);
        CHECK(b_multi.k_recycle ==
              std::min(gcrodr_recycle_depth(kMultiRestart, true), b_multi.m_mem_cap - 1));
        const std::size_t predicted_bytes =
            gcrodr_krylov_bytes(kSmallBudgetN, static_cast<std::size_t>(kMultiRestart), true,
                                static_cast<std::size_t>(b_multi.k_recycle), 2);
        CHECK(predicted_bytes <= kMultiBudgetBytes);

        {
            ScopedTracker scope;
            const int m_init = std::min(kMultiRestart, b_multi.m_mem_cap);
            const int k_max = b_multi.k_recycle;
            SlabBasis V(kSmallBudgetN, m_init, m_init + 1);
            SlabBasis Z_store((kSmallBudgetN + 1) / 2, m_init, m_init);
            SlabBasis U(kSmallBudgetN, k_max, k_max);

            for (int cycle = 0; cycle < 5; ++cycle) {
                for (int j = 0; j <= m_init; ++j)
                    (void)V.ensure_col(j);
                for (int j = 0; j < m_init; ++j)
                    (void)Z_store.ensure_col(j);
                for (int c = 0; c < k_max; ++c)
                    (void)U.ensure_col(c);
            }
            const std::size_t basis_bytes = g_tracker.live_aligned_bytes;
            CHECK(basis_bytes <= predicted_bytes);
            CHECK(g_tracker.peak_aligned_bytes == basis_bytes);
            CHECK(gcrodr_recycle_bytes(kSmallBudgetN, static_cast<std::size_t>(k_max), true) ==
                  static_cast<std::size_t>(k_max + 1) * V.stride() * sizeof(double));
        }
        CHECK(g_tracker.live_aligned_bytes == 0);

        // Edge cases and overflow saturation for compute_gcrodr_budget:
        // when even minimum-width (m=1) exceeds max_bytes, fail closed with fits_budget == false.
        const GcroDrBudget b_zero_budget = compute_gcrodr_budget(kT127L20N, 30, true, 4, 0);
        CHECK(!b_zero_budget.fits_budget && b_zero_budget.m_mem_cap == 0 &&
              b_zero_budget.k_recycle == 0);
        const GcroDrBudget b_huge = compute_gcrodr_budget(100'000'000, 30, true, 4);
        CHECK(!b_huge.fits_budget && b_huge.m_mem_cap == 0 && b_huge.k_recycle == 0);
        const GcroDrBudget b_overflow =
            compute_gcrodr_budget(std::numeric_limits<std::size_t>::max(), 30, true, 4);
        CHECK(!b_overflow.fits_budget && b_overflow.m_mem_cap == 0 && b_overflow.k_recycle == 0);
        const GcroDrBudget b_nonpos_restart = compute_gcrodr_budget(kSmallBudgetN, 0, true, 4);
        CHECK(b_nonpos_restart.fits_budget &&
              b_nonpos_restart.m_mem_cap == static_cast<int>(kSmallBudgetN) &&
              b_nonpos_restart.k_recycle == 0);
    }

    // 9. Compact harmonic Ritz solver (harmonic_ritz.hpp): verifies orthonormality Q^T Q = I,
    //    pencil identity G * S = Q, complex-conjugate pair preservation, rank-deficient
    //    fallback, and checked input sizing.
    {
        using openlbm::detail::compute_harmonic_ritz_recycle;
        using openlbm::detail::HarmonicRitzResult;

        constexpr int m = 12;
        constexpr int mp1 = m + 1;
        std::vector<double> G(mp1 * m, 0.0);
        std::vector<double> M(mp1 * m, 0.0);
        // Build upper Hessenberg matrix with both real and complex eigenvalues
        for (int i = 0; i < m; ++i) {
            G[i * m + i] = (i < 4) ? (-0.2 - 0.1 * i) : (1.0 + 0.15 * i);
            if (i + 1 < m) {
                G[i * m + (i + 1)] = 0.6;
                G[(i + 1) * m + i] = (i % 2 == 0) ? -0.5 : 0.25;
            }
            M[i * m + i] = 1.0;
        }
        G[m * m + (m - 1)] = 0.3;

        const HarmonicRitzResult hr = compute_harmonic_ritz_recycle(G, M, m, /*k_max=*/5);
        CHECK(hr.k_actual >= 1 && hr.k_actual <= 5);

        double max_orth = 0.0;
        for (int i = 0; i < hr.k_actual; ++i) {
            for (int j = 0; j < hr.k_actual; ++j) {
                double s = 0.0;
                for (int r = 0; r < mp1; ++r) {
                    s += hr.Q_new[static_cast<std::size_t>(r * hr.k_actual + i)] *
                         hr.Q_new[static_cast<std::size_t>(r * hr.k_actual + j)];
                }
                max_orth = std::max(max_orth, std::abs(s - (i == j ? 1.0 : 0.0)));
            }
        }
        CHECK(max_orth < 1e-12);

        double max_gs = 0.0;
        for (int r = 0; r < mp1; ++r) {
            for (int c = 0; c < hr.k_actual; ++c) {
                double s = 0.0;
                for (int j = 0; j < m; ++j) {
                    s += G[static_cast<std::size_t>(r * m + j)] *
                         hr.S_new[static_cast<std::size_t>(j * hr.k_actual + c)];
                }
                max_gs = std::max(
                    max_gs, std::abs(s - hr.Q_new[static_cast<std::size_t>(r * hr.k_actual + c)]));
            }
        }
        CHECK(max_gs < 1e-12);

        // Degenerate zero G falls back cleanly with k_actual == 0.
        std::vector<double> G_zero(mp1 * m, 0.0);
        const HarmonicRitzResult hr_zero = compute_harmonic_ritz_recycle(G_zero, M, m, 4);
        CHECK(hr_zero.k_actual == 0);

        // Mismatched/truncated input dimensions fail safely with k_actual == 0.
        std::vector<double> G_short(4, 1.0);
        const HarmonicRitzResult hr_short = compute_harmonic_ritz_recycle(G_short, M, m, 4);
        CHECK(hr_short.k_actual == 0);
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All SlabBasis OOM tests passed.\n";
    return 0;
}
