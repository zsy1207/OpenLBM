#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <thread>
#include <vector>

#ifdef _MSC_VER
#include <malloc.h>
#endif

#include "krylov_workspace.hpp"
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
        CHECK(basis.memory_bytes() >= 13 * col_bytes);
        CHECK(basis.allocated_cols() == 13);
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

        // Small restart (< 10) has k_aug == 0 and incurs zero augmentation reservation overhead.
        // Flexible FP64 at N >= kArnoldiBlockMinN also budgets 7 aligned FP64 block scratch
        // vectors and expanded 4-vector partial_ workspace, capping m_mem_cap at 50 (<= 640 MiB).
        const GmresBudget b_r5 = compute_gmres_budget(kT127L20N, /*restart=*/5, true);
        CHECK(b_r5.k_aug == 0);
        CHECK(b_r5.m_mem_cap == 50);
        CHECK(gmres_krylov_bytes(kT127L20N, static_cast<std::size_t>(b_r5.m_mem_cap), true, 0) <=
              kMaxKrylovBytes);
        CHECK(gmres_krylov_bytes(kT127L20N, static_cast<std::size_t>(b_r5.m_mem_cap) + 1, true, 0) >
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
        // Exercise V, Z (FloatSlabBasis), retained Z_aug/W_aug with rotation,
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

    // 8. SlabBasis::reconfigure releases oversized slabs when shrinking max_cols below
    // currently allocated columns.
    {
        ScopedTracker scope;
        SlabBasis basis(kN, /*requested_slab_cols=*/4, /*max_cols=*/16);
        const std::size_t col_bytes = basis.stride() * sizeof(double);
        for (int j = 0; j < 12; ++j) {
            (void)basis.ensure_col(j);
        }
        CHECK(basis.allocated_cols() == 12);
        CHECK(g_tracker.live_aligned_bytes == 12 * col_bytes);

        // Shrink across a slab boundary: releases trailing 4-col slab
        basis.reconfigure(/*requested_slab_cols=*/4, /*max_cols=*/8);
        CHECK(basis.max_cols() == 8);
        CHECK(basis.allocated_cols() == 8);
        CHECK(g_tracker.live_aligned_bytes == 8 * col_bytes);

        // Shrink below the first slab size: releases remaining slabs so no oversized slab stays
        basis.reconfigure(/*requested_slab_cols=*/2, /*max_cols=*/2);
        CHECK(basis.max_cols() == 2);
        CHECK(basis.allocated_cols() == 0);
        CHECK(g_tracker.live_aligned_bytes == 0);
        (void)basis.ensure_col(0);
        CHECK(basis.allocated_cols() == 2);
        CHECK(g_tracker.live_aligned_bytes == 2 * col_bytes);
    }
    CHECK(g_tracker.live_aligned_bytes == 0);

    // 9. Complete GCRO-DR simultaneous peak memory budgeting accounts for aligned V/Z/V_tilde
    // (including the +1 conjugate-pair V_tilde column), simultaneous H_raw/H_rot/B_cols/gram_/
    // harmonic Ritz dense matrices, nthreads worker recycling scratch, and fixed work vectors;
    // returns fits_budget == false (no silent m=1 fallback) when budget cannot fit m = 1.
    {
        using openlbm::detail::compute_gcrodr_budget;
        using openlbm::detail::gcrodr_krylov_bytes;
        using openlbm::detail::gcrodr_max_recycle_depth;
        using openlbm::detail::gcrodr_recycle_depth;
        using openlbm::detail::GcroDrBudget;
        using openlbm::detail::kBasisTileSize;
        using openlbm::detail::kMaxGcroDrKrylovBytes;

        // Small grid: bounded by Krylov dimension N
        constexpr std::size_t kSmallN = 100;
        const GcroDrBudget b_small = compute_gcrodr_budget(kSmallN, 30, true, kMaxGcroDrKrylovBytes,
                                                           /*nthreads=*/4);
        CHECK(b_small.fits_budget);
        CHECK(b_small.m_mem_cap == static_cast<int>(kSmallN));
        CHECK(b_small.k_recycle == gcrodr_recycle_depth(b_small.m_mem_cap, true));
        CHECK(b_small.k_max_allowed == gcrodr_max_recycle_depth(b_small.m_mem_cap, true));
        CHECK(b_small.k_max_allowed == b_small.k_recycle + 1);
        CHECK(b_small.peak_bytes ==
              gcrodr_krylov_bytes(kSmallN, static_cast<std::size_t>(b_small.m_mem_cap), true,
                                  static_cast<std::size_t>(b_small.k_max_allowed), 4));
        CHECK(b_small.peak_bytes <= kMaxGcroDrKrylovBytes);

        // Worker recycling scratch scales monotonically with nthreads
        const std::size_t bytes_1t = gcrodr_krylov_bytes(
            kSmallN, 40, true, static_cast<std::size_t>(gcrodr_max_recycle_depth(40, true)), 1);
        const std::size_t bytes_8t = gcrodr_krylov_bytes(
            kSmallN, 40, true, static_cast<std::size_t>(gcrodr_max_recycle_depth(40, true)), 8);
        CHECK(bytes_8t > bytes_1t);
        const std::size_t k40_max = static_cast<std::size_t>(gcrodr_max_recycle_depth(40, true));
        CHECK(openlbm::detail::gcrodr_use_packed_recycle_panels(40, k40_max));
        const std::size_t pack40_elems = openlbm::detail::checked_align_up(
            openlbm::detail::kRecycleSubTileSize * 41, openlbm::detail::kAlignDoubles);
        const std::size_t cross40_elems =
            openlbm::detail::checked_align_up(41 * k40_max, openlbm::detail::kAlignDoubles);
        CHECK(bytes_8t - bytes_1t == 7 *
                                         (3 * openlbm::detail::kRecycleSubTileSize * k40_max +
                                          pack40_elems + cross40_elems) *
                                         sizeof(double));

        // When m + 1 > 21 * k_max, worker scratch falls back to compact unpacked 64-row panels.
        CHECK(!openlbm::detail::gcrodr_use_packed_recycle_panels(1000, 37));
        const std::size_t fb_1t = gcrodr_krylov_bytes(kSmallN, 1000, true, 37, 1);
        const std::size_t fb_8t = gcrodr_krylov_bytes(kSmallN, 1000, true, 37, 8);
        const std::size_t cross_fb_elems =
            openlbm::detail::checked_align_up(1001 * 37, openlbm::detail::kAlignDoubles);
        CHECK(fb_8t - fb_1t ==
              7 * (3 * openlbm::detail::kRecycleSubTileSize * 37 + cross_fb_elems) *
                  sizeof(double));
        CHECK(fb_8t <= openlbm::detail::gcrodr_restart_plan_bytes(kSmallN, 1000, true, 37, 8));

        // A tight limit must not silently spend the saved worker memory on a different
        // numerical restart. Freeze the previous planning boundary using its old 512-wide slots.
        constexpr std::size_t kBoundaryN = 8192, kBoundaryThreads = 4, kBoundaryM = 40;
        const std::size_t boundary_nblk = (kBoundaryN + kBasisTileSize - 1) / kBasisTileSize;
        const std::size_t compact =
            gcrodr_krylov_bytes(kBoundaryN, kBoundaryM, true, k40_max, kBoundaryThreads);
        const std::size_t old_plan =
            compact +
            (k40_max * boundary_nblk +
             kBoundaryThreads * (3 * (512 - 64) * k40_max - pack40_elems - cross40_elems)) *
                sizeof(double);
        CHECK(old_plan == openlbm::detail::gcrodr_restart_plan_bytes(kBoundaryN, kBoundaryM, true,
                                                                     k40_max, kBoundaryThreads));
        const auto exact = compute_gcrodr_budget(kBoundaryN, 30, true, old_plan, kBoundaryThreads);
        CHECK(exact.m_mem_cap == static_cast<int>(kBoundaryM) && exact.peak_bytes == compact);
        CHECK(
            compute_gcrodr_budget(kBoundaryN, 30, true, old_plan - 1, kBoundaryThreads).m_mem_cap <
            static_cast<int>(kBoundaryM));

        // T42L20 grid: N = (3*20 + 1) * (42 + 1)^2 = 112789
        constexpr std::size_t kT42L20N = 112789;
        const GcroDrBudget b_t42 =
            compute_gcrodr_budget(kT42L20N, 60, true, kMaxGcroDrKrylovBytes, /*nthreads=*/4);
        CHECK(b_t42.fits_budget);
        CHECK(b_t42.m_mem_cap >= 60);
        CHECK(b_t42.k_recycle == gcrodr_recycle_depth(b_t42.m_mem_cap, true));
        CHECK(b_t42.k_max_allowed == gcrodr_max_recycle_depth(b_t42.m_mem_cap, true));
        CHECK(b_t42.peak_bytes <= kMaxGcroDrKrylovBytes);
        const int next_m = b_t42.m_mem_cap + 1;
        CHECK(openlbm::detail::gcrodr_restart_plan_bytes(
                  kT42L20N, static_cast<std::size_t>(next_m), true,
                  static_cast<std::size_t>(gcrodr_max_recycle_depth(next_m, true)),
                  4) > kMaxGcroDrKrylovBytes);

        // Frozen default numerical strategy for T42L20 under the 128 MiB budget at 16 and 64
        // threads must remain unchanged: (74, 37) at 16 threads and (63, 32) at 64 threads.
        const GcroDrBudget b_t42_16 =
            compute_gcrodr_budget(kT42L20N, 60, true, kMaxGcroDrKrylovBytes, /*nthreads=*/16);
        CHECK(b_t42_16.fits_budget && b_t42_16.m_mem_cap == 74 && b_t42_16.k_max_allowed == 37);
        CHECK(b_t42_16.peak_bytes <= kMaxGcroDrKrylovBytes);
        const GcroDrBudget b_t42_64 =
            compute_gcrodr_budget(kT42L20N, 60, true, kMaxGcroDrKrylovBytes, /*nthreads=*/64);
        CHECK(b_t42_64.fits_budget && b_t42_64.m_mem_cap == 63 && b_t42_64.k_max_allowed == 32);
        CHECK(b_t42_64.peak_bytes <= kMaxGcroDrKrylovBytes);

        // Non-flexible (resting) has k_recycle == 0 and allows a wider subspace
        const GcroDrBudget b_t42_rest = compute_gcrodr_budget(kT42L20N, 60, false);
        CHECK(b_t42_rest.fits_budget);
        CHECK(b_t42_rest.k_recycle == 0);
        CHECK(b_t42_rest.k_max_allowed == 0);
        CHECK(b_t42_rest.m_mem_cap > b_t42.m_mem_cap);

        // Concrete simultaneous peak accounting check: V (m+1), Z (m), V_tilde (k_max_allowed =
        // k_target + 1), H_raw + H_rot + B_cols + gram_ + partial_ + proj/cross partials +
        // simultaneous harmonic Ritz matrices + nthreads worker recycling scratch + workspace
        // vectors must stay <= predicted peak_bytes <= budget.
        constexpr std::size_t kPeakN = 512;
        constexpr std::size_t kPeakThreads = 4;
        constexpr std::size_t kPeakBudgetBytes = 2ULL << 20; // 2 MiB
        const GcroDrBudget b_peak =
            compute_gcrodr_budget(kPeakN, 30, true, kPeakBudgetBytes, kPeakThreads);
        CHECK(b_peak.fits_budget);
        CHECK(b_peak.m_mem_cap >= 20);
        CHECK(b_peak.k_max_allowed > b_peak.k_recycle);
        {
            const std::size_t m = static_cast<std::size_t>(b_peak.m_mem_cap);
            const std::size_t km = static_cast<std::size_t>(b_peak.k_max_allowed);
            const std::size_t nblk = (kPeakN + kBasisTileSize - 1) / kBasisTileSize;

            openlbm::detail::KrylovWorkspace ws;
            ws.prepare(kPeakN, /*flexible=*/true, static_cast<int>(m + 1), static_cast<int>(m + 1),
                       static_cast<int>(m), static_cast<int>(km));
            for (std::size_t j = 0; j < m + 1; ++j)
                (void)ws.V->ensure_col(static_cast<int>(j));
            for (std::size_t j = 0; j < m; ++j)
                (void)ws.Z->ensure_col(static_cast<int>(j));
            for (std::size_t j = 0; j < km; ++j)
                (void)ws.V_tilde->ensure_col(static_cast<int>(j));

            const std::size_t eq_scale_bytes = 2 * kPeakN * sizeof(double);
            const std::size_t ortho_bytes = (2 * std::max<std::size_t>(64, 2 * (m + 1)) * nblk +
                                             2 * nblk + (m + 1) + m * (m - 1) / 2) *
                                                sizeof(double) +
                                            m * sizeof(std::vector<double>);
            const std::size_t rec_partial_bytes = (2 * km * nblk + nblk + 3 * km) * sizeof(double);
            const std::size_t hess_bytes = (m * (m + 3) + m * km + 7 * (m + 1)) * sizeof(double) +
                                           3 * m * sizeof(std::vector<double>);
            const std::size_t ritz_bytes =
                (3 * (m + 1) * m + 5 * m * m + (2 * m + 1) * km + 3 * (m + 1)) * sizeof(double);
            const std::size_t pack_slice = openlbm::detail::gcrodr_use_packed_recycle_panels(m, km)
                                               ? openlbm::detail::checked_align_up(
                                                     openlbm::detail::kRecycleSubTileSize * (m + 1),
                                                     openlbm::detail::kAlignDoubles)
                                               : 0;
            const std::size_t worker_scratch_bytes =
                kPeakThreads * (3 * openlbm::detail::kRecycleSubTileSize * km + pack_slice) *
                sizeof(double);

            const std::size_t actual_peak = ws.memory_bytes() + eq_scale_bytes + ortho_bytes +
                                            rec_partial_bytes + hess_bytes + ritz_bytes +
                                            worker_scratch_bytes;
            CHECK(actual_peak <= b_peak.peak_bytes);
            CHECK(b_peak.peak_bytes <= kPeakBudgetBytes);
        }

        // Unsatisfiable / zero / overflow budgets explicitly report fits_budget == false (no
        // silent m=1 allocation)
        const GcroDrBudget b_zero = compute_gcrodr_budget(kT42L20N, 30, true, 0);
        CHECK(!b_zero.fits_budget && b_zero.m_mem_cap == 0 && b_zero.k_recycle == 0);
        const std::size_t min_m1 = gcrodr_krylov_bytes(kT42L20N, 1, true, 0, 1);
        const GcroDrBudget b_just_short = compute_gcrodr_budget(kT42L20N, 30, true, min_m1 - 1);
        CHECK(!b_just_short.fits_budget && b_just_short.m_mem_cap == 0);
        const GcroDrBudget b_exact_m1 = compute_gcrodr_budget(kT42L20N, 30, true, min_m1);
        CHECK(b_exact_m1.fits_budget && b_exact_m1.m_mem_cap == 1 && b_exact_m1.k_recycle == 0);
        const GcroDrBudget b_huge = compute_gcrodr_budget(100'000'000, 30, true);
        CHECK(!b_huge.fits_budget && b_huge.m_mem_cap == 0);
        const GcroDrBudget b_overflow =
            compute_gcrodr_budget(std::numeric_limits<std::size_t>::max(), 30, true);
        CHECK(!b_overflow.fits_budget && b_overflow.m_mem_cap == 0);
    }

    // 10. KrylovWorkspacePool enforces atomic checked peak lease reservations under concurrency,
    // rejects over-cap acquire/update without allocating, bounds retained (idle) bytes separately,
    // and releases oversized slabs when shrinking.
    {
        using openlbm::detail::KrylovWorkspaceLease;
        using openlbm::detail::KrylovWorkspacePool;

        constexpr std::size_t kPoolN = 256;
        // Measure one modest workspace (~48 KiB) to set tight retained vs leased caps.
        std::size_t single_ws_bytes = 0;
        {
            KrylovWorkspacePool probe_pool;
            KrylovWorkspaceLease lease =
                KrylovWorkspaceLease::try_acquire_bytes(probe_pool, 1ULL << 20);
            CHECK(lease.active());
            lease.get().prepare(kPoolN, /*flexible=*/true, 8, 8, 8, 4);
            (void)lease.get().V->ensure_col(7);
            (void)lease.get().Z->ensure_col(7);
            (void)lease.get().V_tilde->ensure_col(3);
            single_ws_bytes = lease.get().memory_bytes();
            CHECK(probe_pool.leased_bytes() == (1ULL << 20));
            CHECK(probe_pool.retained_bytes() == 0);

            // Shrinking workspace must release oversized slabs immediately
            lease.get().prepare(kPoolN, /*flexible=*/true, 2, 2, 2, 0);
            CHECK(lease.get().V->allocated_cols() <= 2);
            CHECK(lease.get().Z->allocated_cols() <= 2);
            CHECK(lease.get().V_tilde == nullptr);
            CHECK(lease.get().memory_bytes() < single_ws_bytes);

            // Non-flexible prepare drops Z and V_tilde
            lease.get().prepare(kPoolN, /*flexible=*/false, 2, 2, 0, 0);
            CHECK(lease.get().Z == nullptr);
            CHECK(lease.get().V_tilde == nullptr);
        }

        // Pool with retained cap = 1.5x single workspace, leased cap = 2.5x single workspace
        const std::size_t retained_cap = single_ws_bytes + single_ws_bytes / 2;
        const std::size_t leased_cap = single_ws_bytes * 2 + single_ws_bytes / 2;
        KrylovWorkspacePool pool(retained_cap, leased_cap);
        {
            KrylovWorkspaceLease l1 =
                KrylovWorkspaceLease::try_acquire_bytes(pool, single_ws_bytes);
            CHECK(l1.active());
            l1.get().prepare(kPoolN, true, 8, 8, 8, 4);
            (void)l1.get().V->ensure_col(7);
            (void)l1.get().Z->ensure_col(7);
            (void)l1.get().V_tilde->ensure_col(3);

            KrylovWorkspaceLease l2 =
                KrylovWorkspaceLease::try_acquire_bytes(pool, single_ws_bytes);
            CHECK(l2.active());
            l2.get().prepare(kPoolN, true, 8, 8, 8, 4);
            (void)l2.get().V->ensure_col(7);
            (void)l2.get().Z->ensure_col(7);
            (void)l2.get().V_tilde->ensure_col(3);

            // A 3rd full lease exceeds leased_cap and must fail explicitly without allocating
            KrylovWorkspaceLease l3 =
                KrylovWorkspaceLease::try_acquire_bytes(pool, single_ws_bytes);
            CHECK(!l3.active());
            CHECK(pool.leased_bytes() == 2 * single_ws_bytes);

            // Checked reservation growth past leased_cap must be rejected cleanly
            CHECK(!l2.try_update_reservation(single_ws_bytes * 2));
            CHECK(l2.reserved_bytes() == single_ws_bytes);
            CHECK(pool.leased_bytes() == 2 * single_ws_bytes);
            CHECK(pool.retained_bytes() == 0);
        }
        // After both leases release, retained_bytes must stay <= retained_cap (at most 1 retained)
        CHECK(pool.leased_bytes() == 0);
        CHECK(pool.retained_bytes() <= retained_cap);
        CHECK(pool.pooled_count() == 1);

        // A workspace larger than retained_cap is dropped on release (not retained)
        {
            KrylovWorkspaceLease l_big = KrylovWorkspaceLease::try_acquire_bytes(pool, leased_cap);
            CHECK(l_big.active());
            l_big.get().prepare(kPoolN, true, 32, 32, 32, 16);
            (void)l_big.get().V->ensure_col(31);
            (void)l_big.get().Z->ensure_col(31);
            (void)l_big.get().V_tilde->ensure_col(15);
            CHECK(l_big.get().memory_bytes() > retained_cap);
        }
        CHECK(pool.leased_bytes() == 0);
        CHECK(pool.retained_bytes() == 0);
        CHECK(pool.pooled_count() == 0);

        // Concurrent atomic reservation stress test: 8 threads competing for a 3-slot pool
        constexpr std::size_t kSlotBytes = 64ULL << 10;
        constexpr std::size_t kCapBytes = 3 * kSlotBytes;
        KrylovWorkspacePool mt_pool(kSlotBytes, kCapBytes);
        std::atomic<int> active_leases{0};
        std::atomic<int> max_concurrent{0};
        std::atomic<int> rejections{0};
        std::atomic<bool> cap_violated{false};
        std::vector<std::thread> workers;
        for (int t = 0; t < 8; ++t) {
            workers.emplace_back([&]() {
                for (int iter = 0; iter < 50; ++iter) {
                    KrylovWorkspaceLease lease =
                        KrylovWorkspaceLease::try_acquire_bytes(mt_pool, kSlotBytes);
                    if (!lease.active()) {
                        rejections.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    const int cur = active_leases.fetch_add(1, std::memory_order_acq_rel) + 1;
                    int prev = max_concurrent.load(std::memory_order_relaxed);
                    while (cur > prev && !max_concurrent.compare_exchange_weak(prev, cur)) {
                    }
                    if (mt_pool.leased_bytes() > kCapBytes) {
                        cap_violated.store(true, std::memory_order_release);
                    }
                    std::this_thread::yield();
                    active_leases.fetch_sub(1, std::memory_order_acq_rel);
                }
            });
        }
        for (auto& w : workers)
            w.join();
        CHECK(!cap_violated.load());
        CHECK(max_concurrent.load() <= 3);
        CHECK(mt_pool.leased_bytes() == 0);
        CHECK(mt_pool.retained_bytes() <= kSlotBytes);
    }

    // 11. Aligned residual buffer (r_buf) alignment & memory accounting, allocation-free pool
    // eviction under OOM, KrylovWorkspace::prepare rollback, and FloatSlabBasis::ensure_col strong
    // exception guarantee.
    {
        using openlbm::detail::checked_align_up;
        using openlbm::detail::FloatSlabBasis;
        using openlbm::detail::gcrodr_krylov_bytes;
        using openlbm::detail::kAlignDoubles;
        using openlbm::detail::KrylovWorkspace;
        using openlbm::detail::KrylovWorkspaceLease;
        using openlbm::detail::KrylovWorkspacePool;

        // 11a. Non-multiple-of-8 length: r_buf and w_buf are 64-byte aligned, padded, and
        // accounted in both KrylovWorkspace::memory_bytes() and gcrodr_krylov_bytes().
        constexpr std::size_t kOddN = 101;
        const std::size_t expected_aligned_bytes =
            checked_align_up(kOddN, kAlignDoubles) * sizeof(double);
        CHECK(expected_aligned_bytes > kOddN * sizeof(double));
        {
            ScopedTracker scope;
            KrylovWorkspace ws;
            ws.prepare(kOddN, /*flexible=*/true, 4, 4, 4, 2);
            g_tracker.active = false;

            CHECK(ws.r_buf != nullptr);
            CHECK(ws.w_buf != nullptr);
            CHECK(reinterpret_cast<std::uintptr_t>(ws.r_buf.get()) % kCacheLineBytes == 0);
            CHECK(reinterpret_cast<std::uintptr_t>(ws.w_buf.get()) % kCacheLineBytes == 0);
            CHECK(ws.r_buf_bytes == expected_aligned_bytes);
            CHECK(ws.w_buf_bytes == expected_aligned_bytes);
            CHECK(g_tracker.live_aligned_bytes == 2 * expected_aligned_bytes);
            CHECK(ws.memory_bytes() >= 2 * expected_aligned_bytes + 4 * kOddN * sizeof(double));

            // gcrodr_krylov_bytes with m = 0 accounts for fixed workspace including aligned r_buf
            // and w_buf plus EquationScale vectors.
            CHECK(gcrodr_krylov_bytes(kOddN, 0, true, 0, 1) >=
                  ws.memory_bytes() + 2 * kOddN * sizeof(double));
        }
        CHECK(g_tracker.live_aligned_bytes == 0);

        // 11b. KrylovWorkspacePool::release eviction performs zero heap allocations and keeps
        // retained_bytes() / pooled_count() / leased_bytes() exact even when operator new fails.
        {
            constexpr std::size_t kEvictN = 128;
            KrylovWorkspace probe;
            probe.prepare(kEvictN, /*flexible=*/true, 4, 4, 4, 2);
            (void)probe.V->ensure_col(3);
            const std::size_t small_bytes = probe.memory_bytes();

            KrylovWorkspace big_probe;
            big_probe.prepare(kEvictN, /*flexible=*/true, 16, 16, 8, 4);
            (void)big_probe.V->ensure_col(15);
            const std::size_t big_bytes = big_probe.memory_bytes();
            CHECK(big_bytes > small_bytes);

            // Pool that fits 4 small workspaces (kMaxPooled) OR 1 big workspace.
            const std::size_t retained_cap = std::max(big_bytes, 4 * small_bytes);
            const std::size_t leased_cap = 8 * big_bytes;
            KrylovWorkspacePool pool(retained_cap, leased_cap);

            // Populate pool with kMaxPooled small workspaces.
            std::vector<KrylovWorkspaceLease> leases;
            leases.reserve(KrylovWorkspacePool::kMaxPooled);
            for (std::size_t i = 0; i < KrylovWorkspacePool::kMaxPooled; ++i) {
                KrylovWorkspaceLease l = KrylovWorkspaceLease::try_acquire_bytes(pool, small_bytes);
                CHECK(l.active());
                l.get().prepare(kEvictN, /*flexible=*/true, 4, 4, 4, 2);
                (void)l.get().V->ensure_col(3);
                leases.push_back(std::move(l));
            }
            leases.clear();
            CHECK(pool.leased_bytes() == 0);
            CHECK(pool.pooled_count() == KrylovWorkspacePool::kMaxPooled);
            CHECK(pool.retained_bytes() == KrylovWorkspacePool::kMaxPooled * small_bytes);

            // Acquire a big workspace (takes 1 from pool, leaving 3 retained) and grow it.
            KrylovWorkspaceLease big_lease =
                KrylovWorkspaceLease::try_acquire_bytes(pool, big_bytes);
            CHECK(big_lease.active());
            big_lease.get().prepare(kEvictN, /*flexible=*/true, 16, 16, 8, 4);
            (void)big_lease.get().V->ensure_col(15);
            const std::size_t actual_big_bytes = big_lease.get().memory_bytes();
            CHECK(actual_big_bytes <= retained_cap);

            // Fail ALL unaligned heap allocations during release() eviction.
            {
                ScopedTracker scope;
                g_tracker.fail_unaligned_start = 1;
                g_tracker.fail_unaligned_count = 1000;
                big_lease.release();
                g_tracker.active = false;
                CHECK(g_tracker.unaligned_calls == 0);
            }
            CHECK(pool.leased_bytes() == 0);
            CHECK(pool.pooled_count() >= 1);
            CHECK(pool.retained_bytes() <= retained_cap);

            // Drain pool and verify retained_bytes() returns to exact 0 (proving no accounting
            // drift occurred during eviction under OOM).
            std::vector<KrylovWorkspaceLease> drained;
            while (pool.pooled_count() > 0) {
                KrylovWorkspaceLease l =
                    KrylovWorkspaceLease::try_acquire_bytes(pool, retained_cap);
                CHECK(l.active());
                drained.push_back(std::move(l));
            }
            CHECK(pool.retained_bytes() == 0);
            for (auto& l : drained) {
                l.get().reset_all();
            }
            drained.clear();
            CHECK(pool.leased_bytes() == 0);
        }
        CHECK(g_tracker.live_aligned_bytes == 0);

        // 11c. KrylovWorkspace::prepare rolls back partial allocations on std::bad_alloc.
        {
            ScopedTracker scope;
            KrylovWorkspace ws;
            // Allow b.resize and r_buf, fail the second unaligned vector (z.resize).
            g_tracker.fail_unaligned_start = 2;
            g_tracker.fail_unaligned_count = 1;

            bool threw = false;
            try {
                ws.prepare(kOddN, /*flexible=*/true, 4, 4, 4, 2);
            } catch (const std::bad_alloc&) {
                threw = true;
            }
            g_tracker.active = false;

            CHECK(threw);
            CHECK(ws.n == 0);
            CHECK(ws.r_buf == nullptr);
            CHECK(ws.w_buf == nullptr);
            CHECK(ws.r_buf_bytes == 0);
            CHECK(ws.w_buf_bytes == 0);
            CHECK(g_tracker.live_aligned_bytes == 0);
        }

        // 11d. FloatSlabBasis::ensure_col preserves strong exception guarantee when metadata
        // reserve throws std::bad_alloc across chunk fallback (no leaked slabs or columns).
        {
            ScopedTracker scope;
            FloatSlabBasis fb(kOddN, /*requested_slab_cols=*/4, /*max_cols=*/8);
            g_tracker.fail_unaligned_start = 1;
            g_tracker.fail_unaligned_count = 10;

            bool threw = false;
            try {
                (void)fb.ensure_col(0);
            } catch (const std::bad_alloc&) {
                threw = true;
            }
            g_tracker.active = false;

            CHECK(threw);
            CHECK(fb.allocated_cols() == 0);
            CHECK(g_tracker.live_aligned_bytes == 0);
        }
    }

    // 12. GcroDrRecycleScratch preallocates exact-capacity projection and OpenMP worker scratch
    // once so transitioning k from k_target to k_max_allowed = k_target + 1 performs zero
    // dynamic std::vector reallocations or temporary old/new buffer allocations.
    {
        using openlbm::detail::compute_gcrodr_budget;
        using openlbm::detail::gcrodr_krylov_bytes;
        using openlbm::detail::GcroDrBudget;
        using openlbm::detail::GcroDrRecycleScratch;
        using openlbm::detail::kBasisTileSize;

        // 12a. Zero-recycle case performs zero heap allocations (both aligned and unaligned).
        {
            ScopedTracker scope;
            GcroDrRecycleScratch empty_scratch(8192, /*m_max=*/40, /*k_max_allowed=*/0,
                                               /*nthreads=*/4);
            g_tracker.active = false;
            CHECK(g_tracker.unaligned_calls == 0);
            CHECK(g_tracker.aligned_alloc_count == 0);
            CHECK(empty_scratch.pack_scratch == nullptr);
            CHECK(empty_scratch.pack_scratch_bytes == 0);
            CHECK(empty_scratch.memory_bytes() == 0);
        }

        // 12b. Multi-threaded (n >= 4096) exact-capacity preallocation and zero-alloc reuse
        // across k_target -> k_max_allowed.
        constexpr std::size_t kRecN = 8192;
        constexpr std::size_t kRecThreads = 4;
        const GcroDrBudget b_rec =
            compute_gcrodr_budget(kRecN, 30, /*flexible=*/true, 8ULL << 20, kRecThreads);
        CHECK(b_rec.fits_budget);
        CHECK(b_rec.k_recycle > 0);
        CHECK(b_rec.k_max_allowed == b_rec.k_recycle + 1);

        const std::size_t m_max = static_cast<std::size_t>(b_rec.m_mem_cap);
        const std::size_t k_target = static_cast<std::size_t>(b_rec.k_recycle);
        const std::size_t k_max = static_cast<std::size_t>(b_rec.k_max_allowed);
        const std::size_t nblk = (kRecN + kBasisTileSize - 1) / kBasisTileSize;
        const std::size_t expected_proj_elems = k_max * nblk;
        const std::size_t expected_cross_slice =
            openlbm::detail::checked_align_up((m_max + 1) * k_max, openlbm::detail::kAlignDoubles);
        const std::size_t expected_cross_elems = kRecThreads * expected_cross_slice;
        const std::size_t expected_worker_elems =
            3 * kRecThreads * openlbm::detail::kRecycleSubTileSize * k_max;
        const std::size_t expected_pack_slice = openlbm::detail::checked_align_up(
            openlbm::detail::kRecycleSubTileSize * (m_max + 1), openlbm::detail::kAlignDoubles);
        const std::size_t expected_pack_elems = kRecThreads * expected_pack_slice;
        const std::size_t expected_pack_bytes = expected_pack_elems * sizeof(double);

        GcroDrRecycleScratch scratch(kRecN, m_max, k_max, kRecThreads);
        CHECK(scratch.proj_partial.size() == expected_proj_elems);
        CHECK(scratch.proj_partial.capacity() == expected_proj_elems);
        CHECK(scratch.proj_tile_sq.size() == nblk);
        CHECK(scratch.proj_tile_sq.capacity() == nblk);
        CHECK(scratch.cross_partial.size() == expected_cross_elems);
        CHECK(scratch.cross_partial.capacity() == expected_cross_elems);
        CHECK(scratch.recycle_scratch.size() == expected_worker_elems);
        CHECK(scratch.recycle_scratch.capacity() == expected_worker_elems);
        CHECK(scratch.pack_scratch != nullptr);
        CHECK(reinterpret_cast<std::uintptr_t>(scratch.pack_scratch.get()) % kCacheLineBytes == 0);
        CHECK(scratch.pack_per_thread_elems == expected_pack_slice);
        CHECK(scratch.pack_scratch_bytes == expected_pack_bytes);
        CHECK(scratch.c_proj.capacity() == k_max);
        CHECK(scratch.c_step.capacity() == k_max);

        // Exact byte total matches budgeted rec_partial_doubles (excluding D_k) +
        // worker_scratch_doubles (output tiles + pack_scratch) in gcrodr_krylov_bytes.
        const std::size_t expected_scratch_bytes =
            (expected_proj_elems + expected_cross_elems + nblk + 2 * k_max + expected_worker_elems +
             expected_pack_elems) *
            sizeof(double);
        CHECK(scratch.memory_bytes() == expected_scratch_bytes);

        // Fail ALL heap allocations while exercising k = k_target and then k = k_max_allowed.
        {
            ScopedTracker scope;
            g_tracker.fail_unaligned_start = 1;
            g_tracker.fail_unaligned_count = 1000;
            g_tracker.fail_aligned_above_bytes = 0;
            scratch.c_proj.assign(k_target, 1.0);
            scratch.c_step.assign(k_target, 2.0);
            scratch.c_proj.assign(k_max, 3.0);
            scratch.c_step.assign(k_max, 4.0);
            scratch.proj_partial[expected_proj_elems - 1] = 5.0;
            scratch.cross_partial[expected_cross_elems - 1] = 6.0;
            scratch.proj_tile_sq[nblk - 1] = 7.0;
            scratch.recycle_scratch[expected_worker_elems - 1] = 8.0;
            scratch.pack_scratch[expected_pack_elems - 1] = 9.0;
            g_tracker.active = false;
            CHECK(g_tracker.unaligned_calls == 0);
            CHECK(g_tracker.aligned_alloc_count == 0);
        }
        CHECK(scratch.c_proj.capacity() == k_max);
        CHECK(scratch.c_step.capacity() == k_max);
        CHECK(scratch.cross_partial.capacity() == expected_cross_elems);
        CHECK(scratch.recycle_scratch.capacity() == expected_worker_elems);
        CHECK(scratch.pack_scratch_bytes == expected_pack_bytes);

        // 12c. Small-N (n < 4096) caps worker scratch to 1 thread (strictly <= budgeted nthreads).
        GcroDrRecycleScratch small_scratch(512, m_max, k_max, kRecThreads);
        CHECK(small_scratch.cross_partial.size() == expected_cross_slice);
        CHECK(small_scratch.cross_partial.capacity() == expected_cross_slice);
        CHECK(small_scratch.recycle_scratch.size() ==
              3 * openlbm::detail::kRecycleSubTileSize * k_max);
        CHECK(small_scratch.recycle_scratch.capacity() ==
              3 * openlbm::detail::kRecycleSubTileSize * k_max);
        CHECK(small_scratch.pack_scratch != nullptr);
        CHECK(small_scratch.pack_per_thread_elems == expected_pack_slice);
        CHECK(small_scratch.pack_scratch_bytes == expected_pack_slice * sizeof(double));
        CHECK(small_scratch.memory_bytes() <= expected_scratch_bytes);

        // 12d. Compact fallback when m_max + 1 > 21 * k_max allocates zero pack_scratch bytes.
        {
            ScopedTracker scope;
            GcroDrRecycleScratch fallback_scratch(8192, /*m_max=*/1000, /*k_max_allowed=*/37,
                                                  /*nthreads=*/4);
            g_tracker.active = false;
            CHECK(g_tracker.aligned_alloc_count == 0);
            CHECK(fallback_scratch.pack_scratch == nullptr);
            CHECK(fallback_scratch.pack_per_thread_elems == 0);
            CHECK(fallback_scratch.pack_scratch_bytes == 0);
            CHECK(fallback_scratch.recycle_scratch.size() ==
                  3 * 4 * openlbm::detail::kRecycleSubTileSize * 37);
        }
    }

    // 13. FloatSlabBasis (4 bytes/element) preserves 64-byte alignment, half-size columns,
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

    // 14. Opt-in low-memory GMRES budget accounts for actual aligned float32 V_f and Z,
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

    // 10. Blocked s-step FP64 (s=4) memory budget enforcement for flexible N >= kArnoldiBlockMinN.
    {
        using openlbm::detail::alloc_aligned_doubles;
        using openlbm::detail::compute_gmres_budget;
        using openlbm::detail::FloatSlabBasis;
        using openlbm::detail::gmres_krylov_bytes;
        using openlbm::detail::GmresBudget;
        using openlbm::detail::kArnoldiBlockMinN;
        using openlbm::detail::kArnoldiBlockSize;
        using openlbm::detail::kBasisTileSize;
        using openlbm::detail::kMaxKrylovBytes;
        using openlbm::detail::lgmres_aug_depth;

        // Representative large grids (T42L20, T63L20, T85L20) stay strictly within kMaxKrylovBytes.
        const std::size_t large_grids[] = {110948, 249856, 451156};
        for (const std::size_t n : large_grids) {
            const GmresBudget b = compute_gmres_budget(n, /*restart=*/60, true);
            CHECK(b.m_mem_cap >= 1);
            CHECK(gmres_krylov_bytes(n, static_cast<std::size_t>(b.m_mem_cap), true,
                                     static_cast<std::size_t>(b.k_aug)) <= kMaxKrylovBytes);
            CHECK(gmres_krylov_bytes(n, static_cast<std::size_t>(b.m_mem_cap) + 1, true,
                                     static_cast<std::size_t>(lgmres_aug_depth(
                                         std::min(60, b.m_mem_cap + 1)))) > kMaxKrylovBytes);
        }

        // Below kArnoldiBlockMinN, blocked FP64 scratch is not allocated, so bytes jump at
        // threshold.
        const std::size_t b_below = gmres_krylov_bytes(kArnoldiBlockMinN - 1, 20, true, 0);
        const std::size_t b_at = gmres_krylov_bytes(kArnoldiBlockMinN, 20, true, 0);
        CHECK(b_at > b_below + (2 * kArnoldiBlockSize - 1) * kArnoldiBlockMinN * sizeof(double));

        // Multi-cycle allocation accounting at N = kArnoldiBlockMinN (exact blocked FP64
        // threshold).
        constexpr std::size_t kBlkN = kArnoldiBlockMinN;
        constexpr std::size_t kBlkBudgetBytes = 8ULL << 20; // 8 MiB
        constexpr int kBlkRestart = 15;
        const GmresBudget b_blk = compute_gmres_budget(kBlkN, kBlkRestart, true, kBlkBudgetBytes);
        CHECK(b_blk.m_mem_cap >= kBlkRestart);
        CHECK(b_blk.k_aug == 3);
        const std::size_t predicted =
            gmres_krylov_bytes(kBlkN, static_cast<std::size_t>(b_blk.m_mem_cap), true,
                               static_cast<std::size_t>(b_blk.k_aug));
        CHECK(predicted <= kBlkBudgetBytes);

        {
            ScopedTracker scope;
            const int m_cap = b_blk.m_mem_cap;
            const int m_init = std::min(kBlkRestart, m_cap);
            SlabBasis V(kBlkN, m_init, m_cap);
            FloatSlabBasis Z(kBlkN, m_init, m_cap);
            std::vector<decltype(alloc_aligned_doubles(0))> blk_vecs;
            for (int p = 0; p < 2 * kArnoldiBlockSize - 1; ++p) {
                blk_vecs.push_back(alloc_aligned_doubles(kBlkN));
            }
            std::vector<std::vector<double>> Z_aug, W_aug, H, gram;
            std::vector<double> partial, corr, block_C;
            const std::size_t nblk = (kBlkN + kBasisTileSize - 1) / kBasisTileSize;
            std::vector<double> tile_sq0(static_cast<std::size_t>(kArnoldiBlockSize) * nblk, 0.0);
            std::vector<double> tile_sq(static_cast<std::size_t>(kArnoldiBlockSize) * nblk, 0.0);
            std::vector<double> tile_dot(nblk, 0.0);
            int n_aug = 0;

            for (int cycle = 0; cycle < b_blk.k_aug + 2; ++cycle) {
                H.clear();
                const int m_arnoldi = std::max(1, m_cap - n_aug);
                for (int j = 0; j < m_cap; ++j) {
                    (void)V.ensure_col(j);
                    if (j < m_arnoldi) {
                        (void)Z.ensure_col(j);
                    }
                    H.emplace_back(static_cast<std::size_t>(j) + 2, 0.0);
                    const std::size_t ncols = static_cast<std::size_t>(j) + 1;
                    if (gram.size() < ncols) gram.resize(ncols);
                    gram[static_cast<std::size_t>(j)].resize(static_cast<std::size_t>(j));
                    const std::size_t entries = static_cast<std::size_t>(kArnoldiBlockSize) * ncols;
                    if (partial.size() < entries * nblk) {
                        partial.resize(std::max<std::size_t>(256, 2 * entries) * nblk);
                    }
                    corr.assign(entries, 0.0);
                    block_C.assign(entries, 0.0);
                }
                if (b_blk.k_aug > 0) {
                    if (n_aug == b_blk.k_aug) {
                        std::rotate(Z_aug.begin(), Z_aug.begin() + 1, Z_aug.end());
                        std::rotate(W_aug.begin(), W_aug.begin() + 1, W_aug.end());
                        --n_aug;
                    }
                    if (static_cast<int>(Z_aug.size()) <= n_aug) {
                        Z_aug.emplace_back(kBlkN, 0.0);
                        W_aug.emplace_back(kBlkN, 0.0);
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
                    (h_elems + gram_elems + partial.size() + corr.size() + block_C.size() +
                     tile_sq0.size() + tile_sq.size() + tile_dot.size() + aug_elems) *
                        sizeof(double);
                CHECK(retained_bytes <= predicted);
                CHECK(retained_bytes <= kBlkBudgetBytes);
            }
        }
        CHECK(g_tracker.live_aligned_bytes == 0);
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All SlabBasis OOM tests passed.\n";
    return 0;
}
