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

void* operator new(std::size_t size) {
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

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

void* operator new[](std::size_t size, std::align_val_t al) {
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

void operator delete[](void* ptr, std::align_val_t) noexcept {
    g_tracker.record_aligned_free(ptr);
    aligned_free_impl(ptr);
}

void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept {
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

    // 6. FloatSlabBasis (4 bytes/element) preserves 64-byte alignment, half-size columns,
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

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All SlabBasis OOM tests passed.\n";
    return 0;
}
