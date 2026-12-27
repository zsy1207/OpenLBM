#include <algorithm>
#include <atomic>
#include <cstddef>
#include <iostream>
#include <thread>
#include <vector>

#include "zonal_dense_scratch_pool.hpp"

using namespace openlbm::detail;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond << "\n";           \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

void test_slot_count_and_budget_invariants() {
    // Zero cutoff or zero threads allocates zero dense pool slots and zero bytes.
    for (int nt : {0, 1, 2, 4, 8}) {
        CHECK(choose_dense_pool_slots(nt, 21, 0) == 0);
        CHECK(dense_pool_bytes(choose_dense_pool_slots(nt, 21, 0), 21, 0) == 0);
    }
    CHECK(choose_dense_pool_slots(0, 21, 42) == 0);

    // n_schur == 1 only needs 1 slot even with many worker threads.
    for (int nt : {1, 2, 4, 8}) {
        CHECK(choose_dense_pool_slots(nt, 21, 1) == 1);
    }

    // Single-threaded build always uses 1 slot when n_schur >= 1.
    for (int ns : {1, 2, 20, 42, 85}) {
        CHECK(choose_dense_pool_slots(1, 21, ns) == 1);
    }

    // Multi-threaded builds cap dense pool slots at kMaxDensePoolSlots (2).
    for (int nt : {2, 4, 8, 16}) {
        CHECK(choose_dense_pool_slots(nt, 21, 42) == 2);
        CHECK(choose_dense_pool_slots(nt, 21, 63) == 2);
        CHECK(choose_dense_pool_slots(nt, 21, 85) == 2);
    }

    // Budget fallback: when two tiered slots exceed kMaxBuildScratchBytes (256 MiB),
    // choose_dense_pool_slots drops back to 1 slot.
    // B = 21, n_schur = 150 -> dim0 = 3150, slot0 ~ 158 MiB, slot0 + slot1 ~ 315 MiB > 256 MiB.
    CHECK(dense_pool_bytes(2, 21, 150) > kMaxBuildScratchBytes);
    CHECK(choose_dense_pool_slots(4, 21, 150) == 1);
}

void test_tiered_pool_bytes_and_thread_scaling() {
    struct Case {
        int K;
        int T;
        int n_schur;
        int team;
    };
    const Case cases[] = {
        {20, 42, 42, 4},
        {20, 42, 20, 4},
        {20, 63, 63, 4},
        {20, 85, 85, 4},
    };
    for (const auto& c : cases) {
        const int B = c.K + 1;
        const int nthreads = choose_zonal_build_threads(c.team, c.K, B, c.T, c.n_schur);
        CHECK(nthreads == c.team);

        const int slots = choose_dense_pool_slots(nthreads, B, c.n_schur);
        CHECK(slots == kMaxDensePoolSlots);

        const int dim0 = B * c.n_schur;
        const int dim1 = B * (c.n_schur - 1);
        const std::size_t elem0 = split_size(dim0, dim0);
        const std::size_t elem1 = split_size(dim1, dim1);
        const std::size_t expected_bytes = (elem0 + elem1) * sizeof(double);
        const std::size_t unpooled_4t_bytes =
            static_cast<std::size_t>(c.team) * elem0 * sizeof(double);

        CHECK(dense_pool_bytes(slots, B, c.n_schur) == expected_bytes);
        // Tiered 2-slot pool must strictly use less than half the FP64 dense bytes of 4 unpooled
        // per-thread buffers (since slot 1 < slot 0 and 2 < 4).
        CHECK(expected_bytes < unpooled_4t_bytes / 2);
        CHECK(expected_bytes + static_cast<std::size_t>(nthreads) *
                                   zonal_worker_scratch_bytes(c.K, B, c.T, c.n_schur) <=
              kMaxBuildScratchBytes);
    }

    // Verify exact T42L20 4-thread pool allocation geometry and savings (~24.3 MiB saved).
    DenseScratchPool pool;
    const int B = 21;
    const int n_schur = 42;
    const int n_slots = choose_dense_pool_slots(4, B, n_schur);
    pool.allocate(n_slots, B, n_schur);
    CHECK(pool.slot_count() == 2);
    const std::size_t elem0 = split_size(B * n_schur, B * n_schur);
    const std::size_t elem1 = split_size(B * (n_schur - 1), B * (n_schur - 1));
    CHECK(pool.slot_elements(0) == elem0);
    CHECK(pool.slot_elements(1) == elem1);
    CHECK(pool.slot_bytes(0) == elem0 * sizeof(double));
    CHECK(pool.slot_bytes(1) == elem1 * sizeof(double));
    CHECK(pool.total_bytes() == (elem0 + elem1) * sizeof(double));
    const std::size_t unpooled_bytes = 4 * elem0 * sizeof(double);
    const std::size_t saved_bytes = unpooled_bytes - pool.total_bytes();
    CHECK(saved_bytes > (24u << 20)); // ~24.34 MiB exact dense scratch savings at T42L20
    CHECK(pool.in_use_count() == 0);
#if defined(__unix__) || defined(__APPLE__)
    CHECK(pool.slots[0].uses_mmap());
    CHECK(pool.slots[1].uses_mmap());
#endif
}

void test_uninit_buffer_mmap_threshold_and_lifecycle() {
    UninitBuffer<double> small;
    small.allocate(1024); // 8 KiB < 1 MiB
    CHECK(small.size() == 1024);
    CHECK(small.bytes() == 1024 * sizeof(double));
    CHECK(small.data() != nullptr);
    CHECK(!small.uses_mmap());
    small.reset();
    CHECK(small.size() == 0);
    CHECK(small.data() == nullptr);

    UninitBuffer<double> large;
    const std::size_t n_large = (kMmapThresholdBytes / sizeof(double)) + 64;
    large.allocate(n_large);
    CHECK(large.size() == n_large);
    CHECK(large.data() != nullptr);
#if defined(__unix__) || defined(__APPLE__)
    CHECK(large.uses_mmap());
#endif
    double* raw = large.data();
    UninitBuffer<double> moved(std::move(large));
    CHECK(large.data() == nullptr);
    CHECK(large.size() == 0);
    CHECK(moved.data() == raw);
    CHECK(moved.size() == n_large);
    moved.reset();
    CHECK(moved.data() == nullptr);
    CHECK(moved.size() == 0);
}

void test_smallest_fitting_slot_and_edge_allocations() {
    // n_schur == 0 allocates nothing.
    DenseScratchPool empty_pool;
    empty_pool.allocate(choose_dense_pool_slots(4, 21, 0), 21, 0);
    CHECK(empty_pool.slot_count() == 0);
    CHECK(empty_pool.total_bytes() == 0);

    // n_schur == 1 allocates 1 slot.
    DenseScratchPool single_pool;
    single_pool.allocate(choose_dense_pool_slots(4, 21, 1), 21, 1);
    CHECK(single_pool.slot_count() == 1);
    double* p = single_pool.acquire(split_size(21, 21));
    CHECK(p == single_pool.slots[0].data());
    CHECK(single_pool.in_use_count() == 1);
    single_pool.release(p);
    CHECK(single_pool.in_use_count() == 0);

    // Tiered 2-slot preference: m >= 2 (fits in slot 1) acquires slot 1 first,
    // leaving slot 0 free for m == 1.
    DenseScratchPool tiered;
    const int B = 6;
    const int n_schur = 8;
    tiered.allocate(2, B, n_schur);
    CHECK(tiered.slot_count() == 2);
    const std::size_t need_m1 = split_size(B * n_schur, B * n_schur);
    const std::size_t need_m2 = split_size(B * (n_schur - 1), B * (n_schur - 1));
    CHECK(need_m1 > need_m2);

    double* p_m2 = tiered.acquire(need_m2);
    CHECK(p_m2 == tiered.slots[1].data());
    CHECK(tiered.in_use_count() == 1);

    double* p_m1 = tiered.acquire(need_m1);
    CHECK(p_m1 == tiered.slots[0].data());
    CHECK(tiered.in_use_count() == 2);

    tiered.release(p_m1);
    CHECK(tiered.in_use_count() == 1);
    tiered.release(p_m2);
    CHECK(tiered.in_use_count() == 0);
}

void test_concurrent_pool_contention_and_disjointness() {
    const int B = 6;
    const int n_schur = 24;
    DenseScratchPool pool;
    pool.allocate(choose_dense_pool_slots(8, B, n_schur), B, n_schur);
    CHECK(pool.slot_count() == 2);

    double* const slot0 = pool.slots[0].data();
    double* const slot1 = pool.slots[1].data();

    std::atomic<int> next_m{1};
    std::atomic<int> active{0};
    std::atomic<int> peak_active{0};
    std::atomic<int> bad_ptr{0};
    std::atomic<int> slot0_holders{0};
    std::atomic<int> slot1_holders{0};
    std::atomic<int> alias_violations{0};

    constexpr int kNumThreads = 8;
    std::vector<std::thread> threads;
    threads.reserve(kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
        threads.emplace_back([&]() {
            for (;;) {
                const int m = next_m.fetch_add(1, std::memory_order_relaxed);
                if (m > n_schur) break;
                const int dim = B * (n_schur - m + 1);
                const std::size_t elems = split_size(dim, dim);
                double* buf = DenseScratchPool::acquire_hook(&pool, elems);
                const int cur = active.fetch_add(1, std::memory_order_acq_rel) + 1;
                int prev_peak = peak_active.load(std::memory_order_relaxed);
                while (cur > prev_peak && !peak_active.compare_exchange_weak(
                                              prev_peak, cur, std::memory_order_relaxed)) {
                }

                if (buf == slot0) {
                    if (slot0_holders.fetch_add(1, std::memory_order_acq_rel) != 0) {
                        alias_violations.fetch_add(1, std::memory_order_relaxed);
                    }
                } else if (buf == slot1) {
                    if (slot1_holders.fetch_add(1, std::memory_order_acq_rel) != 0) {
                        alias_violations.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (elems > pool.slot_elements(1)) {
                        bad_ptr.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    bad_ptr.fetch_add(1, std::memory_order_relaxed);
                }

                // Touch first and last elements to verify exclusive writable storage.
                buf[0] = static_cast<double>(m);
                buf[elems - 1] = static_cast<double>(m);
                std::this_thread::yield();

                if (buf == slot0) {
                    slot0_holders.fetch_sub(1, std::memory_order_acq_rel);
                } else if (buf == slot1) {
                    slot1_holders.fetch_sub(1, std::memory_order_acq_rel);
                }
                active.fetch_sub(1, std::memory_order_acq_rel);
                DenseScratchPool::release_hook(&pool, buf);
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }

    CHECK(bad_ptr.load() == 0);
    CHECK(alias_violations.load() == 0);
    CHECK(active.load() == 0);
    CHECK(peak_active.load() >= 1);
    CHECK(peak_active.load() <= static_cast<int>(pool.slot_count()));
    CHECK(pool.in_use_count() == 0);
}

void test_explicit_double_float_lifetime_transitions() {
    // Exercise both < 1 MiB aligned ::operator new storage and >= 1 MiB mmap storage.
    struct Case {
        int B;
        int n_schur;
        bool expect_mmap;
    };
    const Case cases[] = {
        {6, 4, false},  // dim = 24 -> ~10 KiB (< 1 MiB)
        {21, 16, true}, // dim = 336 -> ~1.8 MiB (>= 1 MiB)
    };
    for (const auto& c : cases) {
        DenseScratchPool pool;
        pool.allocate(1, c.B, c.n_schur);
        CHECK(pool.slot_count() == 1);
#if defined(__unix__) || defined(__APPLE__)
        CHECK(pool.slots[0].uses_mmap() == c.expect_mmap);
#endif
        const int dim = c.B * c.n_schur;
        const std::size_t elems = split_size(dim, dim);
        CHECK(pool.slot_bytes(0) == elems * sizeof(double));

        // Round 1: acquire as double[], populate, narrow via unsigned char* memcpy,
        // transition explicitly to float[], verify values, and release.
        double* d1 = DenseScratchPool::acquire_hook(&pool, elems);
        CHECK(d1 != nullptr);
        CHECK((reinterpret_cast<std::uintptr_t>(d1) % alignof(double)) == 0);
        for (std::size_t i = 0; i < elems; ++i) {
            d1[i] = static_cast<double>((i % 97) + 1) * 0.25;
        }
        unsigned char* raw = static_cast<unsigned char*>(static_cast<void*>(d1));
        for (std::size_t i = 0; i < elems; ++i) {
            double src_val = 0.0;
            std::memcpy(&src_val, raw + i * sizeof(double), sizeof(double));
            const float narrowed = static_cast<float>(src_val);
            std::memcpy(raw + i * sizeof(float), &narrowed, sizeof(float));
        }
        float* f1 = DenseScratchPool::transition_to_float_hook(&pool, raw, elems);
        CHECK(f1 != nullptr);
        CHECK((reinterpret_cast<std::uintptr_t>(f1) % alignof(float)) == 0);
        CHECK(pool.lifetime[0] == DenseScratchPool::SlotLifetime::Float);
        for (std::size_t i = 0; i < elems; ++i) {
            const float expected = static_cast<float>(static_cast<double>((i % 97) + 1) * 0.25);
            CHECK(f1[i] == expected);
        }
        DenseScratchPool::release_hook(&pool, raw);
        CHECK(pool.in_use_count() == 0);

        // Round 2: re-acquire as double[]; pool must explicitly transition storage back
        // to double[] with zero-initialized bytes and preserve the exact slot memory bound.
        double* d2 = DenseScratchPool::acquire_hook(&pool, elems);
        CHECK(d2 != nullptr);
        CHECK(pool.lifetime[0] == DenseScratchPool::SlotLifetime::Double);
        CHECK(d2[0] == 0.0);
        CHECK(d2[elems - 1] == 0.0);
        d2[0] = 3.5;
        d2[elems - 1] = -7.25;
        CHECK(d2[0] == 3.5);
        CHECK(d2[elems - 1] == -7.25);
        DenseScratchPool::release_hook(&pool, d2);
        CHECK(pool.total_bytes() == elems * sizeof(double));
    }
}

} // namespace

int main() {
    test_slot_count_and_budget_invariants();
    test_tiered_pool_bytes_and_thread_scaling();
    test_uninit_buffer_mmap_threshold_and_lifecycle();
    test_smallest_fitting_slot_and_edge_allocations();
    test_concurrent_pool_contention_and_disjointness();
    test_explicit_double_float_lifetime_transitions();
    if (g_failures != 0) {
        std::cerr << g_failures << " dense scratch pool invariant check(s) failed.\n";
        return 1;
    }
    std::cout << "All dense scratch pool invariant tests passed.\n";
    return 0;
}
