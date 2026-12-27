#ifndef OPENLBM_ZONAL_DENSE_SCRATCH_POOL_HPP
#define OPENLBM_ZONAL_DENSE_SCRATCH_POOL_HPP

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#include "split_complex_dense.hpp"

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
#endif

namespace openlbm::detail {

// Limit for the transient build scratch memory of all build threads and the dense pool together.
inline constexpr std::size_t kMaxBuildScratchBytes = std::size_t{256} << 20;
inline constexpr int kMaxDensePoolSlots = 2;

// Large buffers (>= 1 MiB) are mapped directly via anonymous mmap on POSIX so releasing them
// returns physical pages to the OS immediately rather than pinning holes in the glibc brk heap
// once glibc raises its dynamic mmap_threshold.
inline constexpr std::size_t kMmapThresholdBytes = std::size_t{1} << 20;

// Uninitialized buffer for large tables and transient dense scratch written by
// build_wavenumber(). Avoids single-threaded zero-fill, enables OpenMP parallel first-touch,
// and maps large allocations directly via anonymous mmap on POSIX so releasing them returns
// pages to the OS immediately rather than pinning holes in the glibc brk heap.
template <typename T> struct UninitBuffer {
    static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
    using value_type = T;
    T* ptr = nullptr;
    std::size_t count = 0;

    UninitBuffer() = default;
    ~UninitBuffer() { reset(); }
    UninitBuffer(const UninitBuffer&) = delete;
    UninitBuffer& operator=(const UninitBuffer&) = delete;
    UninitBuffer(UninitBuffer&& other) noexcept : ptr(other.ptr), count(other.count) {
        other.ptr = nullptr;
        other.count = 0;
    }
    UninitBuffer& operator=(UninitBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr = other.ptr;
            count = other.count;
            other.ptr = nullptr;
            other.count = 0;
        }
        return *this;
    }

    void allocate(std::size_t n) {
        if (n == 0) {
            reset();
            return;
        }
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_alloc();
        }
        T* next = nullptr;
#if defined(__unix__) || defined(__APPLE__)
        const std::size_t bytes = n * sizeof(T);
        if (bytes >= kMmapThresholdBytes) {
            void* p =
                ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) {
                throw std::bad_alloc();
            }
            next = static_cast<T*>(p);
        } else
#endif
        {
            next = new T[n];
        }
        reset();
        ptr = next;
        count = n;
    }

    void reset() noexcept {
        if (ptr != nullptr) {
#if defined(__unix__) || defined(__APPLE__)
            const std::size_t bytes = count * sizeof(T);
            if (bytes >= kMmapThresholdBytes) {
                ::munmap(ptr, bytes);
            } else
#endif
            {
                delete[] ptr;
            }
            ptr = nullptr;
            count = 0;
        }
    }

    void swap(UninitBuffer& other) noexcept {
        std::swap(ptr, other.ptr);
        std::swap(count, other.count);
    }

    T* data() noexcept { return ptr; }
    const T* data() const noexcept { return ptr; }
    T& operator[](std::size_t i) noexcept { return ptr[i]; }
    const T& operator[](std::size_t i) const noexcept { return ptr[i]; }
    std::size_t size() const noexcept { return count; }
    std::size_t capacity() const noexcept { return count; }
    std::size_t bytes() const noexcept { return count * sizeof(T); }
    bool uses_mmap() const noexcept {
#if defined(__unix__) || defined(__APPLE__)
        return ptr != nullptr && bytes() >= kMmapThresholdBytes;
#else
        return false;
#endif
    }
};

inline int choose_dense_pool_slots(int nthreads, int B, int n_schur) noexcept {
    if (n_schur <= 0 || nthreads <= 0) return 0;
    const int max_slots = std::min({nthreads, kMaxDensePoolSlots, n_schur});
    if (max_slots <= 1) return max_slots;
    const int dim0 = B * n_schur;
    const int dim1 = B * (n_schur - 1);
    const std::size_t two_slot_bytes =
        (split_size(dim0, dim0) + split_size(dim1, dim1)) * sizeof(double);
    return (two_slot_bytes <= kMaxBuildScratchBytes) ? 2 : 1;
}

inline std::size_t dense_pool_bytes(int n_slots, int B, int n_schur) noexcept {
    if (n_slots <= 0 || n_schur <= 0) return 0;
    std::size_t total = 0;
    for (int s = 0; s < n_slots; ++s) {
        const int dim = B * (n_schur - s);
        total += split_size(dim, dim) * sizeof(double);
    }
    return total;
}

inline std::size_t zonal_worker_scratch_bytes(int K, int B, int T, int n_schur) noexcept {
    const std::size_t uK = static_cast<std::size_t>(K);
    const std::size_t uB = static_cast<std::size_t>(B);
    const std::size_t uT = static_cast<std::size_t>(T);
    const std::size_t uNs = static_cast<std::size_t>(n_schur);
    const std::size_t ld = static_cast<std::size_t>(split_ld(T));
    const std::size_t level_mat = 2 * ld * uT;
    const std::size_t blk = split_size(2 * B, 2 * B);
    const std::size_t dim_max = uB * uNs;
    const std::size_t worker_doubles =
        3 * uT * uT + 3 * level_mat + 3 * uK * level_mat +
        std::max(4 * ld, 4 * static_cast<std::size_t>(split_ld(2 * B))) + uK * uK + 2 * dim_max +
        6 * blk;
    return worker_doubles * sizeof(double) +
           static_cast<std::size_t>(std::max(T, 2 * B)) * sizeof(int);
}

inline int choose_zonal_build_threads(int team, int K, int B, int T, int n_schur) noexcept {
    if (team <= 1) return 1;
    const std::size_t worker_bytes = zonal_worker_scratch_bytes(K, B, T, n_schur);
    const int pool_slots = choose_dense_pool_slots(team, B, n_schur);
    const std::size_t pool_bytes = dense_pool_bytes(pool_slots, B, n_schur);
    const std::size_t remaining =
        (pool_bytes < kMaxBuildScratchBytes) ? (kMaxBuildScratchBytes - pool_bytes) : 0;
    const std::size_t max_workers =
        std::max<std::size_t>(1, remaining / std::max<std::size_t>(1, worker_bytes));
    return static_cast<int>(std::min<std::size_t>(max_workers, static_cast<std::size_t>(team)));
}

// Aligned raw-storage slot for DenseScratchPool. Backed by anonymous mmap (>= 1 MiB on POSIX)
// or aligned ::operator new (< 1 MiB / non-POSIX), both of which provide storage for implicit-
// lifetime arrays (double[] and float[]) in C++20 ([intro.object]/10, [new.delete.single]/10)
// without array-cookie overhead.
struct DenseScratchSlot {
    static_assert(alignof(double) >= alignof(float));
    static_assert(sizeof(double) == 2 * sizeof(float));
    static_assert(std::is_trivially_copyable_v<double> && std::is_trivially_copyable_v<float>);
    static_assert(std::is_trivially_destructible_v<double> &&
                  std::is_trivially_destructible_v<float>);

    void* raw_ptr = nullptr;
    std::size_t count = 0; // capacity in double elements

    DenseScratchSlot() = default;
    ~DenseScratchSlot() { reset(); }
    DenseScratchSlot(const DenseScratchSlot&) = delete;
    DenseScratchSlot& operator=(const DenseScratchSlot&) = delete;
    DenseScratchSlot(DenseScratchSlot&& other) noexcept
        : raw_ptr(other.raw_ptr), count(other.count) {
        other.raw_ptr = nullptr;
        other.count = 0;
    }
    DenseScratchSlot& operator=(DenseScratchSlot&& other) noexcept {
        if (this != &other) {
            reset();
            raw_ptr = other.raw_ptr;
            count = other.count;
            other.raw_ptr = nullptr;
            other.count = 0;
        }
        return *this;
    }

    void allocate(std::size_t n_doubles) {
        if (n_doubles == 0) {
            reset();
            return;
        }
        if (n_doubles > std::numeric_limits<std::size_t>::max() / sizeof(double)) {
            throw std::bad_alloc();
        }
        const std::size_t byte_len = n_doubles * sizeof(double);
        void* next = nullptr;
#if defined(__unix__) || defined(__APPLE__)
        if (byte_len >= kMmapThresholdBytes) {
            void* p = ::mmap(nullptr, byte_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS,
                             -1, 0);
            if (p == MAP_FAILED) {
                throw std::bad_alloc();
            }
            next = p;
        } else
#endif
        {
            next = ::operator new(byte_len, std::align_val_t{alignof(double)});
        }
        reset();
        raw_ptr = next;
        count = n_doubles;
    }

    void reset() noexcept {
        if (raw_ptr != nullptr) {
#if defined(__unix__) || defined(__APPLE__)
            const std::size_t byte_len = count * sizeof(double);
            if (byte_len >= kMmapThresholdBytes) {
                ::munmap(raw_ptr, byte_len);
            } else
#endif
            {
                ::operator delete(raw_ptr, std::align_val_t{alignof(double)});
            }
            raw_ptr = nullptr;
            count = 0;
        }
    }

    void* raw() noexcept { return raw_ptr; }
    const void* raw() const noexcept { return raw_ptr; }
    double* data() noexcept { return std::launder(reinterpret_cast<double*>(raw_ptr)); }
    const double* data() const noexcept {
        return std::launder(reinterpret_cast<const double*>(raw_ptr));
    }
    std::size_t size() const noexcept { return count; }
    std::size_t bytes() const noexcept { return count * sizeof(double); }
    bool uses_mmap() const noexcept {
#if defined(__unix__) || defined(__APPLE__)
        return raw_ptr != nullptr && bytes() >= kMmapThresholdBytes;
#else
        return false;
#endif
    }
};

struct DenseScratchPool {
    enum class SlotLifetime : std::uint8_t { Double = 0, Float = 1 };

    mutable std::mutex mutex;
    std::condition_variable cv;
    std::vector<DenseScratchSlot> slots;
    std::vector<std::uint8_t> in_use;
    std::vector<SlotLifetime> lifetime;

    void allocate(int n_slots, int B, int n_schur) {
        slots.clear();
        in_use.clear();
        lifetime.clear();
        if (n_slots <= 0 || n_schur <= 0) return;
        slots.resize(static_cast<std::size_t>(n_slots));
        in_use.assign(static_cast<std::size_t>(n_slots), 0);
        lifetime.assign(static_cast<std::size_t>(n_slots), SlotLifetime::Double);
        for (int s = 0; s < n_slots; ++s) {
            const int dim = B * (n_schur - s);
            slots[static_cast<std::size_t>(s)].allocate(split_size(dim, dim));
        }
    }

    double* acquire(std::size_t min_elements) noexcept {
        void* raw_buf = nullptr;
        bool needs_double_transition = false;
        {
            std::unique_lock<std::mutex> lock(mutex);
            std::size_t chosen = slots.size();
            cv.wait(lock, [&]() noexcept {
                // Prefer the smallest fitting slot (higher index) so m >= 2 leaves slot 0 for
                // m = 1.
                for (std::size_t s = slots.size(); s > 0; --s) {
                    const std::size_t idx = s - 1;
                    if (!in_use[idx] && slots[idx].size() >= min_elements) {
                        chosen = idx;
                        return true;
                    }
                }
                return false;
            });
            in_use[chosen] = 1;
            needs_double_transition = (lifetime[chosen] == SlotLifetime::Float);
            lifetime[chosen] = SlotLifetime::Double;
            raw_buf = slots[chosen].raw();
        }
        if (needs_double_transition && min_elements > 0) {
            // Explicitly transition the slot's raw storage back from float[] to a live
            // double[min_elements] array (C++20 P0593R6, [cstring.syn]/3). Initializing bytes
            // with memset ensures memmove never reads indeterminate bytes.
            const std::size_t byte_len = min_elements * sizeof(double);
            std::memset(raw_buf, 0, byte_len);
            return std::launder(
                reinterpret_cast<double*>(std::memmove(raw_buf, raw_buf, byte_len)));
        }
        return std::launder(reinterpret_cast<double*>(raw_buf));
    }

    // Explicitly transitions a held slot's raw storage into a live float[float_elements] array
    // after the caller has written all float object representations into [0, float_elements *
    // sizeof(float)). Uses C++20 P0593R6 implicit object creation via self-memmove + std::launder.
    float* transition_to_float(void* buf, std::size_t float_elements) noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (std::size_t s = 0; s < slots.size(); ++s) {
                if (slots[s].raw() == buf) {
                    lifetime[s] = SlotLifetime::Float;
                    break;
                }
            }
        }
        if (float_elements == 0 || buf == nullptr) {
            return nullptr;
        }
        const std::size_t byte_len = float_elements * sizeof(float);
        return std::launder(reinterpret_cast<float*>(std::memmove(buf, buf, byte_len)));
    }

    void release(void* buf) noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (std::size_t s = 0; s < slots.size(); ++s) {
                if (slots[s].raw() == buf) {
                    in_use[s] = 0;
                    break;
                }
            }
        }
        cv.notify_all();
    }

    std::size_t slot_count() const noexcept { return slots.size(); }

    std::size_t slot_elements(std::size_t s) const noexcept {
        return (s < slots.size()) ? slots[s].size() : 0;
    }

    std::size_t slot_bytes(std::size_t s) const noexcept {
        return (s < slots.size()) ? slots[s].bytes() : 0;
    }

    std::size_t total_bytes() const noexcept {
        std::size_t sum = 0;
        for (const auto& slot : slots) {
            sum += slot.bytes();
        }
        return sum;
    }

    std::size_t in_use_count() const noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        std::size_t active = 0;
        for (std::uint8_t flag : in_use) {
            active += (flag != 0) ? 1 : 0;
        }
        return active;
    }

    static double* acquire_hook(void* pool, std::size_t min_elements) noexcept {
        return static_cast<DenseScratchPool*>(pool)->acquire(min_elements);
    }

    static float* transition_to_float_hook(void* pool, void* buf,
                                           std::size_t float_elements) noexcept {
        return static_cast<DenseScratchPool*>(pool)->transition_to_float(buf, float_elements);
    }

    static void release_hook(void* pool, void* buf) noexcept {
        static_cast<DenseScratchPool*>(pool)->release(buf);
    }
};

} // namespace openlbm::detail

#endif // OPENLBM_ZONAL_DENSE_SCRATCH_POOL_HPP
