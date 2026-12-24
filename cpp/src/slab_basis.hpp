#ifndef OPENLBM_DETAIL_SLAB_BASIS_HPP
#define OPENLBM_DETAIL_SLAB_BASIS_HPP

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace openlbm::detail {

constexpr std::size_t kCacheLineBytes = 64;
constexpr std::size_t kAlignDoubles = kCacheLineBytes / sizeof(double);  // 8 doubles = 64 bytes
constexpr std::size_t kAlignFloats = kCacheLineBytes / sizeof(float);    // 16 floats = 64 bytes
constexpr int kMaxSlabCols = 64;
constexpr std::size_t kMaxSlabBytes = 64ULL << 20;

inline std::size_t checked_align_up(std::size_t value, std::size_t alignment) {
    if (value == 0) return alignment;
    if (value > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        throw std::bad_alloc();
    }
    return ((value + alignment - 1) / alignment) * alignment;
}

inline std::size_t checked_mul_size(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::bad_alloc();
    }
    return a * b;
}

inline int checked_round_up_4(int value) noexcept {
    if (value <= 4) return 4;
    constexpr int kMaxMult4 = std::numeric_limits<int>::max() - (std::numeric_limits<int>::max() % 4);
    if (value >= kMaxMult4) return kMaxMult4;
    return ((value + 3) / 4) * 4;
}

template <typename T>
struct AlignedDeleterT {
    void operator()(T* ptr) const noexcept {
        if (ptr) {
            ::operator delete[](ptr, std::align_val_t{kCacheLineBytes});
        }
    }
};

template <typename T>
using AlignedPtrT = std::unique_ptr<T[], AlignedDeleterT<T>>;

using AlignedDeleter = AlignedDeleterT<double>;
using AlignedPtr = AlignedPtrT<double>;

template <typename T>
inline AlignedPtrT<T> alloc_aligned(std::size_t count) {
    static_assert(kCacheLineBytes % sizeof(T) == 0, "kCacheLineBytes must be a multiple of sizeof(T)");
    constexpr std::size_t kAlignElems = kCacheLineBytes / sizeof(T);
    const std::size_t padded = checked_align_up(count, kAlignElems);
    const std::size_t bytes = checked_mul_size(padded, sizeof(T));
    return AlignedPtrT<T>(static_cast<T*>(::operator new[](bytes, std::align_val_t{kCacheLineBytes})));
}

inline AlignedPtr alloc_aligned_doubles(std::size_t count) {
    return alloc_aligned<double>(count);
}

// Contiguous 64-byte cache-line aligned slab-allocated column-major Arnoldi basis.
// Bounds chunk size independently of user-requested restart (<= kMaxSlabCols and <= kMaxSlabBytes),
// falls back to smaller chunks on allocation failure, and never reallocates earlier slabs.
template <typename T>
class SlabBasisT {
    static_assert(
        std::is_same_v<T, double> || std::is_same_v<T, float>,
        "SlabBasisT only supports float and double"
    );

public:
    using value_type = T;
    static constexpr std::size_t kAlignElems = kCacheLineBytes / sizeof(T);

    SlabBasisT(std::size_t n, int requested_slab_cols, int max_cols)
        : n_(n),
          stride_(checked_align_up(n, kAlignElems)),
          slab_cols_(1),
          max_cols_(std::max(1, max_cols)) {
        const std::size_t col_bytes = checked_mul_size(stride_, sizeof(T));
        const std::size_t max_cols_by_bytes = std::max<std::size_t>(1, kMaxSlabBytes / col_bytes);
        const int slab_cap = static_cast<int>(
            std::min<std::size_t>(static_cast<std::size_t>(kMaxSlabCols), max_cols_by_bytes)
        );
        const int clamped = std::clamp(requested_slab_cols, 1, slab_cap);
        const int rounded = (clamped >= 4) ? std::min(slab_cap, checked_round_up_4(clamped)) : clamped;
        slab_cols_ = std::max(1, std::min(rounded, max_cols_));
    }

    T* ensure_col(int idx) {
        if (idx < 0) {
            throw std::invalid_argument("SlabBasis::ensure_col: negative column index");
        }
        const std::size_t target = static_cast<std::size_t>(idx);
        while (col_ptrs_.size() <= target) {
            const std::size_t allocated = col_ptrs_.size();
            const std::size_t max_cols_sz = static_cast<std::size_t>(max_cols_);
            const std::size_t remaining = (allocated < max_cols_sz) ? (max_cols_sz - allocated) : 1;
            int chunk = static_cast<int>(
                std::min<std::size_t>(static_cast<std::size_t>(slab_cols_), remaining)
            );
            chunk = std::max(1, chunk);

            AlignedPtrT<T> slab;
            while (true) {
                try {
                    const std::size_t elems = checked_mul_size(static_cast<std::size_t>(chunk), stride_);
                    AlignedPtrT<T> attempt = alloc_aligned<T>(elems);
                    slabs_.reserve(slabs_.size() + 1);
                    col_ptrs_.reserve(allocated + static_cast<std::size_t>(chunk));
                    slab = std::move(attempt);
                    break;
                } catch (const std::bad_alloc&) {
                    if (chunk <= 1) {
                        throw;
                    }
                    if (chunk > 4) {
                        chunk = std::max(4, (chunk / 2) & ~3);
                    } else {
                        chunk = 1;
                    }
                }
            }

            T* base = slab.get();
            slabs_.push_back(std::move(slab));
            for (int c = 0; c < chunk; ++c) {
                col_ptrs_.push_back(base + static_cast<std::size_t>(c) * stride_);
            }
            slab_cols_ = std::min(slab_cols_, chunk);
        }
        return col_ptrs_[target];
    }

    const T* col(int idx) const noexcept {
        return col_ptrs_[static_cast<std::size_t>(idx)];
    }

    T* col(int idx) noexcept {
        return col_ptrs_[static_cast<std::size_t>(idx)];
    }

    std::size_t stride() const noexcept { return stride_; }
    std::size_t n() const noexcept { return n_; }
    std::size_t allocated_cols() const noexcept { return col_ptrs_.size(); }
    std::size_t allocated_bytes() const noexcept {
        return col_ptrs_.size() * stride_ * sizeof(T);
    }

private:
    std::size_t n_;
    std::size_t stride_;
    int slab_cols_;
    int max_cols_;
    std::vector<AlignedPtrT<T>> slabs_;
    std::vector<T*> col_ptrs_;
};

using SlabBasis = SlabBasisT<double>;

}  // namespace openlbm::detail

#endif  // OPENLBM_DETAIL_SLAB_BASIS_HPP
