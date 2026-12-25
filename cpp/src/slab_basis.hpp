#ifndef OPENLBM_DETAIL_SLAB_BASIS_HPP
#define OPENLBM_DETAIL_SLAB_BASIS_HPP

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

namespace openlbm::detail {

constexpr std::size_t kCacheLineBytes = 64;
constexpr std::size_t kAlignDoubles = kCacheLineBytes / sizeof(double); // 8 doubles = 64 bytes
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
    constexpr int kMaxMult4 =
        std::numeric_limits<int>::max() - (std::numeric_limits<int>::max() % 4);
    if (value >= kMaxMult4) return kMaxMult4;
    return ((value + 3) / 4) * 4;
}

struct AlignedDeleter {
    void operator()(double* ptr) const noexcept {
        if (ptr) {
            ::operator delete[](ptr, std::align_val_t{kCacheLineBytes});
        }
    }
};

using AlignedPtr = std::unique_ptr<double[], AlignedDeleter>;

inline AlignedPtr alloc_aligned_doubles(std::size_t count) {
    const std::size_t padded = checked_align_up(count, kAlignDoubles);
    const std::size_t bytes = checked_mul_size(padded, sizeof(double));
    return AlignedPtr(
        static_cast<double*>(::operator new[](bytes, std::align_val_t{kCacheLineBytes})));
}

// Contiguous 64-byte cache-line aligned slab-allocated column-major Arnoldi basis.
// Bounds chunk size independently of user-requested restart (<= kMaxSlabCols and <= kMaxSlabBytes),
// falls back to smaller chunks on allocation failure, and never reallocates earlier slabs.
class SlabBasis {
public:
    SlabBasis(std::size_t n, int requested_slab_cols, int max_cols)
        : n_(n), stride_(checked_align_up(n, kAlignDoubles)), slab_cols_(1),
          max_cols_(std::max(1, max_cols)) {
        const std::size_t col_bytes = checked_mul_size(stride_, sizeof(double));
        const std::size_t max_cols_by_bytes = std::max<std::size_t>(1, kMaxSlabBytes / col_bytes);
        const int slab_cap = static_cast<int>(
            std::min<std::size_t>(static_cast<std::size_t>(kMaxSlabCols), max_cols_by_bytes));
        const int clamped = std::clamp(requested_slab_cols, 1, slab_cap);
        const int rounded =
            (clamped >= 4) ? std::min(slab_cap, checked_round_up_4(clamped)) : clamped;
        slab_cols_ = std::max(1, std::min(rounded, max_cols_));
    }

    double* ensure_col(int idx) {
        if (idx < 0) {
            throw std::invalid_argument("SlabBasis::ensure_col: negative column index");
        }
        const std::size_t target = static_cast<std::size_t>(idx);
        while (col_ptrs_.size() <= target) {
            const std::size_t allocated = col_ptrs_.size();
            const std::size_t max_cols_sz = static_cast<std::size_t>(max_cols_);
            const std::size_t remaining = (allocated < max_cols_sz) ? (max_cols_sz - allocated) : 1;
            int chunk = static_cast<int>(
                std::min<std::size_t>(static_cast<std::size_t>(slab_cols_), remaining));
            chunk = std::max(1, chunk);

            AlignedPtr slab;
            while (true) {
                try {
                    const std::size_t elems =
                        checked_mul_size(static_cast<std::size_t>(chunk), stride_);
                    AlignedPtr attempt = alloc_aligned_doubles(elems);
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

            double* base = slab.get();
            const std::size_t slab_padded =
                checked_align_up(static_cast<std::size_t>(chunk) * stride_, kAlignDoubles);
            const std::size_t slab_bytes = checked_mul_size(slab_padded, sizeof(double));
            slabs_.push_back(std::move(slab));
            allocated_slab_bytes_ += slab_bytes;
            for (int c = 0; c < chunk; ++c) {
                col_ptrs_.push_back(base + static_cast<std::size_t>(c) * stride_);
            }
            slab_cols_ = std::min(slab_cols_, chunk);
        }
        return col_ptrs_[target];
    }

    const double* col(int idx) const noexcept { return col_ptrs_[static_cast<std::size_t>(idx)]; }

    double* col(int idx) noexcept { return col_ptrs_[static_cast<std::size_t>(idx)]; }

    std::size_t stride() const noexcept { return stride_; }
    std::size_t n() const noexcept { return n_; }
    int max_cols() const noexcept { return max_cols_; }
    std::size_t allocated_cols() const noexcept { return col_ptrs_.size(); }

    void set_max_cols(int max_cols) noexcept {
        if (max_cols > max_cols_) {
            max_cols_ = max_cols;
        }
    }

    std::size_t memory_bytes() const noexcept {
        return allocated_slab_bytes_ + slabs_.capacity() * sizeof(AlignedPtr) +
               col_ptrs_.capacity() * sizeof(double*);
    }

private:
    std::size_t n_;
    std::size_t stride_;
    int slab_cols_;
    int max_cols_;
    std::size_t allocated_slab_bytes_ = 0;
    std::vector<AlignedPtr> slabs_;
    std::vector<double*> col_ptrs_;
};

} // namespace openlbm::detail

#endif // OPENLBM_DETAIL_SLAB_BASIS_HPP
