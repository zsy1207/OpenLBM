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
constexpr std::size_t kAlignFloats = kCacheLineBytes / sizeof(float);   // 16 floats = 64 bytes
constexpr int kMaxSlabCols = 64;
constexpr std::size_t kMaxSlabBytes = 64ULL << 20;
constexpr std::size_t kBasisTileSize = 512;
constexpr std::size_t kMaxKrylovBytes = 640ULL << 20;
constexpr std::size_t kMaxLowMemKrylovBytes = 256ULL << 20;
constexpr int kArnoldiBlockSize = 4;

inline std::size_t saturating_mul(std::size_t a, std::size_t b) noexcept {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        return std::numeric_limits<std::size_t>::max();
    }
    return a * b;
}

inline std::size_t saturating_add(std::size_t a, std::size_t b) noexcept {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        return std::numeric_limits<std::size_t>::max();
    }
    return a + b;
}

inline std::size_t saturating_align_up(std::size_t value, std::size_t alignment) noexcept {
    if (value == 0) return alignment;
    if (value > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
        return std::numeric_limits<std::size_t>::max();
    }
    return ((value + alignment - 1) / alignment) * alignment;
}

// Default LGMRES augmentation depth for a given initial cycle width m_init
// (Baker, Jessup & Manteuffel 2005).
inline int lgmres_aug_depth(int m_init) noexcept {
    return (m_init >= 10) ? std::min(8, m_init / 5) : 0;
}

// Retained LGMRES augmentation storage (bytes) for k_aug (Z_aug, W_aug) double vector pairs.
inline std::size_t gmres_aug_bytes(std::size_t n, std::size_t k_aug) noexcept {
    if (k_aug == 0) return 0;
    const std::size_t pair_bytes = saturating_mul(2, saturating_mul(n, sizeof(double)));
    return saturating_mul(pair_bytes, k_aug);
}

// Upper bound on total GMRES Krylov allocations (bytes) for state size n, subspace dimension m,
// and up to k_aug retained LGMRES augmentation pairs:
// - V basis: m cache-line-aligned double columns
// - Z basis (when flexible): m cache-line-aligned float columns stored in FloatBasis
// - LGMRES augmentation: k_aug retained (Z_aug, W_aug) double vector pairs
// - Upper-Hessenberg H: sum_{j=0}^{m-1} (j + 2) = m * (m + 3) / 2 doubles
// - BasisOrthogonalizer::gram_: sum_{j=0}^{m-1} j = m * (m - 1) / 2 doubles
// - BasisOrthogonalizer::partial_: 2 * max(64, 2 * m) * nblk doubles
inline std::size_t gmres_krylov_bytes(std::size_t n, std::size_t m, bool flexible,
                                      std::size_t k_aug = 0) noexcept {
    const std::size_t aug_bytes = gmres_aug_bytes(n, k_aug);
    if (m == 0) return aug_bytes;

    const std::size_t v_col_bytes =
        saturating_mul(saturating_align_up(n, kAlignDoubles), sizeof(double));
    const std::size_t z_col_bytes =
        flexible ? saturating_mul(saturating_align_up(n, kAlignFloats), sizeof(float)) : 0;
    const std::size_t vz_bytes = saturating_mul(saturating_add(v_col_bytes, z_col_bytes), m);

    const std::size_t nblk = (n == 0) ? 0 : (1 + (n - 1) / kBasisTileSize);
    const std::size_t partial_cols = std::max<std::size_t>(64, saturating_mul(2, m));
    const std::size_t partial_doubles = saturating_mul(saturating_mul(2, partial_cols), nblk);
    const std::size_t partial_bytes = saturating_mul(partial_doubles, sizeof(double));

    const std::size_t h_doubles = (m % 2 == 0) ? saturating_mul(m / 2, saturating_add(m, 3))
                                               : saturating_mul(m, saturating_add(m / 2, 2));
    const std::size_t h_bytes = saturating_mul(h_doubles, sizeof(double));

    const std::size_t gram_doubles =
        (m % 2 == 0) ? saturating_mul(m / 2, m - 1) : saturating_mul(m, (m - 1) / 2);
    const std::size_t gram_bytes = saturating_mul(gram_doubles, sizeof(double));

    return saturating_add(saturating_add(saturating_add(vz_bytes, aug_bytes), partial_bytes),
                          saturating_add(h_bytes, gram_bytes));
}

// Upper bound on total low-memory GMRES Krylov allocations (bytes) for state size n,
// subspace dimension m, and up to k_aug retained LGMRES augmentation pairs:
// - Resting-state (!flexible): delegates to gmres_krylov_bytes(n, m, false, k_aug)
//   (single-column FP64 V_d fast path without Z or blocked FP64 scratch).
// - Flexible:
//   - V_f basis: m cache-line-aligned float columns (FloatSlabBasis)
//   - Z basis: m cache-line-aligned float columns (FloatBasis / FloatSlabBasis)
//   - LGMRES augmentation: k_aug retained (Z_aug, W_aug) double vector pairs
//   - Blocked FP64 scratch: (2 * kArnoldiBlockSize - 1) cache-line-aligned double vectors
//     (w_blk_buf[1..s-1] + q_blk_buf[0..s-1])
//   - Upper-Hessenberg H: m * (m + 3) / 2 doubles
//   - FloatBasisOrthogonalizer::partial_: max(256, 2 * kArnoldiBlockSize * m) * nblk doubles
//   - FloatBasisOrthogonalizer::corr_ + block_C: 2 * kArnoldiBlockSize * m doubles
//   - FloatBasisOrthogonalizer::tile_sq0_, tile_sq1_, tile_dot_:
//     (2 * kArnoldiBlockSize + 1) * nblk doubles
inline std::size_t gmres_lowmem_krylov_bytes(std::size_t n, std::size_t m, bool flexible,
                                             std::size_t k_aug = 0) noexcept {
    if (!flexible) {
        return gmres_krylov_bytes(n, m, false, k_aug);
    }
    const std::size_t aug_bytes = gmres_aug_bytes(n, k_aug);
    constexpr std::size_t kBlockS = static_cast<std::size_t>(kArnoldiBlockSize);
    const std::size_t aligned_double_vec_bytes =
        saturating_mul(saturating_align_up(n, kAlignDoubles), sizeof(double));
    const std::size_t blk_scratch_bytes = saturating_mul(2 * kBlockS - 1, aligned_double_vec_bytes);
    const std::size_t nblk = (n == 0) ? 0 : (1 + (n - 1) / kBasisTileSize);
    const std::size_t tile_bytes =
        saturating_mul(saturating_mul(2 * kBlockS + 1, nblk), sizeof(double));
    const std::size_t fixed_retained =
        saturating_add(saturating_add(aug_bytes, blk_scratch_bytes), tile_bytes);
    if (m == 0) return fixed_retained;

    const std::size_t vf_col_bytes =
        saturating_mul(saturating_align_up(n, kAlignFloats), sizeof(float));
    const std::size_t z_col_bytes = vf_col_bytes;
    const std::size_t vz_bytes = saturating_mul(saturating_add(vf_col_bytes, z_col_bytes), m);

    const std::size_t partial_cols = std::max<std::size_t>(256, saturating_mul(2 * kBlockS, m));
    const std::size_t partial_bytes =
        saturating_mul(saturating_mul(partial_cols, nblk), sizeof(double));

    const std::size_t block_coeff_bytes =
        saturating_mul(saturating_mul(2 * kBlockS, m), sizeof(double));

    const std::size_t h_doubles = (m % 2 == 0) ? saturating_mul(m / 2, saturating_add(m, 3))
                                               : saturating_mul(m, saturating_add(m / 2, 2));
    const std::size_t h_bytes = saturating_mul(h_doubles, sizeof(double));

    return saturating_add(saturating_add(saturating_add(vz_bytes, fixed_retained), partial_bytes),
                          saturating_add(h_bytes, block_coeff_bytes));
}

struct GmresBudget {
    int m_mem_cap = 1;
    int k_aug = 0;
};

// Jointly choose the largest Krylov subspace cap m_mem_cap in [1, min(max(1, n), INT_MAX)] and
// matching LGMRES augmentation depth k_aug = lgmres_aug_depth(min(max(1, restart), m_mem_cap))
// whose combined retained Krylov memory stays within max_bytes. Always returns m_mem_cap >= 1
// (with k_aug = 0 if even a single Krylov column exceeds max_bytes) so very large grids still
// make progress.
inline GmresBudget compute_gmres_budget(std::size_t n, int restart, bool flexible,
                                        std::size_t max_bytes = kMaxKrylovBytes) noexcept {
    const std::size_t int_max = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const std::size_t hi_limit = std::min<std::size_t>(std::max<std::size_t>(1, n), int_max);
    const int eff_restart = std::max(1, restart);
    auto total_bytes = [n, eff_restart, flexible](std::size_t m) noexcept -> std::size_t {
        const int m_init = std::min(eff_restart, static_cast<int>(m));
        const int k_aug = lgmres_aug_depth(m_init);
        return gmres_krylov_bytes(n, m, flexible, static_cast<std::size_t>(k_aug));
    };

    if (total_bytes(1) > max_bytes) {
        return GmresBudget{1, 0};
    }
    std::size_t lo = 1;
    std::size_t hi = hi_limit;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo + 1) / 2;
        if (total_bytes(mid) <= max_bytes) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const int m_mem_cap = static_cast<int>(lo);
    const int m_init = std::min(eff_restart, m_mem_cap);
    return GmresBudget{m_mem_cap, lgmres_aug_depth(m_init)};
}

// Joint budget helper for opt-in low-memory GMRES (float32 V + float32 Z + blocked FP64 scratch
// + orthogonalizer workspace + H + LGMRES augmentation pairs) under kMaxLowMemKrylovBytes.
inline GmresBudget
compute_gmres_lowmem_budget(std::size_t n, int restart, bool flexible,
                            std::size_t max_bytes = kMaxLowMemKrylovBytes) noexcept {
    const std::size_t int_max = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const std::size_t hi_limit = std::min<std::size_t>(std::max<std::size_t>(1, n), int_max);
    const int eff_restart = std::max(1, restart);
    auto total_bytes = [n, eff_restart, flexible](std::size_t m) noexcept -> std::size_t {
        const int m_init = std::min(eff_restart, static_cast<int>(m));
        const int k_aug = lgmres_aug_depth(m_init);
        return gmres_lowmem_krylov_bytes(n, m, flexible, static_cast<std::size_t>(k_aug));
    };

    if (total_bytes(1) > max_bytes) {
        return GmresBudget{1, 0};
    }
    std::size_t lo = 1;
    std::size_t hi = hi_limit;
    while (lo < hi) {
        const std::size_t mid = lo + (hi - lo + 1) / 2;
        if (total_bytes(mid) <= max_bytes) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const int m_mem_cap = static_cast<int>(lo);
    const int m_init = std::min(eff_restart, m_mem_cap);
    return GmresBudget{m_mem_cap, lgmres_aug_depth(m_init)};
}

// Largest Krylov subspace dimension m in [1, min(max(1, n), INT_MAX)] whose total Krylov memory
// (without LGMRES augmentation) stays within max_bytes. Always returns at least 1.
inline int compute_gmres_mem_cap(std::size_t n, bool flexible,
                                 std::size_t max_bytes = kMaxKrylovBytes) noexcept {
    return compute_gmres_budget(n, /*restart=*/1, flexible, max_bytes).m_mem_cap;
}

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

template <typename T> struct AlignedDeleterT {
    void operator()(T* ptr) const noexcept {
        if (ptr) {
            ::operator delete[](ptr, std::align_val_t{kCacheLineBytes});
        }
    }
};

template <typename T> using AlignedPtrT = std::unique_ptr<T[], AlignedDeleterT<T>>;

using AlignedDeleter = AlignedDeleterT<double>;
using AlignedPtr = AlignedPtrT<double>;

template <typename T> inline AlignedPtrT<T> alloc_aligned(std::size_t count) {
    constexpr std::size_t kAlignElems = kCacheLineBytes / sizeof(T);
    static_assert(kAlignElems >= 1 && kCacheLineBytes % sizeof(T) == 0,
                  "Element type must evenly divide cache line size");
    const std::size_t padded = checked_align_up(count, kAlignElems);
    const std::size_t bytes = checked_mul_size(padded, sizeof(T));
    return AlignedPtrT<T>(
        static_cast<T*>(::operator new[](bytes, std::align_val_t{kCacheLineBytes})));
}

inline AlignedPtr alloc_aligned_doubles(std::size_t count) {
    return alloc_aligned<double>(count);
}

// Contiguous 64-byte cache-line aligned slab-allocated column-major Arnoldi basis.
// Bounds chunk size independently of user-requested restart (<= kMaxSlabCols and <= kMaxSlabBytes),
// falls back to smaller chunks on allocation failure, and never reallocates earlier slabs.
template <typename T> class SlabBasisT {
public:
    static constexpr std::size_t kAlignElems = kCacheLineBytes / sizeof(T);

    SlabBasisT(std::size_t n, int requested_slab_cols, int max_cols)
        : n_(n), stride_(checked_align_up(n, kAlignElems)), slab_cols_(1),
          max_cols_(std::max(1, max_cols)) {
        const std::size_t col_bytes = checked_mul_size(stride_, sizeof(T));
        const std::size_t max_cols_by_bytes = std::max<std::size_t>(1, kMaxSlabBytes / col_bytes);
        const int slab_cap = static_cast<int>(
            std::min<std::size_t>(static_cast<std::size_t>(kMaxSlabCols), max_cols_by_bytes));
        const int clamped = std::clamp(requested_slab_cols, 1, slab_cap);
        const int rounded =
            (clamped >= 4) ? std::min(slab_cap, checked_round_up_4(clamped)) : clamped;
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
                std::min<std::size_t>(static_cast<std::size_t>(slab_cols_), remaining));
            chunk = std::max(1, chunk);

            AlignedPtrT<T> slab;
            while (true) {
                try {
                    const std::size_t elems =
                        checked_mul_size(static_cast<std::size_t>(chunk), stride_);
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

    const T* col(int idx) const noexcept { return col_ptrs_[static_cast<std::size_t>(idx)]; }

    T* col(int idx) noexcept { return col_ptrs_[static_cast<std::size_t>(idx)]; }

    std::size_t stride() const noexcept { return stride_; }
    std::size_t n() const noexcept { return n_; }

private:
    std::size_t n_;
    std::size_t stride_;
    int slab_cols_;
    int max_cols_;
    std::vector<AlignedPtrT<T>> slabs_;
    std::vector<T*> col_ptrs_;
};

using SlabBasis = SlabBasisT<double>;
using FloatSlabBasis = SlabBasisT<float>;

} // namespace openlbm::detail

#endif // OPENLBM_DETAIL_SLAB_BASIS_HPP
