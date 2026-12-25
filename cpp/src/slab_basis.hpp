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
constexpr std::size_t kBasisTileSize = 512;
constexpr std::size_t kMaxKrylovBytes = 640ULL << 20;
constexpr std::size_t kMaxGcroDrKrylovBytes = 128ULL << 20;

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
    const std::size_t z_doubles = (n / 2) + (n % 2);
    const std::size_t z_col_bytes =
        flexible ? saturating_mul(saturating_align_up(z_doubles, kAlignDoubles), sizeof(double))
                 : 0;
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

// Largest Krylov subspace dimension m in [1, min(max(1, n), INT_MAX)] whose total Krylov memory
// (without LGMRES augmentation) stays within max_bytes. Always returns at least 1.
inline int compute_gmres_mem_cap(std::size_t n, bool flexible,
                                 std::size_t max_bytes = kMaxKrylovBytes) noexcept {
    return compute_gmres_budget(n, /*restart=*/1, flexible, max_bytes).m_mem_cap;
}

// Default GCRO-DR harmonic Ritz recycle depth k for a given bounded cycle width m_init
// (Parks et al. 2006 / Carvalho et al. 2011).
inline int gcrodr_recycle_depth(int m_init, bool flexible = true) noexcept {
    if (!flexible || m_init < 3) return 0;
    if (m_init < 24) return std::min(20, m_init * 4);
    return std::min(35, (m_init * 7) / 8);
}

// Retained GCRO-DR recycle basis storage (bytes) for k_recycle preconditioned vectors U_k (double)
// plus the extra V[m] column for W_{m+1}. (Ut_k aliases the unused tail Z[m_total-k..m_total-1]
// on cycles >= 2 and requires zero extra basis allocation.)
inline std::size_t gcrodr_recycle_bytes(std::size_t n, std::size_t k_recycle,
                                        bool flexible = true) noexcept {
    if (!flexible || k_recycle == 0) return 0;
    const std::size_t u_col_bytes =
        saturating_mul(saturating_align_up(n, kAlignDoubles), sizeof(double));
    return saturating_mul(u_col_bytes, saturating_add(k_recycle, 1));
}

// Complete simultaneous upper bound on opt-in FGCRO-DR Krylov, dense, recycling, and worker
// scratch allocations (bytes) for state size n, bounded subspace dimension m, up to k_recycle
// recycled harmonic Ritz vectors, and nthreads OpenMP workers:
// - V basis: m (+ 1 when flexible && k_recycle > 0) cache-line-aligned double columns
// - Z basis (when flexible): m cache-line-aligned float columns in FloatBasis
// - U basis (when flexible && k_recycle > 0): k_recycle cache-line-aligned double columns
// - BasisOrthogonalizer (preallocated once to checked maximum): tile_sq0_, tile_sq_, coef_,
//   gram_, and partial_ (upper-bounded across step(), init_recycled(), and deflate(), with zero
//   mid-solve vector growth or concurrent old/new reallocation buffers)
// - Cross-dot scratch (preallocated once when flexible && k_recycle > 0):
//   partial ((m+2)*k*nblk) + output ((m+2)*k)
// - Dense Hessenberg & coupling (reserved upfront): H, H_raw, B_cols, plus 1D cycle vectors
// - Simultaneous harmonic Ritz dense matrices & QR/Schur workspace:
//   G_m, M_m, R, B, K, Q_S, Y, R_new, house_vs, Q_new, S_new, S_eff
// - Caller-preallocated OpenMP worker tile scratch (allocated once to checked maximum):
//   max(1, nthreads) * k * kBasisTileSize doubles
inline std::size_t gcrodr_krylov_bytes(std::size_t n, std::size_t m, bool flexible,
                                       std::size_t k_recycle = 0,
                                       std::size_t nthreads = 1) noexcept {
    const std::size_t eff_k = flexible ? k_recycle : 0;
    const std::size_t eff_threads = std::max<std::size_t>(1, nthreads);
    const std::size_t rec_basis_bytes = gcrodr_recycle_bytes(n, eff_k, flexible);
    if (m == 0) return rec_basis_bytes;

    const std::size_t v_col_bytes =
        saturating_mul(saturating_align_up(n, kAlignDoubles), sizeof(double));
    const std::size_t z_doubles = (n / 2) + (n % 2);
    const std::size_t z_col_bytes =
        flexible ? saturating_mul(saturating_align_up(z_doubles, kAlignDoubles), sizeof(double))
                 : 0;
    const std::size_t vz_bytes = saturating_mul(saturating_add(v_col_bytes, z_col_bytes), m);

    const std::size_t nblk = (n == 0) ? 0 : (1 + (n - 1) / kBasisTileSize);
    const std::size_t ortho_step_cols =
        saturating_mul(2, std::max<std::size_t>(64, saturating_mul(2, m)));
    const std::size_t ortho_rec_cols =
        (eff_k >= 2) ? ((eff_k % 2 == 0) ? saturating_mul(eff_k / 2, eff_k - 1)
                                         : saturating_mul(eff_k, (eff_k - 1) / 2))
                     : 0;
    const std::size_t ortho_partial_doubles =
        saturating_mul(std::max(ortho_step_cols, ortho_rec_cols), nblk);
    const std::size_t ortho_tile_sq_doubles = saturating_mul(2, nblk);
    const std::size_t gram_doubles =
        (m % 2 == 0) ? saturating_mul(m / 2, m - 1) : saturating_mul(m, (m - 1) / 2);
    const std::size_t ortho_bytes =
        saturating_mul(saturating_add(saturating_add(ortho_partial_doubles, ortho_tile_sq_doubles),
                                      saturating_add(gram_doubles, m)),
                       sizeof(double));

    const std::size_t h_doubles = (m % 2 == 0) ? saturating_mul(m / 2, saturating_add(m, 3))
                                               : saturating_mul(m, saturating_add(m / 2, 2));
    // H + (when recycling) H_raw + B_cols (<= m*k) + 1D vectors (<= 6*m + 3*k + 2)
    std::size_t dense_doubles = saturating_add(h_doubles, saturating_add(saturating_mul(6, m), 2));
    std::size_t cross_bytes = 0;
    std::size_t worker_bytes = 0;

    if (eff_k > 0) {
        const std::size_t mp1 = saturating_add(m, 1);
        const std::size_t mp2 = saturating_add(m, 2);
        const std::size_t mk = saturating_mul(m, eff_k);
        const std::size_t mp1_m = saturating_mul(mp1, m);
        const std::size_t mp1_k = saturating_mul(mp1, eff_k);
        const std::size_t m2 = saturating_mul(m, m);
        const std::size_t k2 = saturating_mul(eff_k, eff_k);

        // H_raw + B_cols + 1D recycling vectors
        dense_doubles = saturating_add(dense_doubles, h_doubles);
        dense_doubles = saturating_add(dense_doubles, mk);
        dense_doubles = saturating_add(dense_doubles, saturating_mul(3, eff_k));

        // Simultaneous harmonic Ritz dense matrices & QR/Schur workspace:
        // G_m, M_m, R, B (4*mp1*m) + K, Q_S (2*m^2) + Y, house_vs, Q_new (3*mp1*k)
        // + S_new, S_eff, extra guard (3*m*k) + R_new (k^2) + vectors (2*mp1 + k)
        std::size_t hr_doubles = saturating_mul(4, mp1_m);
        hr_doubles = saturating_add(hr_doubles, saturating_mul(2, m2));
        hr_doubles = saturating_add(hr_doubles, saturating_mul(3, mp1_k));
        hr_doubles = saturating_add(hr_doubles, saturating_mul(3, mk));
        hr_doubles = saturating_add(hr_doubles, k2);
        hr_doubles = saturating_add(hr_doubles, saturating_add(saturating_mul(2, mp1), eff_k));
        dense_doubles = saturating_add(dense_doubles, hr_doubles);

        // Cross-dot partial buffer ((m + 2) * k * nblk) + output cross_dots/ut_norms ((m + 2) * k)
        const std::size_t cross_per_blk = saturating_mul(mp2, eff_k);
        const std::size_t cross_doubles =
            saturating_add(saturating_mul(cross_per_blk, nblk), cross_per_blk);
        cross_bytes = saturating_mul(cross_doubles, sizeof(double));

        // Caller-preallocated OpenMP worker tile scratch: nthreads * k * kBasisTileSize doubles
        const std::size_t worker_doubles =
            saturating_mul(eff_threads, saturating_mul(eff_k, kBasisTileSize));
        worker_bytes = saturating_mul(worker_doubles, sizeof(double));
    }

    const std::size_t dense_bytes = saturating_mul(dense_doubles, sizeof(double));
    const std::size_t basis_and_ortho =
        saturating_add(saturating_add(vz_bytes, rec_basis_bytes), ortho_bytes);
    const std::size_t scratch_and_dense =
        saturating_add(dense_bytes, saturating_add(cross_bytes, worker_bytes));
    return saturating_add(basis_and_ortho, scratch_and_dense);
}

struct GcroDrBudget {
    int m_mem_cap = 0;
    int k_recycle = 0;
    bool fits_budget = false;
};

// Jointly choose the largest GCRO-DR subspace cap m_mem_cap in [1, min(max(1, n), INT_MAX)] and
// matching recycle depth k_recycle <= gcrodr_recycle_depth(min(max(1, restart), m_mem_cap)) whose
// complete simultaneous Krylov, dense, recycling, and nthreads-scaled worker scratch allocations
// stay within max_bytes (default kMaxGcroDrKrylovBytes = 128 MiB). If even the minimum-width
// (m = 1, k = 0) allocation exceeds max_bytes, returns {m_mem_cap = 0, k_recycle = 0,
// fits_budget = false} so callers fail closed without exceeding the 128 MiB bound.
inline GcroDrBudget compute_gcrodr_budget(std::size_t n, int restart, bool flexible,
                                          std::size_t nthreads = 1,
                                          std::size_t max_bytes = kMaxGcroDrKrylovBytes) noexcept {
    const std::size_t int_max = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const std::size_t hi_limit = std::min<std::size_t>(std::max<std::size_t>(1, n), int_max);
    const int eff_restart = std::max(1, restart);
    auto total_bytes = [n, eff_restart, flexible, nthreads](std::size_t m) noexcept -> std::size_t {
        const int m_init = std::min(eff_restart, static_cast<int>(m));
        const int k_rec =
            std::min(gcrodr_recycle_depth(m_init, flexible), std::max(0, static_cast<int>(m) - 1));
        return gcrodr_krylov_bytes(n, m, flexible, static_cast<std::size_t>(k_rec), nthreads);
    };

    if (total_bytes(1) > max_bytes) {
        return GcroDrBudget{0, 0, false};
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
    const int k_rec = std::min(gcrodr_recycle_depth(m_init, flexible), std::max(0, m_mem_cap - 1));
    return GcroDrBudget{m_mem_cap, k_rec, true};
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

inline std::size_t checked_add_size(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        throw std::bad_alloc();
    }
    return a + b;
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
            slabs_.push_back(std::move(slab));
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

private:
    std::size_t n_;
    std::size_t stride_;
    int slab_cols_;
    int max_cols_;
    std::vector<AlignedPtr> slabs_;
    std::vector<double*> col_ptrs_;
};

} // namespace openlbm::detail

#endif // OPENLBM_DETAIL_SLAB_BASIS_HPP
