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
// GCRO-DR's restart kernel processes each 512-row basis tile in cache-resident 64-row sub-tiles.
constexpr std::size_t kRecycleSubTileSize = 64;
static_assert(kBasisTileSize % kRecycleSubTileSize == 0 && kRecycleSubTileSize % kAlignFloats == 0);
constexpr std::size_t kMaxKrylovBytes = 640ULL << 20;
constexpr std::size_t kMaxLowMemKrylovBytes = 256ULL << 20;
constexpr int kArnoldiBlockSize = 4;
constexpr std::size_t kArnoldiBlockMinN = 16384;
constexpr std::size_t kMaxGcroDrKrylovBytes = 128ULL << 20;
constexpr int kMaxGcroDrRecycleCols = 36;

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
// - Z basis (when flexible): m cache-line-aligned float columns stored in FloatSlabBasis
// - LGMRES augmentation: k_aug retained (Z_aug, W_aug) double vector pairs
// - Blocked FP64 scratch (when flexible && n >= kArnoldiBlockMinN):
//   (2 * kArnoldiBlockSize - 1) cache-line-aligned double vectors
//   (w_blk_buf[1..s-1] + q_blk_buf[0..s-1], conservatively counting the
//   q[0] borrowed from the FP64 basis to preserve the existing restart budget)
// - Upper-Hessenberg H: sum_{j=0}^{m-1} (j + 2) = m * (m + 3) / 2 doubles
// - BasisOrthogonalizer::gram_: sum_{j=0}^{m-1} j = m * (m - 1) / 2 doubles
// - BasisOrthogonalizer::partial_:
//   - unblocked: 2 * max(64, 2 * m) * nblk doubles
//   - blocked (flexible && n >= kArnoldiBlockMinN):
//     max(256, 2 * kArnoldiBlockSize * m) * nblk doubles +
//     corr_/block_C (2 * kArnoldiBlockSize * m doubles) +
//     (2 * kArnoldiBlockSize + 1) * nblk doubles for tile reductions.
//     Input norms, output norms and local products now reuse tile_sums_. Both
//     GMRES budgets retain the original upper bound for restart reproducibility.
inline std::size_t gmres_krylov_bytes(std::size_t n, std::size_t m, bool flexible,
                                      std::size_t k_aug = 0) noexcept {
    const std::size_t aug_bytes = gmres_aug_bytes(n, k_aug);
    const bool use_blocked = flexible && (n >= kArnoldiBlockMinN);
    const std::size_t v_col_bytes =
        saturating_mul(saturating_align_up(n, kAlignDoubles), sizeof(double));
    const std::size_t nblk = (n == 0) ? 0 : (1 + (n - 1) / kBasisTileSize);

    std::size_t fixed_retained = aug_bytes;
    if (use_blocked) {
        constexpr std::size_t kBlockS = static_cast<std::size_t>(kArnoldiBlockSize);
        const std::size_t blk_scratch_bytes = saturating_mul(2 * kBlockS - 1, v_col_bytes);
        const std::size_t tile_bytes =
            saturating_mul(saturating_mul(2 * kBlockS + 1, nblk), sizeof(double));
        fixed_retained = saturating_add(saturating_add(aug_bytes, blk_scratch_bytes), tile_bytes);
    }
    if (m == 0) return fixed_retained;

    const std::size_t z_col_bytes =
        flexible ? saturating_mul(saturating_align_up(n, kAlignFloats), sizeof(float)) : 0;
    const std::size_t vz_bytes = saturating_mul(saturating_add(v_col_bytes, z_col_bytes), m);

    std::size_t partial_bytes = 0;
    std::size_t block_coeff_bytes = 0;
    if (use_blocked) {
        constexpr std::size_t kBlockS = static_cast<std::size_t>(kArnoldiBlockSize);
        const std::size_t partial_cols = std::max<std::size_t>(256, saturating_mul(2 * kBlockS, m));
        partial_bytes = saturating_mul(saturating_mul(partial_cols, nblk), sizeof(double));
        block_coeff_bytes = saturating_mul(saturating_mul(2 * kBlockS, m), sizeof(double));
    } else {
        const std::size_t partial_cols = std::max<std::size_t>(64, saturating_mul(2, m));
        const std::size_t partial_doubles = saturating_mul(saturating_mul(2, partial_cols), nblk);
        partial_bytes = saturating_mul(partial_doubles, sizeof(double));
    }

    const std::size_t h_doubles = (m % 2 == 0) ? saturating_mul(m / 2, saturating_add(m, 3))
                                               : saturating_mul(m, saturating_add(m / 2, 2));
    const std::size_t h_bytes = saturating_mul(h_doubles, sizeof(double));

    const std::size_t gram_doubles =
        (m % 2 == 0) ? saturating_mul(m / 2, m - 1) : saturating_mul(m, (m - 1) / 2);
    const std::size_t gram_bytes = saturating_mul(gram_doubles, sizeof(double));

    return saturating_add(saturating_add(saturating_add(vz_bytes, fixed_retained), partial_bytes),
                          saturating_add(h_bytes, saturating_add(gram_bytes, block_coeff_bytes)));
}

// Upper bound on total low-memory GMRES Krylov allocations (bytes) for state size n,
// subspace dimension m, and up to k_aug retained LGMRES augmentation pairs:
// - Resting-state (!flexible): delegates to gmres_krylov_bytes(n, m, false, k_aug)
//   (single-column FP64 V_d fast path without Z or blocked FP64 scratch).
// - Flexible:
//   - V_f basis: m cache-line-aligned float columns (FloatSlabBasis)
//   - Z basis: m cache-line-aligned float columns (FloatSlabBasis)
//   - LGMRES augmentation: k_aug retained (Z_aug, W_aug) double vector pairs
//   - Blocked FP64 scratch: (2 * kArnoldiBlockSize - 1) cache-line-aligned double vectors
//     (w_blk_buf[1..s-1] + q_blk_buf[0..s-1])
//   - Upper-Hessenberg H: m * (m + 3) / 2 doubles
//   - BasisOrthogonalizer::partial_: max(256, 2 * kArnoldiBlockSize * m) * nblk doubles
//   - BasisOrthogonalizer::corr_ + block_C: 2 * kArnoldiBlockSize * m doubles
//   - Upper bound for tile reductions: (2 * kArnoldiBlockSize + 1) * nblk doubles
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

// Recycled harmonic-Ritz subspace depth k for flexible GCRO-DR(m, k).
// Returns 0 for non-flexible (resting-state) solves or very small subspace widths.
inline int gcrodr_recycle_depth(int m_max, bool flexible) noexcept {
    if (!flexible || m_max < 6) {
        return 0;
    }
    const int half = std::max(2, m_max / 2);
    return std::min(kMaxGcroDrRecycleCols, std::min(half, m_max - 4));
}

// Maximum recycled harmonic-Ritz subspace depth k_max_allowed, including the +1 column
// needed when a 2x2 complex-conjugate Schur block straddles k_target.
inline int gcrodr_max_recycle_depth(int m_max, bool flexible) noexcept {
    const int k_target = gcrodr_recycle_depth(m_max, flexible);
    return (k_target > 0) ? std::min(k_target + 1, m_max - 2) : 0;
}

// Return true when the 64-row packed-panel worker layout (3 output panels + 1 aligned
// pack panel of kRecycleSubTileSize rows per thread) fits within the frozen 512-row
// restart-planning worker budget (3 * kBasisTileSize * k_max doubles per thread).
// Since kRecycleSubTileSize = 64 is a multiple of kAlignDoubles = 8,
//   3 * 64 * k_max + 64 * (m + 1) <= 3 * 512 * k_max
// iff m + 1 <= 3 * (512 / 64 - 1) * k_max = 21 * k_max.
// When false (extreme small-n / huge-m cases), GCRO-DR falls back to the compact unpacked
// 64-row sub-tile path with zero pack_scratch allocation.
inline bool gcrodr_use_packed_recycle_panels(std::size_t m, std::size_t k_max) noexcept {
    if (k_max == 0 || m == std::numeric_limits<std::size_t>::max()) {
        return false;
    }
    constexpr std::size_t kHeadroomFactor = 3 * (kBasisTileSize / kRecycleSubTileSize - 1);
    return (m + 1) <= saturating_mul(kHeadroomFactor, k_max);
}

// Upper bound on simultaneous peak flexible GCRO-DR(m, k_max) Krylov allocations (bytes) for
// state size n, subspace dimension m, maximum recycled depth k_max (including the +1
// complex-conjugate V_tilde column), and OpenMP worker count nthreads:
// - Fixed length-n vectors: 4 KrylovWorkspace double vectors (b, z, dx, u_tmp) +
//   2 aligned buffers (r_buf, w_buf) + a conservative 2 full vectors for the compact EquationScale
//   weights + workspace metadata overhead
// - V basis: (m + 1) cache-line-aligned double columns (holds [C_k, V_{0..m-k}])
// - Z basis (when flexible): m cache-line-aligned float columns stored in FloatSlabBasis
// - V_tilde basis (when flexible and k_max > 0): k_max cache-line-aligned float columns
// - BasisOrthogonalizer: gram_ ((m + 1) * m / 2 doubles + row headers),
//   partial_ (2 * max(64, 2 * (m + 1)) * nblk doubles), coef_ (m+1),
//   tile_sums_ (conservatively budgeted at 2 * nblk doubles)
// - Recycling projection & cross-product scratch (when k_max > 0):
//   proj_partial (k_max * nblk) +
//   cross_partial (max(1, nthreads) * align_up((m + 1) * k_max, kAlignDoubles)) +
//   proj_tile_sq (nblk) + c_proj/c_step/D_k (3 * k_max)
// - Simultaneous cycle Hessenberg storage: H_raw + H_rot (m * (m + 3)) + B_cols (m * k_max) +
//   small cycle vectors (h_work, cs, sn, g, y2, y_full: 8 * (m + 1)) + vector headers
// - Simultaneous harmonic Ritz dense matrices (when flexible and k_max > 0):
//   G_m, M_cross, Q_G (3 * (m + 1) * m) + R_G, Y, S, T, Z (5 * m * m) +
//   P_k (m * k_max) + Q_C ((m + 1) * k_max) + D/blocks (4 * (m + 1))
// - Preallocated OpenMP worker recycling scratch (when flexible and k_max > 0):
//   max(1, nthreads) * (3 * kRecycleSubTileSize * k_max +
//                       [align_up(kRecycleSubTileSize * (m + 1), kAlignDoubles) when packed fits])
//   doubles
inline std::size_t gcrodr_krylov_bytes(std::size_t n, std::size_t m, bool flexible,
                                       std::size_t k_max = 0, std::size_t nthreads = 1) noexcept {
    const std::size_t v_col_bytes =
        saturating_mul(saturating_align_up(n, kAlignDoubles), sizeof(double));
    const std::size_t vec_bytes = saturating_mul(n, sizeof(double));
    const std::size_t k_eff = flexible ? k_max : 0;
    const std::size_t mp1 = saturating_add(m, 1);
    const std::size_t meta_cols = saturating_add(mp1, saturating_add(m, k_eff));
    const std::size_t ws_meta_bytes = saturating_add(1024, saturating_mul(meta_cols, 64));
    // 4 KrylovWorkspace vectors + 2 full-vector allowances for EquationScale +
    // 2 aligned buffers (r_buf, w_buf) +
    // struct/vector metadata
    const std::size_t fixed_ws_bytes =
        saturating_add(saturating_add(saturating_mul(6, vec_bytes), saturating_mul(2, v_col_bytes)),
                       ws_meta_bytes);
    if (m == 0) return fixed_ws_bytes;

    const std::size_t z_doubles = (n / 2) + (n % 2);
    const std::size_t z_col_bytes =
        flexible ? saturating_mul(saturating_align_up(z_doubles, kAlignDoubles), sizeof(double))
                 : 0;

    const std::size_t v_bytes = saturating_mul(v_col_bytes, mp1);
    const std::size_t z_bytes = saturating_mul(z_col_bytes, m);
    const std::size_t vt_bytes = saturating_mul(z_col_bytes, k_eff);
    const std::size_t basis_bytes = saturating_add(v_bytes, saturating_add(z_bytes, vt_bytes));

    const std::size_t nblk = (n == 0) ? 0 : (1 + (n - 1) / kBasisTileSize);
    const std::size_t partial_cols = std::max<std::size_t>(64, saturating_mul(2, mp1));
    const std::size_t ortho_partial_doubles =
        saturating_add(saturating_mul(saturating_mul(2, partial_cols), nblk),
                       saturating_add(saturating_mul(2, nblk), mp1));
    const std::size_t nt = std::max<std::size_t>(1, nthreads);
    const std::size_t cross_slice_doubles =
        (k_eff > 0) ? saturating_align_up(saturating_mul(mp1, k_eff), kAlignDoubles) : 0;
    const std::size_t cross_partial_doubles = saturating_mul(nt, cross_slice_doubles);
    const std::size_t rec_partial_doubles =
        (k_eff > 0)
            ? saturating_add(saturating_add(saturating_mul(k_eff, nblk), cross_partial_doubles),
                             saturating_add(nblk, saturating_mul(3, k_eff)))
            : 0;
    const std::size_t partial_bytes =
        saturating_mul(saturating_add(ortho_partial_doubles, rec_partial_doubles), sizeof(double));

    const std::size_t gram_doubles =
        (m % 2 == 0) ? saturating_mul(m / 2, mp1) : saturating_mul(m, mp1 / 2);
    const std::size_t h_doubles =
        saturating_add(saturating_mul(m, saturating_add(m, 3)),
                       saturating_add(saturating_mul(m, k_eff), saturating_mul(8, mp1)));
    const std::size_t vec_header_bytes =
        saturating_mul(saturating_mul(4, mp1), sizeof(std::vector<double>));

    std::size_t ritz_doubles = 0;
    std::size_t worker_scratch_doubles = 0;
    if (k_eff > 0) {
        const std::size_t ritz_rect = saturating_mul(3, saturating_mul(mp1, m));
        const std::size_t ritz_sq = saturating_mul(5, saturating_mul(m, m));
        const std::size_t ritz_rec = saturating_mul(saturating_add(saturating_mul(2, m), 1), k_eff);
        const std::size_t ritz_aux = saturating_mul(4, mp1);
        ritz_doubles =
            saturating_add(saturating_add(ritz_rect, ritz_sq), saturating_add(ritz_rec, ritz_aux));

        const std::size_t out_tile_doubles =
            saturating_mul(3, saturating_mul(kRecycleSubTileSize, k_eff));
        const std::size_t pack_doubles =
            gcrodr_use_packed_recycle_panels(m, k_eff)
                ? saturating_align_up(saturating_mul(kRecycleSubTileSize, mp1), kAlignDoubles)
                : 0;
        worker_scratch_doubles = saturating_mul(nt, saturating_add(out_tile_doubles, pack_doubles));
    }

    const std::size_t dense_and_scratch_bytes = saturating_add(
        vec_header_bytes,
        saturating_mul(saturating_add(saturating_add(gram_doubles, h_doubles),
                                      saturating_add(ritz_doubles, worker_scratch_doubles)),
                       sizeof(double)));

    return saturating_add(saturating_add(fixed_ws_bytes, basis_bytes),
                          saturating_add(partial_bytes, dense_and_scratch_bytes));
}

// Preserve the frozen restart/recycle depths at a given memory limit. Spending the saved
// worker space on extra Arnoldi vectors (or shrinking m for extra pack scratch) would change
// the default numerical iteration.
inline std::size_t gcrodr_restart_plan_bytes(std::size_t n, std::size_t m, bool flexible,
                                             std::size_t k_max, std::size_t nthreads) noexcept {
    const std::size_t peak = gcrodr_krylov_bytes(n, m, flexible, k_max, nthreads);
    if (!flexible || m == 0 || k_max == 0) return peak;
    const std::size_t nt = std::max<std::size_t>(1, nthreads);
    const std::size_t nblk = (n == 0) ? 0 : (1 + (n - 1) / kBasisTileSize);
    const std::size_t mp1 = saturating_add(m, 1);
    const std::size_t plan_scratch_doubles = saturating_add(
        saturating_mul(k_max, nblk),
        saturating_mul(nt, saturating_mul(3, saturating_mul(kBasisTileSize, k_max))));
    const std::size_t cross_slice_doubles =
        saturating_align_up(saturating_mul(mp1, k_max), kAlignDoubles);
    const std::size_t out_tile_doubles =
        saturating_mul(3, saturating_mul(kRecycleSubTileSize, k_max));
    const std::size_t pack_doubles =
        gcrodr_use_packed_recycle_panels(m, k_max)
            ? saturating_align_up(saturating_mul(kRecycleSubTileSize, mp1), kAlignDoubles)
            : 0;
    const std::size_t actual_scratch_doubles = saturating_mul(
        nt, saturating_add(cross_slice_doubles, saturating_add(out_tile_doubles, pack_doubles)));
    if (plan_scratch_doubles <= actual_scratch_doubles) {
        return peak;
    }
    const std::size_t delta_bytes =
        saturating_mul(plan_scratch_doubles - actual_scratch_doubles, sizeof(double));
    return saturating_add(peak, delta_bytes);
}

struct GcroDrBudget {
    int m_mem_cap = 0;
    int k_recycle = 0;
    int k_max_allowed = 0;
    std::size_t peak_bytes = 0;
    bool fits_budget = false;
};

// Jointly choose the largest GCRO-DR subspace cap m_mem_cap in [1, min(max(1, n), INT_MAX)],
// recycled depth k_recycle = gcrodr_recycle_depth(m_mem_cap, flexible), and conjugate-pair cap
// k_max_allowed = gcrodr_max_recycle_depth(m_mem_cap, flexible) whose compatibility planning
// bound stays within max_bytes. peak_bytes reports the actual packed/compact allocation bound.
// If even m = 1 exceeds max_bytes, returns fits_budget = false and m_mem_cap = 0 (no silent
// over-budget allocation).
inline GcroDrBudget compute_gcrodr_budget(std::size_t n, int restart, bool flexible,
                                          std::size_t max_bytes = kMaxGcroDrKrylovBytes,
                                          std::size_t nthreads = 1) noexcept {
    (void)restart;
    const std::size_t int_max = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const std::size_t hi_limit = std::min<std::size_t>(std::max<std::size_t>(1, n), int_max);
    auto total_bytes = [n, flexible, nthreads](std::size_t m) noexcept -> std::size_t {
        const int k_max = gcrodr_max_recycle_depth(static_cast<int>(m), flexible);
        return gcrodr_restart_plan_bytes(n, m, flexible, static_cast<std::size_t>(k_max), nthreads);
    };

    const std::size_t min_bytes = total_bytes(1);
    if (min_bytes > max_bytes) {
        return GcroDrBudget{0, 0, 0, min_bytes, false};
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
    const int k_recycle = gcrodr_recycle_depth(m_mem_cap, flexible);
    const int k_max_allowed = gcrodr_max_recycle_depth(m_mem_cap, flexible);
    const std::size_t peak =
        gcrodr_krylov_bytes(n, lo, flexible, static_cast<std::size_t>(k_max_allowed), nthreads);
    return GcroDrBudget{m_mem_cap, k_recycle, k_max_allowed, peak, true};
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
        slab_cols_ = compute_slab_cols(requested_slab_cols, max_cols_);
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
            const std::size_t slab_padded =
                checked_align_up(static_cast<std::size_t>(chunk) * stride_, kAlignElems);
            const std::size_t slab_bytes = checked_mul_size(slab_padded, sizeof(T));
            slabs_.push_back(
                SlabEntry{std::move(slab), static_cast<std::size_t>(chunk), slab_bytes});
            allocated_slab_bytes_ += slab_bytes;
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
    int max_cols() const noexcept { return max_cols_; }
    std::size_t allocated_cols() const noexcept { return col_ptrs_.size(); }

    // Update target slab/column bounds. When shrinking max_cols below currently allocated
    // columns, releases trailing slabs (or resets all slabs if a single slab exceeds the
    // new cap) so shrinking a pooled workspace never retains oversized slabs.
    void reconfigure(int requested_slab_cols, int max_cols) noexcept {
        const int new_max = std::max(1, max_cols);
        const std::size_t new_max_sz = static_cast<std::size_t>(new_max);
        if (col_ptrs_.size() > new_max_sz) {
            while (!slabs_.empty() && col_ptrs_.size() > new_max_sz) {
                const std::size_t back_cols = slabs_.back().cols;
                const std::size_t back_bytes = slabs_.back().bytes;
                const std::size_t remaining =
                    (col_ptrs_.size() >= back_cols) ? (col_ptrs_.size() - back_cols) : 0;
                if (remaining == 0) {
                    // Single remaining slab exceeds new_max: release it so slabs don't stay
                    // oversized.
                    clear_slabs();
                    break;
                }
                slabs_.pop_back();
                col_ptrs_.resize(remaining);
                allocated_slab_bytes_ = (allocated_slab_bytes_ >= back_bytes)
                                            ? (allocated_slab_bytes_ - back_bytes)
                                            : 0;
            }
            if (col_ptrs_.size() > new_max_sz) {
                clear_slabs();
            }
        }
        max_cols_ = new_max;
        const int next_slab = compute_slab_cols(requested_slab_cols, max_cols_);
        slab_cols_ = col_ptrs_.empty() ? next_slab : std::min(slab_cols_, next_slab);
    }

    void set_max_cols(int max_cols) noexcept { reconfigure(slab_cols_, max_cols); }

    std::size_t memory_bytes() const noexcept {
        return allocated_slab_bytes_ + slabs_.capacity() * sizeof(SlabEntry) +
               col_ptrs_.capacity() * sizeof(T*);
    }

private:
    struct SlabEntry {
        AlignedPtrT<T> ptr;
        std::size_t cols = 0;
        std::size_t bytes = 0;
    };

    int compute_slab_cols(int requested_slab_cols, int max_cols) const noexcept {
        const std::size_t col_bytes = saturating_mul(stride_, sizeof(T));
        const std::size_t max_cols_by_bytes =
            (col_bytes == 0) ? static_cast<std::size_t>(kMaxSlabCols)
                             : std::max<std::size_t>(1, kMaxSlabBytes / col_bytes);
        const int slab_cap = static_cast<int>(
            std::min<std::size_t>(static_cast<std::size_t>(kMaxSlabCols), max_cols_by_bytes));
        const int clamped = std::clamp(requested_slab_cols, 1, slab_cap);
        const int rounded =
            (clamped >= 4) ? std::min(slab_cap, checked_round_up_4(clamped)) : clamped;
        return std::max(1, std::min(rounded, max_cols));
    }

    void clear_slabs() noexcept {
        std::vector<SlabEntry>().swap(slabs_);
        std::vector<T*>().swap(col_ptrs_);
        allocated_slab_bytes_ = 0;
    }

    std::size_t n_;
    std::size_t stride_;
    int slab_cols_;
    int max_cols_;
    std::size_t allocated_slab_bytes_ = 0;
    std::vector<SlabEntry> slabs_;
    std::vector<T*> col_ptrs_;
};

using SlabBasis = SlabBasisT<double>;
using FloatSlabBasis = SlabBasisT<float>;

} // namespace openlbm::detail

#endif // OPENLBM_DETAIL_SLAB_BASIS_HPP
