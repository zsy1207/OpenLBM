#include "openlbm/solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm {

namespace {

inline double dot(const double* __restrict__ a, const double* __restrict__ b, std::size_t n) noexcept {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

inline double norm2(const double* a, std::size_t n) noexcept {
    return std::sqrt(dot(a, a, n));
}

inline void axpy(double alpha, const double* __restrict__ x, double* __restrict__ y, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

constexpr std::size_t kCacheLineBytes = 64;
constexpr std::size_t kAlignDoubles = kCacheLineBytes / sizeof(double);  // 8 doubles = 64 bytes
constexpr std::size_t kBasisTileSize = 256;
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
    return AlignedPtr(static_cast<double*>(::operator new[](bytes, std::align_val_t{kCacheLineBytes})));
}

// Contiguous 64-byte cache-line aligned slab-allocated column-major Arnoldi basis.
// Bounds chunk size independently of user-requested restart (<= kMaxSlabCols and <= kMaxSlabBytes),
// falls back to smaller chunks on allocation failure, and never reallocates earlier slabs.
class SlabBasis {
public:
    SlabBasis(std::size_t n, int requested_slab_cols, int max_cols)
        : n_(n),
          stride_(checked_align_up(n, kAlignDoubles)),
          slab_cols_(1),
          max_cols_(std::max(1, max_cols)) {
        const std::size_t col_bytes = checked_mul_size(stride_, sizeof(double));
        const std::size_t max_cols_by_bytes = std::max<std::size_t>(1, kMaxSlabBytes / col_bytes);
        const int slab_cap = static_cast<int>(
            std::min<std::size_t>(static_cast<std::size_t>(kMaxSlabCols), max_cols_by_bytes)
        );
        const int clamped = std::clamp(requested_slab_cols, 1, slab_cap);
        const int rounded = (clamped >= 4) ? std::min(slab_cap, checked_round_up_4(clamped)) : clamped;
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
                std::min<std::size_t>(static_cast<std::size_t>(slab_cols_), remaining)
            );
            chunk = std::max(1, chunk);

            AlignedPtr slab;
            while (true) {
                try {
                    const std::size_t elems = checked_mul_size(static_cast<std::size_t>(chunk), stride_);
                    slab = alloc_aligned_doubles(elems);
                    slabs_.reserve(slabs_.size() + 1);
                    col_ptrs_.reserve(allocated + static_cast<std::size_t>(chunk));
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

    const double* col(int idx) const noexcept {
        return col_ptrs_[static_cast<std::size_t>(idx)];
    }

    double* col(int idx) noexcept {
        return col_ptrs_[static_cast<std::size_t>(idx)];
    }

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

template <bool Subtract>
inline void update_basis_tile_4way(
    const SlabBasis& V,
    const double* __restrict__ coeffs,
    int count,
    double* __restrict__ wb,
    std::size_t b,
    std::size_t len
) noexcept {
    wb = std::assume_aligned<kCacheLineBytes>(wb);
    const int n4 = count / 4;
    for (int g = 0; g < n4; ++g) {
        const int i0 = g * 4;
        const double c0 = coeffs[i0 + 0];
        const double c1 = coeffs[i0 + 1];
        const double c2 = coeffs[i0 + 2];
        const double c3 = coeffs[i0 + 3];
        const double* __restrict__ v0 = std::assume_aligned<kCacheLineBytes>(V.col(i0 + 0) + b);
        const double* __restrict__ v1 = std::assume_aligned<kCacheLineBytes>(V.col(i0 + 1) + b);
        const double* __restrict__ v2 = std::assume_aligned<kCacheLineBytes>(V.col(i0 + 2) + b);
        const double* __restrict__ v3 = std::assume_aligned<kCacheLineBytes>(V.col(i0 + 3) + b);
        for (std::size_t t = 0; t < len; ++t) {
            if constexpr (Subtract) {
                wb[t] = wb[t] - c0 * v0[t] - c1 * v1[t] - c2 * v2[t] - c3 * v3[t];
            } else {
                wb[t] = wb[t] + c0 * v0[t] + c1 * v1[t] + c2 * v2[t] + c3 * v3[t];
            }
        }
    }
    for (int i = n4 * 4; i < count; ++i) {
        const double ci = coeffs[i];
        const double* __restrict__ vi = std::assume_aligned<kCacheLineBytes>(V.col(i) + b);
        for (std::size_t t = 0; t < len; ++t) {
            if constexpr (Subtract) {
                wb[t] -= ci * vi[t];
            } else {
                wb[t] += ci * vi[t];
            }
        }
    }
}

inline double dot1_simd(const double* __restrict__ a, const double* __restrict__ b, std::size_t n) noexcept {
    a = std::assume_aligned<kCacheLineBytes>(a);
    b = std::assume_aligned<kCacheLineBytes>(b);
    double s = 0.0;
    #pragma omp simd reduction(+:s)
    for (std::size_t t = 0; t < n; ++t) {
        s += a[t] * b[t];
    }
    return s;
}

inline void dot4_simd(
    const double* __restrict__ w,
    const double* __restrict__ v0,
    const double* __restrict__ v1,
    const double* __restrict__ v2,
    const double* __restrict__ v3,
    std::size_t n,
    double& out0,
    double& out1,
    double& out2,
    double& out3
) noexcept {
    w  = std::assume_aligned<kCacheLineBytes>(w);
    v0 = std::assume_aligned<kCacheLineBytes>(v0);
    v1 = std::assume_aligned<kCacheLineBytes>(v1);
    v2 = std::assume_aligned<kCacheLineBytes>(v2);
    v3 = std::assume_aligned<kCacheLineBytes>(v3);
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    #pragma omp simd reduction(+:s0, s1, s2, s3)
    for (std::size_t t = 0; t < n; ++t) {
        const double wt = w[t];
        s0 += v0[t] * wt;
        s1 += v1[t] * wt;
        s2 += v2[t] * wt;
        s3 += v3[t] * wt;
    }
    out0 = s0;
    out1 = s1;
    out2 = s2;
    out3 = s3;
}

// Bit-deterministic fused OpenMP-parallel 4-way blocked CGS2 with DGKS selective
// reorthogonalization and fused vnext normalization.
// Uses fixed-tile deterministic reductions and 4-way register-blocked dot/axpy kernels
// over 64-byte aligned contiguous slabs, guaranteeing 1-vs-N thread bit-determinism.
double cgs2_orthogonalize_and_normalize(
    const SlabBasis& V,
    int j,
    double* __restrict__ wp,
    double* __restrict__ vnext,
    double* __restrict__ h_col,
    double* __restrict__ dh_tmp,
    double* __restrict__ tile_sq0,
    double* __restrict__ tile_sq,
    std::size_t N
) noexcept {
    const std::size_t nblk = (N == 0) ? 0 : (1 + (N - 1) / kBasisTileSize);
    const int ncols = j + 1;
    const int n4 = ncols / 4;

    double w_norm0 = 0.0;
    double w_norm1 = 0.0;
    bool need_reorth = false;

    #pragma omp parallel if (j >= 3 || N >= 4096)
    {
        // Step 1: Compute initial tile norms ||w||_2^2 (read-only on wp)
        #pragma omp for schedule(static) nowait
        for (std::size_t blk = 0; blk < nblk; ++blk) {
            const std::size_t b = blk * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, N - b);
            const double* __restrict__ wb = wp + b;
            tile_sq0[blk] = dot1_simd(wb, wb, len);
        }

        // Step 2: Pass 1 dot products h_col[i] = V[i]^T w (read-only on wp)
        if (ncols >= 16) {
            #pragma omp for schedule(static) nowait
            for (int g = 0; g < n4; ++g) {
                const int i0 = g * 4;
                double s0, s1, s2, s3;
                dot4_simd(wp, V.col(i0 + 0), V.col(i0 + 1), V.col(i0 + 2), V.col(i0 + 3), N, s0, s1, s2, s3);
                h_col[i0 + 0] = s0;
                h_col[i0 + 1] = s1;
                h_col[i0 + 2] = s2;
                h_col[i0 + 3] = s3;
            }
            #pragma omp single
            {
                for (int i = n4 * 4; i < ncols; ++i) {
                    h_col[i] = dot1_simd(wp, V.col(i), N);
                }
            }
        } else {
            #pragma omp for schedule(static)
            for (int i = 0; i < ncols; ++i) {
                h_col[i] = dot1_simd(wp, V.col(i), N);
            }
        }

        // Step 3: Deterministic reduction for w_norm0 (overlaps with Step 4, synced at Step 4 barrier)
        #pragma omp single nowait
        {
            double s = 0.0;
            for (std::size_t blk = 0; blk < nblk; ++blk) {
                s += tile_sq0[blk];
            }
            w_norm0 = std::sqrt(s);
        }

        // Step 4: Pass 1 cache-tiled 4-way update w -= sum h_col[i]*V[i] + fused tile norm^2
        #pragma omp for schedule(static)
        for (std::size_t blk = 0; blk < nblk; ++blk) {
            const std::size_t b = blk * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, N - b);
            double* __restrict__ wb = wp + b;
            update_basis_tile_4way<true>(V, h_col, ncols, wb, b, len);
            tile_sq[blk] = dot1_simd(wb, wb, len);
        }

        // Step 5: Deterministic DGKS norm check
        #pragma omp single
        {
            double s = 0.0;
            for (std::size_t blk = 0; blk < nblk; ++blk) {
                s += tile_sq[blk];
            }
            w_norm1 = std::sqrt(s);
            need_reorth = (w_norm1 < 0.7 * w_norm0);
        }

        // Step 6: Optional Pass 2 reorthogonalization
        if (need_reorth) {
            if (ncols >= 16) {
                #pragma omp for schedule(static) nowait
                for (int g = 0; g < n4; ++g) {
                    const int i0 = g * 4;
                    double s0, s1, s2, s3;
                    dot4_simd(wp, V.col(i0 + 0), V.col(i0 + 1), V.col(i0 + 2), V.col(i0 + 3), N, s0, s1, s2, s3);
                    dh_tmp[i0 + 0] = s0;
                    dh_tmp[i0 + 1] = s1;
                    dh_tmp[i0 + 2] = s2;
                    dh_tmp[i0 + 3] = s3;
                    h_col[i0 + 0] += s0;
                    h_col[i0 + 1] += s1;
                    h_col[i0 + 2] += s2;
                    h_col[i0 + 3] += s3;
                }
                #pragma omp single
                {
                    for (int i = n4 * 4; i < ncols; ++i) {
                        const double dh = dot1_simd(wp, V.col(i), N);
                        dh_tmp[i] = dh;
                        h_col[i] += dh;
                    }
                }
            } else {
                #pragma omp for schedule(static)
                for (int i = 0; i < ncols; ++i) {
                    const double dh = dot1_simd(wp, V.col(i), N);
                    dh_tmp[i] = dh;
                    h_col[i] += dh;
                }
            }

            #pragma omp for schedule(static)
            for (std::size_t blk = 0; blk < nblk; ++blk) {
                const std::size_t b = blk * kBasisTileSize;
                const std::size_t len = std::min(kBasisTileSize, N - b);
                double* __restrict__ wb = wp + b;
                update_basis_tile_4way<true>(V, dh_tmp, ncols, wb, b, len);
                tile_sq[blk] = dot1_simd(wb, wb, len);
            }

            #pragma omp single
            {
                double s = 0.0;
                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    s += tile_sq[blk];
                }
                w_norm1 = std::sqrt(s);
            }
        }

        // Step 7: Fused vnext normalization (or zero-fill on lucky breakdown)
        if (vnext) {
            if (w_norm1 > 1e-300) {
                const double inv_h = 1.0 / w_norm1;
                #pragma omp for schedule(static)
                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b = blk * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, N - b);
                    double* __restrict__ vn = std::assume_aligned<kCacheLineBytes>(vnext + b);
                    const double* __restrict__ wb = std::assume_aligned<kCacheLineBytes>(wp + b);
                    for (std::size_t t = 0; t < len; ++t) {
                        vn[t] = wb[t] * inv_h;
                    }
                }
            } else {
                #pragma omp for schedule(static)
                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b = blk * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, N - b);
                    double* __restrict__ vn = std::assume_aligned<kCacheLineBytes>(vnext + b);
                    std::fill_n(vn, len, 0.0);
                }
            }
        }
    }
    return w_norm1;
}

// Physical nondimensionalization weights D_L for Krylov inner products:
// Balances vor/div [s^-2], T [K s^-1], and pi [s^-1] equations to O(1) energy norm.
struct EquationScale {
    std::vector<double> w;
    std::vector<double> inv_w;

    explicit EquationScale(const Grid& g, const LinearOperator& op)
        : w(static_cast<std::size_t>(g.state_size), 1.0),
          inv_w(static_cast<std::size_t>(g.state_size), 1.0) {
        const int K = g.nlev;
        const int T = g.T;
        const int nm = g.nmodes;
        const BasicState* bs = op.basic_state();

        std::vector<double> T_ref(static_cast<std::size_t>(K), 250.0);
        if (bs && bs->T0.size() == static_cast<std::size_t>(K)) {
            for (int k = 0; k < K; ++k) {
                T_ref[k] = std::max(bs->T0[k], 100.0);
            }
        }
        const double c_ref = std::sqrt(g.r_gas * T_ref[0]);  // ~287 m/s

        for (int m = 0; m <= T; ++m) {
            const int ncomp = (m == 0) ? 1 : 2;
            const double m_wt = (m == 0) ? 1.0 : std::sqrt(2.0);
            for (int n = m; n <= T; ++n) {
                const int ridx0 = g.real_idx(m, n);
                const double inv_kn = (n >= 1)
                    ? (g.radius / std::sqrt(g.n_np1[n]))
                    : g.radius;
                for (int c = 0; c < ncomp; ++c) {
                    const int idx = ridx0 + c;
                    for (int k = 0; k < K; ++k) {
                        const double ds_wt = std::sqrt(std::max(g.dsigma[k], 1e-6));
                        const double w_mom = m_wt * ds_wt * inv_kn;
                        const double w_T = m_wt * ds_wt * std::sqrt(g.cp / T_ref[k]);
                        const std::size_t ov = static_cast<std::size_t>(k) * nm + idx;
                        const std::size_t od = static_cast<std::size_t>(K + k) * nm + idx;
                        const std::size_t ot = static_cast<std::size_t>(2 * K + k) * nm + idx;
                        w[ov] = w_mom;
                        inv_w[ov] = 1.0 / w_mom;
                        w[od] = w_mom;
                        inv_w[od] = 1.0 / w_mom;
                        w[ot] = w_T;
                        inv_w[ot] = 1.0 / w_T;
                    }
                    const double w_pi = m_wt * c_ref;
                    const std::size_t opi = static_cast<std::size_t>(3 * K) * nm + idx;
                    w[opi] = w_pi;
                    inv_w[opi] = 1.0 / w_pi;
                }
            }
        }
    }

    void scale(const double* __restrict__ in, double* __restrict__ out, std::size_t N) const noexcept {
        const double* __restrict__ wp = w.data();
        for (std::size_t i = 0; i < N; ++i) out[i] = in[i] * wp[i];
    }

    void unscale(const double* __restrict__ in, double* __restrict__ out, std::size_t N) const noexcept {
        const double* __restrict__ iwp = inv_w.data();
        for (std::size_t i = 0; i < N; ++i) out[i] = in[i] * iwp[i];
    }
};

inline void fill_solve_info(
    OpenLBMSolveInfo* info,
    int converged,
    int iterations,
    int matvecs,
    double rel_residual,
    double abs_residual,
    double elapsed_sec
) noexcept {
    if (!info) return;
    info->converged = converged;
    info->iterations = iterations;
    info->matvecs = matvecs;
    info->rel_residual = rel_residual;
    info->abs_residual = abs_residual;
    info->elapsed_sec = elapsed_sec;
}

inline bool init_krylov_rhs(
    const double* __restrict__ f_spec,
    const EquationScale& eq,
    std::size_t N,
    double* __restrict__ b,
    double* __restrict__ b_sc,
    double& b_norm,
    double& b_sc_norm
) noexcept {
    for (std::size_t i = 0; i < N; ++i) b[i] = -f_spec[i];
    b_norm = norm2(b, N);
    eq.scale(b, b_sc, N);
    b_sc_norm = norm2(b_sc, N);
    return b_norm != 0.0;
}

inline void apply_scaled_precond(
    const EquationScale& eq,
    const LinearOperator& op,
    const double* in,
    double* precond_out,
    double* out,
    double* scratch,
    std::size_t N,
    int& matvecs
) {
    eq.unscale(in, scratch, N);
    op.apply_preconditioner(scratch, precond_out);
    op.apply(precond_out, scratch);
    eq.scale(scratch, out, N);
    ++matvecs;
}

// Note: work and res_out may alias (e.g., in-place u_tmp in solve_bicgstab).
inline bool eval_true_residual(
    const LinearOperator& op,
    const double* x,
    const double* b,
    double b_norm,
    double tol,
    double* work,
    double* res_out,
    std::size_t N,
    int& matvecs,
    double& abs_res,
    double& rel_res
) {
    op.apply(x, work);
    ++matvecs;
    for (std::size_t i = 0; i < N; ++i) {
        res_out[i] = b[i] - work[i];
    }
    abs_res = norm2(res_out, N);
    rel_res = abs_res / b_norm;
    return rel_res <= tol;
}

}  // namespace

void solve_gmres(
    const Grid& grid,
    const LinearOperator& op,
    const double* f_spec,
    double* x_spec,
    double tol,
    int max_iter,
    int restart,
    OpenLBMSolveInfo* info
) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t N = static_cast<std::size_t>(grid.state_size);

    if (!std::isfinite(tol)) {
        throw std::invalid_argument("solve_gmres: tol must be finite");
    }
    if (tol <= 0.0) tol = 1e-8;
    if (max_iter <= 0) max_iter = 200;
    if (restart <= 0) restart = 30;
    restart = std::min(restart, max_iter);

    std::fill(x_spec, x_spec + N, 0.0);

    // Solve D_L * L(x) = D_L * b where b = -f, with right preconditioner M^{-1} D_L^{-1}
    const EquationScale eq(grid, op);
    std::vector<double> b(N);
    std::vector<double> b_sc(N);
    double b_norm = 0.0;
    double b_sc_norm = 0.0;
    if (!init_krylov_rhs(f_spec, eq, N, b.data(), b_sc.data(), b_norm, b_sc_norm)) {
        fill_solve_info(info, 1, 0, 0, 0.0, 0.0, 0.0);
        return;
    }

    const int m_init = restart;
    // Bounded adaptive subspace cap for stagnation-aware Arnoldi continuation:
    // Start capped at min(160 MiB, 3 * m_init) so LGMRES restarts recycle error
    // vectors before basis memory bloats. If an outer restart cycle stagnates
    // (residual reduction < 4x), relax adaptively up to min(320 MiB, 6 * m_init)
    // to guarantee convergence on strongly non-normal 3D basic states.
    const std::size_t col_stride = checked_align_up(N, kAlignDoubles);
    const std::size_t col_bytes = checked_mul_size(col_stride, sizeof(double));
    const std::size_t max_cols_160 = (160ULL << 20) / col_bytes;
    const std::size_t max_cols_320 = (320ULL << 20) / col_bytes;
    const int m_mem_soft = (max_cols_160 >= 1)
        ? static_cast<int>(std::min<std::size_t>(max_cols_160, static_cast<std::size_t>(max_iter)))
        : 1;
    const int m_mem_hard = (max_cols_320 >= 1)
        ? static_cast<int>(std::min<std::size_t>(max_cols_320, static_cast<std::size_t>(max_iter)))
        : 1;
    const int m_3x_cap = static_cast<int>(
        std::min<std::size_t>(static_cast<std::size_t>(max_iter), 3ULL * static_cast<std::size_t>(m_init))
    );
    const int m_6x_cap = static_cast<int>(
        std::min<std::size_t>(static_cast<std::size_t>(max_iter), 6ULL * static_cast<std::size_t>(m_init))
    );
    int m_cap = std::min(max_iter, std::max(m_init, std::min(m_mem_soft, m_3x_cap)));
    const int m_hard_cap = std::min(max_iter, std::max(m_cap, std::min(m_mem_hard, m_6x_cap)));

    // LGMRES(m, k_aug): augment restarted GMRES with up to k_aug recent error approximations
    // (Baker, Jessup & Manteuffel 2005).
    const int k_aug = (m_init >= 10) ? std::min(8, m_init / 5) : 0;
    std::vector<double> r(N);
    std::vector<double> r_prev(N);
    std::vector<double> z(N);
    std::vector<double> dx(N);
    std::vector<double> u_tmp(N);
    AlignedPtr w_buf = alloc_aligned_doubles(N);
    double* w = w_buf.get();

    // Preallocated tile buffers for deterministic fused OpenMP norm reductions
    const std::size_t nblk = (N == 0) ? 0 : (1 + (N - 1) / kBasisTileSize);
    std::vector<double> tile_sq0(nblk);
    std::vector<double> tile_sq(nblk);

    // Slab-allocated 64-byte aligned contiguous Arnoldi basis V[0..m_hard_cap-1].
    // Chunk width is bounded independently of m_init (<= kMaxSlabCols and <= kMaxSlabBytes)
    // with automatic fallback to smaller chunks on allocation failure.
    SlabBasis V(N, m_init, m_hard_cap);

    std::vector<std::vector<double>> Z_aug;
    std::vector<std::vector<double>> W_aug;
    int n_aug = 0;

    // Column-major Hessenberg H[j] has length j + 2
    std::vector<std::vector<double>> H;
    std::vector<double> cs;
    std::vector<double> sn;
    std::vector<double> g;
    std::vector<double> y_sol;
    std::vector<double> dh_tmp;

    int total_iter = 0;
    int matvecs = 0;
    int converged = 0;
    bool has_fresh_r = false;
    double abs_res = b_norm;
    double rel_res = 1.0;
    double prev_cycle_beta = -1.0;

    while (total_iter < max_iter && !converged) {
        if (total_iter == 0) {
            std::copy(b_sc.begin(), b_sc.end(), r.begin());
        } else if (!has_fresh_r) {
            if (eval_true_residual(op, x_spec, b.data(), b_norm, tol, w, u_tmp.data(), N, matvecs, abs_res, rel_res)) {
                converged = 1;
                break;
            }
            eq.scale(u_tmp.data(), r.data(), N);
        }
        has_fresh_r = false;

        double beta = norm2(r.data(), N);
        if (beta / b_sc_norm <= tol * 0.1) {
            if (eval_true_residual(op, x_spec, b.data(), b_norm, tol, w, u_tmp.data(), N, matvecs, abs_res, rel_res)) {
                converged = 1;
                break;
            }
        }

        // If the previous restart cycle stagnated at m_cap (did not reduce beta by >= 50x),
        // relax m_cap to m_hard_cap so strongly non-normal 3D problems converge within max_iter.
        if (prev_cycle_beta > 0.0 && beta > 0.02 * prev_cycle_beta && m_cap < m_hard_cap) {
            m_cap = m_hard_cap;
        }
        prev_cycle_beta = beta;

        std::copy(r.begin(), r.end(), r_prev.begin());
        const double inv_beta = 1.0 / beta;
        double* v0 = V.ensure_col(0);
        for (std::size_t i = 0; i < N; ++i) v0[i] = r[i] * inv_beta;

        int m_cur = m_init;
        int m_arnoldi = std::max(1, m_cur - n_aug);
        bool continuing = false;

        H.clear();
        cs.clear();
        sn.clear();
        g.assign(1, beta);

        int j = 0;
        while (j < m_cur && total_iter < max_iter) {
            if (j < m_arnoldi) {
                const double* vj = V.col(j);
                apply_scaled_precond(eq, op, vj, z.data(), w, u_tmp.data(), N, matvecs);
                ++total_iter;
            } else {
                const int p = j - m_arnoldi;
                const double* wp_aug = W_aug[static_cast<std::size_t>(p)].data();
                std::copy(wp_aug, wp_aug + N, w);
            }

            H.emplace_back(static_cast<std::size_t>(j) + 2, 0.0);
            double* h_col = H[static_cast<std::size_t>(j)].data();
            if (dh_tmp.size() <= static_cast<std::size_t>(j)) {
                dh_tmp.resize(static_cast<std::size_t>(j) + 1, 0.0);
            }

            double* vnext = (j + 1 < m_cap && total_iter < max_iter) ? V.ensure_col(j + 1) : nullptr;
            const double h_next = cgs2_orthogonalize_and_normalize(
                V, j, w, vnext, h_col, dh_tmp.data(), tile_sq0.data(), tile_sq.data(), N
            );
            h_col[j + 1] = h_next;

            // Apply previous Givens rotations to column j of H
            for (int i = 0; i < j; ++i) {
                const double h1 = h_col[i];
                const double h2 = h_col[i + 1];
                h_col[i] = cs[i] * h1 + sn[i] * h2;
                h_col[i + 1] = -sn[i] * h1 + cs[i] * h2;
            }

            // Compute new Givens rotation
            const double hj = h_col[j];
            const double hj1 = h_col[j + 1];
            const double denom = std::hypot(hj, hj1);
            double cj = 1.0, sj = 0.0;
            if (denom > 0.0) {
                cj = hj / denom;
                sj = hj1 / denom;
            }
            cs.push_back(cj);
            sn.push_back(sj);
            h_col[j] = cj * hj + sj * hj1;
            h_col[j + 1] = 0.0;

            const double gj = g[static_cast<std::size_t>(j)];
            g[static_cast<std::size_t>(j)] = cj * gj;
            g.push_back(-sj * gj);

            ++j;
            if (std::abs(g[static_cast<std::size_t>(j)]) / b_sc_norm <= tol * 0.05) {
                break;
            }

            // Stagnation-aware lazy Arnoldi continuation:
            // If the first m_arnoldi steps did not reduce the residual strongly (<= 0.02x),
            // promote to full-subspace continuation up to m_cap instead of discarding V
            // right before/during superlinear convergence.
            if (j == m_arnoldi && total_iter < max_iter && m_cur < m_cap) {
                const double cur_res = std::abs(g[static_cast<std::size_t>(j)]);
                if (continuing || cur_res > 0.02 * beta) {
                    continuing = true;
                    const int step_grow = std::min(m_init, m_cap - m_cur);
                    m_cur += step_grow;
                    m_arnoldi += step_grow;
                }
            }
        }

        // Back-substitution for upper-triangular H[0..j-1][0..j-1] y = g[0..j-1]
        y_sol.assign(static_cast<std::size_t>(j), 0.0);
        for (int i = j - 1; i >= 0; --i) {
            double s = g[static_cast<std::size_t>(i)];
            for (int k = i + 1; k < j; ++k) {
                s -= H[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] * y_sol[static_cast<std::size_t>(k)];
            }
            const double diag = H[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)];
            y_sol[static_cast<std::size_t>(i)] = (std::abs(diag) > 1e-300) ? (s / diag) : 0.0;
        }

        // Accumulate dx = M^{-1} D_L^{-1} (V[:, 0..j_arn-1] * y) + sum_p y[m_arn+p] * Z_aug[p]
        const int j_arn = std::min(j, m_arnoldi);
        {
            const double* __restrict__ ys = y_sol.data();
            #pragma omp parallel for schedule(static) if (j_arn >= 4 || N >= 4096)
            for (std::size_t blk = 0; blk < nblk; ++blk) {
                const std::size_t b = blk * kBasisTileSize;
                const std::size_t len = std::min(kBasisTileSize, N - b);
                double* __restrict__ wb = std::assume_aligned<kCacheLineBytes>(w + b);
                std::fill_n(wb, len, 0.0);
                update_basis_tile_4way<false>(V, ys, j_arn, wb, b, len);
            }
        }
        eq.unscale(w, u_tmp.data(), N);
        op.apply_preconditioner(u_tmp.data(), dx.data());
        for (int i = m_arnoldi; i < j; ++i) {
            const int p = i - m_arnoldi;
            axpy(y_sol[static_cast<std::size_t>(i)], Z_aug[static_cast<std::size_t>(p)].data(), dx.data(), N);
        }
        axpy(1.0, dx.data(), x_spec, N);

        // Update LGMRES augmentation history (z_new = dx, w_new = D_L * L(dx))
        if (k_aug > 0 && total_iter < max_iter) {
            const double dx_norm = norm2(dx.data(), N);
            if (dx_norm > 1e-300) {
                const double inv_dx = 1.0 / dx_norm;
                if (eval_true_residual(op, x_spec, b.data(), b_norm, tol, w, u_tmp.data(), N, matvecs, abs_res, rel_res)) {
                    converged = 1;
                    break;
                }
                eq.scale(u_tmp.data(), r.data(), N);

                if (n_aug == k_aug) {
                    std::rotate(Z_aug.begin(), Z_aug.begin() + 1, Z_aug.end());
                    std::rotate(W_aug.begin(), W_aug.begin() + 1, W_aug.end());
                    --n_aug;
                }
                if (static_cast<int>(Z_aug.size()) <= n_aug) {
                    Z_aug.emplace_back(N);
                    W_aug.emplace_back(N);
                }
                double* zslot = Z_aug[static_cast<std::size_t>(n_aug)].data();
                double* wslot = W_aug[static_cast<std::size_t>(n_aug)].data();
                for (std::size_t i = 0; i < N; ++i) {
                    zslot[i] = dx[i] * inv_dx;
                    wslot[i] = (r_prev[i] - r[i]) * inv_dx;
                }
                ++n_aug;
                has_fresh_r = true;
            }
        }
    }

    // Final true residual check
    if (eval_true_residual(op, x_spec, b.data(), b_norm, tol, w, r.data(), N, matvecs, abs_res, rel_res)) {
        converged = 1;
    }

    const auto t1 = std::chrono::steady_clock::now();
    fill_solve_info(info, converged, total_iter, matvecs, rel_res, abs_res,
                    std::chrono::duration<double>(t1 - t0).count());
}

void solve_bicgstab(
    const Grid& grid,
    const LinearOperator& op,
    const double* f_spec,
    double* x_spec,
    double tol,
    int max_iter,
    OpenLBMSolveInfo* info
) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t N = static_cast<std::size_t>(grid.state_size);

    if (!std::isfinite(tol)) {
        throw std::invalid_argument("solve_bicgstab: tol must be finite");
    }
    if (tol <= 0.0) tol = 1e-8;
    if (max_iter <= 0) max_iter = 200;

    std::fill(x_spec, x_spec + N, 0.0);
    const EquationScale eq(grid, op);
    std::vector<double> b(N);
    std::vector<double> b_sc(N);
    double b_norm = 0.0;
    double b_sc_norm = 0.0;
    if (!init_krylov_rhs(f_spec, eq, N, b.data(), b_sc.data(), b_norm, b_sc_norm)) {
        fill_solve_info(info, 1, 0, 0, 0.0, 0.0, 0.0);
        return;
    }

    std::vector<double> r = b_sc;
    std::vector<double> r_hat = b_sc;
    std::vector<double> p(N, 0.0);
    std::vector<double> v(N, 0.0);
    std::vector<double> s(N, 0.0);
    std::vector<double> t(N, 0.0);
    std::vector<double> y(N, 0.0);
    std::vector<double> z(N, 0.0);
    std::vector<double> u_tmp(N, 0.0);

    double rho = 1.0, alpha = 1.0, omega = 1.0;
    int iter = 0;
    int matvecs = 0;
    int converged = 0;
    double abs_res = b_norm;
    double rel_res = 1.0;

    for (iter = 1; iter <= max_iter; ++iter) {
        const double rho_new = dot(r_hat.data(), r.data(), N);
        if (std::abs(rho_new) < 1e-300) break;

        if (iter == 1) {
            p = r;
        } else {
            const double beta = (rho_new / rho) * (alpha / omega);
            for (std::size_t i = 0; i < N; ++i) {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
        }
        rho = rho_new;

        apply_scaled_precond(eq, op, p.data(), y.data(), v.data(), u_tmp.data(), N, matvecs);

        const double rv = dot(r_hat.data(), v.data(), N);
        if (std::abs(rv) < 1e-300) break;
        alpha = rho / rv;

        for (std::size_t i = 0; i < N; ++i) {
            s[i] = r[i] - alpha * v[i];
        }
        if (norm2(s.data(), N) / b_sc_norm <= tol * 0.05) {
            axpy(alpha, y.data(), x_spec, N);
            if (eval_true_residual(op, x_spec, b.data(), b_norm, tol, u_tmp.data(), u_tmp.data(), N, matvecs, abs_res, rel_res)) {
                converged = 1;
                break;
            }
        }

        apply_scaled_precond(eq, op, s.data(), z.data(), t.data(), u_tmp.data(), N, matvecs);

        const double tt = dot(t.data(), t.data(), N);
        if (tt < 1e-300) break;
        omega = dot(t.data(), s.data(), N) / tt;

        for (std::size_t i = 0; i < N; ++i) {
            x_spec[i] += alpha * y[i] + omega * z[i];
            r[i] = s[i] - omega * t[i];
        }

        if (norm2(r.data(), N) / b_sc_norm <= tol * 0.05) {
            if (eval_true_residual(op, x_spec, b.data(), b_norm, tol, u_tmp.data(), u_tmp.data(), N, matvecs, abs_res, rel_res)) {
                converged = 1;
                break;
            }
        }
        if (std::abs(omega) < 1e-300) break;
    }

    if (!converged) {
        if (eval_true_residual(op, x_spec, b.data(), b_norm, tol, u_tmp.data(), u_tmp.data(), N, matvecs, abs_res, rel_res)) {
            converged = 1;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    fill_solve_info(info, converged, iter, matvecs, rel_res, abs_res,
                    std::chrono::duration<double>(t1 - t0).count());
}

void integrate_time(
    const Grid& grid,
    const LinearOperator& op,
    const double* x0_spec,
    const double* f_spec,
    double dt,
    int nsteps,
    int scheme,
    double* x_out_spec,
    OpenLBMSolveInfo* info
) {
    if (!std::isfinite(dt) || dt <= 0.0 || nsteps < 0) {
        throw std::invalid_argument("integrate_time: dt must be finite and > 0, and nsteps >= 0");
    }

    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t N = static_cast<std::size_t>(grid.state_size);

    std::vector<double> x(N, 0.0);
    if (x0_spec) {
        std::copy(x0_spec, x0_spec + N, x.begin());
    }

    int matvecs = 0;
    if (scheme == OPENLBM_SCHEME_RK4) {
        std::vector<double> k1(N), k2(N), k3(N), k4(N), tmp(N);
        for (int step = 0; step < nsteps; ++step) {
            op.apply(x.data(), k1.data());
            if (f_spec) axpy(1.0, f_spec, k1.data(), N);

            for (std::size_t i = 0; i < N; ++i) tmp[i] = x[i] + 0.5 * dt * k1[i];
            op.apply(tmp.data(), k2.data());
            if (f_spec) axpy(1.0, f_spec, k2.data(), N);

            for (std::size_t i = 0; i < N; ++i) tmp[i] = x[i] + 0.5 * dt * k2[i];
            op.apply(tmp.data(), k3.data());
            if (f_spec) axpy(1.0, f_spec, k3.data(), N);

            for (std::size_t i = 0; i < N; ++i) tmp[i] = x[i] + dt * k3[i];
            op.apply(tmp.data(), k4.data());
            if (f_spec) axpy(1.0, f_spec, k4.data(), N);

            const double dt6 = dt / 6.0;
            for (std::size_t i = 0; i < N; ++i) {
                x[i] += dt6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
            matvecs += 4;
        }
    } else {
        // IMEX Crank-Nicolson (predictor-corrector):
        // Split L = L0 (stiff gravity waves + damping) + L_exp (Coriolis + advection)
        const double half_dt = 0.5 * dt;
        std::vector<double> Lx(N), L0x(N), rhs(N), x_pred(N), Lx_pred(N), L0x_pred(N);
        for (int step = 0; step < nsteps; ++step) {
            op.apply(x.data(), Lx.data());
            op.apply_linear_gw(x.data(), L0x.data());
            ++matvecs;

            // Predictor: (I - 0.5*dt*L0) x_pred = x + dt*(L_exp(x) + f) + 0.5*dt*L0(x)
            for (std::size_t i = 0; i < N; ++i) {
                const double fi = f_spec ? f_spec[i] : 0.0;
                const double lexp = Lx[i] - L0x[i];
                rhs[i] = x[i] + dt * (lexp + fi) + half_dt * L0x[i];
            }
            op.solve_imex_step(half_dt, rhs.data(), x_pred.data());

            // Corrector: (I - 0.5*dt*L0) x_{n+1} = x + 0.5*dt*(L_exp(x) + L_exp(x_pred)) + dt*f + 0.5*dt*L0(x)
            op.apply(x_pred.data(), Lx_pred.data());
            op.apply_linear_gw(x_pred.data(), L0x_pred.data());
            ++matvecs;

            for (std::size_t i = 0; i < N; ++i) {
                const double fi = f_spec ? f_spec[i] : 0.0;
                const double lexp0 = Lx[i] - L0x[i];
                const double lexp1 = Lx_pred[i] - L0x_pred[i];
                rhs[i] = x[i] + half_dt * (lexp0 + lexp1) + dt * fi + half_dt * L0x[i];
            }
            op.solve_imex_step(half_dt, rhs.data(), x.data());
        }
    }

    std::copy(x.begin(), x.end(), x_out_spec);

    double abs_res = 0.0;
    double rel_res = 0.0;
    if (info && f_spec) {
        std::vector<double> Lx(N);
        op.apply(x.data(), Lx.data());
        ++matvecs;
        for (std::size_t i = 0; i < N; ++i) Lx[i] += f_spec[i];
        abs_res = norm2(Lx.data(), N);
        const double fn = norm2(f_spec, N);
        rel_res = (fn > 0.0) ? (abs_res / fn) : abs_res;
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (info) {
        bool all_finite = std::isfinite(abs_res) && std::isfinite(rel_res);
        if (all_finite) {
            for (std::size_t i = 0; i < N; ++i) {
                if (!std::isfinite(x[i])) {
                    all_finite = false;
                    break;
                }
            }
        }
        fill_solve_info(info, all_finite ? 1 : 0, nsteps, matvecs, rel_res, abs_res,
                        std::chrono::duration<double>(t1 - t0).count());
    }
}

}  // namespace openlbm
