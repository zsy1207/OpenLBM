#ifndef OPENLBM_BASIS_SLAB_HPP
#define OPENLBM_BASIS_SLAB_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <new>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm {

/**
 * Contiguous, cache-line-aligned, lazily allocated slab container for Krylov basis vectors.
 *
 * Allocates slabs of up to SLAB_VECS basis vectors on demand, capped by an optional
 * maximum vector demand hint (max_vecs) and falling back to smaller power-of-two slab
 * sizes (down to 1 vector) if a full slab exceeds available address space (e.g. RLIMIT_AS).
 * Untouched vectors are not zero-initialized upfront so demand-paged physical RSS stays
 * minimal on fast solves while large subspaces benefit from contiguous memory layout.
 */
class BasisSlabStorage {
public:
    static constexpr std::size_t SLAB_VECS = 32;
    static constexpr std::size_t ALIGN_BYTES = 64;
    static constexpr std::size_t ALIGN_DOUBLES = ALIGN_BYTES / sizeof(double);

    static constexpr std::size_t aligned_stride(std::size_t vec_size) noexcept {
        return std::max<std::size_t>(
            ALIGN_DOUBLES,
            ((vec_size + ALIGN_DOUBLES - 1) / ALIGN_DOUBLES) * ALIGN_DOUBLES
        );
    }

    explicit BasisSlabStorage(std::size_t vec_size, std::size_t max_vecs = 0) noexcept
        : vec_size_(vec_size),
          stride_(aligned_stride(vec_size)),
          max_vecs_(max_vecs),
          slab_cap_limit_(SLAB_VECS) {}

    BasisSlabStorage(const BasisSlabStorage&) = delete;
    BasisSlabStorage& operator=(const BasisSlabStorage&) = delete;
    BasisSlabStorage(BasisSlabStorage&&) noexcept = default;
    BasisSlabStorage& operator=(BasisSlabStorage&&) noexcept = default;
    ~BasisSlabStorage() = default;

    double* ensure(std::size_t idx) {
        while (idx >= total_cap_) {
            std::size_t want = slab_cap_limit_;
            if (max_vecs_ > total_cap_) {
                want = std::min(want, max_vecs_ - total_cap_);
            } else if (max_vecs_ > 0) {
                // Exceeded initial demand hint: grow minimally one vector at a time.
                want = 1;
            }
            if (want == 0) {
                want = 1;
            }

            double* raw = nullptr;
            bool fell_back = false;
            while (want >= 1) {
                const std::size_t slab_doubles = want * stride_;
                raw = static_cast<double*>(
                    ::operator new(
                        slab_doubles * sizeof(double),
                        std::align_val_t{ALIGN_BYTES},
                        std::nothrow
                    )
                );
                if (raw != nullptr) {
                    break;
                }
                fell_back = true;
                if (want == 1) {
                    break;
                }
                want /= 2;
            }
            if (raw == nullptr) {
                throw std::bad_alloc();
            }

            std::unique_ptr<double, AlignedDeleter> guard(raw);
            if (fell_back && want < slab_cap_limit_) {
                slab_cap_limit_ = want;
            }

            const std::size_t new_cap = total_cap_ + want;
            slabs_.reserve(slabs_.size() + 1);
            vec_ptrs_.reserve(new_cap);

            Slab slab;
            slab.data = std::move(guard);
            slab.start = total_cap_;
            slab.cap = want;
            slabs_.push_back(std::move(slab));

            for (std::size_t k = 0; k < want; ++k) {
                vec_ptrs_.push_back(raw + k * stride_);
            }
            total_cap_ = new_cap;
        }
        return vec_ptrs_[idx];
    }

    double* operator[](std::size_t idx) noexcept {
        return vec_ptrs_[idx];
    }

    const double* operator[](std::size_t idx) const noexcept {
        return vec_ptrs_[idx];
    }

    const double* slab_data(std::size_t slab_idx) const noexcept {
        return slabs_[slab_idx].data.get();
    }

    std::size_t slab_start(std::size_t slab_idx) const noexcept {
        return slabs_[slab_idx].start;
    }

    std::size_t slab_size(std::size_t slab_idx) const noexcept {
        return slabs_[slab_idx].cap;
    }

    std::size_t vec_size() const noexcept { return vec_size_; }
    std::size_t stride() const noexcept { return stride_; }
    std::size_t num_slabs() const noexcept { return slabs_.size(); }
    std::size_t capacity() const noexcept { return total_cap_; }

private:
    struct AlignedDeleter {
        void operator()(double* ptr) const noexcept {
            ::operator delete(ptr, std::align_val_t{ALIGN_BYTES});
        }
    };

    struct Slab {
        std::unique_ptr<double, AlignedDeleter> data;
        std::size_t start = 0;
        std::size_t cap = 0;
    };

    std::size_t vec_size_;
    std::size_t stride_;
    std::size_t max_vecs_;
    std::size_t slab_cap_limit_;
    std::size_t total_cap_ = 0;
    std::vector<Slab> slabs_;
    std::vector<double*> vec_ptrs_;
};

namespace detail {

inline double norm2_seq(const double* __restrict__ a, std::size_t n) noexcept {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s += a[i] * a[i];
    }
    return std::sqrt(s);
}

inline double tile_norm_sq_seq(const double* __restrict__ a, std::size_t len) noexcept {
    double s = 0.0;
    for (std::size_t t = 0; t < len; ++t) {
        s += a[t] * a[t];
    }
    return s;
}

// Compute dot products for a panel of basis vectors [i0, i0 + panel_len) against w[0..N-1],
// keeping L1-resident tiles of w (BLK doubles) and preserving exact sequential
// floating-point accumulation order per dot product.
template <std::size_t BLK, bool AccumulateIntoH>
inline void panel_dot_slab(
    const BasisSlabStorage& V,
    std::size_t i0,
    std::size_t panel_len,
    const double* __restrict__ wp,
    std::size_t N,
    double* __restrict__ h_col,
    double* __restrict__ dh_tmp
) noexcept {
    auto store = [&](std::size_t idx, double val) noexcept {
        if constexpr (AccumulateIntoH) {
            dh_tmp[idx] = val;
            h_col[idx] += val;
        } else {
            h_col[idx] = val;
        }
    };

    std::size_t k = 0;
    if (panel_len == 8) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        double s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0;
        const double* __restrict__ v0 = V[i0 + 0];
        const double* __restrict__ v1 = V[i0 + 1];
        const double* __restrict__ v2 = V[i0 + 2];
        const double* __restrict__ v3 = V[i0 + 3];
        const double* __restrict__ v4 = V[i0 + 4];
        const double* __restrict__ v5 = V[i0 + 5];
        const double* __restrict__ v6 = V[i0 + 6];
        const double* __restrict__ v7 = V[i0 + 7];
        for (std::size_t b = 0; b < N; b += BLK) {
            const std::size_t len = std::min(BLK, N - b);
            const double* __restrict__ wb = wp + b;
            const double* __restrict__ p0 = v0 + b;
            const double* __restrict__ p1 = v1 + b;
            const double* __restrict__ p2 = v2 + b;
            const double* __restrict__ p3 = v3 + b;
            const double* __restrict__ p4 = v4 + b;
            const double* __restrict__ p5 = v5 + b;
            const double* __restrict__ p6 = v6 + b;
            const double* __restrict__ p7 = v7 + b;
            for (std::size_t t = 0; t < len; ++t) {
                const double wt = wb[t];
                s0 += wt * p0[t];
                s1 += wt * p1[t];
                s2 += wt * p2[t];
                s3 += wt * p3[t];
                s4 += wt * p4[t];
                s5 += wt * p5[t];
                s6 += wt * p6[t];
                s7 += wt * p7[t];
            }
        }
        store(i0 + 0, s0);
        store(i0 + 1, s1);
        store(i0 + 2, s2);
        store(i0 + 3, s3);
        store(i0 + 4, s4);
        store(i0 + 5, s5);
        store(i0 + 6, s6);
        store(i0 + 7, s7);
        return;
    }

    for (; k + 4 <= panel_len; k += 4) {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        const double* __restrict__ v0 = V[i0 + k + 0];
        const double* __restrict__ v1 = V[i0 + k + 1];
        const double* __restrict__ v2 = V[i0 + k + 2];
        const double* __restrict__ v3 = V[i0 + k + 3];
        for (std::size_t b = 0; b < N; b += BLK) {
            const std::size_t len = std::min(BLK, N - b);
            const double* __restrict__ wb = wp + b;
            const double* __restrict__ p0 = v0 + b;
            const double* __restrict__ p1 = v1 + b;
            const double* __restrict__ p2 = v2 + b;
            const double* __restrict__ p3 = v3 + b;
            for (std::size_t t = 0; t < len; ++t) {
                const double wt = wb[t];
                s0 += wt * p0[t];
                s1 += wt * p1[t];
                s2 += wt * p2[t];
                s3 += wt * p3[t];
            }
        }
        store(i0 + k + 0, s0);
        store(i0 + k + 1, s1);
        store(i0 + k + 2, s2);
        store(i0 + k + 3, s3);
    }

    for (; k < panel_len; ++k) {
        double s0 = 0.0;
        const double* __restrict__ vk = V[i0 + k];
        for (std::size_t b = 0; b < N; b += BLK) {
            const std::size_t len = std::min(BLK, N - b);
            const double* __restrict__ wb = wp + b;
            const double* __restrict__ pk = vk + b;
            for (std::size_t t = 0; t < len; ++t) {
                s0 += wb[t] * pk[t];
            }
        }
        store(i0 + k, s0);
    }
}

// Subtract sum_{i=0}^{count-1} coeff[i] * V[i][b..b+len-1] from wb[0..len-1]
// across contiguous slabs and return the squared L2 norm of the updated tile.
inline double panel_update_tile_and_norm_sq(
    const BasisSlabStorage& V,
    std::size_t count,
    const double* __restrict__ coeff,
    std::size_t b,
    std::size_t len,
    double* __restrict__ wb
) noexcept {
    const std::size_t stride = V.stride();
    const std::size_t nslabs = V.num_slabs();

    for (std::size_t s = 0; s < nslabs; ++s) {
        const std::size_t i_base = V.slab_start(s);
        if (i_base >= count) {
            break;
        }
        const std::size_t s_len = std::min(V.slab_size(s), count - i_base);
        const double* __restrict__ slab_b = V.slab_data(s) + b;
        const double* __restrict__ cs = coeff + i_base;

        std::size_t k = 0;
        for (; k + 8 <= s_len; k += 8) {
            const double c0 = cs[k + 0], c1 = cs[k + 1], c2 = cs[k + 2], c3 = cs[k + 3];
            const double c4 = cs[k + 4], c5 = cs[k + 5], c6 = cs[k + 6], c7 = cs[k + 7];
            const double* __restrict__ v0 = slab_b + (k + 0) * stride;
            const double* __restrict__ v1 = slab_b + (k + 1) * stride;
            const double* __restrict__ v2 = slab_b + (k + 2) * stride;
            const double* __restrict__ v3 = slab_b + (k + 3) * stride;
            const double* __restrict__ v4 = slab_b + (k + 4) * stride;
            const double* __restrict__ v5 = slab_b + (k + 5) * stride;
            const double* __restrict__ v6 = slab_b + (k + 6) * stride;
            const double* __restrict__ v7 = slab_b + (k + 7) * stride;
            for (std::size_t t = 0; t < len; ++t) {
                wb[t] = (((((((wb[t] - c0 * v0[t]) - c1 * v1[t]) - c2 * v2[t]) - c3 * v3[t])
                             - c4 * v4[t]) - c5 * v5[t]) - c6 * v6[t]) - c7 * v7[t];
            }
        }
        for (; k + 4 <= s_len; k += 4) {
            const double c0 = cs[k + 0], c1 = cs[k + 1], c2 = cs[k + 2], c3 = cs[k + 3];
            const double* __restrict__ v0 = slab_b + (k + 0) * stride;
            const double* __restrict__ v1 = slab_b + (k + 1) * stride;
            const double* __restrict__ v2 = slab_b + (k + 2) * stride;
            const double* __restrict__ v3 = slab_b + (k + 3) * stride;
            for (std::size_t t = 0; t < len; ++t) {
                wb[t] = (((wb[t] - c0 * v0[t]) - c1 * v1[t]) - c2 * v2[t]) - c3 * v3[t];
            }
        }
        for (; k < s_len; ++k) {
            const double ck = cs[k];
            const double* __restrict__ vk = slab_b + k * stride;
            for (std::size_t t = 0; t < len; ++t) {
                wb[t] -= ck * vk[t];
            }
        }
    }

    return tile_norm_sq_seq(wb, len);
}

}  // namespace detail

constexpr std::size_t CGS2_TILE_BLK = 512;

/**
 * Bit-deterministic OpenMP-parallel cache-blocked panel CGS2 with DGKS selective
 * reorthogonalization and fused norm computation over contiguous BasisSlabStorage.
 *
 * tile_sq must have size >= (N + CGS2_TILE_BLK - 1) / CGS2_TILE_BLK.
 */
inline double cgs2_orthogonalize(
    const BasisSlabStorage& V,
    int j,
    double* __restrict__ wp,
    double* __restrict__ h_col,
    double* __restrict__ dh_tmp,
    double* __restrict__ tile_sq,
    std::size_t N
) noexcept {
    constexpr std::size_t BLK = CGS2_TILE_BLK;
    const std::size_t nblk = (N + BLK - 1) / BLK;
    const std::size_t count = static_cast<std::size_t>(j) + 1;

    // Choose a slab-aligned panel width (always divides SLAB_VECS=32) independent of
    // thread count so 1-thread and N-thread runs are bit-for-bit identical.
    std::size_t panel_w = 1;
    if (count >= 32) {
        panel_w = 8;
    } else if (count >= 16) {
        panel_w = 4;
    }
    const std::size_t npanels = (count + panel_w - 1) / panel_w;

    const double w_norm0 = detail::norm2_seq(wp, N);
    double w_norm1 = 0.0;
    bool need_reorth = false;

    #pragma omp parallel if (j >= 3)
    {
        // Pass 1: h_col[i] = V[i]^T w (cache-blocked panel dot products)
        #pragma omp for schedule(static)
        for (std::size_t p = 0; p < npanels; ++p) {
            const std::size_t i0 = p * panel_w;
            const std::size_t plen = std::min(panel_w, count - i0);
            detail::panel_dot_slab<BLK, false>(V, i0, plen, wp, N, h_col, dh_tmp);
        }

        // Pass 1 update + fused tile norm: w -= sum_{i=0}^j h_col[i] * V[i]
        #pragma omp for schedule(static)
        for (std::size_t blk = 0; blk < nblk; ++blk) {
            const std::size_t b = blk * BLK;
            const std::size_t len = std::min(BLK, N - b);
            tile_sq[blk] = detail::panel_update_tile_and_norm_sq(
                V, count, h_col, b, len, wp + b
            );
        }

        #pragma omp single
        {
            double total_sq = 0.0;
            for (std::size_t blk = 0; blk < nblk; ++blk) {
                total_sq += tile_sq[blk];
            }
            w_norm1 = std::sqrt(total_sq);
            // DGKS criterion: reorthogonalize only when significant cancellation occurred
            need_reorth = (w_norm1 < 0.7 * w_norm0);
        }

        if (need_reorth) {
            // Pass 2: dh_tmp[i] = V[i]^T w; h_col[i] += dh_tmp[i]
            #pragma omp for schedule(static)
            for (std::size_t p = 0; p < npanels; ++p) {
                const std::size_t i0 = p * panel_w;
                const std::size_t plen = std::min(panel_w, count - i0);
                detail::panel_dot_slab<BLK, true>(V, i0, plen, wp, N, h_col, dh_tmp);
            }

            // Pass 2 update + fused tile norm: w -= sum_{i=0}^j dh_tmp[i] * V[i]
            #pragma omp for schedule(static)
            for (std::size_t blk = 0; blk < nblk; ++blk) {
                const std::size_t b = blk * BLK;
                const std::size_t len = std::min(BLK, N - b);
                tile_sq[blk] = detail::panel_update_tile_and_norm_sq(
                    V, count, dh_tmp, b, len, wp + b
                );
            }

            #pragma omp single
            {
                double total_sq = 0.0;
                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    total_sq += tile_sq[blk];
                }
                w_norm1 = std::sqrt(total_sq);
            }
        }
    }

    return w_norm1;
}

/**
 * Cache-blocked panel linear combination over contiguous BasisSlabStorage:
 *   out[0..N-1] = sum_{i=0}^{count-1} y[i] * V[i][0..N-1]
 * Preserves sequential FP accumulation order per output tile for OpenMP bit-determinism.
 */
inline void accumulate_arnoldi_combination(
    const BasisSlabStorage& V,
    const double* __restrict__ y,
    int count_int,
    double* __restrict__ out,
    std::size_t N
) noexcept {
    if (count_int <= 0) {
        std::fill(out, out + N, 0.0);
        return;
    }
    constexpr std::size_t BLK = CGS2_TILE_BLK;
    const std::size_t nblk = (N + BLK - 1) / BLK;
    const std::size_t count = static_cast<std::size_t>(count_int);
    const std::size_t stride = V.stride();
    const std::size_t nslabs = V.num_slabs();

    #pragma omp parallel for schedule(static) if (count_int >= 4)
    for (std::size_t blk = 0; blk < nblk; ++blk) {
        const std::size_t b = blk * BLK;
        const std::size_t len = std::min(BLK, N - b);
        double* __restrict__ wb = out + b;
        for (std::size_t t = 0; t < len; ++t) {
            wb[t] = 0.0;
        }
        for (std::size_t s = 0; s < nslabs; ++s) {
            const std::size_t i_base = V.slab_start(s);
            if (i_base >= count) {
                break;
            }
            const std::size_t s_len = std::min(V.slab_size(s), count - i_base);
            const double* __restrict__ slab_b = V.slab_data(s) + b;
            const double* __restrict__ ys = y + i_base;

            std::size_t k = 0;
            for (; k + 8 <= s_len; k += 8) {
                const double y0 = ys[k + 0], y1 = ys[k + 1], y2 = ys[k + 2], y3 = ys[k + 3];
                const double y4 = ys[k + 4], y5 = ys[k + 5], y6 = ys[k + 6], y7 = ys[k + 7];
                const double* __restrict__ v0 = slab_b + (k + 0) * stride;
                const double* __restrict__ v1 = slab_b + (k + 1) * stride;
                const double* __restrict__ v2 = slab_b + (k + 2) * stride;
                const double* __restrict__ v3 = slab_b + (k + 3) * stride;
                const double* __restrict__ v4 = slab_b + (k + 4) * stride;
                const double* __restrict__ v5 = slab_b + (k + 5) * stride;
                const double* __restrict__ v6 = slab_b + (k + 6) * stride;
                const double* __restrict__ v7 = slab_b + (k + 7) * stride;
                for (std::size_t t = 0; t < len; ++t) {
                    wb[t] = (((((((wb[t] + y0 * v0[t]) + y1 * v1[t]) + y2 * v2[t]) + y3 * v3[t])
                                 + y4 * v4[t]) + y5 * v5[t]) + y6 * v6[t]) + y7 * v7[t];
                }
            }
            for (; k + 4 <= s_len; k += 4) {
                const double y0 = ys[k + 0], y1 = ys[k + 1], y2 = ys[k + 2], y3 = ys[k + 3];
                const double* __restrict__ v0 = slab_b + (k + 0) * stride;
                const double* __restrict__ v1 = slab_b + (k + 1) * stride;
                const double* __restrict__ v2 = slab_b + (k + 2) * stride;
                const double* __restrict__ v3 = slab_b + (k + 3) * stride;
                for (std::size_t t = 0; t < len; ++t) {
                    wb[t] = (((wb[t] + y0 * v0[t]) + y1 * v1[t]) + y2 * v2[t]) + y3 * v3[t];
                }
            }
            for (; k < s_len; ++k) {
                const double yk = ys[k];
                const double* __restrict__ vk = slab_b + k * stride;
                for (std::size_t t = 0; t < len; ++t) {
                    wb[t] += yk * vk[t];
                }
            }
        }
    }
}

}  // namespace openlbm

#endif  // OPENLBM_BASIS_SLAB_HPP
