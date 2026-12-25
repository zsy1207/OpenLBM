#ifndef OPENLBM_DETAIL_KRYLOV_WORKSPACE_HPP
#define OPENLBM_DETAIL_KRYLOV_WORKSPACE_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "openlbm/portability.hpp"
#include "slab_basis.hpp"

namespace openlbm::detail {

// Single-precision column store on top of SlabBasis.
class FloatBasis {
public:
    FloatBasis(std::size_t n, int requested_slab_cols, int max_cols)
        : n_(n), store_((n + 1) / 2, requested_slab_cols, max_cols) {}

    float* ensure_col(int j) {
        if (j < 0) {
            throw std::invalid_argument("FloatBasis::ensure_col: negative column index");
        }
        const std::size_t target = static_cast<std::size_t>(j);
        if (cols_.size() <= target) {
            cols_.reserve(target + 1);
        }
        float* p = reinterpret_cast<float*>(store_.ensure_col(j));
        if (cols_.size() <= target) {
            cols_.resize(target + 1, nullptr);
        }
        cols_[target] = p;
        return p;
    }

    const float* col(int j) const noexcept { return cols_[static_cast<std::size_t>(j)]; }

    float* col(int j) noexcept { return cols_[static_cast<std::size_t>(j)]; }

    // out[0..len) = sum_{i < count} c[i] * column_i[b .. b + len), accumulated in double
    void combine_tile(const double* c, int count, std::size_t b, std::size_t len,
                      double* OPENLBM_RESTRICT out) const noexcept {
        std::fill_n(out, len, 0.0);
        int i = 0;
        for (; i + 4 <= count; i += 4) {
            const float* OPENLBM_RESTRICT z0 = cols_[static_cast<std::size_t>(i)] + b;
            const float* OPENLBM_RESTRICT z1 = cols_[static_cast<std::size_t>(i) + 1] + b;
            const float* OPENLBM_RESTRICT z2 = cols_[static_cast<std::size_t>(i) + 2] + b;
            const float* OPENLBM_RESTRICT z3 = cols_[static_cast<std::size_t>(i) + 3] + b;
            const double c0 = c[i], c1 = c[i + 1], c2 = c[i + 2], c3 = c[i + 3];
            for (std::size_t t = 0; t < len; ++t) {
                out[t] += c0 * z0[t] + c1 * z1[t] + c2 * z2[t] + c3 * z3[t];
            }
        }
        for (; i < count; ++i) {
            const float* OPENLBM_RESTRICT zi = cols_[static_cast<std::size_t>(i)] + b;
            for (std::size_t t = 0; t < len; ++t) {
                out[t] += c[i] * zi[t];
            }
        }
    }

    std::size_t n() const noexcept { return n_; }
    int max_cols() const noexcept { return store_.max_cols(); }
    std::size_t allocated_cols() const noexcept { return store_.allocated_cols(); }

    void reconfigure(int requested_slab_cols, int max_cols) noexcept {
        store_.reconfigure(requested_slab_cols, max_cols);
        if (cols_.size() > store_.allocated_cols()) {
            cols_.resize(store_.allocated_cols());
            if (cols_.empty()) {
                std::vector<float*>().swap(cols_);
            }
        }
    }

    void set_max_cols(int max_cols) noexcept { reconfigure(max_cols, max_cols); }

    std::size_t memory_bytes() const noexcept {
        return store_.memory_bytes() + cols_.capacity() * sizeof(float*);
    }

private:
    std::size_t n_;
    SlabBasis store_;
    std::vector<float*> cols_;
};

// Reusable per-solve Krylov workspace pooled on LinearOperator for opt-in GCRO-DR.
// Each concurrent solve_gcrodr_ex caller leases an exclusive workspace via KrylovWorkspaceLease.
struct KrylovWorkspace {
    std::size_t n = 0;
    std::unique_ptr<SlabBasis> V;
    std::unique_ptr<FloatBasis> Z;
    std::unique_ptr<FloatBasis> V_tilde;
    std::vector<double> b;
    AlignedPtr r_buf;
    std::size_t r_buf_bytes = 0;
    std::vector<double> z;
    std::vector<double> dx;
    std::vector<double> u_tmp;
    AlignedPtr w_buf;
    std::size_t w_buf_bytes = 0;

    void reset_all() noexcept {
        n = 0;
        V.reset();
        Z.reset();
        V_tilde.reset();
        std::vector<double>().swap(b);
        r_buf.reset();
        r_buf_bytes = 0;
        std::vector<double>().swap(z);
        std::vector<double>().swap(dx);
        std::vector<double>().swap(u_tmp);
        w_buf.reset();
        w_buf_bytes = 0;
    }

    void prepare(std::size_t req_n, bool flexible, int v_slab_cols, int v_max_cols, int z_max_cols,
                 int vt_max_cols) {
        if (n != req_n) {
            reset_all();
            try {
                const std::size_t aligned_bytes =
                    checked_mul_size(checked_align_up(req_n, kAlignDoubles), sizeof(double));
                b.resize(req_n);
                r_buf = alloc_aligned_doubles(req_n);
                r_buf_bytes = aligned_bytes;
                z.resize(req_n);
                dx.resize(req_n);
                u_tmp.resize(req_n);
                w_buf = alloc_aligned_doubles(req_n);
                w_buf_bytes = aligned_bytes;
                n = req_n;
            } catch (...) {
                reset_all();
                throw;
            }
        }
        if (!V) {
            V = std::make_unique<SlabBasis>(req_n, v_slab_cols, v_max_cols);
        } else {
            V->reconfigure(v_slab_cols, v_max_cols);
        }
        if (flexible) {
            if (z_max_cols > 0) {
                if (!Z) {
                    Z = std::make_unique<FloatBasis>(req_n, z_max_cols, z_max_cols);
                } else {
                    Z->reconfigure(z_max_cols, z_max_cols);
                }
            } else {
                Z.reset();
            }
            if (vt_max_cols > 0) {
                if (!V_tilde) {
                    V_tilde = std::make_unique<FloatBasis>(req_n, vt_max_cols, vt_max_cols);
                } else {
                    V_tilde->reconfigure(vt_max_cols, vt_max_cols);
                }
            } else {
                V_tilde.reset();
            }
        } else {
            Z.reset();
            V_tilde.reset();
        }
    }

    std::size_t memory_bytes() const noexcept {
        auto vbytes = [](const std::vector<double>& v) noexcept {
            return v.capacity() * sizeof(double);
        };
        std::size_t bytes = sizeof(*this) + vbytes(b) + r_buf_bytes + vbytes(z) + vbytes(dx) +
                            vbytes(u_tmp) + w_buf_bytes;
        if (V) bytes += sizeof(SlabBasis) + V->memory_bytes();
        if (Z) bytes += sizeof(FloatBasis) + Z->memory_bytes();
        if (V_tilde) bytes += sizeof(FloatBasis) + V_tilde->memory_bytes();
        return bytes;
    }
};

// Preallocated exact-capacity recycling projection and OpenMP worker scratch for a single
// solve_gcrodr_ex call. Sized once up front to the checked maximum (k_max_allowed, nthreads)
// so std::vector never grows dynamically or holds temporary old/new buffers across restarts
// (e.g., when k_cur grows from k_target to k_max_allowed = k_target + 1).
struct GcroDrRecycleScratch {
    std::vector<double> proj_partial;
    std::vector<double> proj_tile_sq;
    std::vector<double> cross_partial;
    std::vector<double> recycle_scratch;
    std::vector<double> c_proj;
    std::vector<double> c_step;

    GcroDrRecycleScratch() = default;

    GcroDrRecycleScratch(std::size_t n, std::size_t k_max_allowed, std::size_t nthreads) {
        if (k_max_allowed == 0) {
            return;
        }
        const std::size_t nblk = (n == 0) ? 0 : (1 + (n - 1) / kBasisTileSize);
        const std::size_t nt = (n >= 4096) ? std::max<std::size_t>(1, nthreads) : 1;
        const std::size_t proj_elems = checked_mul_size(k_max_allowed, nblk);
        const std::size_t worker_slot = checked_mul_size(kBasisTileSize, k_max_allowed);
        const std::size_t worker_per_thread = checked_mul_size(3, worker_slot);
        const std::size_t worker_elems = checked_mul_size(nt, worker_per_thread);

        proj_partial.resize(proj_elems);
        proj_tile_sq.resize(nblk);
        cross_partial.resize(proj_elems);
        recycle_scratch.resize(worker_elems);
        c_proj.reserve(k_max_allowed);
        c_step.reserve(k_max_allowed);
    }

    std::size_t memory_bytes() const noexcept {
        auto vbytes = [](const std::vector<double>& v) noexcept {
            return v.capacity() * sizeof(double);
        };
        return vbytes(proj_partial) + vbytes(proj_tile_sq) + vbytes(cross_partial) +
               vbytes(recycle_scratch) + vbytes(c_proj) + vbytes(c_step);
    }
};

struct KrylovWorkspacePool {
    static constexpr std::size_t kMaxPooled = 4;
    static constexpr std::size_t kMaxRetainedBytes = kMaxGcroDrKrylovBytes; // 128 MiB idle cap
    static constexpr std::size_t kMaxLeasedBytes = 512ULL << 20;            // 512 MiB active cap

    mutable std::mutex mutex;
    std::vector<std::unique_ptr<KrylovWorkspace>> pool;
    std::size_t retained_bytes_val = 0;
    std::size_t leased_bytes_val = 0;
    std::size_t max_retained_bytes_val = kMaxRetainedBytes;
    std::size_t max_leased_bytes_val = kMaxLeasedBytes;

    explicit KrylovWorkspacePool(std::size_t max_retained_bytes = kMaxRetainedBytes,
                                 std::size_t max_leased_bytes = kMaxLeasedBytes)
        : max_retained_bytes_val(max_retained_bytes), max_leased_bytes_val(max_leased_bytes) {
        pool.reserve(kMaxPooled);
    }

    // Atomically compute and commit a peak-byte lease reservation under the pool mutex.
    // reserve_fn(headroom) returns the desired peak reservation in bytes (0 to decline).
    // Never allows leased_bytes_val to exceed max_leased_bytes_val. Returns nullptr with
    // out_reserved_bytes = 0 if headroom is insufficient or reserve_fn declines.
    template <typename ReserveFn>
    std::unique_ptr<KrylovWorkspace> try_acquire_reserved(ReserveFn&& reserve_fn,
                                                          std::size_t& out_reserved_bytes) {
        out_reserved_bytes = 0;
        std::unique_ptr<KrylovWorkspace> ws;
        std::size_t reserved = 0;
        bool reset_oversized = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            const std::size_t headroom = (max_leased_bytes_val > leased_bytes_val)
                                             ? (max_leased_bytes_val - leased_bytes_val)
                                             : 0;
            reserved = reserve_fn(headroom);
            if (reserved == 0 || reserved > headroom) {
                return nullptr;
            }
            leased_bytes_val = saturating_add(leased_bytes_val, reserved);
            if (!pool.empty()) {
                // Prefer a retained workspace whose current footprint fits within reserved
                // so live memory never exceeds the reservation even before prepare().
                std::size_t pick = pool.size() - 1;
                for (std::size_t i = pool.size(); i > 0; --i) {
                    if (pool[i - 1]->memory_bytes() <= reserved) {
                        pick = i - 1;
                        break;
                    }
                }
                ws = std::move(pool[pick]);
                pool.erase(pool.begin() + static_cast<std::ptrdiff_t>(pick));
                const std::size_t ws_bytes = ws->memory_bytes();
                retained_bytes_val =
                    (retained_bytes_val >= ws_bytes) ? (retained_bytes_val - ws_bytes) : 0;
                reset_oversized = (ws_bytes > reserved);
            }
        }
        if (reset_oversized && ws) {
            // Release oversized slabs outside the mutex before handing workspace to caller.
            ws->reset_all();
        }
        if (!ws) {
            try {
                ws = std::make_unique<KrylovWorkspace>();
            } catch (...) {
                std::lock_guard<std::mutex> lock(mutex);
                leased_bytes_val =
                    (leased_bytes_val >= reserved) ? (leased_bytes_val - reserved) : 0;
                throw;
            }
        }
        out_reserved_bytes = reserved;
        return ws;
    }

    // Convenience fixed-size checked acquisition.
    std::unique_ptr<KrylovWorkspace> try_acquire_fixed(std::size_t required_bytes,
                                                       std::size_t& out_reserved_bytes) {
        return try_acquire_reserved(
            [required_bytes](std::size_t headroom) noexcept -> std::size_t {
                return (required_bytes > 0 && required_bytes <= headroom) ? required_bytes : 0;
            },
            out_reserved_bytes);
    }

    // Checked reservation adjustment under the pool mutex. Returns false and leaves
    // leased_bytes_val unchanged if growing to new_reserved would exceed max_leased_bytes_val.
    bool try_update_reservation(std::size_t current_reserved, std::size_t new_reserved) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex);
            const std::size_t other_leased =
                (leased_bytes_val >= current_reserved) ? (leased_bytes_val - current_reserved) : 0;
            if (saturating_add(other_leased, new_reserved) > max_leased_bytes_val) {
                return false;
            }
            leased_bytes_val = saturating_add(other_leased, new_reserved);
            return true;
        } catch (...) {
            return false;
        }
    }

    void release(std::unique_ptr<KrylovWorkspace> ws, std::size_t reserved_bytes) noexcept {
        // Fixed stack buffer avoids heap allocation during eviction so accounting and pool
        // state remain strictly consistent even under std::bad_alloc / OOM.
        std::array<std::unique_ptr<KrylovWorkspace>, kMaxPooled> evicted{};
        std::size_t evicted_count = 0;
        try {
            std::lock_guard<std::mutex> lock(mutex);
            leased_bytes_val =
                (leased_bytes_val >= reserved_bytes) ? (leased_bytes_val - reserved_bytes) : 0;
            if (ws) {
                const std::size_t ws_bytes = ws->memory_bytes();
                if (ws_bytes <= max_retained_bytes_val) {
                    // Evict oldest retained workspaces until count and aggregate retained bytes
                    // fit within [kMaxPooled, max_retained_bytes_val].
                    while (!pool.empty() && (pool.size() >= kMaxPooled ||
                                             saturating_add(retained_bytes_val, ws_bytes) >
                                                 max_retained_bytes_val)) {
                        std::unique_ptr<KrylovWorkspace> old_ws = std::move(pool.front());
                        pool.erase(pool.begin());
                        const std::size_t old_bytes = old_ws ? old_ws->memory_bytes() : 0;
                        retained_bytes_val = (retained_bytes_val >= old_bytes)
                                                 ? (retained_bytes_val - old_bytes)
                                                 : 0;
                        if (evicted_count < evicted.size()) {
                            evicted[evicted_count++] = std::move(old_ws);
                        }
                    }
                    if (pool.size() < kMaxPooled &&
                        saturating_add(retained_bytes_val, ws_bytes) <= max_retained_bytes_val) {
                        // pool.reserve(kMaxPooled) was called in the constructor, so push_back
                        // cannot allocate when pool.size() < kMaxPooled.
                        pool.push_back(std::move(ws));
                        retained_bytes_val = saturating_add(retained_bytes_val, ws_bytes);
                    }
                }
            }
        } catch (...) {
            // noexcept destructor safety: ws and evicted are destroyed on scope exit
        }
        // Destroy any unretained/evicted workspaces outside the mutex.
        for (std::size_t i = 0; i < evicted_count; ++i) {
            evicted[i].reset();
        }
        ws.reset();
    }

    std::size_t retained_bytes() const noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex);
            return retained_bytes_val;
        } catch (...) {
            return 0;
        }
    }

    std::size_t leased_bytes() const noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex);
            return leased_bytes_val;
        } catch (...) {
            return 0;
        }
    }

    std::size_t pooled_count() const noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex);
            return pool.size();
        } catch (...) {
            return 0;
        }
    }

    std::size_t max_retained_bytes() const noexcept { return max_retained_bytes_val; }
    std::size_t max_leased_bytes() const noexcept { return max_leased_bytes_val; }

    std::size_t memory_bytes() const noexcept {
        std::size_t bytes = sizeof(*this);
        try {
            std::lock_guard<std::mutex> lock(mutex);
            bytes =
                saturating_add(bytes, pool.capacity() * sizeof(std::unique_ptr<KrylovWorkspace>));
            bytes = saturating_add(bytes, retained_bytes_val);
            bytes = saturating_add(bytes, leased_bytes_val);
        } catch (...) {
            // Preserve noexcept guarantee
        }
        return bytes;
    }
};

class KrylovWorkspaceLease {
public:
    KrylovWorkspaceLease() noexcept = default;

    template <typename ReserveFn>
    static KrylovWorkspaceLease try_acquire(KrylovWorkspacePool& pool, ReserveFn&& reserve_fn) {
        std::size_t reserved = 0;
        std::unique_ptr<KrylovWorkspace> ws =
            pool.try_acquire_reserved(std::forward<ReserveFn>(reserve_fn), reserved);
        if (!ws) {
            return KrylovWorkspaceLease{};
        }
        return KrylovWorkspaceLease(&pool, std::move(ws), reserved);
    }

    static KrylovWorkspaceLease try_acquire_bytes(KrylovWorkspacePool& pool,
                                                  std::size_t required_bytes) {
        std::size_t reserved = 0;
        std::unique_ptr<KrylovWorkspace> ws = pool.try_acquire_fixed(required_bytes, reserved);
        if (!ws) {
            return KrylovWorkspaceLease{};
        }
        return KrylovWorkspaceLease(&pool, std::move(ws), reserved);
    }

    ~KrylovWorkspaceLease() noexcept { release(); }

    KrylovWorkspaceLease(const KrylovWorkspaceLease&) = delete;
    KrylovWorkspaceLease& operator=(const KrylovWorkspaceLease&) = delete;

    KrylovWorkspaceLease(KrylovWorkspaceLease&& other) noexcept
        : pool_(other.pool_), reserved_bytes_(other.reserved_bytes_), ws_(std::move(other.ws_)) {
        other.pool_ = nullptr;
        other.reserved_bytes_ = 0;
    }

    KrylovWorkspaceLease& operator=(KrylovWorkspaceLease&& other) noexcept {
        if (this != &other) {
            release();
            pool_ = other.pool_;
            reserved_bytes_ = other.reserved_bytes_;
            ws_ = std::move(other.ws_);
            other.pool_ = nullptr;
            other.reserved_bytes_ = 0;
        }
        return *this;
    }

    bool active() const noexcept { return ws_ != nullptr; }
    explicit operator bool() const noexcept { return active(); }

    KrylovWorkspace& get() noexcept { return *ws_; }
    const KrylovWorkspace& get() const noexcept { return *ws_; }

    std::size_t reserved_bytes() const noexcept { return reserved_bytes_; }

    bool try_update_reservation(std::size_t new_bytes) noexcept {
        if (!pool_ || !ws_) return false;
        if (new_bytes == reserved_bytes_) return true;
        if (!pool_->try_update_reservation(reserved_bytes_, new_bytes)) {
            return false;
        }
        reserved_bytes_ = new_bytes;
        return true;
    }

    void release() noexcept {
        if (pool_ && ws_) {
            pool_->release(std::move(ws_), reserved_bytes_);
        }
        pool_ = nullptr;
        reserved_bytes_ = 0;
    }

private:
    KrylovWorkspaceLease(KrylovWorkspacePool* pool, std::unique_ptr<KrylovWorkspace> ws,
                         std::size_t reserved_bytes) noexcept
        : pool_(pool), reserved_bytes_(reserved_bytes), ws_(std::move(ws)) {}

    KrylovWorkspacePool* pool_ = nullptr;
    std::size_t reserved_bytes_ = 0;
    std::unique_ptr<KrylovWorkspace> ws_;
};

} // namespace openlbm::detail

#endif // OPENLBM_DETAIL_KRYLOV_WORKSPACE_HPP
