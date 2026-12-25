#ifndef OPENLBM_DETAIL_KRYLOV_WORKSPACE_HPP
#define OPENLBM_DETAIL_KRYLOV_WORKSPACE_HPP

#include <algorithm>
#include <cstddef>
#include <memory>
#include <mutex>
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
        float* p = reinterpret_cast<float*>(store_.ensure_col(j));
        if (cols_.size() <= static_cast<std::size_t>(j)) {
            cols_.resize(static_cast<std::size_t>(j) + 1);
        }
        cols_[static_cast<std::size_t>(j)] = p;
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
    std::vector<double> r;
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
        std::vector<double>().swap(r);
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
            b.resize(req_n);
            r.resize(req_n);
            z.resize(req_n);
            dx.resize(req_n);
            u_tmp.resize(req_n);
            w_buf = alloc_aligned_doubles(req_n);
            w_buf_bytes = checked_mul_size(checked_align_up(req_n, kAlignDoubles), sizeof(double));
            n = req_n;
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
        std::size_t bytes = sizeof(*this) + vbytes(b) + vbytes(r) + vbytes(z) + vbytes(dx) +
                            vbytes(u_tmp) + w_buf_bytes;
        if (V) bytes += sizeof(SlabBasis) + V->memory_bytes();
        if (Z) bytes += sizeof(FloatBasis) + Z->memory_bytes();
        if (V_tilde) bytes += sizeof(FloatBasis) + V_tilde->memory_bytes();
        return bytes;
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

    std::unique_ptr<KrylovWorkspace> acquire(std::size_t& out_bytes) {
        std::unique_ptr<KrylovWorkspace> ws;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!pool.empty()) {
                ws = std::move(pool.back());
                pool.pop_back();
                out_bytes = ws->memory_bytes();
                retained_bytes_val =
                    (retained_bytes_val >= out_bytes) ? (retained_bytes_val - out_bytes) : 0;
                leased_bytes_val = saturating_add(leased_bytes_val, out_bytes);
                return ws;
            }
        }
        ws = std::make_unique<KrylovWorkspace>();
        out_bytes = ws->memory_bytes();
        {
            std::lock_guard<std::mutex> lock(mutex);
            leased_bytes_val = saturating_add(leased_bytes_val, out_bytes);
        }
        return ws;
    }

    // Remaining aggregate leased-byte budget available for the caller's workspace
    // (excluding the caller's own currently tracked bytes).
    std::size_t available_lease_budget(std::size_t caller_tracked_bytes) const noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex);
            const std::size_t other_leased = (leased_bytes_val >= caller_tracked_bytes)
                                                 ? (leased_bytes_val - caller_tracked_bytes)
                                                 : 0;
            return (max_leased_bytes_val > other_leased) ? (max_leased_bytes_val - other_leased)
                                                         : 0;
        } catch (...) {
            return 0;
        }
    }

    void update_leased_bytes(std::size_t old_bytes, std::size_t new_bytes) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex);
            if (new_bytes >= old_bytes) {
                leased_bytes_val = saturating_add(leased_bytes_val, new_bytes - old_bytes);
            } else {
                const std::size_t diff = old_bytes - new_bytes;
                leased_bytes_val = (leased_bytes_val >= diff) ? (leased_bytes_val - diff) : 0;
            }
        } catch (...) {
            // Preserve noexcept guarantee
        }
    }

    void release(std::unique_ptr<KrylovWorkspace> ws, std::size_t tracked_bytes) noexcept {
        std::vector<std::unique_ptr<KrylovWorkspace>> evicted;
        try {
            std::lock_guard<std::mutex> lock(mutex);
            leased_bytes_val =
                (leased_bytes_val >= tracked_bytes) ? (leased_bytes_val - tracked_bytes) : 0;
            if (ws) {
                const std::size_t ws_bytes = ws->memory_bytes();
                if (ws_bytes <= max_retained_bytes_val) {
                    // Evict oldest retained workspaces until count and aggregate retained bytes
                    // fit within [kMaxPooled, max_retained_bytes_val].
                    while (!pool.empty() && (pool.size() >= kMaxPooled ||
                                             saturating_add(retained_bytes_val, ws_bytes) >
                                                 max_retained_bytes_val)) {
                        const std::size_t old_bytes = pool.front()->memory_bytes();
                        retained_bytes_val = (retained_bytes_val >= old_bytes)
                                                 ? (retained_bytes_val - old_bytes)
                                                 : 0;
                        evicted.push_back(std::move(pool.front()));
                        pool.erase(pool.begin());
                    }
                    if (pool.size() < kMaxPooled &&
                        saturating_add(retained_bytes_val, ws_bytes) <= max_retained_bytes_val) {
                        pool.push_back(std::move(ws));
                        retained_bytes_val = saturating_add(retained_bytes_val, ws_bytes);
                    }
                }
            }
        } catch (...) {
            // noexcept destructor safety: ws and evicted are destroyed on scope exit
        }
        // Destroy any unretained/evicted workspaces outside the mutex.
        evicted.clear();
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
    explicit KrylovWorkspaceLease(KrylovWorkspacePool& pool)
        : pool_(pool), tracked_bytes_(0), ws_(pool.acquire(tracked_bytes_)) {}

    ~KrylovWorkspaceLease() noexcept {
        if (ws_) {
            sync_bytes();
            pool_.release(std::move(ws_), tracked_bytes_);
        }
    }

    KrylovWorkspaceLease(const KrylovWorkspaceLease&) = delete;
    KrylovWorkspaceLease& operator=(const KrylovWorkspaceLease&) = delete;
    KrylovWorkspaceLease(KrylovWorkspaceLease&&) = delete;
    KrylovWorkspaceLease& operator=(KrylovWorkspaceLease&&) = delete;

    KrylovWorkspace& get() noexcept { return *ws_; }

    std::size_t available_budget() const noexcept {
        return pool_.available_lease_budget(tracked_bytes_);
    }

    void sync_bytes() noexcept {
        if (!ws_) return;
        const std::size_t new_bytes = ws_->memory_bytes();
        if (new_bytes != tracked_bytes_) {
            pool_.update_leased_bytes(tracked_bytes_, new_bytes);
            tracked_bytes_ = new_bytes;
        }
    }

private:
    KrylovWorkspacePool& pool_;
    std::size_t tracked_bytes_ = 0;
    std::unique_ptr<KrylovWorkspace> ws_;
};

} // namespace openlbm::detail

#endif // OPENLBM_DETAIL_KRYLOV_WORKSPACE_HPP
