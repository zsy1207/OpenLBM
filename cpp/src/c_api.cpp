#include "baseline_isa_guard.hpp"

#include "cpu_dispatch.hpp"
#include "omp_bounds.hpp"
#include "openlbm/c_api.hpp"
#include "openlbm/grid.hpp"
#include "openlbm/operator.hpp"
#include "openlbm/solver.hpp"
#include "openlbm/spectral.hpp"
#include "openlbm/state.hpp"
#include "solve_info_detail.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm::detail {

struct ErrorTable {
    // Bounded no-throw fallback storage owned by each handle so error bookkeeping
    // under allocation failure remains isolated per handle and per calling thread.
    // Capacity: up to kFallbackSlots concurrent calling threads per handle retain
    // independent allocation-free fallback messages (each truncated to
    // kFallbackBufSize - 1 bytes); beyond kFallbackSlots concurrent OOM callers on
    // the same handle, the least-recently-used slot is evicted.
    static constexpr std::size_t kFallbackSlots = 16;
    static constexpr std::size_t kFallbackBufSize = 192;

    struct FallbackSlot {
        std::uint64_t thread_id = 0; // 0 = unused
        std::uint64_t seq = 0;       // monotonic recency counter for LRU eviction
        char msg[kFallbackBufSize] = {};
    };

    std::mutex mutex;
    std::atomic<std::size_t> active_count{0};
    std::atomic<std::size_t> fallback_count{0};
    std::uint64_t fallback_seq = 0;
    std::unordered_map<std::uint64_t, std::string> by_thread;
    std::array<FallbackSlot, kFallbackSlots> fallback_slots{};

    // Caller must hold `mutex`.
    void clear_fallback_slot_locked(std::uint64_t thread_id) noexcept {
        for (auto& slot : fallback_slots) {
            if (slot.thread_id == thread_id) {
                slot.thread_id = 0;
                slot.seq = 0;
                slot.msg[0] = '\0';
                fallback_count.fetch_sub(1, std::memory_order_release);
                break;
            }
        }
    }
};

} // namespace openlbm::detail

struct OpenLBMHandle {
    std::shared_ptr<openlbm::detail::ErrorTable> error_table;
    openlbm::Config cfg;
    openlbm::Grid grid;
    std::unique_ptr<openlbm::SpectralTransform> spec;
    std::unique_ptr<openlbm::BasicState> bs;
    std::unique_ptr<openlbm::LinearOperator> op;
    bool transient_only = false;
};

struct OpenLBMPreparedBasicState {
    const OpenLBMHandle* owner = nullptr;
    std::unique_ptr<openlbm::BasicState> bs;
    std::vector<double> vor_s;
    std::vector<double> div_s;
    bool consumed = false;
};

namespace {

std::atomic<std::uint64_t> g_next_thread_id{1};

struct ThreadErrorRegistry {
    std::uint64_t thread_id = g_next_thread_id.fetch_add(1, std::memory_order_relaxed);
    std::vector<std::weak_ptr<openlbm::detail::ErrorTable>> tables_with_errors;
    // Caller-owned thread-local snapshot returned by openlbm_last_error() for fallback
    // slots so subsequent LRU eviction by other threads cannot race with or overwrite
    // the returned C string after ErrorTable::mutex is released.
    char fallback_snapshot[openlbm::detail::ErrorTable::kFallbackBufSize] = {};

    ~ThreadErrorRegistry() {
        for (auto& wp : tables_with_errors) {
            if (auto tbl = wp.lock()) {
                std::lock_guard<std::mutex> lock(tbl->mutex);
                if (tbl->by_thread.erase(thread_id) > 0) {
                    tbl->active_count.fetch_sub(1, std::memory_order_release);
                }
                tbl->clear_fallback_slot_locked(thread_id);
            }
        }
    }

    void track(const std::shared_ptr<openlbm::detail::ErrorTable>& tbl) {
        bool already_tracked = false;
        tables_with_errors.erase(
            std::remove_if(tables_with_errors.begin(), tables_with_errors.end(),
                           [&](const std::weak_ptr<openlbm::detail::ErrorTable>& wp) {
                               auto sp = wp.lock();
                               if (!sp) return true;
                               if (sp.get() == tbl.get()) already_tracked = true;
                               return false;
                           }),
            tables_with_errors.end());
        if (!already_tracked) {
            tables_with_errors.push_back(tbl);
        }
    }

    void untrack(const openlbm::detail::ErrorTable* tbl_ptr) {
        tables_with_errors.erase(
            std::remove_if(tables_with_errors.begin(), tables_with_errors.end(),
                           [tbl_ptr](const std::weak_ptr<openlbm::detail::ErrorTable>& wp) {
                               auto sp = wp.lock();
                               return !sp || sp.get() == tbl_ptr;
                           }),
            tables_with_errors.end());
    }
};

ThreadErrorRegistry& thread_error_registry() {
    thread_local ThreadErrorRegistry registry;
    return registry;
}

constexpr std::size_t kCreateErrorBufSize = 512;
thread_local char g_create_error[kCreateErrorBufSize] = {};

void clear_create_error() noexcept {
    g_create_error[0] = '\0';
}

void set_create_error(const char* msg) noexcept {
    const char* src = (msg && msg[0] != '\0') ? msg : "unknown error";
    std::size_t len = std::strlen(src);
    if (len >= kCreateErrorBufSize) {
        len = kCreateErrorBufSize - 1;
    }
    std::memcpy(g_create_error, src, len);
    g_create_error[len] = '\0';
}

int set_err(const OpenLBMHandle* h, const char* msg) noexcept {
    if (!h) {
        set_create_error("null handle");
        return -1;
    }
    if (!h->error_table) return -1;
    const char* text = (msg && msg[0] != '\0') ? msg : "unknown error";
    auto& tbl = *h->error_table;
    auto& reg = thread_error_registry();
    try {
        reg.track(h->error_table);
        {
            std::lock_guard<std::mutex> lock(tbl.mutex);
            const auto [it, inserted] = tbl.by_thread.insert_or_assign(reg.thread_id, text);
            (void)it;
            if (inserted) {
                tbl.active_count.fetch_add(1, std::memory_order_release);
            }
            if (tbl.fallback_count.load(std::memory_order_relaxed) > 0) {
                tbl.clear_fallback_slot_locked(reg.thread_id);
            }
        }
    } catch (...) {
        // Non-allocating per-handle, per-caller fallback under OOM so
        // openlbm_last_error(h) retains this handle's failure independently.
        try {
            std::lock_guard<std::mutex> lock(tbl.mutex);
            if (tbl.by_thread.erase(reg.thread_id) > 0) {
                tbl.active_count.fetch_sub(1, std::memory_order_release);
            }
            openlbm::detail::ErrorTable::FallbackSlot* target = nullptr;
            openlbm::detail::ErrorTable::FallbackSlot* empty_slot = nullptr;
            openlbm::detail::ErrorTable::FallbackSlot* lru_slot = &tbl.fallback_slots[0];
            for (auto& slot : tbl.fallback_slots) {
                if (slot.thread_id == reg.thread_id) {
                    target = &slot;
                    break;
                }
                if (slot.thread_id == 0 && !empty_slot) {
                    empty_slot = &slot;
                }
                if (slot.seq < lru_slot->seq) {
                    lru_slot = &slot;
                }
            }
            if (!target) {
                if (empty_slot) {
                    target = empty_slot;
                    target->thread_id = reg.thread_id;
                    tbl.fallback_count.fetch_add(1, std::memory_order_release);
                } else {
                    target = lru_slot;
                    target->thread_id = reg.thread_id;
                }
            }
            target->seq = ++tbl.fallback_seq;
            const std::size_t max_len = openlbm::detail::ErrorTable::kFallbackBufSize - 1;
            std::size_t len = std::strlen(text);
            if (len > max_len) len = max_len;
            std::memcpy(target->msg, text, len);
            target->msg[len] = '\0';
        } catch (...) {
        }
    }
    return -1;
}

void clear_err(const OpenLBMHandle* h) noexcept {
    if (!h || !h->error_table) return;
    auto& tbl = *h->error_table;
    auto& reg = thread_error_registry();
    const bool check_map =
        tbl.active_count.load(std::memory_order_acquire) > 0 && !reg.tables_with_errors.empty();
    const bool check_fb = tbl.fallback_count.load(std::memory_order_acquire) > 0;
    if (!check_map && !check_fb) {
        return;
    }
    bool erased = false;
    try {
        std::lock_guard<std::mutex> lock(tbl.mutex);
        if (check_map && tbl.by_thread.erase(reg.thread_id) > 0) {
            tbl.active_count.fetch_sub(1, std::memory_order_release);
            erased = true;
        }
        if (check_fb) {
            tbl.clear_fallback_slot_locked(reg.thread_id);
        }
    } catch (...) {
    }
    if (erased) {
        reg.untrack(&tbl);
    }
}

template <typename Fn> int guard_call(const OpenLBMHandle* h, Fn&& fn) noexcept {
    if (!h) {
        set_create_error("null handle");
        return -1;
    }
    clear_err(h);
    try {
        return fn();
    } catch (const std::exception& e) {
        return set_err(h, e.what());
    } catch (...) {
        return set_err(h, "unknown C++ exception");
    }
}

void write_solve_info_ex(const OpenLBMSolveInfoEx& src, OpenLBMSolveInfoEx* dst) noexcept {
    if (!dst) return;
    const std::size_t caller_size = dst->struct_size;
    const std::size_t copy_size = std::min(caller_size, sizeof(OpenLBMSolveInfoEx));
    OpenLBMSolveInfoEx tmp = src;
    tmp.struct_size = copy_size;
    if (caller_size > sizeof(OpenLBMSolveInfoEx)) {
        std::memset(dst, 0, caller_size);
    }
    std::memcpy(dst, &tmp, copy_size);
}

void validate_finite_array(const double* data, std::size_t count, const char* error_msg,
                           bool require_positive = false) {
    if (!data) return;
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i]) || (require_positive && data[i] <= 0.0)) {
            throw std::invalid_argument(error_msg);
        }
    }
}

struct SubtruncationCheckConfig {
    bool check_u = false;
    bool check_v = false;
    bool check_T = false;
    bool check_ps = false;
    double warn_threshold = 1e-6;
    bool abort_on_exceed = false;
};

struct SubtruncationCheckResult {
    double rel_u = 0.0;
    double rel_v = 0.0;
    double rel_T = 0.0;
    double rel_ps = 0.0;
    bool exceeded = false;
};

SubtruncationCheckResult compute_subtruncation_residuals(const openlbm::Grid& g,
                                                         const openlbm::SpectralTransform& spec,
                                                         const openlbm::BasicState& bs,
                                                         const std::vector<double>& vor_s,
                                                         const std::vector<double>& div_s,
                                                         const SubtruncationCheckConfig& cfg) {
    SubtruncationCheckResult res{};
    const int K = g.nlev;
    const std::size_t n2d = static_cast<std::size_t>(g.nlat) * static_cast<std::size_t>(g.nlon);
    const std::size_t nmodes = static_cast<std::size_t>(g.nmodes);

    std::vector<double> scratch_a;
    std::vector<double> scratch_b;

    if (cfg.check_u || cfg.check_v) {
        const int nthreads = openlbm::SpectralTransform::active_team_size(K, spec.num_threads());
        scratch_a.resize(static_cast<std::size_t>(nthreads) * n2d);
        scratch_b.resize(static_cast<std::size_t>(nthreads) * n2d);
        std::vector<double> level_u_norm2(static_cast<std::size_t>(K), 0.0);
        std::vector<double> level_u_diff2(static_cast<std::size_t>(K), 0.0);
        std::vector<double> level_v_norm2(static_cast<std::size_t>(K), 0.0);
        std::vector<double> level_v_diff2(static_cast<std::size_t>(K), 0.0);

        openlbm::SpectralTransform::TeamScratchLease lease(spec, nthreads);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
        {
            openlbm::SpectralTransform::ScopedWorkerScratch worker_scratch(lease);
            int tid = 0;
            int nthr = 1;
#ifdef _OPENMP
            if (nthreads > 1) {
                tid = omp_get_thread_num();
                nthr = std::max(1, omp_get_num_threads());
            }
#endif
            const int k_base = K / nthr;
            const int k_rem = K % nthr;
            const int k_begin = tid * k_base + std::min(tid, k_rem);
            const int k_count = k_base + (tid < k_rem ? 1 : 0);
            double* u_thr = scratch_a.data() + static_cast<std::size_t>(tid) * n2d;
            double* v_thr = scratch_b.data() + static_cast<std::size_t>(tid) * n2d;

            for (int k = k_begin; k < k_begin + k_count; ++k) {
                const std::size_t spec_off = static_cast<std::size_t>(k) * nmodes;
                const std::size_t grid_off = static_cast<std::size_t>(k) * n2d;
                spec.vordiv_to_uv_2d(vor_s.data() + spec_off, div_s.data() + spec_off, u_thr,
                                     v_thr);
                if (cfg.check_u) {
                    const double* u_raw = bs.u.data() + grid_off;
                    double un2 = 0.0;
                    double ud2 = 0.0;
                    for (std::size_t idx = 0; idx < n2d; ++idx) {
                        const double raw = u_raw[idx];
                        const double diff = u_thr[idx] - raw;
                        un2 += raw * raw;
                        ud2 += diff * diff;
                    }
                    level_u_norm2[static_cast<std::size_t>(k)] = un2;
                    level_u_diff2[static_cast<std::size_t>(k)] = ud2;
                }
                if (cfg.check_v) {
                    const double* v_raw = bs.v.data() + grid_off;
                    double vn2 = 0.0;
                    double vd2 = 0.0;
                    for (std::size_t idx = 0; idx < n2d; ++idx) {
                        const double raw = v_raw[idx];
                        const double diff = v_thr[idx] - raw;
                        vn2 += raw * raw;
                        vd2 += diff * diff;
                    }
                    level_v_norm2[static_cast<std::size_t>(k)] = vn2;
                    level_v_diff2[static_cast<std::size_t>(k)] = vd2;
                }
            }
        }

        if (cfg.check_u) {
            double u_norm2 = 0.0;
            double u_diff2 = 0.0;
            for (int k = 0; k < K; ++k) {
                u_norm2 += level_u_norm2[static_cast<std::size_t>(k)];
                u_diff2 += level_u_diff2[static_cast<std::size_t>(k)];
            }
            if (u_norm2 > 0.0) {
                res.rel_u = std::sqrt(u_diff2) / std::sqrt(u_norm2);
            }
        }
        if (cfg.check_v) {
            double v_norm2 = 0.0;
            double v_diff2 = 0.0;
            for (int k = 0; k < K; ++k) {
                v_norm2 += level_v_norm2[static_cast<std::size_t>(k)];
                v_diff2 += level_v_diff2[static_cast<std::size_t>(k)];
            }
            if (v_norm2 > 0.0) {
                res.rel_v = std::sqrt(v_diff2) / std::sqrt(v_norm2);
            }
        }
    }

    if (cfg.check_T) {
        std::vector<double> t_mean(static_cast<std::size_t>(K), 0.0);
        double t_norm2 = 0.0;
        double t_anom_norm2 = 0.0;
        for (int k = 0; k < K; ++k) {
            const double* t_lev = bs.T.data() + static_cast<std::size_t>(k) * n2d;
            const double t0 = t_lev[0];
            double delta_sum = 0.0;
            double n2 = 0.0;
            for (std::size_t idx = 0; idx < n2d; ++idx) {
                const double val = t_lev[idx];
                delta_sum += (val - t0);
                n2 += val * val;
            }
            const double mean = t0 + delta_sum / static_cast<double>(n2d);
            t_mean[static_cast<std::size_t>(k)] = mean;
            t_norm2 += n2;
            double an2 = 0.0;
            for (std::size_t idx = 0; idx < n2d; ++idx) {
                const double anom = t_lev[idx] - mean;
                an2 += anom * anom;
            }
            t_anom_norm2 += an2;
        }
        const double t_norm = std::sqrt(t_norm2);
        const double t_anom_norm = std::sqrt(t_anom_norm2);
        if (t_anom_norm > 1e-12 * std::max(t_norm, 1.0)) {
            const int nthreads =
                openlbm::SpectralTransform::active_team_size(K, spec.num_threads());
            const std::size_t needed_grid = static_cast<std::size_t>(nthreads) * n2d;
            if (scratch_a.size() < needed_grid) scratch_a.resize(needed_grid);
            if (scratch_b.size() < needed_grid) scratch_b.resize(needed_grid);
            std::vector<double> t_spec_buf(static_cast<std::size_t>(nthreads) * nmodes);
            std::vector<double> level_t_diff2(static_cast<std::size_t>(K), 0.0);

            openlbm::SpectralTransform::TeamScratchLease lease(spec, nthreads);
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
            {
                openlbm::SpectralTransform::ScopedWorkerScratch worker_scratch(lease);
                int tid = 0;
                int nthr = 1;
#ifdef _OPENMP
                if (nthreads > 1) {
                    tid = omp_get_thread_num();
                    nthr = std::max(1, omp_get_num_threads());
                }
#endif
                const int k_base = K / nthr;
                const int k_rem = K % nthr;
                const int k_begin = tid * k_base + std::min(tid, k_rem);
                const int k_count = k_base + (tid < k_rem ? 1 : 0);
                double* t_anom_thr = scratch_a.data() + static_cast<std::size_t>(tid) * n2d;
                double* t_trunc_thr = scratch_b.data() + static_cast<std::size_t>(tid) * n2d;
                double* t_spec_thr = t_spec_buf.data() + static_cast<std::size_t>(tid) * nmodes;

                for (int k = k_begin; k < k_begin + k_count; ++k) {
                    const double* t_lev = bs.T.data() + static_cast<std::size_t>(k) * n2d;
                    const double mean = t_mean[static_cast<std::size_t>(k)];
                    for (std::size_t idx = 0; idx < n2d; ++idx) {
                        t_anom_thr[idx] = t_lev[idx] - mean;
                    }
                    spec.g2s_2d(t_anom_thr, t_spec_thr);
                    spec.s2g_2d(t_spec_thr, t_trunc_thr);
                    double td2 = 0.0;
                    for (std::size_t idx = 0; idx < n2d; ++idx) {
                        const double diff = t_trunc_thr[idx] - t_anom_thr[idx];
                        td2 += diff * diff;
                    }
                    level_t_diff2[static_cast<std::size_t>(k)] = td2;
                }
            }

            double t_diff2 = 0.0;
            for (int k = 0; k < K; ++k) {
                t_diff2 += level_t_diff2[static_cast<std::size_t>(k)];
            }
            res.rel_T = std::sqrt(t_diff2) / t_anom_norm;
        }
    }

    if (cfg.check_ps) {
        if (scratch_a.size() < n2d) scratch_a.resize(n2d);
        const double lp0 = std::log(bs.ps[0]);
        double lp_delta_sum = 0.0;
        double log_ps_norm2 = 0.0;
        for (std::size_t idx = 0; idx < n2d; ++idx) {
            const double lp = std::log(bs.ps[idx]);
            scratch_a[idx] = lp;
            lp_delta_sum += (lp - lp0);
            log_ps_norm2 += lp * lp;
        }
        const double lp_mean = lp0 + lp_delta_sum / static_cast<double>(n2d);
        double pi_anom_norm2 = 0.0;
        for (std::size_t idx = 0; idx < n2d; ++idx) {
            const double anom = scratch_a[idx] - lp_mean;
            scratch_a[idx] = anom;
            pi_anom_norm2 += anom * anom;
        }
        const double log_ps_norm = std::sqrt(log_ps_norm2);
        const double pi_anom_norm = std::sqrt(pi_anom_norm2);
        if (pi_anom_norm > 1e-12 * std::max(log_ps_norm, 1.0)) {
            if (scratch_b.size() < n2d) scratch_b.resize(n2d);
            std::vector<double> pi_anom_s(nmodes);
            spec.g2s_2d(scratch_a.data(), pi_anom_s.data());
            spec.s2g_2d(pi_anom_s.data(), scratch_b.data());
            double pi_diff2 = 0.0;
            for (std::size_t idx = 0; idx < n2d; ++idx) {
                const double diff = scratch_b[idx] - scratch_a[idx];
                pi_diff2 += diff * diff;
            }
            res.rel_ps = std::sqrt(pi_diff2) / pi_anom_norm;
        }
    }

    const double max_rel =
        std::max(std::max(res.rel_u, res.rel_v), std::max(res.rel_T, res.rel_ps));
    res.exceeded = (max_rel > cfg.warn_threshold);
    return res;
}

struct PreparedBasicStateDiagnostics {
    std::vector<double> vor_s;
    std::vector<double> div_s;
    SubtruncationCheckResult subtrunc_res{};
};

PreparedBasicStateDiagnostics
prepare_basic_state_diagnostics(const openlbm::Grid& g, const openlbm::SpectralTransform& spec,
                                openlbm::BasicState& bs, bool truncate_spectral,
                                const SubtruncationCheckConfig* subtrunc_cfg = nullptr) {
    const int K = g.nlev;
    const int nlat = g.nlat;
    const int nlon = g.nlon;
    const std::size_t n2d = static_cast<std::size_t>(nlat) * nlon;

    // Initialize pi from grid-space surface pressure.
    // Opt-in spectral projection uses log(ps) - log(p_ref) so valid positive
    // sub-1 Pa pressures are not clamped to 1 Pa; legacy raw paths retain
    // log(max(ps, 1.0) / p_ref).
    const double log_p_ref = std::log(g.p_ref);
    if (truncate_spectral) {
        for (std::size_t idx = 0; idx < n2d; ++idx) {
            if (!std::isfinite(bs.ps[idx]) || bs.ps[idx] <= 0.0) {
                throw std::invalid_argument(
                    "set_basic_state_grid: ps must be finite and strictly positive");
            }
            const double pi_val = std::log(bs.ps[idx]) - log_p_ref;
            if (!std::isfinite(pi_val)) {
                throw std::invalid_argument(
                    "set_basic_state: derived log-pressure pi must be finite");
            }
            bs.pi[idx] = pi_val;
        }
    } else {
        for (std::size_t idx = 0; idx < n2d; ++idx) {
            const double pi_val = std::log(std::max(bs.ps[idx], 1.0) / g.p_ref);
            if (!std::isfinite(pi_val)) {
                throw std::invalid_argument(
                    "set_basic_state: derived log-pressure pi must be finite");
            }
            bs.pi[idx] = pi_val;
        }
    }

    // Spectral vorticity and divergence
    PreparedBasicStateDiagnostics prep;
    prep.vor_s.resize(static_cast<std::size_t>(K) * g.nmodes);
    prep.div_s.resize(static_cast<std::size_t>(K) * g.nmodes);
    spec.uv_to_vordiv_3d(bs.u.data(), bs.v.data(), prep.vor_s.data(), prep.div_s.data());

    if (subtrunc_cfg != nullptr && !truncate_spectral) {
        prep.subtrunc_res =
            compute_subtruncation_residuals(g, spec, bs, prep.vor_s, prep.div_s, *subtrunc_cfg);
    }

    return prep;
}

void finish_basic_state_diagnostics(const openlbm::Grid& g, const openlbm::SpectralTransform& spec,
                                    openlbm::BasicState& bs, const std::vector<double>& vor_s,
                                    const std::vector<double>& div_s, bool truncate_spectral) {
    const int K = g.nlev;
    const int nlat = g.nlat;
    const int nlon = g.nlon;
    const std::size_t n2d = static_cast<std::size_t>(nlat) * nlon;
    const std::size_t n3d = static_cast<std::size_t>(K) * n2d;
    const double log_p_ref = std::log(g.p_ref);

    std::vector<double> pi_s(static_cast<std::size_t>(g.nmodes));
    spec.g2s_2d(bs.pi.data(), pi_s.data());

    if (truncate_spectral) {
        // Project (u, v), T, and pi onto truncation T so D_b == div(v_b) identically
        spec.vordiv_to_uv_3d(vor_s.data(), div_s.data(), bs.u.data(), bs.v.data());
        validate_finite_array(bs.u.data(), n3d,
                              "set_basic_state_grid: spectrally projected u must be finite");
        validate_finite_array(bs.v.data(), n3d,
                              "set_basic_state_grid: spectrally projected v must be finite");

        std::vector<double> T_s(static_cast<std::size_t>(K) * g.nmodes);
        spec.g2s_3d(bs.T.data(), T_s.data());
        spec.s2g_3d(T_s.data(), bs.T.data());
        validate_finite_array(bs.T.data(), n3d,
                              "set_basic_state_grid: spectrally projected T must be finite");

        spec.s2g_2d(pi_s.data(), bs.pi.data());
        validate_finite_array(bs.pi.data(), n2d,
                              "set_basic_state_grid: spectrally projected pi must be finite");
        for (std::size_t idx = 0; idx < n2d; ++idx) {
            const double log_ps = log_p_ref + bs.pi[idx];
            const double ps_reconstructed = std::exp(log_ps);
            if (!std::isfinite(log_ps) || !std::isfinite(ps_reconstructed) ||
                ps_reconstructed <= 0.0) {
                throw std::invalid_argument("set_basic_state_grid: spectrally projected ps must be "
                                            "finite and strictly positive");
            }
            bs.ps[idx] = ps_reconstructed;
        }
    }

    // Global area-weighted mean T0(k), ps0, and solid-body omega_bar(k)
    double ps_sum = 0.0;
    for (int j = 0; j < nlat; ++j) {
        const double w = g.weights[j] / (2.0 * nlon);
        for (int i = 0; i < nlon; ++i) {
            const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
            ps_sum += w * bs.ps[idx];
        }
    }
    if (!std::isfinite(ps_sum) || ps_sum <= 0.0) {
        throw std::invalid_argument(
            "set_basic_state_grid: derived ps0 must be finite and strictly positive");
    }
    bs.ps0 = ps_sum;

    for (int k = 0; k < K; ++k) {
        double t_sum = 0.0;
        double num = 0.0;
        double den = 0.0;
        for (int j = 0; j < nlat; ++j) {
            const double w = g.weights[j] / (2.0 * nlon);
            const double c = g.coslat[j];
            for (int i = 0; i < nlon; ++i) {
                const std::size_t gidx =
                    static_cast<std::size_t>(k) * n2d + static_cast<std::size_t>(j) * nlon + i;
                t_sum += w * bs.T[gidx];
                num += w * bs.u[gidx] * c;
                den += w * c * c;
            }
        }
        bs.T0[k] = t_sum;
        bs.omega_bar[k] = (den > 0.0) ? (num / (g.radius * den)) : 0.0;
    }

    spec.s2g_3d(vor_s.data(), bs.abs_vor.data());
    spec.s2g_3d(div_s.data(), bs.div.data());

    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < nlat; ++j) {
            const double f = g.coriolis[j];
            for (int i = 0; i < nlon; ++i) {
                const std::size_t gidx =
                    static_cast<std::size_t>(k) * n2d + static_cast<std::size_t>(j) * nlon + i;
                bs.abs_vor[gidx] += f;
            }
        }
    }

    spec.grad_2d(pi_s.data(), bs.dpi_dx.data(), bs.dpi_dy.data());

    // Column-wise v_dot_grad_pi, sigdot_half_tb, omega_over_p
    bs.sigdot_over_sigma = true;
    std::fill(bs.sigdot_half_tb.begin(), bs.sigdot_half_tb.end(), 0.0);
    std::vector<double> DA(static_cast<std::size_t>(K));
    std::vector<double> v_dot_grad_pi(static_cast<std::size_t>(K));
    for (std::size_t idx = 0; idx < n2d; ++idx) {
        const double dpx = bs.dpi_dx[idx];
        const double dpy = bs.dpi_dy[idx];
        double S = 0.0;
        for (int k = 0; k < K; ++k) {
            const std::size_t gidx = static_cast<std::size_t>(k) * n2d + idx;
            const double a = bs.u[gidx] * dpx + bs.v[gidx] * dpy;
            v_dot_grad_pi[k] = a;
            DA[k] = bs.div[gidx] + a;
            S += g.dsigma[k] * DA[k];
        }
        double above = 0.0;
        for (int p = 0; p < K; ++p) {
            const int k = g.top_to_bot[p];
            const std::size_t gidx = static_cast<std::size_t>(k) * n2d + idx;
            const auto& layer = g.mass_flux_tb[p];
            const double wd = layer.omega_weight * above + g.alpha_tb[p] * DA[k];
            bs.omega_over_p[gidx] =
                g.uses_as() ? g.pressure_factor(k) * v_dot_grad_pi[k] - wd : v_dot_grad_pi[k] - wd;
            above = layer.advance(above, DA[k]);
            if (p + 1 < K) {
                bs.sigdot_half_tb[static_cast<std::size_t>(p + 1) * n2d + idx] = S - above;
            }
        }
    }
}

void compute_basic_state_diagnostics(const openlbm::Grid& g, const openlbm::SpectralTransform& spec,
                                     openlbm::BasicState& bs, bool truncate_spectral = false,
                                     const SubtruncationCheckConfig* subtrunc_cfg = nullptr,
                                     SubtruncationCheckResult* subtrunc_out = nullptr) {
    if (bs.is_rest) {
        if (!std::isfinite(bs.ps0) || bs.ps0 <= 0.0) {
            throw std::invalid_argument(
                "set_basic_state_rest: derived ps0 must be finite and strictly positive");
        }
        return;
    }

    auto prep = prepare_basic_state_diagnostics(g, spec, bs, truncate_spectral, subtrunc_cfg);
    if (subtrunc_cfg != nullptr && !truncate_spectral) {
        if (subtrunc_out != nullptr) {
            *subtrunc_out = prep.subtrunc_res;
        }
        if (prep.subtrunc_res.exceeded && subtrunc_cfg->abort_on_exceed) {
            return;
        }
    }

    finish_basic_state_diagnostics(g, spec, bs, prep.vor_s, prep.div_s, truncate_spectral);
}

void fill_temperature_from_profile(const openlbm::Grid& g, openlbm::BasicState& bs,
                                   const std::vector<double>& T0) {
    const std::size_t n2d = static_cast<std::size_t>(g.nlat) * g.nlon;
    for (int k = 0; k < g.nlev; ++k) {
        std::fill(bs.T.begin() + static_cast<std::size_t>(k) * n2d,
                  bs.T.begin() + static_cast<std::size_t>(k + 1) * n2d,
                  T0[static_cast<std::size_t>(k)]);
    }
}

std::unique_ptr<openlbm::BasicState> build_grid_basic_state(const openlbm::Grid& g, const double* u,
                                                            const double* v, const double* T,
                                                            const double* ps) {
    const std::size_t n2d = static_cast<std::size_t>(g.nlat) * static_cast<std::size_t>(g.nlon);
    const std::size_t n3d = static_cast<std::size_t>(g.nlev) * n2d;

    validate_finite_array(u, n3d, "set_basic_state_grid: u contains non-finite value");
    validate_finite_array(v, n3d, "set_basic_state_grid: v contains non-finite value");
    validate_finite_array(T, n3d, "set_basic_state_grid: T contains non-finite value");
    validate_finite_array(ps, n2d, "set_basic_state_grid: ps must be finite and strictly positive",
                          true);

    auto candidate_bs = std::make_unique<openlbm::BasicState>();
    candidate_bs->allocate_3d(g);
    candidate_bs->is_rest = false;
    if (u)
        std::copy(u, u + n3d, candidate_bs->u.begin());
    else
        std::fill(candidate_bs->u.begin(), candidate_bs->u.end(), 0.0);

    if (v)
        std::copy(v, v + n3d, candidate_bs->v.begin());
    else
        std::fill(candidate_bs->v.begin(), candidate_bs->v.end(), 0.0);

    if (T) {
        std::copy(T, T + n3d, candidate_bs->T.begin());
    } else {
        fill_temperature_from_profile(g, *candidate_bs,
                                      openlbm::default_temperature_profile(g.sigma));
    }

    if (ps)
        std::copy(ps, ps + n2d, candidate_bs->ps.begin());
    else
        std::fill(candidate_bs->ps.begin(), candidate_bs->ps.end(), g.p_ref);

    return candidate_bs;
}

void commit_prepared_basic_state(OpenLBMHandle* h,
                                 std::unique_ptr<openlbm::BasicState> candidate_bs) {
    auto bind_state = [&](openlbm::LinearOperator& op) {
        if (h->transient_only) {
            op.set_basic_state_for_transient(*candidate_bs);
        } else {
            op.set_basic_state(*candidate_bs);
        }
    };
    if (!h->op) {
        auto candidate_op = std::make_unique<openlbm::LinearOperator>(h->grid, *h->spec, h->cfg);
        bind_state(*candidate_op);
        if (!candidate_bs->is_rest) {
            candidate_bs->release_3d_buffers();
        }
        h->bs = std::move(candidate_bs);
        h->op = std::move(candidate_op);
        return;
    }

    // Rebind existing LinearOperator transactionally; strong exception safety guarantees
    // h->op and h->bs remain intact on failure.
    bind_state(*h->op);
    if (!candidate_bs->is_rest) {
        candidate_bs->release_3d_buffers();
    }
    h->bs = std::move(candidate_bs);
}

void commit_basic_state(OpenLBMHandle* h, std::unique_ptr<openlbm::BasicState> candidate_bs,
                        bool truncate_spectral = false) {
    compute_basic_state_diagnostics(h->grid, *h->spec, *candidate_bs, truncate_spectral);
    commit_prepared_basic_state(h, std::move(candidate_bs));
}

template <typename SpectralFn>
int run_grid_spectral_pipeline(const OpenLBMHandle* h, const double* f_vor, const double* f_div,
                               const double* f_T, const double* f_ps, int f_ps_is_pa, double* out_u,
                               double* out_v, double* out_vor, double* out_div, double* out_T,
                               double* out_ps, SpectralFn&& spectral_fn) noexcept {
    return guard_call(h, [&]() -> int {
        const std::size_t state_size = static_cast<std::size_t>(h->grid.state_size);
        std::vector<double> f_spec(state_size, 0.0);
        std::vector<double> x_spec(state_size, 0.0);
        int rc = openlbm_state_grid_to_spec(h, f_vor, f_div, f_T, f_ps, f_ps_is_pa, f_spec.data());
        if (rc != 0) return rc;
        rc = spectral_fn(f_spec.data(), x_spec.data());
        if (rc != 0) return rc;
        return openlbm_state_spec_to_grid(h, x_spec.data(), out_u, out_v, out_vor, out_div, out_T,
                                          out_ps);
    });
}

template <typename T>
constexpr bool has_v2_field(std::size_t struct_size, std::size_t field_offset) noexcept {
    return struct_size >= field_offset + sizeof(T);
}

template <typename ConfigT>
void assign_default_core_config(ConfigT* cfg, int truncation, int nlev) noexcept {
    cfg->truncation = truncation;
    cfg->nlat = 0;
    cfg->nlon = 0;
    cfg->nlev = nlev;
    cfg->sigma = nullptr;
    cfg->radius = 6.371e6;
    cfg->omega = 7.292115e-5;
    cfg->gravity = 9.80665;
    cfg->r_gas = 287.05;
    cfg->cp = 1004.64;
    cfg->p_ref = 100000.0;
    cfg->hdiff_order = 2;
    cfg->hdiff_efold_sec = 86400.0;
    cfg->rayleigh_vor = nullptr;
    cfg->rayleigh_div = nullptr;
    cfg->newtonian_T = nullptr;
    cfg->pi_damping = 0.0;
    cfg->num_threads = 0;
}

int run_solve_steady_spec(const OpenLBMHandle* h, const double* f_spec, double* x_spec, double tol,
                          int max_iter, int restart, int solver_type, int residual_norm,
                          OpenLBMSolveInfoEx* out_full_info) noexcept {
    if (!h || !f_spec || !x_spec) return set_err(h, "null pointer");
    if (h->transient_only) return set_err(h, "steady solve unavailable on a transient-only handle");
    return guard_call(h, [&]() -> int {
        if (!h->op) return set_err(h, "solve_steady_spec: operator not initialized");
        if (solver_type != OPENLBM_SOLVER_GMRES && solver_type != OPENLBM_SOLVER_BICGSTAB &&
            solver_type != OPENLBM_SOLVER_GMRES_LOWMEM && solver_type != OPENLBM_SOLVER_GCRODR) {
            throw std::invalid_argument(
                "solver_type must be OPENLBM_SOLVER_GMRES (0), OPENLBM_SOLVER_BICGSTAB (1), "
                "OPENLBM_SOLVER_GMRES_LOWMEM (2), or OPENLBM_SOLVER_GCRODR (3)");
        }
        OpenLBMSolveInfoEx full_info{
            sizeof(OpenLBMSolveInfoEx), 0, 0, 0, 0.0, 0.0, 0.0, 0, 0.0, 0.0};
        if (solver_type == OPENLBM_SOLVER_BICGSTAB) {
            openlbm::solve_bicgstab_ex(h->grid, *h->op, f_spec, x_spec, tol, max_iter, &full_info,
                                       residual_norm);
        } else if (solver_type == OPENLBM_SOLVER_GMRES_LOWMEM) {
            openlbm::solve_gmres_lowmem_ex(h->grid, *h->op, f_spec, x_spec, tol, max_iter, restart,
                                           &full_info, residual_norm);
        } else if (solver_type == OPENLBM_SOLVER_GCRODR) {
            openlbm::solve_gcrodr_ex(h->grid, *h->op, f_spec, x_spec, tol, max_iter, restart,
                                     &full_info, residual_norm);
        } else {
            openlbm::solve_gmres_ex(h->grid, *h->op, f_spec, x_spec, tol, max_iter, restart,
                                    &full_info, residual_norm);
        }
        if (out_full_info) {
            *out_full_info = full_info;
        }
        return 0;
    });
}

int run_integrate_spec(const OpenLBMHandle* h, const double* x0_spec, const double* f_spec,
                       double dt, int nsteps, int scheme, double* x_out_spec,
                       OpenLBMSolveInfoEx* out_full_info) noexcept {
    if (!h || !x_out_spec) return set_err(h, "null pointer");
    return guard_call(h, [&]() -> int {
        if (!h->op) return set_err(h, "integrate_spec: operator not initialized");
        OpenLBMSolveInfoEx full_info{
            sizeof(OpenLBMSolveInfoEx), 0, 0, 0, 0.0, 0.0, 0.0, 0, 0.0, 0.0};
        openlbm::integrate_time_ex(h->grid, *h->op, x0_spec, f_spec, dt, nsteps, scheme, x_out_spec,
                                   out_full_info ? &full_info : nullptr);
        if (out_full_info) {
            *out_full_info = full_info;
        }
        return 0;
    });
}

} // namespace

extern "C" {

static_assert(sizeof(void*) != 8 || sizeof(int) != 4 || sizeof(double) != 8 ||
                  sizeof(OpenLBMConfig) == 128,
              "OpenLBMConfig v0.1 ABI size must remain 128 bytes on LP64");

static_assert(sizeof(void*) != 8 || sizeof(int) != 4 || sizeof(double) != 8 ||
                  (sizeof(OpenLBMConfigV2) == 176 && offsetof(OpenLBMConfigV2, sigma_half) == 144 &&
                   offsetof(OpenLBMConfigV2, vertical_scheme) == 152 &&
                   offsetof(OpenLBMConfigV2, allow_aliased_grid) == 156 &&
                   offsetof(OpenLBMConfigV2, hdiff_momentum_mode) == 160 &&
                   offsetof(OpenLBMConfigV2, grid_sizing_mode) == 168),
              "OpenLBMConfigV2 unified layout must remain 176 bytes with coordinated extension "
              "offsets on 64-bit platforms");

void openlbm_default_config(OpenLBMConfig* cfg, int truncation, int nlev) {
    if (!cfg) return;
    *cfg = OpenLBMConfig{};
    assign_default_core_config(cfg, truncation, nlev);
}

int openlbm_default_config_v2(OpenLBMConfigV2* cfg, size_t struct_size, int truncation, int nlev) {
    clear_create_error();
    if (!cfg) {
        set_create_error("null config");
        return -1;
    }
    if (struct_size < OPENLBM_CONFIG_V2_MIN_SIZE) {
        set_create_error("invalid config struct_size");
        return -1;
    }
    std::memset(cfg, 0, struct_size);
    cfg->struct_size = struct_size;
    cfg->abi_version = OPENLBM_CONFIG_V2_ABI_VERSION;
    assign_default_core_config(cfg, truncation, nlev);
    if (has_v2_field<const double*>(struct_size, offsetof(OpenLBMConfigV2, sigma_half))) {
        cfg->sigma_half = nullptr;
    }
    if (has_v2_field<int>(struct_size, offsetof(OpenLBMConfigV2, vertical_scheme))) {
        cfg->vertical_scheme = OPENLBM_VERTICAL_SIMMONS_BURRIDGE;
    }
    if (has_v2_field<int>(struct_size, offsetof(OpenLBMConfigV2, allow_aliased_grid))) {
        cfg->allow_aliased_grid = 0;
    }
    if (has_v2_field<int>(struct_size, offsetof(OpenLBMConfigV2, hdiff_momentum_mode))) {
        cfg->hdiff_momentum_mode = OPENLBM_HDIFF_MOMENTUM_SHIFTED;
    }
    if (has_v2_field<int>(struct_size, offsetof(OpenLBMConfigV2, grid_sizing_mode))) {
        cfg->grid_sizing_mode = OPENLBM_GRID_SIZING_SMOOTH;
    }
    return 0;
}

static OpenLBMHandle* create_v2_impl(const OpenLBMConfigV2* cfg_in, bool transient_only) {
    clear_create_error();
    if (!cfg_in) {
        set_create_error("null config");
        return nullptr;
    }
    if (cfg_in->struct_size < OPENLBM_CONFIG_V2_MIN_SIZE) {
        set_create_error("invalid config struct_size");
        return nullptr;
    }
    if (cfg_in->abi_version != OPENLBM_CONFIG_V2_ABI_VERSION) {
        set_create_error("unsupported config abi_version");
        return nullptr;
    }
    if (cfg_in->struct_size > sizeof(OpenLBMConfigV2)) {
        const auto* raw = reinterpret_cast<const unsigned char*>(cfg_in);
        for (std::size_t i = sizeof(OpenLBMConfigV2); i < cfg_in->struct_size; ++i) {
            if (raw[i] != 0) {
                set_create_error("unsupported non-zero trailing fields in OpenLBMConfigV2");
                return nullptr;
            }
        }
    }
    if (cfg_in->num_threads < 0) {
        set_create_error("num_threads must be >= 0");
        return nullptr;
    }
    const double* sigma_half_ptr =
        has_v2_field<const double*>(cfg_in->struct_size, offsetof(OpenLBMConfigV2, sigma_half))
            ? cfg_in->sigma_half
            : nullptr;
    const int vertical_scheme_val =
        has_v2_field<int>(cfg_in->struct_size, offsetof(OpenLBMConfigV2, vertical_scheme))
            ? cfg_in->vertical_scheme
            : OPENLBM_VERTICAL_SIMMONS_BURRIDGE;
    const int allow_aliased_grid_val =
        has_v2_field<int>(cfg_in->struct_size, offsetof(OpenLBMConfigV2, allow_aliased_grid))
            ? cfg_in->allow_aliased_grid
            : 0;
    const int hdiff_momentum_mode_val =
        has_v2_field<int>(cfg_in->struct_size, offsetof(OpenLBMConfigV2, hdiff_momentum_mode))
            ? cfg_in->hdiff_momentum_mode
            : OPENLBM_HDIFF_MOMENTUM_LEGACY;
    const int grid_sizing_mode_val =
        has_v2_field<int>(cfg_in->struct_size, offsetof(OpenLBMConfigV2, grid_sizing_mode))
            ? cfg_in->grid_sizing_mode
            : OPENLBM_GRID_SIZING_LEGACY_POW2;
    try {
        if (allow_aliased_grid_val != 0 && allow_aliased_grid_val != 1) {
            throw std::invalid_argument("allow_aliased_grid must be 0 or 1");
        }
        if (hdiff_momentum_mode_val != OPENLBM_HDIFF_MOMENTUM_SHIFTED &&
            hdiff_momentum_mode_val != OPENLBM_HDIFF_MOMENTUM_LEGACY &&
            hdiff_momentum_mode_val != OPENLBM_HDIFF_MOMENTUM_HISTORICAL_SHIFTED) {
            throw std::invalid_argument(
                "hdiff_momentum_mode must be OPENLBM_HDIFF_MOMENTUM_SHIFTED (0), "
                "OPENLBM_HDIFF_MOMENTUM_LEGACY (1), or "
                "OPENLBM_HDIFF_MOMENTUM_HISTORICAL_SHIFTED (2)");
        }
        if (grid_sizing_mode_val != OPENLBM_GRID_SIZING_SMOOTH &&
            grid_sizing_mode_val != OPENLBM_GRID_SIZING_LEGACY_POW2) {
            throw std::invalid_argument(
                "grid_sizing_mode must be OPENLBM_GRID_SIZING_SMOOTH (0) or "
                "OPENLBM_GRID_SIZING_LEGACY_POW2 (1)");
        }
        const auto grid_sizing_mode = static_cast<openlbm::GridSizingMode>(grid_sizing_mode_val);
        (void)openlbm::validate_grid_dimensions(cfg_in->truncation, cfg_in->nlat, cfg_in->nlon,
                                                cfg_in->nlev, grid_sizing_mode);
        auto h = std::make_unique<OpenLBMHandle>();
        h->transient_only = transient_only;
        h->error_table.reset(new openlbm::detail::ErrorTable());
        h->cfg = openlbm::Config::make_default(cfg_in->truncation, cfg_in->nlev);
        h->cfg.nlat = cfg_in->nlat;
        h->cfg.nlon = cfg_in->nlon;
        h->cfg.grid_sizing_mode = grid_sizing_mode;
        if (cfg_in->sigma) {
            h->cfg.sigma.assign(cfg_in->sigma, cfg_in->sigma + cfg_in->nlev);
        }
        h->cfg.radius = cfg_in->radius;
        h->cfg.omega = cfg_in->omega;
        h->cfg.gravity = cfg_in->gravity;
        h->cfg.r_gas = cfg_in->r_gas;
        h->cfg.cp = cfg_in->cp;
        h->cfg.p_ref = cfg_in->p_ref;
        h->cfg.hdiff_order = cfg_in->hdiff_order;
        h->cfg.hdiff_efold_sec = cfg_in->hdiff_efold_sec;
        h->cfg.hdiff_momentum_mode = hdiff_momentum_mode_val;
        h->cfg.pi_damping = cfg_in->pi_damping;
        h->cfg.num_threads = cfg_in->num_threads;
        if (vertical_scheme_val != OPENLBM_VERTICAL_SIMMONS_BURRIDGE &&
            vertical_scheme_val != OPENLBM_VERTICAL_LEGACY_MIDPOINT &&
            vertical_scheme_val != OPENLBM_VERTICAL_ARAKAWA_SUAREZ) {
            throw std::invalid_argument("invalid vertical_scheme");
        }
        h->cfg.vertical_scheme = static_cast<openlbm::VerticalScheme>(vertical_scheme_val);
        if (sigma_half_ptr) {
            h->cfg.sigma_half.assign(sigma_half_ptr, sigma_half_ptr + cfg_in->nlev + 1);
        }

        if (h->cfg.num_threads > 0) {
            const int thread_cap = openlbm::detail::omp_thread_cap();
            h->cfg.num_threads = std::clamp(h->cfg.num_threads, 1, thread_cap);
        }

        h->grid =
            openlbm::Grid::create(h->cfg.truncation, h->cfg.nlat, h->cfg.nlon, h->cfg.nlev,
                                  cfg_in->sigma ? h->cfg.sigma.data() : nullptr, h->cfg.radius,
                                  h->cfg.omega, h->cfg.gravity, h->cfg.r_gas, h->cfg.cp,
                                  h->cfg.p_ref, sigma_half_ptr ? h->cfg.sigma_half.data() : nullptr,
                                  h->cfg.vertical_scheme, h->cfg.grid_sizing_mode);
        if (cfg_in->sigma) {
            h->cfg.sigma = h->grid.sigma;
            h->cfg.populate_default_damping();
        }
        if (cfg_in->rayleigh_vor) {
            h->cfg.rayleigh_vor.assign(cfg_in->rayleigh_vor, cfg_in->rayleigh_vor + h->grid.nlev);
        }
        if (cfg_in->rayleigh_div) {
            h->cfg.rayleigh_div.assign(cfg_in->rayleigh_div, cfg_in->rayleigh_div + h->grid.nlev);
        }
        if (cfg_in->newtonian_T) {
            h->cfg.newtonian_T.assign(cfg_in->newtonian_T, cfg_in->newtonian_T + h->grid.nlev);
        }
        h->spec = std::make_unique<openlbm::SpectralTransform>(h->grid, h->cfg.num_threads);

        if (openlbm_set_basic_state_rest(h.get(), nullptr, h->cfg.p_ref) != 0) {
            set_create_error(openlbm_last_error(h.get()));
            return nullptr;
        }
        return h.release();
    } catch (const std::exception& e) {
        set_create_error(e.what());
        return nullptr;
    } catch (...) {
        set_create_error("unknown error");
        return nullptr;
    }
}

OpenLBMHandle* openlbm_create_v2(const OpenLBMConfigV2* cfg_in) {
    return create_v2_impl(cfg_in, false);
}

OpenLBMHandle* openlbm_create_v2_transient(const OpenLBMConfigV2* cfg_in) {
    return create_v2_impl(cfg_in, true);
}

OpenLBMHandle* openlbm_create(const OpenLBMConfig* cfg_in) {
    clear_create_error();
    if (!cfg_in) {
        set_create_error("null config");
        return nullptr;
    }
    OpenLBMConfigV2 v2{};
    v2.struct_size = sizeof(OpenLBMConfigV2);
    v2.abi_version = OPENLBM_CONFIG_V2_ABI_VERSION;
    v2.truncation = cfg_in->truncation;
    v2.nlat = cfg_in->nlat;
    v2.nlon = cfg_in->nlon;
    v2.nlev = cfg_in->nlev;
    v2.sigma = cfg_in->sigma;
    v2.radius = cfg_in->radius;
    v2.omega = cfg_in->omega;
    v2.gravity = cfg_in->gravity;
    v2.r_gas = cfg_in->r_gas;
    v2.cp = cfg_in->cp;
    v2.p_ref = cfg_in->p_ref;
    v2.hdiff_order = cfg_in->hdiff_order;
    v2.hdiff_efold_sec = cfg_in->hdiff_efold_sec;
    v2.rayleigh_vor = cfg_in->rayleigh_vor;
    v2.rayleigh_div = cfg_in->rayleigh_div;
    v2.newtonian_T = cfg_in->newtonian_T;
    v2.pi_damping = cfg_in->pi_damping;
    v2.num_threads = cfg_in->num_threads;
    v2.sigma_half = nullptr;
    v2.vertical_scheme = OPENLBM_VERTICAL_LEGACY_MIDPOINT;
    v2.allow_aliased_grid = 0; // Reserved deprecated ABI slot (no runtime effect)
    v2.hdiff_momentum_mode = OPENLBM_HDIFF_MOMENTUM_LEGACY;
    v2._reserved_grid_sizing_pad = 0;
    v2.grid_sizing_mode = OPENLBM_GRID_SIZING_LEGACY_POW2;
    return openlbm_create_v2(&v2);
}

void openlbm_destroy(OpenLBMHandle* handle) {
    if (handle) {
        clear_err(handle);
        delete handle;
    }
}

const char* openlbm_last_error(const OpenLBMHandle* handle) {
    if (!handle) {
        return (g_create_error[0] != '\0') ? g_create_error : "null handle";
    }
    if (!handle->error_table) return "";
    auto& tbl = *handle->error_table;
    auto& reg = thread_error_registry();
    const bool check_map =
        tbl.active_count.load(std::memory_order_acquire) > 0 && !reg.tables_with_errors.empty();
    const bool check_fb = tbl.fallback_count.load(std::memory_order_acquire) > 0;
    if (!check_map && !check_fb) {
        return "";
    }
    std::lock_guard<std::mutex> lock(tbl.mutex);
    if (check_fb) {
        for (const auto& slot : tbl.fallback_slots) {
            if (slot.thread_id == reg.thread_id) {
                std::memcpy(reg.fallback_snapshot, slot.msg, sizeof(reg.fallback_snapshot));
                reg.fallback_snapshot[sizeof(reg.fallback_snapshot) - 1] = '\0';
                return reg.fallback_snapshot;
            }
        }
    }
    if (check_map) {
        const auto it = tbl.by_thread.find(reg.thread_id);
        if (it != tbl.by_thread.end()) {
            return it->second.c_str();
        }
    }
    return "";
}

#if defined(__has_include)
#if __has_include("openlbm_version.hpp")
#include "openlbm_version.hpp"
#endif
#endif

#ifndef OPENLBM_VERSION
#define OPENLBM_VERSION "0.0.0+unknown"
#endif

const char* openlbm_version(void) {
    return OPENLBM_VERSION;
}

int openlbm_avx2_analysis_panels_enabled(void) {
    return openlbm::detail::use_avx2_fma_analysis_panels() ? 1 : 0;
}

int openlbm_avx2_analysis_packed_enabled(void) {
    return openlbm::detail::use_avx2_fma_analysis_packed() ? 1 : 0;
}

size_t openlbm_memory_bytes(const OpenLBMHandle* handle) {
    if (!handle) {
        set_create_error("null handle");
        return 0;
    }
    // Account for the handle and its fixed heap ErrorTable (dynamic per-thread
    // error-map entries are transient and remain approximate).
    return sizeof(OpenLBMHandle) + (handle->error_table ? sizeof(openlbm::detail::ErrorTable) : 0) +
           handle->grid.memory_bytes() + (handle->spec ? handle->spec->memory_bytes() : 0) +
           (handle->bs ? handle->bs->memory_bytes() : 0) +
           (handle->op ? handle->op->memory_bytes() : 0);
}

int openlbm_set_precond_max_bytes(OpenLBMHandle* h, size_t max_bytes) {
    return guard_call(h, [&]() -> int {
        const std::size_t resolved =
            (max_bytes > 0) ? max_bytes : openlbm::Config::kDefaultPrecondMaxBytes;
        if (resolved == h->cfg.precond_max_bytes) {
            return 0;
        }
        if (h->op) {
            h->op->set_precond_max_bytes(resolved);
        }
        // Strong exception safety: commit cfg budget only after operator rebuild succeeds.
        h->cfg.precond_max_bytes = resolved;
        return 0;
    });
}

size_t openlbm_get_precond_max_bytes(const OpenLBMHandle* h) {
    if (!h) {
        set_create_error("null handle");
        return 0;
    }
    return h->cfg.precond_max_bytes;
}

int openlbm_get_truncation(const OpenLBMHandle* h) {
    if (!h) {
        set_create_error("null handle");
        return 0;
    }
    return h->grid.T;
}
int openlbm_get_nlat(const OpenLBMHandle* h) {
    if (!h) {
        set_create_error("null handle");
        return 0;
    }
    return h->grid.nlat;
}
int openlbm_get_nlon(const OpenLBMHandle* h) {
    if (!h) {
        set_create_error("null handle");
        return 0;
    }
    return h->grid.nlon;
}
int openlbm_get_nlev(const OpenLBMHandle* h) {
    if (!h) {
        set_create_error("null handle");
        return 0;
    }
    return h->grid.nlev;
}
int openlbm_get_nmodes(const OpenLBMHandle* h) {
    if (!h) {
        set_create_error("null handle");
        return 0;
    }
    return h->grid.nmodes;
}
int openlbm_get_state_size(const OpenLBMHandle* h) {
    if (!h) {
        set_create_error("null handle");
        return 0;
    }
    return h->grid.state_size;
}

int openlbm_is_grid_quadratic(const OpenLBMHandle* h) {
    if (!h) {
        set_create_error("null handle");
        return 0;
    }
    const std::int64_t quad_min = 3LL * static_cast<std::int64_t>(h->grid.T) + 1LL;
    const std::int64_t nlon = static_cast<std::int64_t>(h->grid.nlon);
    const std::int64_t nlat = static_cast<std::int64_t>(h->grid.nlat);
    return (nlon >= quad_min && 2LL * nlat >= quad_min) ? 1 : 0;
}

int openlbm_get_grid(const OpenLBMHandle* h, double* lat_deg, double* lon_deg,
                     double* gauss_weights, double* sigma) {
    if (!h) return set_err(h, "null handle");
    clear_err(h);
    if (lat_deg) std::copy(h->grid.lat_deg.begin(), h->grid.lat_deg.end(), lat_deg);
    if (lon_deg) std::copy(h->grid.lon_deg.begin(), h->grid.lon_deg.end(), lon_deg);
    if (gauss_weights) std::copy(h->grid.weights.begin(), h->grid.weights.end(), gauss_weights);
    if (sigma) std::copy(h->grid.sigma.begin(), h->grid.sigma.end(), sigma);
    return 0;
}

int openlbm_get_vertical_grid(const OpenLBMHandle* h, double* sigma_half, double* dsigma,
                              double* hydro_G, double* omega_W) {
    if (!h) return set_err(h, "null handle");
    clear_err(h);
    if (sigma_half) std::copy(h->grid.sigma_half.begin(), h->grid.sigma_half.end(), sigma_half);
    if (dsigma) std::copy(h->grid.dsigma.begin(), h->grid.dsigma.end(), dsigma);
    if (hydro_G) std::copy(h->grid.hydro_G.begin(), h->grid.hydro_G.end(), hydro_G);
    if (omega_W) std::copy(h->grid.omega_W.begin(), h->grid.omega_W.end(), omega_W);
    return 0;
}

int openlbm_get_num_threads(const OpenLBMHandle* h) {
    if (!h) {
        set_create_error("null handle");
        return 0;
    }
    return openlbm::detail::omp_capped_team_size(h->cfg.num_threads);
}

int openlbm_get_hdiff_momentum_mode(const OpenLBMHandle* h) {
    if (!h) return set_err(h, "null handle");
    return h->cfg.hdiff_momentum_mode;
}

int openlbm_get_grid_sizing_mode(const OpenLBMHandle* h) {
    if (!h) return set_err(h, "null handle");
    return static_cast<int>(h->cfg.grid_sizing_mode);
}

int openlbm_get_damping_profiles(const OpenLBMHandle* h, double* rayleigh_vor, double* rayleigh_div,
                                 double* newtonian_T) {
    if (!h) return set_err(h, "null handle");
    clear_err(h);
    if (rayleigh_vor)
        std::copy(h->cfg.rayleigh_vor.begin(), h->cfg.rayleigh_vor.end(), rayleigh_vor);
    if (rayleigh_div)
        std::copy(h->cfg.rayleigh_div.begin(), h->cfg.rayleigh_div.end(), rayleigh_div);
    if (newtonian_T) std::copy(h->cfg.newtonian_T.begin(), h->cfg.newtonian_T.end(), newtonian_T);
    return 0;
}

int openlbm_get_config_v2(const OpenLBMHandle* h, OpenLBMConfigV2* out_cfg) {
    if (!h) return set_err(h, "null handle");
    if (!out_cfg) return set_err(h, "openlbm_get_config_v2: null out_cfg");
    if (out_cfg->struct_size < OPENLBM_CONFIG_V2_MIN_SIZE) {
        return set_err(
            h, "openlbm_get_config_v2: out_cfg->struct_size must be >= OPENLBM_CONFIG_V2_MIN_SIZE");
    }
    clear_err(h);
    const std::size_t caller_size = out_cfg->struct_size;
    const std::size_t copy_size = std::min(caller_size, sizeof(OpenLBMConfigV2));
    OpenLBMConfigV2 tmp{};
    tmp.struct_size = copy_size;
    tmp.abi_version = OPENLBM_CONFIG_V2_ABI_VERSION;
    tmp.truncation = h->grid.T;
    tmp.nlat = h->grid.nlat;
    tmp.nlon = h->grid.nlon;
    tmp.nlev = h->grid.nlev;
    tmp.sigma = nullptr;
    tmp.radius = h->cfg.radius;
    tmp.omega = h->cfg.omega;
    tmp.gravity = h->cfg.gravity;
    tmp.r_gas = h->cfg.r_gas;
    tmp.cp = h->cfg.cp;
    tmp.p_ref = h->cfg.p_ref;
    tmp.hdiff_order = h->cfg.hdiff_order;
    tmp.hdiff_efold_sec = h->cfg.hdiff_efold_sec;
    tmp.rayleigh_vor = nullptr;
    tmp.rayleigh_div = nullptr;
    tmp.newtonian_T = nullptr;
    tmp.pi_damping = h->cfg.pi_damping;
    tmp.num_threads = openlbm::detail::omp_capped_team_size(h->cfg.num_threads);
    tmp.sigma_half = nullptr;
    tmp.vertical_scheme = static_cast<int>(h->cfg.vertical_scheme);
    tmp.allow_aliased_grid = 0;
    tmp.hdiff_momentum_mode = h->cfg.hdiff_momentum_mode;
    tmp._reserved_grid_sizing_pad = 0;
    tmp.grid_sizing_mode = static_cast<int>(h->cfg.grid_sizing_mode);
    std::memset(out_cfg, 0, caller_size);
    std::memcpy(out_cfg, &tmp, copy_size);
    return 0;
}

int openlbm_is_transient_only(const OpenLBMHandle* h) {
    if (!h) return set_err(h, "null handle");
    return h->transient_only ? 1 : 0;
}

int openlbm_is_basic_state_rest(const OpenLBMHandle* h) {
    if (!h) return set_err(h, "null handle");
    if (!h->bs) return set_err(h, "is_basic_state_rest: basic state not initialized");
    return h->bs->is_rest ? 1 : 0;
}

int openlbm_experimental_weak_ft_damping_profiles(int nlev, const double* sigma,
                                                  double* rayleigh_vor, double* rayleigh_div,
                                                  double* newtonian_T, double* hdiff_efold_sec) {
    clear_create_error();
    if (nlev <= 0 || nlev > openlbm::kMaxNlev) {
        set_create_error("experimental_weak_ft_damping_profiles: nlev out of valid range");
        return -1;
    }
    try {
        std::vector<double> sig_vec =
            sigma ? std::vector<double>(sigma, sigma + nlev) : openlbm::default_sigma_levels(nlev);
        std::vector<double> r_vor, r_div, n_T;
        double efold = 0.0;
        openlbm::fill_experimental_weak_ft_damping_profiles(sig_vec, r_vor, r_div, n_T, efold);
        if (rayleigh_vor) std::copy(r_vor.begin(), r_vor.end(), rayleigh_vor);
        if (rayleigh_div) std::copy(r_div.begin(), r_div.end(), rayleigh_div);
        if (newtonian_T) std::copy(n_T.begin(), n_T.end(), newtonian_T);
        if (hdiff_efold_sec) *hdiff_efold_sec = efold;
        return 0;
    } catch (const std::exception& e) {
        set_create_error(e.what());
        return -1;
    } catch (...) {
        set_create_error("unknown C++ exception");
        return -1;
    }
}

int openlbm_set_basic_state_rest(OpenLBMHandle* h, const double* T0_profile, double ps0) {
    return guard_call(h, [&]() -> int {
        const auto& g = h->grid;
        if (!std::isfinite(ps0)) {
            throw std::invalid_argument("set_basic_state_rest: ps0 must be finite");
        }
        validate_finite_array(T0_profile, static_cast<std::size_t>(g.nlev),
                              "set_basic_state_rest: T0_profile entries must be finite");

        auto candidate_bs = std::make_unique<openlbm::BasicState>();
        candidate_bs->allocate_rest(g);
        candidate_bs->is_rest = true;
        candidate_bs->ps0 = (ps0 > 0.0) ? ps0 : g.p_ref;
        if (T0_profile) {
            candidate_bs->T0.assign(T0_profile, T0_profile + g.nlev);
        } else {
            candidate_bs->T0 = openlbm::default_temperature_profile(g.sigma);
        }

        commit_basic_state(h, std::move(candidate_bs));
        return 0;
    });
}

int openlbm_set_basic_state_grid_ex(OpenLBMHandle* h, const double* u, const double* v,
                                    const double* T, const double* ps, int truncate_spectral) {
    return guard_call(h, [&]() -> int {
        auto candidate_bs = build_grid_basic_state(h->grid, u, v, T, ps);
        commit_basic_state(h, std::move(candidate_bs), truncate_spectral != 0);
        return 0;
    });
}

int openlbm_set_basic_state_grid_checked(OpenLBMHandle* h, const double* u, const double* v,
                                         const double* T, const double* ps, double warn_threshold,
                                         int abort_on_exceed, double* out_residuals,
                                         int* out_exceeded) {
    return guard_call(h, [&]() -> int {
        if (!std::isfinite(warn_threshold) || warn_threshold < 0.0) {
            throw std::invalid_argument(
                "set_basic_state_grid_checked: warn_threshold must be finite and non-negative");
        }
        if (out_residuals) {
            out_residuals[0] = 0.0;
            out_residuals[1] = 0.0;
            out_residuals[2] = 0.0;
            out_residuals[3] = 0.0;
        }
        if (out_exceeded) {
            *out_exceeded = 0;
        }

        auto candidate_bs = build_grid_basic_state(h->grid, u, v, T, ps);

        SubtruncationCheckConfig check_cfg{};
        check_cfg.check_u = (u != nullptr);
        check_cfg.check_v = (v != nullptr);
        check_cfg.check_T = (T != nullptr);
        check_cfg.check_ps = (ps != nullptr);
        check_cfg.warn_threshold = warn_threshold;
        check_cfg.abort_on_exceed = (abort_on_exceed != 0);

        SubtruncationCheckResult check_res{};
        compute_basic_state_diagnostics(h->grid, *h->spec, *candidate_bs, false, &check_cfg,
                                        &check_res);

        if (out_residuals) {
            out_residuals[0] = check_res.rel_u;
            out_residuals[1] = check_res.rel_v;
            out_residuals[2] = check_res.rel_T;
            out_residuals[3] = check_res.rel_ps;
        }
        if (out_exceeded) {
            *out_exceeded = check_res.exceeded ? 1 : 0;
        }
        if (check_res.exceeded && check_cfg.abort_on_exceed) {
            return 0;
        }

        commit_prepared_basic_state(h, std::move(candidate_bs));
        return 0;
    });
}

int openlbm_prepare_basic_state_grid_checked(OpenLBMHandle* h, const double* u, const double* v,
                                             const double* T, const double* ps,
                                             double warn_threshold, double* out_residuals,
                                             int* out_exceeded,
                                             OpenLBMPreparedBasicState** out_prepared) {
    if (out_prepared) {
        *out_prepared = nullptr;
    }
    return guard_call(h, [&]() -> int {
        if (!out_prepared) {
            throw std::invalid_argument(
                "prepare_basic_state_grid_checked: out_prepared must not be NULL");
        }
        if (!std::isfinite(warn_threshold) || warn_threshold < 0.0) {
            throw std::invalid_argument(
                "prepare_basic_state_grid_checked: warn_threshold must be finite and non-negative");
        }
        if (out_residuals) {
            out_residuals[0] = 0.0;
            out_residuals[1] = 0.0;
            out_residuals[2] = 0.0;
            out_residuals[3] = 0.0;
        }
        if (out_exceeded) {
            *out_exceeded = 0;
        }

        auto candidate_bs = build_grid_basic_state(h->grid, u, v, T, ps);

        SubtruncationCheckConfig check_cfg{};
        check_cfg.check_u = (u != nullptr);
        check_cfg.check_v = (v != nullptr);
        check_cfg.check_T = (T != nullptr);
        check_cfg.check_ps = (ps != nullptr);
        check_cfg.warn_threshold = warn_threshold;
        check_cfg.abort_on_exceed = true;

        auto prep =
            prepare_basic_state_diagnostics(h->grid, *h->spec, *candidate_bs, false, &check_cfg);

        if (out_residuals) {
            out_residuals[0] = prep.subtrunc_res.rel_u;
            out_residuals[1] = prep.subtrunc_res.rel_v;
            out_residuals[2] = prep.subtrunc_res.rel_T;
            out_residuals[3] = prep.subtrunc_res.rel_ps;
        }
        if (out_exceeded) {
            *out_exceeded = prep.subtrunc_res.exceeded ? 1 : 0;
        }

        if (prep.subtrunc_res.exceeded) {
            auto staged = std::make_unique<OpenLBMPreparedBasicState>();
            staged->owner = h;
            staged->bs = std::move(candidate_bs);
            staged->vor_s = std::move(prep.vor_s);
            staged->div_s = std::move(prep.div_s);
            staged->consumed = false;
            *out_prepared = staged.release();
            return 0;
        }

        finish_basic_state_diagnostics(h->grid, *h->spec, *candidate_bs, prep.vor_s, prep.div_s,
                                       false);
        commit_prepared_basic_state(h, std::move(candidate_bs));
        return 0;
    });
}

int openlbm_commit_prepared_basic_state(OpenLBMHandle* h, OpenLBMPreparedBasicState* prepared) {
    return guard_call(h, [&]() -> int {
        if (!prepared) {
            throw std::invalid_argument(
                "commit_prepared_basic_state: prepared basic state must not be NULL");
        }
        if (prepared->owner != h) {
            throw std::invalid_argument(
                "commit_prepared_basic_state: prepared basic state belongs to a different handle");
        }
        if (prepared->consumed || !prepared->bs) {
            throw std::invalid_argument(
                "commit_prepared_basic_state: prepared basic state has already been committed or "
                "consumed");
        }

        static_assert(std::is_nothrow_move_constructible_v<std::vector<double>>,
                      "std::vector<double> move construction must be noexcept");
        auto candidate_bs = std::move(prepared->bs);
        auto vor_s = std::move(prepared->vor_s);
        auto div_s = std::move(prepared->div_s);
        prepared->consumed = true;
        finish_basic_state_diagnostics(h->grid, *h->spec, *candidate_bs, vor_s, div_s, false);
        commit_prepared_basic_state(h, std::move(candidate_bs));
        return 0;
    });
}

void openlbm_free_prepared_basic_state(OpenLBMPreparedBasicState* prepared) {
    delete prepared;
}

int openlbm_set_basic_state_grid(OpenLBMHandle* h, const double* u, const double* v,
                                 const double* T, const double* ps) {
    return openlbm_set_basic_state_grid_ex(h, u, v, T, ps, 0);
}

int openlbm_get_basic_state_grid(const OpenLBMHandle* h, double* u, double* v, double* T,
                                 double* ps) {
    if (!h) return set_err(h, "null handle");
    if (!h->bs) return set_err(h, "get_basic_state_grid: basic state not initialized");
    clear_err(h);
    const auto& g = h->grid;
    const auto& bs = *h->bs;
    const std::size_t n2d = static_cast<std::size_t>(g.nlat) * static_cast<std::size_t>(g.nlon);
    const std::size_t n3d = static_cast<std::size_t>(g.nlev) * n2d;
    const bool has_packed = !bs.is_rest && h->op != nullptr;
    if (u) {
        if (bs.is_rest) {
            std::fill(u, u + n3d, 0.0);
        } else if (!bs.u.empty()) {
            std::copy(bs.u.begin(), bs.u.end(), u);
        } else if (!has_packed || !h->op->unpack_basic_state_3d(u, nullptr, nullptr)) {
            std::fill(u, u + n3d, 0.0);
        }
    }
    if (v) {
        if (bs.is_rest) {
            std::fill(v, v + n3d, 0.0);
        } else if (!bs.v.empty()) {
            std::copy(bs.v.begin(), bs.v.end(), v);
        } else if (!has_packed || !h->op->unpack_basic_state_3d(nullptr, v, nullptr)) {
            std::fill(v, v + n3d, 0.0);
        }
    }
    if (T) {
        if (bs.is_rest) {
            for (int k = 0; k < g.nlev; ++k) {
                std::fill(T + static_cast<std::size_t>(k) * n2d,
                          T + static_cast<std::size_t>(k + 1) * n2d,
                          bs.T0[static_cast<std::size_t>(k)]);
            }
        } else if (!bs.T.empty()) {
            std::copy(bs.T.begin(), bs.T.end(), T);
        } else if (!has_packed || !h->op->unpack_basic_state_3d(nullptr, nullptr, T)) {
            for (int k = 0; k < g.nlev; ++k) {
                std::fill(T + static_cast<std::size_t>(k) * n2d,
                          T + static_cast<std::size_t>(k + 1) * n2d,
                          bs.T0[static_cast<std::size_t>(k)]);
            }
        }
    }
    if (ps) {
        if (bs.is_rest || bs.ps.empty()) {
            std::fill(ps, ps + n2d, bs.ps0);
        } else {
            std::copy(bs.ps.begin(), bs.ps.end(), ps);
        }
    }
    return 0;
}

int openlbm_truncate_basic_state(OpenLBMHandle* h) {
    return guard_call(h, [&]() -> int {
        if (!h->bs) {
            throw std::runtime_error("truncate_basic_state: basic state not initialized");
        }
        if (h->bs->is_rest) {
            return 0;
        }

        const auto& g = h->grid;
        auto candidate_bs = std::make_unique<openlbm::BasicState>();
        candidate_bs->allocate_3d(g);
        candidate_bs->is_rest = false;
        if (!h->bs->u.empty() && !h->bs->v.empty() && !h->bs->T.empty()) {
            candidate_bs->u = h->bs->u;
            candidate_bs->v = h->bs->v;
            candidate_bs->T = h->bs->T;
        } else if (!h->op ||
                   !h->op->unpack_basic_state_3d(candidate_bs->u.data(), candidate_bs->v.data(),
                                                 candidate_bs->T.data())) {
            throw std::runtime_error("truncate_basic_state: 3D basic state buffers unavailable");
        }
        candidate_bs->ps = h->bs->ps;

        commit_basic_state(h, std::move(candidate_bs), /*truncate_spectral=*/true);
        return 0;
    });
}

int openlbm_grid_to_spec_2d(const OpenLBMHandle* h, const double* grid, double* spec) {
    if (!h || !grid || !spec) return set_err(h, "null pointer");
    return guard_call(h, [&]() -> int {
        h->spec->g2s_2d(grid, spec);
        return 0;
    });
}

int openlbm_spec_to_grid_2d(const OpenLBMHandle* h, const double* spec, double* grid) {
    if (!h || !spec || !grid) return set_err(h, "null pointer");
    return guard_call(h, [&]() -> int {
        h->spec->s2g_2d(spec, grid);
        return 0;
    });
}

int openlbm_grid_to_spec_3d(const OpenLBMHandle* h, const double* grid, double* spec) {
    if (!h || !grid || !spec) return set_err(h, "null pointer");
    return guard_call(h, [&]() -> int {
        h->spec->g2s_3d(grid, spec);
        return 0;
    });
}

int openlbm_spec_to_grid_3d(const OpenLBMHandle* h, const double* spec, double* grid) {
    if (!h || !spec || !grid) return set_err(h, "null pointer");
    return guard_call(h, [&]() -> int {
        h->spec->s2g_3d(spec, grid);
        return 0;
    });
}

int openlbm_uv_to_vordiv(const OpenLBMHandle* h, const double* u, const double* v, double* vor_spec,
                         double* div_spec) {
    if (!h || !u || !v) return set_err(h, "null pointer");
    return guard_call(h, [&]() -> int {
        h->spec->uv_to_vordiv_3d(u, v, vor_spec, div_spec);
        return 0;
    });
}

int openlbm_vordiv_to_uv(const OpenLBMHandle* h, const double* vor_spec, const double* div_spec,
                         double* u, double* v) {
    if (!h || !vor_spec || !div_spec || !u || !v) return set_err(h, "null pointer");
    return guard_call(h, [&]() -> int {
        h->spec->vordiv_to_uv_3d(vor_spec, div_spec, u, v);
        return 0;
    });
}

int openlbm_state_grid_to_spec(const OpenLBMHandle* h, const double* vor, const double* div,
                               const double* T, const double* ps_or_pi, int ps_is_pa,
                               double* state_spec) {
    if (!h || !state_spec) return set_err(h, "null pointer");
    return guard_call(h, [&]() -> int {
        const auto& g = h->grid;
        const std::size_t nm = static_cast<std::size_t>(g.nmodes);
        const std::size_t K = static_cast<std::size_t>(g.nlev);

        std::vector<double> pi_spec;
        if (ps_or_pi && ps_is_pa) {
            if (!h->bs) {
                return set_err(h, "state_grid_to_spec: basic state not initialized");
            }
            const std::size_t n2d =
                static_cast<std::size_t>(g.nlat) * static_cast<std::size_t>(g.nlon);
            std::vector<double> pi_grid(n2d);
            if (h->bs->ps.empty()) {
                const double ps_bar = h->bs->ps0;
                if (!std::isfinite(ps_bar) || ps_bar <= 0.0) {
                    return set_err(
                        h,
                        "state_grid_to_spec: basic-state ps must be finite and strictly positive");
                }
                for (std::size_t i = 0; i < n2d; ++i) {
                    const double ratio = ps_or_pi[i] / ps_bar;
                    if (!std::isfinite(ratio)) {
                        return set_err(
                            h, "state_grid_to_spec: pressure ratio ps'/ps_bar must be finite");
                    }
                    pi_grid[i] = ratio;
                }
            } else {
                for (std::size_t i = 0; i < n2d; ++i) {
                    const double ps_bar = h->bs->ps[i];
                    if (!std::isfinite(ps_bar) || ps_bar <= 0.0) {
                        return set_err(h, "state_grid_to_spec: basic-state ps must be finite and "
                                          "strictly positive");
                    }
                    const double ratio = ps_or_pi[i] / ps_bar;
                    if (!std::isfinite(ratio)) {
                        return set_err(
                            h, "state_grid_to_spec: pressure ratio ps'/ps_bar must be finite");
                    }
                    pi_grid[i] = ratio;
                }
            }
            pi_spec.resize(nm);
            h->spec->g2s_2d(pi_grid.data(), pi_spec.data());
            for (std::size_t m = 0; m < nm; ++m) {
                if (!std::isfinite(pi_spec[m])) {
                    return set_err(h, "state_grid_to_spec: transformed pressure spectral "
                                      "coefficients must be finite");
                }
            }
        }

        std::fill(state_spec, state_spec + static_cast<std::size_t>(g.state_size), 0.0);

        if (vor) h->spec->g2s_3d(vor, state_spec);
        if (div) h->spec->g2s_3d(div, state_spec + K * nm);
        // The global means of vorticity and divergence vanish for every wind field. A uniform
        // part has no wind and would act as a spurious source of mass and heat.
        for (std::size_t k = 0; k < 2 * K; ++k)
            state_spec[k * nm] = 0.0;
        if (T) h->spec->g2s_3d(T, state_spec + 2 * K * nm);
        if (ps_or_pi) {
            if (ps_is_pa) {
                std::copy(pi_spec.begin(), pi_spec.end(), state_spec + 3 * K * nm);
            } else {
                h->spec->g2s_2d(ps_or_pi, state_spec + 3 * K * nm);
            }
        }
        return 0;
    });
}

int openlbm_state_spec_to_grid(const OpenLBMHandle* h, const double* state_spec, double* u,
                               double* v, double* vor, double* div, double* T, double* ps) {
    if (!h || !state_spec) return set_err(h, "null pointer");
    return guard_call(h, [&]() -> int {
        const auto& g = h->grid;
        const std::size_t nm = static_cast<std::size_t>(g.nmodes);
        const std::size_t K = static_cast<std::size_t>(g.nlev);

        const double* s_vor = state_spec;
        const double* s_div = state_spec + K * nm;
        const double* s_T = state_spec + 2 * K * nm;
        const double* s_pi = state_spec + 3 * K * nm;

        if (u || v) {
            std::vector<double> u_tmp, v_tmp;
            const std::size_t n3d =
                K * static_cast<std::size_t>(g.nlat) * static_cast<std::size_t>(g.nlon);
            if (!u) u_tmp.resize(n3d);
            if (!v) v_tmp.resize(n3d);
            h->spec->vordiv_to_uv_3d(s_vor, s_div, u ? u : u_tmp.data(), v ? v : v_tmp.data());
        }
        if (vor) h->spec->s2g_3d(s_vor, vor);
        if (div) h->spec->s2g_3d(s_div, div);
        if (T) h->spec->s2g_3d(s_T, T);
        if (ps) {
            if (!h->bs) {
                return set_err(h, "state_spec_to_grid: basic state not initialized");
            }
            const std::size_t n2d =
                static_cast<std::size_t>(g.nlat) * static_cast<std::size_t>(g.nlon);
            h->spec->s2g_2d(s_pi, ps);
            if (h->bs->ps.empty()) {
                const double ps_bar = h->bs->ps0;
                for (std::size_t i = 0; i < n2d; ++i) {
                    ps[i] *= ps_bar;
                }
            } else {
                for (std::size_t i = 0; i < n2d; ++i) {
                    ps[i] *= h->bs->ps[i];
                }
            }
        }
        return 0;
    });
}

int openlbm_apply_operator(const OpenLBMHandle* h, const double* x_spec, double* y_spec) {
    if (!h || !x_spec || !y_spec) return set_err(h, "null pointer");
    return guard_call(h, [&]() -> int {
        if (!h->op) return set_err(h, "apply_operator: operator not initialized");
        h->op->apply(x_spec, y_spec);
        return 0;
    });
}

int openlbm_supports_solver_type(int solver_type) {
    return (solver_type == OPENLBM_SOLVER_GMRES || solver_type == OPENLBM_SOLVER_BICGSTAB ||
            solver_type == OPENLBM_SOLVER_GMRES_LOWMEM || solver_type == OPENLBM_SOLVER_GCRODR)
               ? 1
               : 0;
}

int openlbm_solve_steady_spec_with_norm(const OpenLBMHandle* h, const double* f_spec,
                                        double* x_spec, double tol, int max_iter, int restart,
                                        int solver_type, int residual_norm,
                                        OpenLBMSolveInfoEx* info_ex) {
    if (!h || !f_spec || !x_spec) return set_err(h, "null pointer");
    if (h->transient_only) return set_err(h, "steady solve unavailable on a transient-only handle");
    if (info_ex && info_ex->struct_size < sizeof(std::size_t)) {
        return set_err(
            h,
            "openlbm_solve_steady_spec_with_norm: info_ex->struct_size must be >= sizeof(size_t)");
    }
    OpenLBMSolveInfoEx full_info{};
    const int rc = run_solve_steady_spec(h, f_spec, x_spec, tol, max_iter, restart, solver_type,
                                         residual_norm, info_ex ? &full_info : nullptr);
    if (rc == 0 && info_ex) {
        write_solve_info_ex(full_info, info_ex);
    }
    return rc;
}

int openlbm_solve_steady_spec_ex(const OpenLBMHandle* h, const double* f_spec, double* x_spec,
                                 double tol, int max_iter, int restart, int solver_type,
                                 OpenLBMSolveInfoEx* info_ex) {
    if (!h || !f_spec || !x_spec) return set_err(h, "null pointer");
    if (h->transient_only) return set_err(h, "steady solve unavailable on a transient-only handle");
    if (info_ex && info_ex->struct_size < sizeof(std::size_t)) {
        return set_err(
            h, "openlbm_solve_steady_spec_ex: info_ex->struct_size must be >= sizeof(size_t)");
    }
    return openlbm_solve_steady_spec_with_norm(h, f_spec, x_spec, tol, max_iter, restart,
                                               solver_type, OPENLBM_NORM_UNSCALED, info_ex);
}

int openlbm_solve_steady_spec(const OpenLBMHandle* h, const double* f_spec, double* x_spec,
                              double tol, int max_iter, int restart, int solver_type,
                              OpenLBMSolveInfo* info) {
    OpenLBMSolveInfoEx full_info{};
    const int rc = run_solve_steady_spec(h, f_spec, x_spec, tol, max_iter, restart, solver_type,
                                         OPENLBM_NORM_UNSCALED, info ? &full_info : nullptr);
    if (rc == 0 && info) {
        openlbm::detail::copy_solve_info_v1(full_info, info);
    }
    return rc;
}

int openlbm_compute_residual_diagnostics(const OpenLBMHandle* h, const double* f_spec,
                                         const double* x_spec, OpenLBMResidualDiagnostics* diag) {
    if (!h || !f_spec || !x_spec || !diag) return set_err(h, "null pointer");
    return guard_call(h, [&]() -> int {
        if (!h->op) return set_err(h, "compute_residual_diagnostics: operator not initialized");
        openlbm::compute_residual_diagnostics(h->grid, *h->op, f_spec, x_spec, diag);
        return 0;
    });
}

int openlbm_solve_steady_grid_with_norm(const OpenLBMHandle* h, const double* f_vor,
                                        const double* f_div, const double* f_T, const double* f_ps,
                                        int f_ps_is_pa, double tol, int max_iter, int restart,
                                        int solver_type, int residual_norm, double* out_u,
                                        double* out_v, double* out_vor, double* out_div,
                                        double* out_T, double* out_ps, OpenLBMSolveInfoEx* info_ex,
                                        OpenLBMResidualDiagnostics* diag) {
    if (!h) return set_err(h, "null handle");
    if (h->transient_only) return set_err(h, "steady solve unavailable on a transient-only handle");
    if (info_ex && info_ex->struct_size < sizeof(std::size_t)) {
        return set_err(
            h,
            "openlbm_solve_steady_grid_with_norm: info_ex->struct_size must be >= sizeof(size_t)");
    }
    return run_grid_spectral_pipeline(
        h, f_vor, f_div, f_T, f_ps, f_ps_is_pa, out_u, out_v, out_vor, out_div, out_T, out_ps,
        [&](const double* f_spec, double* x_spec) {
            int rc = openlbm_solve_steady_spec_with_norm(h, f_spec, x_spec, tol, max_iter, restart,
                                                         solver_type, residual_norm, info_ex);
            if (rc != 0) return rc;
            if (diag) {
                return openlbm_compute_residual_diagnostics(h, f_spec, x_spec, diag);
            }
            return 0;
        });
}

int openlbm_solve_steady_grid(const OpenLBMHandle* h, const double* f_vor, const double* f_div,
                              const double* f_T, const double* f_ps, int f_ps_is_pa, double tol,
                              int max_iter, int restart, int solver_type, double* out_u,
                              double* out_v, double* out_vor, double* out_div, double* out_T,
                              double* out_ps, OpenLBMSolveInfo* info) {
    if (h && h->transient_only)
        return set_err(h, "steady solve unavailable on a transient-only handle");
    return run_grid_spectral_pipeline(
        h, f_vor, f_div, f_T, f_ps, f_ps_is_pa, out_u, out_v, out_vor, out_div, out_T, out_ps,
        [&](const double* f_spec, double* x_spec) {
            return openlbm_solve_steady_spec(h, f_spec, x_spec, tol, max_iter, restart, solver_type,
                                             info);
        });
}

int openlbm_solve_steady_grid_ex(const OpenLBMHandle* h, const double* f_vor, const double* f_div,
                                 const double* f_T, const double* f_ps, int f_ps_is_pa, double tol,
                                 int max_iter, int restart, int solver_type, double* out_u,
                                 double* out_v, double* out_vor, double* out_div, double* out_T,
                                 double* out_ps, OpenLBMSolveInfoEx* info_ex) {
    if (!h) return set_err(h, "null handle");
    if (h->transient_only) return set_err(h, "steady solve unavailable on a transient-only handle");
    if (info_ex && info_ex->struct_size < sizeof(std::size_t)) {
        return set_err(
            h, "openlbm_solve_steady_grid_ex: info_ex->struct_size must be >= sizeof(size_t)");
    }
    return openlbm_solve_steady_grid_with_norm(
        h, f_vor, f_div, f_T, f_ps, f_ps_is_pa, tol, max_iter, restart, solver_type,
        OPENLBM_NORM_UNSCALED, out_u, out_v, out_vor, out_div, out_T, out_ps, info_ex, nullptr);
}

int openlbm_integrate_skips_null_info(void) {
    return 1;
}

int openlbm_integrate_spec(const OpenLBMHandle* h, const double* x0_spec, const double* f_spec,
                           double dt, int nsteps, int scheme, double* x_out_spec,
                           OpenLBMSolveInfo* info) {
    OpenLBMSolveInfoEx full_info{};
    const int rc = run_integrate_spec(h, x0_spec, f_spec, dt, nsteps, scheme, x_out_spec,
                                      info ? &full_info : nullptr);
    if (rc == 0 && info) {
        openlbm::detail::copy_solve_info_v1(full_info, info);
    }
    return rc;
}

int openlbm_integrate_spec_ex(const OpenLBMHandle* h, const double* x0_spec, const double* f_spec,
                              double dt, int nsteps, int scheme, double* x_out_spec,
                              OpenLBMSolveInfoEx* info_ex) {
    if (!h || !x_out_spec) return set_err(h, "null pointer");
    if (info_ex && info_ex->struct_size < sizeof(std::size_t)) {
        return set_err(h,
                       "openlbm_integrate_spec_ex: info_ex->struct_size must be >= sizeof(size_t)");
    }
    OpenLBMSolveInfoEx full_info{};
    const int rc = run_integrate_spec(h, x0_spec, f_spec, dt, nsteps, scheme, x_out_spec,
                                      info_ex ? &full_info : nullptr);
    if (rc == 0 && info_ex) {
        write_solve_info_ex(full_info, info_ex);
    }
    return rc;
}

int openlbm_integrate_grid(const OpenLBMHandle* h, const double* f_vor, const double* f_div,
                           const double* f_T, const double* f_ps, int f_ps_is_pa, double dt,
                           int nsteps, int scheme, double* out_u, double* out_v, double* out_vor,
                           double* out_div, double* out_T, double* out_ps, OpenLBMSolveInfo* info) {
    return run_grid_spectral_pipeline(
        h, f_vor, f_div, f_T, f_ps, f_ps_is_pa, out_u, out_v, out_vor, out_div, out_T, out_ps,
        [&](const double* f_spec, double* x_spec) {
            return openlbm_integrate_spec(h, nullptr, f_spec, dt, nsteps, scheme, x_spec, info);
        });
}

int openlbm_integrate_grid_ex(const OpenLBMHandle* h, const double* f_vor, const double* f_div,
                              const double* f_T, const double* f_ps, int f_ps_is_pa, double dt,
                              int nsteps, int scheme, double* out_u, double* out_v, double* out_vor,
                              double* out_div, double* out_T, double* out_ps,
                              OpenLBMSolveInfoEx* info_ex) {
    if (!h) return set_err(h, "null handle");
    if (info_ex && info_ex->struct_size < sizeof(std::size_t)) {
        return set_err(h,
                       "openlbm_integrate_grid_ex: info_ex->struct_size must be >= sizeof(size_t)");
    }
    return run_grid_spectral_pipeline(
        h, f_vor, f_div, f_T, f_ps, f_ps_is_pa, out_u, out_v, out_vor, out_div, out_T, out_ps,
        [&](const double* f_spec, double* x_spec) {
            return openlbm_integrate_spec_ex(h, nullptr, f_spec, dt, nsteps, scheme, x_spec,
                                             info_ex);
        });
}

int openlbm_integrate_grid_from_state_ex(const OpenLBMHandle* h, const double* x0_vor,
                                         const double* x0_div, const double* x0_T,
                                         const double* x0_ps, int x0_ps_is_pa, const double* f_vor,
                                         const double* f_div, const double* f_T, const double* f_ps,
                                         int f_ps_is_pa, double dt, int nsteps, int scheme,
                                         double* out_u, double* out_v, double* out_vor,
                                         double* out_div, double* out_T, double* out_ps,
                                         OpenLBMSolveInfoEx* info_ex) {
    if (!h) return set_err(h, "null handle");
    if (info_ex && info_ex->struct_size < sizeof(std::size_t)) {
        return set_err(h, "openlbm_integrate_grid_from_state_ex: info_ex->struct_size must be >= "
                          "sizeof(size_t)");
    }
    return run_grid_spectral_pipeline(
        h, f_vor, f_div, f_T, f_ps, f_ps_is_pa, out_u, out_v, out_vor, out_div, out_T, out_ps,
        [&](const double* f_spec, double* x_spec) -> int {
            const double* x0_ptr = nullptr;
            std::vector<double> x0_spec;
            if (x0_vor || x0_div || x0_T || x0_ps) {
                x0_spec.assign(static_cast<std::size_t>(h->grid.state_size), 0.0);
                const int rc = openlbm_state_grid_to_spec(h, x0_vor, x0_div, x0_T, x0_ps,
                                                          x0_ps_is_pa, x0_spec.data());
                if (rc != 0) return rc;
                x0_ptr = x0_spec.data();
            }
            return openlbm_integrate_spec_ex(h, x0_ptr, f_spec, dt, nsteps, scheme, x_spec,
                                             info_ex);
        });
}

} // extern "C"
