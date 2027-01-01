#ifndef OPENLBM_OPERATOR_HPP
#define OPENLBM_OPERATOR_HPP

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "openlbm/export.hpp"
#include "openlbm/grid.hpp"
#include "openlbm/spectral.hpp"
#include "openlbm/state.hpp"

namespace openlbm {

namespace detail {
class ZonalPreconditioner;
struct KrylovWorkspacePool;
struct KrylovWorkspaceAccess;
struct RestIntegrator;
} // namespace detail

/**
 * Linearized dry primitive-equation tendency operator L(x) in sigma-coordinates,
 * together with an exact Coriolis-coupled block-tridiagonal spectral preconditioner
 * and semi-implicit (IMEX) gravity-wave solver.
 *
 * State layout (length grid.state_size = (3*nlev + 1) * nmodes):
 *   [ vor (nlev * nmodes), div (nlev * nmodes), T (nlev * nmodes), pi (nmodes) ]
 *
 * Strictly linear: L(a*x + b*y) = a*L(x) + b*L(y).
 */
class LinearOperator {
public:
    OPENLBM_API LinearOperator(const Grid& grid, const SpectralTransform& spec, const Config& cfg);

    /**
     * Bind a basic state and precompute linear gravity-wave matrices.
     * Preconditioner tables (resting-state Coriolis block-tridiagonal tables and
     * non-resting zonal-mean / m=0 tables) are built lazily on the first
     * apply_preconditioner() call, while OPENLBM_SCHUR_CUTOFF is snapshotted at
     * binding time.
     * The BasicState must remain alive while this operator is used.
     */
    OPENLBM_API void set_basic_state(const BasicState& bs);

    /** Bind a basic state for time integration only, explicitly disabling steady solves.
     * Like set_basic_state(), this state-changing operation must not run concurrently
     * with computation on this operator. Ordinary set_basic_state() re-enables steady use.
     */
    OPENLBM_API void set_basic_state_for_transient(const BasicState& bs);

    /** Whether steady preconditioning is permitted for the bound state.
     * A steady-capable model may still have cold, unallocated preconditioner tables.
     */
    bool has_steady_preconditioner() const noexcept {
        return bs_ && schur_cutoff_ != kTransientOnlySchurCutoff;
    }

    /** Apply L(x) -> y. Each pointer must span grid.state_size doubles.
     * Overlapping ranges throw std::invalid_argument before the output is modified.
     */
    OPENLBM_API void apply(const double* x, double* y) const;

    /** Apply L(x) -> y (State wrapper; x and y must be distinct). */
    OPENLBM_API void apply(const State& x, State& y) const;

    /**
     * Apply L(x) -> y with additive n=0 surface-pressure gauge pinning
     * (-pi0_damping_ * x_pi[0] when cfg_.pi_damping <= 1e-12) for steady-state Krylov solves.
     * The input and output ranges must be disjoint, as for apply().
     */
    OPENLBM_API void apply_steady(const double* x, double* y) const;

    /** Apply steady-state gauge-pinned L(x) -> y (State wrapper). */
    OPENLBM_API void apply_steady(const State& x, State& y) const;

    /**
     * Effective additive n=0 surface-pressure gauge pinning rate [s^-1] used by apply_steady
     * (pi0_damping_ when cfg_.pi_damping <= 1e-12, else 0.0).
     */
    double steady_pi0_pinning_rate() const noexcept {
        return (cfg_.pi_damping <= 1e-12) ? pi0_damping_ : 0.0;
    }

    /** Apply L(x) + f -> y. Inputs x and f may be the same State; passing either as y
     * throws std::invalid_argument before the output is modified.
     */
    OPENLBM_API void apply_with_forcing(const State& x, const State& f, State& y) const;

    /**
     * Apply exact Coriolis-coupled block-tridiagonal spectral preconditioner z = M^{-1} r
     * for the matrix-free Krylov steady solver (L(x) = -f).
     *
     * Thread-safety: safe for concurrent calls from multiple host threads on the same
     * const LinearOperator (each invocation leases an exclusive scratch workspace from
     * an internal pool). Callers must not invoke set_basic_state() concurrently.
     */
    OPENLBM_API void apply_preconditioner(const double* r, double* z) const;
    OPENLBM_API void apply_preconditioner(const State& r, State& z) const;

    /**
     * Apply only the horizontally-uniform linear gravity-wave + damping
     * reference operator L0(x) -> y (used by IMEX semi-implicit time stepping).
     *
     * Thread safety: safe for concurrent host calls on the same LinearOperator
     * (provided set_basic_state() is not called concurrently); each call leases
     * an exclusive per-team scratch workspace.
     */
    OPENLBM_API void apply_linear_gw(const double* x, double* y) const;

    /**
     * Solve (I - alpha * L0) x_out = rhs directly per spectral wavenumber
     * (used by IMEX Crank-Nicolson semi-implicit time integration).
     * Uses a batched K x K divergence Schur-complement LU solve when all eliminated
     * pivots are well-conditioned (always true for alpha >= 0) and falls back per
     * wavenumber to a pivoted full (2K+1) x (2K+1) LU solve near/at damping poles.
     *
     * Thread safety & alpha-cache contract: safe for concurrent host calls on the
     * same LinearOperator (provided set_basic_state() is not called concurrently).
     * Each host call leases an exclusive per-team scratch workspace, and the cached
     * factorization for the most recent alpha is published as an immutable snapshot
     * under a mutex: concurrent callers using the same alpha share the cached LU
     * lock-free during the solve, while concurrent callers with different alpha
     * values safely retain their own immutable snapshot.
     */
    OPENLBM_API void solve_imex_step(double alpha, const double* rhs, double* x_out) const;

    /**
     * Precomputed scalar (temperature) hyper-diffusion rate [s^-1] for total
     * wavenumber n = 0..T, using the unshifted power law
     * rate_T * (n(n+1) / (T(T+1)))^p for n = 1..T (and 0 for n = 0).
     */
    const std::vector<double>& hdiff_rate() const noexcept { return hdiff_rate_; }

    /**
     * Precomputed momentum (vorticity/divergence) hyper-diffusion rate [s^-1]
     * for total wavenumber n = 0..T.
     * - When cfg.hdiff_momentum_mode == 0 (SHIFTED, default): the n = 1
     *   solid-body rotation eigenvalue (2/a^2)^p is subtracted, giving
     *   rate_T * ((r_n^p - r_1^p) / (1 - r_1^p)) for n = 2..T when T >= 2, and
     *   0 for n = 0, 1 (identically 0 for all modes in the T <= 1 limit), so
     *   the horizontal hyper-diffusion contribution conserves global angular
     *   momentum (other damping such as Rayleigh friction or external forcing
     *   can still alter angular momentum).
     * - When cfg.hdiff_momentum_mode == 1 (LEGACY): matches the v0.1 unshifted
     *   scalar rate hdiff_rate()[n] for all n = 0..T (including n = 1 at T = 1).
     * - When cfg.hdiff_momentum_mode == 2 (HISTORICAL_SHIFTED): shifted
     *   numerator with unshifted scalar normalization, rate_T * (r_n^p - r_1^p)
     *   for n >= 2, zero for n = 0, 1.
     */
    const std::vector<double>& hdiff_rate_mom() const noexcept { return hdiff_rate_mom_; }

    /** Active basic state pointer (for scaling in Krylov solvers). */
    const BasicState* basic_state() const noexcept { return bs_; }

    /**
     * Copy unpadded 3D basic-state fields [nlev, nlat, nlon] out of the internal
     * padded cache. Any destination pointer may be null to skip that field.
     * Returns false if no packed 3D basic state is currently cached.
     */
    OPENLBM_API bool unpack_basic_state_3d(double* u, double* v, double* T) const noexcept;

    /** Configured per-operator OpenMP thread count (0 = OpenMP default). */
    int num_threads() const noexcept { return cfg_.num_threads; }

    /** Approximate heap memory footprint in bytes. */
    OPENLBM_API std::size_t memory_bytes() const noexcept;

    /**
     * Update the memory budget (0 = default 1 GiB) for the persistent single-precision
     * tables of the zonal-mean preconditioner (level operators, dense Schur blocks and
     * block-tridiagonal tail). If a non-resting basic state is active and the preconditioner
     * tables have already been initialized, rebuild them transactionally so memory shrinks or
     * grows immediately; otherwise store the resolved budget for the next lazy build. When the
     * tables do not fit, fewer total wavenumbers are covered by the dense Schur blocks and
     * finally the block-tridiagonal btd_* tables are used alone. Does not bound the btd_*
     * tables, gw_mat_/imex_*, persistent/transient workspaces or peak build/apply/transform/
     * preconditioner scratch (ws_, precond_ws_pool_, TeamScratchLease), or transient
     * transactional rebuild candidates.
     *
     * Callers must serialize budget updates with one another and with basic-state
     * mutation. A concurrent preconditioner application uses one complete immutable table
     * snapshot; a cold update is serialized with the first lazy publication.
     */
    OPENLBM_API void set_precond_max_bytes(std::size_t max_bytes);

private:
    using cdouble = std::complex<double>;

    const Grid& grid_;
    const SpectralTransform& spec_;
    Config cfg_;
    const BasicState* bs_ = nullptr;

    // Scalar hyper-diffusion damping rate nu * (n(n+1)/a^2)^p for n = 0..T [s^-1]
    std::vector<double> hdiff_rate_;
    // Momentum (vor/div) hyper-diffusion rate with n=1 solid-body rotation eigenvalue subtracted
    // [s^-1]
    std::vector<double> hdiff_rate_mom_;

    // Linearized static-stability + adiabatic conversion matrix C_gw [nlev x nlev]
    // in user level order: (dT/dt)_gw = C_gw * D
    std::vector<double> C_gw_;

    // Precomputed spectral Coriolis coupling coefficients for each complex mode (m, n):
    //   cor_minus[cidx] = 2 * Omega * ((n+1)/n) * eps(m, n)     (n > m, n >= 1)
    //   cor_plus[cidx]  = 2 * Omega * (n/(n+1)) * eps(m, n+1)   (n < T, n >= 1)
    //   cor_beta[cidx]  = 2 * Omega * m / (n*(n+1))             (n >= 1)
    std::vector<double> cor_minus_;
    std::vector<double> cor_plus_;
    std::vector<double> cor_beta_;

    // Non-singular gauge damping rate for n=0 mode of pi (and safe fallback for vor/div n=0)
    double pi0_damping_ = 1e-6;

    // Cached K x K divergence Schur-complement LU factorization for (I - alpha * M_n)
    // across n = 1..T in solve_imex_step (n = 0 is purely diagonal).
    // Wavenumbers whose eliminated pivot 1 + alpha*(newtonian_T[k] + hd) or
    // 1 + alpha*pi_damping is near zero (possible only for negative alpha) fall back
    // to a pivoted full (2K+1) x (2K+1) LU factorization in full_lu/full_piv.
    // Both lu and full_lu store the reciprocal of each U diagonal entry.
    // Stored as an immutable shared_ptr snapshot guarded by imex_lu_mutex_ so
    // concurrent host calls can safely share the same alpha or hold distinct alphas.
    struct ImexLuCache {
        double alpha = -1.0;
        std::vector<double> lu;        // [T * K * K], indexed by (n - 1)
        std::vector<int> piv;          // [T * K], indexed by (n - 1)
        std::vector<int> fallback_idx; // [T], -1 for Schur path, else index into full_*
        std::vector<double> full_lu;   // [n_fallback * (2K+1) * (2K+1)]
        std::vector<int> full_piv;     // [n_fallback * (2K+1)]
    };
    mutable std::mutex imex_lu_mutex_;
    mutable std::shared_ptr<const ImexLuCache> imex_lu_cache_;

    // Exact Coriolis-coupled block-tridiagonal spectral preconditioner for every m of a
    // resting state and for m == 0 (n >= 1) of any other state.
    // For each mode with dense index bidx = idx[cidx] >= 0:
    //   Schur-complement block size blk_dim = K + 1 (D_0..D_{K-1}, pi)
    //   lu[bidx * blk_dim * blk_dim]: LU of Thomas Schur diagonal block B_tilde
    //   piv[bidx * blk_dim]:          pivot indices
    //   sub[bidx * K]:                diagonal sub-block A_j(k,k) coupling D_{n-2} -> D_n
    //   sup[bidx * K]:                diagonal super-block C_j(k,k) coupling D_{n+2} -> D_n
    // Built lazily (thread-safely, guarded by btd_mutex_) on the first
    // apply_preconditioner() call for both resting and non-resting states.
    struct BtdTable {
        std::vector<int> idx;
        std::vector<cdouble> lu;
        std::vector<int> piv;
        std::vector<cdouble> sub;
        std::vector<cdouble> sup;
    };
    int blk_dim_ = 0; // nlev + 1
    // A normal cutoff is always in [0, T]. The explicit sentinel distinguishes
    // transient-only binding from an ordinary cold lazy cache without changing layout.
    static constexpr int kTransientOnlySchurCutoff = -1;
    int schur_cutoff_ = 0; // OPENLBM_SCHUR_CUTOFF snapshot, or transient-only policy
    mutable std::mutex btd_mutex_;
    mutable std::shared_ptr<const BtdTable> btd_table_;

    // Zonal-mean preconditioner for m >= 1 of non-resting basic states (guarded by btd_mutex_
    // alongside btd_table_ and built lazily on the first apply_preconditioner() call). Its dense
    // (div, pi) Schur block covers as many total wavenumbers as cfg_.precond_max_bytes allows
    // (T42L20 needs 103 MB, T63L20 340 MB and T85L20 827 MB for all of them); a truncated range
    // converges more slowly.
    // Null when resting or when even the tables without a dense block exceed the budget: the
    // block-tridiagonal tables above then cover every m.
    mutable std::shared_ptr<const detail::ZonalPreconditioner> zonal_precond_;

    static constexpr std::size_t kBsPackedFields = 7;
    static constexpr std::size_t kMaxPooledScratches = 8;

    // Aligns data() to a 64-byte cache line plus a caller-supplied relative offset.
    // Note: because each PaddedBuffer owns an independently allocated std::vector, relative
    // stagger offsets are best-effort and do not guarantee cross-array L1d cache-set separation;
    // inter-level 4 KiB aliasing within each 3D buffer is eliminated by level_stride.
    struct PaddedBuffer {
        std::vector<double> storage;
        std::size_t offset = 0;

        void allocate(std::size_t n_elems, std::size_t stagger_doubles) {
            const std::size_t needed = n_elems + stagger_doubles + 8;
            if (storage.size() != needed) {
                storage.assign(needed, 0.0);
            }
            const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(storage.data());
            const std::size_t misalign_bytes = addr & 63u;
            const std::size_t align_doubles =
                (misalign_bytes == 0) ? 0 : ((64u - misalign_bytes) / sizeof(double));
            offset = align_doubles + stagger_doubles;
        }

        void clear() noexcept {
            std::vector<double>().swap(storage);
            offset = 0;
        }

        double* data() noexcept { return storage.data() + offset; }
        const double* data() const noexcept { return storage.data() + offset; }
        std::size_t capacity_bytes() const noexcept { return storage.capacity() * sizeof(double); }
    };
    // Immutable tile-major packed 3D basic-state cache populated transactionally on
    // set_basic_state() for non-resting states. Never mutated by const methods.
    // Layout is [ntiles][K][7][tile_size] ordered by p = 0..K-1 using grid_.top_to_bot[p]:
    //   0: u, 1: v, 2: abs_vor, 3: div, 4: T, 5: omega_over_p,
    //   6: sigdot_half_tb[p + 1] (normalized by sigma_half_tb[p + 1], zero when p + 1 == K).
    // Complete FFT batches use interleaved latitude lanes and append two n2d
    // pressure gradients in that same order. The public grid order is unchanged.
    // T - T0[k] is computed inline, so bs_T_anom is omitted. Accounted for in
    // LinearOperator::memory_bytes().
    struct PaddedBasicStateCache {
        std::size_t ntiles = 0;
        std::size_t n2d = 0;
        std::size_t level_stride = 0;
        PaddedBuffer packed;

        void clear() noexcept {
            ntiles = 0;
            n2d = 0;
            level_stride = 0;
            packed.clear();
        }

        std::size_t memory_bytes() const noexcept { return packed.capacity_bytes(); }
    };
    PaddedBasicStateCache bs_cache_;

    // Caller-exclusive reusable padded scratch workspace leased during const apply().
    struct ApplyScratch {
        // Keep the member layout used by the inline LinearOperator destructor
        // in earlier C++ headers. The packed cache now owns the stride, and
        // the column kernel no longer allocates any per-worker tiles.
        std::size_t level_stride = 0;
        std::size_t tile_threads = 0;
        PaddedBuffer u_p, v_p, vor_p, div_p, T_p;
        std::vector<double> dpi_p_dx, dpi_p_dy;
        // Phase 2 outputs: Fu -> u_p, Fv -> v_p, KE_p -> vor_p, T_src -> div_p, and
        // T_flux_x -> T_p are aliased in place in the second pass; only T_flux_y needs its own
        // buffer.
        PaddedBuffer T_flux_y;
        std::vector<double> dpi_dt_grid;
        std::vector<double> ke_spec;
        std::vector<double> t_div_spec;
        // ABI placeholders only. These vectors stay empty.
        std::vector<double> tile_A_p;
        std::vector<double> tile_DA_p;
        std::vector<double> tile_sigdot_p_tb;
        std::vector<double> tile_omega_p;

        void allocate(std::size_t n2d, std::size_t K, std::size_t stride, std::size_t k_nm);
        std::size_t memory_bytes() const noexcept;
    };

    class ScratchLease {
    public:
        ScratchLease(const LinearOperator& op, std::unique_ptr<ApplyScratch> scratch,
                     std::size_t bytes) noexcept
            : op_(op), scratch_(std::move(scratch)), bytes_(bytes) {}

        ScratchLease(ScratchLease&& other) noexcept
            : op_(other.op_), scratch_(std::move(other.scratch_)), bytes_(other.bytes_) {
            other.bytes_ = 0;
        }

        ~ScratchLease() noexcept {
            if (scratch_) {
                op_.release_apply_scratch(std::move(scratch_), bytes_);
            }
        }

        ScratchLease(const ScratchLease&) = delete;
        ScratchLease& operator=(const ScratchLease&) = delete;
        ScratchLease& operator=(ScratchLease&&) = delete;

        ApplyScratch& get() noexcept { return *scratch_; }

    private:
        const LinearOperator& op_;
        std::unique_ptr<ApplyScratch> scratch_;
        std::size_t bytes_ = 0;
    };

    mutable std::mutex scratch_pool_mutex_;
    mutable std::vector<std::unique_ptr<ApplyScratch>> scratch_pool_;
    mutable std::size_t leased_scratch_bytes_ = 0;
    // Lazy pool of reusable Krylov workspaces for opt-in solve_gcrodr_ex() (bounded separately
    // for retained idle bytes and leased in-flight bytes; released on set_basic_state()).
    // C++ ABI note: adding this shared_ptr member changes sizeof(LinearOperator), so
    // downstream C++ consumers compiling directly against openlbm/operator.hpp must rebuild
    // against matching headers; the opaque C ABI (OpenLBMHandle*) remains binary-compatible.
    mutable std::shared_ptr<detail::KrylovWorkspacePool> krylov_pool_;

    friend struct detail::KrylovWorkspaceAccess;
    friend struct detail::RestIntegrator;

    // Reusable per-invocation scratch workspaces for apply_preconditioner().
    // Each call leases an exclusive PrecondWorkspace from precond_ws_pool_ so concurrent
    // host threads/teams never alias scratch buffers, while steady-state calls perform zero
    // heap allocations inside #pragma omp parallel.
    struct PrecondThreadWorkspace {
        // Includes the two RHS and temporary blocks. Keep the next three
        // vectors empty for compatibility with earlier inline destructors.
        std::vector<cdouble> y_chain;
        std::vector<cdouble> tmp_x;
        std::vector<cdouble> rhs;
        std::vector<int> n_list;
        std::vector<float> zonal; // ZonalPreconditioner::scratch_size() floats, non-resting states
    };
    struct PrecondWorkspace {
        std::vector<PrecondThreadWorkspace> threads;
        bool allocated = false;
        bool with_zonal = false;
        std::size_t zonal_scratch_size = 0;
    };
    mutable std::mutex precond_ws_pool_mutex_;
    mutable std::vector<std::unique_ptr<PrecondWorkspace>> precond_ws_pool_;

    // Pooled per-team scratch workspaces for batched n-outer linear GW & IMEX solves.
    // Each host call leases an exclusive ImexWorkspace via ImexWorkspaceLease so
    // concurrent host callers never share scratch slots or race on resizing.
    static constexpr int kImexBatchTile = 64;
    struct ImexWorkspace {
        std::vector<double> buf_d;   // [nthreads * K * kImexBatchTile]
        std::vector<double> buf_t;   // [nthreads * K * kImexBatchTile]
        std::vector<double> buf_aux; // [nthreads * K * kImexBatchTile]
        std::vector<double> buf_pi;  // [nthreads * kImexBatchTile]
        std::vector<double> inv_a_t; // [nthreads * inv_a_t_stride]
        std::vector<int> mode_idx;   // [nthreads * kImexBatchTile]
        std::size_t inv_a_t_stride = 0;
        int nthreads = 0;
    };
    struct ImexWorkspaceLease {
        const LinearOperator& op;
        ImexWorkspace ws;

        ImexWorkspaceLease(const LinearOperator& owner, int nthreads)
            : op(owner), ws(owner.acquire_imex_workspace(nthreads)) {}
        ~ImexWorkspaceLease() noexcept { op.release_imex_workspace(std::move(ws)); }
        ImexWorkspaceLease(const ImexWorkspaceLease&) = delete;
        ImexWorkspaceLease& operator=(const ImexWorkspaceLease&) = delete;
    };
    mutable std::mutex imex_ws_mutex_;
    mutable std::vector<ImexWorkspace> imex_ws_pool_;

    std::unique_ptr<PrecondWorkspace> acquire_precond_workspace() const;
    void release_precond_workspace(std::unique_ptr<PrecondWorkspace> ws) const noexcept;
    void prepare_precond_workspace_for(PrecondWorkspace& ws, int nthreads,
                                       const detail::ZonalPreconditioner* zonal) const;
    void prepare_precond_workspace_with_zonal(PrecondWorkspace& ws, int nthreads, bool need_zonal,
                                              std::size_t zonal_scratch_floats) const;
    ImexWorkspace acquire_imex_workspace(int nthreads) const;
    void release_imex_workspace(ImexWorkspace&& ws) const noexcept;
    void pack_basic_state_into(const BasicState& bs, PaddedBasicStateCache& out) const;
    void pack_basic_state_into_existing(const BasicState& bs,
                                        PaddedBasicStateCache& dst) const noexcept;
    ScratchLease lease_apply_scratch() const;
    void release_apply_scratch(std::unique_ptr<ApplyScratch> scratch,
                               std::size_t bytes) const noexcept;
    void set_basic_state_impl(const BasicState& bs, bool steady_capable);
    void build_gw_matrices_for(const BasicState& bs, std::vector<double>& out_C_gw) const;
    void build_coriolis_preconditioner_for(
        const BasicState& bs, const PaddedBasicStateCache& bs_cache,
        const std::vector<double>& C_gw, std::size_t precond_max_bytes, int schur_cutoff,
        std::shared_ptr<const detail::ZonalPreconditioner>& out_zonal_precond,
        std::shared_ptr<const BtdTable>& out_btd,
        std::vector<std::unique_ptr<PrecondWorkspace>>& out_ws_pool) const;
    std::shared_ptr<const BtdTable>
    build_btd_table_for(const BasicState& bs, const std::vector<double>& C_gw,
                        const detail::ZonalPreconditioner* zonal_precond) const;
    std::shared_ptr<const BtdTable>
    ensure_btd_table(std::shared_ptr<const detail::ZonalPreconditioner>* out_zonal = nullptr) const;
    cdouble precond_vor_diag(int m, int n, int k) const noexcept;
    cdouble precond_div_diag(int m, int n, int k) const noexcept;
    cdouble precond_temp_diag(int m, int n, int k) const noexcept;
    std::shared_ptr<const ImexLuCache> ensure_imex_lu(double alpha) const;
};

} // namespace openlbm

#endif // OPENLBM_OPERATOR_HPP
