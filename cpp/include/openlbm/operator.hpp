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
     * Bind a basic state and precompute linear gravity-wave matrices and
     * Coriolis-coupled block-tridiagonal spectral preconditioner LU factorizations.
     * The BasicState must remain alive while this operator is used.
     */
    OPENLBM_API void set_basic_state(const BasicState& bs);

    /** Apply L(x) -> y (raw spectral state pointers, length grid.state_size). */
    OPENLBM_API void apply(const double* x, double* y) const;

    /** Apply L(x) -> y (State wrapper). */
    OPENLBM_API void apply(const State& x, State& y) const;

    /**
     * Apply L(x) -> y with additive n=0 surface-pressure gauge pinning
     * (-pi0_damping_ * x_pi[0] when cfg_.pi_damping <= 1e-12) for steady-state Krylov solves.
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

    /** Apply L(x) + f -> y (State wrapper). */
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
     */
    const std::vector<double>& hdiff_rate_mom() const noexcept { return hdiff_rate_mom_; }

    /** Active basic state pointer (for scaling in Krylov solvers). */
    const BasicState* basic_state() const noexcept { return bs_; }

    /** Approximate heap memory footprint in bytes. */
    OPENLBM_API std::size_t memory_bytes() const noexcept;

    /**
     * Update the memory budget (0 = default 256 MiB) for persistent non-resting
     * single-precision (cfloat/float) zonal-advection tables (Lvor_lu_/piv,
     * LT_lu_/piv, CTv_im_, zonal_*_offset_), Schur-complement LU and
     * equilibration scale tables (schur_lu_/piv, schur_*_offset_,
     * schur_row_scale_, schur_col_scale_), and paired 2B x 2B block-tridiagonal
     * tail tables (p2_chain_off_, p2_meta_, p2_lu_, p2_piv_, p2_sub_, p2_sup_,
     * p2_seam_up_) and rebuild if a non-resting basic state is active. Does not
     * bound baseline Thomas btd_* tables, gw_mat_/imex_*, persistent/transient
     * workspaces or peak build/apply/transform/preconditioner scratch (ws_,
     * precond_ws_pool_, TeamScratchLease), or transient transactional rebuild
     * candidates.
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
    // Momentum (vor/div) hyper-diffusion rate with n=1 solid-body rotation eigenvalue subtracted [s^-1]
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
    // Stored as an immutable shared_ptr snapshot guarded by imex_lu_mutex_ so
    // concurrent host calls can safely share the same alpha or hold distinct alphas.
    struct ImexLuCache {
        double alpha = -1.0;
        std::vector<double> lu;           // [T * K * K], indexed by (n - 1)
        std::vector<int> piv;             // [T * K], indexed by (n - 1)
        std::vector<int> fallback_idx;    // [T], -1 for Schur path, else index into full_*
        std::vector<double> full_lu;      // [n_fallback * (2K+1) * (2K+1)]
        std::vector<int> full_piv;        // [n_fallback * (2K+1)]
    };
    mutable std::mutex imex_lu_mutex_;
    mutable std::shared_ptr<const ImexLuCache> imex_lu_cache_;

    // Exact Coriolis-coupled block-tridiagonal spectral preconditioner:
    // Compactly stored only for modes solved by the Thomas block-tridiagonal path
    // (m == 0 with n >= 1, m > n_schur_, and n > n_schur_ for 1 <= m <= n_schur_).
    // For each active BTD mode with dense index bidx = btd_idx_[cidx] >= 0:
    //   Schur-complement block size blk_dim = K + 1 (D_0..D_{K-1}, pi)
    //   btd_lu_[bidx * blk_dim * blk_dim]: LU of Thomas Schur diagonal block B_tilde
    //   btd_piv_[bidx * blk_dim]:          pivot indices
    //   btd_sub_[bidx * K]:                diagonal sub-block A_j(k,k) coupling D_{n-2} -> D_n
    //   btd_sup_[bidx * K]:                diagonal super-block C_j(k,k) coupling D_{n+2} -> D_n
    int blk_dim_ = 0;  // nlev + 1
    std::vector<int> btd_idx_;
    std::vector<cdouble> btd_lu_;
    std::vector<int> btd_piv_;
    std::vector<cdouble> btd_sub_;
    std::vector<cdouble> btd_sup_;
    // Compact paired block-tridiagonal (2B x 2B, |i-j| <= 4) tables in complex<float>
    // for non-resting m >= 1 BTD modes (n > n_schur_ and m > n_schur_).
    using cfloat = std::complex<float>;
    struct P2BlockMeta {
        std::size_t lu_off = 0;
        std::size_t piv_off = 0;
        std::size_t sub_off = 0;
        std::size_t sup_off = 0;
        std::size_t up_off = 0;
        int dim = 0;
        int prev_dim = 0;
        int next_dim = 0;
    };
    std::vector<int> p2_chain_off_;  // length 2 * T + 1, indexed by (m - 1) * 2 + parity
    std::vector<P2BlockMeta> p2_meta_;
    std::vector<cfloat> p2_lu_;
    std::vector<int> p2_piv_;
    std::vector<cfloat> p2_sub_;
    std::vector<cfloat> p2_sup_;
    std::vector<cfloat> p2_seam_up_;  // S_12 seam blocks (g == 0) coupling n > n_schur_ -> n <= n_schur_

    // Zonal-mean advection + beta* block preconditioner for non-resting basic states (m >= 1):
    // For each m = 1..T (Nm = T - m + 1) and k = 0..K-1, stores float32 LU of Nm x Nm complex matrices
    // L_vor(m, k) and L_T(m, k) (factored in double with subnormals flushed before narrowing).
    bool use_zonal_adv_precond_ = false;
    std::vector<std::size_t> zonal_mat_offset_;  // length T + 2 (in units of cfloat/float, per m)
    std::vector<std::size_t> zonal_piv_offset_;  // length T + 2 (in units of int, per m)
    std::vector<cfloat> Lvor_lu_;
    std::vector<int> Lvor_piv_;
    std::vector<cfloat> LT_lu_;
    std::vector<int> LT_piv_;
    // Pure-imaginary zonal-mean meridional temperature advection C_Tv(m, k) = -i*m*M_{dTdy}*inv_lap
    std::vector<float> CTv_im_;

    // Exact (D, pi) Schur-complement LU in complex<float> for planetary/synoptic modes
    // 1 <= m <= n <= n_schur_ (captures full non-diagonal L_vor^{-1}, L_T^{-1},
    // and L_div zonal advection within the bounded total-wavenumber Schur block
    // and cfg_.precond_max_bytes budget), equilibrated with per-block diagonal
    // row/column scales D_r * S * D_c.
    static constexpr int kDefaultSchurCutoff = 20;
    int m_schur_ = 0;
    int n_schur_ = 0;
    std::vector<std::size_t> schur_mat_offset_;  // length m_schur_ + 2 (in units of cfloat, per m)
    std::vector<std::size_t> schur_piv_offset_;  // length m_schur_ + 2 (in units of int, per m)
    std::vector<cfloat> schur_lu_;
    std::vector<int> schur_piv_;
    std::vector<double> schur_row_scale_;        // length spiv_tot (D_r per m)
    std::vector<double> schur_col_scale_;        // length spiv_tot (D_c per m)

    static constexpr int kApplyTile = 64;
    static constexpr std::size_t kMaxPooledScratches = 8;

    // Aligns data() to a 64-byte cache line plus a caller-supplied relative offset.
    // Note: because each PaddedBuffer owns an independently allocated std::vector, relative
    // stagger offsets are best-effort and do not guarantee cross-array L1d cache-set separation;
    // inter-level 4 KiB aliasing within each 3D buffer is eliminated by level_stride.
    struct PaddedBuffer {
        std::vector<double> storage;
        std::size_t offset = 0;

        void allocate(std::size_t n_elems, std::size_t stagger_doubles) {
            storage.assign(n_elems + stagger_doubles + 8, 0.0);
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
        std::size_t capacity_bytes() const noexcept {
            return storage.capacity() * sizeof(double);
        }
    };
    // Immutable padded 3D basic-state cache populated transactionally on set_basic_state()
    // for non-resting states. Never mutated by const methods.
    // Adds (7 * K + 1) * level_stride * sizeof(double) plus per-buffer padding to the
    // non-rest working set (T - T0[k] is computed inline, so bs_T_anom is omitted), all
    // accounted for in LinearOperator::memory_bytes().
    struct PaddedBasicStateCache {
        std::size_t level_stride = 0;
        PaddedBuffer bs_u, bs_v, bs_abs_vor, bs_div;
        PaddedBuffer bs_T, bs_omega_over_p, bs_sigdot_half_tb;

        void clear() noexcept {
            level_stride = 0;
            bs_u.clear();
            bs_v.clear();
            bs_abs_vor.clear();
            bs_div.clear();
            bs_T.clear();
            bs_omega_over_p.clear();
            bs_sigdot_half_tb.clear();
        }

        std::size_t memory_bytes() const noexcept {
            return bs_u.capacity_bytes() + bs_v.capacity_bytes()
                 + bs_abs_vor.capacity_bytes() + bs_div.capacity_bytes()
                 + bs_T.capacity_bytes()
                 + bs_omega_over_p.capacity_bytes() + bs_sigdot_half_tb.capacity_bytes();
        }
    };
    PaddedBasicStateCache bs_cache_;

    // Caller-exclusive reusable padded scratch workspace leased during const apply().
    struct ApplyScratch {
        std::size_t level_stride = 0;
        std::size_t tile_threads = 0;
        PaddedBuffer u_p, v_p, vor_p, div_p, T_p;
        std::vector<double> dpi_p_dx, dpi_p_dy;
        // Stage 4 outputs: KE_p aliases vor_p in place, and T_src aliases div_p in place.
        PaddedBuffer Fu, Fv, T_flux_x, T_flux_y;
        std::vector<double> dpi_dt_grid;
        std::vector<double> ke_spec;
        std::vector<double> t_div_spec;
        // Per-OpenMP-worker Phase 2 tile buffers: [tile_threads * K * kApplyTile]
        // (and [tile_threads * (K + 1) * kApplyTile] for sigdot_p_tb).
        std::vector<double> tile_A_p;
        std::vector<double> tile_DA_p;
        std::vector<double> tile_sigdot_p_tb;
        std::vector<double> tile_omega_p;

        void allocate(
            std::size_t n2d,
            std::size_t K,
            std::size_t stride,
            std::size_t k_nm,
            std::size_t req_tile_threads
        );
        void ensure_tile_threads(std::size_t K, std::size_t req_threads);
        std::size_t memory_bytes() const noexcept;
    };

    class ScratchLease {
    public:
        ScratchLease(
            const LinearOperator& op,
            std::unique_ptr<ApplyScratch> scratch,
            std::size_t bytes
        ) noexcept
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
        friend class LinearOperator;
        void set_bytes(std::size_t bytes) noexcept { bytes_ = bytes; }

        const LinearOperator& op_;
        std::unique_ptr<ApplyScratch> scratch_;
        std::size_t bytes_ = 0;
    };

    mutable std::mutex scratch_pool_mutex_;
    mutable std::vector<std::unique_ptr<ApplyScratch>> scratch_pool_;
    mutable std::size_t leased_scratch_bytes_ = 0;

    // Reusable per-invocation scratch workspaces for apply_preconditioner().
    // Each call leases an exclusive PrecondWorkspace from precond_ws_pool_ so concurrent
    // host threads/teams never alias scratch buffers, while steady-state calls perform zero
    // heap allocations inside #pragma omp parallel.
    struct PrecondThreadWorkspace {
        std::vector<cdouble> y_chain;
        std::vector<cdouble> tmp_x;
        std::vector<cdouble> rhs;
        std::vector<int> n_list;
        std::vector<cfloat> p2_y;
        std::vector<cfloat> p2_rhs;
        std::vector<cfloat> p2_tmp;
        std::vector<cfloat> p2_seam;
        std::vector<cdouble> v0;
        std::vector<cdouble> t0;
        std::vector<cdouble> z_tmp;
        std::vector<cdouble> srhs_d;
        std::vector<cfloat> srhs;
        std::vector<cfloat> stmp;
    };
    struct PrecondWorkspace {
        std::vector<PrecondThreadWorkspace> threads;
        bool allocated = false;
        bool with_zonal = false;
    };
    mutable std::mutex precond_ws_pool_mutex_;
    mutable std::vector<std::unique_ptr<PrecondWorkspace>> precond_ws_pool_;

    // Pooled per-team scratch workspaces for batched n-outer linear GW & IMEX solves.
    // Each host call leases an exclusive ImexWorkspace via ImexWorkspaceLease so
    // concurrent host callers never share scratch slots or race on resizing.
    static constexpr int kImexBatchTile = 64;
    struct ImexWorkspace {
        std::vector<double> buf_d;    // [nthreads * K * kImexBatchTile]
        std::vector<double> buf_t;    // [nthreads * K * kImexBatchTile]
        std::vector<double> buf_aux;  // [nthreads * K * kImexBatchTile]
        std::vector<double> buf_pi;   // [nthreads * kImexBatchTile]
        std::vector<double> inv_a_t;  // [nthreads * inv_a_t_stride]
        std::vector<int> mode_idx;    // [nthreads * kImexBatchTile]
        std::size_t inv_a_t_stride = 0;
        int nthreads = 0;
    };
    struct ImexWorkspaceLease {
        const LinearOperator& op;
        ImexWorkspace ws;

        ImexWorkspaceLease(const LinearOperator& owner, int nthreads)
            : op(owner), ws(owner.acquire_imex_workspace(nthreads)) {}
        ~ImexWorkspaceLease() noexcept {
            op.release_imex_workspace(std::move(ws));
        }
        ImexWorkspaceLease(const ImexWorkspaceLease&) = delete;
        ImexWorkspaceLease& operator=(const ImexWorkspaceLease&) = delete;
    };
    mutable std::mutex imex_ws_mutex_;
    mutable std::vector<ImexWorkspace> imex_ws_pool_;

    std::unique_ptr<PrecondWorkspace> acquire_precond_workspace() const;
    void release_precond_workspace(std::unique_ptr<PrecondWorkspace> ws) const noexcept;
    void prepare_precond_workspace(PrecondWorkspace& ws, int nthreads) const;
    ImexWorkspace acquire_imex_workspace(int nthreads) const;
    void release_imex_workspace(ImexWorkspace&& ws) const noexcept;
    void pack_basic_state();
    ScratchLease lease_apply_scratch(std::size_t req_tile_threads) const;
    void release_apply_scratch(std::unique_ptr<ApplyScratch> scratch, std::size_t bytes) const noexcept;
    void build_gw_matrices();
    void build_coriolis_preconditioner();
    cdouble precond_vor_diag(int m, int n, int k) const noexcept;
    cdouble precond_div_diag(int m, int n, int k) const noexcept;
    cdouble precond_temp_diag(int m, int n, int k) const noexcept;
    std::shared_ptr<const ImexLuCache> ensure_imex_lu(double alpha) const;
    void swap_state(LinearOperator& other);
};

}  // namespace openlbm

#endif  // OPENLBM_OPERATOR_HPP
