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
     */
    OPENLBM_API void apply_linear_gw(const double* x, double* y) const;

    /**
     * Solve (I - alpha * L0) x_out = rhs directly per spectral wavenumber
     * (used by IMEX Crank-Nicolson semi-implicit time integration).
     */
    OPENLBM_API void solve_imex_step(double alpha, const double* rhs, double* x_out) const;

    /** Precomputed hyper-diffusion rate [s^-1] for total wavenumber n = 0..T. */
    const std::vector<double>& hdiff_rate() const noexcept { return hdiff_rate_; }

    /** Active basic state pointer (for scaling in Krylov solvers). */
    const BasicState* basic_state() const noexcept { return bs_; }

    /** Approximate heap memory footprint in bytes. */
    OPENLBM_API std::size_t memory_bytes() const noexcept;

private:
    using cdouble = std::complex<double>;

    const Grid& grid_;
    const SpectralTransform& spec_;
    Config cfg_;
    const BasicState* bs_ = nullptr;

    // Hyper-diffusion damping rate nu * (n(n+1)/a^2)^p for n = 0..T [s^-1]
    std::vector<double> hdiff_rate_;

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

    // Per-wavenumber n = 0..T gravity-wave + damping block matrices M_n [(2*nlev+1)^2]
    // used by apply_linear_gw and solve_imex_step.
    int gw_dim_ = 0;  // 2 * nlev + 1
    std::vector<double> gw_mat_;      // [(T + 1) * gw_dim * gw_dim]

    // Cached LU factorization for (I - alpha * M_n) in solve_imex_step
    mutable double cached_alpha_ = -1.0;
    mutable std::vector<double> imex_lu_;   // [(T + 1) * gw_dim * gw_dim]
    mutable std::vector<int> imex_piv_;     // [(T + 1) * gw_dim]

    // Exact Coriolis-coupled block-tridiagonal spectral preconditioner:
    // For each complex mode cidx = (m, n) with n >= 1:
    //   Schur-complement block size blk_dim = K + 1 (D_0..D_{K-1}, pi)
    //   btd_lu_[cidx * blk_dim * blk_dim]: LU of Thomas Schur diagonal block B_tilde
    //   btd_piv_[cidx * blk_dim]:          pivot indices
    //   btd_sub_[cidx * K]:                diagonal sub-block A_j(k,k) coupling D_{n-2} -> D_n
    //   btd_sup_[cidx * K]:                diagonal super-block C_j(k,k) coupling D_{n+2} -> D_n
    int blk_dim_ = 0;  // nlev + 1
    std::vector<cdouble> btd_lu_;
    std::vector<int> btd_piv_;
    std::vector<cdouble> btd_sub_;
    std::vector<cdouble> btd_sup_;

    // Zonal-mean advection + beta* block preconditioner for non-resting basic states (m >= 1):
    // For each m = 1..T (Nm = T - m + 1) and k = 0..K-1, stores float32 LU of Nm x Nm complex matrices
    // L_vor(m, k) and L_T(m, k) (factored in double with subnormals flushed before narrowing).
    using cfloat = std::complex<float>;
    bool use_zonal_adv_precond_ = false;
    std::vector<std::size_t> zonal_mat_offset_;  // length T + 2 (in units of cfloat/float, per m)
    std::vector<std::size_t> zonal_piv_offset_;  // length T + 2 (in units of int, per m)
    std::vector<cfloat> Lvor_lu_;
    std::vector<int> Lvor_piv_;
    std::vector<cfloat> LT_lu_;
    std::vector<int> LT_piv_;
    // Pure-imaginary zonal-mean meridional temperature advection C_Tv(m, k) = -i*m*M_{dTdy}*inv_lap
    std::vector<float> CTv_im_;

    // Exact (D, pi) Schur-complement LU in complex<float> for all non-zonal wavenumbers m = 1..T
    // (captures full non-diagonal L_vor^{-1}, L_T^{-1}, and L_div zonal advection).
    std::vector<std::size_t> schur_mat_offset_;  // length T + 2 (in units of cfloat, per m)
    std::vector<std::size_t> schur_piv_offset_;  // length T + 2 (in units of int, per m)
    std::vector<cfloat> schur_lu_;
    std::vector<int> schur_piv_;

    // Preallocated scratch workspace for general 3D apply() (zero heap allocations per matvec).
    static constexpr int kApplyTile = 64;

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

        double* data() noexcept { return storage.data() + offset; }
        const double* data() const noexcept { return storage.data() + offset; }
        std::size_t capacity_bytes() const noexcept {
            return storage.capacity() * sizeof(double);
        }
    };
    struct ApplyWorkspace {
        std::size_t level_stride = 0;
        PaddedBuffer u_p, v_p, vor_p, div_p, T_p;
        std::vector<double> dpi_p_dx, dpi_p_dy;
        PaddedBuffer Fu, Fv, KE_p, T_flux_x, T_flux_y, T_src;
        // Cached padded 3D basic-state buffers (re-packed on set_basic_state()).
        // Adds (8 * K + 1) * level_stride * sizeof(double) plus per-buffer padding to the
        // non-rest working set (e.g. +712,288 B at T21L5, +2,727,520 B at T42L5), all
        // accounted for in LinearOperator::memory_bytes().
        PaddedBuffer bs_u, bs_v, bs_abs_vor, bs_div;
        PaddedBuffer bs_T, bs_T_anom, bs_omega_over_p, bs_sigdot_half_tb;
        std::vector<double> dpi_dt_grid;
        std::vector<double> ke_spec;
        std::vector<double> t_div_spec;
        // Per-thread tiled column-physics buffers (sized for tile_nthreads workers)
        std::vector<double> A_p, DA_p, sigdot_p_tb, omega_p;
        int tile_nthreads = 0;
        bool allocated = false;
    };
    mutable ApplyWorkspace ws_;

    // Reusable per-invocation scratch workspaces for apply_preconditioner().
    // Each call leases an exclusive PrecondWorkspace from precond_ws_pool_ so concurrent
    // host threads/teams never alias scratch buffers, while steady-state calls perform zero
    // heap allocations inside #pragma omp parallel.
    struct PrecondThreadWorkspace {
        std::vector<cdouble> y_chain;
        std::vector<cdouble> tmp_x;
        std::vector<cdouble> rhs;
        std::vector<int> n_list;
        std::vector<cdouble> v0;
        std::vector<cdouble> t0;
        std::vector<cdouble> z_tmp;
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

    void ensure_apply_workspace(int nthreads) const;
    std::unique_ptr<PrecondWorkspace> acquire_precond_workspace() const;
    void release_precond_workspace(std::unique_ptr<PrecondWorkspace> ws) const noexcept;
    void prepare_precond_workspace(PrecondWorkspace& ws, int nthreads) const;
    void pack_basic_state();
    void build_gw_matrices();
    void build_coriolis_preconditioner();
    cdouble precond_vor_diag(int m, int n, int k) const noexcept;
    cdouble precond_div_diag(int m, int n, int k) const noexcept;
    cdouble precond_temp_diag(int m, int n, int k) const noexcept;
    void ensure_imex_lu(double alpha) const;
    void swap_state(LinearOperator& other) noexcept;
};

}  // namespace openlbm

#endif  // OPENLBM_OPERATOR_HPP
