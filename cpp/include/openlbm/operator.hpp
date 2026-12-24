#ifndef OPENLBM_OPERATOR_HPP
#define OPENLBM_OPERATOR_HPP

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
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

    // Thread-safe bounded cache of immutable LU factorizations for (I - alpha * M_n)
    struct ImexCache {
        double alpha = -1.0;
        std::vector<double> lu;   // [(T + 1) * gw_dim * gw_dim]
        std::vector<int> piv;     // [(T + 1) * gw_dim]
    };
    mutable std::shared_mutex imex_mutex_;
    mutable std::vector<std::shared_ptr<const ImexCache>> imex_cache_;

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
    // For each m = 1..T (Nm = T - m + 1) and k = 0..K-1, stores LU of Nm x Nm complex matrices
    // L_vor(m, k) and L_T(m, k).
    bool use_zonal_adv_precond_ = false;
    std::vector<std::size_t> zonal_mat_offset_;  // length T + 2 (in units of cdouble, per m)
    std::vector<std::size_t> zonal_piv_offset_;  // length T + 2 (in units of int, per m)
    std::vector<cdouble> Lvor_lu_;
    std::vector<int> Lvor_piv_;
    std::vector<cdouble> LT_lu_;
    std::vector<int> LT_piv_;
    // Pure-imaginary zonal-mean meridional temperature advection C_Tv(m, k) = -i*m*M_{dTdy}*inv_lap
    std::vector<double> CTv_im_;

    // Exact (D, pi) Schur-complement LU in complex<float> for all non-zonal wavenumbers m = 1..T
    // (captures full non-diagonal L_vor^{-1}, L_T^{-1}, and L_div zonal advection).
    using cfloat = std::complex<float>;
    std::vector<std::size_t> schur_mat_offset_;  // length T + 2 (in units of cfloat, per m)
    std::vector<std::size_t> schur_piv_offset_;  // length T + 2 (in units of int, per m)
    std::vector<cfloat> schur_lu_;
    std::vector<int> schur_piv_;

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
            storage.clear();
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
    // Adds (8 * K + 1) * level_stride * sizeof(double) plus per-buffer padding to the
    // non-rest working set (e.g. +712,288 B at T21L5, +2,727,520 B at T42L5), all
    // accounted for in LinearOperator::memory_bytes().
    struct PaddedBasicStateCache {
        std::size_t level_stride = 0;
        PaddedBuffer bs_u, bs_v, bs_abs_vor, bs_div;
        PaddedBuffer bs_T, bs_T_anom, bs_omega_over_p, bs_sigdot_half_tb;

        void clear() noexcept {
            level_stride = 0;
            bs_u.clear();
            bs_v.clear();
            bs_abs_vor.clear();
            bs_div.clear();
            bs_T.clear();
            bs_T_anom.clear();
            bs_omega_over_p.clear();
            bs_sigdot_half_tb.clear();
        }

        std::size_t memory_bytes() const noexcept {
            return bs_u.capacity_bytes() + bs_v.capacity_bytes()
                 + bs_abs_vor.capacity_bytes() + bs_div.capacity_bytes()
                 + bs_T.capacity_bytes() + bs_T_anom.capacity_bytes()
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
        PaddedBuffer Fu, Fv, KE_p, T_flux_x, T_flux_y, T_src;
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

    void pack_basic_state();
    ScratchLease lease_apply_scratch(std::size_t req_tile_threads) const;
    void release_apply_scratch(std::unique_ptr<ApplyScratch> scratch, std::size_t bytes) const noexcept;
    void build_gw_matrices();
    void build_coriolis_preconditioner();
    cdouble precond_vor_diag(int m, int n, int k) const noexcept;
    cdouble precond_div_diag(int m, int n, int k) const noexcept;
    cdouble precond_temp_diag(int m, int n, int k) const noexcept;
    void swap_state(LinearOperator& other) noexcept;
    std::shared_ptr<const ImexCache> get_imex_lu(double alpha) const;
};

}  // namespace openlbm

#endif  // OPENLBM_OPERATOR_HPP
