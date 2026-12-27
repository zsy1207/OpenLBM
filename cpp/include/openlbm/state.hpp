#ifndef OPENLBM_STATE_HPP
#define OPENLBM_STATE_HPP

#include <cstddef>
#include <vector>

#include "openlbm/export.hpp"
#include "openlbm/grid.hpp"

namespace openlbm {

/**
 * Internal model configuration (resolved defaults, owned damping vectors).
 */
struct Config {
    int truncation = 21;
    int nlat = 0;
    int nlon = 0;
    int nlev = 20;
    std::vector<double> sigma;
    std::vector<double> sigma_half;
    VerticalScheme vertical_scheme = VerticalScheme::SimmonsBurridge;
    GridSizingMode grid_sizing_mode = GridSizingMode::Smooth;

    double radius = 6.371e6;
    double omega = 7.292115e-5;
    double gravity = 9.80665;
    double r_gas = 287.05;
    double cp = 1004.64;
    double p_ref = 100000.0;

    int hdiff_order = 2; // p in unshifted scalar -nu_T*(n(n+1)/a^2)^p and momentum hdiff
    double hdiff_efold_sec = 86400.0;
    int hdiff_momentum_mode =
        0; // 0 = shifted (default), 1 = legacy v0.1, 2 = historical shifted normalization
    std::vector<double> rayleigh_vor; // [s^-1], length nlev
    std::vector<double> rayleigh_div; // [s^-1], length nlev
    std::vector<double> newtonian_T;  // [s^-1], length nlev
    double pi_damping = 0.0;          // [s^-1] extra damping on pi (n >= 1)
    int num_threads = 0;
    // Budget for the persistent single-precision tables of the zonal-mean preconditioner of
    // non-resting basic states (level operators, dense Schur blocks and block-tridiagonal
    // tail); does not bound baseline Thomas btd_* tables, gw_mat_/imex_*, persistent/transient
    // workspaces or peak scratch, rebuild candidates, grid/basic-state buffers, or the GMRES
    // basis.
    static constexpr std::size_t kDefaultPrecondMaxBytes = 1ULL << 30; // 1 GiB, all of T85L20
    std::size_t precond_max_bytes = kDefaultPrecondMaxBytes;

    OPENLBM_API void populate_default_damping();
    OPENLBM_API static Config make_default(int truncation, int nlev);
    OPENLBM_API static void apply_experimental_weak_ft_damping(Config& cfg);
    OPENLBM_API static Config make_experimental_weak_ft(int truncation, int nlev);
};

/**
 * Populate experimental weak free-tropospheric linear damping profiles [s^-1]
 * and biharmonic diffusion e-folding time (21600 s = 6 h) for a given sigma vector.
 *
 * Uses piecewise-linear interpolation in damping timescale tau(sigma) across
 * explicit knots (30 d free troposphere, 15/5/1 d PBL transition, 0.5-15 d
 * stratospheric sponge). This is an experimental profile and does not claim
 * equivalence with Watanabe & Kimoto (2000, QJRMS Appendix B).
 */
OPENLBM_API void fill_experimental_weak_ft_damping_profiles(const std::vector<double>& sigma,
                                                            std::vector<double>& rayleigh_vor,
                                                            std::vector<double>& rayleigh_div,
                                                            std::vector<double>& newtonian_T,
                                                            double& hdiff_efold_sec);

/**
 * Contiguous spectral state vector for dry LBM perturbations:
 *   data = [vor (nlev * nmodes), div (nlev * nmodes), T (nlev * nmodes), pi (nmodes)]
 */
struct State {
    int nlev = 0;
    int nmodes = 0;
    std::vector<double> data;

    State() = default;
    explicit State(const Grid& g)
        : nlev(g.nlev), nmodes(g.nmodes), data(static_cast<std::size_t>(g.state_size), 0.0) {}

    void zero() noexcept { std::fill(data.begin(), data.end(), 0.0); }

    double* vor(int k) noexcept {
        return data.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(nmodes);
    }
    const double* vor(int k) const noexcept {
        return data.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(nmodes);
    }

    double* div(int k) noexcept {
        return data.data() + (static_cast<std::size_t>(nlev) + static_cast<std::size_t>(k)) *
                                 static_cast<std::size_t>(nmodes);
    }
    const double* div(int k) const noexcept {
        return data.data() + (static_cast<std::size_t>(nlev) + static_cast<std::size_t>(k)) *
                                 static_cast<std::size_t>(nmodes);
    }

    double* temp(int k) noexcept {
        return data.data() + (2 * static_cast<std::size_t>(nlev) + static_cast<std::size_t>(k)) *
                                 static_cast<std::size_t>(nmodes);
    }
    const double* temp(int k) const noexcept {
        return data.data() + (2 * static_cast<std::size_t>(nlev) + static_cast<std::size_t>(k)) *
                                 static_cast<std::size_t>(nmodes);
    }

    double* pi() noexcept {
        return data.data() + 3 * static_cast<std::size_t>(nlev) * static_cast<std::size_t>(nmodes);
    }
    const double* pi() const noexcept {
        return data.data() + 3 * static_cast<std::size_t>(nlev) * static_cast<std::size_t>(nmodes);
    }

    std::size_t size() const noexcept { return data.size(); }
    std::size_t memory_bytes() const noexcept { return data.capacity() * sizeof(double); }
};

using Forcing = State;

/**
 * Precomputed 3D (or resting/zonal-mean) basic state in SoA grid + spectral layout.
 * All horizontal 3D grid arrays have shape [nlev, nlat, nlon] (C-contiguous).
 * All 2D grid arrays have shape [nlat, nlon].
 *
 * Note: The C++ struct layout of BasicState is not ABI-stable across releases;
 * downstream C++ consumers must recompile against matching headers when
 * upgrading libopenlbm (or link against the opaque C ABI in c_api.hpp).
 */
struct BasicState {
    bool is_rest = true; // Fast-path flag: u=0, v=0, T=T0(sigma), ps=const

    // Reference horizontally uniform profiles (global area-weighted mean of basic state)
    std::vector<double> T0;        // [nlev] reference temperature T0(sigma) [K]
    std::vector<double> omega_bar; // [nlev] global-mean solid-body angular velocity [s^-1]
    double ps0 = 100000.0;         // Global-mean surface pressure [Pa]

    // Grid-space basic state fields (SoA, C-contiguous)
    std::vector<double> u;       // [nlev * nlat * nlon] zonal wind [m s^-1]
    std::vector<double> v;       // [nlev * nlat * nlon] meridional wind [m s^-1]
    std::vector<double> vor;     // [nlev * nlat * nlon] relative vorticity [s^-1]
    std::vector<double> abs_vor; // [nlev * nlat * nlon] absolute vorticity f + vor_bar [s^-1]
    std::vector<double> div;     // [nlev * nlat * nlon] divergence [s^-1]
    std::vector<double> T;       // [nlev * nlat * nlon] temperature [K]
    std::vector<double> T_anom;  // [nlev * nlat * nlon] T_bar - T0(sigma) [K]
    std::vector<double> ps;      // [nlat * nlon] surface pressure [Pa]
    std::vector<double> pi;      // [nlat * nlon] ln(ps / p_ref)

    // Horizontal gradients of pi_bar = ln(ps_bar / p_ref) on the sphere:
    //   dpi_dx = (1 / (a cos phi)) d(pi_bar)/d(lambda)
    //   dpi_dy = (1 / a) d(pi_bar)/d(phi)
    std::vector<double> dpi_dx; // [nlat * nlon] [m^-1]
    std::vector<double> dpi_dy; // [nlat * nlon] [m^-1]

    // Precomputed basic-state advective diagnostics:
    //   v_dot_grad_pi[k, j, i] = u_bar * dpi_dx + v_bar * dpi_dy
    //   sigdot_half_tb[(nlev+1), j, i]: basic-state vertical sigma velocity on canonical
    //   half-levels (or normalized sigma velocity on the C API path).
    //   omega_over_p[k, j, i]: discrete compression diagnostic [s^-1].
    std::vector<double> v_dot_grad_pi;  // [nlev * nlat * nlon]
    std::vector<double> sigdot_half_tb; // [(nlev + 1) * nlat * nlon]
    // Discrete adiabatic compression divided by kappa*T. For AS the
    // pressure-advection part uses kappa_hat/kappa (not a raw omega/p diagnostic).
    std::vector<double> omega_over_p; // [nlev * nlat * nlon]

    // Internal C API states store sigdot/h at interior
    // interfaces. User-provided C++ states default to physical sigdot.
    bool sigdot_over_sigma = false;

    OPENLBM_API void allocate(const Grid& g);
    OPENLBM_API void allocate_rest(const Grid& g);
    OPENLBM_API void allocate_3d(const Grid& g);
    OPENLBM_API void release_3d_buffers() noexcept;
    OPENLBM_API std::size_t memory_bytes() const noexcept;
};

} // namespace openlbm

#endif // OPENLBM_STATE_HPP
