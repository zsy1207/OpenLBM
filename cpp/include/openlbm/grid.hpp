#ifndef OPENLBM_GRID_HPP
#define OPENLBM_GRID_HPP

#include <cstddef>
#include <vector>

#include "openlbm/export.hpp"

namespace openlbm {

/** Vertical sigma-coordinate discretization scheme. */
enum class VerticalScheme : int {
    SimmonsBurridge = 0, // Simmons & Burridge (1981) Eq. (3.11)
    LegacyMidpoint = 1,  // Legacy arithmetic midpoint + ln(sh_bot / s_full)
    ArakawaSuarez = 2    // AS Exner hydrostatics and temperature faces, historical top face
};

/** Automatic Gaussian grid sizing convention when nlat == 0 or nlon == 0. */
enum class GridSizingMode : int {
    Smooth = 0,    // Minimal even quadratic nlat and even 5-smooth nlon (2^a * 3^b * 5^c)
    LegacyPow2 = 1 // Legacy v0.1/v0.2 power-of-two nlon and nlat = nlon / 2
};

// Explicit upper bounds on grid dimensions to prevent 32-bit integer overflow
// and excessive memory allocation while supporting high-resolution scientific runs.
inline constexpr int kMaxTruncation = 256;
inline constexpr int kMaxNlev = 256;
inline constexpr int kMaxNlat = 1024;
inline constexpr int kMaxNlon = 2048;

struct ValidatedGridDimensions {
    int T = 0;
    int nlat = 0;
    int nlon = 0;
    int nlev = 0;
    int ncomplex = 0;
    int nmodes = 0;
    int state_size = 0;
};

// Checked 64-bit multiplication helpers. Throw std::invalid_argument on overflow.
OPENLBM_API std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* context);
OPENLBM_API int checked_mul_int(std::size_t a, std::size_t b, const char* context);

// Validate grid dimensions against upper bounds and checked 32-bit/64-bit products.
// Throws std::invalid_argument on invalid or overflowing dimensions.
OPENLBM_API ValidatedGridDimensions
validate_grid_dimensions(int truncation, int nlat_in, int nlon_in, int nlev_in,
                         GridSizingMode grid_sizing_mode = GridSizingMode::Smooth);

/**
 * Horizontal Gaussian grid, triangular spectral truncation indexing,
 * and energy-conserving vertical sigma-coordinate discretization
 * (Simmons & Burridge 1981).
 *
 * Note: The C++ struct layout of Grid is not ABI-stable across releases;
 * downstream C++ consumers must recompile against matching headers when
 * upgrading libopenlbm (or link against the opaque C ABI in c_api.hpp).
 */
struct Grid {
    // Aliases to namespace-level upper bounds
    static constexpr int kMaxTruncation = openlbm::kMaxTruncation;
    static constexpr int kMaxNlev = openlbm::kMaxNlev;
    static constexpr int kMaxNlat = openlbm::kMaxNlat;
    static constexpr int kMaxNlon = openlbm::kMaxNlon;

    // Horizontal dimensions
    int T = 21;    // Triangular spectral truncation (e.g., 21, 42)
    int nlat = 32; // Number of Gaussian latitudes (even)
    int nlon = 64; // Number of longitudes (5-smooth: 2^a * 3^b * 5^c)
    int nlev = 20; // Number of vertical sigma levels

    // Spectral mode counts
    int ncomplex = 0;   // (T + 1) * (T + 2) / 2 complex (m, n) pairs with 0 <= m <= n <= T
    int nmodes = 0;     // (T + 1) * (T + 1) real spectral DOFs per 2D horizontal field
    int state_size = 0; // (3 * nlev + 1) * nmodes

    // Physical constants
    double radius = 6.371e6;
    double omega = 7.292115e-5;
    double gravity = 9.80665;
    double r_gas = 287.05;
    double cp = 1004.64;
    double kappa = 287.05 / 1004.64;
    double p_ref = 100000.0;

    // Gaussian latitude arrays (length nlat, ordered south-to-north: mu[0] < 0 < mu[nlat-1])
    std::vector<double> mu;       // sin(lat)
    std::vector<double> weights;  // Gauss-Legendre weights, sum = 2.0
    std::vector<double> coslat;   // cos(lat) = sqrt(1 - mu^2)
    std::vector<double> lat_rad;  // latitude [rad]
    std::vector<double> lat_deg;  // latitude [deg]
    std::vector<double> coriolis; // f = 2 * omega * mu [s^-1]
    std::vector<double> lon_rad;  // longitude [rad], length nlon
    std::vector<double> lon_deg;  // longitude [deg], length nlon

    // Vertical sigma coordinates (user index order k = 0..nlev-1)
    VerticalScheme vertical_scheme = VerticalScheme::SimmonsBurridge;
    bool sigma_descending = true;   // true if sigma[0] > sigma[nlev-1] (surface-to-top)
    std::vector<double> sigma;      // full-level sigma values, length nlev
    std::vector<double> sigma_half; // half-level interfaces in user order, length nlev + 1
    std::vector<int> top_to_bot;    // maps canonical top(0)..bottom(K-1) -> user index k

    // Canonical top-to-bottom (p = 0..nlev-1, sigma increasing from 0 to 1) arrays:
    std::vector<double> sigma_tb;      // length nlev, strictly increasing
    std::vector<double> sigma_half_tb; // length nlev + 1, [0, ..., 1]
    std::vector<double> dsigma_tb;     // length nlev, sum = 1.0
    std::vector<double> alpha_tb;      // normalized hydrostatic diagonal (AS Exner / kappa)
    std::vector<double> beta_tb;       // remaining interval above full level; zero at top

    // Let h[p] be the upper interface and A[p] the mass-weighted mean
    // divergence above layer p, with A[0] = 0. Carry A instead of h*A:
    // ds*D can underflow even for normal ds and D. All ratios are formed
    // before multiplying by perturbations. At face i, sigdot/h = S - A[i],
    // where S is the full-column mean.
    struct MassFluxLayer {
        double carry, local;             // h[p]/h[p+1], ds[p]/h[p+1]
        double omega_weight;             // log interval * h[p]/ds[p]
        double upper_scale, lower_scale; // h[p]/ds[p], h[p+1]/ds[p]

        double advance(double above, double divergence) const noexcept {
            return carry * above + local * divergence;
        }
    };
    std::vector<MassFluxLayer> mass_flux_tb;

    // Only allocated for the opt-in Arakawa--Suarez discretization. The
    // dimensionless pressure coefficient is kappa_hat/kappa in user order.
    // Temperature face coefficients are in canonical top-to-bottom order.
    // Unlike centered interpolation their sum need not be one.
    struct TemperatureFace {
        double upper = 0.5, lower = 0.5, sum_minus_one = 0.0;
        // Temperature at the face minus the upper level (positive downward).
        double upper_jump(double t_up, double t_down) const noexcept {
            return lower * (t_down - t_up) + sum_minus_one * t_up;
        }
        // Lower level minus the face, with the same downward sign.
        double lower_jump(double t_up, double t_down) const noexcept {
            return upper * (t_down - t_up) - sum_minus_one * t_down;
        }
    };
    // One optional vector keeps the default Grid allocation footprint small.
    // pressure_factor indexes user layers; face indexes canonical interfaces.
    struct ASVerticalEntry {
        double pressure_factor = 1.0;
        TemperatureFace face;
    };
    std::vector<ASVerticalEntry> as_vertical;

    bool uses_as() const noexcept { return vertical_scheme == VerticalScheme::ArakawaSuarez; }
    double pressure_factor(int k) const noexcept {
        return uses_as() ? as_vertical[static_cast<std::size_t>(k)].pressure_factor : 1.0;
    }
    double pressure_r(int k) const noexcept {
        return uses_as() ? r_gas * as_vertical[static_cast<std::size_t>(k)].pressure_factor : r_gas;
    }
    TemperatureFace temperature_face(int i) const noexcept {
        return uses_as() ? as_vertical[static_cast<std::size_t>(i)].face : TemperatureFace{};
    }

    // Same vertical thickness in user index order k = 0..nlev-1
    std::vector<double> dsigma; // length nlev, sum = 1.0

    // Energy-conserving hydrostatic matrix G [nlev x nlev] (row-major, user order):
    //   Phi[k] = sum_l G[k * nlev + l] * T[l]   [m^2 s^-2]
    std::vector<double> hydro_G;

    // Adjoint adiabatic conversion matrix W [nlev x nlev] (row-major, user order):
    //   discrete adiabatic term / (kappa T), part due to divergence:
    //     -sum_l W[k * nlev + l] * D[l]
    // Satisfies sum_k dsigma[k] * D[k] * (G T)[k] == sum_k dsigma[k] * R * T[k] * (W D)[k].
    std::vector<double> omega_W;

    // Spectral mode lookup tables:
    // For m = 0..T, complex modes for n = m..T occupy contiguous indices
    // [m_complex_offset[m] .. m_complex_offset[m] + (T - m)].
    // In real storage (length nmodes):
    //   m == 0: real index = n  (1 double per mode)
    //   m >= 1: real index = m_real_offset[m] + 2 * (n - m)  (Re, Im consecutive)
    std::vector<int> m_complex_offset; // length T + 2
    std::vector<int> m_real_offset;    // length T + 2

    // Spectral Laplacian eigenvalues and inverse eigenvalues (length T + 1, indexed by n)
    std::vector<double> lap;     // -n*(n+1) / a^2
    std::vector<double> inv_lap; // -a^2 / (n*(n+1)) for n>=1, 0 for n==0
    std::vector<double> n_np1;   // n*(n+1)

    // Associated Legendre recurrence coefficients eps(m, n) = sqrt((n^2 - m^2) / (4 n^2 - 1))
    // Indexed for 0 <= m <= T, m <= n <= T + 1:
    //   eps_offset[m] + (n - m)
    std::vector<int> eps_offset;   // length T + 2
    std::vector<double> eps_table; // precomputed eps(m, n)

    // Construct and validate grid. Throws std::invalid_argument on bad inputs.
    OPENLBM_API static Grid create(int truncation, int nlat_in, int nlon_in, int nlev_in,
                                   const double* custom_sigma, double radius, double omega,
                                   double gravity, double r_gas, double cp, double p_ref,
                                   const double* custom_sigma_half = nullptr,
                                   VerticalScheme vertical_scheme = VerticalScheme::SimmonsBurridge,
                                   GridSizingMode grid_sizing_mode = GridSizingMode::Smooth);

    // In canonical order, each layer contributes this normalized hydrostatic
    // interval to every row above it. It is a log interval for SB/midpoint,
    // an Exner interval divided by kappa for AS. No row lies above the top.
    double full_log_interval(int p) const noexcept {
        return p == 0 ? 0.0 : alpha_tb[p] + beta_tb[p];
    }

    inline int complex_idx(int m, int n) const noexcept { return m_complex_offset[m] + (n - m); }

    inline int real_idx(int m, int n) const noexcept {
        return (m == 0) ? n : (m_real_offset[m] + 2 * (n - m));
    }

    inline double eps(int m, int n) const noexcept { return eps_table[eps_offset[m] + (n - m)]; }

    // State vector offsets inside a packed state_spec[state_size]
    inline int vor_offset(int k) const noexcept { return k * nmodes; }
    inline int div_offset(int k) const noexcept { return (nlev + k) * nmodes; }
    inline int temp_offset(int k) const noexcept { return (2 * nlev + k) * nmodes; }
    inline int pi_offset() const noexcept { return 3 * nlev * nmodes; }

    OPENLBM_API std::size_t memory_bytes() const noexcept;
};

// Standard L20 sigma profile (surface to top) and smooth fallback for arbitrary nlev
OPENLBM_API std::vector<double> default_sigma_levels(int nlev);

// Standard atmosphere temperature profile T0(sigma) [K]
OPENLBM_API std::vector<double> default_temperature_profile(const std::vector<double>& sigma);

} // namespace openlbm

#endif // OPENLBM_GRID_HPP
