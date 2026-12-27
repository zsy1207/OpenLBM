#include "baseline_isa_guard.hpp"

#include "openlbm/grid.hpp"
#include "openlbm/state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>

namespace openlbm {

namespace {

// For strictly positive hi >= lo, preserve small relative intervals and
// avoid overflow when the ratio itself cannot be represented.
double positive_log_ratio(double hi, double lo) noexcept {
    const double ratio = (hi - lo) / lo;
    return std::isfinite(ratio) ? std::log1p(ratio) : std::log(hi) - std::log(lo);
}

// expm1(kappa*x)/kappa, evaluated in normalized logarithmic units.
double exner_interval(double kappa, double x) noexcept {
    const double y = kappa * x;
    if (y == 0.0) return x;
    if (std::abs(y) < 0.01) return (std::expm1(y) / y) * x;
    return std::expm1(y) / kappa;
}

bool is_five_smooth(unsigned int x) noexcept {
    if (x == 0U) {
        return false;
    }
    while ((x % 2U) == 0U) {
        x /= 2U;
    }
    while ((x % 3U) == 0U) {
        x /= 3U;
    }
    while ((x % 5U) == 0U) {
        x /= 5U;
    }
    return x == 1U;
}

int next_even_five_smooth(std::uint64_t x) {
    constexpr std::uint64_t kMaxNlonU64 = static_cast<std::uint64_t>(kMaxNlon);
    if (x <= 8ULL) {
        return 8;
    }
    if (x > kMaxNlonU64) {
        throw std::invalid_argument("computed nlon exceeds maximum allowed nlon");
    }
    std::uint64_t best = kMaxNlonU64 + 1ULL;
    for (std::uint64_t p2 = 2ULL; p2 <= kMaxNlonU64; p2 *= 2ULL) {
        for (std::uint64_t p23 = p2; p23 <= kMaxNlonU64; p23 *= 3ULL) {
            for (std::uint64_t val = p23; val <= kMaxNlonU64; val *= 5ULL) {
                if (val >= x && val < best) {
                    best = val;
                }
            }
        }
    }
    if (best > kMaxNlonU64) {
        throw std::invalid_argument("computed nlon exceeds maximum allowed nlon");
    }
    return static_cast<int>(best);
}

int next_power_of_two(std::uint64_t x) {
    constexpr std::uint64_t kMaxNlonU64 = static_cast<std::uint64_t>(kMaxNlon);
    if (x == 0) {
        return 1;
    }
    if (x > kMaxNlonU64) {
        throw std::invalid_argument("computed nlon exceeds maximum allowed nlon");
    }
    // Use a simple shift loop rather than std::bit_ceil so portable baseline
    // builds never inline MSVC's runtime-dispatched __lzcnt64 into .lbmbase.
    std::uint64_t p = 1;
    while (p < x) {
        p <<= 1;
    }
    if (p > kMaxNlonU64) {
        throw std::invalid_argument("computed nlon exceeds maximum allowed nlon");
    }
    return static_cast<int>(p);
}

// Compute Gauss-Legendre nodes mu in (-1, 1) (ascending south-to-north)
// and weights summing to 2.0 to full IEEE-754 double precision.
void compute_gauss_legendre(int n, std::vector<double>& mu, std::vector<double>& w) {
    mu.assign(static_cast<std::size_t>(n), 0.0);
    w.assign(static_cast<std::size_t>(n), 0.0);

    const int half = (n + 1) / 2;
    for (int i = 0; i < half; ++i) {
        // Initial guess (Bogaert / Golub-Welsch asymptotic formula)
        double z = std::cos(std::numbers::pi * (static_cast<double>(i) + 0.75) /
                            (static_cast<double>(n) + 0.5));
        double pp = 0.0;
        for (int iter = 0; iter < 50; ++iter) {
            double p0 = 1.0;
            double p1 = z;
            for (int k = 2; k <= n; ++k) {
                double p2 = ((2.0 * k - 1.0) * z * p1 - (k - 1.0) * p0) / static_cast<double>(k);
                p0 = p1;
                p1 = p2;
            }
            pp = static_cast<double>(n) * (z * p1 - p0) / (z * z - 1.0);
            double dz = p1 / pp;
            z -= dz;
            if (std::abs(dz) <= 1e-15 * (1.0 + std::abs(z))) {
                break;
            }
        }
        // z > 0 is the Northern Hemisphere root (largest first when i=0)
        const double weight = 2.0 / ((1.0 - z * z) * pp * pp);
        // Place south-to-north: index i gets -z, index (n - 1 - i) gets +z
        mu[static_cast<std::size_t>(i)] = -z;
        mu[static_cast<std::size_t>(n - 1 - i)] = z;
        w[static_cast<std::size_t>(i)] = weight;
        w[static_cast<std::size_t>(n - 1 - i)] = weight;
    }
}

bool is_default_l20_sigma_tb(const std::vector<double>& sigma_tb) {
    if (sigma_tb.size() != 20) {
        return false;
    }
    static constexpr double kDefaultL20TB[20] = {
        0.00829901, 0.0248800, 0.0349146, 0.0449337, 0.0598005, 0.0846830, 0.12440,
        0.17457,    0.22953,   0.29450,   0.36948,   0.45447,   0.54946,   0.64954,
        0.74468,    0.82977,   0.89988,   0.94995,   0.97999,   0.99500};
    constexpr double kTol = 1e-9;
    for (std::size_t p = 0; p < 20; ++p) {
        if (std::abs(sigma_tb[p] - kDefaultL20TB[p]) > kTol) {
            return false;
        }
    }
    return true;
}

} // namespace

std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* context) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::invalid_argument(std::string("size_t overflow computing ") + context);
    }
    return a * b;
}

int checked_mul_int(std::size_t a, std::size_t b, const char* context) {
    const std::size_t prod = checked_mul_size(a, b, context);
    if (prod > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("32-bit int overflow computing ") + context);
    }
    return static_cast<int>(prod);
}

ValidatedGridDimensions validate_grid_dimensions(int truncation, int nlat_in, int nlon_in,
                                                 int nlev_in, GridSizingMode grid_sizing_mode) {
    if (truncation < 1 || truncation > kMaxTruncation) {
        throw std::invalid_argument("truncation must be in [1, " + std::to_string(kMaxTruncation) +
                                    "]");
    }
    if (nlev_in < 1 || nlev_in > kMaxNlev) {
        throw std::invalid_argument("nlev must be in [1, " + std::to_string(kMaxNlev) + "]");
    }
    if (grid_sizing_mode != GridSizingMode::Smooth &&
        grid_sizing_mode != GridSizingMode::LegacyPow2) {
        throw std::invalid_argument("invalid grid_sizing_mode");
    }

    const std::uint64_t T64 = static_cast<std::uint64_t>(truncation);
    if (nlon_in < 0) {
        throw std::invalid_argument("nlon must be 0 (auto) or positive");
    }
    if (nlat_in < 0) {
        throw std::invalid_argument("nlat must be 0 (auto) or positive");
    }

    int nlat = 0;
    int nlon = 0;
    if (grid_sizing_mode == GridSizingMode::Smooth) {
        if (nlat_in == 0) {
            std::uint64_t min_nlat = (3ULL * T64 + 2ULL) / 2ULL; // ceil((3*T + 1) / 2)
            if ((min_nlat & 1ULL) != 0ULL) {
                ++min_nlat;
            }
            if (min_nlat > static_cast<std::uint64_t>(kMaxNlat)) {
                throw std::invalid_argument("computed nlat exceeds maximum allowed nlat (" +
                                            std::to_string(kMaxNlat) + ")");
            }
            nlat = static_cast<int>(min_nlat);
        } else {
            if (nlat_in > kMaxNlat) {
                throw std::invalid_argument("nlat must be <= " + std::to_string(kMaxNlat));
            }
            if (static_cast<std::uint64_t>(nlat_in) < T64 + 1ULL || (nlat_in % 2) != 0) {
                throw std::invalid_argument("nlat must be even and >= T + 1");
            }
            nlat = nlat_in;
        }

        if (nlon_in == 0) {
            std::uint64_t min_nlon = 3ULL * T64 + 1ULL;
            if (nlat_in == 0) {
                const std::uint64_t twice_nlat = 2ULL * static_cast<std::uint64_t>(nlat);
                if (twice_nlat > min_nlon) {
                    min_nlon = twice_nlat;
                }
            }
            nlon = next_even_five_smooth(min_nlon);
        } else {
            if (nlon_in > kMaxNlon) {
                throw std::invalid_argument("nlon must be <= " + std::to_string(kMaxNlon));
            }
            if (nlon_in < 4 || !is_five_smooth(static_cast<unsigned int>(nlon_in)) ||
                static_cast<std::uint64_t>(nlon_in) < 2ULL * T64 + 2ULL) {
                throw std::invalid_argument(
                    "nlon must be 5-smooth (2^a * 3^b * 5^c), >= 4, and >= 2*T + 2");
            }
            nlon = nlon_in;
        }
    } else {
        if (nlon_in == 0) {
            const std::uint64_t min_nlon = 3ULL * T64 + 1ULL;
            nlon = next_power_of_two(min_nlon);
            if (nlon < 8) nlon = 8;
        } else {
            if (nlon_in > kMaxNlon) {
                throw std::invalid_argument("nlon must be <= " + std::to_string(kMaxNlon));
            }
            if (nlon_in < 4 || !is_five_smooth(static_cast<unsigned int>(nlon_in)) ||
                static_cast<std::uint64_t>(nlon_in) < 2ULL * T64 + 2ULL) {
                throw std::invalid_argument(
                    "nlon must be 5-smooth (2^a * 3^b * 5^c), >= 4, and >= 2*T + 2");
            }
            nlon = nlon_in;
        }

        if (nlat_in == 0) {
            nlat = nlon / 2;
            if (static_cast<std::uint64_t>(nlat) < T64 + 2ULL) {
                nlat = static_cast<int>(((T64 + 3ULL) / 2ULL) * 2ULL);
            }
            if ((nlat % 2) != 0) {
                ++nlat;
            }
            if (nlat > kMaxNlat) {
                throw std::invalid_argument("computed nlat exceeds maximum allowed nlat (" +
                                            std::to_string(kMaxNlat) + ")");
            }
        } else {
            if (nlat_in > kMaxNlat) {
                throw std::invalid_argument("nlat must be <= " + std::to_string(kMaxNlat));
            }
            if (static_cast<std::uint64_t>(nlat_in) < T64 + 1ULL || (nlat_in % 2) != 0) {
                throw std::invalid_argument("nlat must be even and >= T + 1");
            }
            nlat = nlat_in;
        }
    }

    const std::size_t t_plus_1 = static_cast<std::size_t>(truncation) + 1U;
    const std::size_t t_plus_2 = static_cast<std::size_t>(truncation) + 2U;
    const std::size_t ncomplex_sz = checked_mul_size(t_plus_1, t_plus_2, "ncomplex") / 2U;
    if (ncomplex_sz > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("32-bit int overflow computing ncomplex");
    }
    const int ncomplex = static_cast<int>(ncomplex_sz);
    const int nmodes = checked_mul_int(t_plus_1, t_plus_1, "nmodes");

    const std::size_t nlev_sz = static_cast<std::size_t>(nlev_in);
    const std::size_t nfields = checked_mul_size(3U, nlev_sz, "3 * nlev") + 1U;
    const int state_size = checked_mul_int(nfields, static_cast<std::size_t>(nmodes), "state_size");

    // Verify grid and vertical matrix products fit safely in int and size_t
    const int ngrid2d = checked_mul_int(static_cast<std::size_t>(nlat),
                                        static_cast<std::size_t>(nlon), "nlat * nlon");
    (void)checked_mul_size(nlev_sz + 1U, static_cast<std::size_t>(ngrid2d),
                           "(nlev + 1) * nlat * nlon");
    (void)checked_mul_int(nlev_sz, nlev_sz, "nlev * nlev");

    ValidatedGridDimensions dims;
    dims.T = truncation;
    dims.nlat = nlat;
    dims.nlon = nlon;
    dims.nlev = nlev_in;
    dims.ncomplex = ncomplex;
    dims.nmodes = nmodes;
    dims.state_size = state_size;
    return dims;
}

std::vector<double> default_sigma_levels(int nlev) {
    if (nlev == 20) {
        // Standard LBM 20-level sigma grid (surface to stratosphere)
        return {0.99500,   0.97999,   0.94995,   0.89988,   0.82977,   0.74468,   0.64954,
                0.54946,   0.45447,   0.36948,   0.29450,   0.22953,   0.17457,   0.12440,
                0.0846830, 0.0598005, 0.0449337, 0.0349146, 0.0248800, 0.00829901};
    }
    if (nlev <= 0 || nlev > kMaxNlev) {
        throw std::invalid_argument("nlev must be in [1, " + std::to_string(kMaxNlev) + "]");
    }
    if (nlev == 1) {
        return {0.5};
    }
    // Smooth stretched surface-to-top profile in (0, 1)
    std::vector<double> sig(static_cast<std::size_t>(nlev));
    for (int k = 0; k < nlev; ++k) {
        // s runs from ~0 (surface) to ~1 (top)
        double s = (static_cast<double>(k) + 0.5) / static_cast<double>(nlev);
        // Mildly stretched near surface and top: sigma in (0.01, 0.995)
        double val = 1.0 - 0.99 * std::pow(s, 1.15);
        sig[static_cast<std::size_t>(k)] = std::clamp(val, 1e-3, 0.999);
    }
    return sig;
}

std::vector<double> default_temperature_profile(const std::vector<double>& sigma) {
    // US Standard Atmosphere-inspired dry profile on sigma levels (stable lapse rate)
    // T(sigma) ~ 288 * sigma^(R*gamma/g) in troposphere (sigma >= 0.22),
    // smoothly transitioning to ~216.65 K lower stratosphere and slight warming aloft.
    std::vector<double> T0(sigma.size(), 250.0);
    constexpr double kT_sfc = 288.15;
    constexpr double kExp = 0.190263; // R * 0.0065 / g
    for (std::size_t k = 0; k < sigma.size(); ++k) {
        double s = std::clamp(sigma[k], 1e-4, 1.0);
        if (s >= 0.22) {
            T0[k] = kT_sfc * std::pow(s, kExp);
        } else if (s >= 0.05) {
            // Isothermal lower stratosphere ~216.65 K
            double t_trop = kT_sfc * std::pow(0.22, kExp);
            T0[k] = t_trop;
        } else {
            // Gentle stratospheric warming above 50 hPa
            double t_trop = kT_sfc * std::pow(0.22, kExp);
            T0[k] = t_trop + 12.0 * std::log(0.05 / s);
        }
    }
    return T0;
}

Grid Grid::create(int truncation, int nlat_in, int nlon_in, int nlev_in, const double* custom_sigma,
                  double radius, double omega, double gravity, double r_gas, double cp,
                  double p_ref, const double* custom_sigma_half, VerticalScheme vertical_scheme,
                  GridSizingMode grid_sizing_mode) {
    const ValidatedGridDimensions dims =
        validate_grid_dimensions(truncation, nlat_in, nlon_in, nlev_in, grid_sizing_mode);
    const auto is_finite_pos = [](double v) noexcept { return std::isfinite(v) && v > 0.0; };
    if (!is_finite_pos(radius) || !is_finite_pos(gravity) || !is_finite_pos(r_gas) ||
        !is_finite_pos(cp) || !is_finite_pos(p_ref)) {
        throw std::invalid_argument("physical constants must be finite and positive");
    }
    if (!std::isfinite(omega)) {
        throw std::invalid_argument("omega must be finite");
    }

    if (vertical_scheme != VerticalScheme::SimmonsBurridge &&
        vertical_scheme != VerticalScheme::LegacyMidpoint &&
        vertical_scheme != VerticalScheme::ArakawaSuarez) {
        throw std::invalid_argument("invalid vertical_scheme");
    }

    Grid g;
    g.T = dims.T;
    g.nlat = dims.nlat;
    g.nlon = dims.nlon;
    g.nlev = dims.nlev;
    g.ncomplex = dims.ncomplex;
    g.nmodes = dims.nmodes;
    g.state_size = dims.state_size;
    g.vertical_scheme = vertical_scheme;
    g.radius = radius;
    g.omega = omega;
    g.gravity = gravity;
    g.r_gas = r_gas;
    g.cp = cp;
    g.kappa = r_gas / cp;
    if (g.uses_as() && !is_finite_pos(g.kappa)) {
        throw std::invalid_argument("Arakawa-Suarez requires a representable positive R/Cp");
    }
    g.p_ref = p_ref;

    g.m_complex_offset.resize(static_cast<std::size_t>(g.T + 2), 0);
    g.m_real_offset.resize(static_cast<std::size_t>(g.T + 2), 0);

    int c_off = 0;
    int r_off = 0;
    for (int m = 0; m <= g.T; ++m) {
        g.m_complex_offset[static_cast<std::size_t>(m)] = c_off;
        g.m_real_offset[static_cast<std::size_t>(m)] = r_off;
        const int count = g.T - m + 1;
        c_off += count;
        r_off += (m == 0) ? count : (2 * count);
    }
    g.m_complex_offset[static_cast<std::size_t>(g.T + 1)] = c_off;
    g.m_real_offset[static_cast<std::size_t>(g.T + 1)] = r_off;

    // Laplacian eigenvalues
    const double inv_a2 = 1.0 / (g.radius * g.radius);
    const double a2 = g.radius * g.radius;
    g.lap.resize(static_cast<std::size_t>(g.T + 1), 0.0);
    g.inv_lap.resize(static_cast<std::size_t>(g.T + 1), 0.0);
    g.n_np1.resize(static_cast<std::size_t>(g.T + 1), 0.0);
    for (int n = 0; n <= g.T; ++n) {
        double nn = static_cast<double>(n) * static_cast<double>(n + 1);
        g.n_np1[static_cast<std::size_t>(n)] = nn;
        g.lap[static_cast<std::size_t>(n)] = -nn * inv_a2;
        g.inv_lap[static_cast<std::size_t>(n)] = (n > 0) ? (-a2 / nn) : 0.0;
    }

    // Precompute eps(m, n) = sqrt((n^2 - m^2) / (4*n^2 - 1)) for 0<=m<=T, m<=n<=T+1
    g.eps_offset.resize(static_cast<std::size_t>(g.T + 2), 0);
    int e_off = 0;
    for (int m = 0; m <= g.T; ++m) {
        g.eps_offset[static_cast<std::size_t>(m)] = e_off;
        e_off += (g.T + 1 - m + 1);
    }
    g.eps_offset[static_cast<std::size_t>(g.T + 1)] = e_off;
    g.eps_table.assign(static_cast<std::size_t>(e_off), 0.0);
    for (int m = 0; m <= g.T; ++m) {
        for (int n = m; n <= g.T + 1; ++n) {
            double val = 0.0;
            if (n > m) {
                double nd = static_cast<double>(n);
                double md = static_cast<double>(m);
                val = std::sqrt((nd * nd - md * md) / (4.0 * nd * nd - 1.0));
            }
            g.eps_table[static_cast<std::size_t>(g.eps_offset[static_cast<std::size_t>(m)] +
                                                 (n - m))] = val;
        }
    }

    // Gaussian latitudes & quadrature weights
    compute_gauss_legendre(g.nlat, g.mu, g.weights);
    g.coslat.resize(static_cast<std::size_t>(g.nlat));
    g.lat_rad.resize(static_cast<std::size_t>(g.nlat));
    g.lat_deg.resize(static_cast<std::size_t>(g.nlat));
    g.coriolis.resize(static_cast<std::size_t>(g.nlat));

    for (int j = 0; j < g.nlat; ++j) {
        const std::size_t ju = static_cast<std::size_t>(j);
        const double m = g.mu[ju];
        const double c2 = 1.0 - m * m;
        g.coslat[ju] = std::sqrt(c2);
        g.lat_rad[ju] = std::asin(m);
        g.lat_deg[ju] = g.lat_rad[ju] * (180.0 / std::numbers::pi);
        g.coriolis[ju] = 2.0 * g.omega * m;
    }

    g.lon_rad.resize(static_cast<std::size_t>(g.nlon));
    g.lon_deg.resize(static_cast<std::size_t>(g.nlon));
    for (int i = 0; i < g.nlon; ++i) {
        const std::size_t iu = static_cast<std::size_t>(i);
        g.lon_rad[iu] =
            (2.0 * std::numbers::pi * static_cast<double>(i)) / static_cast<double>(g.nlon);
        g.lon_deg[iu] = (360.0 * static_cast<double>(i)) / static_cast<double>(g.nlon);
    }

    // Vertical sigma coordinates
    if (custom_sigma != nullptr) {
        g.sigma.assign(custom_sigma, custom_sigma + g.nlev);
    } else {
        g.sigma = default_sigma_levels(g.nlev);
    }

    for (int k = 0; k < g.nlev; ++k) {
        double s = g.sigma[static_cast<std::size_t>(k)];
        if (!(s > 0.0 && s < 1.0)) {
            throw std::invalid_argument("all sigma levels must be strictly in (0, 1)");
        }
    }

    if (g.nlev == 1) {
        g.sigma_descending = true;
    } else {
        g.sigma_descending = (g.sigma[0] > g.sigma[static_cast<std::size_t>(g.nlev - 1)]);
        for (int k = 0; k + 1 < g.nlev; ++k) {
            double s0 = g.sigma[static_cast<std::size_t>(k)];
            double s1 = g.sigma[static_cast<std::size_t>(k + 1)];
            if (g.sigma_descending && !(s0 > s1)) {
                throw std::invalid_argument("sigma levels must be strictly monotonic");
            }
            if (!g.sigma_descending && !(s0 < s1)) {
                throw std::invalid_argument("sigma levels must be strictly monotonic");
            }
        }
    }

    const int K = g.nlev;
    g.top_to_bot.resize(static_cast<std::size_t>(K));
    g.sigma_tb.resize(static_cast<std::size_t>(K));

    for (int p = 0; p < K; ++p) {
        int k = g.sigma_descending ? (K - 1 - p) : p;
        g.top_to_bot[static_cast<std::size_t>(p)] = k;
        g.sigma_tb[static_cast<std::size_t>(p)] = g.sigma[static_cast<std::size_t>(k)];
    }

    // Half-level interfaces in canonical top-to-bottom order: 0 < s_half[1] < ... < 1
    g.sigma_half_tb.resize(static_cast<std::size_t>(K + 1));
    if (custom_sigma_half != nullptr) {
        std::vector<double> sh_in(custom_sigma_half, custom_sigma_half + (K + 1));
        for (int p = 0; p <= K; ++p) {
            if (!std::isfinite(sh_in[static_cast<std::size_t>(p)])) {
                throw std::invalid_argument("sigma_half values must be finite");
            }
        }
        const bool sh_descending = (sh_in[0] > sh_in[static_cast<std::size_t>(K)]);
        for (int p = 0; p < K; ++p) {
            const double a = sh_in[static_cast<std::size_t>(p)];
            const double b = sh_in[static_cast<std::size_t>(p + 1)];
            if (sh_descending && !(a > b)) {
                throw std::invalid_argument("sigma_half must be strictly monotonic");
            }
            if (!sh_descending && !(a < b)) {
                throw std::invalid_argument("sigma_half must be strictly monotonic");
            }
        }
        for (int p = 0; p <= K; ++p) {
            const int src = sh_descending ? (K - p) : p;
            g.sigma_half_tb[static_cast<std::size_t>(p)] = sh_in[static_cast<std::size_t>(src)];
        }
        constexpr double kEndpointTol = 1e-12;
        if (std::abs(g.sigma_half_tb[0] - 0.0) > kEndpointTol ||
            std::abs(g.sigma_half_tb[static_cast<std::size_t>(K)] - 1.0) > kEndpointTol) {
            throw std::invalid_argument("sigma_half endpoints must be 0.0 and 1.0");
        }
        g.sigma_half_tb[0] = 0.0;
        g.sigma_half_tb[static_cast<std::size_t>(K)] = 1.0;

        for (int p = 0; p < K; ++p) {
            const std::size_t pu = static_cast<std::size_t>(p);
            const double s_full = g.sigma_tb[pu];
            if (!(g.sigma_half_tb[pu] < s_full && s_full < g.sigma_half_tb[pu + 1])) {
                throw std::invalid_argument(
                    "sigma_half must strictly bracket every full sigma level");
            }
        }
    } else if ((vertical_scheme == VerticalScheme::SimmonsBurridge || g.uses_as()) &&
               is_default_l20_sigma_tb(g.sigma_tb)) {
        // Exact CCSR/NIES L20 half-level interfaces (top to surface)
        g.sigma_half_tb = {0.00, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10, 0.15, 0.20, 0.26, 0.33,
                           0.41, 0.50, 0.60, 0.70, 0.79, 0.87, 0.93, 0.97, 0.99, 1.00};
    } else {
        g.sigma_half_tb[0] = 0.0;
        for (int p = 0; p + 1 < K; ++p) {
            g.sigma_half_tb[static_cast<std::size_t>(p + 1)] =
                0.5 * (g.sigma_tb[static_cast<std::size_t>(p)] +
                       g.sigma_tb[static_cast<std::size_t>(p + 1)]);
        }
        g.sigma_half_tb[static_cast<std::size_t>(K)] = 1.0;
    }

    // Store half-level interfaces in user orientation (matching sigma_descending)
    g.sigma_half.resize(static_cast<std::size_t>(K + 1));
    for (int p = 0; p <= K; ++p) {
        const int dst = g.sigma_descending ? (K - p) : p;
        g.sigma_half[static_cast<std::size_t>(dst)] = g.sigma_half_tb[static_cast<std::size_t>(p)];
    }

    g.dsigma_tb.resize(static_cast<std::size_t>(K));
    g.mass_flux_tb.resize(static_cast<std::size_t>(K));
    g.alpha_tb.resize(static_cast<std::size_t>(K));
    g.beta_tb.resize(static_cast<std::size_t>(K), 0.0);
    g.dsigma.resize(static_cast<std::size_t>(K));
    if (g.uses_as()) {
        g.as_vertical.resize(static_cast<std::size_t>(K + 1));
    }

    for (int p = 0; p < K; ++p) {
        const std::size_t pu = static_cast<std::size_t>(p);
        const double sh_top = g.sigma_half_tb[pu];
        const double sh_bot = g.sigma_half_tb[pu + 1];
        const double s_full = g.sigma_tb[pu];
        g.dsigma_tb[pu] = sh_bot - sh_top;
        if (vertical_scheme == VerticalScheme::SimmonsBurridge) {
            if (p == 0) {
                g.alpha_tb[pu] = std::log(2.0);
                g.beta_tb[pu] = 0.0;
            } else {
                // For thin layers both sh_bot / sh_top and 1 - log(1+x)/x
                // lose significant digits. Evaluate the latter by its series
                // near zero (first omitted term <= x^9 / 10).
                const double x = g.dsigma_tb[pu] / sh_top;
                const double ln_ratio =
                    std::isfinite(x) ? std::log1p(x) : std::log(sh_bot) - std::log(sh_top);
                if (x < 0.01) {
                    double sum = 0.0;
                    for (int i = 8; i >= 1; --i) {
                        sum = x * (1.0 / (i + 1) - sum);
                    }
                    g.alpha_tb[pu] = sum;
                } else {
                    g.alpha_tb[pu] = 1.0 - ln_ratio / x;
                }
                g.beta_tb[pu] = ln_ratio - g.alpha_tb[pu];
            }
        } else if (g.uses_as()) {
            // Arakawa & Suarez (1983). Integrate the Exner representation
            // of hydrostatic balance from each full level to its faces.
            // Divide by kappa so G retains its existing R-scaled convention.
            if (!(sh_top < s_full && s_full < sh_bot)) {
                throw std::invalid_argument("AS sigma_half must strictly bracket full levels");
            }
            g.alpha_tb[pu] = exner_interval(g.kappa, positive_log_ratio(sh_bot, s_full));
            g.beta_tb[pu] =
                p > 0 ? -exner_interval(g.kappa, -positive_log_ratio(s_full, sh_top)) : 0.0;
            const double d = g.dsigma_tb[pu];
            const double factor = (sh_bot / d) * g.alpha_tb[pu] + (sh_top / d) * g.beta_tb[pu];
            if (!is_finite_pos(g.alpha_tb[pu]) || !std::isfinite(g.beta_tb[pu]) ||
                !is_finite_pos(factor) || !is_finite_pos(g.r_gas * factor)) {
                throw std::invalid_argument("unrepresentable Arakawa-Suarez sigma coefficients");
            }
            g.as_vertical[static_cast<std::size_t>(g.top_to_bot[pu])].pressure_factor = factor;
        } else {
            g.alpha_tb[pu] = std::log(sh_bot / s_full);
            g.beta_tb[pu] = (p > 0) ? std::log(s_full / sh_top) : 0.0;
        }
        const double ds = g.dsigma_tb[pu];
        g.dsigma[static_cast<std::size_t>(g.top_to_bot[pu])] = ds;
        const double upper = sh_top / ds;
        g.mass_flux_tb[pu] = {sh_top / sh_bot, ds / sh_bot, g.full_log_interval(p) * upper, upper,
                              sh_bot / ds};
    }

    if (g.uses_as()) {
        // AS interface temperature weights. The historical model uses
        // centered interpolation at the top internal face (i == 1).
        // At other faces, do not normalize the two weights: the Exner
        // discretization gives a different invariant than constant T.
        for (int i = 2; i < K; ++i) {
            const std::size_t up = static_cast<std::size_t>(i - 1);
            const std::size_t dn = static_cast<std::size_t>(i);
            const double log_ratio = positive_log_ratio(g.sigma_tb[dn], g.sigma_tb[up]);
            const double denom_up = -exner_interval(g.kappa, -log_ratio);
            const double denom_dn = exner_interval(g.kappa, log_ratio);
            const double wu = g.alpha_tb[up] / denom_up;
            const double wd = g.beta_tb[dn] / denom_dn;
            if (!is_finite_pos(denom_up) || !is_finite_pos(denom_dn) || !is_finite_pos(wu) ||
                !is_finite_pos(wd) || !std::isfinite(wu + wd)) {
                throw std::invalid_argument("unrepresentable Arakawa-Suarez temperature weights");
            }
            g.as_vertical[dn].face = {wu, wd, (wu + wd) - 1.0};
        }
        for (const auto& f : g.mass_flux_tb) {
            if (!std::isfinite(f.omega_weight) || !std::isfinite(f.upper_scale) ||
                !std::isfinite(f.lower_scale)) {
                throw std::invalid_argument(
                    "unrepresentable Arakawa-Suarez mass flux coefficients");
            }
        }
    }

    // Energy-conserving hydrostatic matrix G and adjoint adiabatic matrix W (in user order)
    // In canonical top-to-bottom order:
    //   Phi_p = R_d * [ alpha_p * T_p + sum_{q = p+1}^{K-1} (alpha_q + beta_q) * T_q ]
    //   W_{q, p} = (1 / (R_d * dsigma_q)) * G_{p, q} * dsigma_p
    const std::size_t K_sz = static_cast<std::size_t>(K);
    g.hydro_G.assign(K_sz * K_sz, 0.0);
    g.omega_W.assign(K_sz * K_sz, 0.0);

    for (int p = 0; p < K; ++p) {
        const int kp = g.top_to_bot[static_cast<std::size_t>(p)];
        const double dp = g.dsigma_tb[static_cast<std::size_t>(p)];
        for (int q = p; q < K; ++q) {
            const int kq = g.top_to_bot[static_cast<std::size_t>(q)];
            const double dq = g.dsigma_tb[static_cast<std::size_t>(q)];
            const double coeff = (q == p) ? g.alpha_tb[static_cast<std::size_t>(p)]
                                          : (g.alpha_tb[static_cast<std::size_t>(q)] +
                                             g.beta_tb[static_cast<std::size_t>(q)]);
            const double G_pq = g.r_gas * coeff;
            g.hydro_G[static_cast<std::size_t>(kp) * K_sz + static_cast<std::size_t>(kq)] = G_pq;
            // Adjoint conversion: (omega / p)_div[kq] = - sum_kp W[kq, kp] * D[kp]
            const double W_qp = coeff * (dp / dq);
            if (g.uses_as() && (!std::isfinite(G_pq) || !std::isfinite(W_qp))) {
                throw std::invalid_argument("unrepresentable Arakawa-Suarez hydrostatic matrix");
            }
            g.omega_W[static_cast<std::size_t>(kq) * K_sz + static_cast<std::size_t>(kp)] = W_qp;
        }
    }

    return g;
}

std::size_t Grid::memory_bytes() const noexcept {
    auto vbytes = [](const auto& v) {
        return v.capacity() * sizeof(typename std::decay_t<decltype(v)>::value_type);
    };
    return sizeof(Grid) + vbytes(mu) + vbytes(weights) + vbytes(coslat) + vbytes(lat_rad) +
           vbytes(lat_deg) + vbytes(coriolis) + vbytes(lon_rad) + vbytes(lon_deg) + vbytes(sigma) +
           vbytes(sigma_half) + vbytes(top_to_bot) + vbytes(sigma_tb) + vbytes(sigma_half_tb) +
           vbytes(dsigma_tb) + vbytes(alpha_tb) + vbytes(beta_tb) + vbytes(dsigma) +
           vbytes(mass_flux_tb) + vbytes(as_vertical) + vbytes(hydro_G) + vbytes(omega_W) +
           vbytes(m_complex_offset) + vbytes(m_real_offset) + vbytes(lap) + vbytes(inv_lap) +
           vbytes(n_np1) + vbytes(eps_offset) + vbytes(eps_table);
}

void Config::populate_default_damping() {
    // Default OpenLBM linear damping profiles (biharmonic e-folding time 24 h):
    // - Strong PBL friction & thermal damping near surface (sigma > 0.70, ~1 day at surface)
    // - Free-tropospheric baseline damping (20 days for momentum, 15 days for T)
    // - Upper stratospheric sponge layer (sigma < 0.06, ~2 days at top)
    constexpr double kDay = 86400.0;
    const std::size_t n = sigma.size();
    rayleigh_vor.resize(n);
    rayleigh_div.resize(n);
    newtonian_T.resize(n);

    for (std::size_t k = 0; k < n; ++k) {
        const double s = sigma[k];
        // Smooth boundary-layer ramp + free-troposphere baseline + top sponge
        double pbl = (s > 0.70) ? std::pow((s - 0.70) / 0.30, 2.0) : 0.0;
        double top = (s < 0.06) ? std::pow((0.06 - s) / 0.06, 2.0) : 0.0;

        double rate_mom =
            (1.0 / (20.0 * kDay)) + pbl * (1.0 / (1.0 * kDay)) + top * (1.0 / (2.0 * kDay));
        double rate_T =
            (1.0 / (15.0 * kDay)) + pbl * (1.0 / (1.0 * kDay)) + top * (1.0 / (2.0 * kDay));

        rayleigh_vor[k] = rate_mom;
        rayleigh_div[k] = rate_mom;
        newtonian_T[k] = rate_T;
    }
}

Config Config::make_default(int truncation, int nlev) {
    (void)validate_grid_dimensions(truncation, 0, 0, nlev);
    Config cfg;
    cfg.truncation = truncation;
    cfg.nlat = 0;
    cfg.nlon = 0;
    cfg.nlev = nlev;
    cfg.sigma = default_sigma_levels(nlev);
    cfg.populate_default_damping();
    return cfg;
}

void fill_experimental_weak_ft_damping_profiles(const std::vector<double>& sigma,
                                                std::vector<double>& rayleigh_vor,
                                                std::vector<double>& rayleigh_div,
                                                std::vector<double>& newtonian_T,
                                                double& hdiff_efold_sec) {
    if (sigma.empty() || sigma.size() > static_cast<std::size_t>(kMaxNlev)) {
        throw std::invalid_argument("sigma length must be in [1, " + std::to_string(kMaxNlev) +
                                    "]");
    }

    // Experimental weak free-tropospheric damping preset defined by explicit
    // (sigma, tau_days) knots sorted from top-of-atmosphere to surface, with
    // piecewise-linear interpolation in tau_days (clamped outside [0.010, 0.899])
    // so any vertical grid (20-level or custom) is mapped smoothly by sigma value.
    // Note: This is an experimental L20-style weak free-tropospheric profile and
    // is NOT a reproduction of Watanabe & Kimoto (2000, QJRMS Appendix B p.3365,
    // which uses a 5-level model and a 1-day truncation-scale biharmonic damping time).
    //
    // Knot table (sigma -> tau_days, applied identically to vor, div, and T):
    //   sigma <= 0.010 :  0.5 d (stratospheric sponge top)
    //   sigma  = 0.025 :  1.0 d
    //   sigma  = 0.035 :  5.0 d
    //   sigma  = 0.045 : 15.0 d
    //   0.059 <= sigma <= 0.650 : 30.0 d (weak free-tropospheric damping)
    //   sigma  = 0.74468 : 15.0 d (PBL transition)
    //   sigma  = 0.82977 :  5.0 d (PBL transition)
    //   sigma >= 0.899   :  1.0 d (surface PBL, covering L20's 0.89988..0.995)
    // Biharmonic hyper-diffusion e-folding time at wavenumber T: 6 hours (21600 s).
    constexpr double kDay = 86400.0;
    constexpr double kExperimentalHdiffEfoldSec = 21600.0;
    constexpr int kNumKnots = 9;
    constexpr double kKnotSigma[kNumKnots] = {0.010, 0.025,   0.035,   0.045, 0.059,
                                              0.650, 0.74468, 0.82977, 0.899};
    constexpr double kKnotTauDays[kNumKnots] = {0.5, 1.0, 5.0, 15.0, 30.0, 30.0, 15.0, 5.0, 1.0};

    const std::size_t nlev = sigma.size();
    rayleigh_vor.resize(nlev);
    rayleigh_div.resize(nlev);
    newtonian_T.resize(nlev);

    for (std::size_t k = 0; k < nlev; ++k) {
        const double s = sigma[k];
        if (!std::isfinite(s) || s <= 0.0 || s >= 1.0) {
            throw std::invalid_argument("sigma values must be finite and in (0, 1)");
        }

        double tau_days = 0.0;
        if (s <= kKnotSigma[0]) {
            tau_days = kKnotTauDays[0];
        } else if (s >= kKnotSigma[kNumKnots - 1]) {
            tau_days = kKnotTauDays[kNumKnots - 1];
        } else {
            for (int i = 0; i < kNumKnots - 1; ++i) {
                if (s <= kKnotSigma[i + 1]) {
                    const double t = (s - kKnotSigma[i]) / (kKnotSigma[i + 1] - kKnotSigma[i]);
                    tau_days = kKnotTauDays[i] + t * (kKnotTauDays[i + 1] - kKnotTauDays[i]);
                    break;
                }
            }
        }

        const double rate = 1.0 / (tau_days * kDay);
        rayleigh_vor[k] = rate;
        rayleigh_div[k] = rate;
        newtonian_T[k] = rate;
    }

    hdiff_efold_sec = kExperimentalHdiffEfoldSec;
}

void Config::apply_experimental_weak_ft_damping(Config& cfg) {
    if (cfg.sigma.empty()) {
        cfg.sigma = default_sigma_levels(cfg.nlev);
    }
    fill_experimental_weak_ft_damping_profiles(cfg.sigma, cfg.rayleigh_vor, cfg.rayleigh_div,
                                               cfg.newtonian_T, cfg.hdiff_efold_sec);
}

Config Config::make_experimental_weak_ft(int truncation, int nlev) {
    Config cfg = make_default(truncation, nlev);
    apply_experimental_weak_ft_damping(cfg);
    return cfg;
}

void BasicState::allocate(const Grid& g) {
    sigdot_over_sigma = false;
    const std::size_t n2d = static_cast<std::size_t>(g.nlat) * static_cast<std::size_t>(g.nlon);
    const std::size_t n3d = static_cast<std::size_t>(g.nlev) * n2d;
    const std::size_t n3d_half = static_cast<std::size_t>(g.nlev + 1) * n2d;

    T0.assign(static_cast<std::size_t>(g.nlev), 250.0);
    omega_bar.assign(static_cast<std::size_t>(g.nlev), 0.0);
    ps0 = g.p_ref;

    u.assign(n3d, 0.0);
    v.assign(n3d, 0.0);
    vor.assign(n3d, 0.0);
    abs_vor.assign(n3d, 0.0);
    div.assign(n3d, 0.0);
    T.assign(n3d, 250.0);
    T_anom.assign(n3d, 0.0);
    ps.assign(n2d, g.p_ref);
    pi.assign(n2d, 0.0);
    dpi_dx.assign(n2d, 0.0);
    dpi_dy.assign(n2d, 0.0);

    v_dot_grad_pi.assign(n3d, 0.0);
    sigdot_half_tb.assign(n3d_half, 0.0);
    omega_over_p.assign(n3d, 0.0);
}

void BasicState::allocate_rest(const Grid& g) {
    sigdot_over_sigma = false;
    is_rest = true;
    T0.assign(static_cast<std::size_t>(g.nlev), 250.0);
    omega_bar.assign(static_cast<std::size_t>(g.nlev), 0.0);
    ps0 = g.p_ref;

    auto release = [](std::vector<double>& buf) { std::vector<double>{}.swap(buf); };
    release(u);
    release(v);
    release(vor);
    release(abs_vor);
    release(div);
    release(T);
    release(T_anom);
    release(ps);
    release(pi);
    release(dpi_dx);
    release(dpi_dy);
    release(v_dot_grad_pi);
    release(sigdot_half_tb);
    release(omega_over_p);
}

void BasicState::allocate_3d(const Grid& g) {
    sigdot_over_sigma = false;
    const std::size_t n2d = static_cast<std::size_t>(g.nlat) * static_cast<std::size_t>(g.nlon);
    const std::size_t n3d = static_cast<std::size_t>(g.nlev) * n2d;
    const std::size_t n3d_half = static_cast<std::size_t>(g.nlev + 1) * n2d;

    is_rest = false;
    T0.assign(static_cast<std::size_t>(g.nlev), 250.0);
    omega_bar.assign(static_cast<std::size_t>(g.nlev), 0.0);
    ps0 = g.p_ref;

    auto release = [](std::vector<double>& buf) { std::vector<double>{}.swap(buf); };
    u.assign(n3d, 0.0);
    v.assign(n3d, 0.0);
    release(vor);
    abs_vor.assign(n3d, 0.0);
    div.assign(n3d, 0.0);
    T.assign(n3d, 250.0);
    release(T_anom);
    ps.assign(n2d, g.p_ref);
    pi.assign(n2d, 0.0);
    dpi_dx.assign(n2d, 0.0);
    dpi_dy.assign(n2d, 0.0);

    release(v_dot_grad_pi);
    sigdot_half_tb.assign(n3d_half, 0.0);
    omega_over_p.assign(n3d, 0.0);
}

void BasicState::release_3d_buffers() noexcept {
    auto release = [](std::vector<double>& vec) noexcept { std::vector<double>{}.swap(vec); };
    release(u);
    release(v);
    release(vor);
    release(abs_vor);
    release(div);
    release(T);
    release(T_anom);
    release(v_dot_grad_pi);
    release(sigdot_half_tb);
    release(omega_over_p);
}

std::size_t BasicState::memory_bytes() const noexcept {
    auto vbytes = [](const auto& buf) {
        return buf.capacity() * sizeof(typename std::decay_t<decltype(buf)>::value_type);
    };
    return sizeof(BasicState) + vbytes(T0) + vbytes(omega_bar) + vbytes(u) + vbytes(v) +
           vbytes(vor) + vbytes(abs_vor) + vbytes(div) + vbytes(T) + vbytes(T_anom) + vbytes(ps) +
           vbytes(pi) + vbytes(dpi_dx) + vbytes(dpi_dy) + vbytes(v_dot_grad_pi) +
           vbytes(sigdot_half_tb) + vbytes(omega_over_p);
}

} // namespace openlbm
