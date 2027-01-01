#ifndef OPENLBM_VERTICAL_RECURRENCE_DETAIL_HPP
#define OPENLBM_VERTICAL_RECURRENCE_DETAIL_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "openlbm/grid.hpp"
#include "openlbm/portability.hpp"

namespace openlbm {
namespace {

// Per-level hydrostatic coefficients and running bottom-to-top accumulation step.
// Only full layers below the current level enter the running phi_below sum.
// Placed in an anonymous namespace so baseline and AVX2 translation units each
// emit internal-linkage copies with zero source duplication and zero cross-ISA
// weak COMDAT collisions.
struct HydrostaticLevel {
    double diag;
    double full;
    double c_pi;

    inline double advance_phi(double& phi_below, double temperature) const noexcept {
        const double phi = phi_below + diag * temperature;
        phi_below += full * temperature;
        return phi;
    }

    inline double advance_with_base(double base, double& phi_below,
                                    double temperature) const noexcept {
        const double total = base + phi_below + diag * temperature;
        phi_below += full * temperature;
        return total;
    }
};

inline HydrostaticLevel make_hydrostatic_level(const Grid& grid, int p, int k, double T0_k,
                                               double scale = 1.0) noexcept {
    const double factor = scale * grid.r_gas;
    return {factor * grid.alpha_tb[p], factor * grid.full_log_interval(p),
            (scale * grid.pressure_r(k)) * T0_k};
}

// Add scale * (G T + R T0 pi) to a packed [level][mode] tile.
template <int Width>
inline void
add_hydrostatic_tile(const Grid& grid, int B, double scale, const double* OPENLBM_RESTRICT T0,
                     const double* OPENLBM_RESTRICT pi, const double* OPENLBM_RESTRICT temperature,
                     double* OPENLBM_RESTRICT out) noexcept {
    double below[Width] = {};
    for (int p = grid.nlev - 1; p >= 0; --p) {
        const int k = grid.top_to_bot[p];
        const std::size_t off = static_cast<std::size_t>(k) * static_cast<std::size_t>(B);
        const HydrostaticLevel hydro = make_hydrostatic_level(grid, p, k, T0[k], scale);
        for (int b = 0; b < B; ++b) {
            out[off + b] +=
                hydro.advance_with_base(hydro.c_pi * pi[b], below[b], temperature[off + b]);
        }
    }
}

// Clang's AVX2 back-substitution contracts the leading product on full
// vectors. Its scalar remainder rounds both mass-flux products separately.
// Keep that distinction when moving a column into a padded or transposed tile.
#if defined(__clang__) && defined(__FMA__) && defined(__AVX2__) && !defined(_MSC_VER)
constexpr bool kClangFma = true;
#else
constexpr bool kClangFma = false;
#endif

inline double vertical_sum(double a, double x, double c, double y,
                           bool scalar_tail = false) noexcept {
    if constexpr (kClangFma) {
        if (scalar_tail) {
            // Force both products to round before the addition even under
            // -ffp-contract=fast. Only the final 1-3 coefficients use this.
            volatile double ax = a * x, cy = c * y;
            return ax + cy;
        }
        return std::fma(a, x, c * y);
    }
    return a * x + c * y;
}

// Apply the top-to-bottom O(K) C_gw prefix recurrence over a tile of B modes.
// Uses the same running mass-flux sum for W and both normalized interface velocities,
// hoisting the vertical-scheme check outside the inner mode loop.
struct NoOpLevelCallback {
    void operator()(int) const noexcept {}
};

template <int Width, bool Tail = false, typename ModeCallback,
          typename LevelCallback = NoOpLevelCallback>
inline void apply_cgw_tile(const Grid& grid, int B, const double* OPENLBM_RESTRICT T0,
                           const double* OPENLBM_RESTRICT div_tile, std::size_t div_stride,
                           const double* OPENLBM_RESTRICT column_div, ModeCallback&& on_mode,
                           LevelCallback&& on_level_done = {}, int vector_end = Width) noexcept {
    const int K = grid.nlev;
    const bool as = grid.uses_as();
    alignas(64) double above[Width];
    std::fill_n(above, B, 0.0);
    alignas(64) double previous_flux[Width];
    std::fill_n(previous_flux, B, 0.0);
    for (int p = 0; p < K; ++p) {
        const int k = grid.top_to_bot[p];
        const std::size_t ku = static_cast<std::size_t>(k);
        const auto& layer = grid.mass_flux_tb[p];
        const double kT = grid.kappa * T0[k];
        const double* OPENLBM_RESTRICT div_k = div_tile + ku * div_stride;
        if (as) {
            const double as_down =
                p + 1 < K
                    ? grid.temperature_face(p + 1).upper_jump(T0[k], T0[grid.top_to_bot[p + 1]])
                    : 0.0;
            const double as_up =
                p > 0 ? grid.temperature_face(p).lower_jump(T0[grid.top_to_bot[p - 1]], T0[k])
                      : 0.0;
            for (int b = 0; b < B; ++b) {
                const double div = div_k[b];
                const double wd = vertical_sum(layer.omega_weight, above[b], grid.alpha_tb[p], div);
                above[b] = vertical_sum(layer.carry, above[b], layer.local, div);
                // AS upper/lower jumps differ at a shared face;
                // retain its normalized velocity, not a T jump
                // that would silently impose a centered average.
                const double face_velocity = p + 1 < K ? column_div[b] - above[b] : 0.0;
                const double adiabatic = kT * wd;
                const double vertical_flux = vertical_sum(
                    layer.lower_scale * face_velocity, as_down,
                    layer.upper_scale * previous_flux[b], as_up, Tail && b >= vector_end);
                previous_flux[b] = face_velocity;
                on_mode(k, b, adiabatic, vertical_flux);
            }
        } else {
            const double dT = p + 1 < K ? T0[grid.top_to_bot[p + 1]] - T0[k] : 0.0;
            for (int b = 0; b < B; ++b) {
                const double div = div_k[b];
                const double wd = vertical_sum(layer.omega_weight, above[b], grid.alpha_tb[p], div);
                above[b] =
                    vertical_sum(layer.carry, above[b], layer.local, div, Tail && b >= vector_end);
                const double flux = dT * (column_div[b] - above[b]);
                const double adiabatic = kT * wd;
                const double vertical_flux =
                    0.5 * (vertical_sum(layer.lower_scale, flux, layer.upper_scale,
                                        previous_flux[b], Tail && b >= vector_end));
                previous_flux[b] = flux;
                on_mode(k, b, adiabatic, vertical_flux);
            }
        }
        on_level_done(k);
    }
}

} // namespace
} // namespace openlbm

#endif // OPENLBM_VERTICAL_RECURRENCE_DETAIL_HPP
