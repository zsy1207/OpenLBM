#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "openlbm/c_api.hpp"
#include "openlbm/grid.hpp"
#include "openlbm/operator.hpp"
#include "openlbm/spectral.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct FieldDiffStats {
    double max_abs = 0.0;
    double max_ref = 0.0;
    double rel = 0.0;
    int worst_level = -1;
    bool has_nonfinite = false;
};

FieldDiffStats compute_strided_diff(const std::vector<double>& actual,
                                    const std::vector<double>& ref, int nlev,
                                    std::size_t active_len, std::size_t stride) {
    FieldDiffStats s;
    const std::size_t expected = static_cast<std::size_t>(nlev) * stride;
    if (actual.size() != expected || ref.size() != expected) {
        s.max_abs = std::numeric_limits<double>::infinity();
        s.rel = std::numeric_limits<double>::infinity();
        return s;
    }
    for (int k = 0; k < nlev; ++k) {
        const std::size_t base = static_cast<std::size_t>(k) * stride;
        for (std::size_t i = 0; i < active_len; ++i) {
            const double a = actual[base + i];
            const double b = ref[base + i];
            const double diff = a - b;
            if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(diff)) {
                s.has_nonfinite = true;
                s.max_abs = std::numeric_limits<double>::infinity();
                s.rel = std::numeric_limits<double>::infinity();
                s.worst_level = k;
                return s;
            }
            const double r = std::abs(b);
            if (r > s.max_ref) s.max_ref = r;
            const double d = std::abs(diff);
            if (d > s.max_abs) {
                s.max_abs = d;
                s.worst_level = k;
            }
        }
    }
    const double scale = std::max(1.0, s.max_ref);
    s.rel = s.max_abs / scale;
    if (!std::isfinite(s.max_abs) || !std::isfinite(s.max_ref) || !std::isfinite(s.rel)) {
        s.has_nonfinite = true;
        s.rel = std::numeric_limits<double>::infinity();
    }
    return s;
}

FieldDiffStats compute_relative_diff_scaled(const std::vector<double>& actual,
                                            const std::vector<double>& ref, int nlev,
                                            std::size_t active_len, std::size_t stride) {
    FieldDiffStats s = compute_strided_diff(actual, ref, nlev, active_len, stride);
    if (s.has_nonfinite) {
        s.rel = std::numeric_limits<double>::infinity();
        return s;
    }
    if (s.max_ref > 0.0) {
        s.rel = s.max_abs / s.max_ref;
        if (!std::isfinite(s.rel)) {
            s.has_nonfinite = true;
            s.rel = std::numeric_limits<double>::infinity();
        }
    }
    return s;
}

void check_padding_untouched(const std::vector<double>& buf, int nlev, std::size_t active_len,
                             std::size_t stride, double sentinel, const char* label, int T,
                             int field, int line) {
    if (stride <= active_len) return;
    for (int k = 0; k < nlev; ++k) {
        const std::size_t base = static_cast<std::size_t>(k) * stride;
        for (std::size_t i = active_len; i < stride; ++i) {
            if (buf[base + i] != sentinel) {
                std::cerr << "FAIL at line " << line << " [" << label << " T=" << T
                          << " nlev=" << nlev << " field=" << field << " level=" << k
                          << " pad_idx=" << i << "]: expected sentinel " << sentinel << ", got "
                          << buf[base + i] << "\n";
                ++g_failures;
                return;
            }
        }
    }
}

void check_rel_close(const FieldDiffStats& s, double rel_tol, const char* label, int T, int nlev,
                     int nfields, int field, std::size_t active_len, std::size_t stride, int line) {
    if (s.has_nonfinite || !std::isfinite(s.max_abs) || !std::isfinite(s.max_ref) ||
        !std::isfinite(s.rel) || !(s.rel < rel_tol)) {
        std::cerr << "FAIL at line " << line << " [" << label << " T=" << T << " nlev=" << nlev
                  << " nfields=" << nfields << " field=" << field << " span=" << active_len << "/"
                  << stride << " worst_level=" << s.worst_level
                  << (s.has_nonfinite ? " nonfinite=true" : "") << "]: max_abs=" << std::scientific
                  << std::setprecision(4) << s.max_abs << " max_ref=" << s.max_ref
                  << " rel=" << s.rel << " >= tol=" << rel_tol << "\n";
        ++g_failures;
    }
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || !std::isfinite(d)) {
            return std::numeric_limits<double>::infinity();
        }
        m = std::max(m, std::abs(d));
    }
    return m;
}

void test_diff_comparators_reject_nonfinite() {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();
    const double dmax = std::numeric_limits<double>::max();

    struct NonFiniteCase {
        std::vector<double> actual;
        std::vector<double> ref;
        int expected_level;
    };
    const std::vector<NonFiniteCase> cases = {
        // NaN in actual (level 1)
        {{1.0, 2.0, -999.0, 3.0, qnan, -999.0}, {1.0, 2.0, -999.0, 3.0, 4.0, -999.0}, 1},
        // NaN in ref (level 0)
        {{1.0, 2.0, -999.0, 3.0, 4.0, -999.0}, {1.0, qnan, -999.0, 3.0, 4.0, -999.0}, 0},
        // +Inf in both actual and ref (diff is NaN, max_ref would be +Inf)
        {{1.0, pinf, -999.0, 3.0, 4.0, -999.0}, {1.0, pinf, -999.0, 3.0, 4.0, -999.0}, 0},
        // -Inf in actual
        {{1.0, 2.0, -999.0, ninf, 4.0, -999.0}, {1.0, 2.0, -999.0, 3.0, 4.0, -999.0}, 1},
        // Finite operands whose difference overflows to +Inf
        {{1.0, dmax, -999.0, 3.0, 4.0, -999.0}, {1.0, -dmax, -999.0, 3.0, 4.0, -999.0}, 0},
    };

    for (const auto& c : cases) {
        const FieldDiffStats s_strided = compute_strided_diff(c.actual, c.ref, 2, 2, 3);
        CHECK(s_strided.has_nonfinite);
        CHECK(s_strided.worst_level == c.expected_level);
        CHECK(!std::isfinite(s_strided.max_abs));
        CHECK(!std::isfinite(s_strided.rel));
        CHECK(!(s_strided.rel < 1e-14));

        const FieldDiffStats s_scaled = compute_relative_diff_scaled(c.actual, c.ref, 2, 2, 3);
        CHECK(s_scaled.has_nonfinite);
        CHECK(s_scaled.worst_level == c.expected_level);
        CHECK(!std::isfinite(s_scaled.rel));
        CHECK(!(s_scaled.rel < 1e-13));

        const double d_max = max_abs_diff(c.actual, c.ref);
        CHECK(!std::isfinite(d_max));
        CHECK(!(d_max == 0.0));
        CHECK(!(d_max < 1e-15));
    }
}

void test_scalar_multi_field_matches_single_field_grid(int T, int nlat, int nlon, int nlev,
                                                       int nfields, std::size_t extra_stride) {
    using namespace openlbm;
    Config cfg = Config::make_default(T, nlev);
    Grid grid = Grid::create(T, nlat, nlon, nlev, cfg.sigma.data(), cfg.radius, cfg.omega,
                             cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    SpectralTransform spec(grid);

    const std::size_t nm = static_cast<std::size_t>(grid.nmodes);
    const std::size_t n2d =
        static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    const std::size_t gstride = n2d + extra_stride;
    const std::size_t passed_stride = (extra_stride == 0) ? 0 : gstride;
    constexpr double kGridSentinel = -999.0;

    std::vector<std::vector<double>> spec_in(static_cast<std::size_t>(nfields));
    std::vector<std::vector<double>> grid_multi(static_cast<std::size_t>(nfields));
    std::vector<std::vector<double>> grid_ref(static_cast<std::size_t>(nfields));
    std::vector<std::vector<double>> spec_multi(static_cast<std::size_t>(nfields));
    std::vector<std::vector<double>> spec_ref(static_cast<std::size_t>(nfields));

    std::vector<const double*> spec_in_ptrs(static_cast<std::size_t>(nfields));
    std::vector<double*> grid_multi_ptrs(static_cast<std::size_t>(nfields));
    std::vector<const double*> grid_in_ptrs(static_cast<std::size_t>(nfields));
    std::vector<double*> spec_multi_ptrs(static_cast<std::size_t>(nfields));

    for (int f = 0; f < nfields; ++f) {
        const auto fu = static_cast<std::size_t>(f);
        spec_in[fu].resize(static_cast<std::size_t>(nlev) * nm);
        for (int k = 0; k < nlev; ++k) {
            for (std::size_t i = 0; i < nm; ++i) {
                const double arg = 0.017 * static_cast<double>(i + 1) +
                                   0.31 * static_cast<double>(k + 1) +
                                   1.13 * static_cast<double>(f + 1);
                spec_in[fu][static_cast<std::size_t>(k) * nm + i] = std::sin(arg);
            }
        }
        grid_multi[fu].assign(static_cast<std::size_t>(nlev) * gstride, kGridSentinel);
        grid_ref[fu].assign(static_cast<std::size_t>(nlev) * gstride, kGridSentinel);
        spec_multi[fu].assign(static_cast<std::size_t>(nlev) * nm, 0.0);
        spec_ref[fu].assign(static_cast<std::size_t>(nlev) * nm, 0.0);

        spec_in_ptrs[fu] = spec_in[fu].data();
        grid_multi_ptrs[fu] = grid_multi[fu].data();
        grid_in_ptrs[fu] = grid_multi[fu].data();
        spec_multi_ptrs[fu] = spec_multi[fu].data();
    }

    // Reference: separate 2D transforms per (field, level)
    for (int f = 0; f < nfields; ++f) {
        const auto fu = static_cast<std::size_t>(f);
        for (int k = 0; k < nlev; ++k) {
            spec.s2g_2d(spec_in[fu].data() + static_cast<std::size_t>(k) * nm,
                        grid_ref[fu].data() + static_cast<std::size_t>(k) * gstride);
        }
    }

    // Multi-field batched synthesis (plus repeated same-batch determinism check)
    spec.s2g_batch_multi(spec_in_ptrs.data(), grid_multi_ptrs.data(), nfields, nlev, passed_stride);
    std::vector<std::vector<double>> grid_multi_repeat(static_cast<std::size_t>(nfields));
    std::vector<double*> grid_multi_repeat_ptrs(static_cast<std::size_t>(nfields));
    for (int f = 0; f < nfields; ++f) {
        const auto fu = static_cast<std::size_t>(f);
        grid_multi_repeat[fu].assign(static_cast<std::size_t>(nlev) * gstride, kGridSentinel);
        grid_multi_repeat_ptrs[fu] = grid_multi_repeat[fu].data();
    }
    spec.s2g_batch_multi(spec_in_ptrs.data(), grid_multi_repeat_ptrs.data(), nfields, nlev,
                         passed_stride);

    // Note: Synthesizing O(1) across all (T+1)^2 modes produces grid magnitudes up to ~417 at T42
    // (1 ULP = 5.68e-14) and ~917 at T63 (1 ULP = 1.14e-13). Scale-normalized relative error
    // (< 1e-14, ~45 * DBL_EPSILON) is 10x tighter than 1e-13 at unit scale while allowing
    // 1-3 ULP compiler FMA-contraction differences across 2D and batched microkernels.
    for (int f = 0; f < nfields; ++f) {
        const auto fu = static_cast<std::size_t>(f);
        CHECK(max_abs_diff(grid_multi[fu], grid_multi_repeat[fu]) == 0.0);
        check_padding_untouched(grid_multi[fu], nlev, n2d, gstride, kGridSentinel,
                                "s2g_batch_multi_pad", T, f, __LINE__);
        check_rel_close(compute_strided_diff(grid_multi[fu], grid_ref[fu], nlev, n2d, gstride),
                        1e-14, "s2g_batch_multi_vs_2d", T, nlev, nfields, f, n2d, gstride,
                        __LINE__);

        // Verify single-field s2g_batch matches both 2D reference and multi-field output
        std::vector<double> grid_single(static_cast<std::size_t>(nlev) * gstride, kGridSentinel);
        spec.s2g_batch(spec_in[fu].data(), grid_single.data(), nlev, passed_stride);
        check_padding_untouched(grid_single, nlev, n2d, gstride, kGridSentinel, "s2g_batch_pad", T,
                                f, __LINE__);
        check_rel_close(compute_strided_diff(grid_single, grid_ref[fu], nlev, n2d, gstride), 1e-14,
                        "s2g_batch_vs_2d", T, nlev, nfields, f, n2d, gstride, __LINE__);
        check_rel_close(compute_strided_diff(grid_multi[fu], grid_single, nlev, n2d, gstride),
                        1e-14, "s2g_batch_multi_vs_single", T, nlev, nfields, f, n2d, gstride,
                        __LINE__);
    }

    // Reference: separate 2D analysis per (field, level)
    for (int f = 0; f < nfields; ++f) {
        const auto fu = static_cast<std::size_t>(f);
        for (int k = 0; k < nlev; ++k) {
            spec.g2s_2d(grid_multi[fu].data() + static_cast<std::size_t>(k) * gstride,
                        spec_ref[fu].data() + static_cast<std::size_t>(k) * nm);
        }
    }

    // Multi-field batched analysis (plus repeated same-batch determinism check)
    spec.g2s_batch_multi(grid_in_ptrs.data(), spec_multi_ptrs.data(), nfields, nlev, passed_stride);
    std::vector<std::vector<double>> spec_multi_repeat(static_cast<std::size_t>(nfields));
    std::vector<double*> spec_multi_repeat_ptrs(static_cast<std::size_t>(nfields));
    for (int f = 0; f < nfields; ++f) {
        const auto fu = static_cast<std::size_t>(f);
        spec_multi_repeat[fu].assign(static_cast<std::size_t>(nlev) * nm, 0.0);
        spec_multi_repeat_ptrs[fu] = spec_multi_repeat[fu].data();
    }
    spec.g2s_batch_multi(grid_in_ptrs.data(), spec_multi_repeat_ptrs.data(), nfields, nlev,
                         passed_stride);

    for (int f = 0; f < nfields; ++f) {
        const auto fu = static_cast<std::size_t>(f);
        CHECK(max_abs_diff(spec_multi[fu], spec_multi_repeat[fu]) == 0.0);
        check_rel_close(compute_strided_diff(spec_multi[fu], spec_ref[fu], nlev, nm, nm), 1e-14,
                        "g2s_batch_multi_vs_2d", T, nlev, nfields, f, nm, nm, __LINE__);
        // Independent round-trip accuracy gate against original spectral input
        check_rel_close(compute_strided_diff(spec_multi[fu], spec_in[fu], nlev, nm, nm), 1e-12,
                        "g2s_batch_multi_roundtrip", T, nlev, nfields, f, nm, nm, __LINE__);
        // Verify single-field g2s_batch also matches 2D reference and round-trip gate
        std::vector<double> spec_single(static_cast<std::size_t>(nlev) * nm, 0.0);
        spec.g2s_batch(grid_multi[fu].data(), spec_single.data(), nlev, passed_stride);
        check_rel_close(compute_strided_diff(spec_single, spec_ref[fu], nlev, nm, nm), 1e-14,
                        "g2s_batch_vs_2d", T, nlev, nfields, f, nm, nm, __LINE__);
        check_rel_close(compute_strided_diff(spec_single, spec_in[fu], nlev, nm, nm), 1e-12,
                        "g2s_batch_roundtrip", T, nlev, nfields, f, nm, nm, __LINE__);
    }
}

void test_scalar_multi_field_matches_single_field(int T, int nlev, int nfields,
                                                  std::size_t extra_stride) {
    openlbm::Config cfg = openlbm::Config::make_default(T, nlev);
    test_scalar_multi_field_matches_single_field_grid(T, cfg.nlat, cfg.nlon, nlev, nfields,
                                                      extra_stride);
}

void test_sectoral_harmonic(int T, int nlon) {
    // The largest retained order exercises the overlap of the two Fourier
    // bands, including the central butterfly and odd-length mixed radices.
    using namespace openlbm;
    const int nlat = 2 * ((T + 2) / 2) + 6;
    const Config cfg = Config::make_default(T, 1);
    const Grid grid = Grid::create(T, nlat, nlon, 1, cfg.sigma.data(), cfg.radius, cfg.omega,
                                   cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    SpectralTransform spec(grid);
    const auto nm = static_cast<std::size_t>(grid.nmodes);
    const auto ng = static_cast<std::size_t>(nlat * nlon);
    std::vector<double> coeff(nm), field(ng), synthesis(ng), analysis(nm);
    const auto m = static_cast<std::size_t>(grid.real_idx(T, T));
    coeff[m] = 0.75;
    coeff[m + 1] = -0.5;
    // Closed form for P_T^T without the Condon–Shortley phase. These
    // small cases keep both factorials representable in double precision.
    const double norm = std::sqrt(std::tgamma(2 * T + 2.0)) / std::ldexp(std::tgamma(T + 1.0), T);
    for (int j = 0; j < nlat; ++j) {
        const double p = norm * std::pow(grid.coslat[static_cast<std::size_t>(j)], T);
        for (int i = 0; i < nlon; ++i) {
            const double phase = 2.0 * std::numbers::pi * ((i * T) % nlon) / nlon;
            field[static_cast<std::size_t>(j * nlon + i)] =
                p * (1.5 * std::cos(phase) + std::sin(phase));
        }
    }
    spec.s2g_2d(coeff.data(), synthesis.data());
    spec.g2s_2d(field.data(), analysis.data());
    check_rel_close(compute_strided_diff(synthesis, field, 1, ng, ng), 1e-13, "sectoral_synthesis",
                    T, 1, 1, 0, ng, ng, __LINE__);
    check_rel_close(compute_strided_diff(analysis, coeff, 1, nm, nm), 1e-13, "sectoral_analysis", T,
                    1, 1, 0, nm, nm, __LINE__);
}

void test_scalar_multi_field_analytical_harmonics(int T, int nlev, int nfields,
                                                  std::size_t extra_stride) {
    // Independent accuracy gate: compare s2g_batch_multi and g2s_batch_multi directly against
    // closed-form spherical harmonics without relying on s2g_2d/g2s_2d as reference.
    using namespace openlbm;
    Config cfg = Config::make_default(T, nlev);
    Grid grid = Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                             cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    SpectralTransform spec(grid);

    const std::size_t nm = static_cast<std::size_t>(grid.nmodes);
    const std::size_t nlat = static_cast<std::size_t>(grid.nlat);
    const std::size_t nlon = static_cast<std::size_t>(grid.nlon);
    const std::size_t n2d = nlat * nlon;
    const std::size_t gstride = n2d + extra_stride;
    const std::size_t passed_stride = (extra_stride == 0) ? 0 : gstride;
    constexpr double kGridSentinel = -555.0;

    const std::size_t m1_base = static_cast<std::size_t>(grid.m_real_offset[1]);
    const double sqrt3 = std::sqrt(3.0);
    const double sqrt5 = std::sqrt(5.0);
    const double sqrt1p5 = std::sqrt(1.5);

    std::vector<std::vector<double>> spec_exact(static_cast<std::size_t>(nfields));
    std::vector<std::vector<double>> grid_exact(static_cast<std::size_t>(nfields));
    std::vector<std::vector<double>> grid_out(static_cast<std::size_t>(nfields));
    std::vector<std::vector<double>> spec_out(static_cast<std::size_t>(nfields));

    std::vector<const double*> spec_exact_ptrs(static_cast<std::size_t>(nfields));
    std::vector<double*> grid_out_ptrs(static_cast<std::size_t>(nfields));
    std::vector<const double*> grid_exact_ptrs(static_cast<std::size_t>(nfields));
    std::vector<double*> spec_out_ptrs(static_cast<std::size_t>(nfields));

    for (int f = 0; f < nfields; ++f) {
        const auto fu = static_cast<std::size_t>(f);
        spec_exact[fu].assign(static_cast<std::size_t>(nlev) * nm, 0.0);
        grid_exact[fu].assign(static_cast<std::size_t>(nlev) * gstride, kGridSentinel);
        grid_out[fu].assign(static_cast<std::size_t>(nlev) * gstride, kGridSentinel);
        spec_out[fu].assign(static_cast<std::size_t>(nlev) * nm, 0.0);

        for (int k = 0; k < nlev; ++k) {
            const double c00 = 1.25 + 0.3 * static_cast<double>(f) - 0.1 * static_cast<double>(k);
            const double c10 = -0.8 + 0.2 * static_cast<double>(k) + 0.15 * static_cast<double>(f);
            const double c20 = 0.65 - 0.12 * static_cast<double>(f) + 0.05 * static_cast<double>(k);
            const double c11r = 0.45 + 0.1 * static_cast<double>(k) - 0.07 * static_cast<double>(f);
            const double c11i =
                -0.35 + 0.08 * static_cast<double>(f) + 0.04 * static_cast<double>(k);

            double* sk = spec_exact[fu].data() + static_cast<std::size_t>(k) * nm;
            sk[0] = c00;
            sk[1] = c10;
            sk[2] = c20;
            sk[m1_base] = c11r;
            sk[m1_base + 1] = c11i;

            double* gk = grid_exact[fu].data() + static_cast<std::size_t>(k) * gstride;
            for (std::size_t j = 0; j < nlat; ++j) {
                const double mu = grid.mu[j];
                const double cos_phi = grid.coslat[j];
                const double p00 = 1.0;
                const double p10 = sqrt3 * mu;
                const double p20 = sqrt5 * 0.5 * (3.0 * mu * mu - 1.0);
                const double p11 = sqrt1p5 * cos_phi;
                const double zonal = c00 * p00 + c10 * p10 + c20 * p20;
                for (std::size_t l = 0; l < nlon; ++l) {
                    const double lon =
                        2.0 * std::numbers::pi * static_cast<double>(l) / static_cast<double>(nlon);
                    const double wave1 = 2.0 * p11 * (c11r * std::cos(lon) - c11i * std::sin(lon));
                    gk[j * nlon + l] = zonal + wave1;
                }
            }
        }

        spec_exact_ptrs[fu] = spec_exact[fu].data();
        grid_out_ptrs[fu] = grid_out[fu].data();
        grid_exact_ptrs[fu] = grid_exact[fu].data();
        spec_out_ptrs[fu] = spec_out[fu].data();
    }

    spec.s2g_batch_multi(spec_exact_ptrs.data(), grid_out_ptrs.data(), nfields, nlev,
                         passed_stride);
    spec.g2s_batch_multi(grid_exact_ptrs.data(), spec_out_ptrs.data(), nfields, nlev,
                         passed_stride);

    for (int f = 0; f < nfields; ++f) {
        const auto fu = static_cast<std::size_t>(f);
        check_padding_untouched(grid_out[fu], nlev, n2d, gstride, kGridSentinel,
                                "analytical_s2g_pad", T, f, __LINE__);
        check_rel_close(compute_strided_diff(grid_out[fu], grid_exact[fu], nlev, n2d, gstride),
                        1e-13, "analytical_s2g_batch_multi", T, nlev, nfields, f, n2d, gstride,
                        __LINE__);
        check_rel_close(compute_strided_diff(spec_out[fu], spec_exact[fu], nlev, nm, nm), 1e-13,
                        "analytical_g2s_batch_multi", T, nlev, nfields, f, nm, nm, __LINE__);
    }
}

void test_vector_batches_match_2d_grid(int T, int nlat, int nlon, int nlev,
                                       std::size_t extra_stride) {
    using namespace openlbm;
    Config cfg = Config::make_default(T, nlev);
    Grid grid = Grid::create(cfg.truncation, nlat, nlon, cfg.nlev, cfg.sigma.data(), cfg.radius,
                             cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    SpectralTransform spec(grid);

    const std::size_t nm = static_cast<std::size_t>(grid.nmodes);
    const std::size_t n2d =
        static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    const std::size_t gstride = n2d + extra_stride;
    const std::size_t passed_stride = (extra_stride == 0) ? 0 : gstride;
    constexpr double kVecSentinel = -777.0;

    std::vector<double> vor_in(static_cast<std::size_t>(nlev) * nm, 0.0);
    std::vector<double> div_in(static_cast<std::size_t>(nlev) * nm, 0.0);
    for (int k = 0; k < nlev; ++k) {
        for (std::size_t i = 1; i < nm; ++i) {
            const double arg = 0.021 * static_cast<double>(i) + 0.37 * static_cast<double>(k + 1);
            vor_in[static_cast<std::size_t>(k) * nm + i] = 1e-5 * std::sin(arg);
            div_in[static_cast<std::size_t>(k) * nm + i] = 1e-6 * std::cos(arg * 1.3);
        }
    }

    std::vector<double> u_batch(static_cast<std::size_t>(nlev) * gstride, kVecSentinel);
    std::vector<double> v_batch(static_cast<std::size_t>(nlev) * gstride, kVecSentinel);
    std::vector<double> u_ref(static_cast<std::size_t>(nlev) * gstride, kVecSentinel);
    std::vector<double> v_ref(static_cast<std::size_t>(nlev) * gstride, kVecSentinel);

    spec.vordiv_to_uv_batch(vor_in.data(), div_in.data(), u_batch.data(), v_batch.data(), nlev,
                            passed_stride);
    for (int k = 0; k < nlev; ++k) {
        spec.vordiv_to_uv_2d(vor_in.data() + static_cast<std::size_t>(k) * nm,
                             div_in.data() + static_cast<std::size_t>(k) * nm,
                             u_ref.data() + static_cast<std::size_t>(k) * gstride,
                             v_ref.data() + static_cast<std::size_t>(k) * gstride);
    }
    check_padding_untouched(u_batch, nlev, n2d, gstride, kVecSentinel, "vordiv_to_uv_u_pad", T, 0,
                            __LINE__);
    check_padding_untouched(v_batch, nlev, n2d, gstride, kVecSentinel, "vordiv_to_uv_v_pad", T, 1,
                            __LINE__);
    check_rel_close(compute_strided_diff(u_batch, u_ref, nlev, n2d, gstride), 1e-14,
                    "vordiv_to_uv_u_vs_2d", T, nlev, 1, 0, n2d, gstride, __LINE__);
    check_rel_close(compute_strided_diff(v_batch, v_ref, nlev, n2d, gstride), 1e-14,
                    "vordiv_to_uv_v_vs_2d", T, nlev, 1, 1, n2d, gstride, __LINE__);

    // curl_div_batch: both curl+div, curl-only, div-only
    std::vector<double> curl_both(static_cast<std::size_t>(nlev) * nm, 0.0);
    std::vector<double> div_both(static_cast<std::size_t>(nlev) * nm, 0.0);
    std::vector<double> curl_only(static_cast<std::size_t>(nlev) * nm, 0.0);
    std::vector<double> div_only(static_cast<std::size_t>(nlev) * nm, 0.0);
    std::vector<double> curl_ref(static_cast<std::size_t>(nlev) * nm, 0.0);
    std::vector<double> div_ref(static_cast<std::size_t>(nlev) * nm, 0.0);

    spec.curl_div_batch(u_batch.data(), v_batch.data(), curl_both.data(), div_both.data(), nlev,
                        passed_stride);
    spec.curl_div_batch(u_batch.data(), v_batch.data(), curl_only.data(), nullptr, nlev,
                        passed_stride);
    spec.curl_div_batch(u_batch.data(), v_batch.data(), nullptr, div_only.data(), nlev,
                        passed_stride);

    // The paired panel reductions use the same operation order whether
    // one or both outputs are requested, including on partial vectors.
    if (openlbm_avx2_analysis_panels_enabled()) {
        const auto bytes = curl_both.size() * sizeof(double);
        CHECK(std::memcmp(curl_both.data(), curl_only.data(), bytes) == 0);
        CHECK(std::memcmp(div_both.data(), div_only.data(), bytes) == 0);
    }

    for (int k = 0; k < nlev; ++k) {
        spec.curl_div_2d(u_batch.data() + static_cast<std::size_t>(k) * gstride,
                         v_batch.data() + static_cast<std::size_t>(k) * gstride,
                         curl_ref.data() + static_cast<std::size_t>(k) * nm,
                         div_ref.data() + static_cast<std::size_t>(k) * nm);
    }

    check_rel_close(compute_relative_diff_scaled(curl_both, curl_ref, nlev, nm, nm), 1e-13,
                    "curl_both_vs_2d", T, nlev, 1, 0, nm, nm, __LINE__);
    check_rel_close(compute_relative_diff_scaled(div_both, div_ref, nlev, nm, nm), 1e-13,
                    "div_both_vs_2d", T, nlev, 1, 1, nm, nm, __LINE__);
    check_rel_close(compute_relative_diff_scaled(curl_only, curl_ref, nlev, nm, nm), 1e-13,
                    "curl_only_vs_2d", T, nlev, 1, 0, nm, nm, __LINE__);
    check_rel_close(compute_relative_diff_scaled(div_only, div_ref, nlev, nm, nm), 1e-13,
                    "div_only_vs_2d", T, nlev, 1, 1, nm, nm, __LINE__);
    check_rel_close(compute_relative_diff_scaled(curl_both, vor_in, nlev, nm, nm), 1e-11,
                    "curl_both_roundtrip", T, nlev, 1, 0, nm, nm, __LINE__);
    check_rel_close(compute_relative_diff_scaled(div_both, div_in, nlev, nm, nm), 1e-11,
                    "div_both_roundtrip", T, nlev, 1, 1, nm, nm, __LINE__);
}

void test_vector_batches_match_2d(int T, int nlev, std::size_t extra_stride) {
    openlbm::Config cfg = openlbm::Config::make_default(T, nlev);
    test_vector_batches_match_2d_grid(T, cfg.nlat, cfg.nlon, nlev, extra_stride);
}

void test_operator_omp_determinism_and_zero_worker_alloc(int T, int nlev) {
    using namespace openlbm;
    Config cfg = Config::make_default(T, nlev);
    Grid grid = Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                             cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    SpectralTransform spec(grid);
    LinearOperator op(grid, spec, cfg);

    BasicState bs;
    bs.allocate(grid);
    bs.is_rest = false;
    bs.T0 = default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;
    const std::size_t n2d =
        static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    const std::size_t n3d = static_cast<std::size_t>(nlev) * n2d;
    for (std::size_t i = 0; i < n3d; ++i) {
        bs.u[i] = 12.0 * std::sin(0.013 * static_cast<double>(i));
        bs.v[i] = 2.5 * std::cos(0.017 * static_cast<double>(i));
        bs.T[i] = 250.0 + 8.0 * std::sin(0.011 * static_cast<double>(i));
    }
    for (std::size_t i = 0; i < n2d; ++i) {
        bs.pi[i] = 0.01 * std::cos(0.019 * static_cast<double>(i));
    }
    op.set_basic_state(bs);

    const std::size_t nstate = static_cast<std::size_t>(grid.state_size);
    std::vector<double> x(nstate), y1(nstate, 0.0), y4(nstate, 0.0), y4_repeat(nstate, 0.0);
    for (std::size_t i = 0; i < nstate; ++i) {
        x[i] = 1e-5 * std::sin(0.023 * static_cast<double>(i + 1));
    }

#ifdef _OPENMP
    const int saved_threads = omp_get_max_threads();
    omp_set_num_threads(1);
    op.apply(x.data(), y1.data());

    omp_set_num_threads(4);
    spec.ensure_scratch_capacity(4);
    op.apply(x.data(), y4.data());
    const std::size_t bytes_before = spec.memory_bytes();
    op.apply(x.data(), y4_repeat.data());
    const std::size_t bytes_after = spec.memory_bytes();
    omp_set_num_threads(saved_threads);

    CHECK(bytes_before == bytes_after);
    CHECK(max_abs_diff(y4, y4_repeat) == 0.0);
    CHECK(max_abs_diff(y1, y4) < 1e-15);
#else
    op.apply(x.data(), y1.data());
    CHECK(!y1.empty());
#endif
}

} // namespace

int main() {
    test_diff_comparators_reject_nonfinite();

    // Edge-case null/empty/negative no-ops and checked size_t multiplication guard
    {
        openlbm::Config cfg = openlbm::Config::make_default(21, 5);
        openlbm::Grid grid =
            openlbm::Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                                  cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
        openlbm::SpectralTransform spec(grid);
        spec.s2g_batch_multi(nullptr, nullptr, 0, 5);
        spec.g2s_batch_multi(nullptr, nullptr, 3, 0);
        spec.s2g_batch_multi(nullptr, nullptr, -1, 5);
        spec.g2s_batch_multi(nullptr, nullptr, 3, -2);
        spec.s2g_batch_multi(nullptr, nullptr, 2, 3);
        spec.g2s_batch_multi(nullptr, nullptr, 2, 3);

        bool caught_overflow = false;
        try {
            (void)openlbm::checked_mul_size(static_cast<std::size_t>(-1) / 2U + 1U, 2U,
                                            "batch_multi_overflow_test");
        } catch (const std::invalid_argument&) {
            caught_overflow = true;
        }
        CHECK(caught_overflow);
    }

    // Scalar multi-field across truncations, level counts (including 1, 5, 9, 10, 15, 20),
    // field counts (1, 2, 3), and padded/unpadded strides
    const int level_cases[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20};
    for (int nlev : level_cases) {
        for (int nfields : {1, 2, 3}) {
            test_scalar_multi_field_matches_single_field(21, nlev, nfields, 0);
        }
    }
    test_scalar_multi_field_matches_single_field(21, 5, 3, 16);
    test_scalar_multi_field_matches_single_field(42, 5, 3, 16);
    test_scalar_multi_field_matches_single_field(42, 5, 2, 16);
    test_scalar_multi_field_matches_single_field(42, 20, 3, 0);
    test_scalar_multi_field_matches_single_field(63, 5, 3, 16);
    test_scalar_multi_field_matches_single_field(63, 5, 2, 16);
    // Exercise odd nh (nh = 5, 7) scalar tails in gemm_anal_panel_impl / gemm_anal_pair_panel
    // across NB = 1..4 and 5->3+2
    for (int nlev : {1, 2, 3, 4, 5}) {
        for (int nfields : {1, 2}) {
            test_scalar_multi_field_matches_single_field_grid(5, 10, 16, nlev, nfields, 0);
            test_scalar_multi_field_matches_single_field_grid(5, 14, 16, nlev, nfields, 8);
        }
    }

    for (int nlon : {4, 8, 10, 15, 18, 24, 25, 30, 32, 40, 50, 54, 64, 96, 128})
        test_sectoral_harmonic(nlon / 2 - 1, nlon);
    for (int T : {3, 7, 8, 9, 11, 12})
        test_sectoral_harmonic(T, 32);

    // Independent analytical spherical-harmonic synthesis/analysis gate (no 2D reference)
    test_scalar_multi_field_analytical_harmonics(21, 5, 3, 16);
    test_scalar_multi_field_analytical_harmonics(31, 5, 3, 16);
    test_scalar_multi_field_analytical_harmonics(42, 5, 3, 16);
    test_scalar_multi_field_analytical_harmonics(63, 5, 3, 16);
    test_scalar_multi_field_analytical_harmonics(106, 2, 2, 0);
    test_scalar_multi_field_analytical_harmonics(127, 2, 2, 0);

    // Mixed-radix 5-smooth grids: T31 (48x96), T63 (96x192), T106 (160x320), T127 (192x384),
    // plus small odd/mixed 5-smooth lengths (nlon = 15, 30, 60)
    test_scalar_multi_field_matches_single_field_grid(5, 8, 15, 5, 2, 0);
    test_scalar_multi_field_matches_single_field_grid(10, 16, 30, 5, 3, 8);
    test_scalar_multi_field_matches_single_field_grid(21, 32, 60, 5, 2, 0);
    test_scalar_multi_field_matches_single_field_grid(31, 48, 96, 5, 3, 16);
    test_scalar_multi_field_matches_single_field_grid(63, 96, 192, 5, 3, 16);
    test_scalar_multi_field_matches_single_field_grid(106, 160, 320, 2, 2, 0);
    test_scalar_multi_field_matches_single_field_grid(127, 192, 384, 2, 2, 0);

    // Vector synthesis & analysis (quad/paired synthesis + shared curl/div analysis)
    for (int nlev : {1, 2, 3, 4, 5, 6, 9}) {
        test_vector_batches_match_2d(21, nlev, 0);
    }
    // Exercise odd nh (nh = 5, 7) scalar tails in gemm_synth_quad_panel across NB = 1..4 and 5->3+2
    for (int nlev : {1, 2, 3, 4, 5}) {
        test_vector_batches_match_2d_grid(5, 10, 16, nlev, 0);
        test_vector_batches_match_2d_grid(5, 14, 16, nlev, 8);
    }
    for (int nlev : {2, 3, 5}) {
        test_vector_batches_match_2d(31, nlev, 16);
        test_vector_batches_match_2d(42, nlev, 16);
        test_vector_batches_match_2d(63, nlev, 16);
    }
    // Two full eight-latitude tiles and a final group of four. A
    // multi-field tile can cross a field boundary in the middle of a pair.
    for (int nlev : {2, 3, 4, 5}) {
        test_scalar_multi_field_matches_single_field_grid(17, 40, 48, nlev, 2, 8);
        test_vector_batches_match_2d_grid(17, 40, 48, nlev, 8);
    }
    for (int nlev : {2, 3, 4, 5}) {
        // Three full latitude groups per hemisphere and each scalar remainder.
        for (int nlat : {24, 26, 28, 30})
            test_vector_batches_match_2d_grid(15, nlat, 48, nlev, 8);
    }
    // Four-level analysis at and beyond the limits for sharing two
    // transposes, packing one at a time and taking the direct fallback.
    for (int nlat : {24, 26, 48, 50})
        test_vector_batches_match_2d_grid(11, nlat, 24, 4, 8);
    test_vector_batches_match_2d_grid(5, 8, 15, 3, 0);
    test_vector_batches_match_2d_grid(10, 16, 30, 4, 8);
    test_vector_batches_match_2d_grid(106, 160, 320, 2, 0);
    test_vector_batches_match_2d_grid(127, 192, 384, 2, 0);

    // LinearOperator::apply() determinism across 1-thread and 4-thread OpenMP runs
    test_operator_omp_determinism_and_zero_worker_alloc(21, 5);
    test_operator_omp_determinism_and_zero_worker_alloc(31, 5);
    test_operator_omp_determinism_and_zero_worker_alloc(42, 20);
    test_operator_omp_determinism_and_zero_worker_alloc(63, 20);

    if (g_failures == 0) {
        std::cout << "cpp_spectral_batch_test: ALL PASSED\n";
    }
    return g_failures == 0 ? 0 : 1;
}
