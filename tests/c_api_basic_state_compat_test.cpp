#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <vector>

#include "openlbm/c_api.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_sigma_layer_linearity(bool descending, double ds) {
    constexpr int K = 3;
    std::vector<double> sigma{0.5 * ds, 1.5 * ds, 0.5};
    std::vector<double> half{0.0, ds, 2.0 * ds, 1.0};
    if (descending) {
        std::reverse(sigma.begin(), sigma.end());
        std::reverse(half.begin(), half.end());
    }
    const double zeros[K] = {};
    OpenLBMConfigV2 cfg{};
    CHECK(openlbm_default_config_v2(&cfg, sizeof(cfg), 3, K) == 0);
    cfg.sigma = sigma.data();
    cfg.sigma_half = half.data();
    cfg.omega = 0.0;
    cfg.hdiff_efold_sec = 0.0;
    cfg.rayleigh_vor = zeros;
    cfg.rayleigh_div = zeros;
    cfg.newtonian_T = zeros;
    cfg.pi_damping = 0.0;
    OpenLBMHandle* h = openlbm_create_v2(&cfg);
    CHECK(h != nullptr);
    if (!h) return;

    // Equal top-layer thicknesses give W[1,top] = log(2) for every ds,
    // including subnormal values where log(2)/ds overflows.
    double G[K * K]{}, W[K * K]{};
    CHECK(openlbm_get_vertical_grid(h, nullptr, nullptr, G, W) == 0);
    const int top = descending ? K - 1 : 0;
    const int bottom = descending ? 0 : K - 1;
    CHECK(std::abs(W[K + top] - std::log(2.0)) < 1e-14);
    const int modes = openlbm_get_nmodes(h);
    const int nxy = openlbm_get_nlat(h) * openlbm_get_nlon(h);
    for (bool grid : {false, true}) {
        std::vector<double> profile(K, 250.0);
        auto set_profile = [&]() {
            if (grid) {
                // Force the general diagnostics and operator paths with zero winds.
                std::vector<double> temp_grid(K * nxy);
                for (int k = 0; k < K; ++k) {
                    std::fill_n(temp_grid.begin() + k * nxy, nxy, profile[k]);
                }
                CHECK(openlbm_set_basic_state_grid(h, nullptr, nullptr, temp_grid.data(), nullptr) == 0);
            } else {
                CHECK(openlbm_set_basic_state_rest(h, profile.data(), cfg.p_ref) == 0);
            }
        };
        set_profile();
        std::vector<double> x(openlbm_get_state_size(h), 0.0), y(x.size());
        CHECK(openlbm_apply_operator(h, x.data(), y.data()) == 0);
        for (double v : y) CHECK(v == 0.0);

        // In an isothermal nonrotating column the (m=0,n=1) tendencies
        // isolate the dense hydrostatic and adiabatic products.
        const double div[K] = {1e-5, 3e-5, 2e-5};
        const double temp[K] = {0.01, 0.02, 0.03};
        for (int k = 0; k < K; ++k) {
            x[(K + k) * modes + 1] = div[k];
            x[(2 * K + k) * modes + 1] = temp[k];
        }
        CHECK(openlbm_apply_operator(h, x.data(), y.data()) == 0);
        for (double v : y) CHECK(std::isfinite(v));
        for (int k = 0; k < K; ++k) {
            double phi = 0.0, wd = 0.0;
            for (int l = 0; l < K; ++l) {
                phi += G[k * K + l] * temp[l];
                wd += W[k * K + l] * div[l];
            }
            const double d_div = 2.0 * phi / (cfg.radius * cfg.radius);
            const double d_temp = -(cfg.r_gas / cfg.cp) * profile[k] * wd;
            CHECK(std::abs(y[(K + k) * modes + 1] - d_div) < 1e-12 * std::abs(d_div));
            CHECK(std::abs(y[(2 * K + k) * modes + 1] - d_temp) < 1e-12 * std::abs(d_temp));
        }

        // Excite only the canonical top layer. Compare per unit divergence
        // to detect underflow of ds * D even at the smallest amplitude.
        std::fill(x.begin(), x.end(), 0.0);
        for (bool stratified : {false, true}) {
            if (stratified) {
                profile[top] = 210.0;
                profile[1] = 240.0;
                profile[bottom] = 290.0;
                set_profile();
            }
            // The top two layers each have thickness ds. At their lower
            // interfaces, sigdot / (ds * D) = sigma_half - 1.
            const double adv1 = 0.5 * (1.0 - ds) * (profile[1] - profile[top]);
            const double adv2 = 0.5 * (1.0 - 2.0 * ds) * (profile[bottom] - profile[1]);
            const double kappa = cfg.r_gas / cfg.cp;
            const double top_T = -kappa * profile[top] * W[top * K + top] + adv1;
            const double mid_T = -kappa * profile[1] * std::log(2.0) + adv1 + adv2;
            for (double amplitude : {1e-200, 1e-100, 1e-20, 1e-12, 1e-6, 1.0}) {
                x[(K + top) * modes + 1] = amplitude;
                CHECK(openlbm_apply_operator(h, x.data(), y.data()) == 0);
                for (double v : y) CHECK(std::isfinite(v));
                const double actual_top = y[(2 * K + top) * modes + 1] / amplitude;
                const double actual_mid = y[(2 * K + 1) * modes + 1] / amplitude;
                CHECK(std::abs(actual_top - top_T) < 1e-12 * std::abs(top_T));
                CHECK(std::abs(actual_mid - mid_T) < 1e-12 * std::abs(mid_T));
            }
        }
    }
    openlbm_destroy(h);
}

}  // namespace

int main() {
    // At ds=1e-150 and D=1e-200 both inputs are normal but ds * D rounds
    // to zero. At ds=2e-309 the vertical advection weight 0.5/ds overflows.
    for (double ds : {0.05, 1e-150, 3e-309, 2e-309}) {
        test_sigma_layer_linearity(false, ds);
        test_sigma_layer_linearity(true, ds);
    }

    OpenLBMConfig cfg;
    openlbm_default_config(&cfg, 3, 2);
    OpenLBMHandle* h = openlbm_create(&cfg);
    CHECK(h != nullptr);
    if (!h) return 1;

    const int nlev = openlbm_get_nlev(h);
    const int nlat = openlbm_get_nlat(h);
    const int nlon = openlbm_get_nlon(h);
    const std::size_t n3d = static_cast<std::size_t>(nlev) * nlat * nlon;

    std::vector<double> lon_deg(static_cast<std::size_t>(nlon));
    CHECK(openlbm_get_grid(h, nullptr, lon_deg.data(), nullptr, nullptr) == 0);

    // T = 280 + 5 * cos(5 * lon): wavenumber m=5 is strictly above T=3
    std::vector<double> T_raw(n3d);
    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    for (int k = 0; k < nlev; ++k) {
        for (int j = 0; j < nlat; ++j) {
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = (static_cast<std::size_t>(k) * nlat + j) * nlon + i;
                T_raw[idx] = 280.0 + 5.0 * std::cos(5.0 * lon_deg[i] * kDegToRad);
            }
        }
    }

    std::vector<double> T_out(n3d);

    // 1. Legacy openlbm_set_basic_state_grid retains raw grid-space behavior
    CHECK(openlbm_set_basic_state_grid(h, nullptr, nullptr, T_raw.data(), nullptr) == 0);
    CHECK(openlbm_get_basic_state_grid(h, nullptr, nullptr, T_out.data(), nullptr) == 0);
    double max_diff_legacy = 0.0;
    for (std::size_t idx = 0; idx < n3d; ++idx) {
        max_diff_legacy = std::max(max_diff_legacy, std::abs(T_out[idx] - T_raw[idx]));
    }
    CHECK(max_diff_legacy < 1e-12);

    // 2. openlbm_set_basic_state_grid_ex(..., 1) projects m=5 out -> uniform 280 K
    CHECK(openlbm_set_basic_state_grid_ex(h, nullptr, nullptr, T_raw.data(), nullptr, 1) == 0);
    CHECK(openlbm_get_basic_state_grid(h, nullptr, nullptr, T_out.data(), nullptr) == 0);
    double max_diff_proj = 0.0;
    for (std::size_t idx = 0; idx < n3d; ++idx) {
        max_diff_proj = std::max(max_diff_proj, std::abs(T_out[idx] - 280.0));
    }
    CHECK(max_diff_proj < 1e-10);

    // 3. openlbm_set_basic_state_grid_ex(..., 0) preserves raw grid-space arrays
    CHECK(openlbm_set_basic_state_grid_ex(h, nullptr, nullptr, T_raw.data(), nullptr, 0) == 0);
    CHECK(openlbm_get_basic_state_grid(h, nullptr, nullptr, T_out.data(), nullptr) == 0);
    double max_diff_raw = 0.0;
    for (std::size_t idx = 0; idx < n3d; ++idx) {
        max_diff_raw = std::max(max_diff_raw, std::abs(T_out[idx] - T_raw[idx]));
    }
    CHECK(max_diff_raw < 1e-12);

    openlbm_destroy(h);

    // 4. Failed spectral projection (T1, 4 Gaussian latitudes, 1 Pa vs 1e308 Pa) must fail
    //    without mutating previous basic-state arrays or operator.
    OpenLBMConfigV2 cfg_t1;
    CHECK(openlbm_default_config_v2(&cfg_t1, sizeof(cfg_t1), 1, 2) == 0);
    cfg_t1.nlat = 4;
    cfg_t1.nlon = 4;
    OpenLBMHandle* h_t1 = openlbm_create_v2(&cfg_t1);
    CHECK(h_t1 != nullptr);
    if (h_t1) {
        const std::size_t n2d_t1 = 4u * 4u;
        const std::size_t n3d_t1 = 2u * n2d_t1;
        const std::size_t ss_t1 = static_cast<std::size_t>(openlbm_get_state_size(h_t1));

        std::vector<double> u_init(n3d_t1, 10.0);
        std::vector<double> v_init(n3d_t1, -1.5);
        std::vector<double> T_init(n3d_t1, 275.0);
        std::vector<double> ps_init(n2d_t1, 98000.0);
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_init.data(), v_init.data(), T_init.data(), ps_init.data(), 0
            ) == 0
        );

        std::vector<double> x_spec(ss_t1);
        for (std::size_t i = 0; i < ss_t1; ++i) {
            x_spec[i] = 1e-5 * (static_cast<double>(i) + 1.0);
        }
        std::vector<double> y_before(ss_t1, 0.0);
        CHECK(openlbm_apply_operator(h_t1, x_spec.data(), y_before.data()) == 0);

        std::vector<double> u_bad(n3d_t1, 25.0);
        std::vector<double> v_bad(n3d_t1, 3.0);
        std::vector<double> T_bad(n3d_t1, 250.0);
        std::vector<double> ps_bad(n2d_t1, 1.0);
        for (std::size_t i = 0; i < 2u * 4u; ++i) {
            ps_bad[i] = 1e308;
        }
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_bad.data(), v_bad.data(), T_bad.data(), ps_bad.data(), 1
            ) == -1
        );
        const char* err = openlbm_last_error(h_t1);
        CHECK(err != nullptr && err[0] != '\0');

        std::vector<double> u_after(n3d_t1, 0.0);
        std::vector<double> v_after(n3d_t1, 0.0);
        std::vector<double> T_after(n3d_t1, 0.0);
        std::vector<double> ps_after(n2d_t1, 0.0);
        CHECK(
            openlbm_get_basic_state_grid(
                h_t1, u_after.data(), v_after.data(), T_after.data(), ps_after.data()
            ) == 0
        );
        CHECK(u_after == u_init);
        CHECK(v_after == v_init);
        CHECK(T_after == T_init);
        CHECK(ps_after == ps_init);

        std::vector<double> y_after(ss_t1, 0.0);
        CHECK(openlbm_apply_operator(h_t1, x_spec.data(), y_after.data()) == 0);
        CHECK(y_after == y_before);

        // 5. Sub-1 Pa constant ps must be preserved exactly under spectral projection
        std::vector<double> ps_sub1(n2d_t1, 0.25);
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_init.data(), v_init.data(), T_init.data(), ps_sub1.data(), 1
            ) == 0
        );
        std::vector<double> ps_sub1_out(n2d_t1, 0.0);
        CHECK(openlbm_get_basic_state_grid(h_t1, nullptr, nullptr, nullptr, ps_sub1_out.data()) == 0);
        double max_sub1_diff = 0.0;
        for (std::size_t i = 0; i < n2d_t1; ++i) {
            max_sub1_diff = std::max(max_sub1_diff, std::abs(ps_sub1_out[i] - 0.25));
        }
        CHECK(max_sub1_diff < 1e-12);

        // 6. Large finite u / T overflowing FFT sums during projection must fail without mutation
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_init.data(), v_init.data(), T_init.data(), ps_init.data(), 0
            ) == 0
        );
        std::vector<double> u_huge(n3d_t1, 1e308);
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_huge.data(), v_init.data(), T_init.data(), ps_init.data(), 1
            ) == -1
        );
        std::vector<double> T_huge(n3d_t1, 1e308);
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_init.data(), v_init.data(), T_huge.data(), ps_init.data(), 1
            ) == -1
        );
        CHECK(
            openlbm_get_basic_state_grid(
                h_t1, u_after.data(), v_after.data(), T_after.data(), ps_after.data()
            ) == 0
        );
        CHECK(u_after == u_init);
        CHECK(v_after == v_init);
        CHECK(T_after == T_init);
        CHECK(ps_after == ps_init);
        CHECK(openlbm_apply_operator(h_t1, x_spec.data(), y_after.data()) == 0);
        CHECK(y_after == y_before);

        // 7. Subnormal positive grid ps (uniform or nonuniform) whose area-weighted mean ps0
        //    underflows to 0 must fail without mutating prior basic-state arrays or operator.
        const double tiny_subnormal = std::numeric_limits<double>::denorm_min();
        std::vector<double> ps_tiny(n2d_t1, tiny_subnormal);
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_init.data(), v_init.data(), T_init.data(), ps_tiny.data(), 0
            ) == -1
        );
        std::vector<double> ps_tiny_nonuniform(n2d_t1, tiny_subnormal);
        for (std::size_t i = 0; i < n2d_t1; i += 2) {
            ps_tiny_nonuniform[i] = 2.0 * tiny_subnormal;
        }
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_init.data(), v_init.data(), T_init.data(), ps_tiny_nonuniform.data(), 0
            ) == -1
        );
        CHECK(
            openlbm_get_basic_state_grid(
                h_t1, u_after.data(), v_after.data(), T_after.data(), ps_after.data()
            ) == 0
        );
        CHECK(u_after == u_init);
        CHECK(v_after == v_init);
        CHECK(T_after == T_init);
        CHECK(ps_after == ps_init);
        CHECK(openlbm_apply_operator(h_t1, x_spec.data(), y_after.data()) == 0);
        CHECK(y_after == y_before);

        // 8. Resting-state path assigns the exact finite positive uniform ps0 directly
        //    (without weighted-grid mean underflow), and all resting getters/operators remain finite.
        CHECK(openlbm_set_basic_state_rest(h_t1, nullptr, tiny_subnormal) == 0);
        CHECK(
            openlbm_get_basic_state_grid(
                h_t1, u_after.data(), v_after.data(), T_after.data(), ps_after.data()
            ) == 0
        );
        bool rest_fields_ok = true;
        for (std::size_t i = 0; i < n3d_t1; ++i) {
            if (u_after[i] != 0.0 || v_after[i] != 0.0 || !std::isfinite(T_after[i])) {
                rest_fields_ok = false;
                break;
            }
        }
        for (std::size_t i = 0; i < n2d_t1; ++i) {
            if (!std::isfinite(ps_after[i]) || ps_after[i] != tiny_subnormal) {
                rest_fields_ok = false;
                break;
            }
        }
        CHECK(rest_fields_ok);

        std::vector<double> y_rest(ss_t1, 0.0);
        CHECK(openlbm_apply_operator(h_t1, x_spec.data(), y_rest.data()) == 0);
        bool y_rest_finite = true;
        for (double val : y_rest) {
            if (!std::isfinite(val)) {
                y_rest_finite = false;
                break;
            }
        }
        CHECK(y_rest_finite);

        std::vector<double> ps_pert(n2d_t1, 0.0);
        CHECK(
            openlbm_state_spec_to_grid(
                h_t1, x_spec.data(), nullptr, nullptr, nullptr, nullptr, nullptr, ps_pert.data()
            ) == 0
        );
        bool ps_pert_finite = true;
        for (double val : ps_pert) {
            if (!std::isfinite(val)) {
                ps_pert_finite = false;
                break;
            }
        }
        CHECK(ps_pert_finite);

        // 9. Pa inverse conversion (openlbm_state_grid_to_spec with ps_is_pa=1) on resting path:
        //    representable perturbation (ps' == ps0) succeeds with finite spectral output & round-trip;
        //    unrepresentable ratio overflow (1 Pa / denorm_min) and transform overflow are rejected
        //    without mutating caller output buffer.
        std::vector<double> ps_rep_rest(n2d_t1, tiny_subnormal);
        std::vector<double> spec_rep_rest(ss_t1, 0.0);
        CHECK(
            openlbm_state_grid_to_spec(
                h_t1, nullptr, nullptr, nullptr, ps_rep_rest.data(), 1, spec_rep_rest.data()
            ) == 0
        );
        bool spec_rep_rest_finite = true;
        for (double val : spec_rep_rest) {
            if (!std::isfinite(val)) {
                spec_rep_rest_finite = false;
                break;
            }
        }
        CHECK(spec_rep_rest_finite);
        std::vector<double> ps_rt_rest(n2d_t1, 0.0);
        CHECK(
            openlbm_state_spec_to_grid(
                h_t1, spec_rep_rest.data(), nullptr, nullptr, nullptr, nullptr, nullptr, ps_rt_rest.data()
            ) == 0
        );
        CHECK(ps_rt_rest == ps_rep_rest);

        std::vector<double> ps_unrep_ratio(n2d_t1, 1.0);
        std::vector<double> spec_sentinel(ss_t1, 42.0);
        std::vector<double> spec_out = spec_sentinel;
        CHECK(
            openlbm_state_grid_to_spec(
                h_t1, nullptr, nullptr, nullptr, ps_unrep_ratio.data(), 1, spec_out.data()
            ) == -1
        );
        err = openlbm_last_error(h_t1);
        CHECK(err != nullptr && err[0] != '\0');
        CHECK(spec_out == spec_sentinel);

        // Resting path with finite ratio (~1e308) that overflows g2s_2d summation
        const double tiny_normal_ps = 1e-310;
        CHECK(openlbm_set_basic_state_rest(h_t1, nullptr, tiny_normal_ps) == 0);
        std::vector<double> ps_unrep_transform(n2d_t1, 1e-2);  // ratio = 1e308 (finite), FFT/Legendre sum overflows
        spec_out = spec_sentinel;
        CHECK(
            openlbm_state_grid_to_spec(
                h_t1, nullptr, nullptr, nullptr, ps_unrep_transform.data(), 1, spec_out.data()
            ) == -1
        );
        err = openlbm_last_error(h_t1);
        CHECK(err != nullptr && err[0] != '\0');
        CHECK(spec_out == spec_sentinel);

        // 10. Pa inverse conversion on 3D grid path (ps = 1e-310 Pa):
        //     representable perturbation succeeds with finite round-trip;
        //     unrepresentable ratio overflow (1 Pa) and transform overflow (1e-2 Pa) are rejected
        //     without mutating caller output buffer.
        std::vector<double> ps_3d_tiny(n2d_t1, tiny_normal_ps);
        CHECK(
            openlbm_set_basic_state_grid_ex(
                h_t1, u_init.data(), v_init.data(), T_init.data(), ps_3d_tiny.data(), 0
            ) == 0
        );
        std::vector<double> spec_rep_3d(ss_t1, 0.0);
        CHECK(
            openlbm_state_grid_to_spec(
                h_t1, nullptr, nullptr, nullptr, ps_3d_tiny.data(), 1, spec_rep_3d.data()
            ) == 0
        );
        bool spec_rep_3d_finite = true;
        for (double val : spec_rep_3d) {
            if (!std::isfinite(val)) {
                spec_rep_3d_finite = false;
                break;
            }
        }
        CHECK(spec_rep_3d_finite);
        std::vector<double> ps_rt_3d(n2d_t1, 0.0);
        CHECK(
            openlbm_state_spec_to_grid(
                h_t1, spec_rep_3d.data(), nullptr, nullptr, nullptr, nullptr, nullptr, ps_rt_3d.data()
            ) == 0
        );
        bool ps_rt_3d_ok = true;
        for (std::size_t i = 0; i < n2d_t1; ++i) {
            if (!std::isfinite(ps_rt_3d[i]) ||
                std::abs(ps_rt_3d[i] - tiny_normal_ps) > 4.0 * std::abs(std::nextafter(tiny_normal_ps, 1.0) - tiny_normal_ps)) {
                ps_rt_3d_ok = false;
                break;
            }
        }
        CHECK(ps_rt_3d_ok);

        spec_out = spec_sentinel;
        CHECK(
            openlbm_state_grid_to_spec(
                h_t1, nullptr, nullptr, nullptr, ps_unrep_ratio.data(), 1, spec_out.data()
            ) == -1
        );
        err = openlbm_last_error(h_t1);
        CHECK(err != nullptr && err[0] != '\0');
        CHECK(spec_out == spec_sentinel);

        spec_out = spec_sentinel;
        CHECK(
            openlbm_state_grid_to_spec(
                h_t1, nullptr, nullptr, nullptr, ps_unrep_transform.data(), 1, spec_out.data()
            ) == -1
        );
        err = openlbm_last_error(h_t1);
        CHECK(err != nullptr && err[0] != '\0');
        CHECK(spec_out == spec_sentinel);

        openlbm_destroy(h_t1);
    }

    if (g_failures != 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "All C API basic-state compatibility tests passed.\n";
    return 0;
}
