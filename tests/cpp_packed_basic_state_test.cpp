#include "openlbm/operator.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

openlbm::BasicState make_nonrest_state(const openlbm::Grid& grid,
                                       const openlbm::SpectralTransform& spec, double scale,
                                       bool predivided_sigdot) {
    openlbm::BasicState bs;
    bs.allocate(grid);
    bs.is_rest = false;
    bs.sigdot_over_sigma = predivided_sigdot;
    bs.T0 = openlbm::default_temperature_profile(grid.sigma);
    bs.ps0 = grid.p_ref;

    const int K = grid.nlev;
    const int nlat = grid.nlat;
    const int nlon = grid.nlon;
    const std::size_t n2d = static_cast<std::size_t>(nlat) * static_cast<std::size_t>(nlon);
    std::vector<double> sv(static_cast<std::size_t>(grid.nmodes), 0.0);
    std::vector<double> sd(static_cast<std::size_t>(grid.nmodes), 0.0);

    for (int k = 0; k < K; ++k) {
        const double sig = grid.sigma[static_cast<std::size_t>(k)];
        const double jet = 18.0 * scale * std::sin(3.14159265358979323846 * sig);
        double* uk = bs.u.data() + static_cast<std::size_t>(k) * n2d;
        double* vk = bs.v.data() + static_cast<std::size_t>(k) * n2d;
        double* Tk = bs.T.data() + static_cast<std::size_t>(k) * n2d;
        double* Tanomk = bs.T_anom.data() + static_cast<std::size_t>(k) * n2d;
        double* vork = bs.vor.data() + static_cast<std::size_t>(k) * n2d;
        double* divk = bs.div.data() + static_cast<std::size_t>(k) * n2d;
        double* absv = bs.abs_vor.data() + static_cast<std::size_t>(k) * n2d;
        double* opk = bs.omega_over_p.data() + static_cast<std::size_t>(k) * n2d;

        for (int j = 0; j < nlat; ++j) {
            const double lat = grid.lat_rad[static_cast<std::size_t>(j)];
            const double c = grid.coslat[static_cast<std::size_t>(j)];
            const double s = std::sin(lat);
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
                const double lon = grid.lon_rad[static_cast<std::size_t>(i)];
                uk[idx] = jet * c * c + 2.5 * scale * std::cos(2.0 * lon) * c;
                vk[idx] = 1.7 * scale * std::sin(2.0 * 3.14159265358979323846 * sig) * s *
                          std::sin(2.0 * lon);
                Tk[idx] = bs.T0[static_cast<std::size_t>(k)] + 6.0 * scale * c * std::cos(lon);
                Tanomk[idx] = Tk[idx] - bs.T0[static_cast<std::size_t>(k)];
                opk[idx] = 1.3e-6 * scale * c * std::sin(lon + sig);
            }
        }
        spec.uv_to_vordiv_2d(uk, vk, sv.data(), sd.data());
        spec.s2g_2d(sv.data(), vork);
        spec.s2g_2d(sd.data(), divk);
        for (int j = 0; j < nlat; ++j) {
            const double fcor =
                2.0 * grid.omega * std::sin(grid.lat_rad[static_cast<std::size_t>(j)]);
            for (int i = 0; i < nlon; ++i) {
                const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
                absv[idx] = vork[idx] + fcor;
            }
        }
    }

    for (int p = 1; p < K; ++p) {
        double* sdk = bs.sigdot_half_tb.data() + static_cast<std::size_t>(p) * n2d;
        const double sig_face = grid.sigma_half_tb[static_cast<std::size_t>(p)];
        for (std::size_t idx = 0; idx < n2d; ++idx) {
            const double raw =
                2.0e-7 * scale * std::sin(0.03 * static_cast<double>(idx + 1) + 0.5 * p);
            sdk[idx] = predivided_sigdot ? (raw / sig_face) : raw;
        }
    }

    for (int j = 0; j < nlat; ++j) {
        const double c = grid.coslat[static_cast<std::size_t>(j)];
        for (int i = 0; i < nlon; ++i) {
            const std::size_t idx = static_cast<std::size_t>(j) * nlon + i;
            const double lon = grid.lon_rad[static_cast<std::size_t>(i)];
            bs.pi[idx] = 0.012 * scale * c * c * std::cos(lon);
            bs.ps[idx] = bs.ps0 * std::exp(bs.pi[idx]);
        }
    }
    std::vector<double> pi_spec(static_cast<std::size_t>(grid.nmodes), 0.0);
    spec.g2s_2d(bs.pi.data(), pi_spec.data());
    spec.grad_2d(pi_spec.data(), bs.dpi_dx.data(), bs.dpi_dy.data());
    return bs;
}

openlbm::State make_test_state(const openlbm::Grid& grid) {
    openlbm::State x(grid);
    for (std::size_t i = 0; i < x.data.size(); ++i) {
        x.data[i] = 1e-5 * std::sin(0.17 * static_cast<double>(i + 1));
    }
    return x;
}

double max_rel_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double max_abs = 0.0;
    double max_ref = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        max_abs = std::max(max_abs, std::abs(a[i] - b[i]));
        max_ref = std::max(max_ref, std::abs(b[i]));
    }
    return (max_ref > 0.0) ? (max_abs / max_ref) : max_abs;
}

void verify_grid_case(int T, int nlat, int nlon, int nlev, openlbm::VerticalScheme scheme,
                      bool reverse_sigma) {
    openlbm::Config cfg = openlbm::Config::make_default(T, nlev);
    cfg.nlat = nlat;
    cfg.nlon = nlon;
    cfg.vertical_scheme = scheme;
    cfg.num_threads = 2;
    cfg.precond_max_bytes = std::size_t{64} << 20;
    if (reverse_sigma) {
        std::reverse(cfg.sigma.begin(), cfg.sigma.end());
    }

    openlbm::Grid grid = openlbm::Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(), cfg.radius, cfg.omega,
        cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref, nullptr, cfg.vertical_scheme);
    openlbm::SpectralTransform spec(grid);

    const std::size_t K = static_cast<std::size_t>(grid.nlev);
    const std::size_t n2d =
        static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    const std::size_t n3d = K * n2d;

    const openlbm::BasicState bs1 = make_nonrest_state(grid, spec, 1.0, /*predivided=*/false);
    const openlbm::BasicState bs2 = make_nonrest_state(grid, spec, 1.35, /*predivided=*/false);
    const openlbm::BasicState bs2_prediv =
        make_nonrest_state(grid, spec, 1.35, /*predivided=*/true);

    const openlbm::State x = make_test_state(grid);

    // 1. Bind bs1, verify unpack_basic_state_3d (full and partial) after release_3d_buffers().
    openlbm::BasicState bs1_released = bs1;
    openlbm::LinearOperator op(grid, spec, cfg);
    op.set_basic_state(bs1_released);
    const std::size_t mem_bs1 = op.memory_bytes();
    bs1_released.release_3d_buffers();

    std::vector<double> u_out(n3d, -1.0), v_out(n3d, -1.0), T_out(n3d, -1.0);
    CHECK(op.unpack_basic_state_3d(u_out.data(), v_out.data(), T_out.data()));
    CHECK(std::memcmp(u_out.data(), bs1.u.data(), n3d * sizeof(double)) == 0);
    CHECK(std::memcmp(v_out.data(), bs1.v.data(), n3d * sizeof(double)) == 0);
    CHECK(std::memcmp(T_out.data(), bs1.T.data(), n3d * sizeof(double)) == 0);

    std::fill(u_out.begin(), u_out.end(), -2.0);
    std::fill(v_out.begin(), v_out.end(), -2.0);
    std::fill(T_out.begin(), T_out.end(), -2.0);
    CHECK(op.unpack_basic_state_3d(u_out.data(), nullptr, nullptr));
    CHECK(op.unpack_basic_state_3d(nullptr, v_out.data(), nullptr));
    CHECK(op.unpack_basic_state_3d(nullptr, nullptr, T_out.data()));
    CHECK(std::memcmp(u_out.data(), bs1.u.data(), n3d * sizeof(double)) == 0);
    CHECK(std::memcmp(v_out.data(), bs1.v.data(), n3d * sizeof(double)) == 0);
    CHECK(std::memcmp(T_out.data(), bs1.T.data(), n3d * sizeof(double)) == 0);

    // 2. Same-grid 3D-to-3D rebind bs1 -> bs2: memory_bytes stays constant and output matches
    // fresh.
    op.set_basic_state(bs2);
    CHECK(op.memory_bytes() == mem_bs1);

    openlbm::LinearOperator op_fresh(grid, spec, cfg);
    op_fresh.set_basic_state(bs2);
    CHECK(op.memory_bytes() == op_fresh.memory_bytes());

    openlbm::State y_rebind(grid), y_fresh(grid), y_prediv(grid);
    op.apply(x, y_rebind);
    op_fresh.apply(x, y_fresh);
    CHECK(std::memcmp(y_rebind.data.data(), y_fresh.data.data(),
                      y_rebind.data.size() * sizeof(double)) == 0);

    // 3. sigdot_over_sigma=true with pre-divided sigdot_half_tb matches sigdot_over_sigma=false
    //    bit-for-bit.
    openlbm::LinearOperator op_prediv(grid, spec, cfg);
    op_prediv.set_basic_state(bs2_prediv);
    op_prediv.apply(x, y_prediv);
    CHECK(std::memcmp(y_prediv.data.data(), y_fresh.data.data(),
                      y_prediv.data.size() * sizeof(double)) == 0);

    // 4. Unpack after rebind matches bs2 bit-for-bit (no stale bs1 data in tail lanes).
    CHECK(op.unpack_basic_state_3d(u_out.data(), v_out.data(), T_out.data()));
    CHECK(std::memcmp(u_out.data(), bs2.u.data(), n3d * sizeof(double)) == 0);
    CHECK(std::memcmp(v_out.data(), bs2.v.data(), n3d * sizeof(double)) == 0);
    CHECK(std::memcmp(T_out.data(), bs2.T.data(), n3d * sizeof(double)) == 0);

    // 5. ZonalPreconditioner construction and cutoff changes match fresh operator bit-for-bit.
    openlbm::State z_op(grid), z_fresh(grid);
    op.apply_preconditioner(x, z_op);
    op_fresh.apply_preconditioner(x, z_fresh);
    CHECK(std::memcmp(z_op.data.data(), z_fresh.data.data(), z_op.data.size() * sizeof(double)) ==
          0);

    const std::size_t budgets[3] = {std::size_t{256} << 10, std::size_t{1024},
                                    std::size_t{64} << 20};
    for (std::size_t b : budgets) {
        op.set_precond_max_bytes(b);
        openlbm::Config c_ref = cfg;
        c_ref.precond_max_bytes = b;
        openlbm::LinearOperator ref(grid, spec, c_ref);
        ref.set_basic_state(bs2);
        op.apply_preconditioner(x, z_op);
        ref.apply_preconditioner(x, z_fresh);
        CHECK(std::memcmp(z_op.data.data(), z_fresh.data.data(),
                          z_op.data.size() * sizeof(double)) == 0);
    }
}

void verify_sigma_order_invariance(int T, int nlat, int nlon, int nlev,
                                   openlbm::VerticalScheme scheme) {
    openlbm::Config cfg_std = openlbm::Config::make_default(T, nlev);
    cfg_std.nlat = nlat;
    cfg_std.nlon = nlon;
    cfg_std.vertical_scheme = scheme;
    cfg_std.num_threads = 1;

    openlbm::Config cfg_rev = cfg_std;
    std::reverse(cfg_rev.sigma.begin(), cfg_rev.sigma.end());
    std::reverse(cfg_rev.rayleigh_vor.begin(), cfg_rev.rayleigh_vor.end());
    std::reverse(cfg_rev.rayleigh_div.begin(), cfg_rev.rayleigh_div.end());
    std::reverse(cfg_rev.newtonian_T.begin(), cfg_rev.newtonian_T.end());

    openlbm::Grid g_std = openlbm::Grid::create(
        cfg_std.truncation, cfg_std.nlat, cfg_std.nlon, cfg_std.nlev, cfg_std.sigma.data(),
        cfg_std.radius, cfg_std.omega, cfg_std.gravity, cfg_std.r_gas, cfg_std.cp, cfg_std.p_ref,
        nullptr, cfg_std.vertical_scheme);
    openlbm::Grid g_rev = openlbm::Grid::create(
        cfg_rev.truncation, cfg_rev.nlat, cfg_rev.nlon, cfg_rev.nlev, cfg_rev.sigma.data(),
        cfg_rev.radius, cfg_rev.omega, cfg_rev.gravity, cfg_rev.r_gas, cfg_rev.cp, cfg_rev.p_ref,
        nullptr, cfg_rev.vertical_scheme);

    openlbm::SpectralTransform s_std(g_std), s_rev(g_rev);
    const openlbm::BasicState bs_std = make_nonrest_state(g_std, s_std, 1.0, false);

    // Construct physically identical basic state on reversed sigma grid.
    openlbm::BasicState bs_rev;
    bs_rev.allocate(g_rev);
    bs_rev.is_rest = false;
    bs_rev.ps0 = bs_std.ps0;
    bs_rev.pi = bs_std.pi;
    bs_rev.ps = bs_std.ps;
    bs_rev.dpi_dx = bs_std.dpi_dx;
    bs_rev.dpi_dy = bs_std.dpi_dy;
    bs_rev.sigdot_half_tb = bs_std.sigdot_half_tb;
    const int K = g_std.nlev;
    const std::size_t n2d =
        static_cast<std::size_t>(g_std.nlat) * static_cast<std::size_t>(g_std.nlon);
    for (int k = 0; k < K; ++k) {
        const int kr = K - 1 - k;
        bs_rev.T0[static_cast<std::size_t>(kr)] = bs_std.T0[static_cast<std::size_t>(k)];
        bs_rev.omega_bar[static_cast<std::size_t>(kr)] =
            bs_std.omega_bar[static_cast<std::size_t>(k)];
        auto copy_lvl = [&](const std::vector<double>& src, std::vector<double>& dst) {
            std::memcpy(dst.data() + static_cast<std::size_t>(kr) * n2d,
                        src.data() + static_cast<std::size_t>(k) * n2d, n2d * sizeof(double));
        };
        copy_lvl(bs_std.u, bs_rev.u);
        copy_lvl(bs_std.v, bs_rev.v);
        copy_lvl(bs_std.vor, bs_rev.vor);
        copy_lvl(bs_std.div, bs_rev.div);
        copy_lvl(bs_std.abs_vor, bs_rev.abs_vor);
        copy_lvl(bs_std.T, bs_rev.T);
        copy_lvl(bs_std.T_anom, bs_rev.T_anom);
        copy_lvl(bs_std.omega_over_p, bs_rev.omega_over_p);
    }

    openlbm::LinearOperator op_std(g_std, s_std, cfg_std);
    openlbm::LinearOperator op_rev(g_rev, s_rev, cfg_rev);
    op_std.set_basic_state(bs_std);
    op_rev.set_basic_state(bs_rev);

    const openlbm::State x_std = make_test_state(g_std);
    openlbm::State x_rev(g_rev);
    const std::size_t nm = static_cast<std::size_t>(g_std.nmodes);
    for (int f = 0; f < 3; ++f) {
        for (int k = 0; k < K; ++k) {
            const int kr = K - 1 - k;
            std::memcpy(x_rev.data.data() + (static_cast<std::size_t>(f) * K + kr) * nm,
                        x_std.data.data() + (static_cast<std::size_t>(f) * K + k) * nm,
                        nm * sizeof(double));
        }
    }
    std::memcpy(x_rev.pi(), x_std.pi(), nm * sizeof(double));

    openlbm::State y_std(g_std), y_rev(g_rev);
    op_std.apply(x_std, y_std);
    op_rev.apply(x_rev, y_rev);

    openlbm::State y_rev_unflipped(g_std);
    for (int f = 0; f < 3; ++f) {
        for (int k = 0; k < K; ++k) {
            const int kr = K - 1 - k;
            std::memcpy(y_rev_unflipped.data.data() + (static_cast<std::size_t>(f) * K + k) * nm,
                        y_rev.data.data() + (static_cast<std::size_t>(f) * K + kr) * nm,
                        nm * sizeof(double));
        }
    }
    std::memcpy(y_rev_unflipped.pi(), y_rev.pi(), nm * sizeof(double));

    const double rel = max_rel_diff(y_std.data, y_rev_unflipped.data);
    CHECK(rel < 1e-13);

    // Also verify ZonalPreconditioner invariance across sigma ordering.
    openlbm::State z_std(g_std), z_rev(g_rev);
    op_std.apply_preconditioner(x_std, z_std);
    op_rev.apply_preconditioner(x_rev, z_rev);
    openlbm::State z_rev_unflipped(g_std);
    for (int f = 0; f < 3; ++f) {
        for (int k = 0; k < K; ++k) {
            const int kr = K - 1 - k;
            std::memcpy(z_rev_unflipped.data.data() + (static_cast<std::size_t>(f) * K + k) * nm,
                        z_rev.data.data() + (static_cast<std::size_t>(f) * K + kr) * nm,
                        nm * sizeof(double));
        }
    }
    std::memcpy(z_rev_unflipped.pi(), z_rev.pi(), nm * sizeof(double));
    const double rel_z = max_rel_diff(z_std.data, z_rev_unflipped.data);
    // Compact FP16 off-diagonal Schur tables have ~1e-3 quantization noise across permuted sigma
    // orderings; legacy FP32 Schur tables agree within 1e-5.
    const char* schur_prec = nullptr;
#if defined(_MSC_VER)
    char schur_prec_buf[64] = {};
    std::size_t schur_prec_len = 0;
    if (getenv_s(&schur_prec_len, schur_prec_buf, sizeof(schur_prec_buf),
                 "OPENLBM_SCHUR_PRECISION") == 0 &&
        schur_prec_len > 1) {
        schur_prec = schur_prec_buf;
    }
#else
    schur_prec = std::getenv("OPENLBM_SCHUR_PRECISION");
#endif
    const bool fp32_schur = schur_prec != nullptr && (std::strcmp(schur_prec, "fp32") == 0 ||
                                                      std::strcmp(schur_prec, "FP32") == 0);
    CHECK(rel_z < (fp32_schur ? 1e-5 : 1e-2));
}

void verify_reverse_sigma_tail_bitwise(openlbm::VerticalScheme scheme) {
    // Legal T5L7 10x16 tail grid (n2d = 160 = 2 * 64 + 32) in descending-sigma
    // ("reverse-sigma", surface-to-top) order where top_to_bot[p] = K - 1 - p.
    openlbm::Config cfg = openlbm::Config::make_default(5, 7);
    cfg.nlat = 10;
    cfg.nlon = 16;
    cfg.vertical_scheme = scheme;
    cfg.num_threads = 1;

    openlbm::Grid grid = openlbm::Grid::create(
        cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(), cfg.radius, cfg.omega,
        cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref, nullptr, cfg.vertical_scheme);
    CHECK(grid.sigma_descending);
    const int K = grid.nlev;
    const std::size_t n2d =
        static_cast<std::size_t>(grid.nlat) * static_cast<std::size_t>(grid.nlon);
    const std::size_t nm = static_cast<std::size_t>(grid.nmodes);
    CHECK(n2d == 160);
    CHECK(n2d % 64 != 0);

    openlbm::SpectralTransform spec(grid);

    // 1. Bitwise S_p increasing-k accumulation order regression.
    // Use a non-rest basic state with zero dpi_dx/dpi_dy and a purely divergent
    // (m=0, n=0) perturbation whose per-level amplitudes are exact powers of 2.
    // Then A_p == 0, da[k] == c[k] across all 160 grid points (including the
    // 32-point tail tile), and dsigma[k] * c[k] has zero mantissa rounding so
    // FMA and non-FMA produce identical bits while increasing-k vs top-to-bottom
    // accumulation orders differ provably.
    openlbm::BasicState bs_zero_grad = make_nonrest_state(grid, spec, 1.0, false);
    std::fill(bs_zero_grad.pi.begin(), bs_zero_grad.pi.end(), 0.0);
    std::fill(bs_zero_grad.ps.begin(), bs_zero_grad.ps.end(), bs_zero_grad.ps0);
    std::fill(bs_zero_grad.dpi_dx.begin(), bs_zero_grad.dpi_dx.end(), 0.0);
    std::fill(bs_zero_grad.dpi_dy.begin(), bs_zero_grad.dpi_dy.end(), 0.0);

    openlbm::State x_order(grid);
    std::vector<double> c_lev(static_cast<std::size_t>(K), std::ldexp(1.0, -53));
    c_lev[0] = 1.0;
    for (int k = 0; k < K; ++k) {
        x_order.div(k)[0] = c_lev[static_cast<std::size_t>(k)];
    }

    double S_inc = 0.0;
    for (int k = 0; k < K; ++k) {
        S_inc += grid.dsigma[static_cast<std::size_t>(k)] * c_lev[static_cast<std::size_t>(k)];
    }
    double S_tb = 0.0;
    for (int p = 0; p < K; ++p) {
        const int k = grid.top_to_bot[static_cast<std::size_t>(p)];
        S_tb += grid.dsigma[static_cast<std::size_t>(k)] * c_lev[static_cast<std::size_t>(k)];
    }
    CHECK(std::memcmp(&S_inc, &S_tb, sizeof(double)) != 0);

    std::vector<double> dpi_grid_ref(n2d, -S_inc);
    std::vector<double> y_pi_ref(nm, 0.0);
    spec.g2s_2d(dpi_grid_ref.data(), y_pi_ref.data());

    openlbm::State y_order_1t(grid), y_order_4t(grid);
    for (int nt : {1, 4}) {
        openlbm::Config cfg_nt = cfg;
        cfg_nt.num_threads = nt;
        openlbm::LinearOperator op(grid, spec, cfg_nt);
        op.set_basic_state(bs_zero_grad);
        openlbm::State& y_out = (nt == 1) ? y_order_1t : y_order_4t;
        op.apply(x_order, y_out);
        CHECK(std::memcmp(y_out.pi(), y_pi_ref.data(), nm * sizeof(double)) == 0);
    }
    CHECK(std::memcmp(y_order_1t.pi(), y_order_4t.pi(), nm * sizeof(double)) == 0);
    CHECK(max_rel_diff(y_order_1t.data, y_order_4t.data) < 1e-14);

    // 2. Full non-rest basic state with non-zero surface pressure gradients:
    // verify 1-thread and 4-thread apply() are repeatable bit-for-bit and agree to
    // machine precision on the T5L7 10x16 reverse-sigma tail grid.
    const openlbm::BasicState bs_full = make_nonrest_state(grid, spec, 1.0, false);
    const openlbm::State x_full = make_test_state(grid);
    openlbm::Config cfg_1t = cfg;
    cfg_1t.num_threads = 1;
    openlbm::Config cfg_4t = cfg;
    cfg_4t.num_threads = 4;

    openlbm::LinearOperator op_1t(grid, spec, cfg_1t);
    openlbm::LinearOperator op_4t(grid, spec, cfg_4t);
    op_1t.set_basic_state(bs_full);
    op_4t.set_basic_state(bs_full);

    openlbm::State y_1t(grid), y_1t_rep(grid), y_4t(grid), y_4t_rep(grid);
    op_1t.apply(x_full, y_1t);
    op_1t.apply(x_full, y_1t_rep);
    op_4t.apply(x_full, y_4t);
    op_4t.apply(x_full, y_4t_rep);
    CHECK(std::memcmp(y_1t.data.data(), y_1t_rep.data.data(), y_1t.data.size() * sizeof(double)) ==
          0);
    CHECK(std::memcmp(y_4t.data.data(), y_4t_rep.data.data(), y_4t.data.size() * sizeof(double)) ==
          0);
    CHECK(max_rel_diff(y_1t.data, y_4t.data) < 1e-14);
}

} // namespace

int main() {
    const openlbm::VerticalScheme schemes[2] = {
        openlbm::VerticalScheme::SimmonsBurridge,
        openlbm::VerticalScheme::ArakawaSuarez,
    };

    // Test non-divisible n2d % 64 tail tiles (48 % 64 == 48, 160 % 64 == 32) and
    // divisible tiles (2048 % 64 == 0).
    struct GridSpec {
        int T, nlat, nlon, nlev;
    };
    const GridSpec grids[3] = {
        {3, 6, 8, 5},    // n2d = 48 -> single partial tile len = 48
        {5, 10, 16, 7},  // n2d = 160 -> 2 full tiles + tail len = 32
        {21, 32, 64, 5}, // n2d = 2048 -> exact multiple of 64
    };

    for (const auto& gs : grids) {
        for (openlbm::VerticalScheme scheme : schemes) {
            verify_grid_case(gs.T, gs.nlat, gs.nlon, gs.nlev, scheme, false);
            verify_grid_case(gs.T, gs.nlat, gs.nlon, gs.nlev, scheme, true);
            verify_sigma_order_invariance(gs.T, gs.nlat, gs.nlon, gs.nlev, scheme);
        }
    }

    for (openlbm::VerticalScheme scheme : schemes) {
        verify_reverse_sigma_tail_bitwise(scheme);
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All packed basic-state cache tests passed.\n";
    return 0;
}
