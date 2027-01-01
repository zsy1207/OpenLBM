#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

#include "openlbm/c_api.hpp"
#include "openlbm/operator.hpp"
#include "openlbm/solver.hpp"
#include "openlbm/spectral.hpp"

#ifdef OPENLBM_STATIC
#include "cpu_dispatch.hpp"
#include "slab_basis.hpp"
#include "solver_kernels.hpp"
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
bool test_schur_updates_avx2();
#endif
#endif

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

bool equals_ignore_case(const char* a, const char* b) noexcept {
    while (*a != '\0' && *b != '\0') {
        const unsigned char ca = static_cast<unsigned char>(*a++);
        const unsigned char cb = static_cast<unsigned char>(*b++);
        if (std::tolower(ca) != std::tolower(cb)) {
            return false;
        }
    }
    return *a == '\0' && *b == '\0';
}

bool read_openlbm_simd_env(char* buf, std::size_t buf_size) noexcept {
    if (buf_size == 0) {
        return false;
    }
    buf[0] = '\0';
#if defined(_MSC_VER)
    std::size_t env_len = 0;
    if (getenv_s(&env_len, buf, buf_size, "OPENLBM_SIMD") == 0 && env_len > 1) {
        return true;
    }
    return false;
#else
    const char* env_val = std::getenv("OPENLBM_SIMD");
    if (env_val == nullptr || env_val[0] == '\0') {
        return false;
    }
    const std::size_t len = std::strlen(env_val);
    if (len >= buf_size) {
        return false;
    }
    std::memcpy(buf, env_val, len + 1);
    return true;
#endif
}

bool env_requests_sse2() noexcept {
    char env_buf[64] = {};
    if (!read_openlbm_simd_env(env_buf, sizeof(env_buf))) {
        return false;
    }
    return equals_ignore_case(env_buf, "sse2") || equals_ignore_case(env_buf, "baseline") ||
           equals_ignore_case(env_buf, "off") || equals_ignore_case(env_buf, "0");
}

bool env_requests_avx2_fma_analysis_packed() noexcept {
    char env_buf[64] = {};
    return read_openlbm_simd_env(env_buf, sizeof(env_buf)) &&
           equals_ignore_case(env_buf, "avx2-fma-packed");
}

bool env_requests_avx2_fma_analysis_legacy() noexcept {
    char env_buf[64] = {};
    return read_openlbm_simd_env(env_buf, sizeof(env_buf)) &&
           equals_ignore_case(env_buf, "avx2-fma-legacy");
}

bool env_requests_avx2_fma_analysis_panels() noexcept {
    return !env_requests_sse2() && !env_requests_avx2_fma_analysis_packed() &&
           !env_requests_avx2_fma_analysis_legacy();
}

double rel_l2_diff(const std::vector<double>& a, const std::vector<double>& b) {
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        diff_sq += d * d;
        ref_sq += b[i] * b[i];
    }
    return std::sqrt(diff_sq) / std::max(std::sqrt(ref_sq), 1e-30);
}

struct DispatchRunResult {
    std::vector<double> s2g_out;
    std::vector<double> g2s_out;
    std::vector<double> uv_u;
    std::vector<double> uv_v;
    std::vector<double> curl_out;
    std::vector<double> div_out;
    std::vector<double> op_apply;
    std::vector<double> op_gw;
    std::vector<double> gmres_x;
    std::vector<double> gmres_lowmem_x;
    std::vector<double> gcrodr_x;
    std::vector<double> bicgstab_x;
    OpenLBMSolveInfoEx gmres_info{};
    OpenLBMSolveInfoEx gmres_lowmem_info{};
    OpenLBMSolveInfoEx gcrodr_info{};
    OpenLBMSolveInfoEx bicgstab_info{};
};

DispatchRunResult run_workload() {
    using namespace openlbm;

    Config cfg = Config::make_default(10, 5);
    cfg.pi_damping = 0.0;
    Grid g = Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                          cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    SpectralTransform spec(g);

    BasicState bs;
    bs.allocate(g);
    bs.is_rest = false;
    bs.T0 = default_temperature_profile(g.sigma);
    bs.ps0 = g.p_ref;

    const int K = g.nlev;
    const int nlat = g.nlat;
    const int nlon = g.nlon;
    for (int k = 0; k < K; ++k) {
        const double s = g.sigma[static_cast<std::size_t>(k)];
        const double vert = std::sin(3.14159265358979323846 * s);
        for (int j = 0; j < nlat; ++j) {
            const double phi = g.lat_rad[static_cast<std::size_t>(j)];
            const double c = std::cos(phi);
            const double s2 = std::sin(2.0 * phi);
            for (int i = 0; i < nlon; ++i) {
                const double lon = g.lon_rad[static_cast<std::size_t>(i)];
                const std::size_t idx = static_cast<std::size_t>((k * nlat + j) * nlon + i);
                bs.u[idx] = 25.0 * vert * s2 * s2 * (1.0 + 0.1 * std::cos(2.0 * lon));
                bs.v[idx] = 1.5 * vert * c * std::sin(2.0 * lon);
                bs.T[idx] = bs.T0[static_cast<std::size_t>(k)] + 10.0 * (c * c - 0.5) +
                            2.0 * c * std::cos(lon);
                bs.T_anom[idx] = bs.T[idx] - bs.T0[static_cast<std::size_t>(k)];
                bs.vor[idx] = 1e-5 * vert * std::sin(phi) * (1.0 + 0.1 * std::cos(lon));
                bs.abs_vor[idx] = g.coriolis[static_cast<std::size_t>(j)] + bs.vor[idx];
                bs.div[idx] = 1e-6 * vert * c * std::sin(2.0 * lon);
            }
        }
    }
    for (int j = 0; j < nlat; ++j) {
        for (int i = 0; i < nlon; ++i) {
            const std::size_t idx = static_cast<std::size_t>(j * nlon + i);
            bs.ps[idx] =
                bs.ps0 * (1.0 + 0.01 * std::cos(2.0 * g.lat_rad[static_cast<std::size_t>(j)]));
            bs.pi[idx] = std::log(bs.ps[idx] / g.p_ref);
        }
    }

    LinearOperator op(g, spec, cfg);
    op.set_basic_state(bs);

    DispatchRunResult res;
    const std::size_t nmodes = static_cast<std::size_t>(g.nmodes);
    const std::size_t ngrid = static_cast<std::size_t>(nlat * nlon);
    const std::size_t N = static_cast<std::size_t>(g.state_size);

    // Deterministic spectral input for spectral batch kernels
    std::vector<double> vor_s(static_cast<std::size_t>(K) * nmodes, 0.0);
    std::vector<double> div_s(static_cast<std::size_t>(K) * nmodes, 0.0);
    for (int k = 0; k < K; ++k) {
        for (std::size_t m = 1; m < nmodes; ++m) {
            const double a = static_cast<double>((k + 1) * (static_cast<int>(m) % 13 - 6));
            vor_s[static_cast<std::size_t>(k) * nmodes + m] = 1e-6 * a / static_cast<double>(m + 3);
            div_s[static_cast<std::size_t>(k) * nmodes + m] =
                -0.5e-6 * a / static_cast<double>(m + 5);
        }
    }

    res.s2g_out.assign(static_cast<std::size_t>(K) * ngrid, 0.0);
    res.g2s_out.assign(static_cast<std::size_t>(K) * nmodes, 0.0);
    res.uv_u.assign(static_cast<std::size_t>(K) * ngrid, 0.0);
    res.uv_v.assign(static_cast<std::size_t>(K) * ngrid, 0.0);
    res.curl_out.assign(static_cast<std::size_t>(K) * nmodes, 0.0);
    res.div_out.assign(static_cast<std::size_t>(K) * nmodes, 0.0);

    spec.s2g_batch(vor_s.data(), res.s2g_out.data(), K);
    spec.g2s_batch(res.s2g_out.data(), res.g2s_out.data(), K);
    spec.vordiv_to_uv_batch(vor_s.data(), div_s.data(), res.uv_u.data(), res.uv_v.data(), K);
    spec.curl_div_batch(res.uv_u.data(), res.uv_v.data(), res.curl_out.data(), res.div_out.data(),
                        K);

    // Forcing vector (smooth localized heating in spectral space)
    std::vector<double> rhs(N, 0.0);
    for (int k = 0; k < K; ++k) {
        const std::size_t t_off = static_cast<std::size_t>(g.temp_offset(k));
        for (std::size_t m = 1; m < std::min<std::size_t>(nmodes, 25); ++m) {
            rhs[t_off + m] = 1e-5 * std::sin(static_cast<double>((k + 1) * (m + 1))) /
                             static_cast<double>(m + 1);
        }
    }

    res.op_apply.assign(N, 0.0);
    res.op_gw.assign(N, 0.0);
    op.apply(rhs.data(), res.op_apply.data());
    op.apply_linear_gw(rhs.data(), res.op_gw.data());

    res.gmres_x.assign(N, 0.0);
    openlbm::solve_gmres_ex(g, op, rhs.data(), res.gmres_x.data(), 1e-10, 200, 40, &res.gmres_info);

    res.gmres_lowmem_x.assign(N, 0.0);
    openlbm::solve_gmres_lowmem_ex(g, op, rhs.data(), res.gmres_lowmem_x.data(), 1e-10, 200, 40,
                                   &res.gmres_lowmem_info);

    res.gcrodr_x.assign(N, 0.0);
    openlbm::solve_gcrodr_ex(g, op, rhs.data(), res.gcrodr_x.data(), 1e-10, 200, 40,
                             &res.gcrodr_info);

    res.bicgstab_x.assign(N, 0.0);
    openlbm::solve_bicgstab_ex(g, op, rhs.data(), res.bicgstab_x.data(), 1e-10, 200,
                               &res.bicgstab_info);

    return res;
}

struct GcroDrRecycleResult {
    std::vector<double> gcrodr_x;
    std::vector<double> gmres_x;
    OpenLBMSolveInfoEx probe_info{};
    OpenLBMSolveInfoEx full_info{};
    OpenLBMSolveInfoEx gmres_info{};
};

// Controlled legal multi-restart GCRO-DR case on T10L5 (N = 1936 = 3 * 512 + 6 * 64 + 16,
// exercising full tiles, full 64-element sub-tiles, and a 16-element partial sub-tile tail).
// Flexible GCRO-DR selects m_max = min(b.m_mem_cap, max_iter, 200) = 200 independently of
// the restart argument. Using restart = 201 (> m_max) disables unscaled_refresh at j <= 200.
// With max_iter = 370 (< 2 * 200), two unrecycled cycles cannot finish within 370 iterations;
// observing cycles = matvecs - iterations >= 3 with pinned_converged == 0 and residual >> tol
// therefore proves cycle 2 ran with m_arn = 200 - k_cur < 200 (k_cur > 0) and restart 2
// executed both build_cross_matrix and update_recycled_bases_inplace with k_old > 0.
GcroDrRecycleResult run_gcrodr_recycling_workload() {
    using namespace openlbm;

    constexpr double kDampScale = 0.30;
    Config cfg = Config::make_default(10, 5);
    cfg.pi_damping = 0.0;
    for (double& v : cfg.rayleigh_vor)
        v *= kDampScale;
    for (double& v : cfg.rayleigh_div)
        v *= kDampScale;
    for (double& v : cfg.newtonian_T)
        v *= kDampScale;
    cfg.hdiff_efold_sec /= kDampScale;

    Grid g = Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                          cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    SpectralTransform spec(g);

    BasicState bs;
    bs.allocate(g);
    bs.is_rest = false;
    bs.T0 = default_temperature_profile(g.sigma);
    bs.ps0 = g.p_ref;

    const int K = g.nlev;
    const int nlat = g.nlat;
    const int nlon = g.nlon;
    for (int k = 0; k < K; ++k) {
        const double s = g.sigma[static_cast<std::size_t>(k)];
        const double vert = std::sin(3.14159265358979323846 * s);
        for (int j = 0; j < nlat; ++j) {
            const double phi = g.lat_rad[static_cast<std::size_t>(j)];
            const double c = std::cos(phi);
            const double s2 = std::sin(2.0 * phi);
            for (int i = 0; i < nlon; ++i) {
                const double lon = g.lon_rad[static_cast<std::size_t>(i)];
                const std::size_t idx = static_cast<std::size_t>((k * nlat + j) * nlon + i);
                bs.u[idx] = 25.0 * vert * s2 * s2 *
                            (1.0 + 0.9 * std::cos(2.0 * lon) + 0.4 * std::sin(3.0 * lon));
                bs.v[idx] = 8.0 * vert * c * std::sin(2.0 * lon);
                bs.T[idx] = bs.T0[static_cast<std::size_t>(k)] + 15.0 * (c * c - 0.5) +
                            8.0 * c * std::cos(lon);
                bs.T_anom[idx] = bs.T[idx] - bs.T0[static_cast<std::size_t>(k)];
                bs.vor[idx] = 3e-5 * vert * std::sin(phi) * (1.0 + 0.8 * std::cos(lon));
                bs.abs_vor[idx] = g.coriolis[static_cast<std::size_t>(j)] + bs.vor[idx];
                bs.div[idx] = 3e-6 * vert * c * std::sin(2.0 * lon);
            }
        }
    }
    for (int j = 0; j < nlat; ++j) {
        for (int i = 0; i < nlon; ++i) {
            const std::size_t idx = static_cast<std::size_t>(j * nlon + i);
            bs.ps[idx] =
                bs.ps0 * (1.0 + 0.02 * std::cos(2.0 * g.lat_rad[static_cast<std::size_t>(j)]));
            bs.pi[idx] = std::log(bs.ps[idx] / g.p_ref);
        }
    }

    LinearOperator op(g, spec, cfg);
    op.set_basic_state(bs);

    const std::size_t nmodes = static_cast<std::size_t>(g.nmodes);
    const std::size_t N = static_cast<std::size_t>(g.state_size);
    std::vector<double> rhs(N, 0.0);
    for (int k = 0; k < K; ++k) {
        const std::size_t t_off = static_cast<std::size_t>(g.temp_offset(k));
        for (std::size_t m = 1; m < std::min<std::size_t>(nmodes, 25); ++m) {
            rhs[t_off + m] = 1e-5 * std::sin(static_cast<double>((k + 1) * (m + 1))) /
                             static_cast<double>(m + 1);
        }
    }

    GcroDrRecycleResult out;
    std::vector<double> probe_x(N, 0.0);
    openlbm::solve_gcrodr_ex(g, op, rhs.data(), probe_x.data(), 1e-10, 370, 201, &out.probe_info,
                             OPENLBM_NORM_UNSCALED);

    out.gcrodr_x.assign(N, 0.0);
    openlbm::solve_gcrodr_ex(g, op, rhs.data(), out.gcrodr_x.data(), 1e-10, 800, 201,
                             &out.full_info, OPENLBM_NORM_UNSCALED);

    out.gmres_x.assign(N, 0.0);
    openlbm::solve_gmres_ex(g, op, rhs.data(), out.gmres_x.data(), 1e-10, 800, 201, &out.gmres_info,
                            OPENLBM_NORM_UNSCALED);
    return out;
}

#ifdef OPENLBM_STATIC
void test_gcrodr_restart_tile_kernel_parity() {
    using openlbm::detail::dispatch_gcrodr_cross_dot_tile;
    using openlbm::detail::dispatch_gcrodr_update_recycled_tile;
    using openlbm::detail::FloatSlabBasis;
    using openlbm::detail::kBasisTileSize;
    using openlbm::detail::set_force_baseline_for_testing;
    using openlbm::detail::SlabBasis;

    struct Case {
        std::size_t n;
        int k_old;
        int j_cur;
        int k_new;
    };
    // Cover k_old == 0, k_old/k_new/(m+1) not divisible by 4, partial tails (len < 4, len < 8,
    // and len % 8 != 0), full tile (512), and multi-tile grids with partial tail
    // (515 = 512 + 3, 649 = 512 + 137).
    const Case cases[] = {
        {3, 2, 1, 1},   {5, 0, 7, 3},   {7, 3, 5, 1},    {9, 1, 2, 1},  {19, 0, 9, 5},
        {64, 3, 6, 5},  {65, 3, 6, 5},  {66, 6, 5, 4},   {67, 4, 7, 6}, {137, 7, 6, 5},
        {512, 5, 7, 7}, {515, 4, 6, 6}, {649, 9, 8, 11},
    };

    for (const Case& c : cases) {
        const int m = c.k_old + c.j_cur;
        const std::size_t nblk = (c.n + kBasisTileSize - 1) / kBasisTileSize;

        auto make_bases = [&](SlabBasis& V, FloatSlabBasis& Z, FloatSlabBasis& V_tilde) {
            for (int col = 0; col <= m; ++col) {
                double* vp = V.ensure_col(col);
                for (std::size_t t = 0; t < c.n; ++t) {
                    vp[t] = std::sin(0.013 * static_cast<double>(t + 1) +
                                     0.37 * static_cast<double>(col + 1));
                }
            }
            for (int col = 0; col < m; ++col) {
                float* zp = Z.ensure_col(col);
                for (std::size_t t = 0; t < c.n; ++t) {
                    zp[t] = static_cast<float>(std::cos(0.017 * static_cast<double>(t + 1) -
                                                        0.29 * static_cast<double>(col + 1)));
                }
            }
            const int vt_cols = std::max(c.k_old, c.k_new);
            for (int col = 0; col < vt_cols; ++col) {
                float* vtp = V_tilde.ensure_col(col);
                for (std::size_t t = 0; t < c.n; ++t) {
                    vtp[t] =
                        static_cast<float>(0.5 * std::sin(0.023 * static_cast<double>(t + 1) +
                                                          0.41 * static_cast<double>(col + 1)));
                }
            }
        };

        std::vector<double> Q_C(static_cast<std::size_t>(m + 1) *
                                static_cast<std::size_t>(c.k_new));
        for (int i = 0; i <= m; ++i) {
            for (int r = 0; r < c.k_new; ++r) {
                Q_C[static_cast<std::size_t>(i) * static_cast<std::size_t>(c.k_new) +
                    static_cast<std::size_t>(r)] = 0.2 * std::sin(0.5 * static_cast<double>(i + 1) +
                                                                  0.7 * static_cast<double>(r + 1));
            }
        }
        std::vector<double> P_k(static_cast<std::size_t>(m) * static_cast<std::size_t>(c.k_new));
        for (int i = 0; i < m; ++i) {
            for (int r = 0; r < c.k_new; ++r) {
                P_k[static_cast<std::size_t>(i) * static_cast<std::size_t>(c.k_new) +
                    static_cast<std::size_t>(r)] = 0.2 * std::cos(0.3 * static_cast<double>(i + 1) -
                                                                  0.9 * static_cast<double>(r + 1));
            }
        }

        auto run_once = [&](bool force_baseline, bool use_packed, std::vector<double>& cross_out,
                            std::vector<double>& v_out, std::vector<double>& z_out,
                            std::vector<double>& vt_out) {
            set_force_baseline_for_testing(force_baseline);
            SlabBasis V(c.n, m + 1, m + 1);
            FloatSlabBasis Z(c.n, std::max(m, c.k_new), std::max(m, c.k_new));
            FloatSlabBasis V_tilde(c.n, std::max(c.k_old, c.k_new), std::max(c.k_old, c.k_new));
            make_bases(V, Z, V_tilde);

            const std::size_t cross_elems =
                static_cast<std::size_t>(m + 1) * static_cast<std::size_t>(c.k_old);
            cross_out.assign(cross_elems, 0.0);
            constexpr double guard = -0x1p82;
            if (c.k_old > 0) {
                std::vector<double> cross_buf(cross_elems + 2, 0.0);
                cross_buf.front() = guard;
                cross_buf.back() = guard;
                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b = blk * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, c.n - b);
                    dispatch_gcrodr_cross_dot_tile(V, m + 1, V_tilde, c.k_old, b, len,
                                                   cross_buf.data() + 1);
                    CHECK(cross_buf.front() == guard && cross_buf.back() == guard);
                }
                std::copy(cross_buf.begin() + 1, cross_buf.end() - 1, cross_out.begin());
            }

            const std::size_t slot =
                openlbm::detail::kRecycleSubTileSize * static_cast<std::size_t>(c.k_new);
            const std::size_t pack_slot = openlbm::detail::checked_align_up(
                openlbm::detail::kRecycleSubTileSize * static_cast<std::size_t>(m + 1),
                openlbm::detail::kAlignDoubles);
            std::vector<double> scratch[3];
            for (auto& panel : scratch)
                panel.assign(slot + 2, guard);
            std::vector<double> pack_buf(pack_slot + 2, guard);
            for (std::size_t blk = 0; blk < nblk; ++blk) {
                const std::size_t b = blk * kBasisTileSize;
                const std::size_t len = std::min(kBasisTileSize, c.n - b);
                dispatch_gcrodr_update_recycled_tile(
                    V, Z, V_tilde, c.k_old, m, c.k_new, Q_C.data(), c.k_new, P_k.data(), c.k_new, b,
                    len, scratch[0].data() + 1, scratch[1].data() + 1, scratch[2].data() + 1,
                    use_packed ? (pack_buf.data() + 1) : nullptr);
                for (const auto& panel : scratch) {
                    CHECK(panel.front() == guard && panel.back() == guard);
                }
                if (use_packed) {
                    CHECK(pack_buf.front() == guard && pack_buf.back() == guard);
                }
            }

            v_out.resize(c.n * static_cast<std::size_t>(c.k_new));
            z_out.resize(c.n * static_cast<std::size_t>(c.k_new));
            vt_out.resize(c.n * static_cast<std::size_t>(c.k_new));
            for (int r = 0; r < c.k_new; ++r) {
                const double* vr = V.col(r);
                const float* zr = Z.col(r);
                const float* vtr = V_tilde.col(r);
                for (std::size_t t = 0; t < c.n; ++t) {
                    const std::size_t idx = static_cast<std::size_t>(r) * c.n + t;
                    v_out[idx] = vr[t];
                    z_out[idx] = static_cast<double>(zr[t]);
                    vt_out[idx] = static_cast<double>(vtr[t]);
                }
            }
            set_force_baseline_for_testing(false);
        };

        std::vector<double> cross_def, v_def, z_def, vt_def;
        std::vector<double> cross_base, v_base, z_base, vt_base;
        std::vector<double> cross_compact, v_compact, z_compact, vt_compact;
        run_once(false, true, cross_def, v_def, z_def, vt_def);
        run_once(true, true, cross_base, v_base, z_base, vt_base);
        run_once(false, false, cross_compact, v_compact, z_compact, vt_compact);

        if (c.k_old > 0) {
            CHECK(rel_l2_diff(cross_def, cross_base) < 1e-12);
        }
        CHECK(rel_l2_diff(v_def, v_base) < 1e-12);
        CHECK(rel_l2_diff(z_def, z_base) < 1e-6);
        CHECK(rel_l2_diff(vt_def, vt_base) < 1e-6);
        CHECK(rel_l2_diff(v_def, v_compact) < 1e-12);
        CHECK(rel_l2_diff(z_def, z_compact) < 1e-6);
        CHECK(rel_l2_diff(vt_def, vt_compact) < 1e-6);
    }
}

void test_float_basis_tile_kernel_parity() {
    using openlbm::detail::AlignedPtr;
    using openlbm::detail::alloc_aligned_doubles;
    using openlbm::detail::dispatch_axpy_float_tile;
    using openlbm::detail::dispatch_axpy_tile;
    using openlbm::detail::dispatch_dot_float_basis_tile_s;
    using openlbm::detail::dispatch_dot_float_tile;
    using openlbm::detail::dispatch_dot_tile;
    using openlbm::detail::dispatch_store_float_unit_tile;
    using openlbm::detail::dispatch_update_float_basis_tile_s;
    using openlbm::detail::FloatSlabBasis;
    using openlbm::detail::kBasisTileSize;
    using openlbm::detail::set_force_baseline_for_testing;

    const std::size_t lengths[] = {1, 7, 17, 513, 1029};
    const int col_counts[] = {1, 2, 3, 5, 7, 11};
    constexpr int kMaxCols = 11;
    constexpr int kMaxS = 4;

    for (const std::size_t n : lengths) {
        const std::size_t nblk = (n + kBasisTileSize - 1) / kBasisTileSize;
        FloatSlabBasis V(n, /*requested_slab_cols=*/4, kMaxCols);
        for (int q = 0; q < kMaxCols; ++q) {
            float* vq = V.ensure_col(q);
            for (std::size_t t = 0; t < n; ++t) {
                vq[t] = static_cast<float>(
                    std::sin(0.019 * static_cast<double>(t + 1) + 0.43 * static_cast<double>(q)));
            }
        }

        // Test dot_float_basis_tile_s and update_float_basis_tile_s across s = 1..4 and
        // non-multiple-of-4 column counts.
        for (int s = 1; s <= kMaxS; ++s) {
            for (const int count : col_counts) {
                AlignedPtr w_init_buf[kMaxS];
                AlignedPtr w_def_buf[kMaxS];
                AlignedPtr w_base_buf[kMaxS];
                double* w_def_ptr[kMaxS]{};
                double* w_base_ptr[kMaxS]{};
                for (int p = 0; p < s; ++p) {
                    w_init_buf[p] = alloc_aligned_doubles(n);
                    w_def_buf[p] = alloc_aligned_doubles(n);
                    w_base_buf[p] = alloc_aligned_doubles(n);
                    w_def_ptr[p] = w_def_buf[p].get();
                    w_base_ptr[p] = w_base_buf[p].get();
                    for (std::size_t t = 0; t < n; ++t) {
                        const double val = std::cos(0.023 * static_cast<double>(t + 1) -
                                                    0.31 * static_cast<double>(p + 1));
                        w_init_buf[p][t] = val;
                        w_def_buf[p][t] = val;
                        w_base_buf[p][t] = val;
                    }
                }

                const std::size_t out_len =
                    static_cast<std::size_t>(s) * static_cast<std::size_t>(count);
                std::vector<double> dot_ref(out_len, 0.0);
                for (int p = 0; p < s; ++p) {
                    for (int q = 0; q < count; ++q) {
                        const float* vq = V.col(q);
                        double acc = 0.0;
                        for (std::size_t t = 0; t < n; ++t) {
                            acc += static_cast<double>(vq[t]) * w_init_buf[p][t];
                        }
                        dot_ref[static_cast<std::size_t>(p) * static_cast<std::size_t>(count) +
                                static_cast<std::size_t>(q)] = acc;
                    }
                }

                auto run_dot = [&](bool force_baseline) {
                    set_force_baseline_for_testing(force_baseline);
                    std::vector<double> total(out_len, 0.0);
                    std::vector<double> tile_out(out_len, 0.0);
                    for (std::size_t blk = 0; blk < nblk; ++blk) {
                        const std::size_t b = blk * kBasisTileSize;
                        const std::size_t len = std::min(kBasisTileSize, n - b);
                        dispatch_dot_float_basis_tile_s(V, count,
                                                        force_baseline ? w_base_ptr : w_def_ptr, s,
                                                        b, len, tile_out.data());
                        for (std::size_t idx = 0; idx < out_len; ++idx) {
                            total[idx] += tile_out[idx];
                        }
                    }
                    set_force_baseline_for_testing(false);
                    return total;
                };

                const std::vector<double> dot_def = run_dot(false);
                const std::vector<double> dot_base = run_dot(true);
                CHECK(rel_l2_diff(dot_def, dot_base) < 1e-12);
                CHECK(rel_l2_diff(dot_def, dot_ref) < 1e-12);
                CHECK(rel_l2_diff(dot_base, dot_ref) < 1e-12);

                std::vector<double> coeffs(out_len, 0.0);
                for (std::size_t idx = 0; idx < out_len; ++idx) {
                    coeffs[idx] =
                        ((idx % 2 == 0) ? 1.0 : -1.0) * (0.15 + 0.07 * static_cast<double>(idx));
                }

                std::vector<double> upd_ref(static_cast<std::size_t>(s) * n, 0.0);
                for (int p = 0; p < s; ++p) {
                    for (std::size_t t = 0; t < n; ++t) {
                        double acc = w_init_buf[p][t];
                        for (int q = 0; q < count; ++q) {
                            acc -= coeffs[static_cast<std::size_t>(p) *
                                              static_cast<std::size_t>(count) +
                                          static_cast<std::size_t>(q)] *
                                   static_cast<double>(V.col(q)[t]);
                        }
                        upd_ref[static_cast<std::size_t>(p) * n + t] = acc;
                    }
                }

                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b = blk * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, n - b);
                    dispatch_update_float_basis_tile_s(V, coeffs.data(), count, w_def_ptr, s, b,
                                                       len);
                }
                set_force_baseline_for_testing(true);
                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b = blk * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, n - b);
                    dispatch_update_float_basis_tile_s(V, coeffs.data(), count, w_base_ptr, s, b,
                                                       len);
                }
                set_force_baseline_for_testing(false);

                std::vector<double> upd_def(static_cast<std::size_t>(s) * n, 0.0);
                std::vector<double> upd_base(static_cast<std::size_t>(s) * n, 0.0);
                for (int p = 0; p < s; ++p) {
                    for (std::size_t t = 0; t < n; ++t) {
                        upd_def[static_cast<std::size_t>(p) * n + t] = w_def_buf[p][t];
                        upd_base[static_cast<std::size_t>(p) * n + t] = w_base_buf[p][t];
                    }
                }
                CHECK(rel_l2_diff(upd_def, upd_base) < 1e-12);
                CHECK(rel_l2_diff(upd_def, upd_ref) < 1e-12);
                CHECK(rel_l2_diff(upd_base, upd_ref) < 1e-12);
            }
        }

        // Test dot_tile, dot_float_tile, axpy_tile, axpy_float_tile
        AlignedPtr a_buf = alloc_aligned_doubles(n);
        AlignedPtr b_buf = alloc_aligned_doubles(n);
        AlignedPtr y_def = alloc_aligned_doubles(n);
        AlignedPtr y_base = alloc_aligned_doubles(n);
        AlignedPtr yf_def = alloc_aligned_doubles(n);
        AlignedPtr yf_base = alloc_aligned_doubles(n);
        for (std::size_t t = 0; t < n; ++t) {
            a_buf[t] = std::sin(0.031 * static_cast<double>(t + 1));
            b_buf[t] = std::cos(0.027 * static_cast<double>(t + 1));
            y_def[t] = b_buf[t];
            y_base[t] = b_buf[t];
            yf_def[t] = b_buf[t];
            yf_base[t] = b_buf[t];
        }
        const float* vf0 = V.col(0);
        constexpr double kAlpha = -0.375;

        double dd_def = 0.0, dd_base = 0.0, df_def = 0.0, df_base = 0.0;
        for (std::size_t blk = 0; blk < nblk; ++blk) {
            const std::size_t off = blk * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, n - off);
            dd_def += dispatch_dot_tile(a_buf.get() + off, b_buf.get() + off, len);
            df_def += dispatch_dot_float_tile(vf0 + off, b_buf.get() + off, len);
            dispatch_axpy_tile(kAlpha, a_buf.get() + off, y_def.get() + off, len);
            dispatch_axpy_float_tile(kAlpha, vf0 + off, yf_def.get() + off, len);
        }
        set_force_baseline_for_testing(true);
        for (std::size_t blk = 0; blk < nblk; ++blk) {
            const std::size_t off = blk * kBasisTileSize;
            const std::size_t len = std::min(kBasisTileSize, n - off);
            dd_base += dispatch_dot_tile(a_buf.get() + off, b_buf.get() + off, len);
            df_base += dispatch_dot_float_tile(vf0 + off, b_buf.get() + off, len);
            dispatch_axpy_tile(kAlpha, a_buf.get() + off, y_base.get() + off, len);
            dispatch_axpy_float_tile(kAlpha, vf0 + off, yf_base.get() + off, len);
        }
        set_force_baseline_for_testing(false);

        CHECK(std::abs(dd_def - dd_base) / std::max(std::abs(dd_base), 1e-30) < 1e-12);
        CHECK(std::abs(df_def - df_base) / std::max(std::abs(df_base), 1e-30) < 1e-12);
        std::vector<double> y_def_v(y_def.get(), y_def.get() + n);
        std::vector<double> y_base_v(y_base.get(), y_base.get() + n);
        std::vector<double> yf_def_v(yf_def.get(), yf_def.get() + n);
        std::vector<double> yf_base_v(yf_base.get(), yf_base.get() + n);
        CHECK(rel_l2_diff(y_def_v, y_base_v) < 1e-12);
        CHECK(rel_l2_diff(yf_def_v, yf_base_v) < 1e-12);

        // Test store_float_unit_tile across both use_inv=true and use_inv=false, including
        // subnormal flushing, non-finite inputs, and an unaligned input buffer offset.
        FloatSlabBasis out_def_basis(n, 2, 2);
        FloatSlabBasis out_base_basis(n, 2, 2);
        const double norms[2] = {3.25, 1e-305};
        const bool use_invs[2] = {true, false};
        for (int mode = 0; mode < 2; ++mode) {
            const double norm = norms[mode];
            const bool use_inv = use_invs[mode];
            const double inv = use_inv ? (1.0 / norm) : 0.0;
            std::vector<double> w_mode(n + 1, 0.0);
            double* w_mode_unaligned = w_mode.data() + 1;
            const double scale = use_inv ? 1.0 : norm;
            for (std::size_t t = 0; t < n; ++t) {
                w_mode_unaligned[t] =
                    (use_inv ? 1.0 : 0.5) * scale * std::sin(0.041 * static_cast<double>(t + 1));
            }
            if (n >= 4) {
                w_mode_unaligned[0] = 1e-45 * scale; // flushes to 0.0f (subnormal in float32)
                w_mode_unaligned[1] = std::numeric_limits<double>::quiet_NaN();
                w_mode_unaligned[2] = std::numeric_limits<double>::infinity();
                w_mode_unaligned[3] = -std::numeric_limits<double>::infinity();
            }
            float* dst_def = out_def_basis.ensure_col(mode);
            float* dst_base = out_base_basis.ensure_col(mode);

            for (std::size_t blk = 0; blk < nblk; ++blk) {
                const std::size_t off = blk * kBasisTileSize;
                const std::size_t len = std::min(kBasisTileSize, n - off);
                dispatch_store_float_unit_tile(w_mode_unaligned + off, norm, inv, use_inv,
                                               dst_def + off, len);
            }
            set_force_baseline_for_testing(true);
            for (std::size_t blk = 0; blk < nblk; ++blk) {
                const std::size_t off = blk * kBasisTileSize;
                const std::size_t len = std::min(kBasisTileSize, n - off);
                dispatch_store_float_unit_tile(w_mode_unaligned + off, norm, inv, use_inv,
                                               dst_base + off, len);
            }
            set_force_baseline_for_testing(false);

            std::vector<double> d_def(n, 0.0), d_base(n, 0.0);
            for (std::size_t t = 0; t < n; ++t) {
                CHECK(std::isfinite(dst_def[t]));
                CHECK(std::isfinite(dst_base[t]));
                d_def[t] = static_cast<double>(dst_def[t]);
                d_base[t] = static_cast<double>(dst_base[t]);
            }
            if (n >= 4) {
                CHECK(dst_def[0] == 0.0f && dst_base[0] == 0.0f);
                CHECK(dst_def[1] == 0.0f && dst_base[1] == 0.0f);
                CHECK(dst_def[2] == 0.0f && dst_base[2] == 0.0f);
                CHECK(dst_def[3] == 0.0f && dst_base[3] == 0.0f);
            }
            CHECK(rel_l2_diff(d_def, d_base) < 1e-12);
        }
    }
}

void test_norm2_magnitudes() {
    using openlbm::detail::dispatch_norm2;
    using openlbm::detail::set_force_baseline_for_testing;

    for (bool force_baseline : {true, false}) {
        set_force_baseline_for_testing(force_baseline);
        CHECK(dispatch_norm2(nullptr, 0) == 0.0);
        for (int n : {2, 15, 16, 17, 31, 32, 33, 47, 64, 65}) {
            std::vector<double> storage(n + 2, -0.0);
            double* a = storage.data() + 1;
            CHECK(dispatch_norm2(a, n) == 0.0);
            CHECK(!std::signbit(dispatch_norm2(a, n)));
            // The same 3-4-5 triangle exercises normal, overflow and underflow
            // paths with the largest magnitude in every possible lane or tail.
            for (int i = 0; i < n; ++i) {
                const int j = (i + 1) % n;
                for (const double scale : {1., std::ldexp(1., 700), std::ldexp(1., -700)}) {
                    a[i] = -4 * scale;
                    a[j] = 3 * scale;
                    CHECK(dispatch_norm2(a, n) == 5 * scale);
                }
                a[i] = -std::numeric_limits<double>::infinity();
                CHECK(dispatch_norm2(a, n) == std::numeric_limits<double>::infinity());
                a[j] = std::numeric_limits<double>::quiet_NaN();
                CHECK(std::isnan(dispatch_norm2(a, n)));
                a[i] = a[j] = 0.0;
            }
        }
    }
    set_force_baseline_for_testing(false);
}

void test_double_basis_tile_kernel_parity() {
    using openlbm::detail::alloc_aligned_doubles;
    using openlbm::detail::dispatch_dot_basis_tile_s;
    using openlbm::detail::dispatch_update_basis_tile_s;
    using openlbm::detail::kBasisTileSize;
    using openlbm::detail::set_force_baseline_for_testing;
    using openlbm::detail::SlabBasis;

    const std::size_t lengths[] = {1, 7, 17, 64, 65, 150, 512, 513, 1029};
    const int col_counts[] = {1, 2, 3, 4, 5, 7, 11, 12, 16, 23};
    constexpr int kMaxCols = 24;
    constexpr int kMaxS = 4;

    for (const std::size_t n : lengths) {
        SlabBasis V(n, /*requested_slab_cols=*/4, kMaxCols);
        for (int q = 0; q < kMaxCols; ++q) {
            double* col = V.ensure_col(q);
            for (std::size_t t = 0; t < n; ++t) {
                col[t] =
                    std::sin(0.11 * static_cast<double>(t + 1) + 0.47 * static_cast<double>(q + 1));
            }
        }

        std::vector<std::vector<double>> W_init(kMaxS, std::vector<double>(n, 0.0));
        for (int p = 0; p < kMaxS; ++p) {
            for (std::size_t t = 0; t < n; ++t) {
                W_init[static_cast<std::size_t>(p)][t] =
                    std::cos(0.19 * static_cast<double>(t + 1) - 0.61 * static_cast<double>(p + 1));
            }
        }

        using AlignedBuf = decltype(alloc_aligned_doubles(0));
        AlignedBuf w_def_buf[kMaxS];
        AlignedBuf w_base_buf[kMaxS];
        double* w_def_ptr[kMaxS]{};
        double* w_base_ptr[kMaxS]{};
        for (int p = 0; p < kMaxS; ++p) {
            w_def_buf[p] = alloc_aligned_doubles(n);
            w_base_buf[p] = alloc_aligned_doubles(n);
            w_def_ptr[p] = w_def_buf[p].get();
            w_base_ptr[p] = w_base_buf[p].get();
        }

        const std::size_t nblk = (n + kBasisTileSize - 1) / kBasisTileSize;

        for (const int count : col_counts) {
            for (int s = 1; s <= kMaxS; ++s) {
                const std::size_t ncols = static_cast<std::size_t>(count);
                const std::size_t total_c = static_cast<std::size_t>(s) * ncols;

                // 1. dot_basis_tile_s parity (AVX2 vs baseline vs scalar reference)
                std::vector<double> C_ref(total_c, 0.0);
                for (int p = 0; p < s; ++p) {
                    const auto& wp = W_init[static_cast<std::size_t>(p)];
                    for (int q = 0; q < count; ++q) {
                        const double* vq = V.col(q);
                        double acc = 0.0;
                        for (std::size_t t = 0; t < n; ++t) {
                            acc += vq[t] * wp[t];
                        }
                        C_ref[static_cast<std::size_t>(p) * ncols + static_cast<std::size_t>(q)] =
                            acc;
                    }
                    std::copy(wp.begin(), wp.end(), w_def_ptr[p]);
                    std::copy(wp.begin(), wp.end(), w_base_ptr[p]);
                }

                std::vector<double> C_def(total_c, 0.0);
                std::vector<double> C_base(total_c, 0.0);
                std::vector<double> tile_c(total_c, 0.0);

                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b0 = blk * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, n - b0);
                    dispatch_dot_basis_tile_s(V, count, w_def_ptr, s, b0, len, tile_c.data());
                    for (std::size_t idx = 0; idx < total_c; ++idx) {
                        C_def[idx] += tile_c[idx];
                    }
                }

                set_force_baseline_for_testing(true);
                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b0 = blk * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, n - b0);
                    dispatch_dot_basis_tile_s(V, count, w_base_ptr, s, b0, len, tile_c.data());
                    for (std::size_t idx = 0; idx < total_c; ++idx) {
                        C_base[idx] += tile_c[idx];
                    }
                }
                set_force_baseline_for_testing(false);

                CHECK(rel_l2_diff(C_def, C_ref) < 1e-13);
                CHECK(rel_l2_diff(C_base, C_ref) < 1e-13);
                CHECK(rel_l2_diff(C_def, C_base) < 1e-13);

                // 2. update_basis_tile_s parity (AVX2 vs baseline vs scalar reference)
                std::vector<std::vector<double>> W_ref(static_cast<std::size_t>(s));
                for (int p = 0; p < s; ++p) {
                    W_ref[static_cast<std::size_t>(p)] = W_init[static_cast<std::size_t>(p)];
                    for (int q = 0; q < count; ++q) {
                        const double* vq = V.col(q);
                        const double cpq = C_ref[static_cast<std::size_t>(p) * ncols +
                                                 static_cast<std::size_t>(q)];
                        for (std::size_t t = 0; t < n; ++t) {
                            W_ref[static_cast<std::size_t>(p)][t] -= cpq * vq[t];
                        }
                    }
                }

                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b0 = blk * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, n - b0);
                    dispatch_update_basis_tile_s(V, C_ref.data(), count, w_def_ptr, s, b0, len);
                }

                set_force_baseline_for_testing(true);
                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b0 = blk * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, n - b0);
                    dispatch_update_basis_tile_s(V, C_ref.data(), count, w_base_ptr, s, b0, len);
                }
                set_force_baseline_for_testing(false);

                for (int p = 0; p < s; ++p) {
                    const std::vector<double> out_def(w_def_ptr[p], w_def_ptr[p] + n);
                    const std::vector<double> out_base(w_base_ptr[p], w_base_ptr[p] + n);
                    CHECK(rel_l2_diff(out_def, W_ref[static_cast<std::size_t>(p)]) < 1e-13);
                    CHECK(rel_l2_diff(out_base, W_ref[static_cast<std::size_t>(p)]) < 1e-13);
                    CHECK(rel_l2_diff(out_def, out_base) < 1e-13);
#if defined(__clang__) && !defined(_MSC_VER)
                    if (openlbm::detail::use_avx2_fma()) {
                        // Clang's scalar remainder in a four-column update rounds
                        // each product. A norm check can miss changes in these lanes.
                        for (std::size_t t = n - n % 4; t < n; ++t) {
                            double expected = W_init[static_cast<std::size_t>(p)][t];
                            for (int q = 0; q < count; ++q) {
                                const double c = C_ref[static_cast<std::size_t>(p) * ncols +
                                                       static_cast<std::size_t>(q)];
                                if (q < count - count % 4) {
                                    volatile double term = c * V.col(q)[t];
                                    expected -= term;
                                } else {
                                    expected = std::fma(-c, V.col(q)[t], expected);
                                }
                            }
                            CHECK(out_def[t] == expected);
                        }
                    }
#endif
                }
            }
        }
    }
}

void test_resting_btd_pairs() {
    using namespace openlbm;
    using detail::set_force_baseline_for_testing;
    // Odd and even parity chains, including a lone degree, different LU
    // row tails, and the real-only m=0 projection on recovery.
    struct Case {
        int t, k;
    };
    for (const auto [t, k] :
         {Case{1, 1}, Case{2, 2}, Case{3, 5}, Case{8, 7}, Case{15, 12}, Case{21, 20}}) {
        Config cfg = Config::make_default(t, k);
        cfg.num_threads = 2;
        const auto g = Grid::create(t, cfg.nlat, cfg.nlon, k, cfg.sigma.data(), cfg.radius,
                                    cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
        SpectralTransform spec(g);
        BasicState bs;
        bs.allocate(g);
        bs.is_rest = true;
        bs.ps0 = g.p_ref;
        bs.T0 = default_temperature_profile(g.sigma);
        LinearOperator op(g, spec, cfg);
        op.set_basic_state(bs);
        const auto n = static_cast<std::size_t>(g.state_size);
        std::vector<double> rhs(n), ref(n), result(n);
        for (std::size_t i = 0; i < n; ++i)
            rhs[i] = 1e-10 * std::sin(0.047 * static_cast<double>(i + 3));
        set_force_baseline_for_testing(true);
        op.apply_preconditioner(rhs.data(), ref.data());
        set_force_baseline_for_testing(false);
        op.apply_preconditioner(rhs.data(), result.data());
        CHECK(std::memcmp(ref.data(), result.data(), n * sizeof(double)) == 0);
        auto in_place = rhs;
        op.apply_preconditioner(in_place.data(), in_place.data());
        CHECK(std::memcmp(ref.data(), in_place.data(), n * sizeof(double)) == 0);
    }
}

void test_cached_zonal_dispatch() {
    using namespace openlbm;
    using detail::set_force_baseline_for_testing;
    // The first Schur block has 315 rows. Exercise multiple full panels, the
    // partial last panel and different choices of packing for smaller orders.
    Config cfg = Config::make_default(21, 14);
    cfg.num_threads = 2;
    cfg.pi_damping = 1e-6;
    cfg.precond_max_bytes = std::size_t{64} << 20;
    const Grid g = Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                                cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
    SpectralTransform spec(g);
    BasicState bs;
    bs.allocate(g);
    bs.is_rest = false;
    bs.ps0 = g.p_ref;
    bs.T0 = default_temperature_profile(g.sigma);
    for (int j = 0; j < g.nlat; ++j) {
        for (int i = 0; i < g.nlon; ++i) {
            const auto xy = static_cast<std::size_t>(j * g.nlon + i);
            bs.ps[xy] = g.p_ref;
            for (int k = 0; k < g.nlev; ++k) {
                const auto idx = static_cast<std::size_t>(k * g.nlat * g.nlon) + xy;
                bs.u[idx] = (10. + k) * g.coslat[j];
                bs.abs_vor[idx] = g.coriolis[j];
                bs.T[idx] = bs.T0[k];
            }
        }
    }
    const auto n = static_cast<std::size_t>(g.state_size);
    std::vector<double> rhs(n), first(n), other(n), again(n);
    for (std::size_t i = 0; i < n; ++i)
        rhs[i] = 1e-10 * std::sin(0.047 * static_cast<double>(i + 1));
    for (bool force : {true, false}) {
        set_force_baseline_for_testing(force);
        LinearOperator op(g, spec, cfg);
        op.set_basic_state(bs);
        op.apply_preconditioner(rhs.data(), first.data());
        set_force_baseline_for_testing(!force);
        op.apply_preconditioner(rhs.data(), other.data());
        set_force_baseline_for_testing(force);
        op.apply_preconditioner(rhs.data(), again.data());
        auto in_place = rhs;
        op.apply_preconditioner(in_place.data(), in_place.data());
        CHECK(std::memcmp(first.data(), in_place.data(), n * sizeof(double)) == 0);
        CHECK(std::memcmp(first.data(), again.data(), n * sizeof(double)) == 0);
        // Both kernels apply the very same cached FP32 factors.
        CHECK(rel_l2_diff(first, other) < 64 * std::numeric_limits<float>::epsilon());
    }
    set_force_baseline_for_testing(false);
}

void test_imex_schur_kernel_parity() {
    using namespace openlbm;
    using openlbm::detail::set_force_baseline_for_testing;

    struct ImexCase {
        int truncation;
        int nlev;
        VerticalScheme scheme;
    };
    // Cover single partial tile (T10: 2n+1 <= 21 < 64) and multi-tile batching
    // (T42: 2n+1 = 85 > 64, 63 active columns in the first tile and a partial tail)
    // across both SimmonsBurridge and ArakawaSuarez vertical schemes.
    const ImexCase cases[] = {
        {10, 5, VerticalScheme::SimmonsBurridge},
        {10, 5, VerticalScheme::ArakawaSuarez},
        {42, 10, VerticalScheme::SimmonsBurridge},
        {42, 10, VerticalScheme::ArakawaSuarez},
    };

    for (const ImexCase& c : cases) {
        Config cfg = Config::make_default(c.truncation, c.nlev);
        cfg.pi_damping = 1.0 / (1.5 * 86400.0);
        for (int k = 0; k < c.nlev; ++k) {
            cfg.rayleigh_vor[static_cast<std::size_t>(k)] = 1.0 / ((4.0 + 0.7 * k) * 86400.0);
            cfg.rayleigh_div[static_cast<std::size_t>(k)] = 1.0 / ((5.0 + 0.9 * k) * 86400.0);
            cfg.newtonian_T[static_cast<std::size_t>(k)] = 1.0 / ((2.5 + 0.6 * k) * 86400.0);
        }

        Grid grid =
            Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(), cfg.radius,
                         cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref, nullptr, c.scheme);
        SpectralTransform spec(grid);
        BasicState bs;
        bs.allocate(grid);
        bs.is_rest = true;
        bs.T0 = default_temperature_profile(grid.sigma);
        bs.ps0 = grid.p_ref;

        LinearOperator op(grid, spec, cfg);
        op.set_basic_state(bs);

        const std::size_t N = static_cast<std::size_t>(grid.state_size);
        const std::size_t K = static_cast<std::size_t>(grid.nlev);
        const std::size_t nm = static_cast<std::size_t>(grid.nmodes);

        std::vector<double> rhs(N, 0.0);
        for (std::size_t k = 0; k < K; ++k) {
            for (std::size_t m = 0; m < nm; ++m) {
                const std::size_t iv = k * nm + m;
                const std::size_t id = (K + k) * nm + m;
                const std::size_t it = (2 * K + k) * nm + m;
                rhs[iv] = 1e-6 * std::sin(0.013 * static_cast<double>(iv + 1));
                rhs[id] = 1e-6 * std::sin(0.017 * static_cast<double>(id + 1));
                rhs[it] = 1.0 * std::sin(0.019 * static_cast<double>(it + 1));
            }
        }
        for (std::size_t m = 0; m < nm; ++m) {
            const std::size_t ip = 3 * K * nm + m;
            rhs[ip] = 1e-3 * std::sin(0.023 * static_cast<double>(ip + 1));
        }

        // Exercise Coriolis coupling across the 64-coefficient tile boundary
        // and the short final orders. Compare fields separately so temperature
        // cannot mask a wrong sign or lane swap in vorticity or divergence.
        std::vector<double> tendency(N), reference(N);
        op.apply(rhs.data(), tendency.data());
        set_force_baseline_for_testing(true);
        op.apply(rhs.data(), reference.data());
        set_force_baseline_for_testing(false);
        for (std::size_t field = 0; field < 4; ++field) {
            const auto begin = field * K * nm;
            const auto end = field == 3 ? N : begin + K * nm;
            double diff = 0.0, norm = 0.0;
            for (std::size_t i = begin; i < end; ++i) {
                const double delta = tendency[i] - reference[i];
                diff += delta * delta;
                norm += reference[i] * reference[i];
            }
            CHECK(std::sqrt(diff) < 1e-12 * std::sqrt(norm));
        }

        // Standard positive alpha (Schur path) plus near-pole negative alphas that trigger
        // the pivoted (2K+1)x(2K+1) fallback for both newtonian_T and pi_damping poles.
        const double alpha_T_pole = -1.0 / (cfg.newtonian_T[1] + op.hdiff_rate()[2]);
        const double alpha_pi_pole = -1.0 / cfg.pi_damping;
        const double alphas[] = {
            900.0,
            alpha_T_pole * (1.0 + 1e-8),
            alpha_pi_pole,
        };

        for (const double alpha : alphas) {
            // The decoupled n == 0 pi mode has an exact zero pivot at alpha_pi_pole;
            // zero it there so the system is consistent across all tested modes.
            std::vector<double> rhs_case = rhs;
            if (alpha == alpha_pi_pole) {
                rhs_case[3 * K * nm] = 0.0;
            }

            std::vector<double> x_def(N, 0.0);
            std::vector<double> x_def_inplace = rhs_case;
            op.solve_imex_step(alpha, rhs_case.data(), x_def.data());
            op.solve_imex_step(alpha, x_def_inplace.data(), x_def_inplace.data());

            set_force_baseline_for_testing(true);
            std::vector<double> x_base(N, 0.0);
            std::vector<double> x_base_inplace = rhs_case;
            op.solve_imex_step(alpha, rhs_case.data(), x_base.data());
            op.solve_imex_step(alpha, x_base_inplace.data(), x_base_inplace.data());
            set_force_baseline_for_testing(false);

            // Verify tight AVX2 vs baseline parity and in-place aliasing parity.
            CHECK(rel_l2_diff(x_def, x_base) < 1e-12);
            CHECK(rel_l2_diff(x_def_inplace, x_def) < 1e-14);
            CHECK(rel_l2_diff(x_base_inplace, x_base) < 1e-14);
            CHECK(rel_l2_diff(x_def_inplace, x_base_inplace) < 1e-12);

            // Verify linear residual ||(I - alpha * L0) x - rhs|| / ||rhs||.
            std::vector<double> L0x(N, 0.0);
            op.apply_linear_gw(x_def.data(), L0x.data());
            std::vector<double> lhs(N, 0.0);
            for (std::size_t i = 0; i < N; ++i) {
                lhs[i] = x_def[i] - alpha * L0x[i];
            }
            const double res_tol = (alpha > 0.0) ? 1e-13 : 1e-11;
            CHECK(rel_l2_diff(lhs, rhs_case) < res_tol);
        }
    }
}
#endif

void test_legendre_analysis_level_slices() {
    using namespace openlbm;

    const int nlevs[] = {1, 2, 3, 4, 5, 20};
    for (const int nlev : nlevs) {
        Config cfg = Config::make_default(15, nlev);
        Grid g = Grid::create(cfg.truncation, cfg.nlat, cfg.nlon, cfg.nlev, cfg.sigma.data(),
                              cfg.radius, cfg.omega, cfg.gravity, cfg.r_gas, cfg.cp, cfg.p_ref);
        SpectralTransform spec(g);

        const std::size_t nmodes = static_cast<std::size_t>(g.nmodes);
        const std::size_t ngrid =
            static_cast<std::size_t>(g.nlat) * static_cast<std::size_t>(g.nlon);
        const std::size_t nl = static_cast<std::size_t>(nlev);

        std::vector<double> A_grid(nl * ngrid, 0.0);
        std::vector<double> B_grid(nl * ngrid, 0.0);
        std::vector<double> F0_grid(nl * ngrid, 0.0);
        std::vector<double> F1_grid(nl * ngrid, 0.0);
        for (int k = 0; k < nlev; ++k) {
            const double scale = (k % 2 == 0 ? 1.0 : -1.0) * (0.5 + 0.37 * static_cast<double>(k));
            for (int j = 0; j < g.nlat; ++j) {
                const double phi = g.lat_rad[static_cast<std::size_t>(j)];
                for (int i = 0; i < g.nlon; ++i) {
                    const double lon = g.lon_rad[static_cast<std::size_t>(i)];
                    const std::size_t idx =
                        static_cast<std::size_t>(k) * ngrid +
                        static_cast<std::size_t>(j) * static_cast<std::size_t>(g.nlon) +
                        static_cast<std::size_t>(i);
                    A_grid[idx] = scale * std::cos(phi) * std::sin(2.0 * lon + 0.3 * k);
                    B_grid[idx] = scale * std::sin(2.0 * phi) * std::cos(3.0 * lon - 0.2 * k);
                    F0_grid[idx] =
                        scale * (std::cos(phi) * std::cos(lon + 0.1 * k) + 0.4 * std::sin(phi));
                    F1_grid[idx] =
                        -scale * (std::sin(2.0 * phi) * std::sin(4.0 * lon) - 0.25 * std::cos(phi));
                }
            }
        }

        auto run_slice = [&](std::vector<double>& curl_both, std::vector<double>& div_both,
                             std::vector<double>& s0_out, std::vector<double>& s1_out) {
            curl_both.assign(nl * nmodes, 0.0);
            div_both.assign(nl * nmodes, 0.0);
            std::vector<double> curl_only(nl * nmodes, -777.0);
            std::vector<double> div_only(nl * nmodes, -888.0);

            spec.curl_div_batch(A_grid.data(), B_grid.data(), curl_both.data(), div_both.data(),
                                nlev);
            spec.curl_div_batch(A_grid.data(), B_grid.data(), curl_only.data(), nullptr, nlev);
            spec.curl_div_batch(A_grid.data(), B_grid.data(), nullptr, div_only.data(), nlev);

            // Optional-output bitwise equality: dual output must match single outputs bit-for-bit.
            CHECK(std::memcmp(curl_both.data(), curl_only.data(),
                              curl_both.size() * sizeof(double)) == 0);
            CHECK(std::memcmp(div_both.data(), div_only.data(), div_both.size() * sizeof(double)) ==
                  0);

            s0_out.assign(nl * nmodes, 0.0);
            s1_out.assign(nl * nmodes, 0.0);
            const double* grid_ptrs[2] = {F0_grid.data(), F1_grid.data()};
            double* spec_ptrs[2] = {s0_out.data(), s1_out.data()};
            spec.g2s_batch_multi(grid_ptrs, spec_ptrs, 2, nlev);

            // Verify g2s_batch_multi matches per-level g2s_2d tightly.
            std::vector<double> s0_2d(nl * nmodes, 0.0);
            std::vector<double> s1_2d(nl * nmodes, 0.0);
            for (int k = 0; k < nlev; ++k) {
                spec.g2s_2d(F0_grid.data() + static_cast<std::size_t>(k) * ngrid,
                            s0_2d.data() + static_cast<std::size_t>(k) * nmodes);
                spec.g2s_2d(F1_grid.data() + static_cast<std::size_t>(k) * ngrid,
                            s1_2d.data() + static_cast<std::size_t>(k) * nmodes);
            }
            CHECK(rel_l2_diff(s0_out, s0_2d) < 1e-13);
            CHECK(rel_l2_diff(s1_out, s1_2d) < 1e-13);
        };

        std::vector<double> curl_def, div_def, s0_def, s1_def;
        run_slice(curl_def, div_def, s0_def, s1_def);

#ifdef OPENLBM_STATIC
        openlbm::detail::set_force_baseline_for_testing(true);
        std::vector<double> curl_base, div_base, s0_base, s1_base;
        run_slice(curl_base, div_base, s0_base, s1_base);
        openlbm::detail::set_force_baseline_for_testing(false);

        CHECK(rel_l2_diff(curl_def, curl_base) < 1e-13);
        CHECK(rel_l2_diff(div_def, div_base) < 1e-13);
        CHECK(rel_l2_diff(s0_def, s0_base) < 1e-13);
        CHECK(rel_l2_diff(s1_def, s1_base) < 1e-13);

        openlbm::detail::set_avx2_fma_analysis_packed_for_testing(true);
        std::vector<double> curl_packed, div_packed, s0_packed, s1_packed;
        run_slice(curl_packed, div_packed, s0_packed, s1_packed);
        openlbm::detail::set_avx2_fma_analysis_packed_for_testing(false);

        CHECK(rel_l2_diff(curl_packed, curl_base) < 1e-13);
        CHECK(rel_l2_diff(div_packed, div_base) < 1e-13);
        CHECK(rel_l2_diff(s0_packed, s0_base) < 1e-13);
        CHECK(rel_l2_diff(s1_packed, s1_base) < 1e-13);
        CHECK(rel_l2_diff(curl_packed, curl_def) < 1e-13);
        CHECK(rel_l2_diff(div_packed, div_def) < 1e-13);
        CHECK(rel_l2_diff(s0_packed, s0_def) < 1e-13);
        CHECK(rel_l2_diff(s1_packed, s1_def) < 1e-13);

        openlbm::detail::set_avx2_fma_analysis_legacy_for_testing(true);
        std::vector<double> curl_legacy, div_legacy, s0_legacy, s1_legacy;
        run_slice(curl_legacy, div_legacy, s0_legacy, s1_legacy);
        openlbm::detail::set_avx2_fma_analysis_legacy_for_testing(false);

        CHECK(rel_l2_diff(curl_legacy, curl_base) < 1e-13);
        CHECK(rel_l2_diff(div_legacy, div_base) < 1e-13);
        CHECK(rel_l2_diff(s0_legacy, s0_base) < 1e-13);
        CHECK(rel_l2_diff(s1_legacy, s1_base) < 1e-13);
        CHECK(rel_l2_diff(curl_legacy, curl_def) < 1e-13);
        CHECK(rel_l2_diff(div_legacy, div_def) < 1e-13);
        CHECK(rel_l2_diff(s0_legacy, s0_def) < 1e-13);
        CHECK(rel_l2_diff(s1_legacy, s1_def) < 1e-13);
#endif
    }
}

} // namespace

int main() {
#if defined(OPENLBM_STATIC) && defined(OPENLBM_ENABLE_AVX2_DISPATCH)
    if (openlbm::detail::use_avx2_fma()) CHECK(test_schur_updates_avx2());
#endif
    test_legendre_analysis_level_slices();

    const bool env_requests_panels = env_requests_avx2_fma_analysis_panels();
    const bool env_requests_packed = env_requests_avx2_fma_analysis_packed();
    const int initial_panels_c_api = openlbm_avx2_analysis_panels_enabled();
    const int initial_packed_c_api = openlbm_avx2_analysis_packed_enabled();
    if (!env_requests_panels) {
        CHECK(initial_panels_c_api == 0);
    } else {
        CHECK(initial_panels_c_api == 0 || initial_panels_c_api == 1);
    }
    if (!env_requests_packed) {
        CHECK(initial_packed_c_api == 0);
    } else {
        CHECK(initial_packed_c_api == 0 || initial_packed_c_api == 1);
    }
    CHECK(!(initial_panels_c_api != 0 && initial_packed_c_api != 0));

    DispatchRunResult default_res = run_workload();
    CHECK(default_res.gmres_info.pinned_converged == 1);
    CHECK(default_res.gmres_info.pinned_rel_residual <= 1e-10);
    CHECK(default_res.gmres_lowmem_info.pinned_converged == 1);
    CHECK(default_res.gmres_lowmem_info.pinned_rel_residual <= 1e-10);
    CHECK(default_res.gcrodr_info.pinned_converged == 1);
    CHECK(default_res.gcrodr_info.pinned_rel_residual <= 1e-10);
    CHECK(default_res.bicgstab_info.pinned_converged == 1);
    CHECK(default_res.bicgstab_info.pinned_rel_residual <= 1e-10);
    CHECK(rel_l2_diff(default_res.gmres_x, default_res.gmres_lowmem_x) < 1e-8);
    CHECK(rel_l2_diff(default_res.gmres_x, default_res.gcrodr_x) < 1e-8);
    CHECK(rel_l2_diff(default_res.gmres_x, default_res.bicgstab_x) < 1e-8);

    const GcroDrRecycleResult default_recycle = run_gcrodr_recycling_workload();
    CHECK(default_recycle.probe_info.pinned_converged == 0);
    CHECK(default_recycle.probe_info.pinned_rel_residual > 1e-8);
    CHECK(default_recycle.probe_info.iterations == 370);
    CHECK((default_recycle.probe_info.matvecs - default_recycle.probe_info.iterations) >= 3);
    CHECK(default_recycle.full_info.pinned_converged == 1);
    CHECK(default_recycle.full_info.pinned_rel_residual <= 1e-10);
    CHECK((default_recycle.full_info.matvecs - default_recycle.full_info.iterations) >= 3);
    CHECK(default_recycle.gmres_info.pinned_converged == 1);
    CHECK(rel_l2_diff(default_recycle.gcrodr_x, default_recycle.gmres_x) < 1e-8);

#ifdef OPENLBM_STATIC
    // Verify CPUID/XCR0 capability gating for both GCC/Clang (-mavx2 -mfma)
    // and MSVC (/arch:AVX2, which also allows F16C, MOVBE, POPCNT, BMI1, BMI2, LZCNT).
    {
        using openlbm::detail::cpuid_features_support_avx2_dispatch;
        using openlbm::detail::CpuIdFeatures;

        constexpr std::uint32_t kSse3 = 1u << 0;
        constexpr std::uint32_t kSsse3 = 1u << 9;
        constexpr std::uint32_t kFma = 1u << 12;
        constexpr std::uint32_t kSse41 = 1u << 19;
        constexpr std::uint32_t kSse42 = 1u << 20;
        constexpr std::uint32_t kMovbe = 1u << 22;
        constexpr std::uint32_t kPopcnt = 1u << 23;
        constexpr std::uint32_t kOsxsave = 1u << 27;
        constexpr std::uint32_t kAvx = 1u << 28;
        constexpr std::uint32_t kF16c = 1u << 29;
        constexpr std::uint32_t kBmi1 = 1u << 3;
        constexpr std::uint32_t kAvx2 = 1u << 5;
        constexpr std::uint32_t kBmi2 = 1u << 8;
        constexpr std::uint32_t kLzcnt = 1u << 5;

        const CpuIdFeatures full_msvc{
            7u,
            kSse3 | kSsse3 | kFma | kSse41 | kSse42 | kMovbe | kPopcnt | kOsxsave | kAvx | kF16c,
            0x6ULL,
            kBmi1 | kAvx2 | kBmi2,
            0x80000001u,
            kLzcnt,
        };
        CHECK(cpuid_features_support_avx2_dispatch(full_msvc, false));
        CHECK(cpuid_features_support_avx2_dispatch(full_msvc, true));

        // Missing any core AVX2+FMA / OSXSAVE / XCR0 bit must fail in both modes.
        {
            auto f = full_msvc;
            f.max_basic_leaf = 6u;
            CHECK(!cpuid_features_support_avx2_dispatch(f, false));
            CHECK(!cpuid_features_support_avx2_dispatch(f, true));
        }
        for (const std::uint32_t bit :
             {kSse3, kSsse3, kFma, kSse41, kSse42, kPopcnt, kOsxsave, kAvx}) {
            auto f = full_msvc;
            f.leaf1_ecx &= ~bit;
            CHECK(!cpuid_features_support_avx2_dispatch(f, false));
            CHECK(!cpuid_features_support_avx2_dispatch(f, true));
        }
        for (const std::uint64_t bad_xcr0 : {0x0ULL, 0x2ULL, 0x4ULL}) {
            auto f = full_msvc;
            f.xcr0 = bad_xcr0;
            CHECK(!cpuid_features_support_avx2_dispatch(f, false));
            CHECK(!cpuid_features_support_avx2_dispatch(f, true));
        }
        {
            auto f = full_msvc;
            f.leaf7_ebx &= ~kAvx2;
            CHECK(!cpuid_features_support_avx2_dispatch(f, false));
            CHECK(!cpuid_features_support_avx2_dispatch(f, true));
        }

        // Missing any MSVC /arch:AVX2 extra extension must fail when MSVC mode is required,
        // while still passing when only GCC/Clang -mavx2 -mfma bits are required.
        for (const std::uint32_t bit : {kMovbe, kF16c}) {
            auto f = full_msvc;
            f.leaf1_ecx &= ~bit;
            CHECK(cpuid_features_support_avx2_dispatch(f, false));
            CHECK(!cpuid_features_support_avx2_dispatch(f, true));
        }
        for (const std::uint32_t bit : {kBmi1, kBmi2}) {
            auto f = full_msvc;
            f.leaf7_ebx &= ~bit;
            CHECK(cpuid_features_support_avx2_dispatch(f, false));
            CHECK(!cpuid_features_support_avx2_dispatch(f, true));
        }
        {
            auto f = full_msvc;
            f.max_ext_leaf = 0x80000000u;
            CHECK(cpuid_features_support_avx2_dispatch(f, false));
            CHECK(!cpuid_features_support_avx2_dispatch(f, true));
        }
        {
            auto f = full_msvc;
            f.ext1_ecx &= ~kLzcnt;
            CHECK(cpuid_features_support_avx2_dispatch(f, false));
            CHECK(!cpuid_features_support_avx2_dispatch(f, true));
        }
    }

    // Exercise both runtime-dispatched AVX2+FMA (when supported) and forced SSE2 baseline
    // in the same process and verify numerical parity across every hot kernel.
    const bool expected_initial_panels = env_requests_panels && openlbm::detail::use_avx2_fma();
    const bool expected_initial_packed =
        env_requests_packed && openlbm::detail::use_avx2_fma() && !expected_initial_panels;
    CHECK(openlbm::detail::use_avx2_fma_analysis_panels() == expected_initial_panels);
    CHECK(openlbm_avx2_analysis_panels_enabled() == (expected_initial_panels ? 1 : 0));
    CHECK(openlbm::detail::use_avx2_fma_analysis_packed() == expected_initial_packed);
    CHECK(openlbm_avx2_analysis_packed_enabled() == (expected_initial_packed ? 1 : 0));
    openlbm::detail::set_force_baseline_for_testing(true);
    CHECK(!openlbm::detail::use_avx2_fma());
    CHECK(!openlbm::detail::use_avx2_fma_analysis_panels());
    CHECK(openlbm_avx2_analysis_panels_enabled() == 0);
    CHECK(!openlbm::detail::use_avx2_fma_analysis_packed());
    CHECK(openlbm_avx2_analysis_packed_enabled() == 0);
    openlbm::detail::set_avx2_fma_analysis_panels_for_testing(true);
    CHECK(!openlbm::detail::use_avx2_fma_analysis_panels());
    CHECK(openlbm_avx2_analysis_panels_enabled() == 0);
    openlbm::detail::set_avx2_fma_analysis_panels_for_testing(false);
    openlbm::detail::set_avx2_fma_analysis_packed_for_testing(true);
    CHECK(!openlbm::detail::use_avx2_fma_analysis_packed());
    CHECK(openlbm_avx2_analysis_packed_enabled() == 0);
    openlbm::detail::set_avx2_fma_analysis_packed_for_testing(false);
    DispatchRunResult baseline_res = run_workload();
    const GcroDrRecycleResult baseline_recycle = run_gcrodr_recycling_workload();
    openlbm::detail::set_force_baseline_for_testing(false);

    CHECK(baseline_res.gmres_info.pinned_converged == 1);
    CHECK(baseline_res.gmres_info.pinned_rel_residual <= 1e-10);
    CHECK(baseline_res.gmres_lowmem_info.pinned_converged == 1);
    CHECK(baseline_res.gmres_lowmem_info.pinned_rel_residual <= 1e-10);
    CHECK(baseline_res.gcrodr_info.pinned_converged == 1);
    CHECK(baseline_res.gcrodr_info.pinned_rel_residual <= 1e-10);
    CHECK(baseline_res.bicgstab_info.pinned_converged == 1);
    CHECK(baseline_res.bicgstab_info.pinned_rel_residual <= 1e-10);

    CHECK(baseline_recycle.probe_info.pinned_converged == 0);
    CHECK(baseline_recycle.probe_info.pinned_rel_residual > 1e-8);
    CHECK(baseline_recycle.probe_info.iterations == 370);
    CHECK((baseline_recycle.probe_info.matvecs - baseline_recycle.probe_info.iterations) >= 3);
    CHECK(baseline_recycle.full_info.pinned_converged == 1);
    CHECK(baseline_recycle.full_info.pinned_rel_residual <= 1e-10);
    CHECK((baseline_recycle.full_info.matvecs - baseline_recycle.full_info.iterations) >= 3);
    CHECK(baseline_recycle.gmres_info.pinned_converged == 1);
    CHECK(rel_l2_diff(baseline_recycle.gcrodr_x, baseline_recycle.gmres_x) < 1e-8);

    CHECK(rel_l2_diff(default_res.s2g_out, baseline_res.s2g_out) < 1e-12);
    CHECK(rel_l2_diff(default_res.g2s_out, baseline_res.g2s_out) < 1e-12);
    CHECK(rel_l2_diff(default_res.uv_u, baseline_res.uv_u) < 1e-12);
    CHECK(rel_l2_diff(default_res.uv_v, baseline_res.uv_v) < 1e-12);
    CHECK(rel_l2_diff(default_res.curl_out, baseline_res.curl_out) < 1e-12);
    CHECK(rel_l2_diff(default_res.div_out, baseline_res.div_out) < 1e-12);
    CHECK(rel_l2_diff(default_res.op_apply, baseline_res.op_apply) < 1e-12);
    CHECK(rel_l2_diff(default_res.op_gw, baseline_res.op_gw) < 1e-12);
    CHECK(rel_l2_diff(default_res.gmres_x, baseline_res.gmres_x) < 1e-9);
    CHECK(rel_l2_diff(default_res.gmres_lowmem_x, baseline_res.gmres_lowmem_x) < 1e-9);
    CHECK(rel_l2_diff(default_res.gcrodr_x, baseline_res.gcrodr_x) < 1e-9);
    CHECK(rel_l2_diff(default_res.bicgstab_x, baseline_res.bicgstab_x) < 1e-9);
    CHECK(rel_l2_diff(default_recycle.gcrodr_x, baseline_recycle.gcrodr_x) < 1e-9);

    test_gcrodr_restart_tile_kernel_parity();
    test_float_basis_tile_kernel_parity();
    test_norm2_magnitudes();
    test_double_basis_tile_kernel_parity();
    test_resting_btd_pairs();
    test_cached_zonal_dispatch();
    test_imex_schur_kernel_parity();

    // Exercise the opted-in AVX2+FMA horizontal-reduction analysis panels and verify
    // parity against both the default path and forced SSE2 baseline.
    openlbm::detail::set_avx2_fma_analysis_panels_for_testing(true);
    CHECK(openlbm::detail::use_avx2_fma_analysis_panels() == openlbm::detail::use_avx2_fma());
    CHECK(openlbm_avx2_analysis_panels_enabled() == (openlbm::detail::use_avx2_fma() ? 1 : 0));
    DispatchRunResult panels_res = run_workload();
    openlbm::detail::set_avx2_fma_analysis_panels_for_testing(false);
    CHECK(openlbm::detail::use_avx2_fma_analysis_panels() == expected_initial_panels);
    CHECK(openlbm_avx2_analysis_panels_enabled() == (expected_initial_panels ? 1 : 0));

    CHECK(panels_res.gmres_info.pinned_converged == 1);
    CHECK(panels_res.gmres_info.pinned_rel_residual <= 1e-10);
    CHECK(panels_res.gmres_lowmem_info.pinned_converged == 1);
    CHECK(panels_res.gmres_lowmem_info.pinned_rel_residual <= 1e-10);
    CHECK(panels_res.gcrodr_info.pinned_converged == 1);
    CHECK(panels_res.gcrodr_info.pinned_rel_residual <= 1e-10);
    CHECK(panels_res.bicgstab_info.pinned_converged == 1);
    CHECK(panels_res.bicgstab_info.pinned_rel_residual <= 1e-10);

    CHECK(rel_l2_diff(panels_res.s2g_out, baseline_res.s2g_out) < 1e-12);
    CHECK(rel_l2_diff(panels_res.g2s_out, baseline_res.g2s_out) < 1e-12);
    CHECK(rel_l2_diff(panels_res.uv_u, baseline_res.uv_u) < 1e-12);
    CHECK(rel_l2_diff(panels_res.uv_v, baseline_res.uv_v) < 1e-12);
    CHECK(rel_l2_diff(panels_res.curl_out, baseline_res.curl_out) < 1e-12);
    CHECK(rel_l2_diff(panels_res.div_out, baseline_res.div_out) < 1e-12);
    CHECK(rel_l2_diff(panels_res.op_apply, baseline_res.op_apply) < 1e-12);
    CHECK(rel_l2_diff(panels_res.op_gw, baseline_res.op_gw) < 1e-12);
    CHECK(rel_l2_diff(panels_res.gmres_x, baseline_res.gmres_x) < 1e-9);
    CHECK(rel_l2_diff(panels_res.gmres_lowmem_x, baseline_res.gmres_lowmem_x) < 1e-9);
    CHECK(rel_l2_diff(panels_res.gcrodr_x, baseline_res.gcrodr_x) < 1e-9);
    CHECK(rel_l2_diff(panels_res.bicgstab_x, baseline_res.bicgstab_x) < 1e-9);

    CHECK(rel_l2_diff(panels_res.s2g_out, default_res.s2g_out) < 1e-12);
    CHECK(rel_l2_diff(panels_res.g2s_out, default_res.g2s_out) < 1e-12);
    CHECK(rel_l2_diff(panels_res.uv_u, default_res.uv_u) < 1e-12);
    CHECK(rel_l2_diff(panels_res.uv_v, default_res.uv_v) < 1e-12);
    CHECK(rel_l2_diff(panels_res.curl_out, default_res.curl_out) < 1e-12);
    CHECK(rel_l2_diff(panels_res.div_out, default_res.div_out) < 1e-12);
    CHECK(rel_l2_diff(panels_res.op_apply, default_res.op_apply) < 1e-12);
    CHECK(rel_l2_diff(panels_res.op_gw, default_res.op_gw) < 1e-12);
    CHECK(rel_l2_diff(panels_res.gmres_x, default_res.gmres_x) < 1e-9);
    CHECK(rel_l2_diff(panels_res.gmres_lowmem_x, default_res.gmres_lowmem_x) < 1e-9);
    CHECK(rel_l2_diff(panels_res.gcrodr_x, default_res.gcrodr_x) < 1e-9);
    CHECK(rel_l2_diff(panels_res.bicgstab_x, default_res.bicgstab_x) < 1e-9);

    // Exercise the opted-in AVX2+FMA exact-order packed analysis and verify
    // parity against both the default path and forced SSE2 baseline, as well as
    // mutual exclusion with panels.
    openlbm::detail::set_avx2_fma_analysis_packed_for_testing(true);
    const bool expected_packed_active = openlbm::detail::use_avx2_fma();
    CHECK(!openlbm::detail::use_avx2_fma_analysis_panels());
    CHECK(openlbm_avx2_analysis_panels_enabled() == 0);
    CHECK(openlbm::detail::use_avx2_fma_analysis_packed() == expected_packed_active);
    CHECK(openlbm_avx2_analysis_packed_enabled() == (expected_packed_active ? 1 : 0));
    openlbm::detail::set_avx2_fma_analysis_panels_for_testing(true);
    CHECK(openlbm::detail::use_avx2_fma_analysis_panels() == openlbm::detail::use_avx2_fma());
    CHECK(!openlbm::detail::use_avx2_fma_analysis_packed());
    CHECK(openlbm_avx2_analysis_packed_enabled() == 0);
    openlbm::detail::set_avx2_fma_analysis_panels_for_testing(false);
    CHECK(!openlbm::detail::use_avx2_fma_analysis_panels());
    CHECK(openlbm::detail::use_avx2_fma_analysis_packed() == expected_packed_active);
    DispatchRunResult packed_res = run_workload();
    openlbm::detail::set_avx2_fma_analysis_packed_for_testing(false);
    CHECK(openlbm::detail::use_avx2_fma_analysis_panels() == expected_initial_panels);
    CHECK(openlbm_avx2_analysis_panels_enabled() == (expected_initial_panels ? 1 : 0));
    CHECK(openlbm::detail::use_avx2_fma_analysis_packed() == expected_initial_packed);
    CHECK(openlbm_avx2_analysis_packed_enabled() == (expected_initial_packed ? 1 : 0));

    CHECK(packed_res.gmres_info.pinned_converged == 1);
    CHECK(packed_res.gmres_info.pinned_rel_residual <= 1e-10);
    CHECK(packed_res.gcrodr_info.pinned_converged == 1);
    CHECK(packed_res.gcrodr_info.pinned_rel_residual <= 1e-10);
    CHECK(packed_res.bicgstab_info.pinned_converged == 1);
    CHECK(packed_res.bicgstab_info.pinned_rel_residual <= 1e-10);

    CHECK(rel_l2_diff(packed_res.s2g_out, baseline_res.s2g_out) < 1e-12);
    CHECK(rel_l2_diff(packed_res.g2s_out, baseline_res.g2s_out) < 1e-12);
    CHECK(rel_l2_diff(packed_res.uv_u, baseline_res.uv_u) < 1e-12);
    CHECK(rel_l2_diff(packed_res.uv_v, baseline_res.uv_v) < 1e-12);
    CHECK(rel_l2_diff(packed_res.curl_out, baseline_res.curl_out) < 1e-12);
    CHECK(rel_l2_diff(packed_res.div_out, baseline_res.div_out) < 1e-12);
    CHECK(rel_l2_diff(packed_res.op_apply, baseline_res.op_apply) < 1e-12);
    CHECK(rel_l2_diff(packed_res.op_gw, baseline_res.op_gw) < 1e-12);
    CHECK(rel_l2_diff(packed_res.gmres_x, baseline_res.gmres_x) < 1e-9);
    CHECK(rel_l2_diff(packed_res.gcrodr_x, baseline_res.gcrodr_x) < 1e-9);
    CHECK(rel_l2_diff(packed_res.bicgstab_x, baseline_res.bicgstab_x) < 1e-9);

    CHECK(rel_l2_diff(packed_res.s2g_out, default_res.s2g_out) < 1e-12);
    CHECK(rel_l2_diff(packed_res.g2s_out, default_res.g2s_out) < 1e-12);
    CHECK(rel_l2_diff(packed_res.uv_u, default_res.uv_u) < 1e-12);
    CHECK(rel_l2_diff(packed_res.uv_v, default_res.uv_v) < 1e-12);
    CHECK(rel_l2_diff(packed_res.curl_out, default_res.curl_out) < 1e-12);
    CHECK(rel_l2_diff(packed_res.div_out, default_res.div_out) < 1e-12);
    CHECK(rel_l2_diff(packed_res.op_apply, default_res.op_apply) < 1e-12);
    CHECK(rel_l2_diff(packed_res.op_gw, default_res.op_gw) < 1e-12);
    CHECK(rel_l2_diff(packed_res.gmres_x, default_res.gmres_x) < 1e-9);
    CHECK(rel_l2_diff(packed_res.gcrodr_x, default_res.gcrodr_x) < 1e-9);
    CHECK(rel_l2_diff(packed_res.bicgstab_x, default_res.bicgstab_x) < 1e-9);

    // Exercise the legacy openlbm::kernels::avx2::* analysis path via testing hook
    // and verify parity against both the default panels path and forced SSE2 baseline.
    openlbm::detail::set_avx2_fma_analysis_legacy_for_testing(true);
    CHECK(!openlbm::detail::use_avx2_fma_analysis_panels());
    CHECK(openlbm_avx2_analysis_panels_enabled() == 0);
    CHECK(!openlbm::detail::use_avx2_fma_analysis_packed());
    CHECK(openlbm_avx2_analysis_packed_enabled() == 0);
    DispatchRunResult legacy_res = run_workload();
    openlbm::detail::set_avx2_fma_analysis_legacy_for_testing(false);
    CHECK(openlbm::detail::use_avx2_fma_analysis_panels() == expected_initial_panels);
    CHECK(openlbm_avx2_analysis_panels_enabled() == (expected_initial_panels ? 1 : 0));
    CHECK(openlbm::detail::use_avx2_fma_analysis_packed() == expected_initial_packed);
    CHECK(openlbm_avx2_analysis_packed_enabled() == (expected_initial_packed ? 1 : 0));

    CHECK(legacy_res.gmres_info.pinned_converged == 1);
    CHECK(legacy_res.gmres_info.pinned_rel_residual <= 1e-10);
    CHECK(legacy_res.gcrodr_info.pinned_converged == 1);
    CHECK(legacy_res.gcrodr_info.pinned_rel_residual <= 1e-10);
    CHECK(legacy_res.bicgstab_info.pinned_converged == 1);
    CHECK(legacy_res.bicgstab_info.pinned_rel_residual <= 1e-10);

    CHECK(rel_l2_diff(legacy_res.s2g_out, baseline_res.s2g_out) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.g2s_out, baseline_res.g2s_out) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.uv_u, baseline_res.uv_u) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.uv_v, baseline_res.uv_v) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.curl_out, baseline_res.curl_out) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.div_out, baseline_res.div_out) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.op_apply, baseline_res.op_apply) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.op_gw, baseline_res.op_gw) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.gmres_x, baseline_res.gmres_x) < 1e-9);
    CHECK(rel_l2_diff(legacy_res.gcrodr_x, baseline_res.gcrodr_x) < 1e-9);
    CHECK(rel_l2_diff(legacy_res.bicgstab_x, baseline_res.bicgstab_x) < 1e-9);

    CHECK(rel_l2_diff(legacy_res.s2g_out, default_res.s2g_out) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.g2s_out, default_res.g2s_out) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.uv_u, default_res.uv_u) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.uv_v, default_res.uv_v) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.curl_out, default_res.curl_out) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.div_out, default_res.div_out) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.op_apply, default_res.op_apply) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.op_gw, default_res.op_gw) < 1e-12);
    CHECK(rel_l2_diff(legacy_res.gmres_x, default_res.gmres_x) < 1e-9);
    CHECK(rel_l2_diff(legacy_res.gcrodr_x, default_res.gcrodr_x) < 1e-9);
    CHECK(rel_l2_diff(legacy_res.bicgstab_x, default_res.bicgstab_x) < 1e-9);

    // Direct coverage of dispatch_float_basis_combine_tile across odd vector lengths and
    // column counts not divisible by 4, verifying both default (AVX2 when available) and
    // forced baseline against an exact double-precision reference.
    {
        using openlbm::detail::dispatch_float_basis_combine_tile;
        using openlbm::detail::FloatSlabBasis;
        using openlbm::detail::kBasisTileSize;

        const std::size_t odd_lengths[] = {1, 7, 17, 513, 1029};
        const int col_counts[] = {0, 1, 2, 3, 5, 7, 11, 12, 15, 24, 60};
        constexpr int kMaxCols = 60;

        for (const std::size_t n : odd_lengths) {
            FloatSlabBasis basis(n, /*requested_slab_cols=*/4, kMaxCols);
            for (int c = 0; c < kMaxCols; ++c) {
                float* col = basis.ensure_col(c);
                for (std::size_t t = 0; t < n; ++t) {
                    const double v =
                        std::sin(0.13 * static_cast<double>(t + 1) + 0.7 * static_cast<double>(c));
                    col[t] = static_cast<float>(v);
                }
            }

            std::vector<double> coeffs(kMaxCols, 0.0);
            for (int c = 0; c < kMaxCols; ++c) {
                coeffs[static_cast<std::size_t>(c)] =
                    ((c % 2 == 0) ? 1.0 : -1.0) * (0.25 + 0.17 * static_cast<double>(c));
            }

            const std::size_t nblk = (n + kBasisTileSize - 1) / kBasisTileSize;
            for (const int count : col_counts) {
                std::vector<double> ref(n, 0.0);
                for (int c = 0; c < count; ++c) {
                    const float* col = basis.col(c);
                    const double ci = coeffs[static_cast<std::size_t>(c)];
                    for (std::size_t t = 0; t < n; ++t) {
                        ref[t] += ci * static_cast<double>(col[t]);
                    }
                }

                std::vector<double> out_default(n, -999.0);
                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b0 = blk * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, n - b0);
                    dispatch_float_basis_combine_tile(basis, coeffs.data(), count, b0, len,
                                                      out_default.data() + b0);
                }

                openlbm::detail::set_force_baseline_for_testing(true);
                std::vector<double> out_baseline(n, -999.0);
                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b0 = blk * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, n - b0);
                    dispatch_float_basis_combine_tile(basis, coeffs.data(), count, b0, len,
                                                      out_baseline.data() + b0);
                }
                openlbm::detail::set_force_baseline_for_testing(false);

                CHECK(rel_l2_diff(out_default, ref) < 1e-13);
                CHECK(rel_l2_diff(out_baseline, ref) < 1e-13);
                CHECK(rel_l2_diff(out_default, out_baseline) < 1e-13);
            }
        }
    }

    // Direct coverage of dispatch_update_basis_tile_4way across odd/tile-aligned lengths
    // and column counts including count >= 12 (where GCC unroll-and-jam previously broke
    // inner-loop AVX2 vectorization).
    {
        using openlbm::detail::alloc_aligned_doubles;
        using openlbm::detail::dispatch_update_basis_tile_4way;
        using openlbm::detail::kBasisTileSize;
        using openlbm::detail::SlabBasis;

        const std::size_t lengths[] = {1, 7, 17, 512, 513, 1029};
        const int col_counts[] = {0, 1, 2, 3, 4, 5, 7, 11, 12, 15, 24, 60};
        constexpr int kMaxCols = 60;

        for (const std::size_t n : lengths) {
            SlabBasis basis(n, /*requested_slab_cols=*/4, kMaxCols);
            for (int c = 0; c < kMaxCols; ++c) {
                double* col = basis.ensure_col(c);
                for (std::size_t t = 0; t < n; ++t) {
                    col[t] =
                        std::sin(0.11 * static_cast<double>(t + 1) + 0.53 * static_cast<double>(c));
                }
            }

            std::vector<double> coeffs(kMaxCols, 0.0);
            for (int c = 0; c < kMaxCols; ++c) {
                coeffs[static_cast<std::size_t>(c)] =
                    ((c % 2 == 0) ? 1.0 : -1.0) * (0.19 + 0.13 * static_cast<double>(c));
            }

            std::vector<double> init_w(n, 0.0);
            for (std::size_t t = 0; t < n; ++t) {
                init_w[t] = std::cos(0.17 * static_cast<double>(t + 1));
            }

            auto wb_default = alloc_aligned_doubles(n);
            auto wb_baseline = alloc_aligned_doubles(n);
            const std::size_t nblk = (n + kBasisTileSize - 1) / kBasisTileSize;

            for (const int count : col_counts) {
                std::vector<double> ref = init_w;
                for (int c = 0; c < count; ++c) {
                    const double* col = basis.col(c);
                    const double ci = coeffs[static_cast<std::size_t>(c)];
                    for (std::size_t t = 0; t < n; ++t) {
                        ref[t] -= ci * col[t];
                    }
                }

                std::copy(init_w.begin(), init_w.end(), wb_default.get());
                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b0 = blk * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, n - b0);
                    dispatch_update_basis_tile_4way(basis, coeffs.data(), count,
                                                    wb_default.get() + b0, b0, len);
                }

                openlbm::detail::set_force_baseline_for_testing(true);
                std::copy(init_w.begin(), init_w.end(), wb_baseline.get());
                for (std::size_t blk = 0; blk < nblk; ++blk) {
                    const std::size_t b0 = blk * kBasisTileSize;
                    const std::size_t len = std::min(kBasisTileSize, n - b0);
                    dispatch_update_basis_tile_4way(basis, coeffs.data(), count,
                                                    wb_baseline.get() + b0, b0, len);
                }
                openlbm::detail::set_force_baseline_for_testing(false);

                const std::vector<double> out_default(wb_default.get(), wb_default.get() + n);
                const std::vector<double> out_baseline(wb_baseline.get(), wb_baseline.get() + n);
                CHECK(rel_l2_diff(out_default, ref) < 1e-13);
                CHECK(rel_l2_diff(out_baseline, ref) < 1e-13);
                CHECK(rel_l2_diff(out_default, out_baseline) < 1e-13);
            }
        }
    }
#endif

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed.\n";
        return 1;
    }
    return 0;
}
