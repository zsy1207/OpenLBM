#ifndef OPENLBM_KERNEL_NAMESPACE
#define OPENLBM_KERNEL_NAMESPACE baseline
#endif

#include "baseline_isa_guard.hpp"

#include "openlbm/portability.hpp"
#include "operator_kernels.hpp"
#include "vertical_recurrence_detail.hpp"

#include <algorithm>
#include <cstddef>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE {

namespace {

constexpr int kImexBatchTile = 64;
constexpr std::size_t kApplyTile = 64;
constexpr std::size_t kSpecTile = 128;

inline int omp_tid() noexcept {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

inline void expand_by_wavenumber(int T, std::size_t i0, std::size_t len, const double* by_n,
                                 double* OPENLBM_RESTRICT out) noexcept {
    std::size_t begin = 0;
    std::size_t t = 0;
    for (int m = 0; m <= T && t < len; ++m) {
        const std::size_t ncomp = (m == 0) ? 1 : 2;
        const std::size_t end = begin + ncomp * static_cast<std::size_t>(T - m + 1);
        for (; t < len && i0 + t < end; ++t) {
            out[t] = by_n[static_cast<std::size_t>(m) + (i0 + t - begin) / ncomp];
        }
        begin = end;
    }
}

} // namespace

void apply_linear_gw_impl(const detail::ApplyLinearGwKernelContext& ctx, const double* x,
                          double* y) noexcept {
    const Grid& grid = ctx.grid;
    const int K = grid.nlev;
    const int nmodes = grid.nmodes;
    const int T = grid.T;
    const std::size_t K_sz = static_cast<std::size_t>(K);
    const std::size_t nmodes_sz = static_cast<std::size_t>(nmodes);

    const double* x_vor = x;
    const double* x_div = x + K_sz * nmodes_sz;
    const double* x_T = x + (2 * K_sz) * nmodes_sz;
    const double* x_pi = x + (3 * K_sz) * nmodes_sz;

    double* y_vor = y;
    double* y_div = y + K_sz * nmodes_sz;
    double* y_T = y + (2 * K_sz) * nmodes_sz;
    double* y_pi = y + (3 * K_sz) * nmodes_sz;

    const std::size_t tile = static_cast<std::size_t>(ctx.batch_tile);
    const std::size_t k_tile = K_sz * tile;
    const double* OPENLBM_RESTRICT C = ctx.C_gw;
    const double* OPENLBM_RESTRICT dsigma = grid.dsigma.data();
    const double* OPENLBM_RESTRICT T0 = ctx.T0;
    const int* OPENLBM_RESTRICT m_real_offset = grid.m_real_offset.data();
    const double d_pi = -ctx.pi_damping;

#pragma omp parallel num_threads(ctx.nthreads) if (ctx.nthreads > 1)
    {
        const std::size_t tid = static_cast<std::size_t>(omp_tid());
        double* OPENLBM_RESTRICT D_buf = ctx.buf_d + tid * k_tile;
        double* OPENLBM_RESTRICT T_buf = ctx.buf_t + tid * k_tile;
        double* OPENLBM_RESTRICT out_buf = ctx.buf_aux + tid * k_tile;
        double* OPENLBM_RESTRICT pi_buf = ctx.buf_pi + tid * tile;
        int* OPENLBM_RESTRICT idx_buf = ctx.mode_idx + tid * tile;

#pragma omp for schedule(dynamic, 1)
        for (int n = T; n >= 1; --n) {
            const double neg_lam = -grid.lap[n];
            const double hd_mom = ctx.hdiff_rate_mom[n];
            const double hd_T = ctx.hdiff_rate[n];
            const int total_comp = 2 * n + 1;

            for (int pos = 0; pos < total_comp; pos += kImexBatchTile) {
                const int B = std::min(kImexBatchTile, total_comp - pos);
                const std::size_t B_sz = static_cast<std::size_t>(B);

                for (int b = 0; b < B; ++b) {
                    const int p = pos + b;
                    const int idx = (p == 0) ? n
                                             : (m_real_offset[(p + 1) >> 1] +
                                                2 * (n - ((p + 1) >> 1)) + ((p - 1) & 1));
                    idx_buf[b] = idx;
                    pi_buf[b] = x_pi[idx];
                }

                for (int k = 0; k < K; ++k) {
                    const std::size_t k_off = static_cast<std::size_t>(k) * nmodes_sz;
                    const double d_vor = -(ctx.rayleigh_vor[k] + hd_mom);
                    const double* xv_k = x_vor + k_off;
                    double* yv_k = y_vor + k_off;
                    const double* xd_k = x_div + k_off;
                    const double* xt_k = x_T + k_off;
                    double* OPENLBM_RESTRICT D_k = D_buf + static_cast<std::size_t>(k) * B_sz;
                    double* OPENLBM_RESTRICT T_k = T_buf + static_cast<std::size_t>(k) * B_sz;
                    for (int b = 0; b < B; ++b) {
                        const int idx = idx_buf[b];
                        yv_k[idx] = d_vor * xv_k[idx];
                        D_k[b] = xd_k[idx];
                        T_k[b] = xt_k[idx];
                    }
                }

                for (int k = 0; k < K; ++k) {
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const double d_D = -(ctx.rayleigh_div[k] + hd_mom);
                    const double* OPENLBM_RESTRICT D_k = D_buf + ku * B_sz;
                    double* OPENLBM_RESTRICT out_k = out_buf + ku * B_sz;
                    for (int b = 0; b < B; ++b) {
                        out_k[b] = d_D * D_k[b];
                    }
                }
                add_hydrostatic_tile<kImexBatchTile>(grid, B, neg_lam, T0, pi_buf, T_buf, out_buf);
                for (int k = 0; k < K; ++k) {
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const double* out_k = out_buf + ku * B_sz;
                    double* yd_k = y_div + ku * nmodes_sz;
                    for (int b = 0; b < B; ++b) {
                        yd_k[idx_buf[b]] = out_k[b];
                    }
                }

                for (int k = 0; k < K; ++k) {
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const double d_T = -(ctx.newtonian_T[k] + hd_T);
                    const double* OPENLBM_RESTRICT T_k = T_buf + ku * B_sz;
                    double* OPENLBM_RESTRICT out_k = out_buf + ku * B_sz;
                    for (int b = 0; b < B; ++b) {
                        out_k[b] = d_T * T_k[b];
                    }
                    const double* OPENLBM_RESTRICT C_row = C + ku * K_sz;
                    for (int l = 0; l < K; ++l) {
                        const double coef = C_row[l];
                        const double* OPENLBM_RESTRICT D_l =
                            D_buf + static_cast<std::size_t>(l) * B_sz;
                        for (int b = 0; b < B; ++b) {
                            out_k[b] += coef * D_l[b];
                        }
                    }
                    double* yt_k = y_T + ku * nmodes_sz;
                    for (int b = 0; b < B; ++b) {
                        yt_k[idx_buf[b]] = out_k[b];
                    }
                }

                for (int b = 0; b < B; ++b) {
                    pi_buf[b] *= d_pi;
                }
                for (int l = 0; l < K; ++l) {
                    const double neg_ds = -dsigma[l];
                    const double* OPENLBM_RESTRICT D_l = D_buf + static_cast<std::size_t>(l) * B_sz;
                    for (int b = 0; b < B; ++b) {
                        pi_buf[b] += neg_ds * D_l[b];
                    }
                }
                for (int b = 0; b < B; ++b) {
                    y_pi[idx_buf[b]] = pi_buf[b];
                }
            }
        }
    }
}

void apply_phase2_tile_impl(const detail::ApplyPhase2TileContext& ctx, std::size_t i0, int len,
                            double* OPENLBM_RESTRICT A_p_buf, double* OPENLBM_RESTRICT DA_p_buf,
                            double* OPENLBM_RESTRICT sigdot_p_tb_buf,
                            double* OPENLBM_RESTRICT omega_p_buf) noexcept {
    const Grid& grid = ctx.grid;
    const int K = grid.nlev;
    const std::size_t level_stride = ctx.level_stride;
    constexpr std::size_t TILE = kApplyTile;
    constexpr std::size_t BS_LEVEL_STRIDE = 7 * TILE;
    const double* OPENLBM_RESTRICT bs_tile =
        ctx.bs_packed + (i0 / TILE) * static_cast<std::size_t>(K) * BS_LEVEL_STRIDE;

    double S_p[TILE];
    for (int t = 0; t < len; ++t)
        S_p[t] = 0.0;

    const double* OPENLBM_RESTRICT dpx_b = ctx.bs_dpx + i0;
    const double* OPENLBM_RESTRICT dpy_b = ctx.bs_dpy + i0;
    const double* OPENLBM_RESTRICT dpx_p = ctx.dpi_p_dx + i0;
    const double* OPENLBM_RESTRICT dpy_p = ctx.dpi_p_dy + i0;

    // Preserve historical increasing-k accumulation order for S_p so reverse-sigma
    // (sigma_descending) grids remain bitwise-compatible with the unpacked path.
    const bool sigma_descending = grid.sigma_descending;
    for (int k = 0; k < K; ++k) {
        const int p = sigma_descending ? (K - 1 - k) : k;
        const std::size_t base = static_cast<std::size_t>(k) * level_stride + i0;
        const double* OPENLBM_RESTRICT bs_p =
            bs_tile + static_cast<std::size_t>(p) * BS_LEVEL_STRIDE;
        const double* OPENLBM_RESTRICT up = ctx.u_p + base;
        const double* OPENLBM_RESTRICT vp = ctx.v_p + base;
        const double* OPENLBM_RESTRICT dp = ctx.div_p + base;
        double* OPENLBM_RESTRICT ap = A_p_buf + static_cast<std::size_t>(p) * TILE;
        double* OPENLBM_RESTRICT dap = DA_p_buf + static_cast<std::size_t>(p) * TILE;
        const double ds = grid.dsigma[k];
        for (int t = 0; t < len; ++t) {
            const double a = bs_p[0 * TILE + t] * dpx_p[t] + bs_p[1 * TILE + t] * dpy_p[t] +
                             up[t] * dpx_b[t] + vp[t] * dpy_b[t];
            const double da = dp[t] + a;
            ap[t] = a;
            dap[t] = da;
            S_p[t] += ds * da;
        }
    }

    double* OPENLBM_RESTRICT dpi_out = ctx.dpi_dt_grid + i0;
    for (int t = 0; t < len; ++t)
        dpi_out[t] = -S_p[t];

    double* OPENLBM_RESTRICT sd0 = sigdot_p_tb_buf;
    double* OPENLBM_RESTRICT sdK = sigdot_p_tb_buf + static_cast<std::size_t>(K) * TILE;
    for (int t = 0; t < len; ++t) {
        sd0[t] = 0.0;
        sdK[t] = 0.0;
    }
    double above[TILE] = {};
    for (int p = 0; p < K; ++p) {
        const int k = grid.top_to_bot[p];
        const auto& layer = grid.mass_flux_tb[p];
        const std::size_t off = static_cast<std::size_t>(p) * TILE;
        const double* OPENLBM_RESTRICT dap = DA_p_buf + off;
        const double* OPENLBM_RESTRICT ap = A_p_buf + off;
        double* OPENLBM_RESTRICT op = omega_p_buf + off;
        double* OPENLBM_RESTRICT sdn = sigdot_p_tb_buf + static_cast<std::size_t>(p + 1) * TILE;
        const bool as = grid.uses_as();
        const double pressure_factor = grid.pressure_factor(k);
        for (int t = 0; t < len; ++t) {
            const double a = as ? pressure_factor * ap[t] : ap[t];
            op[t] = a - (layer.omega_weight * above[t] + grid.alpha_tb[p] * dap[t]);
            above[t] = layer.advance(above[t], dap[t]);
            if (p + 1 < K) sdn[t] = S_p[t] - above[t];
        }
    }

    // Vertical advection + momentum/thermodynamic grid tendencies.
    // Carry scaled upper-face contributions across levels so each interior face p + 1/2
    // is loaded and differenced once instead of twice while preserving exact
    // floating-point evaluation order (scale * sdp, scale * sdb, lower + upper).
    double upper_vadv_u[TILE] = {};
    double upper_vadv_v[TILE] = {};
    double upper_vadv_T[TILE] = {};
    const bool as = grid.uses_as();
    const double kappa = grid.kappa;
    const double vadv_T_scale = as ? 1.0 : 0.5;
    for (int p = 0; p < K; ++p) {
        const int k = grid.top_to_bot[p];
        const std::size_t base = static_cast<std::size_t>(k) * level_stride + i0;
        // Normalized interface velocities must be multiplied by
        // h[i]/ds[p] for each face, never by h[i] in isolation.
        const auto& layer = grid.mass_flux_tb[p];
        const double lower_scale = layer.lower_scale;
        const double r_gas = grid.pressure_r(k);
        const double T0_k = ctx.T0[k];

        const double* OPENLBM_RESTRICT bs_p =
            bs_tile + static_cast<std::size_t>(p) * BS_LEVEL_STRIDE;

        double* OPENLBM_RESTRICT u_fu = ctx.u_p + base;
        double* OPENLBM_RESTRICT v_fv = ctx.v_p + base;
        double* OPENLBM_RESTRICT vor_ke = ctx.vor_p + base;
        double* OPENLBM_RESTRICT div_tsr = ctx.div_p + base;
        double* OPENLBM_RESTRICT T_fx = ctx.T_p + base;
        const double* OPENLBM_RESTRICT ok = omega_p_buf + static_cast<std::size_t>(p) * TILE;

        double vadv_u_buf[TILE], vadv_v_buf[TILE], vadv_T_buf[TILE];
        const double* OPENLBM_RESTRICT vadv_u = upper_vadv_u;
        const double* OPENLBM_RESTRICT vadv_v = upper_vadv_v;
        const double* OPENLBM_RESTRICT vadv_T = upper_vadv_T;
        if (p + 1 < K) {
            const int k_dn = grid.top_to_bot[p + 1];
            const std::size_t bdn = static_cast<std::size_t>(k_dn) * level_stride + i0;
            const double* OPENLBM_RESTRICT bs_dn = bs_p + BS_LEVEL_STRIDE;
            const double* OPENLBM_RESTRICT upd = ctx.u_p + bdn;
            const double* OPENLBM_RESTRICT vpd = ctx.v_p + bdn;
            const double* OPENLBM_RESTRICT Tpd = ctx.T_p + bdn;
            const double* OPENLBM_RESTRICT sdp =
                sigdot_p_tb_buf + static_cast<std::size_t>(p + 1) * TILE;
            const double next_upper_scale = grid.mass_flux_tb[p + 1].upper_scale;
            if (as) {
                // AS upper/lower jumps differ at a shared face: apply upper_jump to
                // level p and carry lower_jump scaled for level p + 1.
                const auto temperature_face = grid.temperature_face(p + 1);
                for (int t = 0; t < len; ++t) {
                    const double sdp_t = sdp[t];
                    const double sdb_t = bs_p[6 * TILE + t];
                    const double dp_dn = lower_scale * sdp_t;
                    const double db_dn = lower_scale * sdb_t;
                    const double dp_up = next_upper_scale * sdp_t;
                    const double db_up = next_upper_scale * sdb_t;

                    const double du_b = bs_dn[0 * TILE + t] - bs_p[0 * TILE + t];
                    const double du_p = upd[t] - u_fu[t];
                    vadv_u_buf[t] = (dp_dn * du_b + db_dn * du_p) + upper_vadv_u[t];
                    upper_vadv_u[t] = dp_up * du_b + db_up * du_p;

                    const double dv_b = bs_dn[1 * TILE + t] - bs_p[1 * TILE + t];
                    const double dv_p = vpd[t] - v_fv[t];
                    vadv_v_buf[t] = (dp_dn * dv_b + db_dn * dv_p) + upper_vadv_v[t];
                    upper_vadv_v[t] = dp_up * dv_b + db_up * dv_p;

                    const double Tb_t = bs_p[4 * TILE + t];
                    const double Tbd_t = bs_dn[4 * TILE + t];
                    const double lo_T = dp_dn * temperature_face.upper_jump(Tb_t, Tbd_t) +
                                        db_dn * temperature_face.upper_jump(T_fx[t], Tpd[t]);
                    vadv_T_buf[t] = lo_T + upper_vadv_T[t];
                    upper_vadv_T[t] = dp_up * temperature_face.lower_jump(Tb_t, Tbd_t) +
                                      db_up * temperature_face.lower_jump(T_fx[t], Tpd[t]);
                }
            } else {
                for (int t = 0; t < len; ++t) {
                    const double sdp_t = sdp[t];
                    const double sdb_t = bs_p[6 * TILE + t];
                    const double dp_dn = lower_scale * sdp_t;
                    const double db_dn = lower_scale * sdb_t;
                    const double dp_up = next_upper_scale * sdp_t;
                    const double db_up = next_upper_scale * sdb_t;

                    const double du_b = bs_dn[0 * TILE + t] - bs_p[0 * TILE + t];
                    const double du_p = upd[t] - u_fu[t];
                    vadv_u_buf[t] = (dp_dn * du_b + db_dn * du_p) + upper_vadv_u[t];
                    upper_vadv_u[t] = dp_up * du_b + db_up * du_p;

                    const double dv_b = bs_dn[1 * TILE + t] - bs_p[1 * TILE + t];
                    const double dv_p = vpd[t] - v_fv[t];
                    vadv_v_buf[t] = (dp_dn * dv_b + db_dn * dv_p) + upper_vadv_v[t];
                    upper_vadv_v[t] = dp_up * dv_b + db_up * dv_p;

                    const double dT_b = bs_dn[4 * TILE + t] - bs_p[4 * TILE + t];
                    const double dT_p = Tpd[t] - T_fx[t];
                    vadv_T_buf[t] = (dp_dn * dT_b + db_dn * dT_p) + upper_vadv_T[t];
                    upper_vadv_T[t] = dp_up * dT_b + db_up * dT_p;
                }
            }
            vadv_u = vadv_u_buf;
            vadv_v = vadv_v_buf;
            vadv_T = vadv_T_buf;
        }

        double* OPENLBM_RESTRICT Tfy_k = ctx.T_flux_y + base;

        // Disjointness invariant for ivdep (see ApplyScratch::allocate,
        // pack_basic_state_into_existing, and LinearOperator::apply): basic-state
        // tile buffer, scratch buffers, per-worker tile buffers (omega_p_buf), and stack
        // arrays (vadv_{u,v,T}) are pairwise-disjoint allocations. In-place outputs
        // (u_fu, v_fv, vor_ke, div_tsr, T_fx) each read index t before writing index t
        // through a single pointer with no cross-iteration dependencies.
        OPENLBM_SIMD_IVDEP
        for (int t = 0; t < len; ++t) {
            const double ub_t = bs_p[0 * TILE + t];
            const double vb_t = bs_p[1 * TILE + t];
            const double etab_t = bs_p[2 * TILE + t];
            const double db_t = bs_p[3 * TILE + t];
            const double Tb_t = bs_p[4 * TILE + t];
            const double opb_t = bs_p[5 * TILE + t];
            const double up_t = u_fu[t];
            const double vp_t = v_fv[t];
            const double zp_t = vor_ke[t];
            const double dp_t = div_tsr[t];
            const double Tp_t = T_fx[t];
            const double tab = Tb_t - T0_k;
            u_fu[t] = etab_t * vp_t + zp_t * vb_t - 0.5 * vadv_u[t] -
                      r_gas * (Tp_t * dpx_b[t] + tab * dpx_p[t]);
            v_fv[t] = -etab_t * up_t - zp_t * ub_t - 0.5 * vadv_v[t] -
                      r_gas * (Tp_t * dpy_b[t] + tab * dpy_p[t]);
            vor_ke[t] = ub_t * up_t + vb_t * vp_t;
            T_fx[t] = ub_t * Tp_t + up_t * tab;
            Tfy_k[t] = vb_t * Tp_t + vp_t * tab;
            const double vertical_T = vadv_T_scale * vadv_T[t];
            div_tsr[t] =
                Tp_t * db_t + tab * dp_t - vertical_T + kappa * (Tb_t * ok[t] + Tp_t * opb_t);
        }
    }
}

void apply_phase4_tile_impl(const detail::ApplyPhase4TileContext& ctx, std::size_t i0,
                            std::size_t len) noexcept {
    const Grid& grid = ctx.grid;
    const int K = grid.nlev;
    const std::size_t nmodes_sz = static_cast<std::size_t>(grid.nmodes);

    double lam[kSpecTile], hd[kSpecTile], hd_mom[kSpecTile];
    expand_by_wavenumber(grid.T, i0, len, grid.lap.data(), lam);
    expand_by_wavenumber(grid.T, i0, len, ctx.hdiff_rate, hd);
    expand_by_wavenumber(grid.T, i0, len, ctx.hdiff_rate_mom, hd_mom);
    const double* OPENLBM_RESTRICT xpi = ctx.x_pi + i0;

    if (ctx.pi_damping > 0.0) {
        double* OPENLBM_RESTRICT ypi = ctx.y_pi + i0;
        for (std::size_t t = 0; t < len; ++t)
            ypi[t] -= ctx.pi_damping * xpi[t];
    }

    double phi_below[kSpecTile] = {};
    for (int p = K - 1; p >= 0; --p) {
        const int k = grid.top_to_bot[p];
        const std::size_t off = static_cast<std::size_t>(k) * nmodes_sz + i0;
        const HydrostaticLevel hydro = make_hydrostatic_level(grid, p, k, ctx.T0[k]);
        const double rv = ctx.rayleigh_vor[k];
        const double rd = ctx.rayleigh_div[k];
        const double rt = ctx.newtonian_T[k];
        const double* OPENLBM_RESTRICT ke = ctx.ke_spec + off;
        const double* OPENLBM_RESTRICT xv = ctx.x_vor + off;
        const double* OPENLBM_RESTRICT xd = ctx.x_div + off;
        const double* OPENLBM_RESTRICT xt = ctx.x_T + off;
        double* OPENLBM_RESTRICT yv = ctx.y_vor + off;
        double* OPENLBM_RESTRICT yd = ctx.y_div + off;
        double* OPENLBM_RESTRICT yt = ctx.y_T + off;
        // Disjointness invariant for ivdep (see LinearOperator::apply): x_{vor,div,T,pi}
        // and y_{vor,div,T,pi} are distinct slices of non-overlapping state buffers x and y
        // (Phase 3 overwrites y before Phase 4 reads x), ke_spec is a separate ApplyScratch
        // buffer, and lam/hd/hd_mom/phi_below are stack-local tile arrays.
        OPENLBM_SIMD_IVDEP
        for (std::size_t t = 0; t < len; ++t) {
            const double phi = hydro.advance_phi(phi_below[t], xt[t]);
            yv[t] -= (rv + hd_mom[t]) * xv[t];
            yd[t] -= lam[t] * (ke[t] + phi + hydro.c_pi * xpi[t]) + (rd + hd_mom[t]) * xd[t];
            yt[t] -= (rt + hd[t]) * xt[t];
        }
    }
}

void apply_rest_m_impl(const detail::ApplyRestContext& ctx, int m) noexcept {
    const Grid& grid = ctx.grid;
    const int K = grid.nlev;
    const int nmodes = grid.nmodes;
    const std::size_t nmodes_sz = static_cast<std::size_t>(nmodes);
    const int first_n = std::max(m, 1);
    const int components = (m == 0) ? 1 : 2;
    const int count = (grid.T - first_n + 1) * components;
    constexpr int width = 64;

    const double* OPENLBM_RESTRICT x_vor = ctx.x_vor;
    const double* OPENLBM_RESTRICT x_div = ctx.x_div;
    const double* OPENLBM_RESTRICT x_T = ctx.x_T;
    const double* OPENLBM_RESTRICT x_pi = ctx.x_pi;
    double* OPENLBM_RESTRICT y_vor = ctx.y_vor;
    double* OPENLBM_RESTRICT y_div = ctx.y_div;
    double* OPENLBM_RESTRICT y_T = ctx.y_T;
    double* OPENLBM_RESTRICT y_pi = ctx.y_pi;

    for (int start = 0; start < count; start += width) {
        const int B = std::min(width, count - start);
        const int first = grid.real_idx(m, first_n) + start;
        double column_div[width] = {};
        double phi_below[width] = {};
        double lap[width], hd_mom[width], hd_T[width], beta[width], minus[width], plus[width];
        for (int b = 0; b < B; ++b) {
            const int n = first_n + (start + b) / components;
            const int cidx = grid.complex_idx(m, n);
            lap[b] = grid.lap[n];
            hd_mom[b] = ctx.hdiff_rate_mom[n];
            hd_T[b] = ctx.hdiff_rate[n];
            beta[b] = (b % 2 == 0) ? -ctx.cor_beta[cidx] : ctx.cor_beta[cidx];
            minus[b] = ctx.cor_minus[cidx];
            plus[b] = ctx.cor_plus[cidx];
        }

        for (int p = K - 1; p >= 0; --p) {
            const int k = grid.top_to_bot[p];
            const std::size_t off = static_cast<std::size_t>(k) * nmodes + first;
            const HydrostaticLevel hydro = make_hydrostatic_level(grid, p, k, ctx.T0[k]);
            for (int b = 0; b < B; ++b) {
                const std::size_t i = off + b;
                const double vor = x_vor[i];
                const double div = x_div[i];
                double cv = -(ctx.rayleigh_vor[k] + hd_mom[b]) * vor;
                double cd = -(ctx.rayleigh_div[k] + hd_mom[b]) * div;
                if (m != 0) {
                    cv += beta[b] * x_vor[off + (b ^ 1)];
                    cd += beta[b] * x_div[off + (b ^ 1)];
                }
                if (minus[b] != 0.0) {
                    cv -= minus[b] * x_div[i - components];
                    cd += minus[b] * x_vor[i - components];
                }
                if (plus[b] != 0.0) {
                    cv -= plus[b] * x_div[i + components];
                    cd += plus[b] * x_vor[i + components];
                }
                const double phi = hydro.advance_phi(phi_below[b], x_T[i]);
                column_div[b] += grid.dsigma_tb[p] * div;
                y_vor[i] = cv;
                y_div[i] = cd - lap[b] * (phi + hydro.c_pi * x_pi[first + b]);
            }
        }
        for (int b = 0; b < B; ++b) {
            y_pi[first + b] = -ctx.pi_damping * x_pi[first + b] - column_div[b];
        }

        // Apply C_gw in O(K) via the shared top-to-bottom prefix recurrence.
        apply_cgw_tile<width>(
            grid, B, ctx.T0, x_div + first, nmodes_sz, column_div,
            [&](int k, int b, double adiabatic, double vertical_flux) noexcept {
                const std::size_t i = static_cast<std::size_t>(k) * nmodes_sz + first + b;
                y_T[i] = -(ctx.newtonian_T[k] + hd_T[b]) * x_T[i] - adiabatic - vertical_flux;
            });
    }
}

// Solve LU * X = RHS for B contiguous right-hand sides stored in [n][B] row-major layout.
// Writes solution directly to x (size n * B); rhs and x must not alias.
void lu_solve_multi_impl(int n, int B, const double* OPENLBM_RESTRICT LU,
                         const int* OPENLBM_RESTRICT piv, const double* OPENLBM_RESTRICT rhs,
                         double* OPENLBM_RESTRICT x) noexcept {
    const std::size_t n_sz = static_cast<std::size_t>(n);
    const std::size_t B_sz = static_cast<std::size_t>(B);

    for (int i = 0; i < n; ++i) {
        const double* OPENLBM_RESTRICT src = rhs + static_cast<std::size_t>(piv[i]) * B_sz;
        double* OPENLBM_RESTRICT dst = x + static_cast<std::size_t>(i) * B_sz;
        for (int b = 0; b < B; ++b) {
            dst[b] = src[b];
        }
    }
    for (int i = 0; i < n; ++i) {
        double* OPENLBM_RESTRICT xi = x + static_cast<std::size_t>(i) * B_sz;
        const double* OPENLBM_RESTRICT row = LU + static_cast<std::size_t>(i) * n_sz;
        for (int j = 0; j < i; ++j) {
            const double lij = row[j];
            const double* OPENLBM_RESTRICT xj = x + static_cast<std::size_t>(j) * B_sz;
            for (int b = 0; b < B; ++b) {
                xi[b] -= lij * xj[b];
            }
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double* OPENLBM_RESTRICT xi = x + static_cast<std::size_t>(i) * B_sz;
        const double* OPENLBM_RESTRICT row = LU + static_cast<std::size_t>(i) * n_sz;
        for (int j = i + 1; j < n; ++j) {
            const double uij = row[j];
            const double* OPENLBM_RESTRICT xj = x + static_cast<std::size_t>(j) * B_sz;
            for (int b = 0; b < B; ++b) {
                xi[b] -= uij * xj[b];
            }
        }
        const double inv_diag = 1.0 / row[i];
        for (int b = 0; b < B; ++b) {
            xi[b] *= inv_diag;
        }
    }
}

void add_hydrostatic_tile_impl(const Grid& grid, int B, double scale,
                               const double* OPENLBM_RESTRICT T0, const double* OPENLBM_RESTRICT pi,
                               const double* OPENLBM_RESTRICT temperature,
                               double* OPENLBM_RESTRICT out) noexcept {
    add_hydrostatic_tile<kImexBatchTile>(grid, B, scale, T0, pi, temperature, out);
}

// Back-substitute T and pi in O(K) for a packed [level][mode] tile using the top-to-bottom
// C_gw prefix recurrence, fusing x_div and x_T scatters and reusing column_div for x_pi.
void backsub_cgw_and_scatter_tile_impl(const Grid& grid, int B, int n, bool has_m0, int npairs,
                                       const int* OPENLBM_RESTRICT pair_idx, double alpha,
                                       double alpha_inv_a_pi, const double* OPENLBM_RESTRICT T0,
                                       const double* OPENLBM_RESTRICT inv_a_T,
                                       const double* OPENLBM_RESTRICT D_sol_buf,
                                       const double* OPENLBM_RESTRICT rT_hat_buf,
                                       const double* OPENLBM_RESTRICT rpi_hat_buf,
                                       double* OPENLBM_RESTRICT x_div, double* OPENLBM_RESTRICT x_T,
                                       double* OPENLBM_RESTRICT x_pi) noexcept {
    const int K = grid.nlev;
    const std::size_t B_sz = static_cast<std::size_t>(B);
    const std::size_t nmodes_sz = static_cast<std::size_t>(grid.nmodes);
    const int b0 = has_m0 ? 1 : 0;

    // 1. Column-integrated divergence in canonical top-to-bottom order
    double column_div[kImexBatchTile] = {};
    for (int p = 0; p < K; ++p) {
        const int k = grid.top_to_bot[p];
        const double ds = grid.dsigma_tb[p];
        const double* OPENLBM_RESTRICT D_k = D_sol_buf + static_cast<std::size_t>(k) * B_sz;
        for (int b = 0; b < B; ++b) {
            column_div[b] += ds * D_k[b];
        }
    }

    // 2. O(K) C_gw back-substitution for T fused with x_div and x_T scatter
    double T_row[kImexBatchTile];
    apply_cgw_tile<kImexBatchTile>(
        grid, B, T0, D_sol_buf, B_sz, column_div,
        [&](int k, int b, double adiabatic, double vertical_flux) noexcept {
            const std::size_t ku = static_cast<std::size_t>(k);
            const double cgw_d = -adiabatic - vertical_flux;
            T_row[b] =
                rT_hat_buf[ku * B_sz + static_cast<std::size_t>(b)] + (alpha * inv_a_T[k]) * cgw_d;
        },
        [&](int k) noexcept {
            const std::size_t ku = static_cast<std::size_t>(k);
            const double* OPENLBM_RESTRICT D_k = D_sol_buf + ku * B_sz;
            double* OPENLBM_RESTRICT xd_k = x_div + ku * nmodes_sz;
            double* OPENLBM_RESTRICT xt_k = x_T + ku * nmodes_sz;
            if (has_m0) {
                xd_k[n] = D_k[0];
                xt_k[n] = T_row[0];
            }
            for (int j = 0; j < npairs; ++j) {
                const int idx = pair_idx[j];
                const int b = b0 + 2 * j;
                xd_k[idx] = D_k[b];
                xd_k[idx + 1] = D_k[b + 1];
                xt_k[idx] = T_row[b];
                xt_k[idx + 1] = T_row[b + 1];
            }
        });

    // 3. Back-substitute and scatter pi reusing column_div
    if (has_m0) {
        x_pi[n] = rpi_hat_buf[0] - alpha_inv_a_pi * column_div[0];
    }
    for (int j = 0; j < npairs; ++j) {
        const int idx = pair_idx[j];
        const int b = b0 + 2 * j;
        x_pi[idx] = rpi_hat_buf[b] - alpha_inv_a_pi * column_div[b];
        x_pi[idx + 1] = rpi_hat_buf[b + 1] - alpha_inv_a_pi * column_div[b + 1];
    }
}

} // namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE
