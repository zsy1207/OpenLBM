#ifndef OPENLBM_KERNEL_NAMESPACE
#define OPENLBM_KERNEL_NAMESPACE baseline
#endif

#include "baseline_isa_guard.hpp"

#include "openlbm/portability.hpp"
#include "operator_kernels.hpp"
#include "vertical_recurrence_detail.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE {

namespace {

constexpr int kImexBatchTile = 64;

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

void apply_phase2_tile_impl(const detail::ApplyPhase2TileContext& ctx, std::size_t i0,
                            int len) noexcept {
    const Grid& grid = ctx.grid;
    const int K = grid.nlev;
    const std::size_t level_stride = ctx.level_stride;
    const std::size_t TILE = ctx.tile_size;
    const std::size_t BS_LEVEL_STRIDE = 7 * TILE;
    const std::size_t offset = i0 % TILE;
    const double* OPENLBM_RESTRICT bs_tile =
        ctx.bs_packed + (i0 - offset) * static_cast<std::size_t>(K) * 7 + offset;

    // Only five rows of carries are live, independent of the number of levels.
    // Stagger rows by a cache line to avoid 4 KiB aliases on full tiles.
    alignas(64) double carry[5][detail::kMaxApplyTile + 8];
    double* OPENLBM_RESTRICT S_p = carry[0];
    std::fill_n(S_p, len, 0.0);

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
        const double ds = grid.dsigma[k];
        for (int t = 0; t < len; ++t) {
            const double a = bs_p[0 * TILE + t] * dpx_p[t] + bs_p[1 * TILE + t] * dpy_p[t] +
                             up[t] * dpx_b[t] + vp[t] * dpy_b[t];
            const double da = dp[t] + a;
            S_p[t] += ds * da;
        }
    }

    double* OPENLBM_RESTRICT dpi_out = ctx.dpi_dt_grid + i0;
    for (int t = 0; t < len; ++t)
        dpi_out[t] = -S_p[t];

    double* OPENLBM_RESTRICT above = carry[1];
    std::fill_n(above, len, 0.0);

    // Evaluate omega and face velocity at the point of use. Only the accumulated
    // divergence and the three upper-face contributions survive a layer.
    // Carry scaled upper-face contributions across levels so each interior face p + 1/2
    // is loaded and differenced once instead of twice while preserving exact
    // floating-point evaluation order (scale * sdp, scale * sdb, lower + upper).
    double* OPENLBM_RESTRICT upper_vadv_u = carry[2];
    std::fill_n(upper_vadv_u, len, 0.0);
    double* OPENLBM_RESTRICT upper_vadv_v = carry[3];
    std::fill_n(upper_vadv_v, len, 0.0);
    double* OPENLBM_RESTRICT upper_vadv_T = carry[4];
    std::fill_n(upper_vadv_T, len, 0.0);
    const bool as = grid.uses_as();
    const double kappa = grid.kappa;
    const double vadv_T_scale = as ? 1.0 : 0.5;
    for (int p = 0; p < K; ++p) {
        const int k = grid.top_to_bot[p];
        const std::size_t base = static_cast<std::size_t>(k) * level_stride + i0;
        // Normalized interface velocities must be multiplied by
        // h[i]/ds[p] for each face, never by h[i] in isolation.
        const auto& layer = grid.mass_flux_tb[p];
        const double pressure_factor = grid.pressure_factor(k);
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
        double* OPENLBM_RESTRICT Tfy_k = ctx.T_flux_y + base;
        // A full level is read before replacement. The next level is still
        // untouched, and columns in this tile have no horizontal dependencies.
        const auto update = [&]<bool Interior, bool As>() noexcept {
            const int next = Interior ? grid.top_to_bot[p + 1] : k;
            const std::size_t bdn = static_cast<std::size_t>(next) * level_stride + i0;
            const double next_upper_scale = Interior ? grid.mass_flux_tb[p + 1].upper_scale : 0.0;
            const auto face =
                (As && Interior) ? grid.temperature_face(p + 1) : Grid::TemperatureFace{};
            const double* bs_dn = Interior ? bs_p + BS_LEVEL_STRIDE : bs_p;
            const double* upd = ctx.u_p + bdn;
            const double* vpd = ctx.v_p + bdn;
            const double* Tpd = ctx.T_p + bdn;
            OPENLBM_SIMD_IVDEP
            for (int t = 0; t < len; ++t) {
                // Recompute advection before overwriting this level. All four
                // operands are needed below, so no per-level scratch is required.
                const double adv = bs_p[0 * TILE + t] * dpx_p[t] + bs_p[1 * TILE + t] * dpy_p[t] +
                                   u_fu[t] * dpx_b[t] + v_fv[t] * dpy_b[t];
                const double da = div_tsr[t] + adv;
                const double a = As ? pressure_factor * adv : adv;
                const double omega = a - (layer.omega_weight * above[t] + grid.alpha_tb[p] * da);
                double vadv_u = upper_vadv_u[t];
                double vadv_v = upper_vadv_v[t];
                double vadv_T = upper_vadv_T[t];
                if constexpr (Interior) {
                    above[t] = layer.advance(above[t], da);
                    const double sdp_t = S_p[t] - above[t];
                    const double sdb_t = bs_p[6 * TILE + t];
                    const double dp_dn = lower_scale * sdp_t;
                    const double db_dn = lower_scale * sdb_t;
                    const double dp_up = next_upper_scale * sdp_t;
                    const double db_up = next_upper_scale * sdb_t;
                    const double du_b = bs_dn[t] - bs_p[t];
                    const double du_p = upd[t] - u_fu[t];
                    vadv_u = (dp_dn * du_b + db_dn * du_p) + vadv_u;
                    upper_vadv_u[t] = dp_up * du_b + db_up * du_p;
                    const double dv_b = bs_dn[TILE + t] - bs_p[TILE + t];
                    const double dv_p = vpd[t] - v_fv[t];
                    vadv_v = (dp_dn * dv_b + db_dn * dv_p) + vadv_v;
                    upper_vadv_v[t] = dp_up * dv_b + db_up * dv_p;
                    // Arakawa-Suarez uses different jumps on the two sides of a face.
                    if constexpr (As) {
                        const double Tb = bs_p[4 * TILE + t];
                        const double Tbd = bs_dn[4 * TILE + t];
                        const double lo_T = dp_dn * face.upper_jump(Tb, Tbd) +
                                            db_dn * face.upper_jump(T_fx[t], Tpd[t]);
                        vadv_T = lo_T + vadv_T;
                        upper_vadv_T[t] = dp_up * face.lower_jump(Tb, Tbd) +
                                          db_up * face.lower_jump(T_fx[t], Tpd[t]);
                    } else {
                        const double dT_b = bs_dn[4 * TILE + t] - bs_p[4 * TILE + t];
                        const double dT_p = Tpd[t] - T_fx[t];
                        vadv_T = (dp_dn * dT_b + db_dn * dT_p) + vadv_T;
                        upper_vadv_T[t] = dp_up * dT_b + db_up * dT_p;
                    }
                }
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
                // Preserve the product Clang contracted in the separate
                // pressure-gradient pass, even when advection is inlined.
                const double grad_x = kClangFma ? std::fma(Tp_t, dpx_b[t], tab * dpx_p[t])
                                                : Tp_t * dpx_b[t] + tab * dpx_p[t];
                u_fu[t] = etab_t * vp_t + zp_t * vb_t - 0.5 * vadv_u - r_gas * grad_x;
                v_fv[t] = -etab_t * up_t - zp_t * ub_t - 0.5 * vadv_v -
                          r_gas * (Tp_t * dpy_b[t] + tab * dpy_p[t]);
                vor_ke[t] = ub_t * up_t + vb_t * vp_t;
                T_fx[t] = ub_t * Tp_t + up_t * tab;
                Tfy_k[t] = vb_t * Tp_t + vp_t * tab;
                const double vertical_T = vadv_T_scale * vadv_T;
                if constexpr (kClangFma) {
                    // Match Clang's contraction in the unfused temperature pass.
                    div_tsr[t] = std::fma(tab, dp_t, Tp_t * db_t) - vertical_T +
                                 kappa * std::fma(Tp_t, opb_t, Tb_t * omega);
                } else {
                    div_tsr[t] = Tp_t * db_t + tab * dp_t - vertical_T +
                                 kappa * (Tb_t * omega + Tp_t * opb_t);
                }
            }
        };
        if (p + 1 < K) {
            if (as)
                update.template operator()<true, true>();
            else
                update.template operator()<true, false>();
        } else {
            if (as)
                update.template operator()<false, true>();
            else
                update.template operator()<false, false>();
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

namespace {

// Width == 0 sweeps the public state. Packed lanes share the same degree n,
// including its Laplacian and damping, and each pair represents one order.
template <int Width>
inline void apply_rest_slice(const detail::RestPhysics& physics,
                             const detail::RestSlice& tile) noexcept {
    constexpr bool packed = Width != 0;
    constexpr int capacity = packed ? Width : detail::kRestTile;
    const int B = packed ? Width : tile.count;
    const int stride = packed ? Width : tile.pitch;
    const auto& [grid, cfg, T0] = physics;
    const int K = grid.nlev;
    const double* OPENLBM_RESTRICT x_vor = tile.x;
    const double* OPENLBM_RESTRICT x_div = x_vor + K * stride;
    const double* OPENLBM_RESTRICT x_T = x_div + K * stride;
    const double* OPENLBM_RESTRICT x_pi = x_T + K * stride;
    double* OPENLBM_RESTRICT y_vor = tile.y;
    double* OPENLBM_RESTRICT y_div = y_vor + K * stride;
    double* OPENLBM_RESTRICT y_T = y_div + K * stride;
    double* OPENLBM_RESTRICT y_pi = y_T + K * stride;
    alignas(64) double column_div[capacity], phi_below[capacity];
    std::fill_n(column_div, B, 0.0);
    std::fill_n(phi_below, B, 0.0);

    for (int p = K - 1; p >= 0; --p) {
        const int k = packed ? tile.levels[p].k : grid.top_to_bot[p];
        const int off = k * stride;
        const auto hydro =
            packed ? HydrostaticLevel{tile.levels[p].diag, tile.levels[p].full, tile.levels[p].c_pi}
                   : make_hydrostatic_level(grid, p, k, T0[k]);
        const double ds = packed ? tile.levels[p].ds : grid.dsigma_tb[p];
        const double ray_vor = packed ? tile.levels[p].rayleigh_vor : cfg.rayleigh_vor[k];
        const double ray_div = packed ? tile.levels[p].rayleigh_div : cfg.rayleigh_div[k];
        const auto scalar = [&](int b) noexcept {
            const int i = off + b;
            const int j = packed ? 0 : b;
            double cv = -(ray_vor + tile.hd_mom[j]) * x_vor[i];
            double cd = -(ray_div + tile.hd_mom[j]) * x_div[i];
            if (tile.first_m != 0 || (packed && b >= 2)) {
                cv += tile.beta[b] * x_vor[off + (b ^ 1)];
                cd += tile.beta[b] * x_div[off + (b ^ 1)];
            }
            if (tile.minus[b] != 0.0) {
                cv -= tile.minus[b] * x_div[i + tile.lower];
                cd += tile.minus[b] * x_vor[i + tile.lower];
            }
            if (tile.plus[b] != 0.0) {
                cv -= tile.plus[b] * x_div[i + tile.upper];
                cd += tile.plus[b] * x_vor[i + tile.upper];
            }
            const double phi = hydro.advance_phi(phi_below[b], x_T[i]);
            column_div[b] += ds * x_div[i];
            y_vor[i] = cv;
            y_div[i] = cd - tile.lap[j] * (phi + hydro.c_pi * x_pi[b]);
        };
        int b = 0;
#if defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER)
        // The contiguous state uses +/-1 for m=0 and +/-2 for complex
        // orders. Mask absent neighbours even where a tile crosses orders.
        for (; b + 4 <= B; b += 4) {
            const int i = off + b;
            const auto vor = _mm256_loadu_pd(x_vor + i);
            const auto div = _mm256_loadu_pd(x_div + i);
            const auto hd =
                packed ? _mm256_set1_pd(tile.hd_mom[0]) : _mm256_loadu_pd(tile.hd_mom + b);
            const auto rv = _mm256_add_pd(_mm256_set1_pd(ray_vor), hd);
            const auto rd = _mm256_add_pd(_mm256_set1_pd(ray_div), hd);
            const auto beta = _mm256_loadu_pd(tile.beta + b);
            // Clang and GCC through 12 contracted the Coriolis term in the original
            // per-order loop. GCC 13+ contracted the damping term. Spell out
            // the choice so packing orders together cannot reverse it.
            const auto damped = [&](__m256d rate, __m256d x) noexcept {
                const auto swap = _mm256_permute_pd(x, 0b0101);
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ <= 12)
                return _mm256_fmsub_pd(beta, swap, _mm256_mul_pd(rate, x));
#else
                return _mm256_fnmadd_pd(rate, x, _mm256_mul_pd(beta, swap));
#endif
            };
            auto cv = damped(rv, vor);
            auto cd = damped(rd, div);
            if (packed && tile.first_m == 0 && b == 0) {
                const auto sign = _mm256_set1_pd(-0.0);
                cv = _mm256_blend_pd(cv, _mm256_mul_pd(_mm256_xor_pd(rv, sign), vor), 3);
                cd = _mm256_blend_pd(cd, _mm256_mul_pd(_mm256_xor_pd(rd, sign), div), 3);
            }
            if (!packed && tile.first_m == 0) {
                const auto sign = _mm256_set1_pd(-0.0);
                cv = _mm256_mul_pd(_mm256_xor_pd(rv, sign), vor);
                cd = _mm256_mul_pd(_mm256_xor_pd(rd, sign), div);
            }
            const auto couple = [&](const double* coeff, int shift) noexcept {
                const auto c = _mm256_loadu_pd(coeff + b);
                const auto active = _mm256_cmp_pd(c, _mm256_setzero_pd(), _CMP_NEQ_OQ);
                // The final vector can end with the n=T coefficients of
                // m=T-1 and m=T. Neither has an upper neighbour. Avoid
                // loading past the end of the last level in that case.
                if constexpr (!packed || Width == 16) {
                    if (_mm256_movemask_pd(active) == 0) return;
                }
                const auto v = _mm256_fnmadd_pd(c, _mm256_loadu_pd(x_div + i + shift), cv);
                const auto d = _mm256_fmadd_pd(c, _mm256_loadu_pd(x_vor + i + shift), cd);
                // In a full interior row all four lanes usually couple.
                if (Width == 16 && _mm256_movemask_pd(active) == 15) {
                    cv = v;
                    cd = d;
                    return;
                }
                cv = _mm256_blendv_pd(cv, v, active);
                cd = _mm256_blendv_pd(cd, d, active);
            };
            couple(tile.minus, tile.lower);
            couple(tile.plus, tile.upper);
            const auto temp = _mm256_loadu_pd(x_T + i), old = _mm256_loadu_pd(phi_below + b);
            auto phi = _mm256_fmadd_pd(_mm256_set1_pd(hydro.diag), temp, old);
            _mm256_storeu_pd(phi_below + b, _mm256_fmadd_pd(_mm256_set1_pd(hydro.full), temp, old));
            phi = _mm256_fmadd_pd(_mm256_set1_pd(hydro.c_pi), _mm256_loadu_pd(x_pi + b), phi);
            _mm256_storeu_pd(column_div + b, _mm256_fmadd_pd(_mm256_set1_pd(ds), div,
                                                             _mm256_loadu_pd(column_div + b)));
            const auto lap = packed ? _mm256_set1_pd(tile.lap[0]) : _mm256_loadu_pd(tile.lap + b);
            _mm256_storeu_pd(y_vor + i, cv);
            _mm256_storeu_pd(y_div + i, _mm256_fnmadd_pd(lap, phi, cd));
        }
#endif
        for (; b < B; ++b)
            scalar(b);
    }
    for (int b = 0; b < B; ++b)
        y_pi[b] = -cfg.pi_damping * x_pi[b] - column_div[b];
    apply_cgw_tile<capacity>(grid, B, T0, x_div, stride, column_div,
                             [&](int k, int b, double adiabatic, double vertical_flux) noexcept {
                                 const int i = k * stride + b;
                                 y_T[i] =
                                     -(cfg.newtonian_T[k] + tile.hd_T[packed ? 0 : b]) * x_T[i] -
                                     adiabatic - vertical_flux;
                             });
}

} // namespace

void apply_rest_tile_impl(const detail::ApplyRestContext& ctx, int first, int len) noexcept {
    const Grid& grid = ctx.physics.grid;
    constexpr int width = detail::kRestTile;
    alignas(64) double lap[width], hd_mom[width], hd_T[width];
    alignas(64) double beta[width], minus[width], plus[width];

    const bool real = first <= grid.T;
    const int components = real ? 1 : 2;
    const auto& starts = grid.m_real_offset;
    int m = real ? 0
                 : static_cast<int>(std::upper_bound(starts.begin() + 1, starts.end(), first) -
                                    starts.begin()) -
                       1;
    const int first_m = m;
    int n = m + (first - starts[m]) / components;
    int mode = grid.complex_idx(m, n);
    for (int b = 0; b < len; b += components) {
        lap[b] = grid.lap[n];
        hd_mom[b] = ctx.hdiff_rate_mom[n];
        hd_T[b] = ctx.hdiff_rate[n];
        beta[b] = -ctx.cor_beta[mode];
        minus[b] = ctx.cor_minus[mode];
        plus[b] = ctx.cor_plus[mode];
        if (!real) {
            lap[b + 1] = lap[b];
            hd_mom[b + 1] = hd_mom[b];
            hd_T[b + 1] = hd_T[b];
            beta[b + 1] = ctx.cor_beta[mode];
            minus[b + 1] = minus[b];
            plus[b + 1] = plus[b];
        }
        ++mode;
        if (++n > grid.T) {
            ++m;
            n = m;
        }
    }
    const detail::RestSlice tile{first_m, len,           grid.nmodes,  -components, components,
                                 beta,    minus,         plus,         lap,         hd_mom,
                                 hd_T,    ctx.x + first, ctx.y + first};
    apply_rest_slice<0>(ctx.physics, tile);
}

void apply_rest_orders_impl(const detail::RestPhysics& physics,
                            const detail::RestSlice& tile) noexcept {
    if (tile.count == 4)
        apply_rest_slice<4>(physics, tile);
    else if (tile.count == 8)
        apply_rest_slice<8>(physics, tile);
    else
        apply_rest_slice<16>(physics, tile);
}

namespace {

// Solve A * X = RHS using pivoted LU with reciprocal U diagonal.
// Store B contiguous right-hand sides in [n][B] row-major layout.
// Writes solution directly to x (size n * B); rhs and x must not alias.
template <int Width, bool DeferUpper = false>
void solve_tile(int n, int size, const double* OPENLBM_RESTRICT LU, const int* OPENLBM_RESTRICT piv,
                const double* OPENLBM_RESTRICT rhs, double* OPENLBM_RESTRICT x) noexcept {
#if defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER)
    if constexpr (Width > 0) {
        static_assert(Width % 4 == 0);
        constexpr int lanes = Width / 4;
        // Hold a complete row of independent right-hand sides in registers.
        // The triangular sums still run in increasing j, including for U.
        const auto row_solve = [&]<bool Upper>(int i) noexcept {
            const double* row = LU + static_cast<std::size_t>(i) * n;
            double* dst = x + static_cast<std::size_t>(i) * Width;
            const double* src = Upper ? dst : rhs + static_cast<std::size_t>(piv[i]) * Width;
            __m256d accum[lanes];
            for (int b = 0; b < lanes; ++b)
                accum[b] = _mm256_loadu_pd(src + 4 * b);
            const int end = Upper ? n : i;
            for (int j = Upper ? i + 1 : 0; j < end; ++j) {
                const auto v = _mm256_set1_pd(row[j]);
                const double* xj = x + static_cast<std::size_t>(j) * Width;
                for (int b = 0; b < lanes; ++b) {
                    accum[b] = _mm256_fnmadd_pd(v, _mm256_loadu_pd(xj + 4 * b), accum[b]);
                }
            }
            if constexpr (Upper) {
                const auto inv = _mm256_set1_pd(row[i]);
                for (auto& a : accum)
                    a = _mm256_mul_pd(a, inv);
            }
            for (int b = 0; b < lanes; ++b)
                _mm256_storeu_pd(dst + 4 * b, accum[b]);
        };
        int first = 0;
        if constexpr (Width <= 16) {
            // Alternate independent rows so consecutive updates can overlap.
            // Visit columns in the same order within every right-hand side.
            constexpr int group = Width <= 8 ? 4 : 2;
            for (; first + group <= n; first += group) {
                const int i = first;
                __m256d a[group][lanes];
                for (int t = 0; t < group; ++t)
                    for (int b = 0; b < lanes; ++b)
                        a[t][b] = _mm256_loadu_pd(
                            rhs + static_cast<std::size_t>(piv[i + t]) * Width + b * 4);
                for (int j = 0; j < i; ++j) {
                    for (int t = 0; t < group; ++t) {
                        const auto mult =
                            _mm256_set1_pd(LU[static_cast<std::size_t>(i + t) * n + j]);
                        for (int b = 0; b < lanes; ++b)
                            a[t][b] = _mm256_fnmadd_pd(
                                mult,
                                _mm256_loadu_pd(x + static_cast<std::size_t>(j) * Width + b * 4),
                                a[t][b]);
                    }
                }
                for (int t = 0; t < group; ++t) {
                    for (int u = 0; u < t; ++u) {
                        const auto mult =
                            _mm256_set1_pd(LU[static_cast<std::size_t>(i + t) * n + i + u]);
                        for (int b = 0; b < lanes; ++b)
                            a[t][b] = _mm256_fnmadd_pd(mult, a[u][b], a[t][b]);
                    }
                    for (int b = 0; b < lanes; ++b)
                        _mm256_storeu_pd(x + static_cast<std::size_t>(i + t) * Width + b * 4,
                                         a[t][b]);
                }
            }
        }
        for (int i = first; i < n; ++i)
            row_solve.template operator()<false>(i);
        if constexpr (!DeferUpper) {
            for (int i = n - 1; i >= 0; --i)
                row_solve.template operator()<true>(i);
        }
        return;
    }
#endif
    const int B = Width == 0 ? size : Width;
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
        const double inv_diag = row[i];
        for (int b = 0; b < B; ++b) {
            xi[b] *= inv_diag;
        }
    }
}
} // namespace

namespace {
// Original IMEX tiles start at m=0,32,64,... and carry one real
// coefficient for m=0. The order blocks keep an extra lane beside m=0.
inline int imex_vector_end(int first_m, int n) noexcept {
    constexpr int orders = kImexBatchTile / 2;
    const int start = first_m / orders * orders;
    const int active = 2 * std::min(orders, n - start + 1) - (start == 0);
    if (active < 4) return 0;
    return (active & ~3) + (start == 0) - 2 * (first_m - start);
}

#if defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER)
// Alternate two independent U solves to overlap the dependency chains.
// Keep the most recently solved row in registers for column i+1. All
// contributions to a row still arrive in increasing column order.
template <int B>
void back_substitute_pair(int n, const double* const lu[2], double* const out[2]) noexcept {
    constexpr int lanes = B / 4;
    __m256d values[2][lanes]{};
    for (int i = n - 1; i >= 0; --i) {
        const double* rows[2];
        for (int s = 0; s < 2; ++s) {
            rows[s] = lu[s] + static_cast<std::size_t>(i) * n;
            const auto* x = out[s] + static_cast<std::size_t>(i) * B;
            for (int b = 0; b < lanes; ++b) {
                const auto rhs = _mm256_loadu_pd(x + 4 * b);
                if (i + 1 < n)
                    values[s][b] =
                        _mm256_fnmadd_pd(_mm256_set1_pd(rows[s][i + 1]), values[s][b], rhs);
                else
                    values[s][b] = rhs;
            }
        }
#if defined(__clang__)
#pragma clang loop unroll_count(2)
#elif defined(__GNUC__)
#pragma GCC unroll 2
#endif
        for (int j = i + 2; j < n; ++j) {
            for (int s = 0; s < 2; ++s) {
                const auto coeff = _mm256_set1_pd(rows[s][j]);
                const auto* x = out[s] + static_cast<std::size_t>(j) * B;
                for (int b = 0; b < lanes; ++b)
                    values[s][b] =
                        _mm256_fnmadd_pd(coeff, _mm256_loadu_pd(x + 4 * b), values[s][b]);
            }
        }
        for (int s = 0; s < 2; ++s) {
            const auto inv = _mm256_set1_pd(rows[s][i]);
            auto* dst = out[s] + static_cast<std::size_t>(i) * B;
            for (int b = 0; b < lanes; ++b) {
                values[s][b] = _mm256_mul_pd(values[s][b], inv);
                _mm256_storeu_pd(dst + 4 * b, values[s][b]);
            }
        }
    }
}
#endif

// Same Schur elimination and back-substitution as solve_imex_step. All
// columns are already adjacent, so D can be solved directly into its output.
template <int B>
void form_rest_rhs(const detail::RestImexFactors& ctx, int n, const double* OPENLBM_RESTRICT rhs,
                   double* OPENLBM_RESTRICT out, double* OPENLBM_RESTRICT work) noexcept {
    const Grid& grid = ctx.grid;
    const int K = grid.nlev;
    const int field = K * B;
    const int row = (n - 1) * K;
    const double* inv_vor = ctx.inv_vor + row;
    const double* inv_T = ctx.inv_T + row;
    double* temp = out + 2 * field;
    double* pi = out + 3 * field;
    for (int b = 0; b < B; ++b)
        pi[b] = ctx.inv_pi * rhs[3 * field + b];
    double below[B] = {};
    // Form the Schur right-hand side while scaling T, so neither a copy
    // of the divergence input nor another sweep over T is necessary.
    const double scale = -ctx.alpha * grid.lap[n];
    for (int p = K - 1; p >= 0; --p) {
        const int k = grid.top_to_bot[p];
        const auto hydro = make_hydrostatic_level(grid, p, k, ctx.T0[k], scale);
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
        for (int b = 0; b < B; ++b) {
            const int i = k * B + b;
            out[i] = inv_vor[k] * rhs[i];
            temp[i] = inv_T[k] * rhs[2 * field + i];
            work[i] =
                rhs[field + i] + hydro.advance_with_base(hydro.c_pi * pi[b], below[b], temp[i]);
        }
    }
}

template <int B>
void finish_rest_step(const detail::RestImexFactors& ctx, int first_m, int n,
                      double* OPENLBM_RESTRICT out) noexcept {
    const Grid& grid = ctx.grid;
    const int K = grid.nlev;
    const int field = K * B;
    const int row = (n - 1) * K;
    const double* inv_T = ctx.inv_T + row;
    double* div = out + field;
    double* temp = out + 2 * field;
    double* pi = out + 3 * field;
    double column_div[B] = {};
    for (int p = 0; p < K; ++p) {
        const int k = grid.top_to_bot[p];
        for (int b = 0; b < B; ++b)
            column_div[b] += grid.dsigma_tb[p] * div[k * B + b];
    }
    static_assert(kImexBatchTile % B == 0);
    const int vector_end = kClangFma ? imex_vector_end(first_m, n) : B;
    auto recover = [&]<bool Tail>() {
        apply_cgw_tile<B, Tail>(
            grid, B, ctx.T0, div, B, column_div,
            [&](int k, int b, double adiabatic, double vertical_flux) noexcept {
                const double cgw_d = -adiabatic - vertical_flux;
                temp[k * B + b] += (ctx.alpha * inv_T[k]) * cgw_d;
            },
            NoOpLevelCallback{}, vector_end);
    };
    if (vector_end >= B)
        recover.template operator()<false>();
    else
        recover.template operator()<true>();
    for (int b = 0; b < B; ++b)
        pi[b] -= (ctx.alpha * ctx.inv_pi) * column_div[b];
}

// Reuse one scratch row for both Schur right-hand sides. The L
// solutions live in separate output rows, ready for the paired U solve.
template <int B, int Count>
void solve_rest_rows(const detail::RestImexFactors& ctx, int first_m,
                     const detail::RestOrderSolve* jobs, double* work) noexcept {
    const int K = ctx.grid.nlev;
    const double* lu[Count];
    double* div[Count];
#if defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER)
    constexpr bool paired = Count == 2;
#else
    constexpr bool paired = false;
#endif
    for (int s = 0; s < Count; ++s) {
        const auto& job = jobs[s];
        const int row = (job.n - 1) * K;
        lu[s] = ctx.lu + static_cast<std::size_t>(row) * K;
        div[s] = job.out + B * K;
        form_rest_rhs<B>(ctx, job.n, job.rhs, job.out, work);
        solve_tile<B, paired>(K, B, lu[s], ctx.piv + row, work, div[s]);
    }
#if defined(__AVX2__) && defined(__FMA__) && !defined(_MSC_VER)
    if constexpr (paired) back_substitute_pair<B>(K, lu, div);
#endif
    for (int s = 0; s < Count; ++s)
        finish_rest_step<B>(ctx, first_m, jobs[s].n, jobs[s].out);
}

template <int B>
void solve_rest_orders(const detail::RestImexFactors& ctx, int first_m,
                       const detail::RestOrderSolve* jobs, int count, double* work) noexcept {
    if (count == 2)
        solve_rest_rows<B, 2>(ctx, first_m, jobs, work);
    else
        solve_rest_rows<B, 1>(ctx, first_m, jobs, work);
}
} // namespace

void solve_rest_orders_impl(const detail::RestImexFactors& ctx, int B, int first_m,
                            const detail::RestOrderSolve* jobs, int count, double* work) noexcept {
    if (B == 4)
        solve_rest_orders<4>(ctx, first_m, jobs, count, work);
    else if (B == 8)
        solve_rest_orders<8>(ctx, first_m, jobs, count, work);
    else
        solve_rest_orders<16>(ctx, first_m, jobs, count, work);
}

void lu_solve_multi_impl(int n, int B, const double* OPENLBM_RESTRICT LU,
                         const int* OPENLBM_RESTRICT piv, const double* OPENLBM_RESTRICT rhs,
                         double* OPENLBM_RESTRICT x) noexcept {
    // Fixed row strides let the compiler keep a whole row of RHS values
    // in registers across elimination steps. The pivoted fallback
    // can still use arbitrary widths.
#if defined(_MSC_VER) && !defined(__clang__)
    // MSVC can emit the switch's jump table in the executable PE section.
    // Keep the targets in read-only data so the ISA audit can decode every
    // byte of both the baseline and AVX2 sections as instructions.
    static constexpr decltype(&solve_tile<8>) by_width[] = {
        &solve_tile<8>,  &solve_tile<16>, &solve_tile<24>, &solve_tile<32>,
        &solve_tile<40>, &solve_tile<48>, &solve_tile<56>, &solve_tile<64>};
    if (B >= 8 && B <= 64 && B % 8 == 0) return by_width[B / 8 - 1](n, B, LU, piv, rhs, x);
    return solve_tile<0>(n, B, LU, piv, rhs, x);
#else
    switch (B) {
    case 8:
        return solve_tile<8>(n, B, LU, piv, rhs, x);
    case 16:
        return solve_tile<16>(n, B, LU, piv, rhs, x);
    case 24:
        return solve_tile<24>(n, B, LU, piv, rhs, x);
    case 32:
        return solve_tile<32>(n, B, LU, piv, rhs, x);
    case 40:
        return solve_tile<40>(n, B, LU, piv, rhs, x);
    case 48:
        return solve_tile<48>(n, B, LU, piv, rhs, x);
    case 56:
        return solve_tile<56>(n, B, LU, piv, rhs, x);
    case 64:
        return solve_tile<64>(n, B, LU, piv, rhs, x);
    default:
        return solve_tile<0>(n, B, LU, piv, rhs, x);
    }
#endif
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
    apply_cgw_tile<kImexBatchTile, kClangFma>(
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
        },
        ((has_m0 ? 1 : 0) + 2 * npairs) & ~3);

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
