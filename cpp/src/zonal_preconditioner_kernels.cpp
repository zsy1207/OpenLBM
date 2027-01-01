#ifndef OPENLBM_KERNEL_NAMESPACE
#define OPENLBM_KERNEL_NAMESPACE baseline
#endif

#include "baseline_isa_guard.hpp"

#include "zonal_preconditioner_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "damping_floor.hpp"
#include "openlbm/portability.hpp"
#include "split_complex_dense.hpp"

namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE {

namespace {

inline std::size_t usz(int v) noexcept {
    return static_cast<std::size_t>(v);
}

// out[i] += c[0..count) . x[q * stride + i], four sources per sweep, zero groups skipped.
template <typename R>
inline void accumulate_sources(int count, const R* c, const R* x, std::size_t stride, int len,
                               R* OPENLBM_RESTRICT out) noexcept {
    int q = 0;
    for (; q + 4 <= count; q += 4) {
        const R c0 = c[q], c1 = c[q + 1], c2 = c[q + 2], c3 = c[q + 3];
        if (c0 == R(0) && c1 == R(0) && c2 == R(0) && c3 == R(0)) continue;
        const R* OPENLBM_RESTRICT x0 = x + usz(q) * stride;
        const R* OPENLBM_RESTRICT x1 = x0 + stride;
        const R* OPENLBM_RESTRICT x2 = x1 + stride;
        const R* OPENLBM_RESTRICT x3 = x2 + stride;
        for (int i = 0; i < len; ++i) {
            out[i] += c0 * x0[i] + c1 * x1[i] + c2 * x2[i] + c3 * x3[i];
        }
    }
    for (; q < count; ++q) {
        const R cq = c[q];
        if (cq == R(0)) continue;
        const R* OPENLBM_RESTRICT xq = x + usz(q) * stride;
        for (int i = 0; i < len; ++i)
            out[i] += cq * xq[i];
    }
}

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
inline double largest_lane(__m256d v) noexcept {
    const auto halves = _mm_max_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_max_sd(halves, _mm_unpackhi_pd(halves, halves)));
}
#endif

template <int Rows>
void solve_vor_temp_impl(int m, const detail::ZonalApplyKernelContext& ctx, const float* vor_rhs,
                         const float* temp_rhs, float* vor, float* temp, float* tmp) noexcept {
    // In: right-hand sides (vor_rhs, temp_rhs); out: L_vor vor = vor_rhs,
    // L_T temp = temp_rhs - (i c) vor. Input and output buffers must not alias.
    const int Nm = ctx.T - m + 1;
    const std::size_t ld = Rows == 0 ? usz(split_ld(Nm)) : Rows;
    const int len = static_cast<int>(ld);
    for (int k = 0; k < ctx.K; ++k) {
        const std::size_t level = ctx.level_offset[usz(m)] + usz(k) * ld * usz(Nm);
        const std::size_t off = usz(k) * 2 * ld;
        const float* vrhs = vor_rhs + off;
        const float* trhs = temp_rhs + off;
        float* v = vor + off;
        float* t = temp + off;
        split_gemv_assign(len, Nm, ctx.vor_inv + 2 * level, ld, vrhs, vrhs + ld, v, v + ld);

        const float* OPENLBM_RESTRICT c = ctx.vor_to_temp + level;
        // trhs - (i c) v. Visit four columns per pass, maintaining the original
        // order of additions and subtractions for each entry.
        std::copy_n(trhs, 2 * ld, tmp);
        const auto update = [&]<int Columns>(int j) {
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (int i = 0; i < len; ++i) {
                float re = tmp[i], im = tmp[ld + i];
                for (int q = 0; q < Columns; ++q) {
                    const float a = c[usz(j + q) * ld + i];
                    re += a * v[ld + j + q];
                    im -= a * v[j + q];
                }
                tmp[i] = re;
                tmp[ld + i] = im;
            }
        };
        int j = 0;
        for (; j + 4 <= Nm; j += 4)
            update.template operator()<4>(j);
        for (; j < Nm; ++j)
            update.template operator()<1>(j);
        split_gemv_assign(len, Nm, ctx.temp_inv + 2 * level, ld, tmp, tmp + ld, t, t + ld);
    }
}

void solve_vor_temp(int m, const detail::ZonalApplyKernelContext& ctx, const float* vor_rhs,
                    const float* temp_rhs, float* vor, float* temp, float* tmp) noexcept {
    // Keep the leading dimension constant for the short, frequently used orders.
    switch (split_ld(ctx.T - m + 1)) {
    case 8:
        return solve_vor_temp_impl<8>(m, ctx, vor_rhs, temp_rhs, vor, temp, tmp);
    case 16:
        return solve_vor_temp_impl<16>(m, ctx, vor_rhs, temp_rhs, vor, temp, tmp);
    case 24:
        return solve_vor_temp_impl<24>(m, ctx, vor_rhs, temp_rhs, vor, temp, tmp);
    default:
        return solve_vor_temp_impl<0>(m, ctx, vor_rhs, temp_rhs, vor, temp, tmp);
    }
}

} // namespace

void zonal_preconditioner_build_wavenumber(int m, const detail::ZonalBuildKernelContext& ctx,
                                           const detail::ZonalBuildScratchView& sc) {
    const int K = ctx.K;
    const int B = ctx.B;
    const int Nm = ctx.T - m + 1;
    const std::size_t N = usz(Nm);
    const std::size_t ld = usz(split_ld(Nm));
    const std::size_t mat = 2 * ld * N;
    const double md = static_cast<double>(m);
    const int cidx = ctx.grid.complex_idx(m, m);
    const double* cm = ctx.cor_minus + cidx;
    const double* cp = ctx.cor_plus + cidx;
    const double* beta = ctx.cor_beta + cidx;
    const double* lap = ctx.grid.lap.data() + m;
    const double* inv_lap = ctx.grid.inv_lap.data() + m;
    const double* hdiff_T = ctx.hdiff_rate + m;
    const double* hdiff_mom = ctx.hdiff_rate_mom + m;
    const double* G = ctx.grid.hydro_G.data();
    const bool surface_first = ctx.grid.sigma_descending;
    const double* C = ctx.C_gw;

    // ---------------------------------------------------------------------------------
    // Level operators: L_vor^{-1}, L_T^{-1}, and the terms they induce in the div equation
    // ---------------------------------------------------------------------------------
    for (int k = 0; k < K; ++k) {
        const std::size_t lat_off = usz(k) * usz(ctx.grid.nlat);
        ctx.spec.zonal_projection_matrix(m, ctx.omega_z + lat_off, sc.proj_omega);
        ctx.spec.zonal_projection_matrix(m, ctx.beta_eff + lat_off, sc.proj_beta);
        ctx.spec.zonal_projection_matrix(m, ctx.dTdy_eff + lat_off, sc.proj_dTdy);

        const std::size_t level = ctx.level_offset[usz(m)] + usz(k) * ld * N;
        double* inv_v = sc.inv_v;
        double* inv_T = sc.inv_T + usz(k) * mat;

        const auto invert = [&](double rate, bool vorticity, double* inv, float* store) {
            std::fill_n(sc.lu, mat, 0.0);
            for (std::size_t j = 0; j < N; ++j) {
                double* re = sc.lu + 2 * j * ld;
                double* im = re + ld;
                for (std::size_t i = 0; i < N; ++i) {
                    double adv = sc.proj_omega[i * N + j];
                    if (vorticity) adv += sc.proj_beta[i * N + j] * inv_lap[j];
                    im[i] = -md * adv;
                }
                re[j] = detail::safe_neg_diag(rate + (vorticity ? hdiff_mom : hdiff_T)[j]);
            }
            split_lu_factor(Nm, sc.lu, ld, sc.perm);
            split_lu_inverse(Nm, sc.lu, ld, sc.perm, inv, sc.work);
            if (store) {
                for (std::size_t i = 0; i < mat; ++i)
                    store[i] = static_cast<float>(inv[i]);
            }
        };
        invert(ctx.rayleigh_vor[usz(k)], true, inv_v,
               ctx.vor_inv ? ctx.vor_inv + 2 * level : nullptr);
        invert(ctx.newtonian_T[usz(k)], false, inv_T,
               ctx.temp_inv ? ctx.temp_inv + 2 * level : nullptr);

        if (ctx.vor_to_temp) {
            float* vor_to_temp = ctx.vor_to_temp + level;
            for (std::size_t j = 0; j < N; ++j) {
                for (std::size_t i = 0; i < N; ++i) {
                    vor_to_temp[j * ld + i] =
                        static_cast<float>(-md * sc.proj_dTdy[i * N + j] * inv_lap[j]);
                }
                for (std::size_t i = N; i < ld; ++i) {
                    vor_to_temp[j * ld + i] = 0.0f;
                }
            }
        }

        // Response of vor and T to a unit divergence in mode j, driven through the Coriolis
        // source cm(j + 1) in row j + 1 and cp(j - 1) in row j - 1 of the vorticity equation:
        //   coupled = L_vor^{-1} C_vd,   baroc = L_T^{-1} (i c) L_vor^{-1} C_vd.
        double* coupled = sc.coupled;
        std::fill_n(coupled, mat, 0.0);
        for (std::size_t j = 0; j < N; ++j) {
            double* dst = coupled + 2 * j * ld;
            if (j > 0) {
                const double* src = inv_v + 2 * (j - 1) * ld;
                for (std::size_t i = 0; i < 2 * ld; ++i)
                    dst[i] += cp[j - 1] * src[i];
            }
            if (j + 1 < N) {
                const double* src = inv_v + 2 * (j + 1) * ld;
                for (std::size_t i = 0; i < 2 * ld; ++i)
                    dst[i] += cm[j + 1] * src[i];
            }
        }
        double* advect = sc.lu; // (i c) * coupled
        std::fill_n(advect, mat, 0.0);
        for (std::size_t j = 0; j < N; ++j) {
            const double* src = coupled + 2 * j * ld;
            double* re = advect + 2 * j * ld;
            double* im = re + ld;
            for (std::size_t q = 0; q < N; ++q) {
                const double vr = src[q];
                const double vi = src[ld + q];
                const double* c_row = sc.proj_dTdy + q * N; // symmetric projection
                const double scale = -md * inv_lap[q];
                for (std::size_t i = 0; i < N; ++i) {
                    re[i] -= scale * c_row[i] * vi;
                    im[i] += scale * c_row[i] * vr;
                }
            }
        }
        double* baroc = sc.baroc + usz(k) * mat;
        std::fill_n(baroc, mat, 0.0);
        split_gemm(static_cast<int>(ld), Nm, Nm, inv_T, ld, advect, ld, baroc, ld);

        // Divergence equation after eliminating vor: L_div + C_dv L_vor^{-1} C_vd
        double* entry = sc.div_entry + usz(k) * mat;
        std::fill_n(entry, mat, 0.0);
        for (std::size_t j = 0; j < N; ++j) {
            const double* vr = coupled + 2 * j * ld;
            const double* vi = vr + ld;
            double* re = entry + 2 * j * ld;
            double* im = re + ld;
            for (std::size_t i = 0; i < N; ++i) {
                double a = 0.0;
                double b = -md * sc.proj_omega[i * N + j];
                if (i > 0) {
                    a += cm[i] * vr[i - 1];
                    b += cm[i] * vi[i - 1];
                }
                if (i + 1 < N) {
                    a += cp[i] * vr[i + 1];
                    b += cp[i] * vi[i + 1];
                }
                re[i] = a;
                im[i] = b;
            }
            re[j] += detail::safe_neg_diag(ctx.rayleigh_div[usz(k)] + hdiff_mom[j]);
            im[j] += beta[j];
        }
    }
    ctx.spec.zonal_projection_matrix(m, ctx.omega_z_mean, sc.proj_omega);
    const double* mean_adv = sc.proj_omega;

    // (div, pi) coupling block of modes (row i, column j), written with stride-one level index
    // at rows r0.. and columns c0.. of a split complex matrix with leading dimension ldb.
    const auto fill_block = [&](std::size_t i, std::size_t j, double* dst, std::size_t ldb,
                                std::size_t r0, std::size_t c0) {
        for (int l = 0; l < K; ++l) {
            double* re = dst + 2 * (c0 + usz(l)) * ldb + r0;
            double* im = re + ldb;
            const double wr = sc.baroc[usz(l) * mat + 2 * j * ld + i];
            const double wi = sc.baroc[usz(l) * mat + 2 * j * ld + ld + i];
            // For surface-first levels all rows beyond q share G[k,q].
            // Carry their unscaled prefix, rebuilding when G[k,l] changes.
            double prefix_r = 0.0, prefix_i = 0.0;
            for (int k = 0; k < K; ++k) {
                const double* Gk = G + usz(k) * usz(K);
                const bool reuse = surface_first && k > 0 && k != l && k != l + 1;
                double sr = reuse ? prefix_r : Gk[l] * wr;
                double si = reuse ? prefix_i : Gk[l] * wi;
                const auto add = [&](int q) {
                    const double gc = Gk[q] * C[usz(q) * usz(K) + usz(l)];
                    const double* t = sc.inv_T + usz(q) * mat + 2 * j * ld + i;
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 12) && defined(__AVX2__) &&           \
    defined(__FMA__)
                    // GCC evaluates the original q reduction in pairs with rounded products,
                    // then contracts only the final unpaired term. Preserve that rounding.
                    if (q < K - K % 2) {
                        sr += __builtin_assoc_barrier(gc * t[0]);
                        si += __builtin_assoc_barrier(gc * t[ld]);
                        return;
                    }
                    sr = std::fma(gc, t[0], sr);
                    si = std::fma(gc, t[ld], si);
#else
                    sr += gc * t[0];
                    si += gc * t[ld];
#endif
                };
                if (surface_first) {
                    for (int q = reuse ? k - 1 : 0; q < k; ++q)
                        add(q);
                    prefix_r = sr;
                    prefix_i = si;
                    add(k);
                } else {
                    for (int q = k; q < K; ++q)
                        add(q);
                }
                re[k] = lap[i] * sr;
                im[k] = lap[i] * si;
            }
            re[l] += sc.div_entry[usz(l) * mat + 2 * j * ld + i];
            im[l] += sc.div_entry[usz(l) * mat + 2 * j * ld + ld + i];
            re[K] = (i == j) ? -ctx.grid.dsigma[usz(l)] : 0.0;
            im[K] = 0.0;
        }
        double* re = dst + 2 * (c0 + usz(K)) * ldb + r0;
        double* im = re + ldb;
        for (int k = 0; k < K; ++k) {
            re[k] = (i == j) ? -lap[i] * ctx.grid.pressure_r(k) * ctx.T0[usz(k)] : 0.0;
            im[k] = 0.0;
        }
        re[K] = (i == j) ? -ctx.pi_damping : 0.0;
        im[K] = -md * mean_adv[i * N + j];
    };

    // ---------------------------------------------------------------------------------
    // Dense block 1 <= m <= n <= n_schur_, unknowns ordered (level, n), pi last
    // ---------------------------------------------------------------------------------
    const int Ns = (m <= ctx.n_schur) ? ctx.n_schur - m + 1 : 0;
    const int dim = B * Ns;
    const std::size_t lds = usz(split_ld(dim));
    struct ScopedDenseBuffer {
        const detail::ZonalBuildScratchView& sc;
        double* ptr = nullptr;
        void release() noexcept {
            if (ptr != nullptr) {
                sc.release_dense(sc.dense_pool, ptr);
                ptr = nullptr;
            }
        }
        ~ScopedDenseBuffer() { release(); }
    };
    const std::size_t dense_elems = (Ns > 0) ? split_size(dim, dim) : 0;
    ScopedDenseBuffer dense_guard{sc, (Ns > 0) ? sc.acquire_dense(sc.dense_pool, dense_elems)
                                               : nullptr};
    double* dense = dense_guard.ptr;
    if (Ns > 0) {
        for (int l = 0; l < K; ++l) {
            for (int k = 0; k < K; ++k) {
                for (int q = 0; q < K; ++q) {
                    sc.coef[usz(k) * usz(K) + usz(q)] =
                        G[usz(k) * usz(K) + usz(q)] * C[usz(q) * usz(K) + usz(l)];
                }
            }
            for (int j = 0; j < Ns; ++j) {
                double* col = dense + 2 * (usz(l) * usz(Ns) + usz(j)) * lds;
                for (int c = 0; c < 2; ++c) {
                    const std::size_t src = 2 * usz(j) * ld + usz(c) * ld;
                    double* part = col + usz(c) * lds;
                    const double* baroc = sc.baroc + usz(l) * mat + src;
                    // All divergence rows are overwritten below. Initialize only
                    // the pressure rows and padding in the recycled buffer.
                    std::fill(part + usz(K) * usz(Ns), part + lds, 0.0);
                    const double* entry = sc.div_entry + usz(l) * mat + src;
                    const double* inv = sc.inv_T + src;
                    double* prefix = sc.work;
                    for (int k = 0; k < K; ++k) {
                        double* dst = part + usz(k) * usz(Ns);
                        const double g = G[usz(k) * usz(K) + usz(l)];
                        const double* coef = sc.coef + usz(k) * usz(K);
                        const int q = (k / 4) * 4;
                        if (!surface_first || k == l) {
                            const int first = surface_first ? 0 : q;
                            const int end = surface_first ? std::min(K, q + 4) : K;
                            for (int i = 0; i < Ns; ++i)
                                dst[i] = g * baroc[i];
                            accumulate_sources(end - first, coef + first, inv + usz(first) * mat,
                                               mat, Ns, dst);
                        } else {
                            // For surface-first sigma levels, G[k,q] is constant for k>q.
                            // G[k,l] changes at l and l+1. Handle k=l above and
                            // restart just after l. Extend by whole groups of four
                            // to preserve the summation order in accumulate_sources.
                            if (k == 0 || k == l + 1) {
                                for (int i = 0; i < Ns; ++i)
                                    prefix[i] = g * baroc[i];
                                accumulate_sources(q, coef, inv, mat, Ns, prefix);
                            } else if (k == q) {
                                accumulate_sources(4, coef + q - 4, inv + usz(q - 4) * mat, mat, Ns,
                                                   prefix);
                            }
                            std::copy_n(prefix, Ns, dst);
                            accumulate_sources(std::min(4, K - q), coef + q, inv + usz(q) * mat,
                                               mat, Ns, dst);
                        }
                        for (int i = 0; i < Ns; ++i)
                            dst[i] *= lap[i];
                        if (k == l) {
                            for (int i = 0; i < Ns; ++i)
                                dst[i] += entry[i];
                        }
                    }
                }
                col[usz(K) * usz(Ns) + usz(j)] = -ctx.grid.dsigma[usz(l)];
            }
        }
        for (int j = 0; j < Ns; ++j) {
            double* re = dense + 2 * (usz(K) * usz(Ns) + usz(j)) * lds;
            std::fill_n(re, 2 * lds, 0.0);
            double* im = re + lds;
            for (int k = 0; k < K; ++k) {
                re[usz(k) * usz(Ns) + usz(j)] = -lap[j] * ctx.grid.pressure_r(k) * ctx.T0[usz(k)];
            }
            for (int i = 0; i < Ns; ++i) {
                im[usz(K) * usz(Ns) + usz(i)] = -md * mean_adv[usz(i) * N + usz(j)];
            }
            re[usz(K) * usz(Ns) + usz(j)] = -ctx.pi_damping;
        }
    }

    // ---------------------------------------------------------------------------------
    // Tail: eliminate groups from the largest n downwards and fold into the dense block
    // ---------------------------------------------------------------------------------
    const auto store = [&](const double* src, std::size_t off, std::size_t size) {
        for (std::size_t i = 0; i < size; ++i)
            ctx.tail_mat[off + i] = static_cast<float>(src[i]);
    };
    for (int parity = 0; parity < 2; ++parity) {
        const int g0 = ctx.tail_offset[usz(2 * (m - 1) + parity)];
        const int g1 = ctx.tail_offset[usz(2 * (m - 1) + parity + 1)];
        for (int g = g1 - 1; g >= g0; --g) {
            const detail::ZonalPreconditioner::TailBlock& b = ctx.tail[usz(g)];
            const int bdim = b.count * B;
            const std::size_t ldb = usz(split_ld(bdim));
            const auto fill = [&](double* dst, int nrow0, int nrows, int ncol0, int ncols) {
                const std::size_t ldd = usz(split_ld(nrows * B));
                std::fill_n(dst, split_size(nrows * B, ncols * B), 0.0);
                for (int c = 0; c < ncols; ++c) {
                    for (int r = 0; r < nrows; ++r) {
                        fill_block(usz(nrow0 + 2 * r - m), usz(ncol0 + 2 * c - m), dst, ldd,
                                   usz(r * B), usz(c * B));
                    }
                }
            };
            fill(sc.blk_diag, b.n0, b.count, b.n0, b.count);
            if (b.next_count > 0) {
                const int next_dim = b.next_count * B;
                fill(sc.blk_upper, b.n0, b.count, b.n0 + 4, b.next_count);
                // blk_prev_lower holds B_next^{-1} A_next [next_dim x bdim] of the previous pass
                split_gemm(static_cast<int>(ldb), bdim, next_dim, sc.blk_upper, ldb,
                           sc.blk_prev_lower, usz(split_ld(next_dim)), sc.blk_diag, ldb, -1.0);
                store(sc.blk_upper, b.upper, split_size(bdim, next_dim));
            }
            split_lu_factor(bdim, sc.blk_diag, ldb, sc.perm);
            split_lu_inverse(bdim, sc.blk_diag, ldb, sc.perm, sc.blk_tmp, sc.work);
            store(sc.blk_tmp, b.inv, split_size(bdim, bdim));
            if (b.prev_count == 0) continue;

            const int prev_dim = b.prev_count * B;
            const int n_prev = b.n0 - 2 * b.prev_count;
            fill(sc.blk_lower, b.n0, b.count, n_prev, b.prev_count);
            std::fill_n(sc.blk_prev_lower, split_size(bdim, prev_dim), 0.0);
            split_gemm(static_cast<int>(ldb), prev_dim, bdim, sc.blk_tmp, ldb, sc.blk_lower, ldb,
                       sc.blk_prev_lower, ldb);
            store(sc.blk_prev_lower, b.lower, split_size(bdim, prev_dim));
            if (g != g0) continue;

            // First group: the modes below belong to the dense block
            const std::size_t ldp = usz(split_ld(prev_dim));
            fill(sc.blk_seam, n_prev, b.prev_count, b.n0, b.count);
            store(sc.blk_seam, b.seam, split_size(prev_dim, bdim));
            std::fill_n(sc.blk_tmp, split_size(prev_dim, prev_dim), 0.0);
            split_gemm(static_cast<int>(ldp), prev_dim, bdim, sc.blk_seam, ldp, sc.blk_prev_lower,
                       ldb, sc.blk_tmp, ldp);
            for (int c = 0; c < prev_dim; ++c) {
                const std::size_t col = usz(c % B) * usz(Ns) + usz(n_prev + 2 * (c / B) - m);
                for (int r = 0; r < prev_dim; ++r) {
                    const std::size_t row = usz(r % B) * usz(Ns) + usz(n_prev + 2 * (r / B) - m);
                    dense[2 * col * lds + row] -= sc.blk_tmp[2 * usz(c) * ldp + usz(r)];
                    dense[(2 * col + 1) * lds + row] -= sc.blk_tmp[(2 * usz(c) + 1) * ldp + usz(r)];
                }
            }
        }
    }
    if (Ns == 0) return;

    // Row then column equilibration: div [s^-2] and pi [s^-1] rows differ by many orders of
    // magnitude, which would otherwise mislead pivoting and waste single precision.
    std::fill_n(sc.row_scale, usz(dim), 0.0);
    std::fill_n(sc.col_scale, usz(dim), 0.0);
    for (std::size_t j = 0; j < usz(dim); ++j) {
        const double* re = dense + 2 * j * lds;
        const double* im = re + lds;
        for (std::size_t i = 0; i < usz(dim); ++i) {
            sc.row_scale[i] = std::max(sc.row_scale[i], std::max(std::abs(re[i]), std::abs(im[i])));
        }
    }
    for (std::size_t i = 0; i < usz(dim); ++i) {
        sc.row_scale[i] = (sc.row_scale[i] > 0.0) ? 1.0 / sc.row_scale[i] : 1.0;
    }
    float* lu = ctx.schur_lu + ctx.schur[usz(m)].matrix;
    for (std::size_t j = 0; j < usz(dim); ++j) {
        const double* re = dense + 2 * j * lds;
        const double* im = re + lds;
        double peak = 0.0;
        std::size_t r = 0;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
        const auto mask = _mm256_set1_pd(-0.0);
        __m256d pv = _mm256_setzero_pd();
        for (; r + 4 <= usz(dim); r += 4) {
            const auto ar = _mm256_andnot_pd(mask, _mm256_loadu_pd(re + r));
            const auto ai = _mm256_andnot_pd(mask, _mm256_loadu_pd(im + r));
            // The second operand wins on unordered input, matching std::max.
            const auto ab = _mm256_max_pd(ai, ar);
            pv = _mm256_max_pd(_mm256_mul_pd(ab, _mm256_loadu_pd(sc.row_scale + r)), pv);
        }

        peak = largest_lane(pv);
#endif
        for (; r < usz(dim); ++r) {
            peak = std::max(peak, sc.row_scale[r] * std::max(std::abs(re[r]), std::abs(im[r])));
        }
        const double scale = (peak > 0.0) ? 1.0 / peak : 1.0;
        sc.col_scale[j] = scale;
        float* dst = lu + 2 * j * lds;
        for (std::size_t i = 0; i < usz(dim); ++i) {
            dst[i] = static_cast<float>(re[i] * sc.row_scale[i] * scale);
            dst[lds + i] = static_cast<float>(im[i] * sc.row_scale[i] * scale);
        }
        for (std::size_t i = usz(dim); i < lds; ++i) {
            dst[i] = 0.0f;
            dst[lds + i] = 0.0f;
        }
    }
    // Release the transient FP64 dense scratch back to the pool before LU factorization.
    dense_guard.release();
    dense = nullptr;
    const std::size_t scale_off = ctx.schur[usz(m)].scale;
    for (std::size_t i = 0; i < usz(dim); ++i) {
        ctx.schur_row[scale_off + i] = static_cast<float>(sc.row_scale[i]);
        ctx.schur_col[scale_off + i] = static_cast<float>(sc.col_scale[i]);
    }
    split_lu_factor(dim, lu, lds, ctx.schur_perm + scale_off, Ns);
    if (dim >= kSchurMinDimension) {
        // The dense FP64 buffer was returned before factorization. Reuse
        // pool space for lossless packing of the existing float factors.
        static_assert(sizeof(double) == 2 * sizeof(float));
        ScopedDenseBuffer pack_guard{sc, sc.acquire_dense(sc.dense_pool, dense_elems / 2)};
        // Try pairing only where SIMD can unpack it cheaply. The portable
        // solver can still consume a table built by the vector kernel.
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
        const int span = Ns;
#else
        const int span = 0;
#endif
        ctx.schur[usz(m)].paired = pack_schur(dim, lu, lds, pack_guard.ptr, span);
    }
}

void zonal_preconditioner_apply(int m, const detail::ZonalApplyKernelContext& ctx, const double* r,
                                double* z, float* scratch) noexcept {
    const int K = ctx.K;
    const int B = ctx.B;
    const int Nm = ctx.T - m + 1;
    const int ld_i = split_ld(Nm);
    const std::size_t ld = usz(ld_i);
    const std::size_t nmodes = usz(ctx.nmodes);
    const std::size_t field = usz(K) * nmodes;
    const std::size_t ridx = usz(ctx.ridx);
    const float* cm = ctx.cor_minus + ctx.cidx;
    const float* cp = ctx.cor_plus + ctx.cidx;
    const float* lap = ctx.lap + m;

    float* cursor = scratch;
    const auto take = [&cursor](std::size_t n) noexcept {
        float* p = cursor;
        cursor += n;
        return p;
    };
    float* vor = take(usz(K) * 2 * ld);
    float* temp = take(usz(K) * 2 * ld);
    float* rhs_vor = take(usz(K) * 2 * ld);
    float* rhs_temp = take(usz(K) * 2 * ld);
    float* div = take(usz(K) * 2 * ld);
    float* pi = take(2 * ld);
    float* tmp = take(2 * ld);

    // Narrow r / 2^e with 2^e close to max|r|, so that the magnitude of r does not matter
    double peak = 0.0;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    __m256d pv = _mm256_setzero_pd();
#endif
    for (int fld = 0; fld <= 3 * K; ++fld) {
        const double* src = r + usz(fld) * nmodes + ridx;
        int i = 0;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
        // Keep the old maximum in the second operand to ignore NaNs as std::max does.
        for (; i + 4 <= 2 * Nm; i += 4)
            pv = _mm256_max_pd(_mm256_andnot_pd(_mm256_set1_pd(-0.), _mm256_loadu_pd(src + i)), pv);
#endif
        for (; i < 2 * Nm; ++i)
            peak = std::max(peak, std::abs(src[i]));
    }
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
    peak = std::max(peak, largest_lane(pv));
#endif
    int exponent = 0;
    if (std::isfinite(peak)) std::frexp(peak, &exponent);
    exponent = std::clamp(exponent, -1000, 1000);
    const double shrink = std::ldexp(1.0, -exponent);
    const double grow = std::ldexp(1.0, exponent);

    const auto load = [&](const double* src, float* dst) noexcept {
        for (int i = 0; i < Nm; ++i) {
            dst[i] = static_cast<float>(src[2 * i] * shrink);
            dst[ld_i + i] = static_cast<float>(src[2 * i + 1] * shrink);
        }
        for (int i = Nm; i < ld_i; ++i)
            dst[i] = dst[ld_i + i] = 0.0f;
    };
    const auto save = [&](const float* src, double* dst) noexcept {
        for (int i = 0; i < Nm; ++i) {
            dst[2 * i] = grow * src[i];
            dst[2 * i + 1] = grow * src[ld_i + i];
        }
    };
    for (int k = 0; k < K; ++k) {
        const std::size_t off = usz(k) * nmodes + ridx;
        load(r + off, rhs_vor + usz(k) * 2 * ld);
        load(r + field + off, div + usz(k) * 2 * ld);
        load(r + 2 * field + off, rhs_temp + usz(k) * 2 * ld);
    }
    load(r + 3 * field + ridx, pi);

    // 1. Eliminate vor and T from the divergence equation
    solve_vor_temp(m, ctx, rhs_vor, rhs_temp, vor, temp, tmp);
    for (int k = 0; k < K; ++k) {
        std::fill_n(tmp, 2 * ld, 0.0f);
        accumulate_sources(K, ctx.hydro_G + usz(k) * usz(K), temp, 2 * ld, 2 * ld_i, tmp);
        for (int c = 0; c < 2; ++c) {
            const std::size_t part = usz(c) * ld;
            const float* OPENLBM_RESTRICT v = vor + usz(k) * 2 * ld + part;
            float* OPENLBM_RESTRICT d = div + usz(k) * 2 * ld + part;
            for (int i = 0; i < Nm; ++i)
                d[i] += lap[i] * tmp[part + i];
            for (int i = 1; i < Nm; ++i)
                d[i] -= cm[i] * v[i - 1];
            for (int i = 0; i + 1 < Nm; ++i)
                d[i] -= cp[i] * v[i + 1];
        }
    }

    // 2. Solve for (div, pi): tail elimination, dense block, tail back-substitution
    const std::size_t group = 2 * usz(split_ld(2 * B));
    float* tail_vec = take(usz(2 * (ctx.T / 4 + 2)) * group);
    float* gwork = take(2 * group);
    const auto gather = [&](int n0, int count, float* dst, std::size_t ldg) noexcept {
        std::fill_n(dst, 2 * ldg, 0.0f);
        for (int a = 0; a < count; ++a) {
            const std::size_t i = usz(n0 + 2 * a - m);
            for (int k = 0; k < K; ++k) {
                dst[usz(a * B + k)] = div[usz(k) * 2 * ld + i];
                dst[ldg + usz(a * B + k)] = div[(usz(k) * 2 + 1) * ld + i];
            }
            dst[usz(a * B + K)] = pi[i];
            dst[ldg + usz(a * B + K)] = pi[ld + i];
        }
    };
    const auto scatter = [&](int n0, int count, const float* src, std::size_t ldg) noexcept {
        for (int a = 0; a < count; ++a) {
            const std::size_t i = usz(n0 + 2 * a - m);
            for (int k = 0; k < K; ++k) {
                div[usz(k) * 2 * ld + i] = src[usz(a * B + k)];
                div[(usz(k) * 2 + 1) * ld + i] = src[ldg + usz(a * B + k)];
            }
            pi[i] = src[usz(a * B + K)];
            pi[ld + i] = src[ldg + usz(a * B + K)];
        }
    };
    for (int parity = 0; parity < 2; ++parity) {
        const int g0 = ctx.tail_offset[usz(2 * (m - 1) + parity)];
        const int g1 = ctx.tail_offset[usz(2 * (m - 1) + parity + 1)];
        float* y = tail_vec + usz(parity * (ctx.T / 4 + 2)) * group;
        for (int g = g1 - 1; g >= g0; --g) {
            const detail::ZonalPreconditioner::TailBlock& b = ctx.tail[usz(g)];
            const int bdim = b.count * B;
            const int rows = split_ld(bdim);
            const std::size_t ldb = usz(rows);
            float* yg = y + usz(g - g0) * group;
            gather(b.n0, b.count, gwork, ldb);
            if (b.next_count > 0) {
                const std::size_t ldn = usz(split_ld(b.next_count * B));
                split_gemv(rows, b.next_count * B, ctx.tail_mat + b.upper, ldb, yg + group,
                           yg + group + ldn, gwork, gwork + ldb, -1.0f);
            }
            std::fill_n(yg, 2 * ldb, 0.0f);
            split_gemv(rows, bdim, ctx.tail_mat + b.inv, ldb, gwork, gwork + ldb, yg, yg + ldb);
            if (g == g0 && b.prev_count > 0) {
                const int prows = split_ld(b.prev_count * B);
                const std::size_t ldp = usz(prows);
                const int n_prev = b.n0 - 2 * b.prev_count;
                gather(n_prev, b.prev_count, gwork, ldp);
                split_gemv(prows, bdim, ctx.tail_mat + b.seam, ldp, yg, yg + ldb, gwork,
                           gwork + ldp, -1.0f);
                scatter(n_prev, b.prev_count, gwork, ldp);
            }
        }
    }
    if (m <= ctx.n_schur) {
        const int Ns = ctx.n_schur - m + 1;
        const int dim = B * Ns;
        const std::size_t lds = usz(split_ld(dim));
        const float* row = ctx.schur_row + ctx.schur[usz(m)].scale;
        const float* col = ctx.schur_col + ctx.schur[usz(m)].scale;
        float* x = take(2 * lds);
        float* work = take(2 * lds);
        for (int c = 0; c < 2; ++c) {
            float* part = x + usz(c) * lds;
            for (int v = 0; v < B; ++v) {
                const float* src = ((v < K) ? div + usz(v) * 2 * ld : pi) + usz(c) * ld;
                for (int i = 0; i < Ns; ++i)
                    part[v * Ns + i] = row[v * Ns + i] * src[i];
            }
        }
        const float* lu = ctx.schur_lu + ctx.schur[usz(m)].matrix;
        const int* perm = ctx.schur_perm + ctx.schur[usz(m)].scale;
        if (dim >= kSchurMinDimension)
            split_lu_solve<true>(dim, lu, lds, perm, x, x + lds, work, work + lds,
                                 ctx.schur[usz(m)].paired ? Ns : 0);
        else
            split_lu_solve(dim, lu, lds, perm, x, x + lds, work, work + lds);
        for (int c = 0; c < 2; ++c) {
            const float* part = x + usz(c) * lds;
            for (int v = 0; v < B; ++v) {
                float* dst = ((v < K) ? div + usz(v) * 2 * ld : pi) + usz(c) * ld;
                for (int i = 0; i < Ns; ++i)
                    dst[i] = col[v * Ns + i] * part[v * Ns + i];
            }
        }
    }
    for (int parity = 0; parity < 2; ++parity) {
        const int g0 = ctx.tail_offset[usz(2 * (m - 1) + parity)];
        const int g1 = ctx.tail_offset[usz(2 * (m - 1) + parity + 1)];
        float* y = tail_vec + usz(parity * (ctx.T / 4 + 2)) * group;
        for (int g = g0; g < g1; ++g) {
            const detail::ZonalPreconditioner::TailBlock& b = ctx.tail[usz(g)];
            const int rows = split_ld(b.count * B);
            const std::size_t ldb = usz(rows);
            float* yg = y + usz(g - g0) * group;
            if (b.prev_count > 0) {
                const std::size_t ldp = usz(split_ld(b.prev_count * B));
                gather(b.n0 - 2 * b.prev_count, b.prev_count, gwork, ldp);
                split_gemv(rows, b.prev_count * B, ctx.tail_mat + b.lower, ldb, gwork, gwork + ldp,
                           yg, yg + ldb, -1.0f);
            }
            scatter(b.n0, b.count, yg, ldb);
        }
    }

    // 3. Recover vor and T from the solved divergence
    for (int k = 0; k < K; ++k) {
        const std::size_t lev = usz(k) * 2 * ld;
        std::fill_n(tmp, 2 * ld, 0.0f);
        accumulate_sources(K, ctx.C_gw + usz(k) * usz(K), div, 2 * ld, 2 * ld_i, tmp);
        for (int c = 0; c < 2; ++c) {
            const std::size_t part = usz(c) * ld;
            const float* OPENLBM_RESTRICT d = div + lev + part;
            float* OPENLBM_RESTRICT rt = rhs_temp + lev + part;
            float* OPENLBM_RESTRICT rv = rhs_vor + lev + part;
            for (int i = 0; i < ld_i; ++i)
                rt[i] -= tmp[part + i];
            for (int i = 1; i < Nm; ++i)
                rv[i] += cm[i] * d[i - 1];
            for (int i = 0; i + 1 < Nm; ++i)
                rv[i] += cp[i] * d[i + 1];
        }
    }
    solve_vor_temp(m, ctx, rhs_vor, rhs_temp, vor, temp, tmp);

    for (int k = 0; k < K; ++k) {
        const std::size_t off = usz(k) * nmodes + ridx;
        save(vor + usz(k) * 2 * ld, z + off);
        save(div + usz(k) * 2 * ld, z + field + off);
        save(temp + usz(k) * 2 * ld, z + 2 * field + off);
    }
    save(pi, z + 3 * field + ridx);
}

} // namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE
