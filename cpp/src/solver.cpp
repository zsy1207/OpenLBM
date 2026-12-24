#include "openlbm/solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm {

namespace {

inline double dot(const double* __restrict__ a, const double* __restrict__ b, std::size_t n) noexcept {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

inline double norm2(const double* a, std::size_t n) noexcept {
    return std::sqrt(dot(a, a, n));
}

inline void axpy(double alpha, const double* __restrict__ x, double* __restrict__ y, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

// Bit-deterministic OpenMP-parallel CGS2 with DGKS selective reorthogonalization.
// Parallelizes dot products across basis index i and tiled updates across vector chunks,
// preserving exact sequential FP accumulation order for 1-vs-N thread bit-determinism.
double cgs2_orthogonalize(
    const std::vector<std::vector<double>>& V,
    int j,
    std::vector<double>& w,
    double* __restrict__ h_col,
    double* __restrict__ dh_tmp,
    std::size_t N
) noexcept {
    constexpr std::size_t BLK = 256;
    const std::size_t nblk = (N + BLK - 1) / BLK;
    double* __restrict__ wp = w.data();
    const double w_norm0 = norm2(wp, N);

    #pragma omp parallel if (j >= 3)
    {
        // Pass 1: h_col[i] = V[i]^T w
        #pragma omp for schedule(static)
        for (int i = 0; i <= j; ++i) {
            h_col[i] = dot(wp, V[static_cast<std::size_t>(i)].data(), N);
        }
        // Pass 1 update: w -= sum_{i=0}^j h_col[i] * V[i]
        #pragma omp for schedule(static)
        for (std::size_t blk = 0; blk < nblk; ++blk) {
            const std::size_t b = blk * BLK;
            const std::size_t len = std::min(BLK, N - b);
            double* __restrict__ wb = wp + b;
            for (int i = 0; i <= j; ++i) {
                const double hi = h_col[i];
                const double* __restrict__ vi = V[static_cast<std::size_t>(i)].data() + b;
                for (std::size_t t = 0; t < len; ++t) {
                    wb[t] -= hi * vi[t];
                }
            }
        }
    }

    double w_norm1 = norm2(wp, N);
    // DGKS criterion: reorthogonalize only when significant cancellation occurred
    if (w_norm1 < 0.7 * w_norm0) {
        #pragma omp parallel if (j >= 3)
        {
            #pragma omp for schedule(static)
            for (int i = 0; i <= j; ++i) {
                const double dh = dot(wp, V[static_cast<std::size_t>(i)].data(), N);
                dh_tmp[i] = dh;
                h_col[i] += dh;
            }
            #pragma omp for schedule(static)
            for (std::size_t blk = 0; blk < nblk; ++blk) {
                const std::size_t b = blk * BLK;
                const std::size_t len = std::min(BLK, N - b);
                double* __restrict__ wb = wp + b;
                for (int i = 0; i <= j; ++i) {
                    const double dhi = dh_tmp[i];
                    const double* __restrict__ vi = V[static_cast<std::size_t>(i)].data() + b;
                    for (std::size_t t = 0; t < len; ++t) {
                        wb[t] -= dhi * vi[t];
                    }
                }
            }
        }
        w_norm1 = norm2(wp, N);
    }
    return w_norm1;
}

// Physical nondimensionalization weights D_L for Krylov inner products and
// energy-scaled convergence norms: balances vor/div [s^-2], T [K s^-1], and
// pi [s^-1] equations to O(1) dry-energy units.
// Orientation-independent: dsigma[k] and T_ref[k] follow each physical sigma level,
// and the surface-pressure sound-speed scale c_ref = sqrt(R * T_ref(sigma_max))
// uses the lowest (largest-sigma) model level g.bot_to_top[0] regardless of
// whether sigma is stored surface-to-top or top-to-bottom.
struct EquationScale {
    std::vector<double> w;
    std::vector<double> inv_w;

    explicit EquationScale(const Grid& g, const LinearOperator& op)
        : w(static_cast<std::size_t>(g.state_size), 1.0),
          inv_w(static_cast<std::size_t>(g.state_size), 1.0) {
        const int K = g.nlev;
        const int T = g.T;
        const int nm = g.nmodes;
        const BasicState* bs = op.basic_state();

        std::vector<double> T_ref(static_cast<std::size_t>(K), 250.0);
        if (bs && bs->T0.size() == static_cast<std::size_t>(K)) {
            for (int k = 0; k < K; ++k) {
                T_ref[k] = std::max(bs->T0[k], 100.0);
            }
        }
        const int k_sfc = g.bot_to_top.empty() ? 0 : g.bot_to_top[0];
        const double c_ref = std::sqrt(g.r_gas * T_ref[static_cast<std::size_t>(k_sfc)]);  // ~287 m/s at surface

        for (int m = 0; m <= T; ++m) {
            const int ncomp = (m == 0) ? 1 : 2;
            const double m_wt = (m == 0) ? 1.0 : std::sqrt(2.0);
            for (int n = m; n <= T; ++n) {
                const int ridx0 = g.real_idx(m, n);
                const double inv_kn = (n >= 1)
                    ? (g.radius / std::sqrt(g.n_np1[n]))
                    : g.radius;
                for (int c = 0; c < ncomp; ++c) {
                    const int idx = ridx0 + c;
                    for (int k = 0; k < K; ++k) {
                        const double ds_wt = std::sqrt(std::max(g.dsigma[k], 1e-6));
                        const double w_mom = m_wt * ds_wt * inv_kn;
                        const double w_T = m_wt * ds_wt * std::sqrt(g.cp / T_ref[k]);
                        const std::size_t ov = static_cast<std::size_t>(k) * nm + idx;
                        const std::size_t od = static_cast<std::size_t>(K + k) * nm + idx;
                        const std::size_t ot = static_cast<std::size_t>(2 * K + k) * nm + idx;
                        w[ov] = w_mom;
                        inv_w[ov] = 1.0 / w_mom;
                        w[od] = w_mom;
                        inv_w[od] = 1.0 / w_mom;
                        w[ot] = w_T;
                        inv_w[ot] = 1.0 / w_T;
                    }
                    const double w_pi = m_wt * c_ref;
                    const std::size_t opi = static_cast<std::size_t>(3 * K) * nm + idx;
                    w[opi] = w_pi;
                    inv_w[opi] = 1.0 / w_pi;
                }
            }
        }
    }

    void scale(const double* __restrict__ in, double* __restrict__ out, std::size_t N) const noexcept {
        const double* __restrict__ wp = w.data();
        for (std::size_t i = 0; i < N; ++i) out[i] = in[i] * wp[i];
    }

    void unscale(const double* __restrict__ in, double* __restrict__ out, std::size_t N) const noexcept {
        const double* __restrict__ iwp = inv_w.data();
        for (std::size_t i = 0; i < N; ++i) out[i] = in[i] * iwp[i];
    }
};

}  // namespace

void solve_gmres(
    const Grid& grid,
    const LinearOperator& op,
    const double* f_spec,
    double* x_spec,
    double tol,
    int max_iter,
    int restart,
    OpenLBMSolveInfo* info,
    int residual_norm
) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t N = static_cast<std::size_t>(grid.state_size);

    if (!std::isfinite(tol)) {
        throw std::invalid_argument("solve_gmres: tol must be finite");
    }
    if (residual_norm != OPENLBM_NORM_ENERGY_SCALED && residual_norm != OPENLBM_NORM_UNSCALED) {
        throw std::invalid_argument("solve_gmres: invalid residual_norm");
    }
    const bool use_unscaled = (residual_norm == OPENLBM_NORM_UNSCALED);
    if (tol <= 0.0) tol = 1e-8;
    if (max_iter <= 0) max_iter = 200;
    if (restart <= 0) restart = 30;
    restart = std::min(restart, max_iter);

    std::fill(x_spec, x_spec + N, 0.0);

    // Solve D_L * L(x) = D_L * b where b = -f, with right preconditioner M^{-1} D_L^{-1}
    const EquationScale eq(grid, op);
    std::vector<double> b(N);
    std::vector<double> b_sc(N);
    for (std::size_t i = 0; i < N; ++i) b[i] = -f_spec[i];
    const double b_norm = norm2(b.data(), N);
    eq.scale(b.data(), b_sc.data(), N);
    const double b_sc_norm = norm2(b_sc.data(), N);

    if (b_norm == 0.0 || b_sc_norm == 0.0) {
        if (info) {
            info->converged = 1;
            info->iterations = 0;
            info->matvecs = 0;
            info->rel_residual = 0.0;
            info->abs_residual = 0.0;
            info->elapsed_sec = 0.0;
        }
        return;
    }

    const double outer_trigger_tol = use_unscaled ? (tol * 0.1) : tol;
    const double inner_trigger_tol = use_unscaled ? (tol * 0.05) : tol;

    const int m_init = restart;
    // Memory-bounded maximum subspace for stagnation-aware lazy Arnoldi continuation
    // (~640 MiB cap for V; vectors are allocated lazily only when actually needed).
    const std::size_t vec_bytes = std::max<std::size_t>(1, N * sizeof(double));
    const int m_mem_cap = static_cast<int>((640ULL << 20) / vec_bytes);
    const int m_cap = std::min(max_iter, std::max(m_init, m_mem_cap));

    // LGMRES(m, k_aug): augment restarted GMRES with up to k_aug recent error approximations
    // (Baker, Jessup & Manteuffel 2005).
    const int k_aug = (m_init >= 10) ? std::min(8, m_init / 5) : 0;
    std::vector<double> r(N);
    std::vector<double> r_prev(N);
    std::vector<double> z(N);
    std::vector<double> dx(N);
    std::vector<double> u_tmp(N);
    std::vector<double> w(N);

    // Lazily allocated Arnoldi basis V[0..m_cur] (zero realloc copy spikes, minimal RSS)
    std::vector<std::vector<double>> V;
    auto ensure_V = [&](int idx) -> std::vector<double>& {
        const std::size_t u = static_cast<std::size_t>(idx);
        if (V.size() <= u) V.resize(u + 1);
        if (V[u].size() != N) V[u].resize(N);
        return V[u];
    };

    std::vector<std::vector<double>> Z_aug;
    std::vector<std::vector<double>> W_aug;
    int n_aug = 0;

    // Column-major Hessenberg H[j] has length j + 2
    std::vector<std::vector<double>> H;
    std::vector<double> cs;
    std::vector<double> sn;
    std::vector<double> g;
    std::vector<double> y_sol;
    std::vector<double> dh_tmp;

    int total_iter = 0;
    int matvecs = 0;
    int converged = 0;
    bool has_fresh_r = false;
    double abs_res = use_unscaled ? b_norm : b_sc_norm;
    double rel_res = 1.0;

    while (total_iter < max_iter && !converged) {
        if (total_iter == 0) {
            std::copy(b_sc.begin(), b_sc.end(), r.begin());
        } else if (!has_fresh_r) {
            op.apply(x_spec, w.data());
            ++matvecs;
            for (std::size_t i = 0; i < N; ++i) u_tmp[i] = b[i] - w[i];
            if (use_unscaled) {
                abs_res = norm2(u_tmp.data(), N);
                rel_res = abs_res / b_norm;
                if (rel_res <= tol) {
                    converged = 1;
                    break;
                }
                eq.scale(u_tmp.data(), r.data(), N);
            } else {
                eq.scale(u_tmp.data(), r.data(), N);
                abs_res = norm2(r.data(), N);
                rel_res = abs_res / b_sc_norm;
                if (rel_res <= tol) {
                    converged = 1;
                    break;
                }
            }
        }
        has_fresh_r = false;

        double beta = norm2(r.data(), N);
        if (beta / b_sc_norm <= outer_trigger_tol) {
            op.apply(x_spec, w.data());
            ++matvecs;
            for (std::size_t i = 0; i < N; ++i) u_tmp[i] = b[i] - w[i];
            if (use_unscaled) {
                abs_res = norm2(u_tmp.data(), N);
                rel_res = abs_res / b_norm;
                if (rel_res <= tol) {
                    converged = 1;
                    break;
                }
                eq.scale(u_tmp.data(), r.data(), N);
                beta = norm2(r.data(), N);
            } else {
                eq.scale(u_tmp.data(), r.data(), N);
                abs_res = norm2(r.data(), N);
                rel_res = abs_res / b_sc_norm;
                if (rel_res <= tol) {
                    converged = 1;
                    break;
                }
                beta = abs_res;
            }
        }

        std::copy(r.begin(), r.end(), r_prev.begin());
        const double inv_beta = 1.0 / beta;
        auto& v0 = ensure_V(0);
        for (std::size_t i = 0; i < N; ++i) v0[i] = r[i] * inv_beta;

        int m_cur = m_init;
        int m_arnoldi = std::max(1, m_cur - n_aug);
        bool continuing = false;

        H.clear();
        cs.clear();
        sn.clear();
        g.assign(1, beta);

        int j = 0;
        while (j < m_cur && total_iter < max_iter) {
            if (j < m_arnoldi) {
                const double* vj = V[static_cast<std::size_t>(j)].data();
                eq.unscale(vj, u_tmp.data(), N);
                op.apply_preconditioner(u_tmp.data(), z.data());
                op.apply(z.data(), u_tmp.data());
                eq.scale(u_tmp.data(), w.data(), N);
                ++matvecs;
                ++total_iter;
            } else {
                const int p = j - m_arnoldi;
                const double* wp = W_aug[static_cast<std::size_t>(p)].data();
                std::copy(wp, wp + N, w.begin());
            }

            H.emplace_back(static_cast<std::size_t>(j + 2), 0.0);
            double* h_col = H[static_cast<std::size_t>(j)].data();
            if (static_cast<int>(dh_tmp.size()) <= j) {
                dh_tmp.resize(static_cast<std::size_t>(j + 1), 0.0);
            }

            const double h_next = cgs2_orthogonalize(V, j, w, h_col, dh_tmp.data(), N);
            h_col[j + 1] = h_next;
            if (h_next > 1e-300) {
                auto& vnext = ensure_V(j + 1);
                const double inv_h = 1.0 / h_next;
                for (std::size_t i = 0; i < N; ++i) vnext[i] = w[i] * inv_h;
            } else {
                auto& vnext = ensure_V(j + 1);
                std::fill(vnext.begin(), vnext.end(), 0.0);
            }

            // Apply previous Givens rotations to column j of H
            for (int i = 0; i < j; ++i) {
                const double h1 = h_col[i];
                const double h2 = h_col[i + 1];
                h_col[i] = cs[i] * h1 + sn[i] * h2;
                h_col[i + 1] = -sn[i] * h1 + cs[i] * h2;
            }

            // Compute new Givens rotation
            const double hj = h_col[j];
            const double hj1 = h_col[j + 1];
            const double denom = std::hypot(hj, hj1);
            double cj = 1.0, sj = 0.0;
            if (denom > 0.0) {
                cj = hj / denom;
                sj = hj1 / denom;
            }
            cs.push_back(cj);
            sn.push_back(sj);
            h_col[j] = cj * hj + sj * hj1;
            h_col[j + 1] = 0.0;

            const double gj = g[static_cast<std::size_t>(j)];
            g[static_cast<std::size_t>(j)] = cj * gj;
            g.push_back(-sj * gj);

            ++j;
            if (std::abs(g[static_cast<std::size_t>(j)]) / b_sc_norm <= inner_trigger_tol) {
                break;
            }

            // Stagnation-aware lazy Arnoldi continuation:
            // If the first m_arnoldi steps did not reduce the residual strongly (<= 0.02x),
            // promote to full-subspace continuation up to m_cap instead of discarding V
            // right before/during superlinear convergence.
            if (j == m_arnoldi && total_iter < max_iter && m_cur < m_cap) {
                const double cur_res = std::abs(g[static_cast<std::size_t>(j)]);
                if (continuing || cur_res > 0.02 * beta) {
                    continuing = true;
                    const int step_grow = std::min(m_init, m_cap - m_cur);
                    m_cur += step_grow;
                    m_arnoldi += step_grow;
                }
            }
        }

        // Back-substitution for upper-triangular H[0..j-1][0..j-1] y = g[0..j-1]
        y_sol.assign(static_cast<std::size_t>(j), 0.0);
        for (int i = j - 1; i >= 0; --i) {
            double s = g[static_cast<std::size_t>(i)];
            for (int k = i + 1; k < j; ++k) {
                s -= H[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] * y_sol[static_cast<std::size_t>(k)];
            }
            const double diag = H[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)];
            y_sol[static_cast<std::size_t>(i)] = (std::abs(diag) > 1e-300) ? (s / diag) : 0.0;
        }

        // Accumulate dx = M^{-1} D_L^{-1} (V[:, 0..j_arn-1] * y) + sum_p y[m_arn+p] * Z_aug[p]
        const int j_arn = std::min(j, m_arnoldi);
        std::fill(w.begin(), w.end(), 0.0);
        {
            constexpr std::size_t BLK = 256;
            const std::size_t nblk = (N + BLK - 1) / BLK;
            double* __restrict__ wp = w.data();
            #pragma omp parallel for schedule(static) if (j_arn >= 4)
            for (std::size_t blk = 0; blk < nblk; ++blk) {
                const std::size_t b = blk * BLK;
                const std::size_t len = std::min(BLK, N - b);
                double* __restrict__ wb = wp + b;
                for (int i = 0; i < j_arn; ++i) {
                    const double yi = y_sol[static_cast<std::size_t>(i)];
                    const double* __restrict__ vi = V[static_cast<std::size_t>(i)].data() + b;
                    for (std::size_t t = 0; t < len; ++t) {
                        wb[t] += yi * vi[t];
                    }
                }
            }
        }
        eq.unscale(w.data(), u_tmp.data(), N);
        op.apply_preconditioner(u_tmp.data(), dx.data());
        for (int i = m_arnoldi; i < j; ++i) {
            const int p = i - m_arnoldi;
            axpy(y_sol[static_cast<std::size_t>(i)], Z_aug[static_cast<std::size_t>(p)].data(), dx.data(), N);
        }
        axpy(1.0, dx.data(), x_spec, N);

        // Update LGMRES augmentation history (z_new = dx, w_new = D_L * L(dx))
        if (k_aug > 0 && total_iter < max_iter) {
            const double dx_norm = norm2(dx.data(), N);
            if (dx_norm > 1e-300) {
                const double inv_dx = 1.0 / dx_norm;
                op.apply(x_spec, w.data());
                ++matvecs;
                for (std::size_t i = 0; i < N; ++i) u_tmp[i] = b[i] - w[i];
                if (use_unscaled) {
                    abs_res = norm2(u_tmp.data(), N);
                    rel_res = abs_res / b_norm;
                    if (rel_res <= tol) {
                        converged = 1;
                        break;
                    }
                    eq.scale(u_tmp.data(), r.data(), N);
                } else {
                    eq.scale(u_tmp.data(), r.data(), N);
                    abs_res = norm2(r.data(), N);
                    rel_res = abs_res / b_sc_norm;
                    if (rel_res <= tol) {
                        converged = 1;
                        break;
                    }
                }

                if (n_aug == k_aug) {
                    std::rotate(Z_aug.begin(), Z_aug.begin() + 1, Z_aug.end());
                    std::rotate(W_aug.begin(), W_aug.begin() + 1, W_aug.end());
                    --n_aug;
                }
                if (static_cast<int>(Z_aug.size()) <= n_aug) {
                    Z_aug.emplace_back(N);
                    W_aug.emplace_back(N);
                }
                double* zslot = Z_aug[static_cast<std::size_t>(n_aug)].data();
                double* wslot = W_aug[static_cast<std::size_t>(n_aug)].data();
                for (std::size_t i = 0; i < N; ++i) {
                    zslot[i] = dx[i] * inv_dx;
                    wslot[i] = (r_prev[i] - r[i]) * inv_dx;
                }
                ++n_aug;
                has_fresh_r = true;
            }
        }
    }

    // Final true residual check in the selected norm
    if (!converged) {
        op.apply(x_spec, w.data());
        ++matvecs;
        for (std::size_t i = 0; i < N; ++i) u_tmp[i] = b[i] - w[i];
        if (use_unscaled) {
            abs_res = norm2(u_tmp.data(), N);
            rel_res = abs_res / b_norm;
        } else {
            eq.scale(u_tmp.data(), r.data(), N);
            abs_res = norm2(r.data(), N);
            rel_res = abs_res / b_sc_norm;
        }
        if (rel_res <= tol) converged = 1;
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (info) {
        info->converged = converged;
        info->iterations = total_iter;
        info->matvecs = matvecs;
        info->rel_residual = rel_res;
        info->abs_residual = abs_res;
        info->elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    }
}

void solve_bicgstab(
    const Grid& grid,
    const LinearOperator& op,
    const double* f_spec,
    double* x_spec,
    double tol,
    int max_iter,
    OpenLBMSolveInfo* info,
    int residual_norm
) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t N = static_cast<std::size_t>(grid.state_size);

    if (!std::isfinite(tol)) {
        throw std::invalid_argument("solve_bicgstab: tol must be finite");
    }
    if (residual_norm != OPENLBM_NORM_ENERGY_SCALED && residual_norm != OPENLBM_NORM_UNSCALED) {
        throw std::invalid_argument("solve_bicgstab: invalid residual_norm");
    }
    const bool use_unscaled = (residual_norm == OPENLBM_NORM_UNSCALED);
    if (tol <= 0.0) tol = 1e-8;
    if (max_iter <= 0) max_iter = 200;

    std::fill(x_spec, x_spec + N, 0.0);
    const EquationScale eq(grid, op);
    std::vector<double> b(N);
    std::vector<double> b_sc(N);
    for (std::size_t i = 0; i < N; ++i) b[i] = -f_spec[i];
    const double b_norm = norm2(b.data(), N);
    eq.scale(b.data(), b_sc.data(), N);
    const double b_sc_norm = norm2(b_sc.data(), N);

    if (b_norm == 0.0 || b_sc_norm == 0.0) {
        if (info) {
            info->converged = 1;
            info->iterations = 0;
            info->matvecs = 0;
            info->rel_residual = 0.0;
            info->abs_residual = 0.0;
            info->elapsed_sec = 0.0;
        }
        return;
    }

    const double trigger_tol = use_unscaled ? (tol * 0.05) : tol;

    std::vector<double> r = b_sc;
    std::vector<double> r_hat = b_sc;
    std::vector<double> p(N, 0.0);
    std::vector<double> v(N, 0.0);
    std::vector<double> s(N, 0.0);
    std::vector<double> t(N, 0.0);
    std::vector<double> y(N, 0.0);
    std::vector<double> z(N, 0.0);
    std::vector<double> u_tmp(N, 0.0);

    double rho = 1.0, alpha = 1.0, omega = 1.0;
    int iter = 0;
    int matvecs = 0;
    int converged = 0;
    double abs_res = use_unscaled ? b_norm : b_sc_norm;
    double rel_res = 1.0;

    for (iter = 1; iter <= max_iter; ++iter) {
        const double rho_new = dot(r_hat.data(), r.data(), N);
        if (std::abs(rho_new) < 1e-300) break;

        if (iter == 1) {
            p = r;
        } else {
            const double beta = (rho_new / rho) * (alpha / omega);
            for (std::size_t i = 0; i < N; ++i) {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
        }
        rho = rho_new;

        eq.unscale(p.data(), u_tmp.data(), N);
        op.apply_preconditioner(u_tmp.data(), y.data());
        op.apply(y.data(), u_tmp.data());
        eq.scale(u_tmp.data(), v.data(), N);
        ++matvecs;

        const double rv = dot(r_hat.data(), v.data(), N);
        if (std::abs(rv) < 1e-300) break;
        alpha = rho / rv;

        for (std::size_t i = 0; i < N; ++i) {
            s[i] = r[i] - alpha * v[i];
        }
        if (norm2(s.data(), N) / b_sc_norm <= trigger_tol) {
            for (std::size_t i = 0; i < N; ++i) t[i] = x_spec[i] + alpha * y[i];
            op.apply(t.data(), u_tmp.data());
            ++matvecs;
            for (std::size_t i = 0; i < N; ++i) u_tmp[i] = b[i] - u_tmp[i];
            if (use_unscaled) {
                abs_res = norm2(u_tmp.data(), N);
                rel_res = abs_res / b_norm;
            } else {
                eq.scale(u_tmp.data(), z.data(), N);
                abs_res = norm2(z.data(), N);
                rel_res = abs_res / b_sc_norm;
            }
            if (rel_res <= tol) {
                std::copy(t.begin(), t.end(), x_spec);
                converged = 1;
                break;
            }
        }

        eq.unscale(s.data(), u_tmp.data(), N);
        op.apply_preconditioner(u_tmp.data(), z.data());
        op.apply(z.data(), u_tmp.data());
        eq.scale(u_tmp.data(), t.data(), N);
        ++matvecs;

        const double tt = dot(t.data(), t.data(), N);
        if (tt < 1e-300) break;
        omega = dot(t.data(), s.data(), N) / tt;

        for (std::size_t i = 0; i < N; ++i) {
            x_spec[i] += alpha * y[i] + omega * z[i];
            r[i] = s[i] - omega * t[i];
        }

        if (norm2(r.data(), N) / b_sc_norm <= trigger_tol) {
            op.apply(x_spec, u_tmp.data());
            ++matvecs;
            for (std::size_t i = 0; i < N; ++i) u_tmp[i] = b[i] - u_tmp[i];
            if (use_unscaled) {
                abs_res = norm2(u_tmp.data(), N);
                rel_res = abs_res / b_norm;
            } else {
                eq.scale(u_tmp.data(), t.data(), N);
                abs_res = norm2(t.data(), N);
                rel_res = abs_res / b_sc_norm;
            }
            if (rel_res <= tol) {
                converged = 1;
                break;
            }
        }
        if (std::abs(omega) < 1e-300) break;
    }

    if (!converged) {
        op.apply(x_spec, u_tmp.data());
        ++matvecs;
        for (std::size_t i = 0; i < N; ++i) u_tmp[i] = b[i] - u_tmp[i];
        if (use_unscaled) {
            abs_res = norm2(u_tmp.data(), N);
            rel_res = abs_res / b_norm;
        } else {
            eq.scale(u_tmp.data(), t.data(), N);
            abs_res = norm2(t.data(), N);
            rel_res = abs_res / b_sc_norm;
        }
        if (rel_res <= tol) converged = 1;
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (info) {
        info->converged = converged;
        info->iterations = std::min(iter, max_iter);
        info->matvecs = matvecs;
        info->rel_residual = rel_res;
        info->abs_residual = abs_res;
        info->elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    }
}

void compute_residual_diagnostics(
    const Grid& grid,
    const LinearOperator& op,
    const double* f_spec,
    const double* x_spec,
    OpenLBMResidualDiagnostics* diag
) {
    if (!diag) return;
    const std::size_t N = static_cast<std::size_t>(grid.state_size);
    const std::size_t K = static_cast<std::size_t>(grid.nlev);
    const std::size_t nm = static_cast<std::size_t>(grid.nmodes);

    const EquationScale eq(grid, op);
    std::vector<double> r(N);
    std::vector<double> r_sc(N);
    std::vector<double> f_sc(N);

    op.apply(x_spec, r.data());
    for (std::size_t i = 0; i < N; ++i) r[i] += f_spec[i];

    eq.scale(r.data(), r_sc.data(), N);
    eq.scale(f_spec, f_sc.data(), N);

    const double f_norm = norm2(f_spec, N);
    const double f_sc_norm = norm2(f_sc.data(), N);

    const double abs_unscaled = norm2(r.data(), N);
    const double abs_scaled = norm2(r_sc.data(), N);

    const std::size_t block3d = K * nm;
    const double abs_vor = norm2(r_sc.data(), block3d);
    const double abs_div = norm2(r_sc.data() + block3d, block3d);
    const double abs_T = norm2(r_sc.data() + 2 * block3d, block3d);
    const double abs_pi = norm2(r_sc.data() + 3 * block3d, nm);

    diag->abs_scaled = abs_scaled;
    diag->rel_scaled = (f_sc_norm > 0.0) ? (abs_scaled / f_sc_norm) : abs_scaled;
    diag->abs_unscaled = abs_unscaled;
    diag->rel_unscaled = (f_norm > 0.0) ? (abs_unscaled / f_norm) : abs_unscaled;

    diag->abs_scaled_vor = abs_vor;
    diag->abs_scaled_div = abs_div;
    diag->abs_scaled_T = abs_T;
    diag->abs_scaled_pi = abs_pi;

    diag->rel_scaled_vor = (f_sc_norm > 0.0) ? (abs_vor / f_sc_norm) : abs_vor;
    diag->rel_scaled_div = (f_sc_norm > 0.0) ? (abs_div / f_sc_norm) : abs_div;
    diag->rel_scaled_T = (f_sc_norm > 0.0) ? (abs_T / f_sc_norm) : abs_T;
    diag->rel_scaled_pi = (f_sc_norm > 0.0) ? (abs_pi / f_sc_norm) : abs_pi;
}

void integrate_time(
    const Grid& grid,
    const LinearOperator& op,
    const double* x0_spec,
    const double* f_spec,
    double dt,
    int nsteps,
    int scheme,
    double* x_out_spec,
    OpenLBMSolveInfo* info
) {
    if (!std::isfinite(dt) || dt <= 0.0 || nsteps < 0) {
        throw std::invalid_argument("integrate_time: dt must be finite and > 0, and nsteps >= 0");
    }

    const auto t0 = std::chrono::steady_clock::now();
    const std::size_t N = static_cast<std::size_t>(grid.state_size);

    std::vector<double> x(N, 0.0);
    if (x0_spec) {
        std::copy(x0_spec, x0_spec + N, x.begin());
    }

    int matvecs = 0;
    if (scheme == OPENLBM_SCHEME_RK4) {
        std::vector<double> k1(N), k2(N), k3(N), k4(N), tmp(N);
        for (int step = 0; step < nsteps; ++step) {
            op.apply(x.data(), k1.data());
            if (f_spec) axpy(1.0, f_spec, k1.data(), N);

            for (std::size_t i = 0; i < N; ++i) tmp[i] = x[i] + 0.5 * dt * k1[i];
            op.apply(tmp.data(), k2.data());
            if (f_spec) axpy(1.0, f_spec, k2.data(), N);

            for (std::size_t i = 0; i < N; ++i) tmp[i] = x[i] + 0.5 * dt * k2[i];
            op.apply(tmp.data(), k3.data());
            if (f_spec) axpy(1.0, f_spec, k3.data(), N);

            for (std::size_t i = 0; i < N; ++i) tmp[i] = x[i] + dt * k3[i];
            op.apply(tmp.data(), k4.data());
            if (f_spec) axpy(1.0, f_spec, k4.data(), N);

            const double dt6 = dt / 6.0;
            for (std::size_t i = 0; i < N; ++i) {
                x[i] += dt6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
            matvecs += 4;
        }
    } else {
        // IMEX Crank-Nicolson (predictor-corrector):
        // Split L = L0 (stiff gravity waves + damping) + L_exp (Coriolis + advection)
        const double half_dt = 0.5 * dt;
        std::vector<double> Lx(N), L0x(N), rhs(N), x_pred(N), Lx_pred(N), L0x_pred(N);
        for (int step = 0; step < nsteps; ++step) {
            op.apply(x.data(), Lx.data());
            op.apply_linear_gw(x.data(), L0x.data());
            ++matvecs;

            // Predictor: (I - 0.5*dt*L0) x_pred = x + dt*(L_exp(x) + f) + 0.5*dt*L0(x)
            for (std::size_t i = 0; i < N; ++i) {
                const double fi = f_spec ? f_spec[i] : 0.0;
                const double lexp = Lx[i] - L0x[i];
                rhs[i] = x[i] + dt * (lexp + fi) + half_dt * L0x[i];
            }
            op.solve_imex_step(half_dt, rhs.data(), x_pred.data());

            // Corrector: (I - 0.5*dt*L0) x_{n+1} = x + 0.5*dt*(L_exp(x) + L_exp(x_pred)) + dt*f + 0.5*dt*L0(x)
            op.apply(x_pred.data(), Lx_pred.data());
            op.apply_linear_gw(x_pred.data(), L0x_pred.data());
            ++matvecs;

            for (std::size_t i = 0; i < N; ++i) {
                const double fi = f_spec ? f_spec[i] : 0.0;
                const double lexp0 = Lx[i] - L0x[i];
                const double lexp1 = Lx_pred[i] - L0x_pred[i];
                rhs[i] = x[i] + half_dt * (lexp0 + lexp1) + dt * fi + half_dt * L0x[i];
            }
            op.solve_imex_step(half_dt, rhs.data(), x.data());
        }
    }

    std::copy(x.begin(), x.end(), x_out_spec);

    // Trailing tendency residual uses the raw (unscaled) Euclidean 2-norm ||L(x) + f||_2
    // (and ||L(x) + f||_2 / ||f||_2 when ||f||_2 > 0), keeping time-integration diagnostics
    // distinct from steady-state energy-scaled convergence norms.
    double abs_res = 0.0;
    double rel_res = 0.0;
    if (info && f_spec) {
        std::vector<double> Lx(N);
        op.apply(x.data(), Lx.data());
        ++matvecs;
        for (std::size_t i = 0; i < N; ++i) Lx[i] += f_spec[i];
        abs_res = norm2(Lx.data(), N);
        const double fn = norm2(f_spec, N);
        rel_res = (fn > 0.0) ? (abs_res / fn) : abs_res;
    }

    const auto t1 = std::chrono::steady_clock::now();
    if (info) {
        bool all_finite = std::isfinite(abs_res) && std::isfinite(rel_res);
        if (all_finite) {
            for (std::size_t i = 0; i < N; ++i) {
                if (!std::isfinite(x[i])) {
                    all_finite = false;
                    break;
                }
            }
        }
        info->converged = all_finite ? 1 : 0;
        info->iterations = nsteps;
        info->matvecs = matvecs;
        info->rel_residual = rel_res;
        info->abs_residual = abs_res;
        info->elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    }
}

}  // namespace openlbm
