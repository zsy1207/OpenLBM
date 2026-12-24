#include "openlbm/operator.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace openlbm {

namespace {

inline double safe_neg_diag(double rate) noexcept {
    return (rate > 1e-12) ? -rate : -1e-7;
}

}  // namespace

LinearOperator::LinearOperator(
    const Grid& grid,
    const SpectralTransform& spec,
    const Config& cfg
)
    : grid_(grid),
      spec_(spec),
      cfg_(cfg),
      gw_dim_(2 * grid.nlev + 1),
      blk_dim_(grid.nlev + 1) {
    const int T = grid_.T;
    pi0_damping_ = (cfg_.pi_damping > 1e-12) ? cfg_.pi_damping : 1e-6;

    hdiff_rate_.assign(static_cast<std::size_t>(T + 1), 0.0);
    if (cfg_.hdiff_efold_sec > 0.0 && cfg_.hdiff_order >= 1 && T >= 1) {
        const double ref_n2 = static_cast<double>(T) * static_cast<double>(T + 1);
        const double rate_T = 1.0 / cfg_.hdiff_efold_sec;
        for (int n = 1; n <= T; ++n) {
            const double ratio =
                (static_cast<double>(n) * static_cast<double>(n + 1)) / ref_n2;
            hdiff_rate_[n] = rate_T * std::pow(ratio, cfg_.hdiff_order);
        }
    }

    // Precompute exact spectral Coriolis coupling coefficients for each complex mode (m, n)
    const int nc = grid_.ncomplex;
    cor_minus_.assign(static_cast<std::size_t>(nc), 0.0);
    cor_plus_.assign(static_cast<std::size_t>(nc), 0.0);
    cor_beta_.assign(static_cast<std::size_t>(nc), 0.0);
    const double two_omega = 2.0 * grid_.omega;

    for (int m = 0; m <= T; ++m) {
        const int n_min_valid = std::max(1, m);
        for (int n = m; n <= T; ++n) {
            const int cidx = grid_.complex_idx(m, n);
            if (n >= 1) {
                const double nd = static_cast<double>(n);
                cor_beta_[cidx] = two_omega * static_cast<double>(m) / grid_.n_np1[n];
                if (n - 1 >= n_min_valid) {
                    cor_minus_[cidx] = two_omega * ((nd + 1.0) / nd) * grid_.eps(m, n);
                }
                if (n + 1 <= T) {
                    cor_plus_[cidx] = two_omega * (nd / (nd + 1.0)) * grid_.eps(m, n + 1);
                }
            }
        }
    }
}

void LinearOperator::set_basic_state(const BasicState& bs) {
    bs_ = &bs;
    cached_alpha_ = -1.0;
    omega_bar_mean_ = 0.0;
    for (int k = 0; k < grid_.nlev; ++k) {
        omega_bar_mean_ += grid_.dsigma[k] * bs_->omega_bar[k];
    }
    build_gw_matrices();
    build_coriolis_preconditioner();
    if (!bs_->is_rest) {
        ensure_apply_workspace();
    }
}

void LinearOperator::ensure_apply_workspace() const {
    if (ws_.allocated) return;
    const std::size_t K = static_cast<std::size_t>(grid_.nlev);
    const std::size_t n2d = static_cast<std::size_t>(grid_.nlat) * static_cast<std::size_t>(grid_.nlon);
    const std::size_t n3d = K * n2d;
    const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);

    ws_.u_p.assign(n3d, 0.0);
    ws_.v_p.assign(n3d, 0.0);
    ws_.vor_p.assign(n3d, 0.0);
    ws_.div_p.assign(n3d, 0.0);
    ws_.T_p.assign(n3d, 0.0);
    ws_.dpi_p_dx.assign(n2d, 0.0);
    ws_.dpi_p_dy.assign(n2d, 0.0);
    ws_.Fu.assign(n3d, 0.0);
    ws_.Fv.assign(n3d, 0.0);
    ws_.KE_p.assign(n3d, 0.0);
    ws_.T_flux_x.assign(n3d, 0.0);
    ws_.T_flux_y.assign(n3d, 0.0);
    ws_.T_src.assign(n3d, 0.0);
    ws_.dpi_dt_grid.assign(n2d, 0.0);
    ws_.ke_spec.assign(K * nm, 0.0);
    ws_.t_div_spec.assign(K * nm, 0.0);
    ws_.allocated = true;
}

void LinearOperator::build_gw_matrices() {
    if (!bs_) {
        throw std::runtime_error("LinearOperator::build_gw_matrices: basic state not set");
    }

    const int K = grid_.nlev;
    const int T = grid_.T;
    const int dim = gw_dim_;

    // 1. Build linearized static-stability + adiabatic conversion matrix C_gw [K x K]
    //    in user level order: (dT/dt)_gw[k] = sum_l C_gw[k, l] * D[l]
    C_gw_.assign(static_cast<std::size_t>(K * K), 0.0);

    // Adiabatic conversion: +kappa * T0[k] * (omega/p)_div[k]
    // where (omega/p)_div[k] = -sum_l omega_W[k, l] * D[l]
    for (int k = 0; k < K; ++k) {
        const double coef = -grid_.kappa * bs_->T0[k];
        for (int l = 0; l < K; ++l) {
            C_gw_[static_cast<std::size_t>(k * K + l)] =
                coef * grid_.omega_W[static_cast<std::size_t>(k * K + l)];
        }
    }

    // Vertical advection of T0(sigma) in canonical top-to-bottom order p = 0..K-1:
    //   (-sigdot * dT0/dsigma)_p =
    //     -1/(2*dsigma_tb[p]) * [ sigdot_{p+1/2}*(T0_{p+1}-T0_p) + sigdot_{p-1/2}*(T0_p-T0_{p-1}) ]
    // with sigdot_{p+1/2} = sum_q dsigma_tb[q] * (sigma_half_tb[p+1] - (q <= p ? 1 : 0)) * D_q
    for (int p = 0; p < K; ++p) {
        const int k = grid_.top_to_bot[p];
        const double inv_2ds = -0.5 / grid_.dsigma_tb[p];
        const double dT_down =
            (p + 1 < K) ? (bs_->T0[grid_.top_to_bot[p + 1]] - bs_->T0[k]) : 0.0;
        const double dT_up =
            (p > 0) ? (bs_->T0[k] - bs_->T0[grid_.top_to_bot[p - 1]]) : 0.0;

        for (int q = 0; q < K; ++q) {
            const int l = grid_.top_to_bot[q];
            const double dsq = grid_.dsigma_tb[q];
            double contrib = 0.0;
            if (p + 1 < K) {
                const double s_dn = grid_.sigma_half_tb[p + 1] - (q <= p ? 1.0 : 0.0);
                contrib += (dsq * s_dn) * dT_down;
            }
            if (p > 0) {
                const double s_up = grid_.sigma_half_tb[p] - (q <= p - 1 ? 1.0 : 0.0);
                contrib += (dsq * s_up) * dT_up;
            }
            C_gw_[static_cast<std::size_t>(k * K + l)] += inv_2ds * contrib;
        }
    }

    // 2. Build per-wavenumber n = 0..T gravity-wave + damping block matrices M_n [dim x dim]
    gw_mat_.assign(static_cast<std::size_t>(T + 1) * dim * dim, 0.0);

    for (int n = 0; n <= T; ++n) {
        double* M = gw_mat_.data() + static_cast<std::size_t>(n) * dim * dim;
        const double lam = grid_.lap[n];  // -n*(n+1)/a^2 <= 0
        const double hd = hdiff_rate_[n];

        // D_k rows (0..K-1)
        for (int k = 0; k < K; ++k) {
            const double rate = cfg_.rayleigh_div[k] + hd;
            M[k * dim + k] = (n == 0) ? safe_neg_diag(rate) : -rate;
            if (n >= 1) {
                for (int l = 0; l < K; ++l) {
                    M[k * dim + (K + l)] =
                        -lam * grid_.hydro_G[static_cast<std::size_t>(k * K + l)];
                }
                M[k * dim + (2 * K)] = -lam * grid_.r_gas * bs_->T0[k];
            }
        }

        // T_k rows (K..2K-1)
        for (int k = 0; k < K; ++k) {
            const double rate = cfg_.newtonian_T[k] + hd;
            M[(K + k) * dim + (K + k)] = (n == 0) ? safe_neg_diag(rate) : -rate;
            if (n >= 1) {
                for (int l = 0; l < K; ++l) {
                    M[(K + k) * dim + l] = C_gw_[static_cast<std::size_t>(k * K + l)];
                }
            }
        }

        // pi row (2K)
        if (n >= 1) {
            for (int l = 0; l < K; ++l) {
                M[(2 * K) * dim + l] = -grid_.dsigma[l];
            }
            M[(2 * K) * dim + (2 * K)] = -cfg_.pi_damping;
        } else {
            M[(2 * K) * dim + (2 * K)] = -pi0_damping_;
        }
    }
}

void LinearOperator::ensure_imex_lu(double alpha) const {
    if (std::abs(alpha - cached_alpha_) <= 1e-15 * std::max(1.0, std::abs(alpha))) {
        return;
    }
    const int T = grid_.T;
    const int dim = gw_dim_;
    imex_lu_.resize(static_cast<std::size_t>(T + 1) * dim * dim);
    imex_piv_.resize(static_cast<std::size_t>(T + 1) * dim);

    for (int n = 0; n <= T; ++n) {
        const double* M = gw_mat_.data() + static_cast<std::size_t>(n) * dim * dim;
        double* LU = imex_lu_.data() + static_cast<std::size_t>(n) * dim * dim;
        int* piv = imex_piv_.data() + static_cast<std::size_t>(n) * dim;
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
                LU[i * dim + j] = (i == j ? 1.0 : 0.0) - alpha * M[i * dim + j];
            }
        }
        lu_factor_real(dim, LU, piv);
    }
    cached_alpha_ = alpha;
}

void LinearOperator::lu_factor_real(int n, double* A, int* piv) {
    for (int i = 0; i < n; ++i) piv[i] = i;
    for (int k = 0; k < n; ++k) {
        int p = k;
        double max_val = std::abs(A[k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            const double v = std::abs(A[i * n + k]);
            if (v > max_val) {
                max_val = v;
                p = i;
            }
        }
        if (p != k) {
            std::swap(piv[k], piv[p]);
            for (int j = 0; j < n; ++j) {
                std::swap(A[k * n + j], A[p * n + j]);
            }
        }
        double diag = A[k * n + k];
        if (std::abs(diag) < 1e-30) {
            diag = (diag >= 0.0) ? 1e-30 : -1e-30;
            A[k * n + k] = diag;
        }
        const double inv_diag = 1.0 / diag;
        for (int i = k + 1; i < n; ++i) {
            const double mult = A[i * n + k] * inv_diag;
            A[i * n + k] = mult;
            for (int j = k + 1; j < n; ++j) {
                A[i * n + j] -= mult * A[k * n + j];
            }
        }
    }
}

void LinearOperator::lu_solve_real(
    int n, const double* __restrict__ LU, const int* __restrict__ piv,
    double* __restrict__ b, double* __restrict__ x
) {
    for (int i = 0; i < n; ++i) x[i] = b[piv[i]];
    for (int i = 0; i < n; ++i) {
        double sum = x[i];
        const double* __restrict__ row = LU + static_cast<std::size_t>(i) * n;
        for (int j = 0; j < i; ++j) sum -= row[j] * x[j];
        x[i] = sum;
    }
    for (int i = n - 1; i >= 0; --i) {
        double sum = x[i];
        const double* __restrict__ row = LU + static_cast<std::size_t>(i) * n;
        for (int j = i + 1; j < n; ++j) sum -= row[j] * x[j];
        x[i] = sum / row[i];
    }
    for (int i = 0; i < n; ++i) b[i] = x[i];
}

void LinearOperator::lu_factor_cplx(int n, cdouble* A, int* piv) {
    for (int i = 0; i < n; ++i) piv[i] = i;
    for (int k = 0; k < n; ++k) {
        int p = k;
        double max_val = std::norm(A[k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            const double v = std::norm(A[i * n + k]);
            if (v > max_val) {
                max_val = v;
                p = i;
            }
        }
        if (p != k) {
            std::swap(piv[k], piv[p]);
            for (int j = 0; j < n; ++j) {
                std::swap(A[k * n + j], A[p * n + j]);
            }
        }
        cdouble diag = A[k * n + k];
        if (std::abs(diag) < 1e-30) {
            diag = cdouble(1e-30, 0.0);
            A[k * n + k] = diag;
        }
        const cdouble inv_diag = cdouble(1.0, 0.0) / diag;
        for (int i = k + 1; i < n; ++i) {
            const cdouble mult = A[i * n + k] * inv_diag;
            A[i * n + k] = mult;
            for (int j = k + 1; j < n; ++j) {
                A[i * n + j] -= mult * A[k * n + j];
            }
        }
    }
}

void LinearOperator::lu_solve_cplx(
    int n, const cdouble* __restrict__ LU, const int* __restrict__ piv,
    cdouble* __restrict__ b, cdouble* __restrict__ x
) {
    for (int i = 0; i < n; ++i) x[i] = b[piv[i]];
    for (int i = 0; i < n; ++i) {
        cdouble sum = x[i];
        const cdouble* __restrict__ row = LU + static_cast<std::size_t>(i) * n;
        for (int j = 0; j < i; ++j) sum -= row[j] * x[j];
        x[i] = sum;
    }
    for (int i = n - 1; i >= 0; --i) {
        cdouble sum = x[i];
        const cdouble* __restrict__ row = LU + static_cast<std::size_t>(i) * n;
        for (int j = i + 1; j < n; ++j) sum -= row[j] * x[j];
        x[i] = sum / row[i];
    }
    for (int i = 0; i < n; ++i) b[i] = x[i];
}

void LinearOperator::lu_factor_cfloat(int n, cfloat* A, int* piv) {
    for (int i = 0; i < n; ++i) piv[i] = i;
    for (int k = 0; k < n; ++k) {
        int p = k;
        float max_val = std::norm(A[static_cast<std::size_t>(k) * n + k]);
        for (int i = k + 1; i < n; ++i) {
            const float v = std::norm(A[static_cast<std::size_t>(i) * n + k]);
            if (v > max_val) {
                max_val = v;
                p = i;
            }
        }
        if (p != k) {
            std::swap(piv[k], piv[p]);
            cfloat* rk = A + static_cast<std::size_t>(k) * n;
            cfloat* rp = A + static_cast<std::size_t>(p) * n;
            for (int j = 0; j < n; ++j) {
                std::swap(rk[j], rp[j]);
            }
        }
        cfloat diag = A[static_cast<std::size_t>(k) * n + k];
        if (std::abs(diag) < 1e-25f) {
            diag = cfloat(1e-25f, 0.0f);
            A[static_cast<std::size_t>(k) * n + k] = diag;
        }
        const cfloat inv_diag = cfloat(1.0f, 0.0f) / diag;
        const cfloat* __restrict__ rk = A + static_cast<std::size_t>(k) * n;
        for (int i = k + 1; i < n; ++i) {
            cfloat* __restrict__ ri = A + static_cast<std::size_t>(i) * n;
            const cfloat mult = ri[k] * inv_diag;
            ri[k] = mult;
            for (int j = k + 1; j < n; ++j) {
                ri[j] -= mult * rk[j];
            }
        }
    }
}

void LinearOperator::lu_solve_cfloat(
    int n, const cfloat* __restrict__ LU, const int* __restrict__ piv,
    cfloat* __restrict__ b, cfloat* __restrict__ x
) {
    for (int i = 0; i < n; ++i) x[i] = b[piv[i]];
    for (int i = 0; i < n; ++i) {
        cfloat sum = x[i];
        const cfloat* __restrict__ row = LU + static_cast<std::size_t>(i) * n;
        for (int j = 0; j < i; ++j) sum -= row[j] * x[j];
        x[i] = sum;
    }
    for (int i = n - 1; i >= 0; --i) {
        cfloat sum = x[i];
        const cfloat* __restrict__ row = LU + static_cast<std::size_t>(i) * n;
        for (int j = i + 1; j < n; ++j) sum -= row[j] * x[j];
        x[i] = sum / row[i];
    }
    for (int i = 0; i < n; ++i) b[i] = x[i];
}

void LinearOperator::apply(const State& x, State& y) const {
    apply(x.data.data(), y.data.data());
}

void LinearOperator::apply_with_forcing(const State& x, const State& f, State& y) const {
    apply(x.data.data(), y.data.data());
    const std::size_t N = y.data.size();
    for (std::size_t i = 0; i < N; ++i) {
        y.data[i] += f.data[i];
    }
}

void LinearOperator::apply(const double* x, double* y) const {
    if (!bs_) {
        throw std::runtime_error("LinearOperator::apply: basic state not set");
    }

    const int K = grid_.nlev;
    const int nlat = grid_.nlat;
    const int nlon = grid_.nlon;
    const int ngrid2d = nlat * nlon;
    const int nmodes = grid_.nmodes;
    const int T = grid_.T;

    const double* __restrict__ x_vor = x;
    const double* __restrict__ x_div = x + static_cast<std::size_t>(K) * nmodes;
    const double* __restrict__ x_T = x + static_cast<std::size_t>(2 * K) * nmodes;
    const double* __restrict__ x_pi = x + static_cast<std::size_t>(3 * K) * nmodes;

    double* __restrict__ y_vor = y;
    double* __restrict__ y_div = y + static_cast<std::size_t>(K) * nmodes;
    double* __restrict__ y_T = y + static_cast<std::size_t>(2 * K) * nmodes;
    double* __restrict__ y_pi = y + static_cast<std::size_t>(3 * K) * nmodes;

    // -------------------------------------------------------------------------
    // Fast path: horizontally uniform resting basic state (pure spectral, 0 transforms!)
    // -------------------------------------------------------------------------
    if (bs_->is_rest) {
        // n = 0 (m = 0) global-mean modes (gauge-damped for vor, div, pi; physical Newtonian for T)
        for (int k = 0; k < K; ++k) {
            const std::size_t off0 = static_cast<std::size_t>(k) * nmodes;
            y_vor[off0] = safe_neg_diag(cfg_.rayleigh_vor[k]) * x_vor[off0];
            y_div[off0] = safe_neg_diag(cfg_.rayleigh_div[k]) * x_div[off0];
            y_T[off0] = -cfg_.newtonian_T[k] * x_T[off0];
        }
        y_pi[0] = -pi0_damping_ * x_pi[0];

        #pragma omp parallel for schedule(dynamic, 1)
        for (int m = 0; m <= T; ++m) {
            const int n_start = (m == 0) ? 1 : m;
            if (m == 0) {
                for (int n = n_start; n <= T; ++n) {
                    const int cidx = grid_.complex_idx(0, n);
                    const double cm = cor_minus_[cidx];
                    const double cp = cor_plus_[cidx];
                    const double lam = grid_.lap[n];
                    const double hd = hdiff_rate_[n];
                    const double pi_val = x_pi[n];

                    double dpi = -cfg_.pi_damping * pi_val;
                    for (int k = 0; k < K; ++k) {
                        const std::size_t row = static_cast<std::size_t>(k) * nmodes;
                        const double xv = x_vor[row + n];
                        const double xd = x_div[row + n];
                        dpi -= grid_.dsigma[k] * xd;

                        double cv = -(cfg_.rayleigh_vor[k] + hd) * xv;
                        double cd = -(cfg_.rayleigh_div[k] + hd) * xd;
                        if (cm != 0.0) {
                            cv -= cm * x_div[row + (n - 1)];
                            cd += cm * x_vor[row + (n - 1)];
                        }
                        if (cp != 0.0) {
                            cv -= cp * x_div[row + (n + 1)];
                            cd += cp * x_vor[row + (n + 1)];
                        }
                        y_vor[row + n] = cv;

                        double phi = 0.0;
                        const double* __restrict__ Gk = grid_.hydro_G.data() + static_cast<std::size_t>(k) * K;
                        for (int l = 0; l < K; ++l) {
                            phi += Gk[l] * x_T[static_cast<std::size_t>(l) * nmodes + n];
                        }
                        y_div[row + n] = cd - lam * (phi + grid_.r_gas * bs_->T0[k] * pi_val);

                        double dT = -(cfg_.newtonian_T[k] + hd) * x_T[row + n];
                        const double* __restrict__ Ck = C_gw_.data() + static_cast<std::size_t>(k) * K;
                        for (int l = 0; l < K; ++l) {
                            dT += Ck[l] * x_div[static_cast<std::size_t>(l) * nmodes + n];
                        }
                        y_T[row + n] = dT;
                    }
                    y_pi[n] = dpi;
                }
            } else {
                for (int n = n_start; n <= T; ++n) {
                    const int cidx = grid_.complex_idx(m, n);
                    const int ridx = grid_.real_idx(m, n);
                    const double beta = cor_beta_[cidx];
                    const double cm = cor_minus_[cidx];
                    const double cp = cor_plus_[cidx];
                    const double lam = grid_.lap[n];
                    const double hd = hdiff_rate_[n];
                    const double pi_r = x_pi[ridx];
                    const double pi_i = x_pi[ridx + 1];

                    double dpi_r = -cfg_.pi_damping * pi_r;
                    double dpi_i = -cfg_.pi_damping * pi_i;

                    for (int k = 0; k < K; ++k) {
                        const std::size_t row = static_cast<std::size_t>(k) * nmodes;
                        const double xvr = x_vor[row + ridx];
                        const double xvi = x_vor[row + ridx + 1];
                        const double xdr = x_div[row + ridx];
                        const double xdi = x_div[row + ridx + 1];
                        dpi_r -= grid_.dsigma[k] * xdr;
                        dpi_i -= grid_.dsigma[k] * xdi;

                        const double rv = -(cfg_.rayleigh_vor[k] + hd);
                        const double rd = -(cfg_.rayleigh_div[k] + hd);
                        double cvr = rv * xvr - beta * xvi;
                        double cvi = rv * xvi + beta * xvr;
                        double cdr = rd * xdr - beta * xdi;
                        double cdi = rd * xdi + beta * xdr;
                        if (cm != 0.0) {
                            const int rm = ridx - 2;
                            cvr -= cm * x_div[row + rm];
                            cvi -= cm * x_div[row + rm + 1];
                            cdr += cm * x_vor[row + rm];
                            cdi += cm * x_vor[row + rm + 1];
                        }
                        if (cp != 0.0) {
                            const int rp = ridx + 2;
                            cvr -= cp * x_div[row + rp];
                            cvi -= cp * x_div[row + rp + 1];
                            cdr += cp * x_vor[row + rp];
                            cdi += cp * x_vor[row + rp + 1];
                        }
                        y_vor[row + ridx] = cvr;
                        y_vor[row + ridx + 1] = cvi;

                        double phi_r = 0.0;
                        double phi_i = 0.0;
                        const double* __restrict__ Gk = grid_.hydro_G.data() + static_cast<std::size_t>(k) * K;
                        for (int l = 0; l < K; ++l) {
                            const std::size_t loff = static_cast<std::size_t>(l) * nmodes + ridx;
                            const double gkl = Gk[l];
                            phi_r += gkl * x_T[loff];
                            phi_i += gkl * x_T[loff + 1];
                        }
                        const double rT0 = grid_.r_gas * bs_->T0[k];
                        y_div[row + ridx] = cdr - lam * (phi_r + rT0 * pi_r);
                        y_div[row + ridx + 1] = cdi - lam * (phi_i + rT0 * pi_i);

                        const double rt = -(cfg_.newtonian_T[k] + hd);
                        double dTr = rt * x_T[row + ridx];
                        double dTi = rt * x_T[row + ridx + 1];
                        const double* __restrict__ Ck = C_gw_.data() + static_cast<std::size_t>(k) * K;
                        for (int l = 0; l < K; ++l) {
                            const std::size_t loff = static_cast<std::size_t>(l) * nmodes + ridx;
                            const double ckl = Ck[l];
                            dTr += ckl * x_div[loff];
                            dTi += ckl * x_div[loff + 1];
                        }
                        y_T[row + ridx] = dTr;
                        y_T[row + ridx + 1] = dTi;
                    }
                    y_pi[ridx] = dpi_r;
                    y_pi[ridx + 1] = dpi_i;
                }
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // General 3D (or zonal-mean) basic state path (zero-alloc, single OMP region, tiled SIMD)
    // -------------------------------------------------------------------------
    ensure_apply_workspace();
    double* __restrict__ u_p = ws_.u_p.data();
    double* __restrict__ v_p = ws_.v_p.data();
    double* __restrict__ vor_p = ws_.vor_p.data();
    double* __restrict__ div_p = ws_.div_p.data();
    double* __restrict__ T_p = ws_.T_p.data();
    double* __restrict__ dpi_p_dx = ws_.dpi_p_dx.data();
    double* __restrict__ dpi_p_dy = ws_.dpi_p_dy.data();
    double* __restrict__ Fu = ws_.Fu.data();
    double* __restrict__ Fv = ws_.Fv.data();
    double* __restrict__ KE_p = ws_.KE_p.data();
    double* __restrict__ T_flux_x = ws_.T_flux_x.data();
    double* __restrict__ T_flux_y = ws_.T_flux_y.data();
    double* __restrict__ T_src = ws_.T_src.data();
    double* __restrict__ dpi_dt_grid = ws_.dpi_dt_grid.data();
    double* __restrict__ ke_spec = ws_.ke_spec.data();
    double* __restrict__ t_div_spec = ws_.t_div_spec.data();

    const double* __restrict__ bs_u = bs_->u.data();
    const double* __restrict__ bs_v = bs_->v.data();
    const double* __restrict__ bs_abs_vor = bs_->abs_vor.data();
    const double* __restrict__ bs_div = bs_->div.data();
    const double* __restrict__ bs_T = bs_->T.data();
    const double* __restrict__ bs_T_anom = bs_->T_anom.data();
    const double* __restrict__ bs_dpx = bs_->dpi_dx.data();
    const double* __restrict__ bs_dpy = bs_->dpi_dy.data();
    const double* __restrict__ bs_sd = bs_->sigdot_half_tb.data();
    const double* __restrict__ bs_op = bs_->omega_over_p.data();

    constexpr int TILE = 64;
    const int ntiles = (ngrid2d + TILE - 1) / TILE;

    #pragma omp parallel
    {
        // Phase 1: Inverse spherical harmonic transforms (spectral -> grid)
        #pragma omp for schedule(static) nowait
        for (int k = 0; k < K; ++k) {
            const std::size_t goff = static_cast<std::size_t>(k) * ngrid2d;
            const std::size_t soff = static_cast<std::size_t>(k) * nmodes;
            spec_.vordiv_to_uv_2d(x_vor + soff, x_div + soff, u_p + goff, v_p + goff);
            spec_.s2g_2d(x_vor + soff, vor_p + goff);
            spec_.s2g_2d(x_div + soff, div_p + goff);
            spec_.s2g_2d(x_T + soff, T_p + goff);
        }
        #pragma omp single
        {
            spec_.grad_2d(x_pi, dpi_p_dx, dpi_p_dy);
        }  // implicit barrier before Phase 2

        // Phase 2: Tiled unit-stride NEON-friendly column physics kernel
        std::vector<double> A_p(static_cast<std::size_t>(K) * TILE);
        std::vector<double> DA_p(static_cast<std::size_t>(K) * TILE);
        std::vector<double> sigdot_p_tb(static_cast<std::size_t>(K + 1) * TILE, 0.0);
        std::vector<double> omega_p(static_cast<std::size_t>(K) * TILE);
        double S_p[TILE];

        #pragma omp for schedule(static)
        for (int tile = 0; tile < ntiles; ++tile) {
            const int i0 = tile * TILE;
            const int len = std::min(TILE, ngrid2d - i0);

            for (int t = 0; t < len; ++t) S_p[t] = 0.0;

            const double* __restrict__ dpx_b = bs_dpx + i0;
            const double* __restrict__ dpy_b = bs_dpy + i0;
            const double* __restrict__ dpx_p = dpi_p_dx + i0;
            const double* __restrict__ dpy_p = dpi_p_dy + i0;

            for (int k = 0; k < K; ++k) {
                const std::size_t base = static_cast<std::size_t>(k) * ngrid2d + i0;
                const double* __restrict__ ub = bs_u + base;
                const double* __restrict__ vb = bs_v + base;
                const double* __restrict__ up = u_p + base;
                const double* __restrict__ vp = v_p + base;
                const double* __restrict__ dp = div_p + base;
                double* __restrict__ ak = A_p.data() + static_cast<std::size_t>(k) * TILE;
                double* __restrict__ dak = DA_p.data() + static_cast<std::size_t>(k) * TILE;
                const double ds = grid_.dsigma[k];
                for (int t = 0; t < len; ++t) {
                    const double a = ub[t] * dpx_p[t] + vb[t] * dpy_p[t]
                                   + up[t] * dpx_b[t] + vp[t] * dpy_b[t];
                    const double da = dp[t] + a;
                    ak[t] = a;
                    dak[t] = da;
                    S_p[t] += ds * da;
                }
            }

            double* __restrict__ dpi_out = dpi_dt_grid + i0;
            for (int t = 0; t < len; ++t) dpi_out[t] = -S_p[t];

            // Half-level sigdot_p in canonical top-to-bottom order
            double* __restrict__ sd0 = sigdot_p_tb.data();
            double* __restrict__ sdK = sigdot_p_tb.data() + static_cast<std::size_t>(K) * TILE;
            for (int t = 0; t < len; ++t) {
                sd0[t] = 0.0;
                sdK[t] = 0.0;
            }
            double cum[TILE];
            for (int t = 0; t < len; ++t) cum[t] = 0.0;
            for (int p = 0; p < K - 1; ++p) {
                const int k = grid_.top_to_bot[p];
                const double dsp = grid_.dsigma_tb[p];
                const double sh = grid_.sigma_half_tb[p + 1];
                const double* __restrict__ dak = DA_p.data() + static_cast<std::size_t>(k) * TILE;
                double* __restrict__ sdn = sigdot_p_tb.data() + static_cast<std::size_t>(p + 1) * TILE;
                for (int t = 0; t < len; ++t) {
                    cum[t] += dsp * dak[t];
                    sdn[t] = sh * S_p[t] - cum[t];
                }
            }

            // Perturbation (omega / p)'
            for (int k = 0; k < K; ++k) {
                const double* __restrict__ Wk = grid_.omega_W.data() + static_cast<std::size_t>(k) * K;
                const double* __restrict__ ak = A_p.data() + static_cast<std::size_t>(k) * TILE;
                double* __restrict__ ok = omega_p.data() + static_cast<std::size_t>(k) * TILE;
                for (int t = 0; t < len; ++t) ok[t] = ak[t];
                for (int l = 0; l < K; ++l) {
                    const double wkl = Wk[l];
                    if (wkl == 0.0) continue;
                    const double* __restrict__ dal = DA_p.data() + static_cast<std::size_t>(l) * TILE;
                    for (int t = 0; t < len; ++t) {
                        ok[t] -= wkl * dal[t];
                    }
                }
            }

            // Vertical advection + momentum/thermodynamic grid tendencies
            for (int p = 0; p < K; ++p) {
                const int k = grid_.top_to_bot[p];
                const std::size_t base = static_cast<std::size_t>(k) * ngrid2d + i0;
                const double inv_2ds = 0.5 / grid_.dsigma_tb[p];
                const double r_gas = grid_.r_gas;
                const double kappa = grid_.kappa;

                const double* __restrict__ ub = bs_u + base;
                const double* __restrict__ vb = bs_v + base;
                const double* __restrict__ etab = bs_abs_vor + base;
                const double* __restrict__ db = bs_div + base;
                const double* __restrict__ Tb = bs_T + base;
                const double* __restrict__ Tab = bs_T_anom + base;
                const double* __restrict__ opb = bs_op + base;

                const double* __restrict__ up = u_p + base;
                const double* __restrict__ vp = v_p + base;
                const double* __restrict__ zp = vor_p + base;
                const double* __restrict__ dp = div_p + base;
                const double* __restrict__ Tp = T_p + base;
                const double* __restrict__ ok = omega_p.data() + static_cast<std::size_t>(k) * TILE;

                double vadv_u[TILE], vadv_v[TILE], vadv_T[TILE];
                for (int t = 0; t < len; ++t) {
                    vadv_u[t] = 0.0;
                    vadv_v[t] = 0.0;
                    vadv_T[t] = 0.0;
                }

                if (p + 1 < K) {
                    const int k_dn = grid_.top_to_bot[p + 1];
                    const std::size_t bdn = static_cast<std::size_t>(k_dn) * ngrid2d + i0;
                    const double* __restrict__ ubd = bs_u + bdn;
                    const double* __restrict__ vbd = bs_v + bdn;
                    const double* __restrict__ Tbd = bs_T + bdn;
                    const double* __restrict__ upd = u_p + bdn;
                    const double* __restrict__ vpd = v_p + bdn;
                    const double* __restrict__ Tpd = T_p + bdn;
                    const double* __restrict__ sdb = bs_sd + static_cast<std::size_t>(p + 1) * ngrid2d + i0;
                    const double* __restrict__ sdp = sigdot_p_tb.data() + static_cast<std::size_t>(p + 1) * TILE;
                    for (int t = 0; t < len; ++t) {
                        vadv_u[t] += sdp[t] * (ubd[t] - ub[t]) + sdb[t] * (upd[t] - up[t]);
                        vadv_v[t] += sdp[t] * (vbd[t] - vb[t]) + sdb[t] * (vpd[t] - vp[t]);
                        vadv_T[t] += sdp[t] * (Tbd[t] - Tb[t]) + sdb[t] * (Tpd[t] - Tp[t]);
                    }
                }
                if (p > 0) {
                    const int k_up = grid_.top_to_bot[p - 1];
                    const std::size_t bup = static_cast<std::size_t>(k_up) * ngrid2d + i0;
                    const double* __restrict__ ubu = bs_u + bup;
                    const double* __restrict__ vbu = bs_v + bup;
                    const double* __restrict__ Tbu = bs_T + bup;
                    const double* __restrict__ upu = u_p + bup;
                    const double* __restrict__ vpu = v_p + bup;
                    const double* __restrict__ Tpu = T_p + bup;
                    const double* __restrict__ sdb = bs_sd + static_cast<std::size_t>(p) * ngrid2d + i0;
                    const double* __restrict__ sdp = sigdot_p_tb.data() + static_cast<std::size_t>(p) * TILE;
                    for (int t = 0; t < len; ++t) {
                        vadv_u[t] += sdp[t] * (ub[t] - ubu[t]) + sdb[t] * (up[t] - upu[t]);
                        vadv_v[t] += sdp[t] * (vb[t] - vbu[t]) + sdb[t] * (vp[t] - vpu[t]);
                        vadv_T[t] += sdp[t] * (Tb[t] - Tbu[t]) + sdb[t] * (Tp[t] - Tpu[t]);
                    }
                }

                double* __restrict__ Fu_k = Fu + base;
                double* __restrict__ Fv_k = Fv + base;
                double* __restrict__ KE_k = KE_p + base;
                double* __restrict__ Tfx_k = T_flux_x + base;
                double* __restrict__ Tfy_k = T_flux_y + base;
                double* __restrict__ Tsr_k = T_src + base;

                for (int t = 0; t < len; ++t) {
                    Fu_k[t] = etab[t] * vp[t] + zp[t] * vb[t] - inv_2ds * vadv_u[t]
                            - r_gas * (Tp[t] * dpx_b[t] + Tab[t] * dpx_p[t]);
                    Fv_k[t] = -etab[t] * up[t] - zp[t] * ub[t] - inv_2ds * vadv_v[t]
                            - r_gas * (Tp[t] * dpy_b[t] + Tab[t] * dpy_p[t]);
                    KE_k[t] = ub[t] * up[t] + vb[t] * vp[t];
                    Tfx_k[t] = ub[t] * Tp[t] + up[t] * Tab[t];
                    Tfy_k[t] = vb[t] * Tp[t] + vp[t] * Tab[t];
                    Tsr_k[t] = Tp[t] * db[t] + Tab[t] * dp[t] - inv_2ds * vadv_T[t]
                             + kappa * (Tb[t] * ok[t] + Tp[t] * opb[t]);
                }
            }
        }  // implicit barrier before Phase 3

        // Phase 3: Forward spherical harmonic transforms (grid -> spectral)
        #pragma omp for schedule(static) nowait
        for (int k = 0; k < K; ++k) {
            const std::size_t goff = static_cast<std::size_t>(k) * ngrid2d;
            const std::size_t soff = static_cast<std::size_t>(k) * nmodes;
            spec_.curl_div_2d(Fu + goff, Fv + goff, y_vor + soff, y_div + soff);
            spec_.g2s_2d(KE_p + goff, ke_spec + soff);
            spec_.curl_div_2d(T_flux_x + goff, T_flux_y + goff, nullptr, t_div_spec + soff);
            spec_.g2s_2d(T_src + goff, y_T + soff);
            double* __restrict__ yTk = y_T + soff;
            const double* __restrict__ tdk = t_div_spec + soff;
            for (int i = 0; i < nmodes; ++i) {
                yTk[i] -= tdk[i];
            }
        }
        #pragma omp single
        {
            spec_.g2s_2d(dpi_dt_grid, y_pi);
        }  // implicit barrier before Phase 4

        // Phase 4: Spectral geopotential, KE Laplacian, and linear damping
        #pragma omp for schedule(dynamic, 1)
        for (int m = 0; m <= T; ++m) {
            const int ncomp = (m == 0) ? 1 : 2;
            for (int n = m; n <= T; ++n) {
                const int ridx0 = grid_.real_idx(m, n);
                const double lam = grid_.lap[n];
                const double hd = hdiff_rate_[n];

                for (int c = 0; c < ncomp; ++c) {
                    const int idx = ridx0 + c;
                    const double pi_val = x_pi[idx];
                    if (n >= 1 && cfg_.pi_damping > 0.0) {
                        y_pi[idx] -= cfg_.pi_damping * pi_val;
                    }

                    for (int k = 0; k < K; ++k) {
                        const std::size_t off = static_cast<std::size_t>(k) * nmodes + idx;
                        y_vor[off] -= (cfg_.rayleigh_vor[k] + hd) * x_vor[off];

                        double phi = 0.0;
                        const double* __restrict__ Gk = grid_.hydro_G.data() + static_cast<std::size_t>(k) * K;
                        for (int l = 0; l < K; ++l) {
                            phi += Gk[l] * x_T[static_cast<std::size_t>(l) * nmodes + idx];
                        }
                        y_div[off] += -lam * (ke_spec[off] + phi + grid_.r_gas * bs_->T0[k] * pi_val)
                                      - (cfg_.rayleigh_div[k] + hd) * x_div[off];

                        y_T[off] -= (cfg_.newtonian_T[k] + hd) * x_T[off];
                    }
                }
            }
        }
    }

    // Non-singular gauge damping for unphysical n=0 modes of vor, div, pi
    for (int k = 0; k < K; ++k) {
        const std::size_t off0 = static_cast<std::size_t>(k) * nmodes;
        y_vor[off0] = safe_neg_diag(cfg_.rayleigh_vor[k]) * x_vor[off0];
        y_div[off0] = safe_neg_diag(cfg_.rayleigh_div[k]) * x_div[off0];
    }
    y_pi[0] = -pi0_damping_ * x_pi[0];
}

void LinearOperator::apply_linear_gw(const double* x, double* y) const {
    if (!bs_) {
        throw std::runtime_error("LinearOperator::apply_linear_gw: basic state not set");
    }
    const int K = grid_.nlev;
    const int nmodes = grid_.nmodes;
    const int T = grid_.T;
    const int dim = gw_dim_;

    const double* x_vor = x;
    const double* x_div = x + static_cast<std::size_t>(K) * nmodes;
    const double* x_T = x + static_cast<std::size_t>(2 * K) * nmodes;
    const double* x_pi = x + static_cast<std::size_t>(3 * K) * nmodes;

    double* y_vor = y;
    double* y_div = y + static_cast<std::size_t>(K) * nmodes;
    double* y_T = y + static_cast<std::size_t>(2 * K) * nmodes;
    double* y_pi = y + static_cast<std::size_t>(3 * K) * nmodes;

    #pragma omp parallel
    {
        std::vector<double> xv(static_cast<std::size_t>(dim));
        #pragma omp for schedule(dynamic, 1)
        for (int m = 0; m <= T; ++m) {
            const int ncomp = (m == 0) ? 1 : 2;
            for (int n = m; n <= T; ++n) {
                const int ridx0 = grid_.real_idx(m, n);
                const double hd = hdiff_rate_[n];
                const double* M = gw_mat_.data() + static_cast<std::size_t>(n) * dim * dim;

                for (int c = 0; c < ncomp; ++c) {
                    const int idx = ridx0 + c;
                    for (int k = 0; k < K; ++k) {
                        const std::size_t off = static_cast<std::size_t>(k) * nmodes + idx;
                        y_vor[off] = (n == 0)
                            ? (safe_neg_diag(cfg_.rayleigh_vor[k]) * x_vor[off])
                            : (-(cfg_.rayleigh_vor[k] + hd) * x_vor[off]);
                        xv[k] = x_div[off];
                        xv[K + k] = x_T[off];
                    }
                    xv[2 * K] = x_pi[idx];

                    for (int i = 0; i < dim; ++i) {
                        double sum = 0.0;
                        const double* row = M + static_cast<std::size_t>(i) * dim;
                        for (int j = 0; j < dim; ++j) sum += row[j] * xv[j];
                        if (i < K) {
                            y_div[static_cast<std::size_t>(i) * nmodes + idx] = sum;
                        } else if (i < 2 * K) {
                            y_T[static_cast<std::size_t>(i - K) * nmodes + idx] = sum;
                        } else {
                            y_pi[idx] = sum;
                        }
                    }
                }
            }
        }
    }
}

void LinearOperator::build_coriolis_preconditioner() {
    if (!bs_) {
        throw std::runtime_error("LinearOperator::build_coriolis_preconditioner: basic state not set");
    }

    const int K = grid_.nlev;
    const int T = grid_.T;
    const int nc = grid_.ncomplex;
    const int B = blk_dim_;  // K + 1

    use_zonal_adv_precond_ = (!bs_->is_rest && T >= 1);
    n_schur_ = use_zonal_adv_precond_ ? std::min(T, kDefaultSchurCutoff) : 0;
    m_schur_ = n_schur_;

    // Build compact BTD mode mapping for modes solved by the cdouble Thomas block-tridiagonal path:
    //   Resting state: all active modes (m = 0..T, n = max(1, m)..T).
    //   Non-resting state: m == 0 (n = 1..T); non-resting m >= 1 BTD modes (n > n_schur_ and m > n_schur_)
    //   are stored in the paired 2B x 2B cfloat block-tridiagonal tables p2_*.
    btd_idx_.assign(static_cast<std::size_t>(nc), -1);
    int n_btd_modes = 0;
    const int m_cdouble_max = use_zonal_adv_precond_ ? 0 : T;
    for (int m = 0; m <= m_cdouble_max; ++m) {
        const int n_start = std::max(1, m);
        for (int n = n_start; n <= T; ++n) {
            btd_idx_[static_cast<std::size_t>(grid_.complex_idx(m, n))] = n_btd_modes++;
        }
    }

    btd_lu_.assign(static_cast<std::size_t>(n_btd_modes) * B * B, cdouble(0.0, 0.0));
    btd_lu_.shrink_to_fit();
    btd_piv_.assign(static_cast<std::size_t>(n_btd_modes) * B, 0);
    btd_piv_.shrink_to_fit();
    btd_sub_.assign(static_cast<std::size_t>(n_btd_modes) * K, cdouble(0.0, 0.0));
    btd_sub_.shrink_to_fit();
    btd_sup_.assign(static_cast<std::size_t>(n_btd_modes) * K, cdouble(0.0, 0.0));
    btd_sup_.shrink_to_fit();

    if (use_zonal_adv_precond_) {
        p2_chain_off_.assign(static_cast<std::size_t>(2 * T + 1), 0);
        p2_meta_.clear();
        std::size_t p2_lu_tot = 0;
        std::size_t p2_piv_tot = 0;
        std::size_t p2_sub_tot = 0;
        std::size_t p2_sup_tot = 0;
        std::size_t p2_up_tot = 0;
        for (int m = 1; m <= T; ++m) {
            const int n_btd_start = (m <= m_schur_) ? (n_schur_ + 1) : m;
            for (int parity = 0; parity < 2; ++parity) {
                const int cid = (m - 1) * 2 + parity;
                p2_chain_off_[static_cast<std::size_t>(cid)] = static_cast<int>(p2_meta_.size());
                const int n0 = n_btd_start + parity;
                if (n0 > T) continue;
                const int nlen = (T - n0) / 2 + 1;
                const int ng = (nlen + 1) / 2;
                const int n_seam_cnt = (m <= m_schur_ && n0 - 2 >= m)
                    ? std::min(2, (n0 - m) / 2)
                    : 0;
                for (int g = 0; g < ng; ++g) {
                    const int cnt = std::min(2, nlen - 2 * g);
                    const int dim = cnt * B;
                    const int prev_dim = (g > 0) ? (2 * B) : (n_seam_cnt * B);
                    const int next_dim = (g + 1 < ng) ? (std::min(2, nlen - 2 * (g + 1)) * B) : 0;
                    P2BlockMeta meta;
                    meta.lu_off = p2_lu_tot;
                    meta.piv_off = p2_piv_tot;
                    meta.sub_off = p2_sub_tot;
                    meta.sup_off = p2_sup_tot;
                    meta.up_off = p2_up_tot;
                    meta.dim = dim;
                    meta.prev_dim = prev_dim;
                    meta.next_dim = next_dim;
                    p2_meta_.push_back(meta);
                    p2_lu_tot += static_cast<std::size_t>(dim) * dim;
                    p2_piv_tot += static_cast<std::size_t>(dim);
                    p2_sub_tot += static_cast<std::size_t>(dim) * prev_dim;
                    p2_sup_tot += static_cast<std::size_t>(dim) * next_dim;
                    if (g == 0 && prev_dim > 0) {
                        p2_up_tot += static_cast<std::size_t>(prev_dim) * dim;
                    }
                }
            }
        }
        p2_chain_off_[static_cast<std::size_t>(2 * T)] = static_cast<int>(p2_meta_.size());
        p2_meta_.shrink_to_fit();
        p2_lu_.assign(p2_lu_tot, cfloat(0.0f, 0.0f));
        p2_lu_.shrink_to_fit();
        p2_piv_.assign(p2_piv_tot, 0);
        p2_piv_.shrink_to_fit();
        p2_sub_.assign(p2_sub_tot, cfloat(0.0f, 0.0f));
        p2_sub_.shrink_to_fit();
        p2_sup_.assign(p2_sup_tot, cfloat(0.0f, 0.0f));
        p2_sup_.shrink_to_fit();
        p2_seam_up_.assign(p2_up_tot, cfloat(0.0f, 0.0f));
        p2_seam_up_.shrink_to_fit();
    } else {
        p2_chain_off_.clear(); p2_chain_off_.shrink_to_fit();
        p2_meta_.clear(); p2_meta_.shrink_to_fit();
        p2_lu_.clear(); p2_lu_.shrink_to_fit();
        p2_piv_.clear(); p2_piv_.shrink_to_fit();
        p2_sub_.clear(); p2_sub_.shrink_to_fit();
        p2_sup_.clear(); p2_sup_.shrink_to_fit();
        p2_seam_up_.clear(); p2_seam_up_.shrink_to_fit();
    }

    // Precompute zonal-mean omega_z(k, lat) = u_zonal / (a cos phi) and
    // beta_eff(k, lat) = (d(eta_zonal)/dy) / (a cos phi) for non-resting basic states.
    const int nlat = grid_.nlat;
    const int nlon = grid_.nlon;
    const int n2d = nlat * nlon;
    std::vector<double> omega_z;
    std::vector<double> beta_eff;
    std::vector<double> dTdy_eff;
    std::vector<double> omega_z_mean;

    if (use_zonal_adv_precond_) {
        omega_z.assign(static_cast<std::size_t>(K) * nlat, 0.0);
        beta_eff.assign(static_cast<std::size_t>(K) * nlat, 0.0);
        dTdy_eff.assign(static_cast<std::size_t>(K) * nlat, 0.0);
        omega_z_mean.assign(static_cast<std::size_t>(nlat), 0.0);

        const double inv_nlon = 1.0 / static_cast<double>(nlon);
        const double inv_a = 1.0 / grid_.radius;

        #pragma omp parallel
        {
            std::vector<double> tmp_spec(static_cast<std::size_t>(grid_.nmodes), 0.0);
            std::vector<double> df_dx(static_cast<std::size_t>(n2d), 0.0);
            std::vector<double> deta_dy(static_cast<std::size_t>(n2d), 0.0);
            std::vector<double> dT_dy(static_cast<std::size_t>(n2d), 0.0);

            #pragma omp for schedule(static)
            for (int k = 0; k < K; ++k) {
                const double* uk = bs_->u.data() + static_cast<std::size_t>(k) * n2d;
                const double* etak = bs_->abs_vor.data() + static_cast<std::size_t>(k) * n2d;
                const double* Tk = bs_->T.data() + static_cast<std::size_t>(k) * n2d;
                spec_.g2s_2d(etak, tmp_spec.data());
                spec_.grad_2d(tmp_spec.data(), df_dx.data(), deta_dy.data());
                spec_.g2s_2d(Tk, tmp_spec.data());
                spec_.grad_2d(tmp_spec.data(), df_dx.data(), dT_dy.data());

                double* oz = omega_z.data() + static_cast<std::size_t>(k) * nlat;
                double* be = beta_eff.data() + static_cast<std::size_t>(k) * nlat;
                double* dt = dTdy_eff.data() + static_cast<std::size_t>(k) * nlat;
                for (int j = 0; j < nlat; ++j) {
                    double usum = 0.0;
                    double dsum = 0.0;
                    double tsum = 0.0;
                    const double* ukj = uk + static_cast<std::size_t>(j) * nlon;
                    const double* dyj = deta_dy.data() + static_cast<std::size_t>(j) * nlon;
                    const double* tyj = dT_dy.data() + static_cast<std::size_t>(j) * nlon;
                    for (int i = 0; i < nlon; ++i) {
                        usum += ukj[i];
                        dsum += dyj[i];
                        tsum += tyj[i];
                    }
                    const double inv_a_cos = inv_a / grid_.coslat[static_cast<std::size_t>(j)];
                    oz[j] = (usum * inv_nlon) * inv_a_cos;
                    be[j] = (dsum * inv_nlon) * inv_a_cos;
                    dt[j] = (tsum * inv_nlon) * inv_a_cos;
                }
            }
        }
        for (int k = 0; k < K; ++k) {
            const double dsk = grid_.dsigma[k];
            const double* oz = omega_z.data() + static_cast<std::size_t>(k) * nlat;
            for (int j = 0; j < nlat; ++j) {
                omega_z_mean[j] += dsk * oz[j];
            }
        }

        // Allocate zonal-mean L_vor(m, k) and L_T(m, k) LU tables for m = 1..T
        zonal_mat_offset_.assign(static_cast<std::size_t>(T + 2), 0);
        zonal_piv_offset_.assign(static_cast<std::size_t>(T + 2), 0);
        std::size_t mat_tot = 0;
        std::size_t piv_tot = 0;
        for (int m = 1; m <= T; ++m) {
            zonal_mat_offset_[static_cast<std::size_t>(m)] = mat_tot;
            zonal_piv_offset_[static_cast<std::size_t>(m)] = piv_tot;
            const std::size_t Nm = static_cast<std::size_t>(T - m + 1);
            mat_tot += static_cast<std::size_t>(K) * Nm * Nm;
            piv_tot += static_cast<std::size_t>(K) * Nm;
        }
        zonal_mat_offset_[static_cast<std::size_t>(T + 1)] = mat_tot;
        zonal_piv_offset_[static_cast<std::size_t>(T + 1)] = piv_tot;

        Lvor_lu_.assign(mat_tot, cdouble(0.0, 0.0));
        Lvor_piv_.assign(piv_tot, 0);
        LT_lu_.assign(mat_tot, cdouble(0.0, 0.0));
        LT_piv_.assign(piv_tot, 0);
        CTv_im_.assign(mat_tot, 0.0);

        // Allocate exact (D, pi) Schur-complement LU in complex<float> for 1 <= m <= n <= n_schur_
        schur_mat_offset_.assign(static_cast<std::size_t>(m_schur_ + 2), 0);
        schur_piv_offset_.assign(static_cast<std::size_t>(m_schur_ + 2), 0);
        std::size_t smat_tot = 0;
        std::size_t spiv_tot = 0;
        for (int m = 1; m <= m_schur_; ++m) {
            schur_mat_offset_[static_cast<std::size_t>(m)] = smat_tot;
            schur_piv_offset_[static_cast<std::size_t>(m)] = spiv_tot;
            const std::size_t Nm_s = static_cast<std::size_t>(n_schur_ - m + 1);
            const std::size_t Mdim = static_cast<std::size_t>(B) * Nm_s;
            smat_tot += Mdim * Mdim;
            spiv_tot += Mdim;
        }
        schur_mat_offset_[static_cast<std::size_t>(m_schur_ + 1)] = smat_tot;
        schur_piv_offset_[static_cast<std::size_t>(m_schur_ + 1)] = spiv_tot;
        schur_lu_.assign(smat_tot, cfloat(0.0f, 0.0f));
        schur_lu_.shrink_to_fit();
        schur_piv_.assign(spiv_tot, 0);
        schur_piv_.shrink_to_fit();
    } else {
        m_schur_ = 0;
        n_schur_ = 0;
        zonal_mat_offset_.clear(); zonal_mat_offset_.shrink_to_fit();
        zonal_piv_offset_.clear(); zonal_piv_offset_.shrink_to_fit();
        Lvor_lu_.clear(); Lvor_lu_.shrink_to_fit();
        Lvor_piv_.clear(); Lvor_piv_.shrink_to_fit();
        LT_lu_.clear(); LT_lu_.shrink_to_fit();
        LT_piv_.clear(); LT_piv_.shrink_to_fit();
        CTv_im_.clear(); CTv_im_.shrink_to_fit();
        schur_mat_offset_.clear(); schur_mat_offset_.shrink_to_fit();
        schur_piv_offset_.clear(); schur_piv_offset_.shrink_to_fit();
        schur_lu_.clear(); schur_lu_.shrink_to_fit();
        schur_piv_.clear(); schur_piv_.shrink_to_fit();
    }

    auto vor_diag = [&](int m, int n, int k) -> cdouble {
        const double re = -(cfg_.rayleigh_vor[k] + hdiff_rate_[n]);
        const double im = (m > 0)
            ? (cor_beta_[grid_.complex_idx(m, n)] - static_cast<double>(m) * bs_->omega_bar[k])
            : 0.0;
        return cdouble(re, im);
    };
    auto div_diag = [&](int m, int n, int k) -> cdouble {
        const double re = -(cfg_.rayleigh_div[k] + hdiff_rate_[n]);
        const double im = (m > 0)
            ? (cor_beta_[grid_.complex_idx(m, n)] - static_cast<double>(m) * bs_->omega_bar[k])
            : 0.0;
        return cdouble(re, im);
    };
    auto temp_diag = [&](int m, int n, int k) -> cdouble {
        const double re = -(cfg_.newtonian_T[k] + hdiff_rate_[n]);
        const double im = (m > 0) ? (-static_cast<double>(m) * bs_->omega_bar[k]) : 0.0;
        return cdouble(re, im);
    };

    #pragma omp parallel for schedule(dynamic, 1)
    for (int m = 0; m <= T; ++m) {
        const int n_min = std::max(1, m);
        const int Nm = T - m + 1;
        std::vector<cdouble> Bmat(static_cast<std::size_t>(B * B));
        std::vector<cdouble> tmp_col(static_cast<std::size_t>(B));
        std::vector<cdouble> tmp_x(static_cast<std::size_t>(B));
        std::vector<cdouble> Wmat(static_cast<std::size_t>(B * K));

        // For non-resting basic states with m >= 1, build and factor L_vor(m, k), L_T(m, k),
        // the dense Schur block (1 <= m <= n <= n_schur_), and the paired 2B x 2B BTD blocks.
        if (use_zonal_adv_precond_ && m >= 1) {
            std::vector<double> M_om(static_cast<std::size_t>(Nm * Nm), 0.0);
            std::vector<double> M_be(static_cast<std::size_t>(Nm * Nm), 0.0);
            std::vector<double> M_dT(static_cast<std::size_t>(Nm * Nm), 0.0);
            std::vector<cdouble> e_rhs(static_cast<std::size_t>(Nm));
            std::vector<cdouble> e_tmp(static_cast<std::size_t>(Nm));

            const std::size_t m_mat_off = zonal_mat_offset_[static_cast<std::size_t>(m)];
            const std::size_t m_piv_off = zonal_piv_offset_[static_cast<std::size_t>(m)];
            const double md = static_cast<double>(m);

            const bool build_exact_schur = (m <= m_schur_);
            const int Nm_s = build_exact_schur ? (n_schur_ - m + 1) : 0;
            const int Mdim = B * Nm_s;
            cfloat* Smat = build_exact_schur
                ? (schur_lu_.data() + schur_mat_offset_[static_cast<std::size_t>(m)])
                : nullptr;
            int* Spiv = build_exact_schur
                ? (schur_piv_.data() + schur_piv_offset_[static_cast<std::size_t>(m)])
                : nullptr;
            if (build_exact_schur) {
                std::fill(Smat, Smat + static_cast<std::size_t>(Mdim) * Mdim, cfloat(0.0f, 0.0f));
            }

            const int n_btd_start = build_exact_schur ? (n_schur_ + 1) : m;
            const bool has_p2 = (n_btd_start <= T);

            std::vector<cdouble> T_inv_all(static_cast<std::size_t>(K) * Nm * Nm, cdouble(0.0, 0.0));
            std::vector<cdouble> V_inv(static_cast<std::size_t>(Nm) * Nm);
            std::vector<cdouble> CV_tmp(static_cast<std::size_t>(Nm) * Nm);
            std::vector<cdouble> Q_baroc(static_cast<std::size_t>(Nm) * Nm);

            // Helper to iterate over all (row_i, col_j) pairs belonging to paired BTD blocks for this m
            auto for_each_p2_pair = [&](auto&& fn) {
                if (!has_p2) return;
                for (int parity = 0; parity < 2; ++parity) {
                    const int cid = (m - 1) * 2 + parity;
                    const int g0 = p2_chain_off_[static_cast<std::size_t>(cid)];
                    const int g1 = p2_chain_off_[static_cast<std::size_t>(cid + 1)];
                    const int n0 = n_btd_start + parity;
                    const int n_seam_cnt = (build_exact_schur && n0 - 2 >= m)
                        ? std::min(2, (n0 - m) / 2)
                        : 0;
                    for (int gid = g0; gid < g1; ++gid) {
                        const int g = gid - g0;
                        const P2BlockMeta& meta = p2_meta_[static_cast<std::size_t>(gid)];
                        const int cnt = meta.dim / B;
                        cfloat* Blu = p2_lu_.data() + meta.lu_off;
                        cfloat* Asub = p2_sub_.data() + meta.sub_off;
                        cfloat* Csup = p2_sup_.data() + meta.sup_off;
                        // Diagonal block B_g
                        for (int a = 0; a < cnt; ++a) {
                            const int ni = n0 + 2 * (2 * g + a);
                            for (int b = 0; b < cnt; ++b) {
                                const int nj = n0 + 2 * (2 * g + b);
                                fn(ni - m, nj - m, Blu, meta.dim, a * B, b * B);
                            }
                        }
                        // Sub-diagonal block A_g (or seam blocks S_21 and S_12 at g == 0)
                        if (meta.prev_dim > 0) {
                            const int pcnt = meta.prev_dim / B;
                            const int n_prev0 = (g > 0)
                                ? (n0 + 2 * (2 * (g - 1)))
                                : (n0 - 2 * n_seam_cnt);
                            for (int a = 0; a < cnt; ++a) {
                                const int ni = n0 + 2 * (2 * g + a);
                                for (int b = 0; b < pcnt; ++b) {
                                    const int nj = n_prev0 + 2 * b;
                                    fn(ni - m, nj - m, Asub, meta.prev_dim, a * B, b * B);
                                }
                            }
                            if (g == 0) {
                                cfloat* Sup_seam = p2_seam_up_.data() + meta.up_off;
                                for (int b = 0; b < pcnt; ++b) {
                                    const int ni = n_prev0 + 2 * b;
                                    for (int a = 0; a < cnt; ++a) {
                                        const int nj = n0 + 2 * a;
                                        fn(ni - m, nj - m, Sup_seam, meta.dim, b * B, a * B);
                                    }
                                }
                            }
                        }
                        // Super-diagonal block C_g
                        if (meta.next_dim > 0) {
                            const int ncnt = meta.next_dim / B;
                            const int n_next0 = n0 + 2 * (2 * (g + 1));
                            for (int a = 0; a < cnt; ++a) {
                                const int ni = n0 + 2 * (2 * g + a);
                                for (int b = 0; b < ncnt; ++b) {
                                    const int nj = n_next0 + 2 * b;
                                    fn(ni - m, nj - m, Csup, meta.next_dim, a * B, b * B);
                                }
                            }
                        }
                    }
                }
            };

            for (int k = 0; k < K; ++k) {
                spec_.zonal_projection_matrix(
                    m, omega_z.data() + static_cast<std::size_t>(k) * nlat, M_om.data()
                );
                spec_.zonal_projection_matrix(
                    m, beta_eff.data() + static_cast<std::size_t>(k) * nlat, M_be.data()
                );
                spec_.zonal_projection_matrix(
                    m, dTdy_eff.data() + static_cast<std::size_t>(k) * nlat, M_dT.data()
                );

                cdouble* Lvor = Lvor_lu_.data() + m_mat_off + static_cast<std::size_t>(k) * Nm * Nm;
                int* pvor = Lvor_piv_.data() + m_piv_off + static_cast<std::size_t>(k) * Nm;
                cdouble* LT = LT_lu_.data() + m_mat_off + static_cast<std::size_t>(k) * Nm * Nm;
                int* pT = LT_piv_.data() + m_piv_off + static_cast<std::size_t>(k) * Nm;
                double* CTv = CTv_im_.data() + m_mat_off + static_cast<std::size_t>(k) * Nm * Nm;

                for (int i = 0; i < Nm; ++i) {
                    const int ni = m + i;
                    for (int j = 0; j < Nm; ++j) {
                        const int nj = m + j;
                        const double om_ij = M_om[i * Nm + j];
                        const double be_ij = M_be[i * Nm + j];
                        const double re_v = (i == j) ? -(cfg_.rayleigh_vor[k] + hdiff_rate_[ni]) : 0.0;
                        const double im_v = -md * (om_ij + be_ij * grid_.inv_lap[nj]);
                        Lvor[i * Nm + j] = cdouble(re_v, im_v);

                        const double re_t = (i == j) ? -(cfg_.newtonian_T[k] + hdiff_rate_[ni]) : 0.0;
                        const double im_t = -md * om_ij;
                        LT[i * Nm + j] = cdouble(re_t, im_t);

                        CTv[i * Nm + j] = -md * M_dT[i * Nm + j] * grid_.inv_lap[nj];
                    }
                }

                lu_factor_cplx(Nm, Lvor, pvor);
                lu_factor_cplx(Nm, LT, pT);

                cdouble* Tinv_k = T_inv_all.data() + static_cast<std::size_t>(k) * Nm * Nm;
                for (int j = 0; j < Nm; ++j) {
                    std::fill(e_rhs.begin(), e_rhs.end(), cdouble(0.0, 0.0));
                    e_rhs[j] = cdouble(1.0, 0.0);
                    lu_solve_cplx(Nm, Lvor, pvor, e_rhs.data(), e_tmp.data());
                    for (int i = 0; i < Nm; ++i) V_inv[i * Nm + j] = e_rhs[i];

                    std::fill(e_rhs.begin(), e_rhs.end(), cdouble(0.0, 0.0));
                    e_rhs[j] = cdouble(1.0, 0.0);
                    lu_solve_cplx(Nm, LT, pT, e_rhs.data(), e_tmp.data());
                    for (int i = 0; i < Nm; ++i) Tinv_k[i * Nm + j] = e_rhs[i];
                }

                auto eval_div_entry = [&](int i, int j) -> cdouble {
                    const int ni = m + i;
                    const int nj = m + j;
                    const int ci = grid_.complex_idx(m, ni);
                    const double cmi = cor_minus_[ci];
                    const double cpi = cor_plus_[ci];
                    cdouble val(
                        (i == j) ? -(cfg_.rayleigh_div[k] + hdiff_rate_[ni]) : 0.0,
                        ((i == j) ? cor_beta_[ci] : 0.0) - md * M_om[i * Nm + j]
                    );
                    const double c_to_jm1 = (j > 0) ? cor_plus_[grid_.complex_idx(m, nj - 1)] : 0.0;
                    const double c_to_jp1 = (j + 1 < Nm) ? cor_minus_[grid_.complex_idx(m, nj + 1)] : 0.0;
                    if (cmi != 0.0 && i > 0) {
                        if (c_to_jm1 != 0.0) val += (cmi * c_to_jm1) * V_inv[(i - 1) * Nm + (j - 1)];
                        if (c_to_jp1 != 0.0) val += (cmi * c_to_jp1) * V_inv[(i - 1) * Nm + (j + 1)];
                    }
                    if (cpi != 0.0 && i + 1 < Nm) {
                        if (c_to_jm1 != 0.0) val += (cpi * c_to_jm1) * V_inv[(i + 1) * Nm + (j - 1)];
                        if (c_to_jp1 != 0.0) val += (cpi * c_to_jp1) * V_inv[(i + 1) * Nm + (j + 1)];
                    }
                    return val;
                };

                // Baroclinic Schur contribution from C_Tv(k):
                //   Q_baroc = T_inv(k) * (i * CTv_im(k)) * V_inv(k)
                for (int i = 0; i < Nm; ++i) {
                    const double* CTv_row = CTv + static_cast<std::size_t>(i) * Nm;
                    for (int j = 0; j < Nm; ++j) {
                        cdouble s(0.0, 0.0);
                        for (int r = 0; r < Nm; ++r) {
                            const double c_im = CTv_row[r];
                            if (c_im != 0.0) {
                                const cdouble v = V_inv[static_cast<std::size_t>(r) * Nm + j];
                                s += cdouble(-c_im * v.imag(), c_im * v.real());
                            }
                        }
                        CV_tmp[static_cast<std::size_t>(i) * Nm + j] = s;
                    }
                }
                for (int i = 0; i < Nm; ++i) {
                    const cdouble* Ti_row = Tinv_k + static_cast<std::size_t>(i) * Nm;
                    for (int j = 0; j < Nm; ++j) {
                        cdouble s(0.0, 0.0);
                        for (int r = 0; r < Nm; ++r) {
                            s += Ti_row[r] * CV_tmp[static_cast<std::size_t>(r) * Nm + j];
                        }
                        Q_baroc[static_cast<std::size_t>(i) * Nm + j] = s;
                    }
                }

                auto eval_q_cvd = [&](int i, int j) -> cdouble {
                    const int nj = m + j;
                    const cdouble* Qrow = Q_baroc.data() + static_cast<std::size_t>(i) * Nm;
                    cdouble val(0.0, 0.0);
                    if (j > 0) val += cor_plus_[grid_.complex_idx(m, nj - 1)] * Qrow[j - 1];
                    if (j + 1 < Nm) val += cor_minus_[grid_.complex_idx(m, nj + 1)] * Qrow[j + 1];
                    return val;
                };

                if (build_exact_schur) {
                    for (int i = 0; i < Nm_s; ++i) {
                        const int ni = m + i;
                        const std::size_t row_off = static_cast<std::size_t>(k * Nm_s + i) * Mdim + static_cast<std::size_t>(k) * Nm_s;
                        for (int j = 0; j < Nm_s; ++j) {
                            const cdouble val = eval_div_entry(i, j);
                            Smat[row_off + j] += cfloat(static_cast<float>(val.real()), static_cast<float>(val.imag()));
                        }
                        const float pi_coef = static_cast<float>(-grid_.lap[ni] * grid_.r_gas * bs_->T0[k]);
                        Smat[static_cast<std::size_t>(k * Nm_s + i) * Mdim + static_cast<std::size_t>(K * Nm_s + i)] = cfloat(pi_coef, 0.0f);
                    }
                    for (int k_row = 0; k_row < K; ++k_row) {
                        const double g_rk = grid_.hydro_G[static_cast<std::size_t>(k_row) * K + k];
                        if (g_rk == 0.0) continue;
                        for (int i = 0; i < Nm_s; ++i) {
                            const double coef = grid_.lap[m + i] * g_rk;
                            cfloat* Srow = Smat + static_cast<std::size_t>(k_row * Nm_s + i) * Mdim + static_cast<std::size_t>(k) * Nm_s;
                            for (int j = 0; j < Nm_s; ++j) {
                                const cdouble val = coef * eval_q_cvd(i, j);
                                Srow[j] += cfloat(static_cast<float>(val.real()), static_cast<float>(val.imag()));
                            }
                        }
                    }
                }

                // Accumulate level-k (L_div + C_dv V_inv C_vd), pi_coef, and Q_baroc into paired BTD blocks
                for_each_p2_pair([&](int i, int j, cfloat* dst, int stride, int roff, int coff) {
                    const cdouble dval = eval_div_entry(i, j);
                    dst[static_cast<std::size_t>(roff + k) * stride + (coff + k)] +=
                        cfloat(static_cast<float>(dval.real()), static_cast<float>(dval.imag()));
                    if (i == j) {
                        const float pi_coef = static_cast<float>(-grid_.lap[m + i] * grid_.r_gas * bs_->T0[k]);
                        dst[static_cast<std::size_t>(roff + k) * stride + (coff + K)] = cfloat(pi_coef, 0.0f);
                    }
                    const cdouble qv = eval_q_cvd(i, j);
                    const double lam_i = grid_.lap[m + i];
                    for (int k_row = 0; k_row < K; ++k_row) {
                        const double g_rk = grid_.hydro_G[static_cast<std::size_t>(k_row) * K + k];
                        if (g_rk == 0.0) continue;
                        const cdouble bv = (lam_i * g_rk) * qv;
                        dst[static_cast<std::size_t>(roff + k_row) * stride + (coff + k)] +=
                            cfloat(static_cast<float>(bv.real()), static_cast<float>(bv.imag()));
                    }
                });
            }

            spec_.zonal_projection_matrix(m, omega_z_mean.data(), M_om.data());

            if (build_exact_schur) {
                // Add gravity-wave Schur complement: +lam[m+i] * sum_q G[k, q] * T_inv(q)[i, j] * C_gw[q, l]
                for (int k = 0; k < K; ++k) {
                    const double* Gk = grid_.hydro_G.data() + static_cast<std::size_t>(k) * K;
                    for (int l = 0; l < K; ++l) {
                        for (int i = 0; i < Nm_s; ++i) {
                            const double lam_i = grid_.lap[m + i];
                            cfloat* Srow = Smat + static_cast<std::size_t>(k * Nm_s + i) * Mdim + static_cast<std::size_t>(l) * Nm_s;
                            for (int j = 0; j < Nm_s; ++j) {
                                cdouble s(0.0, 0.0);
                                for (int q = 0; q < K; ++q) {
                                    const double gc = Gk[q] * C_gw_[static_cast<std::size_t>(q) * K + l];
                                    if (gc != 0.0) {
                                        s += gc * T_inv_all[(static_cast<std::size_t>(q) * Nm + i) * Nm + j];
                                    }
                                }
                                s *= lam_i;
                                Srow[j] += cfloat(static_cast<float>(s.real()), static_cast<float>(s.imag()));
                            }
                        }
                    }
                }
                for (int i = 0; i < Nm_s; ++i) {
                    cfloat* Srow = Smat + static_cast<std::size_t>(K * Nm_s + i) * Mdim;
                    for (int l = 0; l < K; ++l) {
                        Srow[l * Nm_s + i] = cfloat(static_cast<float>(-grid_.dsigma[l]), 0.0f);
                    }
                    for (int j = 0; j < Nm_s; ++j) {
                        const float re = (i == j) ? static_cast<float>(-cfg_.pi_damping) : 0.0f;
                        const float im = static_cast<float>(-md * M_om[i * Nm + j]);
                        Srow[K * Nm_s + j] = cfloat(re, im);
                    }
                }
            }

            // Finish paired BTD blocks (gravity-wave + pi rows) and run reverse-Thomas block-LU per parity,
            // folding the exact tail Schur complement (-S_12 * B_tilde_0^{-1} * S_21) into Smat before LU.
            if (has_p2) {
                for_each_p2_pair([&](int i, int j, cfloat* dst, int stride, int roff, int coff) {
                    const double lam_i = grid_.lap[m + i];
                    for (int k = 0; k < K; ++k) {
                        const double* Gk = grid_.hydro_G.data() + static_cast<std::size_t>(k) * K;
                        cfloat* drow = dst + static_cast<std::size_t>(roff + k) * stride + coff;
                        for (int l = 0; l < K; ++l) {
                            cdouble s(0.0, 0.0);
                            for (int q = 0; q < K; ++q) {
                                const double gc = Gk[q] * C_gw_[static_cast<std::size_t>(q) * K + l];
                                if (gc != 0.0) {
                                    s += gc * T_inv_all[(static_cast<std::size_t>(q) * Nm + i) * Nm + j];
                                }
                            }
                            s *= lam_i;
                            drow[l] += cfloat(static_cast<float>(s.real()), static_cast<float>(s.imag()));
                        }
                    }
                    cfloat* pi_row = dst + static_cast<std::size_t>(roff + K) * stride + coff;
                    if (i == j) {
                        for (int l = 0; l < K; ++l) {
                            pi_row[l] = cfloat(static_cast<float>(-grid_.dsigma[l]), 0.0f);
                        }
                    }
                    const float re = (i == j) ? static_cast<float>(-cfg_.pi_damping) : 0.0f;
                    const float im = static_cast<float>(-md * M_om[i * Nm + j]);
                    pi_row[K] = cfloat(re, im);
                });

                std::vector<cfloat> p2_col(static_cast<std::size_t>(2 * B));
                std::vector<cfloat> p2_tmp(static_cast<std::size_t>(2 * B));
                std::vector<cfloat> p2_W(static_cast<std::size_t>(4 * B * B));

                for (int parity = 0; parity < 2; ++parity) {
                    const int cid = (m - 1) * 2 + parity;
                    const int g0 = p2_chain_off_[static_cast<std::size_t>(cid)];
                    const int g1 = p2_chain_off_[static_cast<std::size_t>(cid + 1)];
                    if (g0 == g1) continue;
                    // Reverse-Thomas elimination from g = g1 - 1 down to g0:
                    //   B_tilde_g = B_g - C_g * B_tilde_{g+1}^{-1} * A_{g+1}
                    for (int gid = g1 - 1; gid >= g0; --gid) {
                        const P2BlockMeta& meta = p2_meta_[static_cast<std::size_t>(gid)];
                        cfloat* Blu = p2_lu_.data() + meta.lu_off;
                        int* Bpiv = p2_piv_.data() + meta.piv_off;
                        if (gid + 1 < g1) {
                            const P2BlockMeta& nmeta = p2_meta_[static_cast<std::size_t>(gid + 1)];
                            const cfloat* LU_next = p2_lu_.data() + nmeta.lu_off;
                            const int* piv_next = p2_piv_.data() + nmeta.piv_off;
                            const cfloat* Anext = p2_sub_.data() + nmeta.sub_off;
                            const cfloat* Ccur = p2_sup_.data() + meta.sup_off;
                            const int dn = nmeta.dim;
                            const int dc = meta.dim;
                            // Solve LU_next * W[:, l] = Anext[:, l] for l = 0..dc-1
                            for (int l = 0; l < dc; ++l) {
                                for (int r = 0; r < dn; ++r) p2_col[r] = Anext[static_cast<std::size_t>(r) * dc + l];
                                lu_solve_cfloat(dn, LU_next, piv_next, p2_col.data(), p2_tmp.data());
                                for (int r = 0; r < dn; ++r) p2_W[static_cast<std::size_t>(r) * dc + l] = p2_col[r];
                            }
                            // Blu -= Ccur * W
                            for (int r = 0; r < dc; ++r) {
                                const cfloat* Crow = Ccur + static_cast<std::size_t>(r) * dn;
                                cfloat* Brow = Blu + static_cast<std::size_t>(r) * dc;
                                for (int p = 0; p < dn; ++p) {
                                    const cfloat c = Crow[p];
                                    const cfloat* Wrow = p2_W.data() + static_cast<std::size_t>(p) * dc;
                                    for (int l = 0; l < dc; ++l) {
                                        Brow[l] -= c * Wrow[l];
                                    }
                                }
                            }
                        }
                        lu_factor_cfloat(meta.dim, Blu, Bpiv);
                    }

                    // Fold exact tail Schur complement into Smat: S_11 -= U_0 * B_tilde_0^{-1} * A_0
                    if (build_exact_schur) {
                        const P2BlockMeta& meta0 = p2_meta_[static_cast<std::size_t>(g0)];
                        if (meta0.prev_dim > 0) {
                            const cfloat* LU0 = p2_lu_.data() + meta0.lu_off;
                            const int* piv0 = p2_piv_.data() + meta0.piv_off;
                            const cfloat* A0 = p2_sub_.data() + meta0.sub_off;
                            const cfloat* U0 = p2_seam_up_.data() + meta0.up_off;
                            const int d0 = meta0.dim;
                            const int dp = meta0.prev_dim;
                            const int pcnt = dp / B;
                            const int n0 = n_btd_start + parity;
                            const int n_prev0 = n0 - 2 * pcnt;
                            // Solve LU0 * W[:, c] = A0[:, c] for c = 0..dp-1
                            for (int c = 0; c < dp; ++c) {
                                for (int r = 0; r < d0; ++r) p2_col[r] = A0[static_cast<std::size_t>(r) * dp + c];
                                lu_solve_cfloat(d0, LU0, piv0, p2_col.data(), p2_tmp.data());
                                for (int r = 0; r < d0; ++r) p2_W[static_cast<std::size_t>(r) * dp + c] = p2_col[r];
                            }
                            // Smat[seam_row, seam_col] -= (U0 * W)[r, c]
                            for (int b1 = 0; b1 < pcnt; ++b1) {
                                const int i_s = (n_prev0 + 2 * b1) - m;
                                for (int v1 = 0; v1 < B; ++v1) {
                                    const int s_row = v1 * Nm_s + i_s;
                                    const cfloat* Urow = U0 + static_cast<std::size_t>(b1 * B + v1) * d0;
                                    cfloat* Srow = Smat + static_cast<std::size_t>(s_row) * Mdim;
                                    for (int b2 = 0; b2 < pcnt; ++b2) {
                                        const int j_s = (n_prev0 + 2 * b2) - m;
                                        for (int v2 = 0; v2 < B; ++v2) {
                                            const int col_idx = b2 * B + v2;
                                            cfloat sum(0.0f, 0.0f);
                                            for (int p = 0; p < d0; ++p) {
                                                sum += Urow[p] * p2_W[static_cast<std::size_t>(p) * dp + col_idx];
                                            }
                                            Srow[v2 * Nm_s + j_s] -= sum;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (build_exact_schur) {
                lu_factor_cfloat(Mdim, Smat, Spiv);
            }
            continue;
        }

        // Exact cdouble Coriolis block-tridiagonal assembly for resting states and m == 0
        for (int parity = 0; parity < 2; ++parity) {
            int n_prev = -1;
            for (int n = n_min + parity; n <= T; n += 2) {
                const int cidx = grid_.complex_idx(m, n);
                const int bidx = btd_idx_[static_cast<std::size_t>(cidx)];
                const double lam = grid_.lap[n];
                const double cm = cor_minus_[cidx];
                const double cp = cor_plus_[cidx];

                std::fill(Bmat.begin(), Bmat.end(), cdouble(0.0, 0.0));

                for (int k = 0; k < K; ++k) {
                    Bmat[k * B + k] = div_diag(m, n, k);
                    for (int l = 0; l < K; ++l) {
                        cdouble s(0.0, 0.0);
                        for (int q = 0; q < K; ++q) {
                            const double gkq = grid_.hydro_G[static_cast<std::size_t>(k) * K + q];
                            const double cql = C_gw_[static_cast<std::size_t>(q) * K + l];
                            if (gkq != 0.0 && cql != 0.0) {
                                s += (gkq * cql) / temp_diag(m, n, q);
                            }
                        }
                        Bmat[k * B + l] += lam * s;
                    }
                    Bmat[k * B + K] = cdouble(-lam * grid_.r_gas * bs_->T0[k], 0.0);
                }

                // pi_n row
                for (int l = 0; l < K; ++l) {
                    Bmat[K * B + l] = cdouble(-grid_.dsigma[l], 0.0);
                }
                Bmat[K * B + K] = cdouble(-cfg_.pi_damping, (m > 0) ? (-static_cast<double>(m) * omega_bar_mean_) : 0.0);

                // Eliminate vorticity modes vor_{n-1} and vor_{n+1} -> block-tridiagonal in D_{n-2}, D_n, D_{n+2}
                cdouble* sub_k = btd_sub_.data() + static_cast<std::size_t>(bidx) * K;
                cdouble* sup_k = btd_sup_.data() + static_cast<std::size_t>(bidx) * K;

                if (cm != 0.0 && n - 1 >= n_min) {
                    const int cidx_nm1 = grid_.complex_idx(m, n - 1);
                    const double cp_nm1 = cor_plus_[cidx_nm1];
                    const double cm_nm1 = cor_minus_[cidx_nm1];
                    for (int k = 0; k < K; ++k) {
                        const cdouble inv_z = cdouble(1.0, 0.0) / vor_diag(m, n - 1, k);
                        Bmat[k * B + k] += (cm * cp_nm1) * inv_z;
                        if (n_prev >= 0 && cm_nm1 != 0.0) {
                            sub_k[k] = (cm * cm_nm1) * inv_z;
                        }
                    }
                }
                if (cp != 0.0 && n + 1 <= T) {
                    const int cidx_np1 = grid_.complex_idx(m, n + 1);
                    const double cm_np1 = cor_minus_[cidx_np1];
                    const double cp_np1 = cor_plus_[cidx_np1];
                    for (int k = 0; k < K; ++k) {
                        const cdouble inv_z = cdouble(1.0, 0.0) / vor_diag(m, n + 1, k);
                        Bmat[k * B + k] += (cp * cm_np1) * inv_z;
                        if (n + 2 <= T && cp_np1 != 0.0) {
                            sup_k[k] = (cp * cp_np1) * inv_z;
                        }
                    }
                }

                // Thomas block-tridiagonal Schur update: B_tilde_j = B_j - A_j * B_tilde_{j-1}^{-1} * C_{j-1}
                if (n_prev >= 0) {
                    const int bidx_prev = btd_idx_[static_cast<std::size_t>(grid_.complex_idx(m, n_prev))];
                    const cdouble* LU_prev = btd_lu_.data() + static_cast<std::size_t>(bidx_prev) * B * B;
                    const int* piv_prev = btd_piv_.data() + static_cast<std::size_t>(bidx_prev) * B;
                    const cdouble* sup_prev = btd_sup_.data() + static_cast<std::size_t>(bidx_prev) * K;

                    // Solve B_tilde_{j-1} * W[:, l] = e_l * sup_prev[l] for l = 0..K-1
                    for (int l = 0; l < K; ++l) {
                        std::fill(tmp_col.begin(), tmp_col.end(), cdouble(0.0, 0.0));
                        tmp_col[l] = sup_prev[l];
                        lu_solve_cplx(B, LU_prev, piv_prev, tmp_col.data(), tmp_x.data());
                        for (int r = 0; r < K; ++r) {
                            Wmat[r * K + l] = tmp_col[r];
                        }
                    }
                    // A_j is diagonal on top-left KxK block: (A_j * W)[k, l] = sub_k[k] * W[k, l]
                    for (int k = 0; k < K; ++k) {
                        const cdouble sk = sub_k[k];
                        for (int l = 0; l < K; ++l) {
                            Bmat[k * B + l] -= sk * Wmat[k * K + l];
                        }
                    }
                }

                cdouble* LU_cur = btd_lu_.data() + static_cast<std::size_t>(bidx) * B * B;
                int* piv_cur = btd_piv_.data() + static_cast<std::size_t>(bidx) * B;
                std::copy(Bmat.begin(), Bmat.end(), LU_cur);
                lu_factor_cplx(B, LU_cur, piv_cur);

                n_prev = n;
            }
        }
    }
}

void LinearOperator::apply_preconditioner(const State& r, State& z) const {
    apply_preconditioner(r.data.data(), z.data.data());
}

void LinearOperator::apply_preconditioner(const double* r, double* z) const {
    if (!bs_) {
        throw std::runtime_error("LinearOperator::apply_preconditioner: basic state not set");
    }

    const int K = grid_.nlev;
    const int nmodes = grid_.nmodes;
    const int T = grid_.T;
    const int B = blk_dim_;

    const double* r_vor = r;
    const double* r_div = r + static_cast<std::size_t>(K) * nmodes;
    const double* r_T = r + static_cast<std::size_t>(2 * K) * nmodes;
    const double* r_pi = r + static_cast<std::size_t>(3 * K) * nmodes;

    double* z_vor = z;
    double* z_div = z + static_cast<std::size_t>(K) * nmodes;
    double* z_T = z + static_cast<std::size_t>(2 * K) * nmodes;
    double* z_pi = z + static_cast<std::size_t>(3 * K) * nmodes;

    // n = 0 (m = 0) global-mean modes
    for (int k = 0; k < K; ++k) {
        const std::size_t off0 = static_cast<std::size_t>(k) * nmodes;
        z_vor[off0] = r_vor[off0] / safe_neg_diag(cfg_.rayleigh_vor[k]);
        z_div[off0] = r_div[off0] / safe_neg_diag(cfg_.rayleigh_div[k]);
        z_T[off0] = r_T[off0] / safe_neg_diag(cfg_.newtonian_T[k]);
    }
    z_pi[0] = r_pi[0] / (-pi0_damping_);

    auto vor_diag = [&](int m, int n, int k) -> cdouble {
        const double re = -(cfg_.rayleigh_vor[k] + hdiff_rate_[n]);
        const double im = (m > 0)
            ? (cor_beta_[grid_.complex_idx(m, n)] - static_cast<double>(m) * bs_->omega_bar[k])
            : 0.0;
        return cdouble(re, im);
    };
    auto temp_diag = [&](int m, int n, int k) -> cdouble {
        const double re = -(cfg_.newtonian_T[k] + hdiff_rate_[n]);
        const double im = (m > 0) ? (-static_cast<double>(m) * bs_->omega_bar[k]) : 0.0;
        return cdouble(re, im);
    };

    auto get_c = [&](const double* arr, int m, int n, int k) -> cdouble {
        const std::size_t base = static_cast<std::size_t>(k) * nmodes + grid_.real_idx(m, n);
        return (m == 0) ? cdouble(arr[base], 0.0) : cdouble(arr[base], arr[base + 1]);
    };
    auto get_pi = [&](const double* arr, int m, int n) -> cdouble {
        const int idx = grid_.real_idx(m, n);
        return (m == 0) ? cdouble(arr[idx], 0.0) : cdouble(arr[idx], arr[idx + 1]);
    };
    auto set_c = [&](double* arr, int m, int n, int k, cdouble v) {
        const std::size_t base = static_cast<std::size_t>(k) * nmodes + grid_.real_idx(m, n);
        arr[base] = v.real();
        if (m > 0) arr[base + 1] = v.imag();
    };
    auto set_pi = [&](double* arr, int m, int n, cdouble v) {
        const int idx = grid_.real_idx(m, n);
        arr[idx] = v.real();
        if (m > 0) arr[idx + 1] = v.imag();
    };

    #pragma omp parallel
    {
        const int max_nm = T + 1;
        const int max_len = T / 2 + 2;
        const int max_mdim = B * ((m_schur_ > 0) ? n_schur_ : 0);
        std::vector<cdouble> y_chain(static_cast<std::size_t>(max_len) * B);
        std::vector<cdouble> tmp_x(static_cast<std::size_t>(B));
        std::vector<cdouble> rhs(static_cast<std::size_t>(B));
        std::vector<int> n_list;
        n_list.reserve(static_cast<std::size_t>(max_len));
        const std::size_t p2_par_stride = static_cast<std::size_t>(max_len) * B;
        std::vector<cfloat> p2_y(use_zonal_adv_precond_ ? 2 * p2_par_stride : 0);
        std::vector<cfloat> p2_rhs(use_zonal_adv_precond_ ? static_cast<std::size_t>(2 * B) : 0);
        std::vector<cfloat> p2_tmp(use_zonal_adv_precond_ ? static_cast<std::size_t>(2 * B) : 0);
        std::vector<cfloat> p2_seam(use_zonal_adv_precond_ ? static_cast<std::size_t>(2 * B) : 0);
        std::vector<cdouble> v0(use_zonal_adv_precond_ ? static_cast<std::size_t>(K) * max_nm : 0);
        std::vector<cdouble> t0(use_zonal_adv_precond_ ? static_cast<std::size_t>(K) * max_nm : 0);
        std::vector<cdouble> z_tmp(use_zonal_adv_precond_ ? static_cast<std::size_t>(max_nm) : 0);
        std::vector<cfloat> srhs((use_zonal_adv_precond_ && m_schur_ > 0) ? static_cast<std::size_t>(max_mdim) : 0);
        std::vector<cfloat> stmp((use_zonal_adv_precond_ && m_schur_ > 0) ? static_cast<std::size_t>(max_mdim) : 0);

        #pragma omp for schedule(dynamic, 1)
        for (int m = 0; m <= T; ++m) {
        const int n_min = std::max(1, m);
        const int Nm = T - m + 1;

        const bool use_zonal = (use_zonal_adv_precond_ && m >= 1);
        if (use_zonal) {
            const std::size_t m_mat_off = zonal_mat_offset_[static_cast<std::size_t>(m)];
            const std::size_t m_piv_off = zonal_piv_offset_[static_cast<std::size_t>(m)];
            for (int k = 0; k < K; ++k) {
                cdouble* v0k = v0.data() + static_cast<std::size_t>(k) * Nm;
                cdouble* t0k = t0.data() + static_cast<std::size_t>(k) * Nm;
                for (int i = 0; i < Nm; ++i) {
                    v0k[i] = get_c(r_vor, m, m + i, k);
                }
                const cdouble* Lvor = Lvor_lu_.data() + m_mat_off + static_cast<std::size_t>(k) * Nm * Nm;
                const int* pvor = Lvor_piv_.data() + m_piv_off + static_cast<std::size_t>(k) * Nm;
                const cdouble* LT = LT_lu_.data() + m_mat_off + static_cast<std::size_t>(k) * Nm * Nm;
                const int* pT = LT_piv_.data() + m_piv_off + static_cast<std::size_t>(k) * Nm;
                const double* CTv = CTv_im_.data() + m_mat_off + static_cast<std::size_t>(k) * Nm * Nm;
                lu_solve_cplx(Nm, Lvor, pvor, v0k, z_tmp.data());
                for (int i = 0; i < Nm; ++i) {
                    cdouble rhs_t = get_c(r_T, m, m + i, k);
                    const double* CTv_row = CTv + static_cast<std::size_t>(i) * Nm;
                    for (int j = 0; j < Nm; ++j) {
                        const double c_im = CTv_row[j];
                        rhs_t -= cdouble(-c_im * v0k[j].imag(), c_im * v0k[j].real());
                    }
                    t0k[i] = rhs_t;
                }
                lu_solve_cplx(Nm, LT, pT, t0k, z_tmp.data());
            }
        }

        // 1. Solve for (D_n, pi_n):
        //    For non-resting m >= 1: exact Schur LU on m..n_schur_ (when m <= m_schur_)
        //    and paired 2B x 2B cfloat BTD on remaining modes (n > n_schur_ or m > m_schur_).
        //    For resting states and m == 0: exact cdouble Thomas block-tridiagonal.
        if (use_zonal) {
            const int n_btd_start = (m <= m_schur_) ? (n_schur_ + 1) : m;
            const bool has_schur = (m <= m_schur_);
            const bool has_p2 = (n_btd_start <= T);

            // Step 1a: Assemble Schur RHS for m <= m_schur_
            if (has_schur) {
                const int Nm_s = n_schur_ - m + 1;
                for (int k = 0; k < K; ++k) {
                    const double* Gk = grid_.hydro_G.data() + static_cast<std::size_t>(k) * K;
                    for (int i = 0; i < Nm_s; ++i) {
                        const int n = m + i;
                        const int cidx = grid_.complex_idx(m, n);
                        const double lam = grid_.lap[n];
                        const double cm = cor_minus_[cidx];
                        const double cp = cor_plus_[cidx];

                        cdouble val = get_c(r_div, m, n, k);
                        cdouble tsum(0.0, 0.0);
                        for (int q = 0; q < K; ++q) {
                            if (Gk[q] != 0.0) {
                                tsum += Gk[q] * t0[static_cast<std::size_t>(q) * Nm + i];
                            }
                        }
                        val += lam * tsum;
                        if (cm != 0.0 && i > 0) {
                            val -= cm * v0[static_cast<std::size_t>(k) * Nm + (i - 1)];
                        }
                        if (cp != 0.0 && i + 1 < Nm) {
                            val -= cp * v0[static_cast<std::size_t>(k) * Nm + (i + 1)];
                        }
                        srhs[static_cast<std::size_t>(k * Nm_s + i)] =
                            cfloat(static_cast<float>(val.real()), static_cast<float>(val.imag()));
                    }
                }
                for (int i = 0; i < Nm_s; ++i) {
                    const cdouble p = get_pi(r_pi, m, m + i);
                    srhs[static_cast<std::size_t>(K * Nm_s + i)] =
                        cfloat(static_cast<float>(p.real()), static_cast<float>(p.imag()));
                }
            }

            // Step 1b: Reverse-Thomas backward elimination on paired 2B x 2B BTD tail (g = ng-1 down to 0)
            if (has_p2) {
                for (int parity = 0; parity < 2; ++parity) {
                    const int cid = (m - 1) * 2 + parity;
                    const int g0 = p2_chain_off_[static_cast<std::size_t>(cid)];
                    const int g1 = p2_chain_off_[static_cast<std::size_t>(cid + 1)];
                    if (g0 == g1) continue;
                    const int ng = g1 - g0;
                    const int n0 = n_btd_start + parity;
                    cfloat* y_par = p2_y.data() + static_cast<std::size_t>(parity) * p2_par_stride;

                    for (int g = ng - 1; g >= 0; --g) {
                        const P2BlockMeta& meta = p2_meta_[static_cast<std::size_t>(g0 + g)];
                        const int cnt = meta.dim / B;
                        for (int a = 0; a < cnt; ++a) {
                            const int n = n0 + 2 * (2 * g + a);
                            const int cidx = grid_.complex_idx(m, n);
                            const double lam = grid_.lap[n];
                            const double cm = cor_minus_[cidx];
                            const double cp = cor_plus_[cidx];
                            for (int k = 0; k < K; ++k) {
                                cdouble val = get_c(r_div, m, n, k);
                                cdouble tsum(0.0, 0.0);
                                const double* Gk = grid_.hydro_G.data() + static_cast<std::size_t>(k) * K;
                                for (int q = 0; q < K; ++q) {
                                    if (Gk[q] != 0.0) {
                                        tsum += Gk[q] * t0[static_cast<std::size_t>(q) * Nm + (n - m)];
                                    }
                                }
                                val += lam * tsum;
                                if (cm != 0.0 && n - 1 >= n_min) {
                                    val -= cm * v0[static_cast<std::size_t>(k) * Nm + (n - 1 - m)];
                                }
                                if (cp != 0.0 && n + 1 <= T) {
                                    val -= cp * v0[static_cast<std::size_t>(k) * Nm + (n + 1 - m)];
                                }
                                p2_rhs[static_cast<std::size_t>(a * B + k)] =
                                    cfloat(static_cast<float>(val.real()), static_cast<float>(val.imag()));
                            }
                            const cdouble p = get_pi(r_pi, m, n);
                            p2_rhs[static_cast<std::size_t>(a * B + K)] =
                                cfloat(static_cast<float>(p.real()), static_cast<float>(p.imag()));
                        }

                        if (g + 1 < ng) {
                            const cfloat* Csup = p2_sup_.data() + meta.sup_off;
                            const cfloat* ynext = y_par + static_cast<std::size_t>(2 * (g + 1)) * B;
                            const int dn = meta.next_dim;
                            for (int r = 0; r < meta.dim; ++r) {
                                cfloat sum(0.0f, 0.0f);
                                const cfloat* Crow = Csup + static_cast<std::size_t>(r) * dn;
                                for (int p = 0; p < dn; ++p) sum += Crow[p] * ynext[p];
                                p2_rhs[static_cast<std::size_t>(r)] -= sum;
                            }
                        }

                        const cfloat* LU = p2_lu_.data() + meta.lu_off;
                        const int* piv = p2_piv_.data() + meta.piv_off;
                        lu_solve_cfloat(meta.dim, LU, piv, p2_rhs.data(), p2_tmp.data());
                        cfloat* ycur = y_par + static_cast<std::size_t>(2 * g) * B;
                        std::copy(p2_rhs.begin(), p2_rhs.begin() + meta.dim, ycur);
                    }

                    // Fold eliminated tail RHS into Schur RHS: srhs -= U_0 * y(0)
                    if (has_schur) {
                        const P2BlockMeta& meta0 = p2_meta_[static_cast<std::size_t>(g0)];
                        if (meta0.prev_dim > 0) {
                            const int Nm_s = n_schur_ - m + 1;
                            const int pcnt = meta0.prev_dim / B;
                            const int n_prev0 = n0 - 2 * pcnt;
                            const cfloat* U0 = p2_seam_up_.data() + meta0.up_off;
                            const cfloat* y0 = y_par;
                            for (int b = 0; b < pcnt; ++b) {
                                const int i_s = (n_prev0 + 2 * b) - m;
                                for (int v = 0; v < B; ++v) {
                                    const cfloat* Urow = U0 + static_cast<std::size_t>(b * B + v) * meta0.dim;
                                    cfloat sum(0.0f, 0.0f);
                                    for (int p = 0; p < meta0.dim; ++p) sum += Urow[p] * y0[p];
                                    srhs[static_cast<std::size_t>(v * Nm_s + i_s)] -= sum;
                                }
                            }
                        }
                    }
                }
            }

            // Step 1c: Solve coupled Schur block Smat * x_1 = srhs_tilde
            if (has_schur) {
                const int Nm_s = n_schur_ - m + 1;
                const int Mdim = B * Nm_s;
                const cfloat* Smat = schur_lu_.data() + schur_mat_offset_[static_cast<std::size_t>(m)];
                const int* Spiv = schur_piv_.data() + schur_piv_offset_[static_cast<std::size_t>(m)];
                lu_solve_cfloat(Mdim, Smat, Spiv, srhs.data(), stmp.data());

                for (int k = 0; k < K; ++k) {
                    for (int i = 0; i < Nm_s; ++i) {
                        const cfloat v = srhs[static_cast<std::size_t>(k * Nm_s + i)];
                        set_c(z_div, m, m + i, k, cdouble(v.real(), v.imag()));
                    }
                }
                for (int i = 0; i < Nm_s; ++i) {
                    const cfloat v = srhs[static_cast<std::size_t>(K * Nm_s + i)];
                    set_pi(z_pi, m, m + i, cdouble(v.real(), v.imag()));
                }
            }

            // Step 1d: Forward substitution on paired 2B x 2B BTD tail (g = 0 up to ng-1)
            if (has_p2) {
                for (int parity = 0; parity < 2; ++parity) {
                    const int cid = (m - 1) * 2 + parity;
                    const int g0 = p2_chain_off_[static_cast<std::size_t>(cid)];
                    const int g1 = p2_chain_off_[static_cast<std::size_t>(cid + 1)];
                    if (g0 == g1) continue;
                    const int ng = g1 - g0;
                    const int n0 = n_btd_start + parity;
                    cfloat* y_par = p2_y.data() + static_cast<std::size_t>(parity) * p2_par_stride;

                    for (int g = 0; g < ng; ++g) {
                        const P2BlockMeta& meta = p2_meta_[static_cast<std::size_t>(g0 + g)];
                        cfloat* xcur = y_par + static_cast<std::size_t>(2 * g) * B;
                        if (meta.prev_dim > 0) {
                            const cfloat* Asub = p2_sub_.data() + meta.sub_off;
                            const cfloat* xprev = nullptr;
                            if (g > 0) {
                                xprev = y_par + static_cast<std::size_t>(2 * (g - 1)) * B;
                            } else {
                                const int pcnt = meta.prev_dim / B;
                                const int n_prev0 = n0 - 2 * pcnt;
                                for (int b = 0; b < pcnt; ++b) {
                                    const int np = n_prev0 + 2 * b;
                                    for (int k = 0; k < K; ++k) {
                                        const cdouble v = get_c(z_div, m, np, k);
                                        p2_seam[static_cast<std::size_t>(b * B + k)] =
                                            cfloat(static_cast<float>(v.real()), static_cast<float>(v.imag()));
                                    }
                                    const cdouble pv = get_pi(z_pi, m, np);
                                    p2_seam[static_cast<std::size_t>(b * B + K)] =
                                        cfloat(static_cast<float>(pv.real()), static_cast<float>(pv.imag()));
                                }
                                xprev = p2_seam.data();
                            }
                            const int dp = meta.prev_dim;
                            for (int r = 0; r < meta.dim; ++r) {
                                cfloat sum(0.0f, 0.0f);
                                const cfloat* Arow = Asub + static_cast<std::size_t>(r) * dp;
                                for (int p = 0; p < dp; ++p) sum += Arow[p] * xprev[p];
                                p2_rhs[static_cast<std::size_t>(r)] = sum;
                            }
                            const cfloat* LU = p2_lu_.data() + meta.lu_off;
                            const int* piv = p2_piv_.data() + meta.piv_off;
                            lu_solve_cfloat(meta.dim, LU, piv, p2_rhs.data(), p2_tmp.data());
                            for (int r = 0; r < meta.dim; ++r) xcur[r] -= p2_rhs[static_cast<std::size_t>(r)];
                        }

                        // Scatter (D_n, pi_n) into output z
                        const int cnt = meta.dim / B;
                        for (int a = 0; a < cnt; ++a) {
                            const int n = n0 + 2 * (2 * g + a);
                            for (int k = 0; k < K; ++k) {
                                const cfloat v = xcur[static_cast<std::size_t>(a * B + k)];
                                set_c(z_div, m, n, k, cdouble(v.real(), v.imag()));
                            }
                            const cfloat pv = xcur[static_cast<std::size_t>(a * B + K)];
                            set_pi(z_pi, m, n, cdouble(pv.real(), pv.imag()));
                        }
                    }
                }
            }
        } else {
            for (int parity = 0; parity < 2; ++parity) {
                n_list.clear();
                for (int n = n_min + parity; n <= T; n += 2) n_list.push_back(n);
                const int nlen = static_cast<int>(n_list.size());
                if (nlen == 0) continue;

                // Forward sweep
                for (int j = 0; j < nlen; ++j) {
                    const int n = n_list[j];
                    const int cidx = grid_.complex_idx(m, n);
                    const int bidx = btd_idx_[static_cast<std::size_t>(cidx)];
                    const double lam = grid_.lap[n];
                    const double cm = cor_minus_[cidx];
                    const double cp = cor_plus_[cidx];

                    for (int k = 0; k < K; ++k) {
                        cdouble val = get_c(r_div, m, n, k);
                        cdouble tsum(0.0, 0.0);
                        for (int q = 0; q < K; ++q) {
                            const double gkq = grid_.hydro_G[static_cast<std::size_t>(k) * K + q];
                            if (gkq != 0.0) {
                                tsum += gkq * (get_c(r_T, m, n, q) / temp_diag(m, n, q));
                            }
                        }
                        val += lam * tsum;

                        if (cm != 0.0 && n - 1 >= n_min) {
                            val -= cm * (get_c(r_vor, m, n - 1, k) / vor_diag(m, n - 1, k));
                        }
                        if (cp != 0.0 && n + 1 <= T) {
                            val -= cp * (get_c(r_vor, m, n + 1, k) / vor_diag(m, n + 1, k));
                        }
                        if (j > 0) {
                            const cdouble* sub_k = btd_sub_.data() + static_cast<std::size_t>(bidx) * K;
                            const cdouble* yprev = y_chain.data() + static_cast<std::size_t>(j - 1) * B;
                            val -= sub_k[k] * yprev[k];
                        }
                        rhs[k] = val;
                    }
                    rhs[K] = get_pi(r_pi, m, n);

                    const cdouble* LU = btd_lu_.data() + static_cast<std::size_t>(bidx) * B * B;
                    const int* piv = btd_piv_.data() + static_cast<std::size_t>(bidx) * B;
                    lu_solve_cplx(B, LU, piv, rhs.data(), tmp_x.data());

                    cdouble* ycur = y_chain.data() + static_cast<std::size_t>(j) * B;
                    std::copy(rhs.begin(), rhs.end(), ycur);
                }

                // Back substitution
                for (int j = nlen - 2; j >= 0; --j) {
                    const int n = n_list[j];
                    const int bidx = btd_idx_[static_cast<std::size_t>(grid_.complex_idx(m, n))];
                    const cdouble* sup_k = btd_sup_.data() + static_cast<std::size_t>(bidx) * K;
                    const cdouble* xnext = y_chain.data() + static_cast<std::size_t>(j + 1) * B;

                    for (int k = 0; k < K; ++k) rhs[k] = sup_k[k] * xnext[k];
                    rhs[K] = cdouble(0.0, 0.0);

                    const cdouble* LU = btd_lu_.data() + static_cast<std::size_t>(bidx) * B * B;
                    const int* piv = btd_piv_.data() + static_cast<std::size_t>(bidx) * B;
                    lu_solve_cplx(B, LU, piv, rhs.data(), tmp_x.data());

                    cdouble* xcur = y_chain.data() + static_cast<std::size_t>(j) * B;
                    for (int i = 0; i < B; ++i) xcur[i] -= rhs[i];
                }

                // Scatter (D_n, pi_n) into output z
                for (int j = 0; j < nlen; ++j) {
                    const int n = n_list[j];
                    const cdouble* xcur = y_chain.data() + static_cast<std::size_t>(j) * B;
                    for (int k = 0; k < K; ++k) set_c(z_div, m, n, k, xcur[k]);
                    set_pi(z_pi, m, n, xcur[K]);
                }
            }
        }

        // 2. Recover T_n and vor_n from solved D_n
        if (use_zonal) {
            const std::size_t m_mat_off = zonal_mat_offset_[static_cast<std::size_t>(m)];
            const std::size_t m_piv_off = zonal_piv_offset_[static_cast<std::size_t>(m)];
            for (int k = 0; k < K; ++k) {
                cdouble* vk = v0.data() + static_cast<std::size_t>(k) * Nm;
                cdouble* tk = t0.data() + static_cast<std::size_t>(k) * Nm;
                const double* Ck = C_gw_.data() + static_cast<std::size_t>(k) * K;

                for (int i = 0; i < Nm; ++i) {
                    const int n = m + i;
                    const int cidx = grid_.complex_idx(m, n);
                    const double cm = cor_minus_[cidx];
                    const double cp = cor_plus_[cidx];

                    cdouble t_rhs = get_c(r_T, m, n, k);
                    for (int l = 0; l < K; ++l) {
                        if (Ck[l] != 0.0) {
                            t_rhs -= Ck[l] * get_c(z_div, m, n, l);
                        }
                    }
                    tk[i] = t_rhs;

                    cdouble v_rhs = get_c(r_vor, m, n, k);
                    if (cm != 0.0 && n - 1 >= n_min) {
                        v_rhs += cm * get_c(z_div, m, n - 1, k);
                    }
                    if (cp != 0.0 && n + 1 <= T) {
                        v_rhs += cp * get_c(z_div, m, n + 1, k);
                    }
                    vk[i] = v_rhs;
                }

                const cdouble* Lvor = Lvor_lu_.data() + m_mat_off + static_cast<std::size_t>(k) * Nm * Nm;
                const int* pvor = Lvor_piv_.data() + m_piv_off + static_cast<std::size_t>(k) * Nm;
                const cdouble* LT = LT_lu_.data() + m_mat_off + static_cast<std::size_t>(k) * Nm * Nm;
                const int* pT = LT_piv_.data() + m_piv_off + static_cast<std::size_t>(k) * Nm;
                const double* CTv = CTv_im_.data() + m_mat_off + static_cast<std::size_t>(k) * Nm * Nm;
                lu_solve_cplx(Nm, Lvor, pvor, vk, z_tmp.data());
                for (int i = 0; i < Nm; ++i) {
                    const double* CTv_row = CTv + static_cast<std::size_t>(i) * Nm;
                    for (int j = 0; j < Nm; ++j) {
                        const double c_im = CTv_row[j];
                        tk[i] -= cdouble(-c_im * vk[j].imag(), c_im * vk[j].real());
                    }
                }
                lu_solve_cplx(Nm, LT, pT, tk, z_tmp.data());

                for (int i = 0; i < Nm; ++i) {
                    set_c(z_vor, m, m + i, k, vk[i]);
                    set_c(z_T, m, m + i, k, tk[i]);
                }
            }
        } else {
            for (int n = n_min; n <= T; ++n) {
                const int cidx = grid_.complex_idx(m, n);
                const double cm = cor_minus_[cidx];
                const double cp = cor_plus_[cidx];

                for (int k = 0; k < K; ++k) {
                    // T_n = (r_T - C_gw * D_n) / temp_diag
                    cdouble t_rhs = get_c(r_T, m, n, k);
                    const double* Ck = C_gw_.data() + static_cast<std::size_t>(k) * K;
                    for (int l = 0; l < K; ++l) {
                        if (Ck[l] != 0.0) {
                            t_rhs -= Ck[l] * get_c(z_div, m, n, l);
                        }
                    }
                    set_c(z_T, m, n, k, t_rhs / temp_diag(m, n, k));

                    // vor_n = (r_vor + cm * D_{n-1} + cp * D_{n+1}) / vor_diag
                    cdouble v_rhs = get_c(r_vor, m, n, k);
                    if (cm != 0.0 && n - 1 >= n_min) {
                        v_rhs += cm * get_c(z_div, m, n - 1, k);
                    }
                    if (cp != 0.0 && n + 1 <= T) {
                        v_rhs += cp * get_c(z_div, m, n + 1, k);
                    }
                    set_c(z_vor, m, n, k, v_rhs / vor_diag(m, n, k));
                }
            }
        }
        }
    }
}

void LinearOperator::solve_imex_step(double alpha, const double* rhs, double* x_out) const {
    if (!bs_) {
        throw std::runtime_error("LinearOperator::solve_imex_step: basic state not set");
    }
    ensure_imex_lu(alpha);

    const int K = grid_.nlev;
    const int nmodes = grid_.nmodes;
    const int T = grid_.T;
    const int dim = gw_dim_;

    const double* r_vor = rhs;
    const double* r_div = rhs + static_cast<std::size_t>(K) * nmodes;
    const double* r_T = rhs + static_cast<std::size_t>(2 * K) * nmodes;
    const double* r_pi = rhs + static_cast<std::size_t>(3 * K) * nmodes;

    double* x_vor = x_out;
    double* x_div = x_out + static_cast<std::size_t>(K) * nmodes;
    double* x_T = x_out + static_cast<std::size_t>(2 * K) * nmodes;
    double* x_pi = x_out + static_cast<std::size_t>(3 * K) * nmodes;

    #pragma omp parallel
    {
        std::vector<double> buf(static_cast<std::size_t>(dim));
        std::vector<double> xtmp(static_cast<std::size_t>(dim));
        #pragma omp for schedule(dynamic, 1)
        for (int m = 0; m <= T; ++m) {
            for (int n = m; n <= T; ++n) {
                const int ridx0 = grid_.real_idx(m, n);
                const double hd = hdiff_rate_[n];
                const double* LU = imex_lu_.data() + static_cast<std::size_t>(n) * dim * dim;
                const int* piv = imex_piv_.data() + static_cast<std::size_t>(n) * dim;
                const int ncomp = (m == 0) ? 1 : 2;

                for (int c = 0; c < ncomp; ++c) {
                    const int idx = ridx0 + c;
                    for (int k = 0; k < K; ++k) {
                        const std::size_t off = static_cast<std::size_t>(k) * nmodes + idx;
                        const double rate = (n == 0)
                            ? -safe_neg_diag(cfg_.rayleigh_vor[k])
                            : (cfg_.rayleigh_vor[k] + hd);
                        x_vor[off] = r_vor[off] / (1.0 + alpha * rate);

                        buf[k] = r_div[off];
                        buf[K + k] = r_T[off];
                    }
                    buf[2 * K] = r_pi[idx];

                    lu_solve_real(dim, LU, piv, buf.data(), xtmp.data());

                    for (int k = 0; k < K; ++k) {
                        const std::size_t off = static_cast<std::size_t>(k) * nmodes + idx;
                        x_div[off] = buf[k];
                        x_T[off] = buf[K + k];
                    }
                    x_pi[idx] = buf[2 * K];
                }
            }
        }
    }
}

std::size_t LinearOperator::memory_bytes() const noexcept {
    auto vbytes = [](const auto& v) {
        return v.capacity() * sizeof(typename std::decay_t<decltype(v)>::value_type);
    };
    std::size_t bytes = sizeof(*this)
        + vbytes(hdiff_rate_) + vbytes(C_gw_)
        + vbytes(cor_minus_) + vbytes(cor_plus_) + vbytes(cor_beta_)
        + vbytes(gw_mat_) + vbytes(imex_lu_) + vbytes(imex_piv_)
        + vbytes(btd_idx_) + vbytes(btd_lu_) + vbytes(btd_piv_) + vbytes(btd_sub_) + vbytes(btd_sup_)
        + vbytes(p2_chain_off_) + vbytes(p2_meta_) + vbytes(p2_lu_) + vbytes(p2_piv_)
        + vbytes(p2_sub_) + vbytes(p2_sup_) + vbytes(p2_seam_up_)
        + vbytes(zonal_mat_offset_) + vbytes(zonal_piv_offset_)
        + vbytes(Lvor_lu_) + vbytes(Lvor_piv_) + vbytes(LT_lu_) + vbytes(LT_piv_)
        + vbytes(CTv_im_)
        + vbytes(schur_mat_offset_) + vbytes(schur_piv_offset_)
        + vbytes(schur_lu_) + vbytes(schur_piv_);
    if (ws_.allocated) {
        bytes += vbytes(ws_.u_p) + vbytes(ws_.v_p) + vbytes(ws_.vor_p) + vbytes(ws_.div_p)
               + vbytes(ws_.T_p) + vbytes(ws_.dpi_p_dx) + vbytes(ws_.dpi_p_dy)
               + vbytes(ws_.Fu) + vbytes(ws_.Fv) + vbytes(ws_.KE_p)
               + vbytes(ws_.T_flux_x) + vbytes(ws_.T_flux_y) + vbytes(ws_.T_src)
               + vbytes(ws_.dpi_dt_grid) + vbytes(ws_.ke_spec) + vbytes(ws_.t_div_spec);
    }
    return bytes;
}

}  // namespace openlbm
