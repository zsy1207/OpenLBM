#ifndef OPENLBM_DETAIL_HARMONIC_RITZ_HPP
#define OPENLBM_DETAIL_HARMONIC_RITZ_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <new>
#include <vector>

namespace openlbm::detail {

namespace hr_internal {

inline std::size_t hr_checked_mul(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::bad_alloc();
    }
    return a * b;
}

inline std::size_t hr_checked_add(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        throw std::bad_alloc();
    }
    return a + b;
}

inline double& at(std::vector<double>& a, int ld, int r, int c) noexcept {
    return a[static_cast<std::size_t>(r) * static_cast<std::size_t>(ld) +
             static_cast<std::size_t>(c)];
}

inline double at(const std::vector<double>& a, int ld, int r, int c) noexcept {
    return a[static_cast<std::size_t>(r) * static_cast<std::size_t>(ld) +
             static_cast<std::size_t>(c)];
}

// Compute Householder vector v (with v[0] = 1) and scalar tau such that
// (I - tau * v * v^T) * x = [beta, 0, ..., 0]^T.
inline void householder_vec(std::vector<double>& v, int len, double& beta, double& tau) noexcept {
    double sigma = 0.0;
    for (int i = 1; i < len; ++i) {
        sigma += v[static_cast<std::size_t>(i)] * v[static_cast<std::size_t>(i)];
    }
    const double x0 = v[0];
    if (sigma == 0.0) {
        beta = x0;
        tau = 0.0;
        v[0] = 1.0;
        return;
    }
    const double norm = std::hypot(x0, std::sqrt(sigma));
    beta = (x0 <= 0.0) ? norm : -norm;
    const double v0 = x0 - beta;
    v[0] = 1.0;
    for (int i = 1; i < len; ++i) {
        v[static_cast<std::size_t>(i)] /= v0;
    }
    const double v_norm2 = 1.0 + sigma / (v0 * v0);
    tau = 2.0 / v_norm2;
}

// Reduce m x m matrix A to upper Hessenberg form H = Q^T A Q (in-place on A),
// accumulating the orthogonal matrix Q (m x m, initialized to identity).
inline void hessenberg_reduce(std::vector<double>& A, std::vector<double>& Q, int m) {
    const std::size_t m_sz = static_cast<std::size_t>(m);
    Q.assign(hr_checked_mul(m_sz, m_sz), 0.0);
    for (int i = 0; i < m; ++i) {
        at(Q, m, i, i) = 1.0;
    }
    if (m <= 2) return;

    std::vector<double> v(static_cast<std::size_t>(m));
    for (int k = 0; k < m - 2; ++k) {
        const int len = m - k - 1;
        for (int i = 0; i < len; ++i) {
            v[static_cast<std::size_t>(i)] = at(A, m, k + 1 + i, k);
        }
        double beta = 0.0;
        double tau = 0.0;
        householder_vec(v, len, beta, tau);
        if (tau == 0.0) continue;

        // Left-multiply A[k+1:m, k:m] by (I - tau v v^T)
        at(A, m, k + 1, k) = beta;
        for (int i = k + 2; i < m; ++i) {
            at(A, m, i, k) = 0.0;
        }
        for (int j = k + 1; j < m; ++j) {
            double dot = 0.0;
            for (int i = 0; i < len; ++i) {
                dot += v[static_cast<std::size_t>(i)] * at(A, m, k + 1 + i, j);
            }
            const double scale = tau * dot;
            for (int i = 0; i < len; ++i) {
                at(A, m, k + 1 + i, j) -= scale * v[static_cast<std::size_t>(i)];
            }
        }

        // Right-multiply A[0:m, k+1:m] by (I - tau v v^T)
        for (int i = 0; i < m; ++i) {
            double dot = 0.0;
            for (int j = 0; j < len; ++j) {
                dot += at(A, m, i, k + 1 + j) * v[static_cast<std::size_t>(j)];
            }
            const double scale = tau * dot;
            for (int j = 0; j < len; ++j) {
                at(A, m, i, k + 1 + j) -= scale * v[static_cast<std::size_t>(j)];
            }
        }

        // Right-multiply Q[0:m, k+1:m] by (I - tau v v^T)
        for (int i = 0; i < m; ++i) {
            double dot = 0.0;
            for (int j = 0; j < len; ++j) {
                dot += at(Q, m, i, k + 1 + j) * v[static_cast<std::size_t>(j)];
            }
            const double scale = tau * dot;
            for (int j = 0; j < len; ++j) {
                at(Q, m, i, k + 1 + j) -= scale * v[static_cast<std::size_t>(j)];
            }
        }
    }
}

// Apply a 2x2 Givens rotation G = [[c, s], [-s, c]] to T (G^T T G) and Q (Q G)
// at adjacent indices (i, i+1).
inline void apply_givens_similarity(std::vector<double>& T, std::vector<double>& Q, int m, int i,
                                    double c, double s) noexcept {
    // Left-multiply rows (i, i+1) of T by G^T = [[c, -s], [s, c]]
    for (int col = i; col < m; ++col) {
        const double t1 = at(T, m, i, col);
        const double t2 = at(T, m, i + 1, col);
        at(T, m, i, col) = c * t1 - s * t2;
        at(T, m, i + 1, col) = s * t1 + c * t2;
    }
    // Right-multiply cols (i, i+1) of T by G = [[c, s], [-s, c]]
    const int row_end = std::min(m, i + 3);
    for (int row = 0; row < row_end; ++row) {
        const double t1 = at(T, m, row, i);
        const double t2 = at(T, m, row, i + 1);
        at(T, m, row, i) = c * t1 - s * t2;
        at(T, m, row, i + 1) = s * t1 + c * t2;
    }
    // Right-multiply cols (i, i+1) of Q by G
    for (int row = 0; row < m; ++row) {
        const double q1 = at(Q, m, row, i);
        const double q2 = at(Q, m, row, i + 1);
        at(Q, m, row, i) = c * q1 - s * q2;
        at(Q, m, row, i + 1) = s * q1 + c * q2;
    }
}

// If 2x2 block at (p, p) has real eigenvalues, triangularize it with a Givens rotation.
inline void standardize_2x2(std::vector<double>& T, std::vector<double>& Q, int m, int p) noexcept {
    const double a = at(T, m, p, p);
    const double b = at(T, m, p, p + 1);
    const double c = at(T, m, p + 1, p);
    const double d = at(T, m, p + 1, p + 1);
    if (c == 0.0) return;

    const double diff = 0.5 * (a - d);
    const double disc = diff * diff + b * c;
    if (disc < 0.0) {
        return; // Complex conjugate pair; keep as 2x2 block.
    }

    const double rt = std::sqrt(disc);
    const double lam = 0.5 * (a + d) + ((diff >= 0.0) ? rt : -rt);
    // Eigenvector of [[a, b], [c, d]] for lam: either [b, lam - a] or [lam - d, c]
    double x = lam - d;
    double y = c;
    if (std::hypot(b, lam - a) > std::hypot(x, y)) {
        x = b;
        y = lam - a;
    }
    const double nrm = std::hypot(x, y);
    if (nrm <= 0.0) return;
    const double cg = x / nrm;
    const double sg = -y / nrm;
    // Left-multiply rows (p, p+1) across cols p..m-1
    for (int col = p; col < m; ++col) {
        const double t1 = at(T, m, p, col);
        const double t2 = at(T, m, p + 1, col);
        at(T, m, p, col) = cg * t1 - sg * t2;
        at(T, m, p + 1, col) = sg * t1 + cg * t2;
    }
    // Right-multiply cols (p, p+1) across rows 0..p+1
    for (int row = 0; row <= p + 1; ++row) {
        const double t1 = at(T, m, row, p);
        const double t2 = at(T, m, row, p + 1);
        at(T, m, row, p) = cg * t1 - sg * t2;
        at(T, m, row, p + 1) = sg * t1 + cg * t2;
    }
    // Right-multiply Q
    for (int row = 0; row < m; ++row) {
        const double q1 = at(Q, m, row, p);
        const double q2 = at(Q, m, row, p + 1);
        at(Q, m, row, p) = cg * q1 - sg * q2;
        at(Q, m, row, p + 1) = sg * q1 + cg * q2;
    }
    at(T, m, p + 1, p) = 0.0;
}

// Francis double-shift QR algorithm to reduce upper Hessenberg T to real Schur form.
// Returns true on convergence.
inline bool francis_qr_schur(std::vector<double>& T, std::vector<double>& Q, int m) {
    constexpr double kEps = std::numeric_limits<double>::epsilon();
    const int max_total_iters = std::max(60, 60 * m);
    int total_iters = 0;
    int q = m - 1;
    int iter_in_block = 0;

    while (q >= 1) {
        if (total_iters >= max_total_iters) {
            return false;
        }

        // Deflate negligible subdiagonals and find active unreduced block [p .. q]
        int p = q;
        while (p > 0) {
            const double sub = std::abs(at(T, m, p, p - 1));
            const double diag_sum = std::abs(at(T, m, p - 1, p - 1)) + std::abs(at(T, m, p, p));
            const double thresh = kEps * ((diag_sum > 0.0) ? diag_sum : 1.0);
            if (sub <= thresh) {
                at(T, m, p, p - 1) = 0.0;
                break;
            }
            --p;
        }

        if (p == q) {
            // 1x1 block converged
            --q;
            iter_in_block = 0;
            continue;
        }
        if (p == q - 1) {
            // 2x2 block converged
            standardize_2x2(T, Q, m, p);
            q -= 2;
            iter_in_block = 0;
            continue;
        }

        ++total_iters;
        ++iter_in_block;

        // Compute double-shift trace s and determinant t
        double s = 0.0;
        double t = 0.0;
        if (iter_in_block % 10 == 0) {
            // Exceptional shift (LAPACK DLAHQR style) to break cyclic stagnation
            const double w = std::abs(at(T, m, q, q - 1)) + std::abs(at(T, m, q - 1, q - 2));
            s = 1.5 * w;
            t = w * w;
        } else {
            const double a = at(T, m, q - 1, q - 1);
            const double b = at(T, m, q - 1, q);
            const double c = at(T, m, q, q - 1);
            const double d = at(T, m, q, q);
            s = a + d;
            t = a * d - b * c;
        }

        // First column of (T - lam1 I)(T - lam2 I) on active block [p..q]
        const double h00 = at(T, m, p, p);
        const double h01 = at(T, m, p, p + 1);
        const double h10 = at(T, m, p + 1, p);
        const double h11 = at(T, m, p + 1, p + 1);
        const double h21 = at(T, m, p + 2, p + 1);

        double x = h00 * h00 + h01 * h10 - s * h00 + t;
        double y = h10 * (h00 + h11 - s);
        double z = h10 * h21;

        // Bulge chasing down [p .. q]
        for (int k = p; k <= q - 1; ++k) {
            const int nr = std::min(3, q - k + 1);
            double v0 = x, v1 = y, v2 = (nr == 3) ? z : 0.0;
            const double scale = std::abs(v0) + std::abs(v1) + std::abs(v2);
            if (scale > 0.0) {
                v0 /= scale;
                v1 /= scale;
                v2 /= scale;
                const double norm = std::sqrt(v0 * v0 + v1 * v1 + v2 * v2);
                const double beta = (v0 <= 0.0) ? norm : -norm;
                const double denom = v0 - beta;
                const double u0 = 1.0;
                const double u1 = v1 / denom;
                const double u2 = (nr == 3) ? (v2 / denom) : 0.0;
                const double tau = 2.0 / (1.0 + u1 * u1 + u2 * u2);

                const int col_start = (k > p) ? (k - 1) : p;
                // Left-multiply T[k:k+nr, col_start:m]
                for (int j = col_start; j < m; ++j) {
                    double dot = u0 * at(T, m, k, j) + u1 * at(T, m, k + 1, j);
                    if (nr == 3) dot += u2 * at(T, m, k + 2, j);
                    const double d = tau * dot;
                    at(T, m, k, j) -= d * u0;
                    at(T, m, k + 1, j) -= d * u1;
                    if (nr == 3) at(T, m, k + 2, j) -= d * u2;
                }
                if (k > p) {
                    at(T, m, k + 1, k - 1) = 0.0;
                    if (nr == 3) at(T, m, k + 2, k - 1) = 0.0;
                }

                // Right-multiply T[0:min(k+nr+1, q+1), k:k+nr]
                const int row_end = std::min(k + nr + 1, q + 1);
                for (int i = 0; i < row_end; ++i) {
                    double dot = at(T, m, i, k) * u0 + at(T, m, i, k + 1) * u1;
                    if (nr == 3) dot += at(T, m, i, k + 2) * u2;
                    const double d = tau * dot;
                    at(T, m, i, k) -= d * u0;
                    at(T, m, i, k + 1) -= d * u1;
                    if (nr == 3) at(T, m, i, k + 2) -= d * u2;
                }

                // Right-multiply Q[0:m, k:k+nr]
                for (int i = 0; i < m; ++i) {
                    double dot = at(Q, m, i, k) * u0 + at(Q, m, i, k + 1) * u1;
                    if (nr == 3) dot += at(Q, m, i, k + 2) * u2;
                    const double d = tau * dot;
                    at(Q, m, i, k) -= d * u0;
                    at(Q, m, i, k + 1) -= d * u1;
                    if (nr == 3) at(Q, m, i, k + 2) -= d * u2;
                }
            }

            x = at(T, m, k + 1, k);
            if (k + 2 <= q) {
                y = at(T, m, k + 2, k);
                z = (k + 3 <= q) ? at(T, m, k + 3, k) : 0.0;
            }
        }
    }

    // Zero strict lower triangle below subdiagonal and check finiteness
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            if (i > j + 1) at(T, m, i, j) = 0.0;
            if (!std::isfinite(at(T, m, i, j))) return false;
        }
    }
    return true;
}

// Solve tiny dense linear system A x = b (dim <= 4) with partial pivoting.
inline bool solve_small_linear(double A[4][4], double b[4], double x[4], int dim) noexcept {
    double M[4][5]{};
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j)
            M[i][j] = A[i][j];
        M[i][dim] = b[i];
    }
    for (int col = 0; col < dim; ++col) {
        int piv = col;
        double max_abs = std::abs(M[col][col]);
        for (int r = col + 1; r < dim; ++r) {
            if (std::abs(M[r][col]) > max_abs) {
                max_abs = std::abs(M[r][col]);
                piv = r;
            }
        }
        if (max_abs <= 1e-300 || !std::isfinite(max_abs)) return false;
        if (piv != col) {
            for (int j = col; j <= dim; ++j) {
                std::swap(M[col][j], M[piv][j]);
            }
        }
        const double diag = M[col][col];
        for (int r = col + 1; r < dim; ++r) {
            const double f = M[r][col] / diag;
            for (int j = col + 1; j <= dim; ++j) {
                M[r][j] -= f * M[col][j];
            }
        }
    }
    for (int i = dim - 1; i >= 0; --i) {
        double s = M[i][dim];
        for (int j = i + 1; j < dim; ++j) {
            s -= M[i][j] * x[j];
        }
        x[i] = s / M[i][i];
        if (!std::isfinite(x[i])) return false;
    }
    return true;
}

// Swap two adjacent diagonal Schur blocks at index i with sizes n1, n2 in {1, 2}.
// Returns true if the swap succeeded accurately.
inline bool swap_schur_blocks(std::vector<double>& T, std::vector<double>& Q, int m, int i, int n1,
                              int n2) noexcept {
    const int nb = n1 + n2; // 2, 3, or 4
    // Fast path for 1x1 + 1x1 swap
    if (n1 == 1 && n2 == 1) {
        const double a = at(T, m, i, i);
        const double b = at(T, m, i, i + 1);
        const double c = at(T, m, i + 1, i + 1);
        const double nrm = std::hypot(b, c - a);
        if (nrm <= 1e-300) return true;
        const double cg = b / nrm;
        const double sg = -(c - a) / nrm;
        // Left-multiply rows (i, i+1) across cols i..m-1
        for (int col = i; col < m; ++col) {
            const double t1 = at(T, m, i, col);
            const double t2 = at(T, m, i + 1, col);
            at(T, m, i, col) = cg * t1 - sg * t2;
            at(T, m, i + 1, col) = sg * t1 + cg * t2;
        }
        // Right-multiply cols (i, i+1) across rows 0..i+1
        for (int row = 0; row <= i + 1; ++row) {
            const double t1 = at(T, m, row, i);
            const double t2 = at(T, m, row, i + 1);
            at(T, m, row, i) = cg * t1 - sg * t2;
            at(T, m, row, i + 1) = sg * t1 + cg * t2;
        }
        // Right-multiply Q
        for (int row = 0; row < m; ++row) {
            const double q1 = at(Q, m, row, i);
            const double q2 = at(Q, m, row, i + 1);
            at(Q, m, row, i) = cg * q1 - sg * q2;
            at(Q, m, row, i + 1) = sg * q1 + cg * q2;
        }
        at(T, m, i + 1, i) = 0.0;
        return true;
    }

    // General case (1-2, 2-1, 2-2): solve Sylvester equation A11 * X - X * A22 = A12
    // Unknowns: X(r, c) for r in 0..n1-1, c in 0..n2-1, linearized as idx = r * n2 + c
    const int dim = n1 * n2;
    double sys[4][4]{};
    double rhs[4]{};
    for (int r = 0; r < n1; ++r) {
        for (int c = 0; c < n2; ++c) {
            const int eq = r * n2 + c;
            rhs[eq] = at(T, m, i + r, i + n1 + c);
            for (int k = 0; k < n1; ++k) {
                sys[eq][k * n2 + c] += at(T, m, i + r, i + k);
            }
            for (int k = 0; k < n2; ++k) {
                sys[eq][r * n2 + k] -= at(T, m, i + n1 + k, i + n1 + c);
            }
        }
    }
    double xvec[4]{};
    if (!solve_small_linear(sys, rhs, xvec, dim)) {
        return false;
    }

    // Scale X and gamma so entries are O(1)
    double x_max = 1.0;
    for (int k = 0; k < dim; ++k)
        x_max = std::max(x_max, std::abs(xvec[k]));
    const double gamma = 1.0 / x_max;

    // Form nb x n2 matrix W = [X * gamma; -gamma * I_n2] and compute its full nb x nb QR
    double W[4][2]{};
    for (int r = 0; r < n1; ++r) {
        for (int c = 0; c < n2; ++c) {
            W[r][c] = xvec[r * n2 + c] * gamma;
        }
    }
    for (int r = 0; r < n2; ++r) {
        for (int c = 0; c < n2; ++c) {
            W[n1 + r][c] = (r == c) ? -gamma : 0.0;
        }
    }

    // Build nb x nb orthogonal Qs via Householder reflections on W
    double Qs[4][4]{};
    for (int r = 0; r < nb; ++r)
        Qs[r][r] = 1.0;

    for (int col = 0; col < n2; ++col) {
        double v[4]{};
        double sigma = 0.0;
        for (int r = col; r < nb; ++r) {
            v[r] = W[r][col];
            if (r > col) sigma += v[r] * v[r];
        }
        if (sigma == 0.0) continue;
        const double norm = std::hypot(v[col], std::sqrt(sigma));
        const double beta = (v[col] <= 0.0) ? norm : -norm;
        const double denom = v[col] - beta;
        v[col] = 1.0;
        for (int r = col + 1; r < nb; ++r)
            v[r] /= denom;
        const double tau = 2.0 / (1.0 + sigma / (denom * denom));

        // Left-multiply W[col:nb, col:n2]
        for (int j = col; j < n2; ++j) {
            double dot = 0.0;
            for (int r = col; r < nb; ++r)
                dot += v[r] * W[r][j];
            const double d = tau * dot;
            for (int r = col; r < nb; ++r)
                W[r][j] -= d * v[r];
        }
        // Right-multiply Qs[0:nb, col:nb]
        for (int r = 0; r < nb; ++r) {
            double dot = 0.0;
            for (int j = col; j < nb; ++j)
                dot += Qs[r][j] * v[j];
            const double d = tau * dot;
            for (int j = col; j < nb; ++j)
                Qs[r][j] -= d * v[j];
        }
    }

    // Check swap stability on the local nb x nb block before committing
    double B_loc[4][4]{};
    double tmp[4][4]{};
    double B_norm = 0.0;
    for (int r = 0; r < nb; ++r) {
        for (int c = 0; c < nb; ++c) {
            B_loc[r][c] = at(T, m, i + r, i + c);
            B_norm = std::max(B_norm, std::abs(B_loc[r][c]));
        }
    }
    for (int r = 0; r < nb; ++r) {
        for (int c = 0; c < nb; ++c) {
            double s = 0.0;
            for (int k = 0; k < nb; ++k)
                s += Qs[k][r] * B_loc[k][c];
            tmp[r][c] = s;
        }
    }
    double B_new[4][4]{};
    for (int r = 0; r < nb; ++r) {
        for (int c = 0; c < nb; ++c) {
            double s = 0.0;
            for (int k = 0; k < nb; ++k)
                s += tmp[r][k] * Qs[k][c];
            B_new[r][c] = s;
        }
    }
    double sub_err = 0.0;
    for (int r = n2; r < nb; ++r) {
        for (int c = 0; c < n2; ++c) {
            sub_err = std::max(sub_err, std::abs(B_new[r][c]));
        }
    }
    if (sub_err > 1e-8 * std::max(1.0, B_norm)) {
        return false;
    }

    // Commit: left-multiply T[i:i+nb, i:m] by Qs^T
    for (int col = i; col < m; ++col) {
        double buf[4]{};
        for (int r = 0; r < nb; ++r) {
            double s = 0.0;
            for (int k = 0; k < nb; ++k)
                s += Qs[k][r] * at(T, m, i + k, col);
            buf[r] = s;
        }
        for (int r = 0; r < nb; ++r)
            at(T, m, i + r, col) = buf[r];
    }
    // Right-multiply T[0:i+nb, i:i+nb] by Qs
    for (int row = 0; row < i + nb; ++row) {
        double buf[4]{};
        for (int c = 0; c < nb; ++c) {
            double s = 0.0;
            for (int k = 0; k < nb; ++k)
                s += at(T, m, row, i + k) * Qs[k][c];
            buf[c] = s;
        }
        for (int c = 0; c < nb; ++c)
            at(T, m, row, i + c) = buf[c];
    }
    // Right-multiply Q[0:m, i:i+nb] by Qs
    for (int row = 0; row < m; ++row) {
        double buf[4]{};
        for (int c = 0; c < nb; ++c) {
            double s = 0.0;
            for (int k = 0; k < nb; ++k)
                s += at(Q, m, row, i + k) * Qs[k][c];
            buf[c] = s;
        }
        for (int c = 0; c < nb; ++c)
            at(Q, m, row, i + c) = buf[c];
    }
    // Zero subdiagonal block
    for (int r = n2; r < nb; ++r) {
        for (int c = 0; c < n2; ++c) {
            at(T, m, i + r, i + c) = 0.0;
        }
    }
    // Re-standardize 2x2 blocks if needed
    if (n2 == 2) standardize_2x2(T, Q, m, i);
    if (n1 == 2) standardize_2x2(T, Q, m, i + n2);
    return true;
}

// Score each diagonal Schur block of K = R_G^{-1} Q_G^T M_m (whose eigenvalues are
// mu = 1 / theta) by |1 - mu| plus a large-outlier term when |theta| > 4.
// For right-preconditioned operators T = I + E clustered near 1, this prioritizes:
// - near-zero eigenvalues (|1 - 1/theta| -> inf)
// - left-half-plane eigenvalues (Re(theta) <= 0 => |1 - 1/theta| >= 1)
// - large un-preconditioned tail outliers (|theta| >> 4, e.g. with OPENLBM_SCHUR_CUTOFF)
// while leaving well-preconditioned bulk eigenvalues near 1 unrecycled.
inline double block_eig_mag(const std::vector<double>& T, int m, int pos, int sz) noexcept {
    double mr = 0.0;
    double mi = 0.0;
    if (sz == 1) {
        mr = at(T, m, pos, pos);
    } else {
        const double a = at(T, m, pos, pos);
        const double b = at(T, m, pos, pos + 1);
        const double c = at(T, m, pos + 1, pos);
        const double d = at(T, m, pos + 1, pos + 1);
        mr = 0.5 * (a + d);
        const double disc = 0.25 * (a - d) * (a - d) + b * c;
        mi = (disc < 0.0) ? std::sqrt(-disc) : 0.0;
    }
    return std::hypot(1.0 - mr, mi);
}

} // namespace hr_internal

// Result of the small (m+1) x m harmonic Ritz subspace selection for flexible GCRO-DR:
//   G * S_new = Q_new,  Q_new^T * Q_new = I_k,
// where Q_new is (m+1) x k_actual (row-major) and S_new is m x k_actual (row-major).
struct HarmonicRitzResult {
    int k_actual = 0;
    std::vector<double> Q_new; // (m + 1) * k_actual, row-major
    std::vector<double> S_new; // m * k_actual, row-major
};

// Compute the k_max smallest-magnitude harmonic Ritz subspace of the FGCRO-DR pencil
//   (G^T G) g = theta * (G^T M) g
// where G and M are (m + 1) x m row-major matrices.
// Returns k_actual in [0, min(k_max, m - 1)] (0 on degenerate/fallback cases).
inline HarmonicRitzResult compute_harmonic_ritz_recycle(const std::vector<double>& G,
                                                        const std::vector<double>& M, int m,
                                                        int k_max) {
    using namespace hr_internal;
    HarmonicRitzResult res;
    if (m < 2 || m >= std::numeric_limits<int>::max() || k_max < 1) return res;
    const int k_cap = std::min(k_max, m - 1);
    const int mp1 = m + 1;
    const std::size_t m_sz = static_cast<std::size_t>(m);
    const std::size_t mp1_sz = hr_checked_add(m_sz, 1);
    const std::size_t gm_elems = hr_checked_mul(mp1_sz, m_sz);
    if (G.size() != gm_elems || M.size() != gm_elems) return res;

    // 1. Householder QR of G (mp1 x m) -> R_G (m x m), applying Q_G^T to M -> B (m x m)
    std::vector<double> R = G;
    std::vector<double> B = M;
    std::vector<double> v(static_cast<std::size_t>(mp1));
    for (int col = 0; col < m; ++col) {
        const int len = mp1 - col;
        for (int i = 0; i < len; ++i) {
            v[static_cast<std::size_t>(i)] = at(R, m, col + i, col);
        }
        double beta = 0.0;
        double tau = 0.0;
        householder_vec(v, len, beta, tau);
        at(R, m, col, col) = beta;
        for (int i = col + 1; i < mp1; ++i) {
            at(R, m, i, col) = 0.0;
        }
        if (tau == 0.0) continue;

        for (int j = col + 1; j < m; ++j) {
            double dot = 0.0;
            for (int i = 0; i < len; ++i) {
                dot += v[static_cast<std::size_t>(i)] * at(R, m, col + i, j);
            }
            const double scale = tau * dot;
            for (int i = 0; i < len; ++i) {
                at(R, m, col + i, j) -= scale * v[static_cast<std::size_t>(i)];
            }
        }
        for (int j = 0; j < m; ++j) {
            double dot = 0.0;
            for (int i = 0; i < len; ++i) {
                dot += v[static_cast<std::size_t>(i)] * at(B, m, col + i, j);
            }
            const double scale = tau * dot;
            for (int i = 0; i < len; ++i) {
                at(B, m, col + i, j) -= scale * v[static_cast<std::size_t>(i)];
            }
        }
    }

    // Check R_G conditioning
    double r_norm_max = 0.0;
    for (int i = 0; i < m; ++i) {
        const double d = std::abs(at(R, m, i, i));
        if (!std::isfinite(d)) return res;
        r_norm_max = std::max(r_norm_max, d);
    }
    if (r_norm_max <= 1e-300) return res;
    const double r_tol = 1e-14 * r_norm_max;
    for (int i = 0; i < m; ++i) {
        if (std::abs(at(R, m, i, i)) <= r_tol) return res;
    }

    // Form K = R_G^{-1} * B[0:m, 0:m] by back-substitution
    std::vector<double> K(hr_checked_mul(m_sz, m_sz), 0.0);
    for (int col = 0; col < m; ++col) {
        for (int row = m - 1; row >= 0; --row) {
            double s = at(B, m, row, col);
            for (int k = row + 1; k < m; ++k) {
                s -= at(R, m, row, k) * at(K, m, k, col);
            }
            const double val = s / at(R, m, row, row);
            if (!std::isfinite(val)) return res;
            at(K, m, row, col) = val;
        }
    }

    // 2. Real Schur decomposition K = Q_S * T_S * Q_S^T
    std::vector<double> Q_S;
    hessenberg_reduce(K, Q_S, m);
    if (!francis_qr_schur(K, Q_S, m)) {
        return res;
    }

    // 3. Collect diagonal blocks and bubble-sort by descending |mu| (= smallest |theta|)
    struct Block {
        int pos;
        int sz;
    };
    auto collect_blocks = [&]() {
        std::vector<Block> blocks;
        int i = 0;
        while (i < m) {
            if (i + 1 < m && std::abs(at(K, m, i + 1, i)) > 0.0) {
                blocks.push_back({i, 2});
                i += 2;
            } else {
                blocks.push_back({i, 1});
                i += 1;
            }
        }
        return blocks;
    };

    std::vector<Block> blocks = collect_blocks();
    const int nb = static_cast<int>(blocks.size());
    for (int pass = 0; pass < nb; ++pass) {
        bool swapped_any = false;
        for (int b = 0; b + 1 < nb; ++b) {
            const double mag0 = block_eig_mag(K, m, blocks[b].pos, blocks[b].sz);
            const double mag1 = block_eig_mag(K, m, blocks[b + 1].pos, blocks[b + 1].sz);
            if (mag1 > mag0) {
                if (swap_schur_blocks(K, Q_S, m, blocks[b].pos, blocks[b].sz, blocks[b + 1].sz)) {
                    const int pos0 = blocks[b].pos;
                    const int sz0 = blocks[b].sz;
                    const int sz1 = blocks[b + 1].sz;
                    blocks[b] = {pos0, sz1};
                    blocks[b + 1] = {pos0 + sz1, sz0};
                    swapped_any = true;
                }
            }
        }
        if (!swapped_any) break;
    }

    // 4. Select k_actual <= k_cap without splitting any 2x2 complex conjugate block
    int k_actual = 0;
    for (const Block& blk : blocks) {
        if (k_actual + blk.sz <= k_cap) {
            k_actual += blk.sz;
        } else {
            break;
        }
    }
    if (k_actual < 1) return res;

    // 5. Compute Y = G * P_k where P_k = Q_S[:, 0..k_actual-1] (mp1 x k_actual)
    const std::size_t k_sz = static_cast<std::size_t>(k_actual);
    std::vector<double> Y(hr_checked_mul(mp1_sz, k_sz), 0.0);
    for (int r = 0; r < mp1; ++r) {
        for (int c = 0; c < k_actual; ++c) {
            double s = 0.0;
            for (int j = 0; j < m; ++j) {
                s += at(G, m, r, j) * at(Q_S, m, j, c);
            }
            at(Y, k_actual, r, c) = s;
        }
    }

    // 6. Reduced Householder QR of Y (mp1 x k_actual) -> Q_new (mp1 x k_actual), R_new (k x k)
    std::vector<double> R_new(hr_checked_mul(k_sz, k_sz), 0.0);
    std::vector<std::vector<double>> house_vs(static_cast<std::size_t>(k_actual));
    std::vector<double> house_taus(static_cast<std::size_t>(k_actual), 0.0);

    for (int col = 0; col < k_actual; ++col) {
        const int len = mp1 - col;
        auto& hv = house_vs[static_cast<std::size_t>(col)];
        hv.resize(static_cast<std::size_t>(len));
        for (int i = 0; i < len; ++i) {
            hv[static_cast<std::size_t>(i)] = at(Y, k_actual, col + i, col);
        }
        double beta = 0.0;
        double tau = 0.0;
        householder_vec(hv, len, beta, tau);
        house_taus[static_cast<std::size_t>(col)] = tau;
        at(Y, k_actual, col, col) = beta;
        for (int i = col + 1; i < mp1; ++i) {
            at(Y, k_actual, i, col) = 0.0;
        }
        if (tau != 0.0) {
            for (int j = col + 1; j < k_actual; ++j) {
                double dot = 0.0;
                for (int i = 0; i < len; ++i) {
                    dot += hv[static_cast<std::size_t>(i)] * at(Y, k_actual, col + i, j);
                }
                const double scale = tau * dot;
                for (int i = 0; i < len; ++i) {
                    at(Y, k_actual, col + i, j) -= scale * hv[static_cast<std::size_t>(i)];
                }
            }
        }
        for (int r = 0; r <= col; ++r) {
            at(R_new, k_actual, r, col) = at(Y, k_actual, r, col);
        }
    }

    // Check R_new conditioning so S_new = P_k * R_new^{-1} cannot amplify rounding errors
    // in A * U_k = C_k across cycles.
    double rnew_max = 0.0;
    for (int i = 0; i < k_actual; ++i) {
        const double d = std::abs(at(R_new, k_actual, i, i));
        if (!std::isfinite(d)) return res;
        rnew_max = std::max(rnew_max, d);
    }
    if (rnew_max <= 1e-300) return res;
    const double rnew_tol = 1e-6 * rnew_max;
    for (int i = 0; i < k_actual; ++i) {
        if (std::abs(at(R_new, k_actual, i, i)) <= rnew_tol) return res;
    }

    // Form Q_new (mp1 x k_actual) by applying stored Householder reflectors in reverse to I_{mp1,
    // k}
    std::vector<double> Q_new(hr_checked_mul(mp1_sz, k_sz), 0.0);
    for (int i = 0; i < k_actual; ++i) {
        at(Q_new, k_actual, i, i) = 1.0;
    }
    for (int col = k_actual - 1; col >= 0; --col) {
        const double tau = house_taus[static_cast<std::size_t>(col)];
        if (tau == 0.0) continue;
        const auto& hv = house_vs[static_cast<std::size_t>(col)];
        const int len = mp1 - col;
        for (int j = col; j < k_actual; ++j) {
            double dot = 0.0;
            for (int i = 0; i < len; ++i) {
                dot += hv[static_cast<std::size_t>(i)] * at(Q_new, k_actual, col + i, j);
            }
            const double scale = tau * dot;
            for (int i = 0; i < len; ++i) {
                at(Q_new, k_actual, col + i, j) -= scale * hv[static_cast<std::size_t>(i)];
            }
        }
    }

    // 7. Form S_new = P_k * R_new^{-1} (m x k_actual) by forward substitution on columns
    //    S_new[:, c] = (P_k[:, c] - sum_{j < c} S_new[:, j] * R_new[j, c]) / R_new[c, c]
    std::vector<double> S_new(hr_checked_mul(m_sz, k_sz), 0.0);
    double s_max_abs = 0.0;
    for (int c = 0; c < k_actual; ++c) {
        const double diag = at(R_new, k_actual, c, c);
        for (int r = 0; r < m; ++r) {
            double s = at(Q_S, m, r, c);
            for (int j = 0; j < c; ++j) {
                s -= at(S_new, k_actual, r, j) * at(R_new, k_actual, j, c);
            }
            const double val = s / diag;
            if (!std::isfinite(val)) return res;
            s_max_abs = std::max(s_max_abs, std::abs(val));
            at(S_new, k_actual, r, c) = val;
        }
    }
    if (s_max_abs > 1e4) {
        return res;
    }

    res.k_actual = k_actual;
    res.Q_new = std::move(Q_new);
    res.S_new = std::move(S_new);
    return res;
}

} // namespace openlbm::detail

#endif // OPENLBM_DETAIL_HARMONIC_RITZ_HPP
