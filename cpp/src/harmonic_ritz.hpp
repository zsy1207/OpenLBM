#ifndef OPENLBM_DETAIL_HARMONIC_RITZ_HPP
#define OPENLBM_DETAIL_HARMONIC_RITZ_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace openlbm::detail {

struct DenseMatrix {
    int rows = 0;
    int cols = 0;
    std::vector<double> data;

    DenseMatrix() = default;
    DenseMatrix(int r, int c, double val = 0.0)
        : rows(r), cols(c), data(static_cast<std::size_t>(r) * static_cast<std::size_t>(c), val) {}

    double& operator()(int i, int j) noexcept {
        return data[static_cast<std::size_t>(i) * static_cast<std::size_t>(cols) +
                    static_cast<std::size_t>(j)];
    }

    double operator()(int i, int j) const noexcept {
        return data[static_cast<std::size_t>(i) * static_cast<std::size_t>(cols) +
                    static_cast<std::size_t>(j)];
    }
};

struct HarmonicRitzResult {
    int k_eff = 0;
    DenseMatrix Q_C; // (m + 1) x k_eff orthonormal columns: C_new = W_{m+1} * Q_C
    DenseMatrix P_k; // m x k_eff scaled columns: U_new = Z_hat * P_k, Vtilde_new = Wtilde * P_k
    std::vector<double> D; // length k_eff: A * U_new = C_new * diag(D)
};

namespace hr_internal {

inline bool all_finite(const DenseMatrix& M) noexcept {
    for (double v : M.data) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

// Compute thin Householder QR factorization of A (nrows x ncols, nrows >= ncols):
// A = Q * R where Q is (nrows x ncols) orthonormal and R is (ncols x ncols) upper triangular.
inline bool householder_qr_thin(const DenseMatrix& A, DenseMatrix& Q, DenseMatrix& R) {
    const int nr = A.rows;
    const int nc = A.cols;
    if (nr < nc || nc <= 0) return false;

    DenseMatrix work = A;
    std::vector<double> betas(static_cast<std::size_t>(nc), 0.0);
    std::vector<std::vector<double>> vs(static_cast<std::size_t>(nc));

    for (int k = 0; k < nc; ++k) {
        const int len = nr - k;
        double sigma = 0.0;
        for (int i = k + 1; i < nr; ++i) {
            const double val = work(i, k);
            sigma += val * val;
        }
        std::vector<double> v(static_cast<std::size_t>(len), 0.0);
        v[0] = 1.0;
        for (int i = 1; i < len; ++i) {
            v[static_cast<std::size_t>(i)] = work(k + i, k);
        }
        double beta = 0.0;
        if (sigma > 0.0) {
            const double x0 = work(k, k);
            const double mu = std::hypot(x0, std::sqrt(sigma));
            double v0 = (x0 <= 0.0) ? (x0 - mu) : (-sigma / (x0 + mu));
            if (std::abs(v0) > 1e-300) {
                beta = 2.0 * v0 * v0 / (sigma + v0 * v0);
                for (int i = 1; i < len; ++i) {
                    v[static_cast<std::size_t>(i)] /= v0;
                }
            }
        }
        betas[static_cast<std::size_t>(k)] = beta;
        vs[static_cast<std::size_t>(k)] = v;

        if (beta != 0.0) {
            for (int j = k; j < nc; ++j) {
                double dot = 0.0;
                for (int i = 0; i < len; ++i) {
                    dot += v[static_cast<std::size_t>(i)] * work(k + i, j);
                }
                const double scale = beta * dot;
                for (int i = 0; i < len; ++i) {
                    work(k + i, j) -= scale * v[static_cast<std::size_t>(i)];
                }
            }
        }
    }

    R = DenseMatrix(nc, nc, 0.0);
    for (int i = 0; i < nc; ++i) {
        for (int j = i; j < nc; ++j) {
            R(i, j) = work(i, j);
        }
    }

    // Accumulate Q = H_0 * H_1 * ... * H_{nc-1} * [I_nc; 0]
    Q = DenseMatrix(nr, nc, 0.0);
    for (int i = 0; i < nc; ++i) {
        Q(i, i) = 1.0;
    }
    for (int k = nc - 1; k >= 0; --k) {
        const double beta = betas[static_cast<std::size_t>(k)];
        if (beta == 0.0) continue;
        const auto& v = vs[static_cast<std::size_t>(k)];
        const int len = nr - k;
        for (int j = k; j < nc; ++j) {
            double dot = 0.0;
            for (int i = 0; i < len; ++i) {
                dot += v[static_cast<std::size_t>(i)] * Q(k + i, j);
            }
            const double scale = beta * dot;
            for (int i = 0; i < len; ++i) {
                Q(k + i, j) -= scale * v[static_cast<std::size_t>(i)];
            }
        }
    }

    return all_finite(Q) && all_finite(R);
}

// Compute full square Householder QR of A (n x n), returning orthogonal Q (n x n).
inline bool householder_qr_full(const DenseMatrix& A, DenseMatrix& Q) {
    const int n = A.rows;
    if (n <= 0 || A.cols <= 0 || A.cols > n) return false;

    DenseMatrix work = A;
    Q = DenseMatrix(n, n, 0.0);
    for (int i = 0; i < n; ++i) {
        Q(i, i) = 1.0;
    }

    const int nc = A.cols;
    for (int k = 0; k < nc; ++k) {
        const int len = n - k;
        double sigma = 0.0;
        for (int i = k + 1; i < n; ++i) {
            const double val = work(i, k);
            sigma += val * val;
        }
        if (sigma == 0.0) continue;

        std::array<double, 4> v{}; // n <= 4 for block swaps
        v[0] = 1.0;
        for (int i = 1; i < len; ++i) {
            v[static_cast<std::size_t>(i)] = work(k + i, k);
        }
        const double x0 = work(k, k);
        const double mu = std::hypot(x0, std::sqrt(sigma));
        const double v0 = (x0 <= 0.0) ? (x0 - mu) : (-sigma / (x0 + mu));
        if (std::abs(v0) <= 1e-300) continue;

        const double beta = 2.0 * v0 * v0 / (sigma + v0 * v0);
        for (int i = 1; i < len; ++i) {
            v[static_cast<std::size_t>(i)] /= v0;
        }

        // Apply H_k from left to work(k:, k:)
        for (int j = k; j < nc; ++j) {
            double dot = 0.0;
            for (int i = 0; i < len; ++i) {
                dot += v[static_cast<std::size_t>(i)] * work(k + i, j);
            }
            const double scale = beta * dot;
            for (int i = 0; i < len; ++i) {
                work(k + i, j) -= scale * v[static_cast<std::size_t>(i)];
            }
        }
        // Apply H_k from right to Q(:, k:)
        for (int i = 0; i < n; ++i) {
            double dot = 0.0;
            for (int j = 0; j < len; ++j) {
                dot += Q(i, k + j) * v[static_cast<std::size_t>(j)];
            }
            const double scale = beta * dot;
            for (int j = 0; j < len; ++j) {
                Q(i, k + j) -= scale * v[static_cast<std::size_t>(j)];
            }
        }
    }
    return all_finite(Q);
}

// Reduce m x m real matrix H to upper Hessenberg form via orthogonal similarity:
// H_out = Z^T * H_in * Z, accumulating Z.
inline void reduce_to_hessenberg(DenseMatrix& H, DenseMatrix& Z) {
    const int n = H.rows;
    Z = DenseMatrix(n, n, 0.0);
    for (int i = 0; i < n; ++i) {
        Z(i, i) = 1.0;
    }
    if (n <= 2) return;

    std::vector<double> v(static_cast<std::size_t>(n), 0.0);
    for (int k = 0; k < n - 2; ++k) {
        const int len = n - k - 1;
        double sigma = 0.0;
        for (int i = k + 2; i < n; ++i) {
            const double val = H(i, k);
            sigma += val * val;
        }
        if (sigma == 0.0) continue;

        v[0] = 1.0;
        for (int i = 1; i < len; ++i) {
            v[static_cast<std::size_t>(i)] = H(k + 1 + i, k);
        }
        const double x0 = H(k + 1, k);
        const double mu = std::hypot(x0, std::sqrt(sigma));
        const double v0 = (x0 <= 0.0) ? (x0 - mu) : (-sigma / (x0 + mu));
        if (std::abs(v0) <= 1e-300) continue;

        const double beta = 2.0 * v0 * v0 / (sigma + v0 * v0);
        for (int i = 1; i < len; ++i) {
            v[static_cast<std::size_t>(i)] /= v0;
        }

        // Left multiply: H(k+1:n, k:n) -= beta * v * (v^T * H(k+1:n, k:n))
        for (int j = k; j < n; ++j) {
            double dot = 0.0;
            for (int i = 0; i < len; ++i) {
                dot += v[static_cast<std::size_t>(i)] * H(k + 1 + i, j);
            }
            const double scale = beta * dot;
            for (int i = 0; i < len; ++i) {
                H(k + 1 + i, j) -= scale * v[static_cast<std::size_t>(i)];
            }
        }
        // Clean exact zeros below subdiagonal
        for (int i = k + 2; i < n; ++i) {
            H(i, k) = 0.0;
        }

        // Right multiply: H(0:n, k+1:n) -= beta * (H(0:n, k+1:n) * v) * v^T
        for (int i = 0; i < n; ++i) {
            double dot = 0.0;
            for (int j = 0; j < len; ++j) {
                dot += H(i, k + 1 + j) * v[static_cast<std::size_t>(j)];
            }
            const double scale = beta * dot;
            for (int j = 0; j < len; ++j) {
                H(i, k + 1 + j) -= scale * v[static_cast<std::size_t>(j)];
            }
        }

        // Accumulate Z(0:n, k+1:n) -= beta * (Z(0:n, k+1:n) * v) * v^T
        for (int i = 0; i < n; ++i) {
            double dot = 0.0;
            for (int j = 0; j < len; ++j) {
                dot += Z(i, k + 1 + j) * v[static_cast<std::size_t>(j)];
            }
            const double scale = beta * dot;
            for (int j = 0; j < len; ++j) {
                Z(i, k + 1 + j) -= scale * v[static_cast<std::size_t>(j)];
            }
        }
    }
}

// Canonicalize a 2x2 diagonal block at (p, p) in (T, Z) following LAPACK DLANV2:
// - If eigenvalues are real, makes T(p+1, p) = 0 (two 1x1 blocks).
// - If eigenvalues are complex conjugate, makes T(p, p) == T(p+1, p+1) and T(p, p+1)*T(p+1, p) < 0.
inline void canonicalize_2x2_block(DenseMatrix& T, DenseMatrix& Z, int p) noexcept {
    const int n = T.rows;
    double a = T(p, p);
    double b = T(p, p + 1);
    double c = T(p + 1, p);
    double d = T(p + 1, p + 1);

    if (c == 0.0) return;

    double cs = 1.0;
    double sn = 0.0;

    if (b == 0.0) {
        // Swap rows/cols via 90-degree rotation so c becomes 0
        cs = 0.0;
        sn = 1.0;
    } else if (a == d && ((b > 0.0) != (c > 0.0))) {
        return;
    } else {
        const double temp = a - d;
        const double pp = 0.5 * temp;
        const double bcmax = std::max(std::abs(b), std::abs(c));
        const double bcmin = std::min(std::abs(b), std::abs(c)) * ((b * c >= 0.0) ? 1.0 : -1.0);
        const double scale = std::max(std::abs(pp), bcmax);
        if (scale == 0.0) return;
        const double z = (pp / scale) * pp + (bcmax / scale) * bcmin;
        if (z >= 0.0) {
            // Real eigenvalues
            const double root = std::sqrt(scale) * std::sqrt(z);
            const double p_shifted = pp + ((pp >= 0.0) ? root : -root);
            // Givens rotation to annihilate c
            const double tau = std::hypot(p_shifted, c);
            if (tau > 0.0) {
                cs = p_shifted / tau;
                sn = c / tau;
            }
        } else {
            // Complex eigenvalues: equalize diagonal entries
            const double sigma = b + c;
            const double tau = std::hypot(sigma, temp);
            if (tau > 0.0) {
                cs = std::sqrt(0.5 * (1.0 + std::abs(sigma) / tau));
                sn = -(pp / (tau * cs)) * ((sigma >= 0.0) ? 1.0 : -1.0);
            }
        }
    }

    // Apply G^T * T * G where G = [[cs, -sn], [sn, cs]]
    // Left: rows p, p+1 for cols p..n-1
    for (int j = p; j < n; ++j) {
        const double t1 = T(p, j);
        const double t2 = T(p + 1, j);
        T(p, j) = cs * t1 + sn * t2;
        T(p + 1, j) = -sn * t1 + cs * t2;
    }
    // Right: cols p, p+1 for rows 0..min(n-1, p+1)
    for (int i = 0; i <= p + 1; ++i) {
        const double t1 = T(i, p);
        const double t2 = T(i, p + 1);
        T(i, p) = cs * t1 + sn * t2;
        T(i, p + 1) = -sn * t1 + cs * t2;
    }
    // Accumulate Z(:, p..p+1) = Z(:, p..p+1) * G
    for (int i = 0; i < n; ++i) {
        const double z1 = Z(i, p);
        const double z2 = Z(i, p + 1);
        Z(i, p) = cs * z1 + sn * z2;
        Z(i, p + 1) = -sn * z1 + cs * z2;
    }

    // Clean numerical noise
    const double eps = std::numeric_limits<double>::epsilon();
    const double block_scale = std::abs(T(p, p)) + std::abs(T(p, p + 1)) + std::abs(T(p + 1, p)) +
                               std::abs(T(p + 1, p + 1));
    if (std::abs(T(p + 1, p)) <= 16.0 * eps * block_scale) {
        T(p + 1, p) = 0.0;
    }
}

// Compute real Schur decomposition H_in = Z * T * Z^T using Francis implicit double-shift QR.
inline bool real_schur_decomposition(const DenseMatrix& A, DenseMatrix& T, DenseMatrix& Z) {
    const int n = A.rows;
    if (n <= 0 || A.cols != n) return false;

    T = A;
    reduce_to_hessenberg(T, Z);
    if (n == 1) return all_finite(T);

    const double eps = std::numeric_limits<double>::epsilon();
    double norm_T = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = std::max(0, i - 1); j < n; ++j) {
            norm_T = std::max(norm_T, std::abs(T(i, j)));
        }
    }
    if (norm_T == 0.0) return true;

    const int max_total_iters = 60 * n;
    int total_iters = 0;
    int iter_since_deflation = 0;
    int hi = n - 1;

    while (hi > 0) {
        if (total_iters >= max_total_iters) return false;

        // Find active submatrix [lo..hi]
        int lo = hi;
        while (lo > 0) {
            double tst = std::abs(T(lo - 1, lo - 1)) + std::abs(T(lo, lo));
            if (tst == 0.0) tst = norm_T;
            if (std::abs(T(lo, lo - 1)) <= eps * tst) {
                T(lo, lo - 1) = 0.0;
                break;
            }
            --lo;
        }

        if (lo == hi) {
            // 1x1 block deflated
            --hi;
            iter_since_deflation = 0;
            continue;
        }
        if (lo == hi - 1) {
            // 2x2 block deflated
            canonicalize_2x2_block(T, Z, lo);
            hi -= 2;
            iter_since_deflation = 0;
            continue;
        }

        ++total_iters;
        ++iter_since_deflation;

        // Compute double shift (trace s, determinant t)
        double s = 0.0;
        double t = 0.0;
        if (iter_since_deflation % 10 == 0) {
            // Exceptional shift (Wilkinson / LAPACK)
            const double w = std::abs(T(hi, hi - 1)) + std::abs(T(hi - 1, hi - 2));
            s = 1.5 * w;
            t = 0.5625 * w * w;
        } else {
            const double a = T(hi - 1, hi - 1);
            const double b = T(hi - 1, hi);
            const double c = T(hi, hi - 1);
            const double d = T(hi, hi);
            s = a + d;
            t = a * d - b * c;
        }

        // Look for two consecutive small subdiagonal elements to start bulge chase
        int m_start = hi - 2;
        double x = 0.0, y = 0.0, z = 0.0;
        for (; m_start >= lo; --m_start) {
            const double h00 = T(m_start, m_start);
            const double h10 = T(m_start + 1, m_start);
            const double h01 = T(m_start, m_start + 1);
            const double h11 = T(m_start + 1, m_start + 1);
            const double h21 = T(m_start + 2, m_start + 1);
            x = h00 * (h00 - s) + t + h01 * h10;
            y = h10 * (h00 + h11 - s);
            z = h10 * h21;
            const double scale = std::abs(x) + std::abs(y) + std::abs(z);
            if (scale > 0.0) {
                x /= scale;
                y /= scale;
                z /= scale;
            }
            if (m_start == lo) break;
            const double lhs = std::abs(T(m_start, m_start - 1)) * (std::abs(y) + std::abs(z));
            const double rhs = std::abs(x) * (std::abs(T(m_start - 1, m_start - 1)) +
                                              std::abs(h00) + std::abs(h11));
            if (lhs <= eps * rhs) break;
        }

        // Bulge chasing from m_start to hi - 1
        for (int k = m_start; k <= hi - 1; ++k) {
            const bool not_last = (k != hi - 1);
            if (k != m_start) {
                x = T(k, k - 1);
                y = T(k + 1, k - 1);
                z = not_last ? T(k + 2, k - 1) : 0.0;
            }
            const double scale = std::abs(x) + std::abs(y) + std::abs(z);
            if (scale == 0.0) continue;
            x /= scale;
            y /= scale;
            z /= scale;

            double r = std::sqrt(x * x + y * y + z * z);
            if (x < 0.0) r = -r;
            if (r == 0.0) continue;

            if (k != m_start) {
                T(k, k - 1) = -r * scale;
                T(k + 1, k - 1) = 0.0;
                if (not_last) T(k + 2, k - 1) = 0.0;
            } else if (m_start > lo) {
                T(k, k - 1) = -T(k, k - 1);
            }

            x += r;
            const double p_val = x / r;
            const double q_val = y / r;
            const double r_val = z / r;
            const double v1 = y / x;
            const double v2 = z / x;

            // Left update: rows k..k+2 (or k..k+1), cols k..n-1
            for (int j = k; j < n; ++j) {
                double sum = T(k, j) + v1 * T(k + 1, j);
                if (not_last) {
                    sum += v2 * T(k + 2, j);
                    T(k + 2, j) -= sum * r_val;
                }
                T(k + 1, j) -= sum * q_val;
                T(k, j) -= sum * p_val;
            }

            // Right update: rows 0..min(hi, k+3), cols k..k+2 (or k..k+1)
            const int row_end = std::min(hi, k + 3);
            for (int i = 0; i <= row_end; ++i) {
                double sum = p_val * T(i, k) + q_val * T(i, k + 1);
                if (not_last) {
                    sum += r_val * T(i, k + 2);
                    T(i, k + 2) -= sum * v2;
                }
                T(i, k + 1) -= sum * v1;
                T(i, k) -= sum;
            }

            // Accumulate orthogonal Z(:, k..k+2)
            for (int i = 0; i < n; ++i) {
                double sum = p_val * Z(i, k) + q_val * Z(i, k + 1);
                if (not_last) {
                    sum += r_val * Z(i, k + 2);
                    Z(i, k + 2) -= sum * v2;
                }
                Z(i, k + 1) -= sum * v1;
                Z(i, k) -= sum;
            }
        }
    }

    return all_finite(T) && all_finite(Z);
}

// Solve small dense linear system M * x = b (dim <= 4) with partial pivoting.
inline bool solve_small_linear(std::array<std::array<double, 4>, 4> M, std::array<double, 4> b,
                               int dim, std::array<double, 4>& x) noexcept {
    for (int col = 0; col < dim; ++col) {
        int piv = col;
        double max_abs = std::abs(M[static_cast<std::size_t>(col)][static_cast<std::size_t>(col)]);
        for (int row = col + 1; row < dim; ++row) {
            const double v =
                std::abs(M[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)]);
            if (v > max_abs) {
                max_abs = v;
                piv = row;
            }
        }
        if (max_abs <= 1e-300 || !std::isfinite(max_abs)) return false;
        if (piv != col) {
            std::swap(M[static_cast<std::size_t>(col)], M[static_cast<std::size_t>(piv)]);
            std::swap(b[static_cast<std::size_t>(col)], b[static_cast<std::size_t>(piv)]);
        }
        const double diag = M[static_cast<std::size_t>(col)][static_cast<std::size_t>(col)];
        for (int row = col + 1; row < dim; ++row) {
            const double f = M[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] / diag;
            M[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] = 0.0;
            for (int j = col + 1; j < dim; ++j) {
                M[static_cast<std::size_t>(row)][static_cast<std::size_t>(j)] -=
                    f * M[static_cast<std::size_t>(col)][static_cast<std::size_t>(j)];
            }
            b[static_cast<std::size_t>(row)] -= f * b[static_cast<std::size_t>(col)];
        }
    }
    for (int i = dim - 1; i >= 0; --i) {
        double s = b[static_cast<std::size_t>(i)];
        for (int j = i + 1; j < dim; ++j) {
            s -= M[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] *
                 x[static_cast<std::size_t>(j)];
        }
        const double diag = M[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)];
        if (std::abs(diag) <= 1e-300) return false;
        x[static_cast<std::size_t>(i)] = s / diag;
        if (!std::isfinite(x[static_cast<std::size_t>(i)])) return false;
    }
    return true;
}

// Swap two adjacent diagonal blocks of sizes n1, n2 in {1, 2} starting at index p in (T, Z).
inline bool swap_adjacent_schur_blocks(DenseMatrix& T, DenseMatrix& Z, int p, int n1, int n2) {
    const int n = T.rows;
    const int d = n1 + n2; // <= 4
    const int dim = n1 * n2;

    // Solve Sylvester equation: A11 * X - X * A22 = -A12
    // Unknowns: X(i, j) indexed by i * n2 + j for i in [0..n1), j in [0..n2).
    std::array<std::array<double, 4>, 4> M{};
    std::array<double, 4> rhs{};
    for (int i = 0; i < n1; ++i) {
        for (int j = 0; j < n2; ++j) {
            const int eq = i * n2 + j;
            rhs[static_cast<std::size_t>(eq)] = -T(p + i, p + n1 + j);
            for (int l = 0; l < n1; ++l) {
                M[static_cast<std::size_t>(eq)][static_cast<std::size_t>(l * n2 + j)] +=
                    T(p + i, p + l);
            }
            for (int r = 0; r < n2; ++r) {
                M[static_cast<std::size_t>(eq)][static_cast<std::size_t>(i * n2 + r)] -=
                    T(p + n1 + r, p + n1 + j);
            }
        }
    }

    std::array<double, 4> x_sol{};
    if (!solve_small_linear(M, rhs, dim, x_sol)) return false;

    // Build d x n2 basis matrix [X; I_{n2}] and compute its full d x d Householder QR -> Q
    DenseMatrix B(d, n2, 0.0);
    for (int i = 0; i < n1; ++i) {
        for (int j = 0; j < n2; ++j) {
            B(i, j) = x_sol[static_cast<std::size_t>(i * n2 + j)];
        }
    }
    for (int j = 0; j < n2; ++j) {
        B(n1 + j, j) = 1.0;
    }

    DenseMatrix Q;
    if (!householder_qr_full(B, Q)) return false;

    // Apply T(p:p+d, p:n) = Q^T * T(p:p+d, p:n)
    for (int j = p; j < n; ++j) {
        std::array<double, 4> tmp{};
        for (int i = 0; i < d; ++i) {
            double s = 0.0;
            for (int r = 0; r < d; ++r) {
                s += Q(r, i) * T(p + r, j);
            }
            tmp[static_cast<std::size_t>(i)] = s;
        }
        for (int i = 0; i < d; ++i) {
            T(p + i, j) = tmp[static_cast<std::size_t>(i)];
        }
    }
    // Apply T(0:p+d, p:p+d) = T(0:p+d, p:p+d) * Q
    for (int i = 0; i < p + d; ++i) {
        std::array<double, 4> tmp{};
        for (int j = 0; j < d; ++j) {
            double s = 0.0;
            for (int c = 0; c < d; ++c) {
                s += T(i, p + c) * Q(c, j);
            }
            tmp[static_cast<std::size_t>(j)] = s;
        }
        for (int j = 0; j < d; ++j) {
            T(i, p + j) = tmp[static_cast<std::size_t>(j)];
        }
    }
    // Accumulate Z(0:n, p:p+d) = Z(0:n, p:p+d) * Q
    for (int i = 0; i < n; ++i) {
        std::array<double, 4> tmp{};
        for (int j = 0; j < d; ++j) {
            double s = 0.0;
            for (int c = 0; c < d; ++c) {
                s += Z(i, p + c) * Q(c, j);
            }
            tmp[static_cast<std::size_t>(j)] = s;
        }
        for (int j = 0; j < d; ++j) {
            Z(i, p + j) = tmp[static_cast<std::size_t>(j)];
        }
    }

    // Verify sub-block below swapped blocks is small, then zero it cleanly
    double blk_norm = 0.0;
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            blk_norm = std::max(blk_norm, std::abs(T(p + i, p + j)));
        }
    }
    double sub_norm = 0.0;
    for (int i = n2; i < d; ++i) {
        for (int j = 0; j < n2; ++j) {
            sub_norm = std::max(sub_norm, std::abs(T(p + i, p + j)));
            T(p + i, p + j) = 0.0;
        }
    }
    if (blk_norm > 0.0 && sub_norm > 1e-6 * blk_norm) {
        return false;
    }

    if (n2 == 2) canonicalize_2x2_block(T, Z, p);
    if (n1 == 2) canonicalize_2x2_block(T, Z, p + n2);
    return all_finite(T) && all_finite(Z);
}

struct SchurBlock {
    int pos = 0;
    int size = 1;
    double mag = 0.0;
};

inline double block_priority(const DenseMatrix& T, int pos, int size) noexcept {
    if (size == 1) {
        const double mu = T(pos, pos);
        const double d1 = std::abs(1.0 - mu);
        const double d2 = (std::abs(mu) > 1e-300) ? std::abs(1.0 / mu - 1.0) : 1e300;
        return d1 + 0.5 * d2;
    }
    const double a = 0.5 * (T(pos, pos) + T(pos + 1, pos + 1));
    const double det = T(pos, pos) * T(pos + 1, pos + 1) - T(pos, pos + 1) * T(pos + 1, pos);
    const double b = std::sqrt(std::max(0.0, det - a * a));
    const double d1 = std::hypot(1.0 - a, b);
    const double r2 = std::max(det, 1e-300);
    const double d2 = std::hypot(a / r2 - 1.0, b / r2);
    return d1 + 0.5 * d2;
}

} // namespace hr_internal

// Compute the k_target smallest-magnitude harmonic Ritz pairs for the projected
// flexible GCRO-DR relation A * Z_hat = W_{m+1} * G_m using the standard real Schur
// decomposition of S = Q_G^T * M_cross * R_G^{-1} (where G_m = Q_G * R_G).
// Eigenvalues mu = 1/theta of S with largest |mu| correspond to smallest |theta|.
// Returns false on any degenerate/near-singular/non-convergent pencil so the caller
// can fall back cleanly to a fresh flexible restart (k = 0).
inline bool compute_harmonic_ritz_update(const DenseMatrix& G_m, const DenseMatrix& M_cross,
                                         int k_target, int k_max_allowed, HarmonicRitzResult& out) {
    out = HarmonicRitzResult{};
    const int m = G_m.cols;
    if (m <= 1 || G_m.rows != m + 1 || M_cross.rows != m + 1 || M_cross.cols != m ||
        k_target <= 0 || k_max_allowed <= 0) {
        return false;
    }
    if (!hr_internal::all_finite(G_m) || !hr_internal::all_finite(M_cross)) {
        return false;
    }

    // 1. Thin QR factorization G_m = Q_G * R_G
    DenseMatrix Q_G, R_G;
    if (!hr_internal::householder_qr_thin(G_m, Q_G, R_G)) {
        return false;
    }

    double norm_R = 0.0;
    for (double v : R_G.data) {
        norm_R += v * v;
    }
    norm_R = std::sqrt(norm_R);
    if (!std::isfinite(norm_R) || norm_R <= 1e-300) {
        return false;
    }
    for (int i = 0; i < m; ++i) {
        if (std::abs(R_G(i, i)) <= 1e-13 * norm_R) {
            return false;
        }
    }

    // 2. Form Y = Q_G^T * M_cross (m x m), then solve S * R_G = Y for S (m x m)
    DenseMatrix Y(m, m, 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            double s = 0.0;
            for (int r = 0; r < m + 1; ++r) {
                s += Q_G(r, i) * M_cross(r, j);
            }
            Y(i, j) = s;
        }
    }

    DenseMatrix S(m, m, 0.0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            double s = Y(i, j);
            for (int p = 0; p < j; ++p) {
                s -= S(i, p) * R_G(p, j);
            }
            S(i, j) = s / R_G(j, j);
        }
    }
    if (!hr_internal::all_finite(S)) {
        return false;
    }

    // 3. Real Schur decomposition S = Z * T * Z^T
    DenseMatrix T, Z;
    if (!hr_internal::real_schur_decomposition(S, T, Z)) {
        return false;
    }

    // 4. Identify 1x1 and 2x2 Schur blocks
    std::vector<hr_internal::SchurBlock> blocks;
    blocks.reserve(static_cast<std::size_t>(m));
    int pos = 0;
    while (pos < m) {
        if (pos + 1 < m && T(pos + 1, pos) != 0.0) {
            blocks.push_back({pos, 2, hr_internal::block_priority(T, pos, 2)});
            pos += 2;
        } else {
            blocks.push_back({pos, 1, hr_internal::block_priority(T, pos, 1)});
            pos += 1;
        }
    }

    // 5. Reorder Schur blocks so largest |mu| (= smallest |theta|) appear first.
    // We only need the leading blocks covering at least k_target columns to be moved up.
    int sorted_cols = 0;
    std::size_t front_idx = 0;
    while (sorted_cols < k_target && front_idx < blocks.size()) {
        // Find block with maximum magnitude among blocks[front_idx..]
        std::size_t best = front_idx;
        for (std::size_t b = front_idx + 1; b < blocks.size(); ++b) {
            if (blocks[b].mag > blocks[best].mag) {
                best = b;
            }
        }
        // Bubble blocks[best] left to front_idx
        while (best > front_idx) {
            const int n1 = blocks[best - 1].size;
            const int n2 = blocks[best].size;
            const int p_swap = blocks[best - 1].pos;
            if (!hr_internal::swap_adjacent_schur_blocks(T, Z, p_swap, n1, n2)) {
                return false;
            }
            std::swap(blocks[best - 1], blocks[best]);
            blocks[best - 1].pos = p_swap;
            blocks[best].pos = p_swap + n2;
            --best;
        }
        sorted_cols += blocks[front_idx].size;
        ++front_idx;
    }

    // Select k_eff without splitting a 2x2 complex conjugate block
    int k_eff = 0;
    for (const auto& blk : blocks) {
        if (k_eff >= k_target) break;
        if (k_eff + blk.size <= k_max_allowed) {
            k_eff += blk.size;
        } else {
            break;
        }
    }
    if (k_eff <= 0 || k_eff >= m) {
        return false;
    }

    // 6. Solve R_G * P_k = Z(:, 0..k_eff-1) by back-substitution, normalize columns of P_k by D
    DenseMatrix P_k(m, k_eff, 0.0);
    std::vector<double> D(static_cast<std::size_t>(k_eff), 1.0);
    for (int col = 0; col < k_eff; ++col) {
        for (int i = m - 1; i >= 0; --i) {
            double s = Z(i, col);
            for (int j = i + 1; j < m; ++j) {
                s -= R_G(i, j) * P_k(j, col);
            }
            P_k(i, col) = s / R_G(i, i);
        }
        double norm_sq = 0.0;
        for (int i = 0; i < m; ++i) {
            const double v = P_k(i, col);
            norm_sq += v * v;
        }
        const double col_norm = std::sqrt(norm_sq);
        if (!std::isfinite(col_norm) || col_norm <= 1e-300) {
            return false;
        }
        const double d_col = 1.0 / col_norm;
        if (!std::isfinite(d_col) || d_col <= 1e-300) {
            return false;
        }
        for (int i = 0; i < m; ++i) {
            P_k(i, col) *= d_col;
        }
        D[static_cast<std::size_t>(col)] = d_col;
    }

    // 7. Compute Q_C = Q_G * Z(:, 0..k_eff-1) ((m + 1) x k_eff, orthonormal)
    DenseMatrix Q_C(m + 1, k_eff, 0.0);
    for (int i = 0; i < m + 1; ++i) {
        for (int col = 0; col < k_eff; ++col) {
            double s = 0.0;
            for (int r = 0; r < m; ++r) {
                s += Q_G(i, r) * Z(r, col);
            }
            Q_C(i, col) = s;
        }
    }

    if (!hr_internal::all_finite(P_k) || !hr_internal::all_finite(Q_C)) {
        return false;
    }

    out.k_eff = k_eff;
    out.Q_C = std::move(Q_C);
    out.P_k = std::move(P_k);
    out.D = std::move(D);
    return true;
}

} // namespace openlbm::detail

#endif // OPENLBM_DETAIL_HARMONIC_RITZ_HPP
