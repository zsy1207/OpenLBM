#include <cmath>
#include <cstddef>
#include <iostream>
#include <random>
#include <vector>

#include "harmonic_ritz.hpp"

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

using openlbm::detail::compute_harmonic_ritz_update;
using openlbm::detail::DenseMatrix;
using openlbm::detail::HarmonicRitzResult;

} // namespace

int main() {
    // 1. Test Real Schur decomposition directly on a non-symmetric matrix with mixed real & complex
    // eigenvalues
    {
        const int n = 12;
        DenseMatrix A(n, n, 0.0);
        // Build block-diagonal with known eigenvalues:
        // real: 0.01, 0.05, 1.0, 2.0, -3.0, 5.0
        // complex pairs: 0.02 +- 0.03i (|lam| ~ 0.036), 0.1 +- 0.2i (|lam| ~ 0.224), 1.5 +- 2.5i
        A(0, 0) = 0.01;
        A(1, 1) = 0.05;
        A(2, 2) = 1.0;
        A(3, 3) = 2.0;
        A(4, 4) = -3.0;
        A(5, 5) = 5.0;
        A(6, 6) = 0.02;
        A(6, 7) = 0.03;
        A(7, 6) = -0.03;
        A(7, 7) = 0.02;
        A(8, 8) = 0.1;
        A(8, 9) = 0.2;
        A(9, 8) = -0.2;
        A(9, 9) = 0.1;
        A(10, 10) = 1.5;
        A(10, 11) = 2.5;
        A(11, 10) = -2.5;
        A(11, 11) = 1.5;

        // Similarity-transform A by a random orthogonal matrix Q
        std::mt19937 rng(42);
        std::normal_distribution<double> dist(0.0, 1.0);
        DenseMatrix R_rand(n, n, 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                R_rand(i, j) = dist(rng);
        DenseMatrix Q, R_unused;
        CHECK(openlbm::detail::hr_internal::householder_qr_thin(R_rand, Q, R_unused));

        // B = Q * A * Q^T
        DenseMatrix tmp(n, n, 0.0), B(n, n, 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                for (int k = 0; k < n; ++k)
                    tmp(i, j) += Q(i, k) * A(k, j);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                for (int k = 0; k < n; ++k)
                    B(i, j) += tmp(i, k) * Q(j, k);

        DenseMatrix T, Z;
        CHECK(openlbm::detail::hr_internal::real_schur_decomposition(B, T, Z));

        // Verify Z^T Z = I and Z T Z^T = B
        double max_orth_err = 0.0;
        double max_rec_err = 0.0;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double ztz = 0.0;
                for (int k = 0; k < n; ++k)
                    ztz += Z(k, i) * Z(k, j);
                max_orth_err = std::max(max_orth_err, std::abs(ztz - (i == j ? 1.0 : 0.0)));
            }
        }
        DenseMatrix ZT(n, n, 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                for (int k = 0; k < n; ++k)
                    ZT(i, j) += Z(i, k) * T(k, j);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double v = 0.0;
                for (int k = 0; k < n; ++k)
                    v += ZT(i, k) * Z(j, k);
                max_rec_err = std::max(max_rec_err, std::abs(v - B(i, j)));
            }
        }
        CHECK(max_orth_err < 1e-12);
        CHECK(max_rec_err < 1e-11);

        // Now test compute_harmonic_ritz_update on G_m = [B; 0] with M_cross = [I; 0]
        DenseMatrix G_m(n + 1, n, 0.0);
        DenseMatrix M_cross(n + 1, n, 0.0);
        for (int i = 0; i < n; ++i) {
            M_cross(i, i) = 1.0;
            for (int j = 0; j < n; ++j) {
                G_m(i, j) = B(i, j);
            }
        }
        // Add small subdiagonal in row n
        G_m(n, n - 1) = 1e-3;

        HarmonicRitzResult hr;
        CHECK(compute_harmonic_ritz_update(G_m, M_cross, 4, 5, hr));
        CHECK(hr.k_eff == 4 || hr.k_eff == 5);

        // Verify Q_C^T Q_C = I and G_m * P_k = Q_C * diag(D)
        double max_qc_err = 0.0;
        for (int i = 0; i < hr.k_eff; ++i) {
            for (int j = 0; j < hr.k_eff; ++j) {
                double s = 0.0;
                for (int r = 0; r < n + 1; ++r)
                    s += hr.Q_C(r, i) * hr.Q_C(r, j);
                max_qc_err = std::max(max_qc_err, std::abs(s - (i == j ? 1.0 : 0.0)));
            }
        }
        CHECK(max_qc_err < 1e-12);

        double max_gp_err = 0.0;
        for (int i = 0; i < n + 1; ++i) {
            for (int j = 0; j < hr.k_eff; ++j) {
                double gp = 0.0;
                for (int r = 0; r < n; ++r)
                    gp += G_m(i, r) * hr.P_k(r, j);
                const double qd = hr.Q_C(i, j) * hr.D[static_cast<std::size_t>(j)];
                max_gp_err = std::max(max_gp_err, std::abs(gp - qd));
            }
        }
        CHECK(max_gp_err < 1e-12);
    }

    // 2. Degenerate / singular G_m must return false cleanly without NaN
    {
        DenseMatrix G_zero(6, 5, 0.0);
        DenseMatrix M_cross(6, 5, 0.0);
        for (int i = 0; i < 5; ++i)
            M_cross(i, i) = 1.0;
        HarmonicRitzResult hr;
        CHECK(!compute_harmonic_ritz_update(G_zero, M_cross, 2, 3, hr));
        CHECK(hr.k_eff == 0);
    }

    if (g_failures > 0) {
        std::cerr << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "All Harmonic Ritz tests passed.\n";
    return 0;
}
