#ifndef OPENLBM_KERNEL_IMPL_NS
#error "OPENLBM_KERNEL_IMPL_NS must be defined before including operator_kernels_impl.hpp"
#endif

#include "kernels/operator_kernels.hpp"

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
#define OPENLBM_KERNEL_HAS_X86_MXCSR 1
#include <xmmintrin.h>
#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE3__)
#define OPENLBM_KERNEL_HAS_X86_DAZ 1
#if defined(__SSE3__) || defined(_M_X64)
#include <pmmintrin.h>
#endif
#else
#define OPENLBM_KERNEL_HAS_X86_DAZ 0
#endif
#else
#define OPENLBM_KERNEL_HAS_X86_MXCSR 0
#define OPENLBM_KERNEL_HAS_X86_DAZ 0
#endif

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#define OPENLBM_KERNEL_HAS_AARCH64_FPCR 1
#else
#define OPENLBM_KERNEL_HAS_AARCH64_FPCR 0
#endif

namespace openlbm::kernels::OPENLBM_KERNEL_IMPL_NS {

namespace {

// Thread-local RAII guard that flushes subnormals inside float32 Schur LU routines
// and restores the calling thread's FP control register on scope exit.
struct ScopedFlushDenormals {
    ScopedFlushDenormals() noexcept {
#if OPENLBM_KERNEL_HAS_X86_MXCSR
        prev_mxcsr_ = _mm_getcsr();
        unsigned int flush_bits = _MM_FLUSH_ZERO_ON;
#if OPENLBM_KERNEL_HAS_X86_DAZ
#ifdef _MM_DENORMALS_ZERO_ON
        flush_bits |= _MM_DENORMALS_ZERO_ON;
#else
        flush_bits |= 0x0040U;
#endif
#endif
        _mm_setcsr(prev_mxcsr_ | flush_bits);
#elif OPENLBM_KERNEL_HAS_AARCH64_FPCR
        std::uint64_t fpcr = 0;
        asm volatile("mrs %0, fpcr" : "=r"(fpcr));
        prev_fpcr_ = fpcr;
        const std::uint64_t next_fpcr = fpcr | (1ULL << 24);
        asm volatile("msr fpcr, %0" : : "r"(next_fpcr));
#endif
    }

    ~ScopedFlushDenormals() noexcept {
#if OPENLBM_KERNEL_HAS_X86_MXCSR
        _mm_setcsr(prev_mxcsr_);
#elif OPENLBM_KERNEL_HAS_AARCH64_FPCR
        asm volatile("msr fpcr, %0" : : "r"(prev_fpcr_));
#endif
    }

    ScopedFlushDenormals(const ScopedFlushDenormals&) = delete;
    ScopedFlushDenormals& operator=(const ScopedFlushDenormals&) = delete;

private:
#if OPENLBM_KERNEL_HAS_X86_MXCSR
    unsigned int prev_mxcsr_ = 0;
#elif OPENLBM_KERNEL_HAS_AARCH64_FPCR
    std::uint64_t prev_fpcr_ = 0;
#endif
};

struct NoOpGuard {
    NoOpGuard() noexcept = default;
};

template <typename R>
inline R abs_real(R v) noexcept {
    return (v < R(0)) ? -v : v;
}

// Private layout-compatible complex type used inside ISA-specific TUs so
// std::complex<T> inline/template methods can never emit weak COMDAT symbols
// compiled with AVX2/FMA flags that the linker could select for baseline TUs.
template <typename R>
struct Complex {
    R re;
    R im;

    constexpr Complex() noexcept : re(R(0)), im(R(0)) {}
    constexpr explicit Complex(R r) noexcept : re(r), im(R(0)) {}
    constexpr Complex(R r, R i) noexcept : re(r), im(i) {}
};

static_assert(
    sizeof(Complex<double>) == sizeof(std::complex<double>) &&
    alignof(Complex<double>) == alignof(std::complex<double>),
    "Complex<double> must be layout-compatible with std::complex<double>"
);
static_assert(
    sizeof(Complex<float>) == sizeof(std::complex<float>) &&
    alignof(Complex<float>) == alignof(std::complex<float>),
    "Complex<float> must be layout-compatible with std::complex<float>"
);

template <typename R>
inline bool operator==(Complex<R> a, Complex<R> b) noexcept {
    return a.re == b.re && a.im == b.im;
}

template <typename R>
inline Complex<R> operator*(Complex<R> a, Complex<R> b) noexcept {
    return Complex<R>(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}

template <typename R>
inline Complex<R>& operator-=(Complex<R>& a, Complex<R> b) noexcept {
    a.re -= b.re;
    a.im -= b.im;
    return a;
}

template <typename R>
inline Complex<R> operator/(Complex<R> a, Complex<R> b) noexcept {
    const R abs_br = abs_real(b.re);
    const R abs_bi = abs_real(b.im);
    if (abs_br >= abs_bi) {
        const R r = b.im / b.re;
        const R d = b.re + b.im * r;
        return Complex<R>((a.re + a.im * r) / d, (a.im - a.re * r) / d);
    }
    const R r = b.re / b.im;
    const R d = b.im + b.re * r;
    return Complex<R>((a.im + a.re * r) / d, (a.im * r - a.re) / d);
}

inline double complex_abs_double(Complex<double> z) noexcept {
    const double ar = abs_real(z.re);
    const double ai = abs_real(z.im);
    const double hi = (ar >= ai) ? ar : ai;
    const double lo = (ar >= ai) ? ai : ar;
    if (hi == 0.0) {
        return 0.0;
    }
    const double r = lo / hi;
    return hi * std::sqrt(1.0 + r * r);
}

template <typename T>
inline void lu_factor_impl(int n, T* A, int* piv) noexcept {
    static_assert(
        std::is_same_v<T, double> ||
        std::is_same_v<T, Complex<double>> ||
        std::is_same_v<T, Complex<float>>,
        "lu_factor_impl supports double, Complex<double>, and Complex<float>"
    );
    [[maybe_unused]] const std::conditional_t<
        std::is_same_v<T, Complex<float>>,
        ScopedFlushDenormals,
        NoOpGuard> flush_denormals;
    auto pivot_mag = [](T v) noexcept {
        if constexpr (std::is_same_v<T, double>) {
            return abs_real(v);
        } else if constexpr (std::is_same_v<T, Complex<float>>) {
            return abs_real(v.re) + abs_real(v.im);
        } else {
            return v.re * v.re + v.im * v.im;
        }
    };

    for (int i = 0; i < n; ++i) piv[i] = i;
    for (int k = 0; k < n; ++k) {
        int p = k;
        auto max_val = pivot_mag(A[static_cast<std::size_t>(k) * n + k]);
        for (int i = k + 1; i < n; ++i) {
            const auto v = pivot_mag(A[static_cast<std::size_t>(i) * n + k]);
            if (v > max_val) {
                max_val = v;
                p = i;
            }
        }
        if (p != k) {
            const int tmp_piv = piv[k];
            piv[k] = piv[p];
            piv[p] = tmp_piv;
            T* rk = A + static_cast<std::size_t>(k) * n;
            T* rp = A + static_cast<std::size_t>(p) * n;
            for (int j = 0; j < n; ++j) {
                const T tmp_val = rk[j];
                rk[j] = rp[j];
                rp[j] = tmp_val;
            }
        }
        T diag = A[static_cast<std::size_t>(k) * n + k];
        if constexpr (std::is_same_v<T, double>) {
            if (abs_real(diag) < 1e-30) {
                diag = (diag >= 0.0) ? 1e-30 : -1e-30;
                A[static_cast<std::size_t>(k) * n + k] = diag;
            }
        } else if constexpr (std::is_same_v<T, Complex<double>>) {
            if (complex_abs_double(diag) < 1e-30) {
                diag = Complex<double>(1e-30, 0.0);
                A[static_cast<std::size_t>(k) * n + k] = diag;
            }
        } else {
            if (abs_real(diag.re) + abs_real(diag.im) < 1e-25f) {
                diag = Complex<float>(1e-25f, 0.0f);
                A[static_cast<std::size_t>(k) * n + k] = diag;
            }
        }
        const T inv_diag = T(1) / diag;
        const T* OPENLBM_RESTRICT rk = A + static_cast<std::size_t>(k) * n;
        for (int i = k + 1; i < n; ++i) {
            T* OPENLBM_RESTRICT ri = A + static_cast<std::size_t>(i) * n;
            const T mult = ri[k] * inv_diag;
            if (mult == T(0)) {
                ri[k] = T(0);
                continue;
            }
            ri[k] = mult;
            for (int j = k + 1; j < n; ++j) {
                ri[j] -= mult * rk[j];
            }
        }
    }
}

template <typename T>
inline void lu_solve_impl(
    int n, const T* OPENLBM_RESTRICT LU, const int* OPENLBM_RESTRICT piv,
    T* OPENLBM_RESTRICT b, T* OPENLBM_RESTRICT x
) noexcept {
    [[maybe_unused]] const std::conditional_t<
        std::is_same_v<T, Complex<float>>,
        ScopedFlushDenormals,
        NoOpGuard> flush_denormals;
    for (int i = 0; i < n; ++i) x[i] = b[piv[i]];
    for (int i = 0; i < n; ++i) {
        T sum = x[i];
        const T* OPENLBM_RESTRICT row = LU + static_cast<std::size_t>(i) * n;
        for (int j = 0; j < i; ++j) sum -= row[j] * x[j];
        x[i] = sum;
    }
    for (int i = n - 1; i >= 0; --i) {
        T sum = x[i];
        const T* OPENLBM_RESTRICT row = LU + static_cast<std::size_t>(i) * n;
        for (int j = i + 1; j < n; ++j) sum -= row[j] * x[j];
        x[i] = sum / row[i];
    }
    for (int i = 0; i < n; ++i) b[i] = x[i];
}

}  // namespace

void lu_factor_double(int n, double* A, int* piv) noexcept {
    lu_factor_impl(n, A, piv);
}

void lu_factor_cdouble(int n, std::complex<double>* A, int* piv) noexcept {
    lu_factor_impl(n, reinterpret_cast<Complex<double>*>(A), piv);
}

void lu_factor_cfloat(int n, std::complex<float>* A, int* piv) noexcept {
    lu_factor_impl(n, reinterpret_cast<Complex<float>*>(A), piv);
}

void lu_solve_double(
    int n, const double* OPENLBM_RESTRICT LU, const int* OPENLBM_RESTRICT piv,
    double* OPENLBM_RESTRICT b, double* OPENLBM_RESTRICT x
) noexcept {
    lu_solve_impl(n, LU, piv, b, x);
}

void lu_solve_cdouble(
    int n, const std::complex<double>* OPENLBM_RESTRICT LU, const int* OPENLBM_RESTRICT piv,
    std::complex<double>* OPENLBM_RESTRICT b, std::complex<double>* OPENLBM_RESTRICT x
) noexcept {
    lu_solve_impl(
        n,
        reinterpret_cast<const Complex<double>*>(LU),
        piv,
        reinterpret_cast<Complex<double>*>(b),
        reinterpret_cast<Complex<double>*>(x)
    );
}

void lu_solve_cfloat(
    int n, const std::complex<float>* OPENLBM_RESTRICT LU, const int* OPENLBM_RESTRICT piv,
    std::complex<float>* OPENLBM_RESTRICT b, std::complex<float>* OPENLBM_RESTRICT x
) noexcept {
    lu_solve_impl(
        n,
        reinterpret_cast<const Complex<float>*>(LU),
        piv,
        reinterpret_cast<Complex<float>*>(b),
        reinterpret_cast<Complex<float>*>(x)
    );
}

void lu_solve_cfloat_to_cdouble(
    int n, const std::complex<float>* OPENLBM_RESTRICT LU_in, const int* OPENLBM_RESTRICT piv,
    std::complex<double>* OPENLBM_RESTRICT b_in, std::complex<double>* OPENLBM_RESTRICT x_in
) noexcept {
    using cdouble = Complex<double>;
    const auto* OPENLBM_RESTRICT LU = reinterpret_cast<const Complex<float>*>(LU_in);
    auto* OPENLBM_RESTRICT b = reinterpret_cast<cdouble*>(b_in);
    auto* OPENLBM_RESTRICT x = reinterpret_cast<cdouble*>(x_in);
    for (int i = 0; i < n; ++i) x[i] = b[piv[i]];
    for (int i = 0; i < n; ++i) {
        cdouble sum = x[i];
        const Complex<float>* OPENLBM_RESTRICT row = LU + static_cast<std::size_t>(i) * n;
        for (int j = 0; j < i; ++j) {
            const cdouble a(static_cast<double>(row[j].re), static_cast<double>(row[j].im));
            sum -= a * x[j];
        }
        x[i] = sum;
    }
    for (int i = n - 1; i >= 0; --i) {
        cdouble sum = x[i];
        const Complex<float>* OPENLBM_RESTRICT row = LU + static_cast<std::size_t>(i) * n;
        for (int j = i + 1; j < n; ++j) {
            const cdouble a(static_cast<double>(row[j].re), static_cast<double>(row[j].im));
            sum -= a * x[j];
        }
        const cdouble diag(static_cast<double>(row[i].re), static_cast<double>(row[i].im));
        x[i] = sum / diag;
    }
    for (int i = 0; i < n; ++i) b[i] = x[i];
}

void lu_solve_multi_double(
    int n, int B,
    const double* OPENLBM_RESTRICT LU,
    const int* OPENLBM_RESTRICT piv,
    const double* OPENLBM_RESTRICT rhs,
    double* OPENLBM_RESTRICT x
) noexcept {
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

void solve_zonal_vor_temp_level(
    int Nm, int k, std::size_t m_mat_off, std::size_t m_piv_off,
    const std::complex<float>* Lvor_lu, const int* Lvor_piv,
    const std::complex<float>* LT_lu, const int* LT_piv, const float* CTv_im,
    std::complex<double>* OPENLBM_RESTRICT vk_in, std::complex<double>* OPENLBM_RESTRICT tk_in,
    std::complex<double>* OPENLBM_RESTRICT z_tmp
) noexcept {
    const std::size_t Nm_sz = static_cast<std::size_t>(Nm);
    const std::size_t k_sz = static_cast<std::size_t>(k);
    const std::size_t mat_off = m_mat_off + k_sz * Nm_sz * Nm_sz;
    const std::size_t piv_off = m_piv_off + k_sz * Nm_sz;

    lu_solve_cfloat_to_cdouble(Nm, Lvor_lu + mat_off, Lvor_piv + piv_off, vk_in, z_tmp);
    const auto* OPENLBM_RESTRICT vk = reinterpret_cast<const Complex<double>*>(vk_in);
    auto* OPENLBM_RESTRICT tk = reinterpret_cast<Complex<double>*>(tk_in);
    const float* OPENLBM_RESTRICT CTv = CTv_im + mat_off;
    for (int i = 0; i < Nm; ++i) {
        Complex<double> rhs_t = tk[i];
        const float* OPENLBM_RESTRICT CTv_row = CTv + static_cast<std::size_t>(i) * Nm_sz;
        for (int j = 0; j < Nm; ++j) {
            const double c_im = static_cast<double>(CTv_row[j]);
            rhs_t.re += c_im * vk[j].im;
            rhs_t.im -= c_im * vk[j].re;
        }
        tk[i] = rhs_t;
    }
    lu_solve_cfloat_to_cdouble(Nm, LT_lu + mat_off, LT_piv + piv_off, tk_in, z_tmp);
}

void cfloat_gemm_sub(
    int dc, int dn,
    const std::complex<float>* OPENLBM_RESTRICT C_in,
    const std::complex<float>* OPENLBM_RESTRICT W_in,
    std::complex<float>* OPENLBM_RESTRICT B_in
) noexcept {
    const ScopedFlushDenormals flush_denormals;
    const auto* OPENLBM_RESTRICT C = reinterpret_cast<const Complex<float>*>(C_in);
    const auto* OPENLBM_RESTRICT W = reinterpret_cast<const Complex<float>*>(W_in);
    auto* OPENLBM_RESTRICT B = reinterpret_cast<Complex<float>*>(B_in);
    for (int r = 0; r < dc; ++r) {
        const Complex<float>* OPENLBM_RESTRICT Crow = C + static_cast<std::size_t>(r) * dn;
        Complex<float>* OPENLBM_RESTRICT Brow = B + static_cast<std::size_t>(r) * dc;
        for (int p = 0; p < dn; ++p) {
            const Complex<float> c = Crow[p];
            const Complex<float>* OPENLBM_RESTRICT Wrow = W + static_cast<std::size_t>(p) * dc;
            for (int l = 0; l < dc; ++l) {
                Brow[l] -= c * Wrow[l];
            }
        }
    }
}

void imex_row_tile_accum(
    int K, int B, double row_scale,
    const double* OPENLBM_RESTRICT M_row,
    const double* OPENLBM_RESTRICT X,
    double* OPENLBM_RESTRICT out_row
) noexcept {
    const std::size_t B_sz = static_cast<std::size_t>(B);
    for (int l = 0; l < K; ++l) {
        const double coef = row_scale * M_row[l];
        const double* OPENLBM_RESTRICT X_l = X + static_cast<std::size_t>(l) * B_sz;
        for (int b = 0; b < B; ++b) {
            out_row[b] += coef * X_l[b];
        }
    }
}

void apply_phase2_tile(
    const ApplyPhase2Params& params,
    std::size_t i0,
    int len,
    double* OPENLBM_RESTRICT A_p_buf,
    double* OPENLBM_RESTRICT DA_p_buf,
    double* OPENLBM_RESTRICT sigdot_p_tb_buf,
    double* OPENLBM_RESTRICT omega_p_buf
) noexcept {
    constexpr std::size_t TILE = static_cast<std::size_t>(kOperatorApplyTile);
    const int K = params.K;
    const std::size_t level_stride = params.level_stride;

    double S_p[TILE];
    for (int t = 0; t < len; ++t) S_p[t] = 0.0;

    const double* OPENLBM_RESTRICT dpx_b = params.bs_dpx + i0;
    const double* OPENLBM_RESTRICT dpy_b = params.bs_dpy + i0;
    const double* OPENLBM_RESTRICT dpx_p = params.dpi_p_dx + i0;
    const double* OPENLBM_RESTRICT dpy_p = params.dpi_p_dy + i0;

    for (int k = 0; k < K; ++k) {
        const std::size_t base = static_cast<std::size_t>(k) * level_stride + i0;
        const double* OPENLBM_RESTRICT ub = params.bs_u + base;
        const double* OPENLBM_RESTRICT vb = params.bs_v + base;
        const double* OPENLBM_RESTRICT up = params.u_p + base;
        const double* OPENLBM_RESTRICT vp = params.v_p + base;
        const double* OPENLBM_RESTRICT dp = params.div_p + base;
        double* OPENLBM_RESTRICT ak = A_p_buf + static_cast<std::size_t>(k) * TILE;
        double* OPENLBM_RESTRICT dak = DA_p_buf + static_cast<std::size_t>(k) * TILE;
        const double ds = params.dsigma[k];
        for (int t = 0; t < len; ++t) {
            const double a = ub[t] * dpx_p[t] + vb[t] * dpy_p[t]
                           + up[t] * dpx_b[t] + vp[t] * dpy_b[t];
            const double da = dp[t] + a;
            ak[t] = a;
            dak[t] = da;
            S_p[t] += ds * da;
        }
    }

    double* OPENLBM_RESTRICT dpi_out = params.dpi_dt_grid + i0;
    for (int t = 0; t < len; ++t) dpi_out[t] = -S_p[t];

    // Half-level sigdot_p in canonical top-to-bottom order
    double* OPENLBM_RESTRICT sd0 = sigdot_p_tb_buf;
    double* OPENLBM_RESTRICT sdK = sigdot_p_tb_buf + static_cast<std::size_t>(K) * TILE;
    for (int t = 0; t < len; ++t) {
        sd0[t] = 0.0;
        sdK[t] = 0.0;
    }
    double above[TILE] = {};
    // The prefix mean gives W before adding the current layer
    // and the normalized velocity at the next face afterwards.
    for (int p = 0; p < K; ++p) {
        const int k = params.top_to_bot[p];
        const auto& layer = params.mass_flux_tb[p];
        const std::size_t off = static_cast<std::size_t>(k) * TILE;
        const double* OPENLBM_RESTRICT dak = DA_p_buf + off;
        const double* OPENLBM_RESTRICT ak = A_p_buf + off;
        double* OPENLBM_RESTRICT ok = omega_p_buf + off;
        double* OPENLBM_RESTRICT sdn = sigdot_p_tb_buf + static_cast<std::size_t>(p + 1) * TILE;
        const double alpha_p = params.alpha_tb[p];
        const double carry = layer.carry;
        const double local = layer.local;
        const double omega_weight = layer.omega_weight;
        for (int t = 0; t < len; ++t) {
            ok[t] = ak[t] - (omega_weight * above[t] + alpha_p * dak[t]);
            // Keep ratio-first mass-flux advance directly in ISA-private kernel code
            // instead of calling Grid::MassFluxLayer::advance (shared weak COMDAT).
            above[t] = carry * above[t] + local * dak[t];
            if (p + 1 < K) sdn[t] = S_p[t] - above[t];
        }
    }

    // Vertical advection + momentum/thermodynamic grid tendencies
    for (int p = 0; p < K; ++p) {
        const int k = params.top_to_bot[p];
        const std::size_t base = static_cast<std::size_t>(k) * level_stride + i0;
        // Normalized interface velocities must be multiplied by
        // h[i]/ds[p] for each face, never by h[i] in isolation.
        const auto& layer = params.mass_flux_tb[p];
        const double r_gas = params.r_gas;
        const double kappa = params.kappa;
        const double T0_k = params.T0[k];

        const double* OPENLBM_RESTRICT ub = params.bs_u + base;
        const double* OPENLBM_RESTRICT vb = params.bs_v + base;
        const double* OPENLBM_RESTRICT etab = params.bs_abs_vor + base;
        const double* OPENLBM_RESTRICT db = params.bs_div + base;
        const double* OPENLBM_RESTRICT Tb = params.bs_T + base;
        const double* OPENLBM_RESTRICT opb = params.bs_op + base;

        const double* OPENLBM_RESTRICT up = params.u_p + base;
        const double* OPENLBM_RESTRICT vp = params.v_p + base;
        double* OPENLBM_RESTRICT vor_ke = params.vor_p + base;
        double* OPENLBM_RESTRICT div_tsr = params.div_p + base;
        const double* OPENLBM_RESTRICT Tp = params.T_p + base;
        const double* OPENLBM_RESTRICT ok = omega_p_buf + static_cast<std::size_t>(k) * TILE;

        double vadv_u[TILE], vadv_v[TILE], vadv_T[TILE];
        for (int t = 0; t < len; ++t) {
            vadv_u[t] = 0.0;
            vadv_v[t] = 0.0;
            vadv_T[t] = 0.0;
        }

        if (p + 1 < K) {
            const int k_dn = params.top_to_bot[p + 1];
            const std::size_t bdn = static_cast<std::size_t>(k_dn) * level_stride + i0;
            const double* OPENLBM_RESTRICT ubd = params.bs_u + bdn;
            const double* OPENLBM_RESTRICT vbd = params.bs_v + bdn;
            const double* OPENLBM_RESTRICT Tbd = params.bs_T + bdn;
            const double* OPENLBM_RESTRICT upd = params.u_p + bdn;
            const double* OPENLBM_RESTRICT vpd = params.v_p + bdn;
            const double* OPENLBM_RESTRICT Tpd = params.T_p + bdn;
            const double* OPENLBM_RESTRICT sdb = params.bs_sd + static_cast<std::size_t>(p + 1) * level_stride + i0;
            const double* OPENLBM_RESTRICT sdp = sigdot_p_tb_buf + static_cast<std::size_t>(p + 1) * TILE;
            const double scale = layer.lower_scale;
            for (int t = 0; t < len; ++t) {
                const double dp = scale * sdp[t];
                const double dbasic = scale * sdb[t];
                vadv_u[t] += dp * (ubd[t] - ub[t]) + dbasic * (upd[t] - up[t]);
                vadv_v[t] += dp * (vbd[t] - vb[t]) + dbasic * (vpd[t] - vp[t]);
                vadv_T[t] += dp * (Tbd[t] - Tb[t]) + dbasic * (Tpd[t] - Tp[t]);
            }
        }
        if (p > 0) {
            const int k_up = params.top_to_bot[p - 1];
            const std::size_t bup = static_cast<std::size_t>(k_up) * level_stride + i0;
            const double* OPENLBM_RESTRICT ubu = params.bs_u + bup;
            const double* OPENLBM_RESTRICT vbu = params.bs_v + bup;
            const double* OPENLBM_RESTRICT Tbu = params.bs_T + bup;
            const double* OPENLBM_RESTRICT upu = params.u_p + bup;
            const double* OPENLBM_RESTRICT vpu = params.v_p + bup;
            const double* OPENLBM_RESTRICT Tpu = params.T_p + bup;
            const double* OPENLBM_RESTRICT sdb = params.bs_sd + static_cast<std::size_t>(p) * level_stride + i0;
            const double* OPENLBM_RESTRICT sdp = sigdot_p_tb_buf + static_cast<std::size_t>(p) * TILE;
            const double scale = layer.upper_scale;
            for (int t = 0; t < len; ++t) {
                const double dp = scale * sdp[t];
                const double dbasic = scale * sdb[t];
                vadv_u[t] += dp * (ub[t] - ubu[t]) + dbasic * (up[t] - upu[t]);
                vadv_v[t] += dp * (vb[t] - vbu[t]) + dbasic * (vp[t] - vpu[t]);
                vadv_T[t] += dp * (Tb[t] - Tbu[t]) + dbasic * (Tp[t] - Tpu[t]);
            }
        }

        double* OPENLBM_RESTRICT Fu_k = params.Fu + base;
        double* OPENLBM_RESTRICT Fv_k = params.Fv + base;
        double* OPENLBM_RESTRICT Tfx_k = params.T_flux_x + base;
        double* OPENLBM_RESTRICT Tfy_k = params.T_flux_y + base;

        for (int t = 0; t < len; ++t) {
            const double zp_t = vor_ke[t];
            const double dp_t = div_tsr[t];
            const double tab = Tb[t] - T0_k;
            Fu_k[t] = etab[t] * vp[t] + zp_t * vb[t] - 0.5 * vadv_u[t]
                    - r_gas * (Tp[t] * dpx_b[t] + tab * dpx_p[t]);
            Fv_k[t] = -etab[t] * up[t] - zp_t * ub[t] - 0.5 * vadv_v[t]
                    - r_gas * (Tp[t] * dpy_b[t] + tab * dpy_p[t]);
            vor_ke[t] = ub[t] * up[t] + vb[t] * vp[t];
            Tfx_k[t] = ub[t] * Tp[t] + up[t] * tab;
            Tfy_k[t] = vb[t] * Tp[t] + vp[t] * tab;
            div_tsr[t] = Tp[t] * db[t] + tab * dp_t - 0.5 * vadv_T[t]
                       + kappa * (Tb[t] * ok[t] + Tp[t] * opb[t]);
        }
    }
}

}  // namespace openlbm::kernels::OPENLBM_KERNEL_IMPL_NS
