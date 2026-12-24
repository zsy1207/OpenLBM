#include "openlbm/operator.hpp"
#include "omp_bounds.hpp"
#include "openlbm/portability.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64) ||                                  \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
#define OPENLBM_HAS_X86_MXCSR 1
#include <xmmintrin.h>
#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE3__)
#define OPENLBM_HAS_X86_DAZ 1
#if defined(__SSE3__) || defined(_M_X64)
#include <pmmintrin.h>
#endif
#else
#define OPENLBM_HAS_X86_DAZ 0
#endif
#else
#define OPENLBM_HAS_X86_MXCSR 0
#define OPENLBM_HAS_X86_DAZ 0
#endif

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#define OPENLBM_HAS_AARCH64_FPCR 1
#else
#define OPENLBM_HAS_AARCH64_FPCR 0
#endif

namespace openlbm {

namespace {

// Thread-local RAII guard that flushes subnormals inside float32 Schur LU routines
// and restores the calling thread's FP control register on scope exit.
//
// Platform behavior:
// - x86_64 (GCC/Clang __x86_64__, MSVC _M_X64) and SSE3+ (__SSE3__):
//   enables both FTZ (_MM_FLUSH_ZERO_ON) and DAZ (MXCSR bit 6) in MXCSR.
// - 32-bit x86 with SSE/SSE2 but without __SSE3__ (__SSE__ or MSVC _M_IX86_FP >= 1):
//   enables FTZ only and intentionally omits DAZ, because pre-DAZ SSE/early-SSE2
//   CPUs lack bit 6 in MXCSR_MASK and raise #GP on LDMXCSR if DAZ is set.
// - AArch64 (__aarch64__ on GCC/Clang):
//   sets FPCR bit 24 (FZ), which flushes both denormal inputs and outputs.
// - Other targets (including MSVC ARM64 _M_ARM64 and non-SSE ISAs):
//   compiles cleanly as a no-op with standard IEEE-754 gradual underflow.
struct ScopedFlushDenormals {
    ScopedFlushDenormals() noexcept {
#if OPENLBM_HAS_X86_MXCSR
        prev_mxcsr_ = _mm_getcsr();
        unsigned int flush_bits = _MM_FLUSH_ZERO_ON;
#if OPENLBM_HAS_X86_DAZ
#ifdef _MM_DENORMALS_ZERO_ON
        flush_bits |= _MM_DENORMALS_ZERO_ON;
#else
        // MXCSR bit 6 (DAZ): architecturally supported on all x86_64 CPUs
        // even when compiling for baseline -march=x86-64 without -msse3.
        flush_bits |= 0x0040U;
#endif
#endif
        _mm_setcsr(prev_mxcsr_ | flush_bits);
#elif OPENLBM_HAS_AARCH64_FPCR
        std::uint64_t fpcr = 0;
        asm volatile("mrs %0, fpcr" : "=r"(fpcr));
        prev_fpcr_ = fpcr;
        const std::uint64_t next_fpcr = fpcr | (1ULL << 24);
        asm volatile("msr fpcr, %0" : : "r"(next_fpcr));
#endif
    }

    ~ScopedFlushDenormals() noexcept {
#if OPENLBM_HAS_X86_MXCSR
        _mm_setcsr(prev_mxcsr_);
#elif OPENLBM_HAS_AARCH64_FPCR
        asm volatile("msr fpcr, %0" : : "r"(prev_fpcr_));
#endif
    }

    ScopedFlushDenormals(const ScopedFlushDenormals&) = delete;
    ScopedFlushDenormals& operator=(const ScopedFlushDenormals&) = delete;

private:
#if OPENLBM_HAS_X86_MXCSR
    unsigned int prev_mxcsr_ = 0;
#elif OPENLBM_HAS_AARCH64_FPCR
    std::uint64_t prev_fpcr_ = 0;
#endif
};

struct NoOpGuard {
    NoOpGuard() noexcept = default;
};

inline double safe_neg_diag(double rate) noexcept {
    return (rate > 1e-12) ? -rate : -1e-7;
}

int resolve_schur_cutoff(int T, int default_cutoff) noexcept {
    int cutoff = default_cutoff;
    const char* env_val = nullptr;
#if defined(_MSC_VER)
    char env_buf[64] = {};
    std::size_t env_len = 0;
    if (getenv_s(&env_len, env_buf, sizeof(env_buf), "OPENLBM_SCHUR_CUTOFF") == 0 && env_len > 1) {
        env_val = env_buf;
    }
#else
    env_val = std::getenv("OPENLBM_SCHUR_CUTOFF");
#endif
    if (env_val != nullptr && env_val[0] != '\0') {
        errno = 0;
        char* end = nullptr;
        const long parsed = std::strtol(env_val, &end, 10);
        if (end != env_val && *end == '\0' && parsed >= 0) {
            if (errno == ERANGE || parsed > static_cast<long>(T)) {
                cutoff = T;
            } else {
                cutoff = static_cast<int>(parsed);
            }
        }
    }
    return std::clamp(cutoff, 0, T);
}

// Add scale * (G T + R T0 pi) to a packed [level][mode] tile.
// Only the full layers below the current level enter the running sum.
template <int Width>
void add_hydrostatic_tile(const Grid& grid, int B, double scale, const double* OPENLBM_RESTRICT T0,
                          const double* OPENLBM_RESTRICT pi,
                          const double* OPENLBM_RESTRICT temperature,
                          double* OPENLBM_RESTRICT out) noexcept {
    double below[Width] = {};
    const double factor = scale * grid.r_gas;
    for (int p = grid.nlev - 1; p >= 0; --p) {
        const int k = grid.top_to_bot[p];
        const std::size_t off = static_cast<std::size_t>(k) * B;
        const double diag = factor * grid.alpha_tb[p];
        const double full = factor * grid.full_log_interval(p);
        const double c_pi = factor * T0[k];
        for (int b = 0; b < B; ++b) {
            out[off + b] += c_pi * pi[b] + below[b] + diag * temperature[off + b];
            below[b] += full * temperature[off + b];
        }
    }
}

inline double safe_imex_denom(double val) noexcept {
    if (std::abs(val) < 1e-30) {
        return (val >= 0.0) ? 1e-30 : -1e-30;
    }
    return val;
}

// Minimum magnitude of eliminated pivots 1 + alpha*(newtonian_T[k] + hd) and
// 1 + alpha*pi_damping for using the K x K Schur complement. For alpha >= 0 all
// eliminated pivots are >= 1.0, so this threshold only triggers for negative alpha
// near or at a damping pole, switching that wavenumber to pivoted (2K+1)x(2K+1) LU.
constexpr double kImexSchurPivotTol = 0.1;
inline int omp_num_slots() noexcept {
    return detail::omp_capped_team_size();
}

inline int omp_tid() noexcept {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

inline int omp_num_threads() noexcept {
#ifdef _OPENMP
    return std::max(1, omp_get_num_threads());
#else
    return 1;
#endif
}

template <typename T> void lu_factor(int n, T* A, int* piv) {
    static_assert(std::is_same_v<T, double> || std::is_same_v<T, std::complex<double>> ||
                      std::is_same_v<T, std::complex<float>>,
                  "lu_factor supports double, std::complex<double>, and std::complex<float>");
    [[maybe_unused]] const std::conditional_t<std::is_same_v<T, std::complex<float>>,
                                              ScopedFlushDenormals, NoOpGuard> flush_denormals;
    auto pivot_mag = [](T v) noexcept {
        if constexpr (std::is_same_v<T, double>) {
            return std::abs(v);
        } else if constexpr (std::is_same_v<T, std::complex<float>>) {
            return std::abs(v.real()) + std::abs(v.imag());
        } else {
            return std::norm(v);
        }
    };

    for (int i = 0; i < n; ++i)
        piv[i] = i;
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
            std::swap(piv[k], piv[p]);
            T* rk = A + static_cast<std::size_t>(k) * n;
            T* rp = A + static_cast<std::size_t>(p) * n;
            for (int j = 0; j < n; ++j) {
                std::swap(rk[j], rp[j]);
            }
        }
        T diag = A[static_cast<std::size_t>(k) * n + k];
        if constexpr (std::is_same_v<T, double>) {
            if (std::abs(diag) < 1e-30) {
                diag = (diag >= 0.0) ? 1e-30 : -1e-30;
                A[static_cast<std::size_t>(k) * n + k] = diag;
            }
        } else if constexpr (std::is_same_v<T, std::complex<double>>) {
            if (std::abs(diag) < 1e-30) {
                diag = std::complex<double>(1e-30, 0.0);
                A[static_cast<std::size_t>(k) * n + k] = diag;
            }
        } else {
            if (std::abs(diag.real()) + std::abs(diag.imag()) < 1e-25f) {
                diag = std::complex<float>(1e-25f, 0.0f);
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
void lu_solve(int n, const T* OPENLBM_RESTRICT LU, const int* OPENLBM_RESTRICT piv,
              T* OPENLBM_RESTRICT b, T* OPENLBM_RESTRICT x) {
    [[maybe_unused]] const std::conditional_t<std::is_same_v<T, std::complex<float>>,
                                              ScopedFlushDenormals, NoOpGuard> flush_denormals;
    for (int i = 0; i < n; ++i)
        x[i] = b[piv[i]];
    for (int i = 0; i < n; ++i) {
        T sum = x[i];
        const T* OPENLBM_RESTRICT row = LU + static_cast<std::size_t>(i) * n;
        for (int j = 0; j < i; ++j)
            sum -= row[j] * x[j];
        x[i] = sum;
    }
    for (int i = n - 1; i >= 0; --i) {
        T sum = x[i];
        const T* OPENLBM_RESTRICT row = LU + static_cast<std::size_t>(i) * n;
        for (int j = i + 1; j < n; ++j)
            sum -= row[j] * x[j];
        x[i] = sum / row[i];
    }
    for (int i = 0; i < n; ++i)
        b[i] = x[i];
}

void lu_solve(int n, const std::complex<float>* OPENLBM_RESTRICT LU,
              const int* OPENLBM_RESTRICT piv, std::complex<double>* OPENLBM_RESTRICT b,
              std::complex<double>* OPENLBM_RESTRICT x) {
    using cdouble = std::complex<double>;
    for (int i = 0; i < n; ++i)
        x[i] = b[piv[i]];
    for (int i = 0; i < n; ++i) {
        cdouble sum = x[i];
        const std::complex<float>* OPENLBM_RESTRICT row = LU + static_cast<std::size_t>(i) * n;
        for (int j = 0; j < i; ++j) {
            const cdouble a(static_cast<double>(row[j].real()), static_cast<double>(row[j].imag()));
            sum -= a * x[j];
        }
        x[i] = sum;
    }
    for (int i = n - 1; i >= 0; --i) {
        cdouble sum = x[i];
        const std::complex<float>* OPENLBM_RESTRICT row = LU + static_cast<std::size_t>(i) * n;
        for (int j = i + 1; j < n; ++j) {
            const cdouble a(static_cast<double>(row[j].real()), static_cast<double>(row[j].imag()));
            sum -= a * x[j];
        }
        const cdouble diag(static_cast<double>(row[i].real()), static_cast<double>(row[i].imag()));
        x[i] = sum / diag;
    }
    for (int i = 0; i < n; ++i)
        b[i] = x[i];
}

inline float flush_subnormal_float(double v) noexcept {
    const float f = static_cast<float>(v);
    return (std::abs(f) < std::numeric_limits<float>::min()) ? 0.0f : f;
}

inline std::complex<float> flush_subnormal_cfloat(std::complex<double> v) noexcept {
    return std::complex<float>(flush_subnormal_float(v.real()), flush_subnormal_float(v.imag()));
}

// Solve LU * X = RHS for B contiguous right-hand sides stored in [n][B] row-major layout.
// Writes solution directly to x (size n * B); rhs and x must not alias.
void lu_solve_multi(int n, int B, const double* OPENLBM_RESTRICT LU,
                    const int* OPENLBM_RESTRICT piv, const double* OPENLBM_RESTRICT rhs,
                    double* OPENLBM_RESTRICT x) {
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

inline void solve_zonal_vor_temp_level(int Nm, int k, std::size_t m_mat_off, std::size_t m_piv_off,
                                       const std::complex<float>* Lvor_lu, const int* Lvor_piv,
                                       const std::complex<float>* LT_lu, const int* LT_piv,
                                       const float* CTv_im,
                                       std::complex<double>* OPENLBM_RESTRICT vk,
                                       std::complex<double>* OPENLBM_RESTRICT tk,
                                       std::complex<double>* OPENLBM_RESTRICT z_tmp) {
    const std::size_t Nm_sz = static_cast<std::size_t>(Nm);
    const std::size_t k_sz = static_cast<std::size_t>(k);
    const std::size_t mat_off = m_mat_off + k_sz * Nm_sz * Nm_sz;
    const std::size_t piv_off = m_piv_off + k_sz * Nm_sz;

    lu_solve(Nm, Lvor_lu + mat_off, Lvor_piv + piv_off, vk, z_tmp);
    const float* CTv = CTv_im + mat_off;
    for (int i = 0; i < Nm; ++i) {
        std::complex<double> rhs_t = tk[i];
        const float* CTv_row = CTv + static_cast<std::size_t>(i) * Nm_sz;
        for (int j = 0; j < Nm; ++j) {
            const double c_im = static_cast<double>(CTv_row[j]);
            rhs_t -= std::complex<double>(-c_im * vk[j].imag(), c_im * vk[j].real());
        }
        tk[i] = rhs_t;
    }
    lu_solve(Nm, LT_lu + mat_off, LT_piv + piv_off, tk, z_tmp);
}

} // namespace

LinearOperator::LinearOperator(const Grid& grid, const SpectralTransform& spec, const Config& cfg)
    : grid_(grid), spec_(spec), cfg_(cfg), blk_dim_(grid.nlev + 1) {
    const auto validate_nonneg_finite = [](double val, const char* name) {
        if (!std::isfinite(val) || val < 0.0) {
            throw std::invalid_argument(std::string(name) + " must be finite and >= 0");
        }
    };
    if (!std::isfinite(cfg_.hdiff_efold_sec)) {
        throw std::invalid_argument("hdiff_efold_sec must be finite");
    }
    if (cfg_.hdiff_momentum_mode != 0 && cfg_.hdiff_momentum_mode != 1) {
        throw std::invalid_argument("hdiff_momentum_mode must be 0 (SHIFTED) or 1 (LEGACY)");
    }
    validate_nonneg_finite(cfg_.pi_damping, "pi_damping");
    for (double v : cfg_.rayleigh_vor)
        validate_nonneg_finite(v, "rayleigh_vor");
    for (double v : cfg_.rayleigh_div)
        validate_nonneg_finite(v, "rayleigh_div");
    for (double v : cfg_.newtonian_T)
        validate_nonneg_finite(v, "newtonian_T");

    const int T = grid_.T;
    pi0_damping_ = (cfg_.pi_damping > 1e-12) ? cfg_.pi_damping : 1e-6;

    hdiff_rate_.assign(static_cast<std::size_t>(T + 1), 0.0);
    hdiff_rate_mom_.assign(static_cast<std::size_t>(T + 1), 0.0);
    if (cfg_.hdiff_efold_sec > 0.0 && cfg_.hdiff_order >= 1 && T >= 1) {
        const double ref_n2 = static_cast<double>(T) * static_cast<double>(T + 1);
        const double rate_T = 1.0 / cfg_.hdiff_efold_sec;
        for (int n = 1; n <= T; ++n) {
            const double ratio = (static_cast<double>(n) * static_cast<double>(n + 1)) / ref_n2;
            hdiff_rate_[n] = rate_T * std::pow(ratio, cfg_.hdiff_order);
        }
        if (cfg_.hdiff_momentum_mode == 1) {
            // Legacy v0.1 unshifted power law for vorticity and divergence
            hdiff_rate_mom_ = hdiff_rate_;
        } else if (T >= 2) {
            const double ratio_1 = 2.0 / ref_n2;
            const double pow_1 = std::pow(ratio_1, cfg_.hdiff_order);
            const double inv_denom = 1.0 / (1.0 - pow_1);
            for (int n = 2; n <= T; ++n) {
                const double ratio = (static_cast<double>(n) * static_cast<double>(n + 1)) / ref_n2;
                hdiff_rate_mom_[n] =
                    rate_T * (std::pow(ratio, cfg_.hdiff_order) - pow_1) * inv_denom;
            }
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

void LinearOperator::swap_state(LinearOperator& other) noexcept {
    std::swap(cfg_.precond_max_bytes, other.cfg_.precond_max_bytes);
    std::swap(bs_, other.bs_);
    C_gw_.swap(other.C_gw_);
    {
        std::scoped_lock lock(imex_lu_mutex_, imex_ws_mutex_);
        imex_lu_cache_.swap(other.imex_lu_cache_);
        imex_ws_pool_.swap(other.imex_ws_pool_);
    }
    btd_idx_.swap(other.btd_idx_);
    btd_lu_.swap(other.btd_lu_);
    btd_piv_.swap(other.btd_piv_);
    btd_sub_.swap(other.btd_sub_);
    btd_sup_.swap(other.btd_sup_);
    p2_chain_off_.swap(other.p2_chain_off_);
    p2_meta_.swap(other.p2_meta_);
    p2_lu_.swap(other.p2_lu_);
    p2_piv_.swap(other.p2_piv_);
    p2_sub_.swap(other.p2_sub_);
    p2_sup_.swap(other.p2_sup_);
    p2_seam_up_.swap(other.p2_seam_up_);
    std::swap(use_zonal_adv_precond_, other.use_zonal_adv_precond_);
    zonal_mat_offset_.swap(other.zonal_mat_offset_);
    zonal_piv_offset_.swap(other.zonal_piv_offset_);
    Lvor_lu_.swap(other.Lvor_lu_);
    Lvor_piv_.swap(other.Lvor_piv_);
    LT_lu_.swap(other.LT_lu_);
    LT_piv_.swap(other.LT_piv_);
    CTv_im_.swap(other.CTv_im_);
    std::swap(m_schur_, other.m_schur_);
    std::swap(n_schur_, other.n_schur_);
    schur_mat_offset_.swap(other.schur_mat_offset_);
    schur_piv_offset_.swap(other.schur_piv_offset_);
    schur_lu_.swap(other.schur_lu_);
    schur_piv_.swap(other.schur_piv_);
    schur_row_scale_.swap(other.schur_row_scale_);
    schur_col_scale_.swap(other.schur_col_scale_);
    std::swap(ws_, other.ws_);
    precond_ws_pool_.swap(other.precond_ws_pool_);
}

void LinearOperator::set_basic_state(const BasicState& bs) {
    const std::size_t K = static_cast<std::size_t>(grid_.nlev);
    if (bs.T0.size() != K) {
        throw std::invalid_argument(
            "LinearOperator::set_basic_state: BasicState::T0 size does not match grid.nlev");
    }
    if (bs.omega_bar.size() != K) {
        throw std::invalid_argument(
            "LinearOperator::set_basic_state: BasicState::omega_bar size does not match grid.nlev");
    }
    if (!bs.is_rest) {
        const std::size_t n2d =
            static_cast<std::size_t>(grid_.nlat) * static_cast<std::size_t>(grid_.nlon);
        const std::size_t n3d = K * n2d;
        const std::size_t n3d_half = (K + 1) * n2d;
        if (bs.u.size() != n3d || bs.v.size() != n3d || bs.abs_vor.size() != n3d ||
            bs.div.size() != n3d || bs.T.size() != n3d || bs.omega_over_p.size() != n3d ||
            bs.sigdot_half_tb.size() != n3d_half || bs.dpi_dx.size() != n2d ||
            bs.dpi_dy.size() != n2d) {
            throw std::invalid_argument(
                "LinearOperator::set_basic_state: non-resting BasicState has unallocated or "
                "mismatched 2D/3D grid buffers (call allocate_3d() or allocate() before binding)");
        }
    }

    if (bs_ != nullptr) {
        LinearOperator candidate(grid_, spec_, cfg_);
        candidate.set_basic_state(bs);
        swap_state(candidate);
        return;
    }

    bs_ = &bs;
    try {
        {
            std::lock_guard<std::mutex> lock(imex_lu_mutex_);
            imex_lu_cache_.reset();
        }
        build_gw_matrices();
        build_coriolis_preconditioner();
        if (!bs_->is_rest) {
            ensure_apply_workspace(omp_num_slots());
            pack_basic_state();
        }
    } catch (...) {
        bs_ = nullptr;
        {
            std::lock_guard<std::mutex> lock(imex_lu_mutex_);
            imex_lu_cache_.reset();
        }
        use_zonal_adv_precond_ = false;
        m_schur_ = 0;
        n_schur_ = 0;
        throw;
    }
}

void LinearOperator::set_precond_max_bytes(std::size_t max_bytes) {
    const std::size_t resolved = (max_bytes == 0) ? Config::kDefaultPrecondMaxBytes : max_bytes;
    if (resolved == cfg_.precond_max_bytes) {
        return;
    }
    if (bs_ && !bs_->is_rest) {
        Config candidate_cfg = cfg_;
        candidate_cfg.precond_max_bytes = resolved;
        LinearOperator candidate(grid_, spec_, candidate_cfg);
        candidate.set_basic_state(*bs_);
        swap_state(candidate);
        return;
    }
    cfg_.precond_max_bytes = resolved;
}

void LinearOperator::ensure_apply_workspace(int nthreads) const {
    if (nthreads < 1) nthreads = 1;
    const std::size_t K = static_cast<std::size_t>(grid_.nlev);
    if (!ws_.allocated) {
        const std::size_t n2d =
            static_cast<std::size_t>(grid_.nlat) * static_cast<std::size_t>(grid_.nlon);
        const std::size_t level_stride = ((n2d * sizeof(double)) % 4096 == 0) ? (n2d + 8) : n2d;
        const std::size_t n3d = K * level_stride;
        const std::size_t n3d_half = (K + 1) * level_stride;
        const std::size_t nm = static_cast<std::size_t>(grid_.nmodes);
        const std::size_t nt = static_cast<std::size_t>(nthreads);
        const std::size_t tile_k = K * static_cast<std::size_t>(kApplyTile);
        const std::size_t tile_kp1 = (K + 1) * static_cast<std::size_t>(kApplyTile);

        // Best-effort relative base offset (3 cache lines = 24 doubles apart, coprime to 64 sets)
        // to reduce same-level conflicts when large allocations share a common page offset (e.g.
        // mmap). Does not guarantee cache-set separation across independently heap-allocated
        // buffers; inter-level 4 KiB aliasing within each 3D array is broken by level_stride above.
        auto stagger = [](std::size_t idx) noexcept -> std::size_t {
            return ((idx * 3u) % 64u) * 8u;
        };

        ApplyWorkspace next;
        next.level_stride = level_stride;

        next.u_p.allocate(n3d, stagger(0));
        next.v_p.allocate(n3d, stagger(1));
        next.vor_p.allocate(n3d, stagger(2));
        next.div_p.allocate(n3d, stagger(3));
        next.T_p.allocate(n3d, stagger(4));
        next.dpi_p_dx.assign(n2d, 0.0);
        next.dpi_p_dy.assign(n2d, 0.0);
        next.Fu.allocate(n3d, stagger(5));
        next.Fv.allocate(n3d, stagger(6));
        next.T_flux_x.allocate(n3d, stagger(7));
        next.T_flux_y.allocate(n3d, stagger(8));

        next.bs_u.allocate(n3d, stagger(9));
        next.bs_v.allocate(n3d, stagger(10));
        next.bs_abs_vor.allocate(n3d, stagger(11));
        next.bs_div.allocate(n3d, stagger(12));
        next.bs_T.allocate(n3d, stagger(13));
        next.bs_omega_over_p.allocate(n3d, stagger(14));
        next.bs_sigdot_half_tb.allocate(n3d_half, stagger(15));

        next.dpi_dt_grid.assign(n2d, 0.0);
        next.ke_spec.assign(K * nm, 0.0);
        next.t_div_spec.assign(K * nm, 0.0);
        next.A_p.assign(nt * tile_k, 0.0);
        next.DA_p.assign(nt * tile_k, 0.0);
        next.sigdot_p_tb.assign(nt * tile_kp1, 0.0);
        next.omega_p.assign(nt * tile_k, 0.0);
        next.tile_nthreads = nthreads;
        next.allocated = true;
        ws_ = std::move(next);
        return;
    }
    if (ws_.tile_nthreads < nthreads) {
        const std::size_t nt = static_cast<std::size_t>(nthreads);
        const std::size_t tile_k = K * static_cast<std::size_t>(kApplyTile);
        const std::size_t tile_kp1 = (K + 1) * static_cast<std::size_t>(kApplyTile);
        std::vector<double> next_A_p(nt * tile_k, 0.0);
        std::vector<double> next_DA_p(nt * tile_k, 0.0);
        std::vector<double> next_sigdot_p_tb(nt * tile_kp1, 0.0);
        std::vector<double> next_omega_p(nt * tile_k, 0.0);
        ws_.A_p.swap(next_A_p);
        ws_.DA_p.swap(next_DA_p);
        ws_.sigdot_p_tb.swap(next_sigdot_p_tb);
        ws_.omega_p.swap(next_omega_p);
        ws_.tile_nthreads = nthreads;
    }
}

LinearOperator::ImexWorkspace LinearOperator::acquire_imex_workspace(int nthreads) const {
    if (nthreads < 1) nthreads = 1;
    ImexWorkspace ws;
    {
        std::lock_guard<std::mutex> lock(imex_ws_mutex_);
        if (!imex_ws_pool_.empty()) {
            ws = std::move(imex_ws_pool_.back());
            imex_ws_pool_.pop_back();
        }
    }
    if (ws.nthreads < nthreads) {
        const std::size_t nt = static_cast<std::size_t>(nthreads);
        const std::size_t K_sz = static_cast<std::size_t>(grid_.nlev);
        const std::size_t tile = static_cast<std::size_t>(kImexBatchTile);
        const std::size_t k_tile = K_sz * tile;
        // Pad per-thread inv_a_t slice to a 64-byte cache line (8 doubles) to avoid false sharing
        const std::size_t inv_stride = ((K_sz + 7u) / 8u) * 8u;

        ImexWorkspace next;
        next.buf_d.assign(nt * k_tile, 0.0);
        next.buf_t.assign(nt * k_tile, 0.0);
        next.buf_aux.assign(nt * k_tile, 0.0);
        next.buf_pi.assign(nt * tile, 0.0);
        next.inv_a_t.assign(nt * inv_stride, 0.0);
        next.mode_idx.assign(nt * tile, 0);
        next.inv_a_t_stride = inv_stride;
        next.nthreads = nthreads;
        ws = std::move(next);
    }
    return ws;
}

void LinearOperator::release_imex_workspace(ImexWorkspace&& ws) const noexcept {
    try {
        std::lock_guard<std::mutex> lock(imex_ws_mutex_);
        imex_ws_pool_.push_back(std::move(ws));
    } catch (...) {
        // Drop workspace on allocation/lock failure to keep lease destructor noexcept
    }
}

void LinearOperator::pack_basic_state() {
    const std::size_t K = static_cast<std::size_t>(grid_.nlev);
    const std::size_t n2d =
        static_cast<std::size_t>(grid_.nlat) * static_cast<std::size_t>(grid_.nlon);
    const std::size_t stride = ws_.level_stride;
    const std::size_t slice_bytes = n2d * sizeof(double);

    auto pack_3d = [n2d, stride, slice_bytes](const std::vector<double>& src, PaddedBuffer& dst,
                                              std::size_t nlevels) {
        const double* s = src.data();
        double* d = dst.data();
        for (std::size_t k = 0; k < nlevels; ++k) {
            std::memcpy(d + k * stride, s + k * n2d, slice_bytes);
        }
    };

    pack_3d(bs_->u, ws_.bs_u, K);
    pack_3d(bs_->v, ws_.bs_v, K);
    pack_3d(bs_->abs_vor, ws_.bs_abs_vor, K);
    pack_3d(bs_->div, ws_.bs_div, K);
    pack_3d(bs_->T, ws_.bs_T, K);
    pack_3d(bs_->omega_over_p, ws_.bs_omega_over_p, K);
    pack_3d(bs_->sigdot_half_tb, ws_.bs_sigdot_half_tb, K + 1);
    if (!bs_->sigdot_over_sigma) {
        for (std::size_t p = 1; p < K; ++p) {
            double* face = ws_.bs_sigdot_half_tb.data() + p * stride;
            for (std::size_t i = 0; i < n2d; ++i)
                face[i] /= grid_.sigma_half_tb[p];
        }
    }
}

void LinearOperator::build_gw_matrices() {
    if (!bs_) {
        throw std::runtime_error("LinearOperator::build_gw_matrices: basic state not set");
    }

    const int K = grid_.nlev;
    const std::size_t K_sz = static_cast<std::size_t>(K);

    // Build linearized static-stability + adiabatic conversion matrix C_gw [K x K]
    // in user level order: (dT/dt)_gw[k] = sum_l C_gw[k, l] * D[l]
    C_gw_.assign(K_sz * K_sz, 0.0);

    // Adiabatic conversion: +kappa * T0[k] * (omega/p)_div[k]
    // where (omega/p)_div[k] = -sum_l omega_W[k, l] * D[l]
    for (int k = 0; k < K; ++k) {
        const double coef = -grid_.kappa * bs_->T0[k];
        const std::size_t k_row = static_cast<std::size_t>(k) * K_sz;
        for (int l = 0; l < K; ++l) {
            const std::size_t kl = k_row + static_cast<std::size_t>(l);
            C_gw_[kl] = coef * grid_.omega_W[kl];
        }
    }

    // Vertical advection of T0(sigma) in canonical top-to-bottom order p = 0..K-1:
    //   (-sigdot * dT0/dsigma)_p =
    //     -1/(2*dsigma_tb[p]) * [ sigdot_{p+1/2}*(T0_{p+1}-T0_p) + sigdot_{p-1/2}*(T0_p-T0_{p-1}) ]
    // with sigdot_{p+1/2} = sum_q dsigma_tb[q] * (sigma_half_tb[p+1] - (q <= p ? 1 : 0)) * D_q
    for (int p = 0; p < K; ++p) {
        const int k = grid_.top_to_bot[p];
        const double dT_down = (p + 1 < K) ? (bs_->T0[grid_.top_to_bot[p + 1]] - bs_->T0[k]) : 0.0;
        const double dT_up = (p > 0) ? (bs_->T0[k] - bs_->T0[grid_.top_to_bot[p - 1]]) : 0.0;

        for (int q = 0; q < K; ++q) {
            const int l = grid_.top_to_bot[q];
            const double dsq = grid_.dsigma_tb[q];
            // Form ds[q] * (h[i] - I[q<i]) / ds[p] without a tiny
            // intermediate product or an overflowing ds[q]/ds[p].
            const auto face = [&](int i) {
                const double h = grid_.sigma_half_tb[i];
                const double ds = grid_.dsigma_tb[p];
                return q < i ? (dsq / ds) * (h - 1.0) : (h / ds) * dsq;
            };
            const double contrib = 0.5 * (face(p + 1) * dT_down + face(p) * dT_up);
            C_gw_[static_cast<std::size_t>(k) * K_sz + static_cast<std::size_t>(l)] -= contrib;
        }
    }
}

std::shared_ptr<const LinearOperator::ImexLuCache>
LinearOperator::ensure_imex_lu(double alpha) const {
    std::lock_guard<std::mutex> lock(imex_lu_mutex_);
    if (imex_lu_cache_ &&
        std::abs(alpha - imex_lu_cache_->alpha) <= 1e-15 * std::max(1.0, std::abs(alpha))) {
        return imex_lu_cache_;
    }
    const int T = grid_.T;
    const int K = grid_.nlev;
    const std::size_t K_sz = static_cast<std::size_t>(K);
    const int dim = 2 * K + 1;
    const std::size_t dim_sz = static_cast<std::size_t>(dim);
    const std::size_t n_blocks = (T >= 1) ? static_cast<std::size_t>(T) : 0u;

    auto next = std::make_shared<ImexLuCache>();
    next->alpha = alpha;
    next->lu.assign(n_blocks * K_sz * K_sz, 0.0);
    next->piv.assign(n_blocks * K_sz, 0);
    next->fallback_idx.assign(n_blocks, -1);
    std::vector<double> inv_a_T(K_sz, 0.0);

    const double a_pi = 1.0 + alpha * cfg_.pi_damping;
    const bool pi_near_pole = !(std::abs(a_pi) >= kImexSchurPivotTol);
    const double inv_a_pi = pi_near_pole ? 0.0 : (1.0 / a_pi);
    const double* __restrict__ G = grid_.hydro_G.data();
    const double* __restrict__ C = C_gw_.data();
    const double* __restrict__ dsigma = grid_.dsigma.data();
    const double* __restrict__ T0 = bs_->T0.data();

    for (int n = 1; n <= T; ++n) {
        const double lam = grid_.lap[n]; // -n*(n+1)/a^2 < 0
        const double hd_mom = hdiff_rate_mom_[n];
        const double hd_T = hdiff_rate_[n];
        const double alpha2_lam = alpha * alpha * lam;

        bool use_fallback = pi_near_pole;
        for (int m = 0; m < K; ++m) {
            const double a_T = 1.0 + alpha * (cfg_.newtonian_T[m] + hd_T);
            if (!(std::abs(a_T) >= kImexSchurPivotTol)) {
                use_fallback = true;
            } else {
                inv_a_T[m] = 1.0 / a_T;
            }
        }

        if (use_fallback) {
            const int fb_idx = static_cast<int>(next->full_piv.size() / dim_sz);
            next->fallback_idx[static_cast<std::size_t>(n - 1)] = fb_idx;
            const std::size_t mat_off = next->full_lu.size();
            const std::size_t piv_off = next->full_piv.size();
            next->full_lu.resize(mat_off + dim_sz * dim_sz, 0.0);
            next->full_piv.resize(piv_off + dim_sz, 0);

            double* LU = next->full_lu.data() + mat_off;
            int* piv = next->full_piv.data() + piv_off;
            const double alpha_lam = alpha * lam;

            // Assemble full coupled (2K+1) x (2K+1) block (I - alpha * M_n)
            for (int k = 0; k < K; ++k) {
                const std::size_t ku = static_cast<std::size_t>(k);
                double* d_row = LU + ku * dim_sz;
                d_row[ku] = 1.0 + alpha * (cfg_.rayleigh_div[k] + hd_mom);
                for (int l = 0; l < K; ++l) {
                    const std::size_t lu = static_cast<std::size_t>(l);
                    d_row[K_sz + lu] = alpha_lam * G[ku * K_sz + lu];
                }
                d_row[2 * K_sz] = alpha_lam * grid_.r_gas * T0[k];

                double* t_row = LU + (K_sz + ku) * dim_sz;
                for (int l = 0; l < K; ++l) {
                    const std::size_t lu = static_cast<std::size_t>(l);
                    t_row[lu] = -alpha * C[ku * K_sz + lu];
                }
                t_row[K_sz + ku] = 1.0 + alpha * (cfg_.newtonian_T[k] + hd_T);
            }
            double* pi_row = LU + (2 * K_sz) * dim_sz;
            for (int l = 0; l < K; ++l) {
                pi_row[static_cast<std::size_t>(l)] = alpha * dsigma[l];
            }
            pi_row[2 * K_sz] = a_pi;

            lu_factor(dim, LU, piv);
            continue;
        }

        double* S = next->lu.data() + static_cast<std::size_t>(n - 1) * K_sz * K_sz;
        int* piv = next->piv.data() + static_cast<std::size_t>(n - 1) * K_sz;

        // S_n = diag(1 - alpha * d_D)
        //     + (alpha^2 * lam) * (G * diag(inv_a_T) * C_gw - (r_gas * T0) * inv_a_pi * dsigma^T)
        for (int k = 0; k < K; ++k) {
            const std::size_t ku = static_cast<std::size_t>(k);
            double* __restrict__ S_row = S + ku * K_sz;
            const double* __restrict__ G_row = G + ku * K_sz;
            const double pi_coeff = grid_.r_gas * T0[k] * inv_a_pi;

            for (int l = 0; l < K; ++l) {
                S_row[l] = -pi_coeff * dsigma[l];
            }
            for (int m = 0; m < K; ++m) {
                const double gm = G_row[m] * inv_a_T[m];
                const double* __restrict__ C_row = C + static_cast<std::size_t>(m) * K_sz;
                for (int l = 0; l < K; ++l) {
                    S_row[l] += gm * C_row[l];
                }
            }
            for (int l = 0; l < K; ++l) {
                S_row[l] *= alpha2_lam;
            }
            S_row[k] += 1.0 + alpha * (cfg_.rayleigh_div[k] + hd_mom);
        }

        lu_factor(K, S, piv);
    }

    imex_lu_cache_ = next;
    return next;
}

void LinearOperator::apply(const State& x, State& y) const {
    apply(x.data.data(), y.data.data());
}

void LinearOperator::apply_steady(const double* x, double* y) const {
    const std::size_t pi0_off =
        static_cast<std::size_t>(3 * grid_.nlev) * static_cast<std::size_t>(grid_.nmodes);
    const double x_pi0 = x[pi0_off];
    apply(x, y);
    if (cfg_.pi_damping <= 1e-12) {
        y[pi0_off] -= pi0_damping_ * x_pi0;
    }
}

void LinearOperator::apply_steady(const State& x, State& y) const {
    apply_steady(x.data.data(), y.data.data());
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
    const std::size_t K_sz = static_cast<std::size_t>(K);
    const int nlat = grid_.nlat;
    const int nlon = grid_.nlon;
    const std::size_t ngrid2d = static_cast<std::size_t>(nlat) * static_cast<std::size_t>(nlon);
    const int nmodes = grid_.nmodes;
    const std::size_t nmodes_sz = static_cast<std::size_t>(nmodes);
    const int T = grid_.T;

    const double* OPENLBM_RESTRICT x_vor = x;
    const double* OPENLBM_RESTRICT x_div = x + K_sz * nmodes_sz;
    const double* OPENLBM_RESTRICT x_T = x + 2 * K_sz * nmodes_sz;
    const double* OPENLBM_RESTRICT x_pi = x + 3 * K_sz * nmodes_sz;

    double* OPENLBM_RESTRICT y_vor = y;
    double* OPENLBM_RESTRICT y_div = y + K_sz * nmodes_sz;
    double* OPENLBM_RESTRICT y_T = y + 2 * K_sz * nmodes_sz;
    double* OPENLBM_RESTRICT y_pi = y + 3 * K_sz * nmodes_sz;

    // -------------------------------------------------------------------------
    // Fast path: horizontally uniform resting basic state (pure spectral, 0 transforms!)
    // -------------------------------------------------------------------------
    if (bs_->is_rest) {
        // n = 0 (m = 0) global-mean modes (gauge-damped for vor, div; physical damping for T, pi)
        for (int k = 0; k < K; ++k) {
            const std::size_t off0 = static_cast<std::size_t>(k) * nmodes;
            y_vor[off0] = safe_neg_diag(cfg_.rayleigh_vor[k]) * x_vor[off0];
            y_div[off0] = safe_neg_diag(cfg_.rayleigh_div[k]) * x_div[off0];
            y_T[off0] = -cfg_.newtonian_T[k] * x_T[off0];
        }
        y_pi[0] = -cfg_.pi_damping * x_pi[0];

        // Each order m occupies a contiguous range of real coefficients.
        // Sweep adjacent coefficients together, excluding the mean mode.
        [[maybe_unused]] const int nthreads = omp_num_slots();
#pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) if (nthreads > 1)
        for (int m = 0; m <= T; ++m) {
            const int first_n = std::max(m, 1);
            const int components = (m == 0) ? 1 : 2;
            const int count = (T - first_n + 1) * components;
            constexpr int width = 64;
            for (int start = 0; start < count; start += width) {
                const int B = std::min(width, count - start);
                const int first = grid_.real_idx(m, first_n) + start;
                double column_div[width] = {};
                double phi_below[width] = {};
                double lap[width], hd_mom[width], hd_T[width], beta[width], minus[width],
                    plus[width];
                for (int b = 0; b < B; ++b) {
                    const int n = first_n + (start + b) / components;
                    const int cidx = grid_.complex_idx(m, n);
                    lap[b] = grid_.lap[n];
                    hd_mom[b] = hdiff_rate_mom_[n];
                    hd_T[b] = hdiff_rate_[n];
                    beta[b] = (b % 2 == 0) ? -cor_beta_[cidx] : cor_beta_[cidx];
                    minus[b] = cor_minus_[cidx];
                    plus[b] = cor_plus_[cidx];
                }

                // Hydrostatic integration from the surface. Each lower layer
                // contributes the same full log-pressure interval to all rows above.
                for (int p = K - 1; p >= 0; --p) {
                    const int k = grid_.top_to_bot[p];
                    const std::size_t off = static_cast<std::size_t>(k) * nmodes + first;
                    const double diag = grid_.r_gas * grid_.alpha_tb[p];
                    const double full = grid_.r_gas * grid_.full_log_interval(p);
                    const double rt = grid_.r_gas * bs_->T0[k];
                    for (int b = 0; b < B; ++b) {
                        const std::size_t i = off + b;
                        const double vor = x_vor[i];
                        const double div = x_div[i];
                        double cv = -(cfg_.rayleigh_vor[k] + hd_mom[b]) * vor;
                        double cd = -(cfg_.rayleigh_div[k] + hd_mom[b]) * div;
                        if (m != 0) {
                            // Even tile width keeps each real/imaginary pair together.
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
                        const double phi = phi_below[b] + diag * x_T[i];
                        phi_below[b] += full * x_T[i];
                        column_div[b] += grid_.dsigma_tb[p] * div;
                        y_vor[i] = cv;
                        y_div[i] = cd - lap[b] * (phi + rt * x_pi[first + b]);
                    }
                }
                for (int b = 0; b < B; ++b) {
                    y_pi[first + b] = -cfg_.pi_damping * x_pi[first + b] - column_div[b];
                }

                // Apply C_gw in O(K). Use the same running mean for W
                // and both normalized interface velocities.
                double above[width] = {};
                double previous_flux[width] = {};
                for (int p = 0; p < K; ++p) {
                    const int k = grid_.top_to_bot[p];
                    const std::size_t off = static_cast<std::size_t>(k) * nmodes + first;
                    const auto& layer = grid_.mass_flux_tb[p];
                    const double dT =
                        p + 1 < K ? bs_->T0[grid_.top_to_bot[p + 1]] - bs_->T0[k] : 0.0;
                    const double kT = grid_.kappa * bs_->T0[k];
                    for (int b = 0; b < B; ++b) {
                        const double div = x_div[off + b];
                        const double wd = layer.omega_weight * above[b] + grid_.alpha_tb[p] * div;
                        above[b] = layer.advance(above[b], div);
                        const double flux = dT * (column_div[b] - above[b]);
                        y_T[off + b] =
                            -(cfg_.newtonian_T[k] + hd_T[b]) * x_T[off + b] - kT * wd -
                            0.5 * (layer.lower_scale * flux + layer.upper_scale * previous_flux[b]);
                        previous_flux[b] = flux;
                    }
                }
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // General 3D (or zonal-mean) basic state path (zero-alloc, single OMP region, tiled SIMD)
    // -------------------------------------------------------------------------
    const int nthreads = SpectralTransform::active_team_size(0);
    SpectralTransform::TeamScratchLease scratch_lease(spec_, nthreads);
    ensure_apply_workspace(nthreads);
    double* OPENLBM_RESTRICT u_p = ws_.u_p.data();
    double* OPENLBM_RESTRICT v_p = ws_.v_p.data();
    double* OPENLBM_RESTRICT vor_p = ws_.vor_p.data();
    double* OPENLBM_RESTRICT div_p = ws_.div_p.data();
    double* OPENLBM_RESTRICT T_p = ws_.T_p.data();
    double* OPENLBM_RESTRICT dpi_p_dx = ws_.dpi_p_dx.data();
    double* OPENLBM_RESTRICT dpi_p_dy = ws_.dpi_p_dy.data();
    double* OPENLBM_RESTRICT Fu = ws_.Fu.data();
    double* OPENLBM_RESTRICT Fv = ws_.Fv.data();
    double* OPENLBM_RESTRICT T_flux_x = ws_.T_flux_x.data();
    double* OPENLBM_RESTRICT T_flux_y = ws_.T_flux_y.data();
    double* OPENLBM_RESTRICT dpi_dt_grid = ws_.dpi_dt_grid.data();
    double* OPENLBM_RESTRICT ke_spec = ws_.ke_spec.data();
    double* OPENLBM_RESTRICT t_div_spec = ws_.t_div_spec.data();

    const std::size_t level_stride = ws_.level_stride;

    const double* OPENLBM_RESTRICT bs_u = ws_.bs_u.data();
    const double* OPENLBM_RESTRICT bs_v = ws_.bs_v.data();
    const double* OPENLBM_RESTRICT bs_abs_vor = ws_.bs_abs_vor.data();
    const double* OPENLBM_RESTRICT bs_div = ws_.bs_div.data();
    const double* OPENLBM_RESTRICT bs_T = ws_.bs_T.data();
    const double* OPENLBM_RESTRICT bs_dpx = bs_->dpi_dx.data();
    const double* OPENLBM_RESTRICT bs_dpy = bs_->dpi_dy.data();
    const double* OPENLBM_RESTRICT bs_sd = ws_.bs_sigdot_half_tb.data();
    const double* OPENLBM_RESTRICT bs_op = ws_.bs_omega_over_p.data();

    constexpr std::size_t TILE = static_cast<std::size_t>(kApplyTile);
    const std::size_t ntiles = (ngrid2d + TILE - 1) / TILE;
    const std::size_t tile_k = K_sz * TILE;
    const std::size_t tile_kp1 = (K_sz + 1) * TILE;

#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
    {
        SpectralTransform::ScopedWorkerScratch worker_scratch(scratch_lease);
        const int tid_int = (nthreads > 1) ? omp_tid() : 0;
        const int nthr = (nthreads > 1) ? omp_num_threads() : 1;
        const int k_base = K / nthr;
        const int k_rem = K % nthr;
        const int k_begin = tid_int * k_base + std::min(tid_int, k_rem);
        const int k_count = k_base + (tid_int < k_rem ? 1 : 0);

        // Phase 1: Inverse spherical harmonic transforms (spectral -> grid)
        if (k_count > 0) {
            const std::size_t goff = static_cast<std::size_t>(k_begin) * level_stride;
            const std::size_t soff = static_cast<std::size_t>(k_begin) * nmodes_sz;
            spec_.vordiv_to_uv_batch(x_vor + soff, x_div + soff, u_p + goff, v_p + goff, k_count,
                                     level_stride);
            spec_.s2g_batch(x_vor + soff, vor_p + goff, k_count, level_stride);
            spec_.s2g_batch(x_div + soff, div_p + goff, k_count, level_stride);
            spec_.s2g_batch(x_T + soff, T_p + goff, k_count, level_stride);
        }
#pragma omp single
        { spec_.grad_2d(x_pi, dpi_p_dx, dpi_p_dy); } // implicit barrier before Phase 2

        // Phase 2: Tiled unit-stride NEON-friendly column physics kernel
        const std::size_t tid = static_cast<std::size_t>(tid_int);
        double* OPENLBM_RESTRICT A_p_buf = ws_.A_p.data() + tid * tile_k;
        double* OPENLBM_RESTRICT DA_p_buf = ws_.DA_p.data() + tid * tile_k;
        double* OPENLBM_RESTRICT sigdot_p_tb_buf = ws_.sigdot_p_tb.data() + tid * tile_kp1;
        double* OPENLBM_RESTRICT omega_p_buf = ws_.omega_p.data() + tid * tile_k;
        double S_p[TILE];

        const std::ptrdiff_t ntiles_omp = static_cast<std::ptrdiff_t>(ntiles);
#pragma omp for schedule(static)
        for (std::ptrdiff_t tile_idx = 0; tile_idx < ntiles_omp; ++tile_idx) {
            const std::size_t i0 = static_cast<std::size_t>(tile_idx) * TILE;
            const int len = static_cast<int>(std::min(TILE, ngrid2d - i0));

            for (int t = 0; t < len; ++t)
                S_p[t] = 0.0;

            const double* OPENLBM_RESTRICT dpx_b = bs_dpx + i0;
            const double* OPENLBM_RESTRICT dpy_b = bs_dpy + i0;
            const double* OPENLBM_RESTRICT dpx_p = dpi_p_dx + i0;
            const double* OPENLBM_RESTRICT dpy_p = dpi_p_dy + i0;

            for (int k = 0; k < K; ++k) {
                const std::size_t base = static_cast<std::size_t>(k) * level_stride + i0;
                const double* OPENLBM_RESTRICT ub = bs_u + base;
                const double* OPENLBM_RESTRICT vb = bs_v + base;
                const double* OPENLBM_RESTRICT up = u_p + base;
                const double* OPENLBM_RESTRICT vp = v_p + base;
                const double* OPENLBM_RESTRICT dp = div_p + base;
                double* OPENLBM_RESTRICT ak = A_p_buf + static_cast<std::size_t>(k) * TILE;
                double* OPENLBM_RESTRICT dak = DA_p_buf + static_cast<std::size_t>(k) * TILE;
                const double ds = grid_.dsigma[k];
                for (int t = 0; t < len; ++t) {
                    const double a =
                        ub[t] * dpx_p[t] + vb[t] * dpy_p[t] + up[t] * dpx_b[t] + vp[t] * dpy_b[t];
                    const double da = dp[t] + a;
                    ak[t] = a;
                    dak[t] = da;
                    S_p[t] += ds * da;
                }
            }

            double* OPENLBM_RESTRICT dpi_out = dpi_dt_grid + i0;
            for (int t = 0; t < len; ++t)
                dpi_out[t] = -S_p[t];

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
                const int k = grid_.top_to_bot[p];
                const auto& layer = grid_.mass_flux_tb[p];
                const std::size_t off = static_cast<std::size_t>(k) * TILE;
                const double* OPENLBM_RESTRICT dak = DA_p_buf + off;
                const double* OPENLBM_RESTRICT ak = A_p_buf + off;
                double* OPENLBM_RESTRICT ok = omega_p_buf + off;
                double* OPENLBM_RESTRICT sdn =
                    sigdot_p_tb_buf + static_cast<std::size_t>(p + 1) * TILE;
                for (int t = 0; t < len; ++t) {
                    ok[t] = ak[t] - (layer.omega_weight * above[t] + grid_.alpha_tb[p] * dak[t]);
                    above[t] = layer.advance(above[t], dak[t]);
                    if (p + 1 < K) sdn[t] = S_p[t] - above[t];
                }
            }

            // Vertical advection + momentum/thermodynamic grid tendencies
            for (int p = 0; p < K; ++p) {
                const int k = grid_.top_to_bot[p];
                const std::size_t base = static_cast<std::size_t>(k) * level_stride + i0;
                // Normalized interface velocities must be multiplied by
                // h[i]/ds[p] for each face, never by h[i] in isolation.
                const auto& layer = grid_.mass_flux_tb[p];
                const double r_gas = grid_.r_gas;
                const double kappa = grid_.kappa;
                const double T0_k = bs_->T0[k];

                const double* OPENLBM_RESTRICT ub = bs_u + base;
                const double* OPENLBM_RESTRICT vb = bs_v + base;
                const double* OPENLBM_RESTRICT etab = bs_abs_vor + base;
                const double* OPENLBM_RESTRICT db = bs_div + base;
                const double* OPENLBM_RESTRICT Tb = bs_T + base;
                const double* OPENLBM_RESTRICT opb = bs_op + base;

                const double* OPENLBM_RESTRICT up = u_p + base;
                const double* OPENLBM_RESTRICT vp = v_p + base;
                double* OPENLBM_RESTRICT vor_ke = vor_p + base;
                double* OPENLBM_RESTRICT div_tsr = div_p + base;
                const double* OPENLBM_RESTRICT Tp = T_p + base;
                const double* OPENLBM_RESTRICT ok =
                    omega_p_buf + static_cast<std::size_t>(k) * TILE;

                double vadv_u[TILE], vadv_v[TILE], vadv_T[TILE];
                for (int t = 0; t < len; ++t) {
                    vadv_u[t] = 0.0;
                    vadv_v[t] = 0.0;
                    vadv_T[t] = 0.0;
                }

                if (p + 1 < K) {
                    const int k_dn = grid_.top_to_bot[p + 1];
                    const std::size_t bdn = static_cast<std::size_t>(k_dn) * level_stride + i0;
                    const double* OPENLBM_RESTRICT ubd = bs_u + bdn;
                    const double* OPENLBM_RESTRICT vbd = bs_v + bdn;
                    const double* OPENLBM_RESTRICT Tbd = bs_T + bdn;
                    const double* OPENLBM_RESTRICT upd = u_p + bdn;
                    const double* OPENLBM_RESTRICT vpd = v_p + bdn;
                    const double* OPENLBM_RESTRICT Tpd = T_p + bdn;
                    const double* OPENLBM_RESTRICT sdb =
                        bs_sd + static_cast<std::size_t>(p + 1) * level_stride + i0;
                    const double* OPENLBM_RESTRICT sdp =
                        sigdot_p_tb_buf + static_cast<std::size_t>(p + 1) * TILE;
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
                    const int k_up = grid_.top_to_bot[p - 1];
                    const std::size_t bup = static_cast<std::size_t>(k_up) * level_stride + i0;
                    const double* OPENLBM_RESTRICT ubu = bs_u + bup;
                    const double* OPENLBM_RESTRICT vbu = bs_v + bup;
                    const double* OPENLBM_RESTRICT Tbu = bs_T + bup;
                    const double* OPENLBM_RESTRICT upu = u_p + bup;
                    const double* OPENLBM_RESTRICT vpu = v_p + bup;
                    const double* OPENLBM_RESTRICT Tpu = T_p + bup;
                    const double* OPENLBM_RESTRICT sdb =
                        bs_sd + static_cast<std::size_t>(p) * level_stride + i0;
                    const double* OPENLBM_RESTRICT sdp =
                        sigdot_p_tb_buf + static_cast<std::size_t>(p) * TILE;
                    const double scale = layer.upper_scale;
                    for (int t = 0; t < len; ++t) {
                        const double dp = scale * sdp[t];
                        const double dbasic = scale * sdb[t];
                        vadv_u[t] += dp * (ub[t] - ubu[t]) + dbasic * (up[t] - upu[t]);
                        vadv_v[t] += dp * (vb[t] - vbu[t]) + dbasic * (vp[t] - vpu[t]);
                        vadv_T[t] += dp * (Tb[t] - Tbu[t]) + dbasic * (Tp[t] - Tpu[t]);
                    }
                }

                double* OPENLBM_RESTRICT Fu_k = Fu + base;
                double* OPENLBM_RESTRICT Fv_k = Fv + base;
                double* OPENLBM_RESTRICT Tfx_k = T_flux_x + base;
                double* OPENLBM_RESTRICT Tfy_k = T_flux_y + base;

                for (int t = 0; t < len; ++t) {
                    const double zp_t = vor_ke[t];
                    const double dp_t = div_tsr[t];
                    const double tab = Tb[t] - T0_k;
                    Fu_k[t] = etab[t] * vp[t] + zp_t * vb[t] - 0.5 * vadv_u[t] -
                              r_gas * (Tp[t] * dpx_b[t] + tab * dpx_p[t]);
                    Fv_k[t] = -etab[t] * up[t] - zp_t * ub[t] - 0.5 * vadv_v[t] -
                              r_gas * (Tp[t] * dpy_b[t] + tab * dpy_p[t]);
                    vor_ke[t] = ub[t] * up[t] + vb[t] * vp[t];
                    Tfx_k[t] = ub[t] * Tp[t] + up[t] * tab;
                    Tfy_k[t] = vb[t] * Tp[t] + vp[t] * tab;
                    div_tsr[t] = Tp[t] * db[t] + tab * dp_t - 0.5 * vadv_T[t] +
                                 kappa * (Tb[t] * ok[t] + Tp[t] * opb[t]);
                }
            }
        } // implicit barrier before Phase 3

        // Phase 3: Forward spherical harmonic transforms (grid -> spectral)
        if (k_count > 0) {
            const std::size_t goff = static_cast<std::size_t>(k_begin) * level_stride;
            const std::size_t soff = static_cast<std::size_t>(k_begin) * nmodes_sz;
            spec_.curl_div_batch(Fu + goff, Fv + goff, y_vor + soff, y_div + soff, k_count,
                                 level_stride);
            spec_.g2s_batch(vor_p + goff, ke_spec + soff, k_count, level_stride);
            spec_.curl_div_batch(T_flux_x + goff, T_flux_y + goff, nullptr, t_div_spec + soff,
                                 k_count, level_stride);
            spec_.g2s_batch(div_p + goff, y_T + soff, k_count, level_stride);
            const std::size_t total_modes = static_cast<std::size_t>(k_count) * nmodes_sz;
            double* OPENLBM_RESTRICT yTk = y_T + soff;
            const double* OPENLBM_RESTRICT tdk = t_div_spec + soff;
            for (std::size_t i = 0; i < total_modes; ++i) {
                yTk[i] -= tdk[i];
            }
        }
#pragma omp single
        { spec_.g2s_2d(dpi_dt_grid, y_pi); } // implicit barrier before Phase 4

// Phase 4: Spectral geopotential, KE Laplacian, and linear damping
#pragma omp for schedule(dynamic, 1)
        for (int m = 0; m <= T; ++m) {
            const int ncomp = (m == 0) ? 1 : 2;
            for (int n = m; n <= T; ++n) {
                const int ridx0 = grid_.real_idx(m, n);
                const double lam = grid_.lap[n];
                const double hd_mom = hdiff_rate_mom_[n];
                const double hd_T = hdiff_rate_[n];

                for (int c = 0; c < ncomp; ++c) {
                    const int idx = ridx0 + c;
                    const double pi_val = x_pi[idx];
                    if (cfg_.pi_damping > 0.0) {
                        y_pi[idx] -= cfg_.pi_damping * pi_val;
                    }

                    double phi_below = 0.0;
                    for (int p = K - 1; p >= 0; --p) {
                        const int k = grid_.top_to_bot[p];
                        const std::size_t off = static_cast<std::size_t>(k) * nmodes + idx;
                        y_vor[off] -= (cfg_.rayleigh_vor[k] + hd_mom) * x_vor[off];

                        const double phi = phi_below + grid_.r_gas * grid_.alpha_tb[p] * x_T[off];
                        phi_below += grid_.r_gas * grid_.full_log_interval(p) * x_T[off];
                        y_div[off] +=
                            -lam * (ke_spec[off] + phi + grid_.r_gas * bs_->T0[k] * pi_val) -
                            (cfg_.rayleigh_div[k] + hd_mom) * x_div[off];

                        y_T[off] -= (cfg_.newtonian_T[k] + hd_T) * x_T[off];
                    }
                }
            }
        }
    }

    // Non-singular gauge damping for unphysical n=0 modes of vor and div
    for (int k = 0; k < K; ++k) {
        const std::size_t off0 = static_cast<std::size_t>(k) * nmodes;
        y_vor[off0] = safe_neg_diag(cfg_.rayleigh_vor[k]) * x_vor[off0];
        y_div[off0] = safe_neg_diag(cfg_.rayleigh_div[k]) * x_div[off0];
    }
}

void LinearOperator::apply_linear_gw(const double* x, double* y) const {
    if (!bs_) {
        throw std::runtime_error("LinearOperator::apply_linear_gw: basic state not set");
    }
    const int K = grid_.nlev;
    const int nmodes = grid_.nmodes;
    const int T = grid_.T;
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

    // n == 0 mode is purely diagonal (zero gravity-wave coupling)
    for (int k = 0; k < K; ++k) {
        const std::size_t off0 = static_cast<std::size_t>(k) * nmodes_sz;
        y_vor[off0] = safe_neg_diag(cfg_.rayleigh_vor[k]) * x_vor[off0];
        y_div[off0] = safe_neg_diag(cfg_.rayleigh_div[k]) * x_div[off0];
        y_T[off0] = safe_neg_diag(cfg_.newtonian_T[k]) * x_T[off0];
    }
    y_pi[0] = -cfg_.pi_damping * x_pi[0];

    if (T < 1) {
        return;
    }

    const int nthreads = omp_num_slots();
    ImexWorkspaceLease ws_lease(*this, nthreads);
    ImexWorkspace& imex_ws = ws_lease.ws;

    const std::size_t tile = static_cast<std::size_t>(kImexBatchTile);
    const std::size_t k_tile = K_sz * tile;
    const double* __restrict__ C = C_gw_.data();
    const double* __restrict__ dsigma = grid_.dsigma.data();
    const double* __restrict__ T0 = bs_->T0.data();
    const int* __restrict__ m_real_offset = grid_.m_real_offset.data();
    const double d_pi = -cfg_.pi_damping;

#pragma omp parallel num_threads(nthreads)
    {
        const std::size_t tid = static_cast<std::size_t>(omp_tid());
        double* __restrict__ D_buf = imex_ws.buf_d.data() + tid * k_tile;
        double* __restrict__ T_buf = imex_ws.buf_t.data() + tid * k_tile;
        double* __restrict__ out_buf = imex_ws.buf_aux.data() + tid * k_tile;
        double* __restrict__ pi_buf = imex_ws.buf_pi.data() + tid * tile;
        int* __restrict__ idx_buf = imex_ws.mode_idx.data() + tid * tile;

#pragma omp for schedule(dynamic, 1)
        for (int n = T; n >= 1; --n) {
            const double neg_lam = -grid_.lap[n]; // +n*(n+1)/a^2 > 0
            const double hd_mom = hdiff_rate_mom_[n];
            const double hd_T = hdiff_rate_[n];
            const int total_comp = 2 * n + 1;

            for (int pos = 0; pos < total_comp; pos += kImexBatchTile) {
                const int B = std::min(kImexBatchTile, total_comp - pos);
                const std::size_t B_sz = static_cast<std::size_t>(B);

                // Gather mode indices for this tile and pi
                for (int b = 0; b < B; ++b) {
                    const int p = pos + b;
                    const int idx = (p == 0) ? n
                                             : (m_real_offset[(p + 1) >> 1] +
                                                2 * (n - ((p + 1) >> 1)) + ((p - 1) & 1));
                    idx_buf[b] = idx;
                    pi_buf[b] = x_pi[idx];
                }

                // Scale vorticity directly and gather D and T into [K][B] scratch
                for (int k = 0; k < K; ++k) {
                    const std::size_t k_off = static_cast<std::size_t>(k) * nmodes_sz;
                    const double d_vor = -(cfg_.rayleigh_vor[k] + hd_mom);
                    const double* xv_k = x_vor + k_off;
                    double* yv_k = y_vor + k_off;
                    const double* xd_k = x_div + k_off;
                    const double* xt_k = x_T + k_off;
                    double* __restrict__ D_k = D_buf + static_cast<std::size_t>(k) * B_sz;
                    double* __restrict__ T_k = T_buf + static_cast<std::size_t>(k) * B_sz;
                    for (int b = 0; b < B; ++b) {
                        const int idx = idx_buf[b];
                        yv_k[idx] = d_vor * xv_k[idx];
                        D_k[b] = xd_k[idx];
                        T_k[b] = xt_k[idx];
                    }
                }

                // y_div[k, b] = d_D[k]*D[k, b] + neg_lam*(sum_l G[k, l]*T[l, b] +
                // r_gas*T0[k]*pi[b])
                for (int k = 0; k < K; ++k) {
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const double d_D = -(cfg_.rayleigh_div[k] + hd_mom);
                    const double* __restrict__ D_k = D_buf + ku * B_sz;
                    double* __restrict__ out_k = out_buf + ku * B_sz;
                    for (int b = 0; b < B; ++b) {
                        out_k[b] = d_D * D_k[b];
                    }
                }
                add_hydrostatic_tile<kImexBatchTile>(grid_, B, neg_lam, T0, pi_buf, T_buf, out_buf);
                for (int k = 0; k < K; ++k) {
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const double* out_k = out_buf + ku * B_sz;
                    double* yd_k = y_div + ku * nmodes_sz;
                    for (int b = 0; b < B; ++b) {
                        yd_k[idx_buf[b]] = out_k[b];
                    }
                }

                // y_T[k, b] = d_T[k]*T[k, b] + sum_l C_gw[k, l]*D[l, b]
                for (int k = 0; k < K; ++k) {
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const double d_T = -(cfg_.newtonian_T[k] + hd_T);
                    const double* __restrict__ T_k = T_buf + ku * B_sz;
                    double* __restrict__ out_k = out_buf + ku * B_sz;
                    for (int b = 0; b < B; ++b) {
                        out_k[b] = d_T * T_k[b];
                    }
                    const double* __restrict__ C_row = C + ku * K_sz;
                    for (int l = 0; l < K; ++l) {
                        const double coef = C_row[l];
                        const double* __restrict__ D_l = D_buf + static_cast<std::size_t>(l) * B_sz;
                        for (int b = 0; b < B; ++b) {
                            out_k[b] += coef * D_l[b];
                        }
                    }
                    double* yt_k = y_T + ku * nmodes_sz;
                    for (int b = 0; b < B; ++b) {
                        yt_k[idx_buf[b]] = out_k[b];
                    }
                }

                // y_pi[b] = d_pi*pi[b] - sum_l dsigma[l]*D[l, b]
                for (int b = 0; b < B; ++b) {
                    pi_buf[b] *= d_pi;
                }
                for (int l = 0; l < K; ++l) {
                    const double neg_ds = -dsigma[l];
                    const double* __restrict__ D_l = D_buf + static_cast<std::size_t>(l) * B_sz;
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

void LinearOperator::build_coriolis_preconditioner() {
    if (!bs_) {
        throw std::runtime_error(
            "LinearOperator::build_coriolis_preconditioner: basic state not set");
    }

    const int K = grid_.nlev;
    const std::size_t K_sz = static_cast<std::size_t>(K);
    const int T = grid_.T;
    const int nc = grid_.ncomplex;
    const int B = blk_dim_; // K + 1
    const std::size_t B_sz = static_cast<std::size_t>(B);

    use_zonal_adv_precond_ = (!bs_->is_rest && T >= 1);
    n_schur_ = 0;
    m_schur_ = 0;

    const std::size_t precond_budget =
        (cfg_.precond_max_bytes == 0) ? Config::kDefaultPrecondMaxBytes : cfg_.precond_max_bytes;
    const std::size_t kMaxSizeT = std::numeric_limits<std::size_t>::max();
    auto checked_mul = [&](std::size_t a, std::size_t b, std::size_t& out) -> bool {
        if (a != 0 && b > kMaxSizeT / a) return false;
        out = a * b;
        return true;
    };
    auto checked_add = [&](std::size_t a, std::size_t b, std::size_t& out) -> bool {
        if (b > kMaxSizeT - a) return false;
        out = a + b;
        return true;
    };

    std::size_t zonal_bytes = 0;
    if (use_zonal_adv_precond_) {
        std::size_t zonal_mat_tot = 0;
        std::size_t zonal_piv_tot = 0;
        bool fits = true;
        for (int m = 1; m <= T; ++m) {
            const std::size_t Nm = static_cast<std::size_t>(T - m + 1);
            std::size_t nm2 = 0, mat_add = 0, piv_add = 0;
            if (!checked_mul(Nm, Nm, nm2) || !checked_mul(K_sz, nm2, mat_add) ||
                !checked_mul(K_sz, Nm, piv_add) ||
                !checked_add(zonal_mat_tot, mat_add, zonal_mat_tot) ||
                !checked_add(zonal_piv_tot, piv_add, zonal_piv_tot)) {
                fits = false;
                break;
            }
        }
        if (fits) {
            std::size_t mat_bytes = 0, piv_bytes = 0, off_bytes = 0;
            constexpr std::size_t kZonalMatElemBytes = 2 * sizeof(cfloat) + sizeof(float);
            constexpr std::size_t kZonalPivElemBytes = 2 * sizeof(int);
            const std::size_t zonal_off_elems = 2 * static_cast<std::size_t>(T + 2);
            if (!checked_mul(zonal_mat_tot, kZonalMatElemBytes, mat_bytes) ||
                !checked_mul(zonal_piv_tot, kZonalPivElemBytes, piv_bytes) ||
                !checked_mul(zonal_off_elems, sizeof(std::size_t), off_bytes) ||
                !checked_add(mat_bytes, piv_bytes, zonal_bytes) ||
                !checked_add(zonal_bytes, off_bytes, zonal_bytes) || zonal_bytes > precond_budget) {
                fits = false;
            }
        }
        if (!fits) {
            use_zonal_adv_precond_ = false;
            zonal_bytes = 0;
        }
    }

    if (use_zonal_adv_precond_) {
        const int target_n_schur = resolve_schur_cutoff(T, kDefaultSchurCutoff);
        auto compute_nonrest_tail_bytes = [&](int ns, std::size_t& out_bytes) -> bool {
            std::size_t schur_b = 0;
            if (!checked_mul(2 * static_cast<std::size_t>(ns + 2), sizeof(std::size_t), schur_b)) {
                return false;
            }
            for (int m = 1; m <= ns; ++m) {
                std::size_t Mdim = 0, mdim2 = 0, mat_b = 0, piv_b = 0, scale_b = 0, step_b = 0;
                if (!checked_mul(B_sz, static_cast<std::size_t>(ns - m + 1), Mdim) ||
                    Mdim > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                    !checked_mul(Mdim, Mdim, mdim2) || !checked_mul(mdim2, sizeof(cfloat), mat_b) ||
                    !checked_mul(Mdim, sizeof(int), piv_b) ||
                    !checked_mul(Mdim, 2 * sizeof(double), scale_b) ||
                    !checked_add(mat_b, piv_b, step_b) || !checked_add(step_b, scale_b, step_b) ||
                    !checked_add(schur_b, step_b, schur_b)) {
                    return false;
                }
            }
            std::size_t p2_cfloat_tot = 0;
            std::size_t p2_piv_tot = 0;
            std::size_t p2_meta_cnt = 0;
            for (int m = 1; m <= T; ++m) {
                const int n_btd_start = (m <= ns) ? (ns + 1) : m;
                for (int parity = 0; parity < 2; ++parity) {
                    const int n0 = n_btd_start + parity;
                    if (n0 > T) continue;
                    const int nlen = (T - n0) / 2 + 1;
                    const int ng = (nlen + 1) / 2;
                    const int n_seam_cnt = (m <= ns && n0 - 2 >= m) ? std::min(2, (n0 - m) / 2) : 0;
                    for (int g = 0; g < ng; ++g) {
                        const std::size_t cnt = static_cast<std::size_t>(std::min(2, nlen - 2 * g));
                        const std::size_t dim = cnt * B_sz;
                        const std::size_t prev_dim =
                            (g > 0) ? (2 * B_sz) : (static_cast<std::size_t>(n_seam_cnt) * B_sz);
                        const std::size_t next_dim =
                            (g + 1 < ng)
                                ? (static_cast<std::size_t>(std::min(2, nlen - 2 * (g + 1))) * B_sz)
                                : 0;
                        std::size_t lu_e = 0, sub_e = 0, sup_e = 0, up_e = 0;
                        if (!checked_mul(dim, dim, lu_e) || !checked_mul(dim, prev_dim, sub_e) ||
                            !checked_mul(dim, next_dim, sup_e) ||
                            !checked_add(p2_cfloat_tot, lu_e, p2_cfloat_tot) ||
                            !checked_add(p2_cfloat_tot, sub_e, p2_cfloat_tot) ||
                            !checked_add(p2_cfloat_tot, sup_e, p2_cfloat_tot) ||
                            !checked_add(p2_piv_tot, dim, p2_piv_tot) ||
                            !checked_add(p2_meta_cnt, 1, p2_meta_cnt)) {
                            return false;
                        }
                        if (g == 0 && prev_dim > 0) {
                            if (!checked_mul(prev_dim, dim, up_e) ||
                                !checked_add(p2_cfloat_tot, up_e, p2_cfloat_tot)) {
                                return false;
                            }
                        }
                    }
                }
            }
            std::size_t p2_cf_b = 0, p2_pv_b = 0, p2_mt_b = 0, p2_ch_b = 0, p2_b = 0;
            const std::size_t p2_chain_elems = static_cast<std::size_t>(2 * T + 1);
            if (!checked_mul(p2_cfloat_tot, sizeof(cfloat), p2_cf_b) ||
                !checked_mul(p2_piv_tot, sizeof(int), p2_pv_b) ||
                !checked_mul(p2_meta_cnt, sizeof(P2BlockMeta), p2_mt_b) ||
                !checked_mul(p2_chain_elems, sizeof(int), p2_ch_b) ||
                !checked_add(p2_cf_b, p2_pv_b, p2_b) || !checked_add(p2_b, p2_mt_b, p2_b) ||
                !checked_add(p2_b, p2_ch_b, p2_b) || !checked_add(schur_b, p2_b, out_bytes)) {
                return false;
            }
            return true;
        };

        bool found_cutoff = false;
        for (int ns = target_n_schur; ns >= 0; --ns) {
            std::size_t tail_bytes = 0;
            std::size_t total_b = 0;
            if (compute_nonrest_tail_bytes(ns, tail_bytes) &&
                checked_add(zonal_bytes, tail_bytes, total_b) && total_b <= precond_budget) {
                n_schur_ = ns;
                m_schur_ = ns;
                found_cutoff = true;
                break;
            }
        }
        if (!found_cutoff) {
            use_zonal_adv_precond_ = false;
            n_schur_ = 0;
            m_schur_ = 0;
        }
    }

    // Build compact BTD mode mapping for modes solved by the cdouble Thomas block-tridiagonal path:
    //   Resting state (or budget fallback): all active modes (m = 0..T, n = max(1, m)..T).
    //   Non-resting state: m == 0 (n = 1..T); non-resting m >= 1 BTD modes (n > n_schur_ and m >
    //   n_schur_) are stored in the paired 2B x 2B cfloat block-tridiagonal tables p2_*.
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
                const int n_seam_cnt =
                    (m <= m_schur_ && n0 - 2 >= m) ? std::min(2, (n0 - m) / 2) : 0;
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
        p2_chain_off_.clear();
        p2_chain_off_.shrink_to_fit();
        p2_meta_.clear();
        p2_meta_.shrink_to_fit();
        p2_lu_.clear();
        p2_lu_.shrink_to_fit();
        p2_piv_.clear();
        p2_piv_.shrink_to_fit();
        p2_sub_.clear();
        p2_sub_.shrink_to_fit();
        p2_sup_.clear();
        p2_sup_.shrink_to_fit();
        p2_seam_up_.clear();
        p2_seam_up_.shrink_to_fit();
    }

    // Precompute zonal-mean omega_z(k, lat) = u_zonal / (a cos phi) and
    // beta_eff(k, lat) = (d(eta_zonal)/dy) / (a cos phi) for non-resting basic states.
    const int nlat = grid_.nlat;
    const int nlon = grid_.nlon;
    const std::size_t n2d = static_cast<std::size_t>(nlat) * static_cast<std::size_t>(nlon);
    std::vector<double> omega_z;
    std::vector<double> beta_eff;
    std::vector<double> dTdy_eff;
    std::vector<double> omega_z_mean;

    if (use_zonal_adv_precond_) {
        omega_z.assign(K_sz * nlat, 0.0);
        beta_eff.assign(K_sz * nlat, 0.0);
        dTdy_eff.assign(K_sz * nlat, 0.0);
        omega_z_mean.assign(static_cast<std::size_t>(nlat), 0.0);

        const double inv_nlon = 1.0 / static_cast<double>(nlon);
        const double inv_a = 1.0 / grid_.radius;

        const int nthreads = SpectralTransform::active_team_size(K);
        SpectralTransform::TeamScratchLease scratch_lease(spec_, nthreads);
        const std::size_t nm_sz = static_cast<std::size_t>(grid_.nmodes);
        const std::size_t n2d_sz = static_cast<std::size_t>(n2d);
        std::vector<double> tmp_spec_all(static_cast<std::size_t>(nthreads) * nm_sz, 0.0);
        std::vector<double> deta_dy_all(static_cast<std::size_t>(nthreads) * n2d_sz, 0.0);
        std::vector<double> dT_dy_all(static_cast<std::size_t>(nthreads) * n2d_sz, 0.0);

#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
        {
            SpectralTransform::ScopedWorkerScratch worker_scratch(scratch_lease);
            const std::size_t tid =
                (nthreads > 1) ? static_cast<std::size_t>(omp_tid()) : std::size_t{0};
            double* tmp_spec = tmp_spec_all.data() + tid * nm_sz;
            double* deta_dy = deta_dy_all.data() + tid * n2d_sz;
            double* dT_dy = dT_dy_all.data() + tid * n2d_sz;

#pragma omp for schedule(static)
            for (int k = 0; k < K; ++k) {
                const double* uk = bs_->u.data() + static_cast<std::size_t>(k) * n2d;
                const double* etak = bs_->abs_vor.data() + static_cast<std::size_t>(k) * n2d;
                const double* Tk = bs_->T.data() + static_cast<std::size_t>(k) * n2d;
                spec_.g2s_2d(etak, tmp_spec);
                spec_.grad_2d(tmp_spec, nullptr, deta_dy);
                spec_.g2s_2d(Tk, tmp_spec);
                spec_.grad_2d(tmp_spec, nullptr, dT_dy);

                double* oz = omega_z.data() + static_cast<std::size_t>(k) * nlat;
                double* be = beta_eff.data() + static_cast<std::size_t>(k) * nlat;
                double* dt = dTdy_eff.data() + static_cast<std::size_t>(k) * nlat;
                for (int j = 0; j < nlat; ++j) {
                    double usum = 0.0;
                    double dsum = 0.0;
                    double tsum = 0.0;
                    const double* ukj = uk + static_cast<std::size_t>(j) * nlon;
                    const double* dyj = deta_dy + static_cast<std::size_t>(j) * nlon;
                    const double* tyj = dT_dy + static_cast<std::size_t>(j) * nlon;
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
            mat_tot += K_sz * Nm * Nm;
            piv_tot += K_sz * Nm;
        }
        zonal_mat_offset_[static_cast<std::size_t>(T + 1)] = mat_tot;
        zonal_piv_offset_[static_cast<std::size_t>(T + 1)] = piv_tot;

        Lvor_lu_.assign(mat_tot, cfloat(0.0f, 0.0f));
        Lvor_piv_.assign(piv_tot, 0);
        LT_lu_.assign(mat_tot, cfloat(0.0f, 0.0f));
        LT_piv_.assign(piv_tot, 0);
        CTv_im_.assign(mat_tot, 0.0f);

        // Allocate exact (D, pi) Schur-complement LU in complex<float> for 1 <= m <= n <= n_schur_
        schur_mat_offset_.assign(static_cast<std::size_t>(m_schur_ + 2), 0);
        schur_piv_offset_.assign(static_cast<std::size_t>(m_schur_ + 2), 0);
        std::size_t smat_tot = 0;
        std::size_t spiv_tot = 0;
        for (int m = 1; m <= m_schur_; ++m) {
            schur_mat_offset_[static_cast<std::size_t>(m)] = smat_tot;
            schur_piv_offset_[static_cast<std::size_t>(m)] = spiv_tot;
            const std::size_t Nm_s = static_cast<std::size_t>(n_schur_ - m + 1);
            const std::size_t Mdim = B_sz * Nm_s;
            smat_tot += Mdim * Mdim;
            spiv_tot += Mdim;
        }
        schur_mat_offset_[static_cast<std::size_t>(m_schur_ + 1)] = smat_tot;
        schur_piv_offset_[static_cast<std::size_t>(m_schur_ + 1)] = spiv_tot;
        schur_lu_.assign(smat_tot, cfloat(0.0f, 0.0f));
        schur_lu_.shrink_to_fit();
        schur_piv_.assign(spiv_tot, 0);
        schur_piv_.shrink_to_fit();
        schur_row_scale_.assign(spiv_tot, 1.0);
        schur_row_scale_.shrink_to_fit();
        schur_col_scale_.assign(spiv_tot, 1.0);
        schur_col_scale_.shrink_to_fit();
    } else {
        m_schur_ = 0;
        n_schur_ = 0;
        zonal_mat_offset_.clear();
        zonal_mat_offset_.shrink_to_fit();
        zonal_piv_offset_.clear();
        zonal_piv_offset_.shrink_to_fit();
        Lvor_lu_.clear();
        Lvor_lu_.shrink_to_fit();
        Lvor_piv_.clear();
        Lvor_piv_.shrink_to_fit();
        LT_lu_.clear();
        LT_lu_.shrink_to_fit();
        LT_piv_.clear();
        LT_piv_.shrink_to_fit();
        CTv_im_.clear();
        CTv_im_.shrink_to_fit();
        schur_mat_offset_.clear();
        schur_mat_offset_.shrink_to_fit();
        schur_piv_offset_.clear();
        schur_piv_offset_.shrink_to_fit();
        schur_lu_.clear();
        schur_lu_.shrink_to_fit();
        schur_piv_.clear();
        schur_piv_.shrink_to_fit();
        schur_row_scale_.clear();
        schur_row_scale_.shrink_to_fit();
        schur_col_scale_.clear();
        schur_col_scale_.shrink_to_fit();
    }

    struct BtdBuildScratch {
        std::vector<cdouble> Bmat;
        std::vector<cdouble> tmp_col;
        std::vector<cdouble> tmp_x;
        std::vector<cdouble> Wmat;
    };

    auto build_btd_for_m = [&](int m, BtdBuildScratch& sc) {
        auto& Bmat = sc.Bmat;
        auto& tmp_col = sc.tmp_col;
        auto& tmp_x = sc.tmp_x;
        auto& Wmat = sc.Wmat;
        const int n_min = std::max(1, m);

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

                // Gravity-wave Schur complement after eliminating T_n:
                //   D_n block: diag(precond_div_diag) + lam * G * diag(inv_T) * C_gw
                for (int k = 0; k < K; ++k) {
                    Bmat[k * B_sz + k] = precond_div_diag(m, n, k);
                    for (int l = 0; l < K; ++l) {
                        cdouble s(0.0, 0.0);
                        for (int q = 0; q < K; ++q) {
                            const double gkq =
                                grid_.hydro_G[static_cast<std::size_t>(k) * K_sz + q];
                            const double cql = C_gw_[static_cast<std::size_t>(q) * K_sz + l];
                            if (gkq != 0.0 && cql != 0.0) {
                                const cdouble inv_t =
                                    cdouble(1.0, 0.0) / precond_temp_diag(m, n, q);
                                s += (gkq * cql) * inv_t;
                            }
                        }
                        Bmat[k * B_sz + l] += lam * s;
                    }
                    Bmat[k * B_sz + K] = cdouble(-lam * grid_.r_gas * bs_->T0[k], 0.0);
                }

                // pi_n row
                for (int l = 0; l < K; ++l) {
                    Bmat[K_sz * B_sz + l] = cdouble(-grid_.dsigma[l], 0.0);
                }
                Bmat[K_sz * B_sz + K] = cdouble(-cfg_.pi_damping, 0.0);

                // Eliminate vorticity modes vor_{n-1} and vor_{n+1} -> block-tridiagonal in
                // D_{n-2}, D_n, D_{n+2}
                cdouble* sub_k = btd_sub_.data() + static_cast<std::size_t>(bidx) * K_sz;
                cdouble* sup_k = btd_sup_.data() + static_cast<std::size_t>(bidx) * K_sz;

                if (cm != 0.0 && n - 1 >= n_min) {
                    const int cidx_nm1 = grid_.complex_idx(m, n - 1);
                    const double cp_nm1 = cor_plus_[cidx_nm1];
                    const double cm_nm1 = cor_minus_[cidx_nm1];
                    for (int k = 0; k < K; ++k) {
                        const cdouble inv_z = cdouble(1.0, 0.0) / precond_vor_diag(m, n - 1, k);
                        Bmat[k * B_sz + k] += (cm * cp_nm1) * inv_z;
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
                        const cdouble inv_z = cdouble(1.0, 0.0) / precond_vor_diag(m, n + 1, k);
                        Bmat[k * B_sz + k] += (cp * cm_np1) * inv_z;
                        if (n + 2 <= T && cp_np1 != 0.0) {
                            sup_k[k] = (cp * cp_np1) * inv_z;
                        }
                    }
                }

                // Thomas block-tridiagonal Schur update: B_tilde_j = B_j - A_j * B_tilde_{j-1}^{-1}
                // * C_{j-1}
                if (n_prev >= 0) {
                    const int bidx_prev =
                        btd_idx_[static_cast<std::size_t>(grid_.complex_idx(m, n_prev))];
                    const cdouble* LU_prev =
                        btd_lu_.data() + static_cast<std::size_t>(bidx_prev) * B_sz * B_sz;
                    const int* piv_prev =
                        btd_piv_.data() + static_cast<std::size_t>(bidx_prev) * B_sz;
                    const cdouble* sup_prev =
                        btd_sup_.data() + static_cast<std::size_t>(bidx_prev) * K_sz;

                    // Solve B_tilde_{j-1} * W[:, l] = e_l * sup_prev[l] for l = 0..K-1
                    for (int l = 0; l < K; ++l) {
                        std::fill(tmp_col.begin(), tmp_col.end(), cdouble(0.0, 0.0));
                        tmp_col[l] = sup_prev[l];
                        lu_solve(B, LU_prev, piv_prev, tmp_col.data(), tmp_x.data());
                        for (int r = 0; r < K; ++r) {
                            Wmat[r * K_sz + l] = tmp_col[r];
                        }
                    }
                    // A_j is diagonal on top-left KxK block: (A_j * W)[k, l] = sub_k[k] * W[k, l]
                    for (int k = 0; k < K; ++k) {
                        const cdouble sk = sub_k[k];
                        for (int l = 0; l < K; ++l) {
                            Bmat[k * B_sz + l] -= sk * Wmat[k * K_sz + l];
                        }
                    }
                }

                cdouble* LU_cur = btd_lu_.data() + static_cast<std::size_t>(bidx) * B_sz * B_sz;
                int* piv_cur = btd_piv_.data() + static_cast<std::size_t>(bidx) * B_sz;
                std::copy(Bmat.begin(), Bmat.end(), LU_cur);
                lu_factor(B, LU_cur, piv_cur);

                n_prev = n;
            }
        }
    };

    if (!use_zonal_adv_precond_) {
        const int nthreads_btd = SpectralTransform::active_team_size(T + 1);
        SpectralTransform::TeamScratchLease build_scratch_lease(spec_, nthreads_btd);
        std::vector<BtdBuildScratch> btd_scratch(static_cast<std::size_t>(nthreads_btd));
        for (int t = 0; t < nthreads_btd; ++t) {
            auto& sc = btd_scratch[static_cast<std::size_t>(t)];
            sc.Bmat.resize(B_sz * B_sz);
            sc.tmp_col.resize(B_sz);
            sc.tmp_x.resize(B_sz);
            sc.Wmat.resize(B_sz * K_sz);
        }
#pragma omp parallel num_threads(nthreads_btd) if (nthreads_btd > 1)
        {
            const std::size_t tid =
                (nthreads_btd > 1) ? static_cast<std::size_t>(omp_tid()) : std::size_t{0};
            auto& sc = btd_scratch[tid];
#pragma omp for schedule(dynamic, 1)
            for (int m = 0; m <= T; ++m) {
                build_btd_for_m(m, sc);
            }
        }
    } else {

        // Non-resting basic state:
        // 1. m = 0 uses the decoupled block-tridiagonal preconditioner (single wavenumber, tiny
        // scratch).
        {
            BtdBuildScratch m0_scratch;
            m0_scratch.Bmat.resize(B_sz * B_sz);
            m0_scratch.tmp_col.resize(B_sz);
            m0_scratch.tmp_x.resize(B_sz);
            m0_scratch.Wmat.resize(B_sz * K_sz);
            build_btd_for_m(0, m0_scratch);
        }

        // 2. Stage A: Assemble and equilibrate the exact (D, pi) Schur blocks (1 <= m <= n <=
        // n_schur_)
        //    and assemble + reverse-Thomas factor the paired 2B x 2B BTD tails for m = 1..T.
        //    Cap total team Smat_d scratch at 64 MiB (always allowing >= 1 worker) and size
        //    each worker slot t to its actual largest cyclic block m = 1 + t,
        //    keeping zero heap allocations inside the OpenMP parallel region.
        if (T >= 1) {
            struct SchurAsmScratch {
                std::vector<double> M_om;
                std::vector<double> M_be;
                std::vector<double> M_dT;
                std::vector<cdouble> Lvor_d;
                std::vector<cdouble> LT_d;
                std::vector<double> CTv_d;
                std::vector<cdouble> e_rhs;
                std::vector<cdouble> e_tmp;
                std::vector<cdouble> T_inv_all;
                std::vector<cdouble> V_inv;
                std::vector<cdouble> CV_tmp;
                std::vector<cdouble> Q_baroc;
                std::vector<cfloat> p2_col;
                std::vector<cfloat> p2_tmp;
                std::vector<cfloat> p2_W;
                std::vector<cdouble> Smat_d;
                std::vector<double> col_max;
            };

            constexpr std::size_t kMaxSchurTeamScratchBytes = 64ULL * 1024ULL * 1024ULL;
            const int max_workers = SpectralTransform::active_team_size(T);
            int nthreads_asm = 0;
            std::size_t team_smat_bytes = 0;
            for (int t = 0; t < max_workers; ++t) {
                const std::size_t slot_nm_s =
                    (1 + t <= m_schur_) ? static_cast<std::size_t>(n_schur_ - t) : std::size_t{0};
                const std::size_t slot_mdim = B_sz * slot_nm_s;
                const std::size_t slot_bytes = slot_mdim * slot_mdim * sizeof(cdouble);
                if (t > 0 && team_smat_bytes + slot_bytes > kMaxSchurTeamScratchBytes) {
                    break;
                }
                team_smat_bytes += slot_bytes;
                ++nthreads_asm;
            }
            if (nthreads_asm < 1) nthreads_asm = 1;

            SpectralTransform::TeamScratchLease asm_scratch_lease(spec_, nthreads_asm);
            std::vector<SchurAsmScratch> asm_scratch(static_cast<std::size_t>(nthreads_asm));
            for (int t = 0; t < nthreads_asm; ++t) {
                auto& sc = asm_scratch[static_cast<std::size_t>(t)];
                const std::size_t slot_nm = static_cast<std::size_t>(T - t);
                const std::size_t slot_nm_s =
                    (1 + t <= m_schur_) ? static_cast<std::size_t>(n_schur_ - t) : std::size_t{0};
                const std::size_t slot_mdim = B_sz * slot_nm_s;
                sc.M_om.resize(slot_nm * slot_nm);
                sc.M_be.resize(slot_nm * slot_nm);
                sc.M_dT.resize(slot_nm * slot_nm);
                sc.Lvor_d.resize(slot_nm * slot_nm);
                sc.LT_d.resize(slot_nm * slot_nm);
                sc.CTv_d.resize(slot_nm * slot_nm);
                sc.e_rhs.resize(slot_nm);
                sc.e_tmp.resize(slot_nm);
                sc.T_inv_all.resize(K_sz * slot_nm * slot_nm);
                sc.V_inv.resize(slot_nm * slot_nm);
                sc.CV_tmp.resize(slot_nm * slot_nm);
                sc.Q_baroc.resize(slot_nm * slot_nm);
                sc.p2_col.resize(2 * B_sz);
                sc.p2_tmp.resize(2 * B_sz);
                sc.p2_W.resize(4 * B_sz * B_sz);
                sc.Smat_d.resize(slot_mdim * slot_mdim);
                sc.col_max.resize(slot_mdim);
            }

#pragma omp parallel num_threads(nthreads_asm) if (nthreads_asm > 1)
            {
                SpectralTransform::ScopedWorkerScratch worker_scratch(asm_scratch_lease);
                const int tid = (nthreads_asm > 1) ? omp_tid() : 0;
                const int actual_threads = (nthreads_asm > 1) ? omp_num_threads() : 1;
                auto& sc = asm_scratch[static_cast<std::size_t>(tid)];
                auto& M_om = sc.M_om;
                auto& M_be = sc.M_be;
                auto& M_dT = sc.M_dT;
                auto& Lvor_d = sc.Lvor_d;
                auto& LT_d = sc.LT_d;
                auto& CTv_d = sc.CTv_d;
                auto& e_rhs = sc.e_rhs;
                auto& e_tmp = sc.e_tmp;
                auto& T_inv_all = sc.T_inv_all;
                auto& V_inv = sc.V_inv;
                auto& CV_tmp = sc.CV_tmp;
                auto& Q_baroc = sc.Q_baroc;
                auto& p2_col = sc.p2_col;
                auto& p2_tmp = sc.p2_tmp;
                auto& p2_W = sc.p2_W;
                cdouble* Smat_d = sc.Smat_d.data();
                double* col_max = sc.col_max.data();

                // Static cyclic assignment using the actual OpenMP team size guarantees every
                // m in 1..T is visited once even when the runtime caps the team below nthreads_asm
                // (e.g. OMP_THREAD_LIMIT < OMP_NUM_THREADS), while preserving m >= 1 + tid so
                // every block fits inside slot tid's preallocated actual-max-block scratch.
                for (int m = 1 + tid; m <= T; m += actual_threads) {
                    const int Nm = T - m + 1;
                    const std::size_t Nm_sz = static_cast<std::size_t>(Nm);
                    const std::size_t nm2 = Nm_sz * Nm_sz;
                    std::fill_n(M_om.data(), nm2, 0.0);
                    std::fill_n(M_be.data(), nm2, 0.0);
                    std::fill_n(M_dT.data(), nm2, 0.0);

                    const std::size_t m_mat_off = zonal_mat_offset_[static_cast<std::size_t>(m)];
                    const std::size_t m_piv_off = zonal_piv_offset_[static_cast<std::size_t>(m)];
                    const double md = static_cast<double>(m);

                    const bool build_exact_schur = (m <= m_schur_);
                    const int Nm_s = build_exact_schur ? (n_schur_ - m + 1) : 0;
                    const std::size_t Nm_s_sz = static_cast<std::size_t>(Nm_s);
                    const std::size_t Mdim_sz = B_sz * Nm_s_sz;
                    const int Mdim = static_cast<int>(Mdim_sz);
                    cfloat* Smat =
                        build_exact_schur
                            ? (schur_lu_.data() + schur_mat_offset_[static_cast<std::size_t>(m)])
                            : nullptr;
                    if (build_exact_schur) {
                        std::fill_n(Smat_d, Mdim_sz * Mdim_sz, cdouble(0.0, 0.0));
                    }

                    const int n_btd_start = build_exact_schur ? (n_schur_ + 1) : m;
                    const bool has_p2 = (n_btd_start <= T);
                    std::fill_n(T_inv_all.data(), K_sz * nm2, cdouble(0.0, 0.0));

                    // Helper to iterate over all (row_i, col_j) pairs belonging to paired BTD
                    // blocks for this m
                    auto for_each_p2_pair = [&](auto&& fn) {
                        if (!has_p2) return;
                        for (int parity = 0; parity < 2; ++parity) {
                            const int cid = (m - 1) * 2 + parity;
                            const int g0 = p2_chain_off_[static_cast<std::size_t>(cid)];
                            const int g1 = p2_chain_off_[static_cast<std::size_t>(cid + 1)];
                            const int n0 = n_btd_start + parity;
                            const int n_seam_cnt =
                                (build_exact_schur && n0 - 2 >= m) ? std::min(2, (n0 - m) / 2) : 0;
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
                                    const int n_prev0 =
                                        (g > 0) ? (n0 + 2 * (2 * (g - 1))) : (n0 - 2 * n_seam_cnt);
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
                                                fn(ni - m, nj - m, Sup_seam, meta.dim, b * B,
                                                   a * B);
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
                            m, omega_z.data() + static_cast<std::size_t>(k) * nlat, M_om.data());
                        spec_.zonal_projection_matrix(
                            m, beta_eff.data() + static_cast<std::size_t>(k) * nlat, M_be.data());
                        spec_.zonal_projection_matrix(
                            m, dTdy_eff.data() + static_cast<std::size_t>(k) * nlat, M_dT.data());

                        cdouble* Lvor = Lvor_d.data();
                        int* pvor =
                            Lvor_piv_.data() + m_piv_off + static_cast<std::size_t>(k) * Nm_sz;
                        cdouble* LT = LT_d.data();
                        int* pT = LT_piv_.data() + m_piv_off + static_cast<std::size_t>(k) * Nm_sz;
                        double* CTv = CTv_d.data();

                        for (int i = 0; i < Nm; ++i) {
                            const int ni = m + i;
                            double v_row_norm2 = 0.0;
                            double t_row_norm2 = 0.0;
                            for (int j = 0; j < Nm; ++j) {
                                const int nj = m + j;
                                const double om_ij = M_om[i * Nm_sz + j];
                                const double be_ij = M_be[i * Nm_sz + j];
                                const double re_v =
                                    (i == j)
                                        ? safe_neg_diag(cfg_.rayleigh_vor[k] + hdiff_rate_mom_[ni])
                                        : 0.0;
                                const double im_v = -md * (om_ij + be_ij * grid_.inv_lap[nj]);
                                const cdouble lv(re_v, im_v);
                                Lvor[i * Nm_sz + j] = lv;
                                v_row_norm2 += std::norm(lv);

                                const double re_t =
                                    (i == j) ? safe_neg_diag(cfg_.newtonian_T[k] + hdiff_rate_[ni])
                                             : 0.0;
                                const double im_t = -md * om_ij;
                                const cdouble lt(re_t, im_t);
                                LT[i * Nm_sz + j] = lt;
                                t_row_norm2 += std::norm(lt);

                                CTv[i * Nm_sz + j] = -md * M_dT[i * Nm_sz + j] * grid_.inv_lap[nj];
                            }
                            if (v_row_norm2 <= 1e-24) {
                                Lvor[i * Nm_sz + i] = cdouble(-1e-7, 0.0);
                            }
                            if (t_row_norm2 <= 1e-24) {
                                LT[i * Nm_sz + i] = cdouble(-1e-7, 0.0);
                            }
                        }

                        lu_factor(Nm, Lvor, pvor);
                        lu_factor(Nm, LT, pT);

                        // Store float32 factors with subnormals flushed to avoid x86 denormal
                        // stalls
                        cfloat* Lvor_out = Lvor_lu_.data() + m_mat_off +
                                           static_cast<std::size_t>(k) * Nm_sz * Nm_sz;
                        cfloat* LT_out =
                            LT_lu_.data() + m_mat_off + static_cast<std::size_t>(k) * Nm_sz * Nm_sz;
                        float* CTv_out = CTv_im_.data() + m_mat_off +
                                         static_cast<std::size_t>(k) * Nm_sz * Nm_sz;
                        for (std::size_t idx = 0; idx < nm2; ++idx) {
                            Lvor_out[idx] = flush_subnormal_cfloat(Lvor[idx]);
                            LT_out[idx] = flush_subnormal_cfloat(LT[idx]);
                            CTv_out[idx] = flush_subnormal_float(CTv[idx]);
                        }

                        // Extract full L_vor^{-1} and L_T^{-1} matrices
                        cdouble* Tinv_k =
                            T_inv_all.data() + static_cast<std::size_t>(k) * Nm_sz * Nm_sz;
                        for (int j = 0; j < Nm; ++j) {
                            std::fill_n(e_rhs.data(), Nm_sz, cdouble(0.0, 0.0));
                            e_rhs[j] = cdouble(1.0, 0.0);
                            lu_solve(Nm, Lvor, pvor, e_rhs.data(), e_tmp.data());
                            for (int i = 0; i < Nm; ++i)
                                V_inv[i * Nm_sz + j] = e_rhs[i];

                            std::fill_n(e_rhs.data(), Nm_sz, cdouble(0.0, 0.0));
                            e_rhs[j] = cdouble(1.0, 0.0);
                            lu_solve(Nm, LT, pT, e_rhs.data(), e_tmp.data());
                            for (int i = 0; i < Nm; ++i)
                                Tinv_k[i * Nm_sz + j] = e_rhs[i];
                        }

                        auto eval_div_entry = [&](int i, int j) -> cdouble {
                            const int ni = m + i;
                            const int nj = m + j;
                            const int ci = grid_.complex_idx(m, ni);
                            const double cmi = cor_minus_[ci];
                            const double cpi = cor_plus_[ci];
                            cdouble val(
                                (i == j) ? safe_neg_diag(cfg_.rayleigh_div[k] + hdiff_rate_mom_[ni])
                                         : 0.0,
                                ((i == j) ? cor_beta_[ci] : 0.0) - md * M_om[i * Nm_sz + j]);
                            const double c_to_jm1 =
                                (j > 0) ? cor_plus_[grid_.complex_idx(m, nj - 1)] : 0.0;
                            const double c_to_jp1 =
                                (j + 1 < Nm) ? cor_minus_[grid_.complex_idx(m, nj + 1)] : 0.0;
                            if (cmi != 0.0 && i > 0) {
                                if (c_to_jm1 != 0.0)
                                    val += (cmi * c_to_jm1) * V_inv[(i - 1) * Nm_sz + (j - 1)];
                                if (c_to_jp1 != 0.0)
                                    val += (cmi * c_to_jp1) * V_inv[(i - 1) * Nm_sz + (j + 1)];
                            }
                            if (cpi != 0.0 && i + 1 < Nm) {
                                if (c_to_jm1 != 0.0)
                                    val += (cpi * c_to_jm1) * V_inv[(i + 1) * Nm_sz + (j - 1)];
                                if (c_to_jp1 != 0.0)
                                    val += (cpi * c_to_jp1) * V_inv[(i + 1) * Nm_sz + (j + 1)];
                            }
                            return val;
                        };

                        // Baroclinic Schur contribution from C_Tv(k):
                        //   Q_baroc = T_inv(k) * (i * CTv_im(k)) * V_inv(k)
                        for (int i = 0; i < Nm; ++i) {
                            const double* CTv_row = CTv + static_cast<std::size_t>(i) * Nm_sz;
                            for (int j = 0; j < Nm; ++j) {
                                cdouble s(0.0, 0.0);
                                for (int r = 0; r < Nm; ++r) {
                                    const double c_im = CTv_row[r];
                                    if (c_im != 0.0) {
                                        const cdouble v =
                                            V_inv[static_cast<std::size_t>(r) * Nm_sz + j];
                                        s += cdouble(-c_im * v.imag(), c_im * v.real());
                                    }
                                }
                                CV_tmp[static_cast<std::size_t>(i) * Nm_sz + j] = s;
                            }
                        }
                        for (int i = 0; i < Nm; ++i) {
                            const cdouble* Ti_row = Tinv_k + static_cast<std::size_t>(i) * Nm_sz;
                            for (int j = 0; j < Nm; ++j) {
                                cdouble s(0.0, 0.0);
                                for (int r = 0; r < Nm; ++r) {
                                    s +=
                                        Ti_row[r] * CV_tmp[static_cast<std::size_t>(r) * Nm_sz + j];
                                }
                                Q_baroc[static_cast<std::size_t>(i) * Nm_sz + j] = s;
                            }
                        }

                        auto eval_q_cvd = [&](int i, int j) -> cdouble {
                            const int nj = m + j;
                            const cdouble* Qrow =
                                Q_baroc.data() + static_cast<std::size_t>(i) * Nm_sz;
                            cdouble val(0.0, 0.0);
                            if (j > 0) val += cor_plus_[grid_.complex_idx(m, nj - 1)] * Qrow[j - 1];
                            if (j + 1 < Nm)
                                val += cor_minus_[grid_.complex_idx(m, nj + 1)] * Qrow[j + 1];
                            return val;
                        };

                        if (build_exact_schur) {
                            for (int i = 0; i < Nm_s; ++i) {
                                const int ni = m + i;
                                const std::size_t row_off = (k * Nm_s_sz + i) * Mdim_sz +
                                                            static_cast<std::size_t>(k) * Nm_s_sz;
                                for (int j = 0; j < Nm_s; ++j) {
                                    Smat_d[row_off + j] += eval_div_entry(i, j);
                                }
                                const double pi_coef = -grid_.lap[ni] * grid_.r_gas * bs_->T0[k];
                                Smat_d[(k * Nm_s_sz + i) * Mdim_sz + (K_sz * Nm_s_sz + i)] =
                                    cdouble(pi_coef, 0.0);
                            }
                            for (int k_row = 0; k_row < K; ++k_row) {
                                const double g_rk =
                                    grid_.hydro_G[static_cast<std::size_t>(k_row) * K_sz + k];
                                if (g_rk == 0.0) continue;
                                for (int i = 0; i < Nm_s; ++i) {
                                    const double coef = grid_.lap[m + i] * g_rk;
                                    cdouble* Srow = Smat_d + (k_row * Nm_s_sz + i) * Mdim_sz +
                                                    static_cast<std::size_t>(k) * Nm_s_sz;
                                    for (int j = 0; j < Nm_s; ++j) {
                                        Srow[j] += coef * eval_q_cvd(i, j);
                                    }
                                }
                            }
                        }

                        // Accumulate level-k (L_div + C_dv V_inv C_vd), pi_coef, and Q_baroc into
                        // paired BTD blocks
                        for_each_p2_pair([&](int i, int j, cfloat* dst, int stride, int roff,
                                             int coff) {
                            const cdouble dval = eval_div_entry(i, j);
                            dst[static_cast<std::size_t>(roff + k) * stride + (coff + k)] += cfloat(
                                static_cast<float>(dval.real()), static_cast<float>(dval.imag()));
                            if (i == j) {
                                const float pi_coef = static_cast<float>(-grid_.lap[m + i] *
                                                                         grid_.r_gas * bs_->T0[k]);
                                dst[static_cast<std::size_t>(roff + k) * stride + (coff + K)] =
                                    cfloat(pi_coef, 0.0f);
                            }
                            const cdouble qv = eval_q_cvd(i, j);
                            const double lam_i = grid_.lap[m + i];
                            for (int k_row = 0; k_row < K; ++k_row) {
                                const double g_rk =
                                    grid_.hydro_G[static_cast<std::size_t>(k_row) * K_sz + k];
                                if (g_rk == 0.0) continue;
                                const cdouble bv = (lam_i * g_rk) * qv;
                                dst[static_cast<std::size_t>(roff + k_row) * stride + (coff + k)] +=
                                    cfloat(static_cast<float>(bv.real()),
                                           static_cast<float>(bv.imag()));
                            }
                        });
                    }

                    spec_.zonal_projection_matrix(m, omega_z_mean.data(), M_om.data());

                    if (build_exact_schur) {
                        // Add gravity-wave Schur complement: +lam[m+i] * sum_q G[k, q] *
                        // T_inv(q)[i, j] * C_gw[q, l]
                        for (int k = 0; k < K; ++k) {
                            const double* Gk =
                                grid_.hydro_G.data() + static_cast<std::size_t>(k) * K_sz;
                            for (int l = 0; l < K; ++l) {
                                for (int i = 0; i < Nm_s; ++i) {
                                    const double lam_i = grid_.lap[m + i];
                                    cdouble* Srow = Smat_d + (k * Nm_s_sz + i) * Mdim_sz +
                                                    static_cast<std::size_t>(l) * Nm_s_sz;
                                    for (int j = 0; j < Nm_s; ++j) {
                                        cdouble s(0.0, 0.0);
                                        for (int q = 0; q < K; ++q) {
                                            const double gc =
                                                Gk[q] *
                                                C_gw_[static_cast<std::size_t>(q) * K_sz + l];
                                            if (gc != 0.0) {
                                                s +=
                                                    gc *
                                                    T_inv_all[(static_cast<std::size_t>(q) * Nm_sz +
                                                               i) *
                                                                  Nm_sz +
                                                              j];
                                            }
                                        }
                                        s *= lam_i;
                                        Srow[j] += s;
                                    }
                                }
                            }
                        }
                        // pi rows: -dsigma[l] * D(l, i) + (-pi_damping * I - i*m*M_om_mean) * pi
                        for (int i = 0; i < Nm_s; ++i) {
                            cdouble* Srow = Smat_d + (K_sz * Nm_s_sz + i) * Mdim_sz;
                            for (int l = 0; l < K; ++l) {
                                Srow[l * Nm_s_sz + i] = cdouble(-grid_.dsigma[l], 0.0);
                            }
                            for (int j = 0; j < Nm_s; ++j) {
                                const double re = (i == j) ? -cfg_.pi_damping : 0.0;
                                const double im = -md * M_om[i * Nm_sz + j];
                                Srow[K_sz * Nm_s_sz + j] = cdouble(re, im);
                            }
                        }
                    }

                    // Finish paired BTD blocks (gravity-wave + pi rows) and run reverse-Thomas
                    // block-LU per parity, folding the exact tail Schur complement (-S_12 *
                    // B_tilde_0^{-1} * S_21) into Smat_d before equilibration.
                    if (has_p2) {
                        for_each_p2_pair([&](int i, int j, cfloat* dst, int stride, int roff,
                                             int coff) {
                            const double lam_i = grid_.lap[m + i];
                            for (int k = 0; k < K; ++k) {
                                const double* Gk =
                                    grid_.hydro_G.data() + static_cast<std::size_t>(k) * K_sz;
                                cfloat* drow =
                                    dst + static_cast<std::size_t>(roff + k) * stride + coff;
                                for (int l = 0; l < K; ++l) {
                                    cdouble s(0.0, 0.0);
                                    for (int q = 0; q < K; ++q) {
                                        const double gc =
                                            Gk[q] * C_gw_[static_cast<std::size_t>(q) * K_sz + l];
                                        if (gc != 0.0) {
                                            s += gc *
                                                 T_inv_all[(static_cast<std::size_t>(q) * Nm_sz +
                                                            i) *
                                                               Nm_sz +
                                                           j];
                                        }
                                    }
                                    s *= lam_i;
                                    drow[l] += cfloat(static_cast<float>(s.real()),
                                                      static_cast<float>(s.imag()));
                                }
                            }
                            cfloat* pi_row =
                                dst + static_cast<std::size_t>(roff + K) * stride + coff;
                            if (i == j) {
                                for (int l = 0; l < K; ++l) {
                                    pi_row[l] = cfloat(static_cast<float>(-grid_.dsigma[l]), 0.0f);
                                }
                            }
                            const float re = (i == j) ? static_cast<float>(-cfg_.pi_damping) : 0.0f;
                            const float im = static_cast<float>(-md * M_om[i * Nm_sz + j]);
                            pi_row[K] = cfloat(re, im);
                        });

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
                                    const P2BlockMeta& nmeta =
                                        p2_meta_[static_cast<std::size_t>(gid + 1)];
                                    const cfloat* LU_next = p2_lu_.data() + nmeta.lu_off;
                                    const int* piv_next = p2_piv_.data() + nmeta.piv_off;
                                    const cfloat* Anext = p2_sub_.data() + nmeta.sub_off;
                                    const cfloat* Ccur = p2_sup_.data() + meta.sup_off;
                                    const int dn = nmeta.dim;
                                    const int dc = meta.dim;
                                    // Solve LU_next * W[:, l] = Anext[:, l] for l = 0..dc-1
                                    for (int l = 0; l < dc; ++l) {
                                        for (int r = 0; r < dn; ++r)
                                            p2_col[r] = Anext[static_cast<std::size_t>(r) * dc + l];
                                        lu_solve(dn, LU_next, piv_next, p2_col.data(),
                                                 p2_tmp.data());
                                        for (int r = 0; r < dn; ++r)
                                            p2_W[static_cast<std::size_t>(r) * dc + l] = p2_col[r];
                                    }
                                    // Blu -= Ccur * W
                                    for (int r = 0; r < dc; ++r) {
                                        const cfloat* Crow =
                                            Ccur + static_cast<std::size_t>(r) * dn;
                                        cfloat* Brow = Blu + static_cast<std::size_t>(r) * dc;
                                        for (int p = 0; p < dn; ++p) {
                                            const cfloat c = Crow[p];
                                            const cfloat* Wrow =
                                                p2_W.data() + static_cast<std::size_t>(p) * dc;
                                            for (int l = 0; l < dc; ++l) {
                                                Brow[l] -= c * Wrow[l];
                                            }
                                        }
                                    }
                                }
                                lu_factor(meta.dim, Blu, Bpiv);
                            }

                            // Fold exact tail Schur complement into Smat_d: S_11 -= U_0 *
                            // B_tilde_0^{-1} * A_0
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
                                        for (int r = 0; r < d0; ++r)
                                            p2_col[r] = A0[static_cast<std::size_t>(r) * dp + c];
                                        lu_solve(d0, LU0, piv0, p2_col.data(), p2_tmp.data());
                                        for (int r = 0; r < d0; ++r)
                                            p2_W[static_cast<std::size_t>(r) * dp + c] = p2_col[r];
                                    }
                                    // Smat_d[seam_row, seam_col] -= (U0 * W)[r, c]
                                    for (int b1 = 0; b1 < pcnt; ++b1) {
                                        const int i_s = (n_prev0 + 2 * b1) - m;
                                        for (int v1 = 0; v1 < B; ++v1) {
                                            const std::size_t s_row =
                                                static_cast<std::size_t>(v1) * Nm_s_sz + i_s;
                                            const cfloat* Urow =
                                                U0 + static_cast<std::size_t>(b1 * B + v1) * d0;
                                            cdouble* Srow = Smat_d + s_row * Mdim_sz;
                                            for (int b2 = 0; b2 < pcnt; ++b2) {
                                                const int j_s = (n_prev0 + 2 * b2) - m;
                                                for (int v2 = 0; v2 < B; ++v2) {
                                                    const int col_idx = b2 * B + v2;
                                                    cfloat sum(0.0f, 0.0f);
                                                    for (int p = 0; p < d0; ++p) {
                                                        sum +=
                                                            Urow[p] *
                                                            p2_W[static_cast<std::size_t>(p) * dp +
                                                                 col_idx];
                                                    }
                                                    Srow[static_cast<std::size_t>(v2) * Nm_s_sz +
                                                         j_s] -=
                                                        cdouble(static_cast<double>(sum.real()),
                                                                static_cast<double>(sum.imag()));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (build_exact_schur) {
                        // Two-pass row-then-column infinity-norm equilibration: S_scaled = D_r * S
                        // * D_c
                        const std::size_t spiv_off = schur_piv_offset_[static_cast<std::size_t>(m)];
                        double* Srow_scale = schur_row_scale_.data() + spiv_off;
                        double* Scol_scale = schur_col_scale_.data() + spiv_off;
                        std::fill(Srow_scale, Srow_scale + Mdim, 1.0);
                        std::fill(Scol_scale, Scol_scale + Mdim, 1.0);
                        constexpr double kScaleFloor = 1e-300;

                        for (int pass = 0; pass < 2; ++pass) {
                            for (int i = 0; i < Mdim; ++i) {
                                cdouble* Srow = Smat_d + static_cast<std::size_t>(i) * Mdim_sz;
                                double rmax = 0.0;
                                for (int j = 0; j < Mdim; ++j) {
                                    const double mag = std::max(std::abs(Srow[j].real()),
                                                                std::abs(Srow[j].imag()));
                                    if (mag > rmax) rmax = mag;
                                }
                                if (rmax >= kScaleFloor) {
                                    const double dr = 1.0 / rmax;
                                    Srow_scale[i] *= dr;
                                    for (int j = 0; j < Mdim; ++j) {
                                        Srow[j] *= dr;
                                    }
                                }
                            }
                            std::fill_n(col_max, Mdim_sz, 0.0);
                            for (int i = 0; i < Mdim; ++i) {
                                const cdouble* Srow =
                                    Smat_d + static_cast<std::size_t>(i) * Mdim_sz;
                                for (int j = 0; j < Mdim; ++j) {
                                    const double mag = std::max(std::abs(Srow[j].real()),
                                                                std::abs(Srow[j].imag()));
                                    if (mag > col_max[j]) col_max[j] = mag;
                                }
                            }
                            for (int j = 0; j < Mdim; ++j) {
                                col_max[j] = (col_max[j] >= kScaleFloor) ? (1.0 / col_max[j]) : 1.0;
                                Scol_scale[j] *= col_max[j];
                            }
                            for (int i = 0; i < Mdim; ++i) {
                                cdouble* Srow = Smat_d + static_cast<std::size_t>(i) * Mdim_sz;
                                for (int j = 0; j < Mdim; ++j) {
                                    Srow[j] *= col_max[j];
                                }
                            }
                        }

                        // Cast unit-equilibrated S_scaled (||S_scaled||_max = 1) to complex<float>;
                        // flushing < 1e-15 double rounding noise perturbs S_scaled by < 1e-15 <<
                        // 0.5*u_float32 (~3e-8).
                        const std::size_t mdim_sq = Mdim_sz * Mdim_sz;
                        constexpr double kNoiseFloor = 1e-15;
                        for (std::size_t idx = 0; idx < mdim_sq; ++idx) {
                            const double re = Smat_d[idx].real();
                            const double im = Smat_d[idx].imag();
                            Smat[idx] = cfloat(
                                (std::abs(re) >= kNoiseFloor) ? static_cast<float>(re) : 0.0f,
                                (std::abs(im) >= kNoiseFloor) ? static_cast<float>(im) : 0.0f);
                        }
                    }
                }
            }
        }

        // 3. Stage B: Factor all equilibrated Schur blocks (1 <= m <= m_schur_) in-place across
        // OpenMP workers
        //    (asm_scratch has already been released, so this phase uses zero temporary heap
        //    memory).
        if (m_schur_ >= 1) {
            const int nthreads_lu = std::min(omp_num_slots(), m_schur_);
#pragma omp parallel for num_threads(nthreads_lu) schedule(dynamic, 1) if (nthreads_lu > 1)
            for (int m = 1; m <= m_schur_; ++m) {
                const int Mdim =
                    static_cast<int>(B_sz * static_cast<std::size_t>(n_schur_ - m + 1));
                cfloat* Smat = schur_lu_.data() + schur_mat_offset_[static_cast<std::size_t>(m)];
                int* Spiv = schur_piv_.data() + schur_piv_offset_[static_cast<std::size_t>(m)];
                lu_factor(Mdim, Smat, Spiv);
            }
        }
    }

    // Reset workspace pool and pre-warm one workspace for the current preconditioner mode
    auto initial_ws = std::make_unique<PrecondWorkspace>();
    prepare_precond_workspace(*initial_ws, omp_num_slots());
    {
        std::lock_guard<std::mutex> lock(precond_ws_pool_mutex_);
        precond_ws_pool_.clear();
        precond_ws_pool_.shrink_to_fit();
        precond_ws_pool_.push_back(std::move(initial_ws));
    }
}

std::unique_ptr<LinearOperator::PrecondWorkspace>
LinearOperator::acquire_precond_workspace() const {
    std::unique_ptr<PrecondWorkspace> ws;
    {
        std::lock_guard<std::mutex> lock(precond_ws_pool_mutex_);
        if (!precond_ws_pool_.empty()) {
            ws = std::move(precond_ws_pool_.back());
            precond_ws_pool_.pop_back();
        }
    }
    if (!ws) {
        ws = std::make_unique<PrecondWorkspace>();
    }
    return ws;
}

void LinearOperator::release_precond_workspace(
    std::unique_ptr<PrecondWorkspace> ws) const noexcept {
    if (!ws || !ws->allocated) return;
    try {
        std::lock_guard<std::mutex> lock(precond_ws_pool_mutex_);
        precond_ws_pool_.push_back(std::move(ws));
    } catch (...) {
        // Drop workspace on unexpected lock/allocation error to honor noexcept
    }
}

void LinearOperator::prepare_precond_workspace(PrecondWorkspace& ws, int nthreads) const {
    const int K = grid_.nlev;
    const int T = grid_.T;
    const int B = blk_dim_;
    const bool need_zonal = use_zonal_adv_precond_;
    const std::size_t req_threads = static_cast<std::size_t>(std::max(1, nthreads));

    if (ws.allocated && ws.threads.size() >= req_threads && ws.with_zonal == need_zonal) {
        return;
    }

    const std::size_t K_sz = static_cast<std::size_t>(K);
    const std::size_t B_sz = static_cast<std::size_t>(B);
    const std::size_t max_nm = static_cast<std::size_t>(T + 1);
    const std::size_t max_len = static_cast<std::size_t>(T / 2 + 2);
    const std::size_t max_mdim = B_sz * static_cast<std::size_t>((m_schur_ > 0) ? n_schur_ : 0);
    const std::size_t p2_par_stride = max_len * B_sz;

    const std::size_t target_threads = std::max(ws.threads.size(), req_threads);
    PrecondWorkspace next;
    next.threads.resize(target_threads);
    for (std::size_t t = 0; t < target_threads; ++t) {
        auto& tws = next.threads[t];
        tws.y_chain.assign(max_len * B_sz, cdouble(0.0, 0.0));
        tws.tmp_x.assign(B_sz, cdouble(0.0, 0.0));
        tws.rhs.assign(B_sz, cdouble(0.0, 0.0));
        tws.n_list.reserve(max_len);

        if (need_zonal) {
            tws.p2_y.assign(2 * p2_par_stride, cfloat(0.0f, 0.0f));
            tws.p2_rhs.assign(2 * B_sz, cfloat(0.0f, 0.0f));
            tws.p2_tmp.assign(2 * B_sz, cfloat(0.0f, 0.0f));
            tws.p2_seam.assign(2 * B_sz, cfloat(0.0f, 0.0f));
            tws.v0.assign(K_sz * max_nm, cdouble(0.0, 0.0));
            tws.t0.assign(K_sz * max_nm, cdouble(0.0, 0.0));
            tws.z_tmp.assign(max_nm, cdouble(0.0, 0.0));
            if (m_schur_ > 0) {
                tws.srhs_d.assign(max_mdim, cdouble(0.0, 0.0));
                tws.srhs.assign(max_mdim, cfloat(0.0f, 0.0f));
                tws.stmp.assign(max_mdim, cfloat(0.0f, 0.0f));
            }
        }
    }

    next.allocated = true;
    next.with_zonal = need_zonal;
    ws = std::move(next);
}

LinearOperator::cdouble LinearOperator::precond_vor_diag(int m, int n, int k) const noexcept {
    const double re = safe_neg_diag(cfg_.rayleigh_vor[k] + hdiff_rate_mom_[n]);
    const double im =
        (m > 0) ? (cor_beta_[grid_.complex_idx(m, n)] - static_cast<double>(m) * bs_->omega_bar[k])
                : 0.0;
    return cdouble(re, im);
}

LinearOperator::cdouble LinearOperator::precond_div_diag(int m, int n, int k) const noexcept {
    const double re = safe_neg_diag(cfg_.rayleigh_div[k] + hdiff_rate_mom_[n]);
    const double im =
        (m > 0) ? (cor_beta_[grid_.complex_idx(m, n)] - static_cast<double>(m) * bs_->omega_bar[k])
                : 0.0;
    return cdouble(re, im);
}

LinearOperator::cdouble LinearOperator::precond_temp_diag(int m, int n, int k) const noexcept {
    const double re = safe_neg_diag(cfg_.newtonian_T[k] + hdiff_rate_[n]);
    const double im = (m > 0) ? (-static_cast<double>(m) * bs_->omega_bar[k]) : 0.0;
    return cdouble(re, im);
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
    const std::size_t K_sz = static_cast<std::size_t>(K);
    const std::size_t B_sz = static_cast<std::size_t>(B);

    const double* r_vor = r;
    const double* r_div = r + K_sz * nmodes;
    const double* r_T = r + 2 * K_sz * nmodes;
    const double* r_pi = r + 3 * K_sz * nmodes;

    double* z_vor = z;
    double* z_div = z + K_sz * nmodes;
    double* z_T = z + 2 * K_sz * nmodes;
    double* z_pi = z + 3 * K_sz * nmodes;

    // n = 0 (m = 0) global-mean modes
    for (int k = 0; k < K; ++k) {
        const std::size_t off0 = static_cast<std::size_t>(k) * nmodes;
        z_vor[off0] = r_vor[off0] / safe_neg_diag(cfg_.rayleigh_vor[k]);
        z_div[off0] = r_div[off0] / safe_neg_diag(cfg_.rayleigh_div[k]);
        z_T[off0] = r_T[off0] / safe_neg_diag(cfg_.newtonian_T[k]);
    }
    z_pi[0] = r_pi[0] / (-pi0_damping_);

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

    struct PrecondWorkspaceLease {
        const LinearOperator* op;
        std::unique_ptr<PrecondWorkspace> ws;
        PrecondWorkspaceLease(const LinearOperator* op_in, std::unique_ptr<PrecondWorkspace> ws_in)
            : op(op_in), ws(std::move(ws_in)) {}
        ~PrecondWorkspaceLease() {
            if (ws) {
                op->release_precond_workspace(std::move(ws));
            }
        }
        PrecondWorkspaceLease(const PrecondWorkspaceLease&) = delete;
        PrecondWorkspaceLease& operator=(const PrecondWorkspaceLease&) = delete;
    };

    const int nthreads = omp_num_slots();
    const std::size_t max_len = static_cast<std::size_t>(T / 2 + 2);
    const std::size_t p2_par_stride = max_len * B_sz;
    PrecondWorkspaceLease ws_lease(this, acquire_precond_workspace());
    prepare_precond_workspace(*ws_lease.ws, nthreads);
    auto& active_threads = ws_lease.ws->threads;

#pragma omp parallel num_threads(nthreads)
    {
        auto& tws = active_threads[static_cast<std::size_t>(omp_tid())];
        auto& y_chain = tws.y_chain;
        auto& tmp_x = tws.tmp_x;
        auto& rhs = tws.rhs;
        auto& n_list = tws.n_list;
        auto& p2_y = tws.p2_y;
        auto& p2_rhs = tws.p2_rhs;
        auto& p2_tmp = tws.p2_tmp;
        auto& p2_seam = tws.p2_seam;
        auto& v0 = tws.v0;
        auto& t0 = tws.t0;
        auto& z_tmp = tws.z_tmp;
        auto& srhs_d = tws.srhs_d;
        auto& srhs = tws.srhs;
        auto& stmp = tws.stmp;

#pragma omp for schedule(dynamic, 1)
        for (int m = 0; m <= T; ++m) {
            const int n_min = std::max(1, m);
            const bool use_zonal = (use_zonal_adv_precond_ && m >= 1);

            if (use_zonal) {
                const int Nm = T - m + 1;
                const std::size_t Nm_sz = static_cast<std::size_t>(Nm);
                const std::size_t m_mat_off = zonal_mat_offset_[static_cast<std::size_t>(m)];
                const std::size_t m_piv_off = zonal_piv_offset_[static_cast<std::size_t>(m)];

                // 1. Forward elimination of (vor, T) for the Schur complement RHS
                for (int k = 0; k < K; ++k) {
                    cdouble* v0k = v0.data() + static_cast<std::size_t>(k) * Nm_sz;
                    cdouble* t0k = t0.data() + static_cast<std::size_t>(k) * Nm_sz;
                    for (int i = 0; i < Nm; ++i) {
                        v0k[i] = get_c(r_vor, m, m + i, k);
                        t0k[i] = get_c(r_T, m, m + i, k);
                    }
                    solve_zonal_vor_temp_level(Nm, k, m_mat_off, m_piv_off, Lvor_lu_.data(),
                                               Lvor_piv_.data(), LT_lu_.data(), LT_piv_.data(),
                                               CTv_im_.data(), v0k, t0k, z_tmp.data());
                }

                // 2. Solve for (D_n, pi_n):
                //    Exact equilibrated Schur LU on m..n_schur_ (when m <= m_schur_) and paired 2B
                //    x 2B cfloat BTD on remaining modes (n > n_schur_ or m > m_schur_).
                const int n_btd_start = (m <= m_schur_) ? (n_schur_ + 1) : m;
                const bool has_schur = (m <= m_schur_);
                const bool has_p2 = (n_btd_start <= T);

                // Step 1a: Assemble unscaled Schur RHS in double for m <= m_schur_
                if (has_schur) {
                    const int Nm_s = n_schur_ - m + 1;
                    const std::size_t Nm_s_sz = static_cast<std::size_t>(Nm_s);
                    for (int k = 0; k < K; ++k) {
                        const double* Gk =
                            grid_.hydro_G.data() + static_cast<std::size_t>(k) * K_sz;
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
                                    tsum += Gk[q] * t0[static_cast<std::size_t>(q) * Nm_sz + i];
                                }
                            }
                            val += lam * tsum;
                            if (cm != 0.0 && i > 0) {
                                val -= cm * v0[static_cast<std::size_t>(k) * Nm_sz + (i - 1)];
                            }
                            if (cp != 0.0 && i + 1 < Nm) {
                                val -= cp * v0[static_cast<std::size_t>(k) * Nm_sz + (i + 1)];
                            }
                            srhs_d[static_cast<std::size_t>(k) * Nm_s_sz + i] = val;
                        }
                    }
                    for (int i = 0; i < Nm_s; ++i) {
                        srhs_d[K_sz * Nm_s_sz + i] = get_pi(r_pi, m, m + i);
                    }
                }

                // Step 1b: Reverse-Thomas backward elimination on paired 2B x 2B BTD tail (g = ng-1
                // down to 0)
                if (has_p2) {
                    for (int parity = 0; parity < 2; ++parity) {
                        const int cid = (m - 1) * 2 + parity;
                        const int g0 = p2_chain_off_[static_cast<std::size_t>(cid)];
                        const int g1 = p2_chain_off_[static_cast<std::size_t>(cid + 1)];
                        if (g0 == g1) continue;
                        const int ng = g1 - g0;
                        const int n0 = n_btd_start + parity;
                        cfloat* y_par =
                            p2_y.data() + static_cast<std::size_t>(parity) * p2_par_stride;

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
                                    const double* Gk =
                                        grid_.hydro_G.data() + static_cast<std::size_t>(k) * K_sz;
                                    for (int q = 0; q < K; ++q) {
                                        if (Gk[q] != 0.0) {
                                            tsum +=
                                                Gk[q] *
                                                t0[static_cast<std::size_t>(q) * Nm_sz + (n - m)];
                                        }
                                    }
                                    val += lam * tsum;
                                    if (cm != 0.0 && n - 1 >= n_min) {
                                        val -=
                                            cm *
                                            v0[static_cast<std::size_t>(k) * Nm_sz + (n - 1 - m)];
                                    }
                                    if (cp != 0.0 && n + 1 <= T) {
                                        val -=
                                            cp *
                                            v0[static_cast<std::size_t>(k) * Nm_sz + (n + 1 - m)];
                                    }
                                    p2_rhs[static_cast<std::size_t>(a * B + k)] =
                                        cfloat(static_cast<float>(val.real()),
                                               static_cast<float>(val.imag()));
                                }
                                const cdouble p = get_pi(r_pi, m, n);
                                p2_rhs[static_cast<std::size_t>(a * B + K)] = cfloat(
                                    static_cast<float>(p.real()), static_cast<float>(p.imag()));
                            }

                            if (g + 1 < ng) {
                                const cfloat* Csup = p2_sup_.data() + meta.sup_off;
                                const cfloat* ynext =
                                    y_par + static_cast<std::size_t>(2 * (g + 1)) * B_sz;
                                const int dn = meta.next_dim;
                                for (int row = 0; row < meta.dim; ++row) {
                                    cfloat sum(0.0f, 0.0f);
                                    const cfloat* Crow = Csup + static_cast<std::size_t>(row) * dn;
                                    for (int p = 0; p < dn; ++p)
                                        sum += Crow[p] * ynext[p];
                                    p2_rhs[static_cast<std::size_t>(row)] -= sum;
                                }
                            }

                            const cfloat* LU = p2_lu_.data() + meta.lu_off;
                            const int* piv = p2_piv_.data() + meta.piv_off;
                            lu_solve(meta.dim, LU, piv, p2_rhs.data(), p2_tmp.data());
                            cfloat* ycur = y_par + static_cast<std::size_t>(2 * g) * B_sz;
                            std::copy(p2_rhs.begin(), p2_rhs.begin() + meta.dim, ycur);
                        }

                        // Fold eliminated tail RHS into unscaled Schur RHS: srhs_d -= U_0 * y(0)
                        if (has_schur) {
                            const P2BlockMeta& meta0 = p2_meta_[static_cast<std::size_t>(g0)];
                            if (meta0.prev_dim > 0) {
                                const int Nm_s = n_schur_ - m + 1;
                                const std::size_t Nm_s_sz = static_cast<std::size_t>(Nm_s);
                                const int pcnt = meta0.prev_dim / B;
                                const int n_prev0 = n0 - 2 * pcnt;
                                const cfloat* U0 = p2_seam_up_.data() + meta0.up_off;
                                const cfloat* y0 = y_par;
                                for (int b = 0; b < pcnt; ++b) {
                                    const int i_s = (n_prev0 + 2 * b) - m;
                                    for (int v = 0; v < B; ++v) {
                                        const cfloat* Urow =
                                            U0 + static_cast<std::size_t>(b * B + v) * meta0.dim;
                                        cfloat sum(0.0f, 0.0f);
                                        for (int p = 0; p < meta0.dim; ++p)
                                            sum += Urow[p] * y0[p];
                                        srhs_d[static_cast<std::size_t>(v) * Nm_s_sz + i_s] -=
                                            cdouble(static_cast<double>(sum.real()),
                                                    static_cast<double>(sum.imag()));
                                    }
                                }
                            }
                        }
                    }
                }

                // Step 1c: Solve coupled equilibrated Schur block (D_r * S * D_c) * y_hat = (D_r *
                // srhs_d) / rhs_scale
                if (has_schur) {
                    const int Nm_s = n_schur_ - m + 1;
                    const std::size_t Nm_s_sz = static_cast<std::size_t>(Nm_s);
                    const std::size_t Mdim_sz = B_sz * Nm_s_sz;
                    const int Mdim = static_cast<int>(Mdim_sz);
                    const std::size_t spiv_off = schur_piv_offset_[static_cast<std::size_t>(m)];
                    const double* Srow_scale = schur_row_scale_.data() + spiv_off;
                    const double* Scol_scale = schur_col_scale_.data() + spiv_off;

                    double rhs_scale = 0.0;
                    for (std::size_t idx = 0; idx < Mdim_sz; ++idx) {
                        const cdouble scaled = srhs_d[idx] * Srow_scale[idx];
                        srhs_d[idx] = scaled;
                        const double mag =
                            std::max(std::abs(scaled.real()), std::abs(scaled.imag()));
                        if (mag > rhs_scale) rhs_scale = mag;
                    }

                    if (rhs_scale == 0.0) {
                        for (int k = 0; k < K; ++k) {
                            for (int i = 0; i < Nm_s; ++i) {
                                set_c(z_div, m, m + i, k, cdouble(0.0, 0.0));
                            }
                        }
                        for (int i = 0; i < Nm_s; ++i) {
                            set_pi(z_pi, m, m + i, cdouble(0.0, 0.0));
                        }
                    } else {
                        // Unit-normalized RHS (||srhs_d / rhs_scale||_max = 1): flushing < 1e-15
                        // double rounding noise perturbs the RHS by < 1e-15 << 0.5*u_float32
                        // (~3e-8).
                        constexpr double kNoiseFloor = 1e-15;
                        for (std::size_t idx = 0; idx < Mdim_sz; ++idx) {
                            const cdouble& v = srhs_d[idx];
                            const double re = v.real() / rhs_scale;
                            const double im = v.imag() / rhs_scale;
                            srhs[idx] = cfloat(
                                (std::abs(re) >= kNoiseFloor) ? static_cast<float>(re) : 0.0f,
                                (std::abs(im) >= kNoiseFloor) ? static_cast<float>(im) : 0.0f);
                        }

                        const cfloat* Smat =
                            schur_lu_.data() + schur_mat_offset_[static_cast<std::size_t>(m)];
                        const int* Spiv = schur_piv_.data() + spiv_off;
                        lu_solve(Mdim, Smat, Spiv, srhs.data(), stmp.data());

                        for (int k = 0; k < K; ++k) {
                            for (int i = 0; i < Nm_s; ++i) {
                                const std::size_t col_idx = static_cast<std::size_t>(k) * Nm_s_sz +
                                                            static_cast<std::size_t>(i);
                                const cfloat v = srhs[col_idx];
                                const double scale = rhs_scale * Scol_scale[col_idx];
                                set_c(z_div, m, m + i, k,
                                      cdouble(scale * static_cast<double>(v.real()),
                                              scale * static_cast<double>(v.imag())));
                            }
                        }
                        for (int i = 0; i < Nm_s; ++i) {
                            const std::size_t col_idx =
                                K_sz * Nm_s_sz + static_cast<std::size_t>(i);
                            const cfloat v = srhs[col_idx];
                            const double scale = rhs_scale * Scol_scale[col_idx];
                            set_pi(z_pi, m, m + i,
                                   cdouble(scale * static_cast<double>(v.real()),
                                           scale * static_cast<double>(v.imag())));
                        }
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
                        cfloat* y_par =
                            p2_y.data() + static_cast<std::size_t>(parity) * p2_par_stride;

                        for (int g = 0; g < ng; ++g) {
                            const P2BlockMeta& meta = p2_meta_[static_cast<std::size_t>(g0 + g)];
                            cfloat* xcur = y_par + static_cast<std::size_t>(2 * g) * B_sz;
                            if (meta.prev_dim > 0) {
                                const cfloat* Asub = p2_sub_.data() + meta.sub_off;
                                const cfloat* xprev = nullptr;
                                if (g > 0) {
                                    xprev = y_par + static_cast<std::size_t>(2 * (g - 1)) * B_sz;
                                } else {
                                    const int pcnt = meta.prev_dim / B;
                                    const int n_prev0 = n0 - 2 * pcnt;
                                    for (int b = 0; b < pcnt; ++b) {
                                        const int np = n_prev0 + 2 * b;
                                        for (int k = 0; k < K; ++k) {
                                            const cdouble v = get_c(z_div, m, np, k);
                                            p2_seam[static_cast<std::size_t>(b * B + k)] =
                                                cfloat(static_cast<float>(v.real()),
                                                       static_cast<float>(v.imag()));
                                        }
                                        const cdouble pv = get_pi(z_pi, m, np);
                                        p2_seam[static_cast<std::size_t>(b * B + K)] =
                                            cfloat(static_cast<float>(pv.real()),
                                                   static_cast<float>(pv.imag()));
                                    }
                                    xprev = p2_seam.data();
                                }
                                const int dp = meta.prev_dim;
                                for (int row = 0; row < meta.dim; ++row) {
                                    cfloat sum(0.0f, 0.0f);
                                    const cfloat* Arow = Asub + static_cast<std::size_t>(row) * dp;
                                    for (int p = 0; p < dp; ++p)
                                        sum += Arow[p] * xprev[p];
                                    p2_rhs[static_cast<std::size_t>(row)] = sum;
                                }
                                const cfloat* LU = p2_lu_.data() + meta.lu_off;
                                const int* piv = p2_piv_.data() + meta.piv_off;
                                lu_solve(meta.dim, LU, piv, p2_rhs.data(), p2_tmp.data());
                                for (int row = 0; row < meta.dim; ++row)
                                    xcur[row] -= p2_rhs[static_cast<std::size_t>(row)];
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
                // 3. Recover T_n and vor_n from solved D_n
                for (int k = 0; k < K; ++k) {
                    cdouble* vk = v0.data() + static_cast<std::size_t>(k) * Nm_sz;
                    cdouble* tk = t0.data() + static_cast<std::size_t>(k) * Nm_sz;
                    const double* Ck = C_gw_.data() + static_cast<std::size_t>(k) * K_sz;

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

                    solve_zonal_vor_temp_level(Nm, k, m_mat_off, m_piv_off, Lvor_lu_.data(),
                                               Lvor_piv_.data(), LT_lu_.data(), LT_piv_.data(),
                                               CTv_im_.data(), vk, tk, z_tmp.data());

                    for (int i = 0; i < Nm; ++i) {
                        set_c(z_vor, m, m + i, k, vk[i]);
                        set_c(z_T, m, m + i, k, tk[i]);
                    }
                }
            } else {
                // Solve for (D_n, pi_n) via Thomas block-tridiagonal per parity chain
                for (int parity = 0; parity < 2; ++parity) {
                    n_list.clear();
                    for (int n = n_min + parity; n <= T; n += 2)
                        n_list.push_back(n);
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
                            // Subtract T_n contribution: +lam * G * (L_T^{-1} r_T)
                            cdouble tsum(0.0, 0.0);
                            for (int q = 0; q < K; ++q) {
                                const double gkq =
                                    grid_.hydro_G[static_cast<std::size_t>(k) * K_sz + q];
                                if (gkq != 0.0) {
                                    const cdouble tq =
                                        get_c(r_T, m, n, q) / precond_temp_diag(m, n, q);
                                    tsum += gkq * tq;
                                }
                            }
                            val += lam * tsum;

                            // Subtract vor_{n-1} and vor_{n+1} contributions
                            if (cm != 0.0 && n - 1 >= n_min) {
                                const cdouble vm =
                                    get_c(r_vor, m, n - 1, k) / precond_vor_diag(m, n - 1, k);
                                val -= cm * vm;
                            }
                            if (cp != 0.0 && n + 1 <= T) {
                                const cdouble vp =
                                    get_c(r_vor, m, n + 1, k) / precond_vor_diag(m, n + 1, k);
                                val -= cp * vp;
                            }
                            if (j > 0) {
                                const cdouble* sub_k =
                                    btd_sub_.data() + static_cast<std::size_t>(bidx) * K_sz;
                                const cdouble* yprev =
                                    y_chain.data() + static_cast<std::size_t>(j - 1) * B_sz;
                                val -= sub_k[k] * yprev[k];
                            }
                            rhs[k] = val;
                        }
                        rhs[K] = get_pi(r_pi, m, n);

                        const cdouble* LU =
                            btd_lu_.data() + static_cast<std::size_t>(bidx) * B_sz * B_sz;
                        const int* piv = btd_piv_.data() + static_cast<std::size_t>(bidx) * B_sz;
                        lu_solve(B, LU, piv, rhs.data(), tmp_x.data());

                        cdouble* ycur = y_chain.data() + static_cast<std::size_t>(j) * B_sz;
                        std::copy(rhs.begin(), rhs.end(), ycur);
                    }

                    // Back substitution
                    for (int j = nlen - 2; j >= 0; --j) {
                        const int n = n_list[j];
                        const int bidx =
                            btd_idx_[static_cast<std::size_t>(grid_.complex_idx(m, n))];
                        const cdouble* sup_k =
                            btd_sup_.data() + static_cast<std::size_t>(bidx) * K_sz;
                        const cdouble* xnext =
                            y_chain.data() + static_cast<std::size_t>(j + 1) * B_sz;

                        for (int k = 0; k < K; ++k)
                            rhs[k] = sup_k[k] * xnext[k];
                        rhs[K] = cdouble(0.0, 0.0);

                        const cdouble* LU =
                            btd_lu_.data() + static_cast<std::size_t>(bidx) * B_sz * B_sz;
                        const int* piv = btd_piv_.data() + static_cast<std::size_t>(bidx) * B_sz;
                        lu_solve(B, LU, piv, rhs.data(), tmp_x.data());

                        cdouble* xcur = y_chain.data() + static_cast<std::size_t>(j) * B_sz;
                        for (int i = 0; i < B; ++i)
                            xcur[i] -= rhs[i];
                    }

                    // Scatter (D_n, pi_n) into output z
                    for (int j = 0; j < nlen; ++j) {
                        const int n = n_list[j];
                        const cdouble* xcur = y_chain.data() + static_cast<std::size_t>(j) * B_sz;
                        for (int k = 0; k < K; ++k)
                            set_c(z_div, m, n, k, xcur[k]);
                        set_pi(z_pi, m, n, xcur[K]);
                    }
                }

                // 2. Recover T_n and vor_n from solved D_n
                for (int n = n_min; n <= T; ++n) {
                    const int cidx = grid_.complex_idx(m, n);
                    const double cm = cor_minus_[cidx];
                    const double cp = cor_plus_[cidx];

                    for (int k = 0; k < K; ++k) {
                        // T_n = (r_T - C_gw * D_n) / precond_temp_diag
                        cdouble t_rhs = get_c(r_T, m, n, k);
                        const double* Ck = C_gw_.data() + static_cast<std::size_t>(k) * K_sz;
                        for (int l = 0; l < K; ++l) {
                            if (Ck[l] != 0.0) {
                                t_rhs -= Ck[l] * get_c(z_div, m, n, l);
                            }
                        }
                        set_c(z_T, m, n, k, t_rhs / precond_temp_diag(m, n, k));

                        // vor_n = (r_vor + cm * D_{n-1} + cp * D_{n+1}) / precond_vor_diag
                        cdouble v_rhs = get_c(r_vor, m, n, k);
                        if (cm != 0.0 && n - 1 >= n_min) {
                            v_rhs += cm * get_c(z_div, m, n - 1, k);
                        }
                        if (cp != 0.0 && n + 1 <= T) {
                            v_rhs += cp * get_c(z_div, m, n + 1, k);
                        }
                        set_c(z_vor, m, n, k, v_rhs / precond_vor_diag(m, n, k));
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
    const std::shared_ptr<const ImexLuCache> lu_cache = ensure_imex_lu(alpha);

    const int K = grid_.nlev;
    const int nmodes = grid_.nmodes;
    const int T = grid_.T;
    const std::size_t K_sz = static_cast<std::size_t>(K);
    const std::size_t nmodes_sz = static_cast<std::size_t>(nmodes);

    const double* r_vor = rhs;
    const double* r_div = rhs + K_sz * nmodes_sz;
    const double* r_T = rhs + (2 * K_sz) * nmodes_sz;
    const double* r_pi = rhs + (3 * K_sz) * nmodes_sz;

    double* x_vor = x_out;
    double* x_div = x_out + K_sz * nmodes_sz;
    double* x_T = x_out + (2 * K_sz) * nmodes_sz;
    double* x_pi = x_out + (3 * K_sz) * nmodes_sz;

    // n == 0 mode is purely diagonal (zero gravity-wave coupling)
    for (int k = 0; k < K; ++k) {
        const std::size_t off0 = static_cast<std::size_t>(k) * nmodes_sz;
        const double a_vor = safe_imex_denom(1.0 - alpha * safe_neg_diag(cfg_.rayleigh_vor[k]));
        const double a_div = safe_imex_denom(1.0 - alpha * safe_neg_diag(cfg_.rayleigh_div[k]));
        const double a_T = safe_imex_denom(1.0 - alpha * safe_neg_diag(cfg_.newtonian_T[k]));
        x_vor[off0] = r_vor[off0] / a_vor;
        x_div[off0] = r_div[off0] / a_div;
        x_T[off0] = r_T[off0] / a_T;
    }
    x_pi[0] = r_pi[0] / safe_imex_denom(1.0 + alpha * cfg_.pi_damping);

    if (T < 1) {
        return;
    }

    const int nthreads = omp_num_slots();
    ImexWorkspaceLease ws_lease(*this, nthreads);
    ImexWorkspace& imex_ws = ws_lease.ws;

    const std::size_t tile = static_cast<std::size_t>(kImexBatchTile);
    const std::size_t k_tile = K_sz * tile;
    const std::size_t inv_stride = imex_ws.inv_a_t_stride;
    const double* __restrict__ C = C_gw_.data();
    const double* __restrict__ dsigma = grid_.dsigma.data();
    const double* __restrict__ T0 = bs_->T0.data();
    const int* __restrict__ m_real_offset = grid_.m_real_offset.data();
    const double inv_a_pi = 1.0 / safe_imex_denom(1.0 + alpha * cfg_.pi_damping);
    const double alpha_inv_a_pi = alpha * inv_a_pi;

    const int dim = 2 * K + 1;
    const std::size_t dim_sz = static_cast<std::size_t>(dim);
    const ImexLuCache& lu_data = *lu_cache;

#pragma omp parallel num_threads(nthreads)
    {
        const std::size_t tid = static_cast<std::size_t>(omp_tid());
        double* __restrict__ rD_buf = imex_ws.buf_d.data() + tid * k_tile;
        double* __restrict__ rT_hat_buf = imex_ws.buf_t.data() + tid * k_tile;
        double* __restrict__ D_sol_buf = imex_ws.buf_aux.data() + tid * k_tile;
        double* __restrict__ rpi_hat_buf = imex_ws.buf_pi.data() + tid * tile;
        double* __restrict__ inv_a_T = imex_ws.inv_a_t.data() + tid * inv_stride;
        int* __restrict__ idx_buf = imex_ws.mode_idx.data() + tid * tile;
        std::vector<double> fb_rhs;
        std::vector<double> fb_sol;

#pragma omp for schedule(dynamic, 1)
        for (int n = T; n >= 1; --n) {
            const double hd_mom = hdiff_rate_mom_[n];
            const double hd_T = hdiff_rate_[n];
            const int total_comp = 2 * n + 1;
            const int fb_idx = lu_data.fallback_idx[static_cast<std::size_t>(n - 1)];

            if (fb_idx >= 0) {
                // Pivoted full (2K+1) x (2K+1) fallback for near/exact-pole eliminated pivots
                if (fb_rhs.size() < dim_sz * tile) {
                    fb_rhs.resize(dim_sz * tile);
                    fb_sol.resize(dim_sz * tile);
                }
                const double* __restrict__ full_LU =
                    lu_data.full_lu.data() + static_cast<std::size_t>(fb_idx) * dim_sz * dim_sz;
                const int* __restrict__ full_piv =
                    lu_data.full_piv.data() + static_cast<std::size_t>(fb_idx) * dim_sz;

                for (int pos = 0; pos < total_comp; pos += kImexBatchTile) {
                    const int B = std::min(kImexBatchTile, total_comp - pos);
                    const std::size_t B_sz = static_cast<std::size_t>(B);

                    double* __restrict__ rpi_row = fb_rhs.data() + (2 * K_sz) * B_sz;
                    for (int b = 0; b < B; ++b) {
                        const int p = pos + b;
                        const int idx = (p == 0) ? n
                                                 : (m_real_offset[(p + 1) >> 1] +
                                                    2 * (n - ((p + 1) >> 1)) + ((p - 1) & 1));
                        idx_buf[b] = idx;
                        rpi_row[b] = r_pi[idx];
                    }

                    for (int k = 0; k < K; ++k) {
                        const std::size_t ku = static_cast<std::size_t>(k);
                        const std::size_t k_off = ku * nmodes_sz;
                        const double inv_a_vor =
                            1.0 / safe_imex_denom(1.0 + alpha * (cfg_.rayleigh_vor[k] + hd_mom));
                        const double* rv_k = r_vor + k_off;
                        double* xv_k = x_vor + k_off;
                        const double* rd_k = r_div + k_off;
                        const double* rt_k = r_T + k_off;
                        double* __restrict__ rD_k = fb_rhs.data() + ku * B_sz;
                        double* __restrict__ rT_k = fb_rhs.data() + (K_sz + ku) * B_sz;
                        for (int b = 0; b < B; ++b) {
                            const int idx = idx_buf[b];
                            xv_k[idx] = inv_a_vor * rv_k[idx];
                            rD_k[b] = rd_k[idx];
                            rT_k[b] = rt_k[idx];
                        }
                    }

                    lu_solve_multi(dim, B, full_LU, full_piv, fb_rhs.data(), fb_sol.data());

                    for (int k = 0; k < K; ++k) {
                        const std::size_t ku = static_cast<std::size_t>(k);
                        const std::size_t k_off = ku * nmodes_sz;
                        const double* __restrict__ D_k = fb_sol.data() + ku * B_sz;
                        const double* __restrict__ T_k = fb_sol.data() + (K_sz + ku) * B_sz;
                        double* xd_k = x_div + k_off;
                        double* xt_k = x_T + k_off;
                        for (int b = 0; b < B; ++b) {
                            const int idx = idx_buf[b];
                            xd_k[idx] = D_k[b];
                            xt_k[idx] = T_k[b];
                        }
                    }
                    const double* __restrict__ pi_sol = fb_sol.data() + (2 * K_sz) * B_sz;
                    for (int b = 0; b < B; ++b) {
                        x_pi[idx_buf[b]] = pi_sol[b];
                    }
                }
                continue;
            }

            const double neg_alpha_lam = -alpha * grid_.lap[n]; // +alpha * n*(n+1)/a^2
            const double* __restrict__ LU =
                lu_data.lu.data() + static_cast<std::size_t>(n - 1) * K_sz * K_sz;
            const int* __restrict__ piv =
                lu_data.piv.data() + static_cast<std::size_t>(n - 1) * K_sz;

            for (int k = 0; k < K; ++k) {
                inv_a_T[k] = 1.0 / (1.0 + alpha * (cfg_.newtonian_T[k] + hd_T));
            }

            for (int pos = 0; pos < total_comp; pos += kImexBatchTile) {
                const int B = std::min(kImexBatchTile, total_comp - pos);
                const std::size_t B_sz = static_cast<std::size_t>(B);

                // Gather mode indices for this tile and scaled r_pi
                for (int b = 0; b < B; ++b) {
                    const int p = pos + b;
                    const int idx = (p == 0) ? n
                                             : (m_real_offset[(p + 1) >> 1] +
                                                2 * (n - ((p + 1) >> 1)) + ((p - 1) & 1));
                    idx_buf[b] = idx;
                    rpi_hat_buf[b] = inv_a_pi * r_pi[idx];
                }

                // Solve vorticity directly and gather r_div and scaled r_T_hat = inv_a_T * r_T
                for (int k = 0; k < K; ++k) {
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const std::size_t k_off = ku * nmodes_sz;
                    const double inv_a_vor =
                        1.0 / safe_imex_denom(1.0 + alpha * (cfg_.rayleigh_vor[k] + hd_mom));
                    const double inv_at_k = inv_a_T[k];
                    const double* rv_k = r_vor + k_off;
                    double* xv_k = x_vor + k_off;
                    const double* rd_k = r_div + k_off;
                    const double* rt_k = r_T + k_off;
                    double* __restrict__ rD_k = rD_buf + ku * B_sz;
                    double* __restrict__ rT_k = rT_hat_buf + ku * B_sz;
                    for (int b = 0; b < B; ++b) {
                        const int idx = idx_buf[b];
                        xv_k[idx] = inv_a_vor * rv_k[idx];
                        rD_k[b] = rd_k[idx];
                        rT_k[b] = inv_at_k * rt_k[idx];
                    }
                }

                // Form reduced divergence RHS:
                // rD_tilde[k, b] = rD[k, b] + neg_alpha_lam * (sum_m G[k, m]*rT_hat[m, b] +
                // r_gas*T0[k]*rpi_hat[b])
                add_hydrostatic_tile<kImexBatchTile>(grid_, B, neg_alpha_lam, T0, rpi_hat_buf,
                                                     rT_hat_buf, rD_buf);

                // Solve S_n * D_sol = rD_tilde for all B right-hand sides
                lu_solve_multi(K, B, LU, piv, rD_buf, D_sol_buf);

                // Scatter D_sol
                for (int k = 0; k < K; ++k) {
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const double* __restrict__ D_k = D_sol_buf + ku * B_sz;
                    double* xd_k = x_div + ku * nmodes_sz;
                    for (int b = 0; b < B; ++b) {
                        xd_k[idx_buf[b]] = D_k[b];
                    }
                }

                // Back-substitute T:
                // T[k, b] = rT_hat[k, b] + (alpha * inv_a_T[k]) * sum_l C_gw[k, l] * D_sol[l, b]
                for (int k = 0; k < K; ++k) {
                    const std::size_t ku = static_cast<std::size_t>(k);
                    const double alpha_inv_at = alpha * inv_a_T[k];
                    double* __restrict__ T_k = rT_hat_buf + ku * B_sz;
                    const double* __restrict__ C_row = C + ku * K_sz;
                    for (int l = 0; l < K; ++l) {
                        const double coef = alpha_inv_at * C_row[l];
                        const double* __restrict__ D_l =
                            D_sol_buf + static_cast<std::size_t>(l) * B_sz;
                        for (int b = 0; b < B; ++b) {
                            T_k[b] += coef * D_l[b];
                        }
                    }
                    double* xt_k = x_T + ku * nmodes_sz;
                    for (int b = 0; b < B; ++b) {
                        xt_k[idx_buf[b]] = T_k[b];
                    }
                }

                // Back-substitute pi:
                // pi[b] = rpi_hat[b] - (alpha * inv_a_pi) * sum_l dsigma[l] * D_sol[l, b]
                for (int l = 0; l < K; ++l) {
                    const double coef = -alpha_inv_a_pi * dsigma[l];
                    const double* __restrict__ D_l = D_sol_buf + static_cast<std::size_t>(l) * B_sz;
                    for (int b = 0; b < B; ++b) {
                        rpi_hat_buf[b] += coef * D_l[b];
                    }
                }
                for (int b = 0; b < B; ++b) {
                    x_pi[idx_buf[b]] = rpi_hat_buf[b];
                }
            }
        }
    }
}

std::size_t LinearOperator::memory_bytes() const noexcept {
    auto vbytes = [](const auto& v) {
        return v.capacity() * sizeof(typename std::decay_t<decltype(v)>::value_type);
    };
    std::size_t bytes = sizeof(*this) + vbytes(hdiff_rate_) + vbytes(hdiff_rate_mom_) +
                        vbytes(C_gw_) + vbytes(cor_minus_) + vbytes(cor_plus_) + vbytes(cor_beta_) +
                        vbytes(btd_idx_) + vbytes(btd_lu_) + vbytes(btd_piv_) + vbytes(btd_sub_) +
                        vbytes(btd_sup_) + vbytes(p2_chain_off_) + vbytes(p2_meta_) +
                        vbytes(p2_lu_) + vbytes(p2_piv_) + vbytes(p2_sub_) + vbytes(p2_sup_) +
                        vbytes(p2_seam_up_) + vbytes(zonal_mat_offset_) +
                        vbytes(zonal_piv_offset_) + vbytes(Lvor_lu_) + vbytes(Lvor_piv_) +
                        vbytes(LT_lu_) + vbytes(LT_piv_) + vbytes(CTv_im_) +
                        vbytes(schur_mat_offset_) + vbytes(schur_piv_offset_) + vbytes(schur_lu_) +
                        vbytes(schur_piv_) + vbytes(schur_row_scale_) + vbytes(schur_col_scale_);
    try {
        std::shared_ptr<const ImexLuCache> lu_cache;
        {
            std::lock_guard<std::mutex> lock(imex_lu_mutex_);
            lu_cache = imex_lu_cache_;
        }
        if (lu_cache) {
            bytes += sizeof(ImexLuCache) + vbytes(lu_cache->lu) + vbytes(lu_cache->piv) +
                     vbytes(lu_cache->fallback_idx) + vbytes(lu_cache->full_lu) +
                     vbytes(lu_cache->full_piv);
        }
        std::lock_guard<std::mutex> ws_lock(imex_ws_mutex_);
        bytes += imex_ws_pool_.capacity() * sizeof(ImexWorkspace);
        for (const auto& ws : imex_ws_pool_) {
            bytes += vbytes(ws.buf_d) + vbytes(ws.buf_t) + vbytes(ws.buf_aux) + vbytes(ws.buf_pi) +
                     vbytes(ws.inv_a_t) + vbytes(ws.mode_idx);
        }
    } catch (...) {
        // Keep memory_bytes() noexcept even if mutex lock fails
    }
    if (ws_.allocated) {
        bytes += ws_.u_p.capacity_bytes() + ws_.v_p.capacity_bytes() + ws_.vor_p.capacity_bytes() +
                 ws_.div_p.capacity_bytes() + ws_.T_p.capacity_bytes() + vbytes(ws_.dpi_p_dx) +
                 vbytes(ws_.dpi_p_dy) + ws_.Fu.capacity_bytes() + ws_.Fv.capacity_bytes() +
                 ws_.T_flux_x.capacity_bytes() + ws_.T_flux_y.capacity_bytes() +
                 ws_.bs_u.capacity_bytes() + ws_.bs_v.capacity_bytes() +
                 ws_.bs_abs_vor.capacity_bytes() + ws_.bs_div.capacity_bytes() +
                 ws_.bs_T.capacity_bytes() + ws_.bs_omega_over_p.capacity_bytes() +
                 ws_.bs_sigdot_half_tb.capacity_bytes() + vbytes(ws_.dpi_dt_grid) +
                 vbytes(ws_.ke_spec) + vbytes(ws_.t_div_spec) + vbytes(ws_.A_p) + vbytes(ws_.DA_p) +
                 vbytes(ws_.sigdot_p_tb) + vbytes(ws_.omega_p);
    }
    try {
        std::lock_guard<std::mutex> lock(precond_ws_pool_mutex_);
        bytes += vbytes(precond_ws_pool_);
        for (const auto& ws_ptr : precond_ws_pool_) {
            if (!ws_ptr || !ws_ptr->allocated) continue;
            bytes += sizeof(PrecondWorkspace) + vbytes(ws_ptr->threads);
            for (const auto& tws : ws_ptr->threads) {
                bytes += vbytes(tws.y_chain) + vbytes(tws.tmp_x) + vbytes(tws.rhs) +
                         vbytes(tws.n_list) + vbytes(tws.p2_y) + vbytes(tws.p2_rhs) +
                         vbytes(tws.p2_tmp) + vbytes(tws.p2_seam) + vbytes(tws.v0) +
                         vbytes(tws.t0) + vbytes(tws.z_tmp) + vbytes(tws.srhs_d) +
                         vbytes(tws.srhs) + vbytes(tws.stmp);
            }
        }
    } catch (...) {
        // Ignore mutex error to preserve noexcept guarantee
    }
    return bytes;
}

} // namespace openlbm
