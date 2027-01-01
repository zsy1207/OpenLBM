#ifndef OPENLBM_KERNEL_NAMESPACE
#define OPENLBM_KERNEL_NAMESPACE baseline
#endif

#include "baseline_isa_guard.hpp"

#include "damping_floor.hpp"
#include "ordered_kernels.hpp"
#include "pivoted_lu.hpp"
#include "time_step.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH) && defined(__AVX2__) && !defined(_MSC_VER)
#include <immintrin.h>
#endif

// These recurrences use the rounding of the portable time-step and BTD
// logic. Keep contractions disabled in the AVX2 build of this file. The
// spectral and Schur kernels they call retain their own FMA policies.
namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE {
namespace {
using detail::RestImexFactors;
using detail::RestSlice;
using detail::rk4_update;
using Complex = std::complex<double>;

// For a resting basic state, every order m evolves independently. Pack B/2
// orders together using [degree][field/level][Re, Im, ...]. The unused imaginary
// part of m=0 and triangular padding (m>n) never reach the public state.
struct OrderSweep : detail::RestOrderBlock {
    template <class Fn> void for_each_mode(Fn visit) const noexcept {
        const auto& grid = op.physics.grid;
        for (int r = 0; r < rows; ++r) {
            const int n = grid.T - rows + 1 + r;
            const int live = std::min(width, 2 * (n - m0 + 1));
            for (int b = 0; b < live; ++b) {
                const int m = m0 + b / 2;
                if (m == 0 && b == 1) continue;
                const int base = grid.real_idx(m, n) + (b & 1);
                visit(r, b, base, grid.complex_idx(m, n));
            }
        }
    }

    // Each stage reads only adjacent degrees from the previous stage. Pipeline
    // the four stages one row apart, keeping the two neighbouring rows live.
    // The weighted sum follows RK4's original left-to-right addition order.
    template <bool Forced, class Apply>
    void rk4(double* state, double* tmp, const double* f, double dt, int nsteps,
             Apply apply) const noexcept {
        double* sum = tmp + 9 * stride;
        double* tend = sum + 4 * stride;
        auto stage = [&]<int S>(int r) {
            const int slot = r % 3;
            double* x = state + r * stride;
            if constexpr (S == 0) {
                apply(r, x, -stride, stride, tend);
            } else {
                const double* prev = tmp + ((S - 1) * 3 + slot) * stride;
                apply(r, prev, slot == 0 ? 2 * stride : -stride, slot == 2 ? -2 * stride : stride,
                      tend);
            }
            double* acc = sum + (r % 4) * stride;
            double* next = S == 3 ? x : tmp + (S * 3 + slot) * stride;
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (int i = 0; i < stride; ++i) {
                const double v = Forced ? tend[i] + f[r * stride + i] : tend[i];
                next[i] = rk4_update<S>(x[i], v, dt, acc[i]);
            }
        };
        for (int step = 0; step < nsteps; ++step) {
            for (int r = 0; r < rows + 3; ++r) {
                if (r < rows) stage.template operator()<0>(r);
                if (r >= 1 && r < rows + 1) stage.template operator()<1>(r - 1);
                if (r >= 2 && r < rows + 2) stage.template operator()<2>(r - 2);
                if (r >= 3) stage.template operator()<3>(r - 3);
            }
        }
    }

    template <bool Forced, class Apply>
    void imex(double* state, double* rhs, const double* f, double dt, int nsteps,
              const RestImexFactors& factors, Apply apply) const noexcept {
        const int first_n = op.physics.grid.T - rows + 1;
        const double half = factors.alpha;
        double* pred = rhs + rows * stride;
        double* lx = pred + 3 * stride;
        double* tend = lx + 2 * stride;
        double* work = tend + stride;
        // The first two predictors are independent. Thereafter pair the
        // pending correction for r-2 with the predictor for r. That old row
        // is no longer needed by any predictor. Each correction consumes the
        // three predicted neighbours before the oldest slot is reused.
        detail::RestOrderSolve jobs[2];
        auto prepare_corrector = [&](int r, int job) {
            const int off = r * stride;
            const int slot = r % 3;
            const double* yp = pred + slot * stride;
            const double* prev = lx + (r % 2) * stride;
            apply(r, yp, slot == 0 ? 2 * stride : -stride, slot == 2 ? -2 * stride : stride, tend);
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
            for (int i = 0; i < stride; ++i) {
                const int j = off + i;
                const double h = yp[i] - rhs[j];
                const double t = state[j] + half * (prev[i] + tend[i]);
                rhs[j] = (Forced ? t + dt * f[j] : t) - h;
            }
            jobs[job] = {first_n + r, rhs + off, state + off};
        };
        auto solve = [&](int count) {
            solve_rest_orders_impl(factors, width, m0, jobs, count, work);
        };
        for (int step = 0; step < nsteps; ++step) {
            for (int r = 0; r < rows; ++r) {
                const int off = r * stride;
                double* l = lx + (r % 2) * stride;
                apply(r, state + off, -stride, stride, l);
#if defined(_OPENMP) && !defined(_MSC_VER)
#pragma omp simd
#endif
                for (int i = 0; i < stride; ++i) {
                    const int j = off + i;
                    const double h = step == 0 ? rhs[j] : state[j] - rhs[j];
                    rhs[j] = state[j] + dt * (Forced ? l[i] + f[j] : l[i]) - h;
                }
                if (r == 0) {
                    jobs[0] = {first_n, rhs, pred};
                    continue;
                }
                jobs[1] = {first_n + r, rhs + off, pred + (r % 3) * stride};
                solve(2);
                prepare_corrector(r - 1, 0);
            }
            // A single-row block needs its predictor before its corrector.
            if (rows == 1) solve(1);
            const int last = rows == 1 ? 0 : 1;
            prepare_corrector(rows - 1, last);
            solve(last + 1);
        }
    }

    // The old step evaluates L at each stage before adding forcing. In
    // a single-ISA FMA build those two operations would otherwise contract.
    // In the dispatched builds this file uses the portable step's rounding.
#if !defined(OPENLBM_ENABLE_AVX2_DISPATCH) && (defined(__FMA__) || defined(__ARM_FEATURE_FMA))
    static constexpr bool kFusedStep = true;
#else
    static constexpr bool kFusedStep = false;
#endif
    static double mean_product(double damping, double value) noexcept {
        if constexpr (kFusedStep) {
            volatile double result = damping * value;
            return result;
        }
        return damping * value;
    }

    // Degree zero has no Coriolis neighbours. Advance its fields together
    // before packing the shortest order block, reusing its private scratch.
    // Even a one-row block has room for at least 9 * stride doubles.
    template <bool Forced>
    void advance_mean(double* scratch, const double* forcing, const double* initial_gw, double dt,
                      int nsteps, bool use_rk4) const noexcept {
        const auto& grid = op.physics.grid;
        const auto& cfg = op.physics.cfg;
        const int K = grid.nlev;
        const double half = 0.5 * dt;
        double* OPENLBM_RESTRICT state = scratch;
        double* OPENLBM_RESTRICT source = scratch + fields;
        double* OPENLBM_RESTRICT damping = scratch + 2 * fields;
        double* OPENLBM_RESTRICT denom = scratch + 3 * fields;
        double* OPENLBM_RESTRICT h = scratch + 4 * fields;
        for (int j = 0; j < fields; ++j) {
            const int i = j * grid.nmodes;
            state[j] = op.x[i];
            if constexpr (Forced) source[j] = forcing[i];
            if (!use_rk4) h[j] = initial_gw ? half * initial_gw[i] : 0.0;
        }
        for (int k = 0; k < K; ++k) {
            const double rv = detail::safe_neg_diag(cfg.rayleigh_vor[k]);
            const double rd = detail::safe_neg_diag(cfg.rayleigh_div[k]);
            damping[k] = rv;
            damping[K + k] = rd;
            damping[2 * K + k] = -cfg.newtonian_T[k];
            if (!use_rk4) {
                denom[k] = detail::safe_imex_denom(1.0 - half * rv);
                denom[K + k] = detail::safe_imex_denom(1.0 - half * rd);
                // Only L0 applies the diagonal floor to temperature.
                denom[2 * K + k] =
                    detail::safe_imex_denom(1.0 - half * detail::safe_neg_diag(cfg.newtonian_T[k]));
            }
        }
        damping[3 * K] = -cfg.pi_damping;
        if (use_rk4) {
            for (int step = 0; step < nsteps; ++step) {
#if defined(_OPENMP) && !defined(_MSC_VER) && defined(OPENLBM_ENABLE_AVX2_DISPATCH)
#pragma omp simd
#endif
                for (int j = 0; j < fields; ++j) {
                    const double z = state[j];
                    auto tendency = [&](double v) {
                        const double l = mean_product(damping[j], v);
                        return Forced ? l + source[j] : l;
                    };
                    double sum = 0.0;
                    const double a = rk4_update<0>(z, tendency(z), dt, sum);
                    const double b = rk4_update<1>(z, tendency(a), dt, sum);
                    const double c = rk4_update<2>(z, tendency(b), dt, sum);
                    state[j] = rk4_update<3>(z, tendency(c), dt, sum);
                }
            }
        } else {
            denom[3 * K] = detail::safe_imex_denom(1.0 + half * cfg.pi_damping);
            for (int step = 0; step < nsteps; ++step) {
#if defined(_OPENMP) && !defined(_MSC_VER) && defined(OPENLBM_ENABLE_AVX2_DISPATCH)
#pragma omp simd
#endif
                for (int j = 0; j < fields; ++j) {
                    const double z = state[j];
                    const double l = mean_product(damping[j], z);
                    const double rhs = z + dt * (Forced ? l + source[j] : l) - h[j];
                    const double pred = rhs / denom[j];
                    double t = z + half * (l + mean_product(damping[j], pred));
                    if constexpr (Forced) {
                        // Preserve the original fused addition even if dt*source
                        // could be hoisted out of the time loop.
                        if constexpr (kFusedStep)
                            t = std::fma(dt, source[j], t);
                        else
                            t += dt * source[j];
                    }
                    const double corrected = t - (pred - rhs);
                    state[j] = corrected / denom[j];
                    h[j] = state[j] - corrected;
                }
            }
        }
        for (int j = 0; j < fields; ++j)
            op.y[j * grid.nmodes] = state[j];
    }

    template <bool Forced>
    void advance(double* scratch, const double* forcing, const double* initial_gw, double dt,
                 int nsteps, const RestImexFactors* factors) const noexcept {
        const Grid& grid = op.physics.grid;
        if (m0 + width / 2 > grid.T)
            advance_mean<Forced>(scratch, forcing, initial_gw, dt, nsteps, !factors);
        const int count = rows * stride;
        double* state = scratch;
        double* rhs = state + count;
        double* coeff = state + workspace_rows(factors) * stride;
        double* f = coeff + rows * 3 * width;
        std::fill_n(state, factors ? 2 * count : count, 0.0);
        std::fill_n(coeff, 3 * width * rows + (Forced ? count : 0), 0.0);
        const double half = dt * 0.5;

        for_each_mode([&](int r, int b, int base, int mode) {
            double* c = coeff + r * 3 * width + b;
            c[0] = (b % 2 == 0) ? -op.cor_beta[mode] : op.cor_beta[mode];
            c[width] = op.cor_minus[mode];
            c[2 * width] = op.cor_plus[mode];
            for (int j = 0; j < fields; ++j) {
                const int src = j * grid.nmodes + base;
                const int dst = r * stride + j * width + b;
                state[dst] = op.x[src];
                if constexpr (Forced) f[dst] = forcing[src];
                if (factors && initial_gw) rhs[dst] = half * initial_gw[src];
            }
        });

        const int first_n = grid.T - rows + 1;
        auto apply = [&](int r, const double* src, int lo, int hi, double* dst) {
            const double* c = coeff + r * 3 * width;
            const int n = first_n + r;
            const RestSlice tile{m0,
                                 width,
                                 width,
                                 r ? lo : 0,
                                 r + 1 < rows ? hi : 0,
                                 c,
                                 c + width,
                                 c + 2 * width,
                                 grid.lap.data() + n,
                                 op.hdiff_rate_mom + n,
                                 op.hdiff_rate + n,
                                 src,
                                 dst,
                                 levels};
            apply_rest_orders_impl(op.physics, tile);
        };

        if (factors) {
            imex<Forced>(state, scratch + count, f, dt, nsteps, *factors, apply);
        } else {
            rk4<Forced>(state, scratch + count, f, dt, nsteps, apply);
        }
        for_each_mode([&](int r, int b, int base, int) {
            for (int j = 0; j < fields; ++j)
                op.y[j * grid.nmodes + base] = state[r * stride + j * width + b];
        });
    }
};
} // namespace

void advance_rest_impl(const detail::RestOrderBlock& block, double* scratch, const double* forcing,
                       const double* initial_gw, double dt, int nsteps,
                       const detail::RestImexFactors* factors) noexcept {
    const OrderSweep sweep{block};
    if (forcing)
        sweep.advance<true>(scratch, forcing, initial_gw, dt, nsteps, factors);
    else
        sweep.advance<false>(scratch, nullptr, initial_gw, dt, nsteps, factors);
}

#if defined(_MSC_VER) && defined(OPENLBM_ENABLE_AVX2_DISPATCH) && defined(__AVX2__)
// MSVC emits out-of-line complex arithmetic helpers in .text$mn even
// under code_seg. Its BTD solver already uses the scalar complex path.
// Keep a single copy in the baseline object so that no code built with
// /arch:AVX2 can escape .lbmavx2. The order sweep above remains dispatched.
void factor_btd_impl(int K, Complex* block, int* piv, const detail::BtdPrevious& prev,
                     const Complex* sub, double* scratch) noexcept {
    baseline::factor_btd_impl(K, block, piv, prev, sub, scratch);
}

void solve_btd_blocks_impl(int n, int count, const Complex* lu, const int* piv, const Complex* rhs,
                           Complex* out) noexcept {
    baseline::solve_btd_blocks_impl(n, count, lu, piv, rhs, out);
}
#else
namespace {
// With K levels, B=K+1. The pressure row and column of the two off-diagonal
// blocks vanish. Solve B_prev * W = diag(sup) in independent column tiles,
// then subtract diag(sub) * W from the current diagonal block. Only the
// last tile may contain padding. All reductions keep increasing j order.
template <int Width>
void subtract_columns(int K, int start, const detail::BtdPrevious& prev,
                      const Complex* OPENLBM_RESTRICT sub, Complex* OPENLBM_RESTRICT block,
                      double* OPENLBM_RESTRICT scratch) noexcept {
    const int B = K + 1;
    constexpr int stride = 2 * Width;
    auto solve_row = [&]<bool Upper>(int i) {
        double* wr = scratch + i * stride;
        double* wi = wr + Width;
        alignas(32) double real[Width], imag[Width];
        if constexpr (Upper) {
            std::copy_n(wr, Width, real);
            std::copy_n(wi, Width, imag);
        } else {
            std::fill_n(real, Width, 0.);
            std::fill_n(imag, Width, 0.);
            const int p = prev.piv[i];
            const int col = p - start;
            if (col >= 0 && col < Width && p < K) {
                real[col] = prev.sup[p].real();
                imag[col] = prev.sup[p].imag();
            }
        }
        const Complex* row = prev.lu + i * B;
        for (int j = Upper ? i + 1 : 0; j < (Upper ? B : i); ++j) {
            const double* x = scratch + j * stride;
            const double* y = x + Width;
            const double a = row[j].real(), b = row[j].imag();
            for (int l = 0; l < Width; ++l) {
                real[l] -= a * x[l] - b * y[l];
                imag[l] -= a * y[l] + b * x[l];
            }
        }
        if constexpr (Upper) {
            for (int l = 0; l < Width; ++l) {
                const auto q = Complex(real[l], imag[l]) / row[i];
                wr[l] = q.real();
                wi[l] = q.imag();
            }
        } else {
            std::copy_n(real, Width, wr);
            std::copy_n(imag, Width, wi);
        }
    };
    for (int i = 0; i < B; ++i)
        solve_row.template operator()<false>(i);
    for (int i = K; i >= 0; --i)
        solve_row.template operator()<true>(i);

    for (int i = 0; i < K; ++i) {
        const double* x = scratch + i * stride;
        const double* y = x + Width;
        const auto a = sub[i];
        auto* dest = block + i * B + start;
        for (int l = 0; l < std::min(Width, K - start); ++l)
            dest[l] -= a * Complex(x[l], y[l]);
    }
}
} // namespace

void factor_btd_impl(int K, Complex* block, int* piv, const detail::BtdPrevious& prev,
                     const Complex* sub, double* scratch) noexcept {
    if (prev.lu) {
        constexpr int width = detail::kBtdColumns;
        for (int l = 0; l < K; l += width) {
            if (K - l <= 8)
                subtract_columns<8>(K, l, prev, sub, block, scratch);
            else if (K - l <= 12)
                subtract_columns<12>(K, l, prev, sub, block, scratch);
            else
                subtract_columns<width>(K, l, prev, sub, block, scratch);
        }
    }
    detail::lu_factor(K + 1, block, piv);
}

// Two adjacent degrees belong to different parity chains. Apply their
// independent pivot permutations before sharing each elimination step.
namespace {
struct SingleBlock {
    using Value = Complex;
    static Value load(const Complex* p, std::size_t) noexcept { return *p; }
    static void store(Complex* p, int, Value v) noexcept { *p = v; }
    static Value permute(const Complex* rhs, const int* piv, int) noexcept { return rhs[*piv]; }
    static Value subtract(Value y, Value a, Value v) noexcept { return y - a * v; }
    static Value divide(Value y, const Complex* d, std::size_t) noexcept { return y / *d; }
};

#if defined(OPENLBM_ENABLE_AVX2_DISPATCH) && defined(__AVX2__) && !defined(_MSC_VER)
struct BlockPair {
    using Value = __m256d;
    static Value join(const Complex* a, const Complex* b) noexcept {
        const auto lo = _mm_loadu_pd(reinterpret_cast<const double*>(a));
        const auto hi = _mm_loadu_pd(reinterpret_cast<const double*>(b));
        return _mm256_insertf128_pd(_mm256_castpd128_pd256(lo), hi, 1);
    }
    static Value load(const Complex* p, std::size_t stride) noexcept { return join(p, p + stride); }
    static void store(Complex* p, int stride, Value v) noexcept {
        _mm_storeu_pd(reinterpret_cast<double*>(p), _mm256_castpd256_pd128(v));
        _mm_storeu_pd(reinterpret_cast<double*>(p + stride), _mm256_extractf128_pd(v, 1));
    }
    static Value permute(const Complex* rhs, const int* piv, int n) noexcept {
        return join(rhs + piv[0], rhs + n + piv[n]);
    }
    static Value swap_parts(Value v) noexcept { return _mm256_permute_pd(v, 5); }
    static Value multiply(Value a, Value v) noexcept {
        const auto re = _mm256_movedup_pd(v);
        const auto im = _mm256_permute_pd(v, 15);
        return _mm256_addsub_pd(_mm256_mul_pd(a, re), _mm256_mul_pd(swap_parts(a), im));
    }
    static Value subtract(Value y, Value a, Value v) noexcept {
        return _mm256_sub_pd(y, multiply(a, v));
    }
    static Value divide(Value y, const Complex* d, std::size_t stride) noexcept {
#if defined(__GNUC__) && !defined(__clang__)
        // GCC's -fcx-limited-range implements y / d as y * conj(d) / norm(d).
        // Divide once per component, without a rounded reciprocal.
        const auto den = load(d, stride);
        const auto squares = _mm256_mul_pd(den, den);
        const auto conjugate = _mm256_xor_pd(den, _mm256_setr_pd(0., -0., 0., -0.));
        return _mm256_div_pd(multiply(y, conjugate), _mm256_add_pd(squares, swap_parts(squares)));
#else
        Complex z[2];
        store(z, 1, y);
        z[0] /= d[0];
        z[1] /= d[stride];
        return load(z, 1);
#endif
    }
};
#endif

template <class Block, int Rows>
void solve_blocks(int n, const Complex* OPENLBM_RESTRICT lu, const int* OPENLBM_RESTRICT piv,
                  const Complex* OPENLBM_RESTRICT rhs, Complex* OPENLBM_RESTRICT x) noexcept {
    using Value = typename Block::Value;
    const std::size_t nn = static_cast<std::size_t>(n) * n;
    auto matrix = [&](int i, int j) { return Block::load(lu + i * n + j, nn); };
    auto get = [&](int j) { return Block::load(x + j, n); };
    auto start = [&](int i) { return Block::permute(rhs, piv + i, n); };

    // Accumulate the common prefix for several lower rows, then finish
    // the small triangle. Each row still visits increasing j.
    int first = 0;
    for (; first + Rows <= n; first += Rows) {
        Value y[Rows];
        for (int i = 0; i < Rows; ++i)
            y[i] = start(first + i);
        for (int j = 0; j < first; ++j) {
            const Value v = get(j);
            for (int i = 0; i < Rows; ++i)
                y[i] = Block::subtract(y[i], matrix(first + i, j), v);
        }
        for (int i = 0; i < Rows; ++i) {
            for (int j = 0; j < i; ++j)
                y[i] = Block::subtract(y[i], matrix(first + i, first + j), y[j]);
            Block::store(x + first + i, n, y[i]);
        }
    }
    for (int i = first; i < n; ++i) {
        Value y = start(i);
        for (int j = 0; j < i; ++j)
            y = Block::subtract(y, matrix(i, j), get(j));
        Block::store(x + i, n, y);
    }

    // The first term in each upper row uses the answer just computed.
    Value previous{};
    for (int i = n - 1; i >= 0; --i) {
        Value y = get(i);
        if (i + 1 < n) y = Block::subtract(y, matrix(i, i + 1), previous);
        for (int j = i + 2; j < n; ++j)
            y = Block::subtract(y, matrix(i, j), get(j));
        previous = Block::divide(y, lu + i * n + i, nn);
        Block::store(x + i, n, previous);
    }
}
} // namespace

void solve_btd_blocks_impl(int n, int count, const Complex* lu, const int* piv, const Complex* rhs,
                           Complex* out) noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH) && defined(__AVX2__) && !defined(_MSC_VER)
    if (count == 2) {
#if defined(__clang__)
        constexpr int rows = 2;
#else
        constexpr int rows = 4;
#endif
        solve_blocks<BlockPair, rows>(n, lu, piv, rhs, out);
        return;
    }
#endif
    for (int i = 0; i < count; ++i)
        solve_blocks<SingleBlock, 4>(n, lu + i * n * n, piv + i * n, rhs + i * n, out + i * n);
}

#endif

} // namespace openlbm::kernels::OPENLBM_KERNEL_NAMESPACE
