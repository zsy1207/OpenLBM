#ifndef OPENLBM_SPECTRAL_HPP
#define OPENLBM_SPECTRAL_HPP

#include <array>
#include <atomic>
#include <complex>
#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>

#include "openlbm/grid.hpp"

namespace openlbm {

/**
 * High-performance spherical harmonic transform engine:
 *  - Precomputed Stockham mixed-radix (radix-4/2) auto-sort FFT (power-of-2 nlon)
 *  - Hemisphere-folded Gauss-Legendre transforms (2x FLOP reduction)
 *  - Contiguous [mode][nh] table layout for NEON / AVX SIMD vectorization
 *  - Batched multi-field Legendre transforms for LinearOperator Phases 1 & 3
 *  - OpenMP parallelization across vertical levels (thread-local scratch buffers)
 */
class SpectralTransform {
public:
    explicit SpectralTransform(const Grid& grid);

    // 2D scalar transforms:
    //   grid[nlat * nlon] <-> spec[nmodes]
    void g2s_2d(const double* grid_in, double* spec_out) const;
    void s2g_2d(const double* spec_in, double* grid_out) const;

    // 3D scalar transforms (OpenMP parallel across k = 0..nlev-1):
    //   grid[nlev * nlat * nlon] <-> spec[nlev * nmodes]
    void g2s_3d(const double* grid_in, double* spec_out) const;
    void s2g_3d(const double* spec_in, double* grid_out) const;

    // 2D horizontal gradient on the sphere from spectral scalar field f_spec[nmodes]:
    //   df_dx[nlat * nlon] = (1 / (a cos phi)) df/dlambda
    //   df_dy[nlat * nlon] = (1 / a) df/dphi
    void grad_2d(const double* f_spec, double* df_dx, double* df_dy) const;

    // 2D vector synthesis: spectral (vor, div)[nmodes] -> grid (u, v)[nlat * nlon]
    void vordiv_to_uv_2d(
        const double* vor_spec,
        const double* div_spec,
        double* u_grid,
        double* v_grid
    ) const;

    // 3D vector synthesis (OpenMP parallel across levels)
    void vordiv_to_uv_3d(
        const double* vor_spec,
        const double* div_spec,
        double* u_grid,
        double* v_grid
    ) const;

    // 2D vector analysis: grid vector (A, B)[nlat * nlon] -> spectral curl and div [nmodes]:
    //   curl_spec = k . (nabla x (A, B)) = (1/(a cos phi)) [dB/dlambda - d(A cos phi)/dphi]
    //   div_spec  = nabla . (A, B)       = (1/(a cos phi)) [dA/dlambda + d(B cos phi)/dphi]
    // Either curl_spec or div_spec may be nullptr if not needed.
    void curl_div_2d(
        const double* A_grid,
        const double* B_grid,
        double* curl_spec,
        double* div_spec
    ) const;

    // 2D/3D (u, v) -> (vor, div) convenience wrappers
    void uv_to_vordiv_2d(
        const double* u_grid,
        const double* v_grid,
        double* vor_spec,
        double* div_spec
    ) const {
        curl_div_2d(u_grid, v_grid, vor_spec, div_spec);
    }

    void uv_to_vordiv_3d(
        const double* u_grid,
        const double* v_grid,
        double* vor_spec,
        double* div_spec
    ) const;

    // Compute zonal-mean spectral projection matrix for zonal wavenumber m (0 <= m <= T):
    //   M_out[i * Nm + j] = sum_{lat} (0.5 * w_lat) * P_{m+i}^m(mu) * g_lat[lat] * P_{m+j}^m(mu)
    // where Nm = T - m + 1. M_out must have size Nm * Nm.
    void zonal_projection_matrix(int m, const double* g_lat, double* M_out) const;

    // Batched Phase 1 inverse SHT for a single vertical level (used by LinearOperator::apply):
    //   (vor_spec, div_spec, T_spec) -> (u_grid, v_grid, vor_grid, div_grid, T_grid)
    void apply_phase1_2d(
        const double* vor_spec,
        const double* div_spec,
        const double* T_spec,
        double* u_grid,
        double* v_grid,
        double* vor_grid,
        double* div_grid,
        double* T_grid
    ) const;

    // Batched Phase 3 forward SHT for a single vertical level (used by LinearOperator::apply):
    //   (Fu, Fv, KE_p, T_flux_x, T_flux_y, T_src) -> (y_vor, y_div, ke_spec, y_T)
    //   where y_T = g2s(T_src) - div(T_flux_x, T_flux_y) is fused directly into the transform.
    void apply_phase3_2d(
        const double* Fu_grid,
        const double* Fv_grid,
        const double* KE_grid,
        const double* T_flux_x_grid,
        const double* T_flux_y_grid,
        const double* T_src_grid,
        double* y_vor_spec,
        double* y_div_spec,
        double* ke_spec,
        double* y_T_spec
    ) const;

    // Approximate heap memory footprint in bytes
    std::size_t memory_bytes() const noexcept;

private:
    const Grid& grid_;
    int T_ = 0;
    int nlat_ = 0;
    int nh_ = 0;      // nlat / 2 (Northern Hemisphere latitudes)
    int nlon_ = 0;
    int log2_nlon_ = 0;

    // Precomputed Stockham mixed-radix (radix-4 / radix-2) FFT stage descriptors and
    // contiguous per-stage forward twiddle arrays for SIMD auto-vectorization
    struct FftStage {
        int radix = 4;             // 4 or 2
        int s = 1;                 // sub-DFT length before this stage
        int m = 1;                 // N / (radix * s)
        std::size_t tw_offset = 0; // start offset in stage_tw_re_ / stage_tw_im_
    };
    std::vector<FftStage> fft_stages_;
    std::vector<double> stage_tw_re_;
    std::vector<double> stage_tw_im_;

    // Precomputed Northern Hemisphere Legendre tables (mu > 0, jh = 0..nh-1, jn = nlat-1-jh):
    // For each m = 0..T:
    //   even modes: n = m, m+2, ... <= T  (count = n_even[m])
    //   odd  modes: n = m+1, m+3, ... <= T (count = n_odd[m])
    // Stored contiguously as [mode_index * nh + jh] for unit-stride SIMD over jh!
    std::vector<int> even_offset_;  // length T + 2 (in units of modes)
    std::vector<int> odd_offset_;   // length T + 2 (in units of modes)
    std::vector<int> even_count_;   // length T + 1
    std::vector<int> odd_count_;    // length T + 1

    std::vector<double> P_even_;    // [total_even * nh]: P_n^m(mu_jn)
    std::vector<double> P_odd_;     // [total_odd  * nh]: P_n^m(mu_jn)
    std::vector<double> H_even_;    // [total_even * nh]: (1-mu^2) dP_n^m/dmu (mu_jn)
    std::vector<double> H_odd_;     // [total_odd  * nh]: (1-mu^2) dP_n^m/dmu (mu_jn)

    // Precomputed NH quadrature weights and geometric factors (length nh)
    std::vector<double> w_half_nh_;    // 0.5 * weights[jn]
    std::vector<double> w_vec_nh_;     // 0.5 * weights[jn] / (a * cos(lat[jn]))
    std::vector<double> coslat_nh_;    // cos(lat[jn])
    std::vector<double> inv_cos_nh_;   // 1 / cos(lat[jn])
    std::vector<double> inv_a_cos_nh_; // 1 / (a * cos(lat[jn]))
    std::vector<double> inv_cos2_nh_;  // 1 / cos^2(lat[jn])

    // Lazily allocated per-thread scratch buffers (zero heap allocations in hot loops;
    // slots are only allocated for worker threads that actually execute transforms,
    // and batched multi-field buffers C/D/E are only allocated when batched transforms run).
    struct ThreadScratch {
        std::vector<double> sA_re, sA_im, aA_re, aA_im;  // [(T+1) * nh]
        std::vector<double> sB_re, sB_im, aB_re, aB_im;  // [(T+1) * nh]
        std::vector<double> sC_re, sC_im, aC_re, aC_im;  // [(T+1) * nh] (batched only)
        std::vector<double> sD_re, sD_im, aD_re, aD_im;  // [(T+1) * nh] (batched only)
        std::vector<double> sE_re, sE_im, aE_re, aE_im;  // [(T+1) * nh] (batched only)
        std::vector<double> tmp_re, tmp_im;              // [nlon]
        std::vector<double> fft_work_re, fft_work_im;    // [nlon] Stockham ping-pong buffer
        std::atomic<bool> batched_ready{false};
    };
    static constexpr std::size_t kFastScratchSlots = 256;
    mutable std::array<std::atomic<ThreadScratch*>, kFastScratchSlots> fast_scratch_{};
    mutable std::vector<ThreadScratch*> overflow_scratch_;
    mutable std::vector<std::unique_ptr<ThreadScratch>> owned_scratch_;
    mutable std::mutex scratch_mutex_;

    void init_scratch_base(ThreadScratch& sc) const;
    void init_scratch_batched(ThreadScratch& sc) const;
    ThreadScratch& get_scratch(bool need_batched = false) const;

    // Paired NH+SH real Stockham FFTs (2x fewer FFTs than single-row complex FFT,
    // natural-order inputs and outputs with no bit-reversal permutation)
    void fft_forward_pair(const double* in_n, const double* in_s,
                          double* out_re, double* out_im,
                          double* work_re, double* work_im) const noexcept;
    void fft_inverse_pair(double* in_re, double* in_im,
                          double* work_re, double* work_im,
                          double* out_n, double* out_s) const noexcept;
};

}  // namespace openlbm

#endif  // OPENLBM_SPECTRAL_HPP
