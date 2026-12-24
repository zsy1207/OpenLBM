#ifndef OPENLBM_SPECTRAL_HPP
#define OPENLBM_SPECTRAL_HPP

#include <cstddef>
#include <vector>

#include "openlbm/grid.hpp"

namespace openlbm {

/**
 * High-performance spherical harmonic transform engine:
 *  - Precomputed radix-2 Cooley-Tukey FFT (power-of-2 nlon)
 *  - Hemisphere-folded Gauss-Legendre transforms (2x FLOP reduction)
 *  - Contiguous [mode][nh] table layout for NEON / AVX SIMD vectorization
 *  - OpenMP parallelization across vertical levels (thread-local scratch buffers)
 */
class SpectralTransform {
public:
    explicit SpectralTransform(const Grid& grid);

    // Level-batched panel widths (bounded to avoid SIMD register spilling)
    static constexpr int kVectorBatch = 4;
    static constexpr int kScalarBatch = 8;

    // 2D scalar transforms:
    //   grid[nlat * nlon] <-> spec[nmodes]
    void g2s_2d(const double* grid_in, double* spec_out) const;
    void s2g_2d(const double* spec_in, double* grid_out) const;

    // Level-batched scalar transforms (single-threaded over `nlev` contiguous levels):
    //   grid[nlev * nlat * nlon] <-> spec[nlev * nmodes]
    void g2s_batch(const double* grid_in, double* spec_out, int nlev) const;
    void s2g_batch(const double* spec_in, double* grid_out, int nlev) const;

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

    // Level-batched vector synthesis (single-threaded over `nlev` contiguous levels)
    void vordiv_to_uv_batch(
        const double* vor_spec,
        const double* div_spec,
        double* u_grid,
        double* v_grid,
        int nlev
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

    // Level-batched vector analysis (single-threaded over `nlev` contiguous levels).
    // Either curl_spec or div_spec may be nullptr if not needed.
    void curl_div_batch(
        const double* A_grid,
        const double* B_grid,
        double* curl_spec,
        double* div_spec,
        int nlev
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

    // Approximate heap memory footprint in bytes
    std::size_t memory_bytes() const noexcept;

    // Ensure at least `nthreads` per-thread scratch slots are preallocated so
    // OpenMP parallel regions perform zero heap allocations.
    void ensure_scratch_capacity(int nthreads) const;

private:
    const Grid& grid_;
    int T_ = 0;
    int nlat_ = 0;
    int nh_ = 0;      // nlat / 2 (Northern Hemisphere latitudes)
    int nlon_ = 0;

    // Precomputed FFT tables (radix-2)
    std::vector<int> bitrev_;
    std::vector<double> twiddle_re_;  // length nlon / 2: cos(-2*pi*k/nlon)
    std::vector<double> twiddle_im_;  // length nlon / 2: sin(-2*pi*k/nlon)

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
    std::vector<double> inv_a_cos_nh_; // 1 / (a * cos(lat[jn]))

    // Preallocated per-thread scratch buffers (zero heap allocations in hot loops).
    // sA_*, aA_*, sB_*, aB_* each hold kVectorBatch * (T+1) * nh doubles:
    //   - 2D methods use slot 0
    //   - vector batched methods store field A in sA_*/aA_* and field B in sB_*/aB_* (up to 4 levels)
    //   - scalar batched methods store levels 0..3 in sA_*/aA_* and levels 4..7 in sB_*/aB_* (up to 8 levels)
    struct ThreadScratch {
        std::vector<double> sA_re, sA_im, aA_re, aA_im;  // [kVectorBatch * (T+1) * nh]
        std::vector<double> sB_re, sB_im, aB_re, aB_im;  // [kVectorBatch * (T+1) * nh]
        std::vector<double> tmp_re, tmp_im;              // [nlon]
        std::vector<double> g_sym, g_asym;               // [nh]
        std::vector<double> c_pack;                      // [8 * ((T+2)/2) * kVectorBatch]
    };
    mutable std::vector<ThreadScratch> scratch_;

    void init_scratch(ThreadScratch& sc) const;
    ThreadScratch& get_scratch(ThreadScratch& fallback) const;

    // Paired NH+SH real FFTs (2x fewer FFTs than single-row complex FFT)
    template <bool Inverse>
    void fft_radix2_butterflies(double* tmp_re, double* tmp_im) const noexcept;
    void fft_forward_pair(const double* in_n, const double* in_s,
                          double* tmp_re, double* tmp_im) const noexcept;
    void fft_inverse_pair(double* tmp_re, double* tmp_im,
                          double* out_n, double* out_s) const noexcept;
    void fft_forward_row(int jh, double w, const double* grid_in,
                         double* tr, double* ti,
                         double* s_re, double* s_im,
                         double* a_re, double* a_im) const noexcept;
    template <bool Scaled>
    void fft_inverse_row(int jh, double scale,
                         const double* s_re, const double* s_im,
                         const double* a_re, const double* a_im,
                         double* tr, double* ti,
                         double* grid_out) const noexcept;
};

}  // namespace openlbm

#endif  // OPENLBM_SPECTRAL_HPP
