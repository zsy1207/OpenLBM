#ifndef OPENLBM_SPECTRAL_HPP
#define OPENLBM_SPECTRAL_HPP

#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>

#include "openlbm/export.hpp"
#include "openlbm/grid.hpp"
#include "openlbm/portability.hpp"

namespace openlbm {

/**
 * High-performance spherical harmonic transform engine:
 *  - Batched Stockham auto-sort mixed radix-4 / radix-2 FFT (power-of-2 nlon)
 *  - Hemisphere-folded Gauss-Legendre transforms (2x FLOP reduction)
 *  - Contiguous [mode][nh] table layout for NEON / AVX SIMD vectorization
 *  - Level-batched Legendre transforms for LinearOperator Phases 1 & 3
 *  - OpenMP parallelization across vertical levels (pool-leased per-worker scratch buffers)
 */
class SpectralTransform {
public:
    // Level-batched scratch panel widths (bounded to keep per-worker ThreadScratch compact;
    // internal batched kernels tile NH latitudes into 2 strips when executing 5-level panels)
    static constexpr int kVectorBatch = 4;
    static constexpr int kScalarBatch = 8;

    OPENLBM_API explicit SpectralTransform(const Grid& grid, int num_threads = 0);
    OPENLBM_API SpectralTransform(const SpectralTransform& other);
    OPENLBM_API SpectralTransform(SpectralTransform&& other) noexcept;
    SpectralTransform& operator=(const SpectralTransform&) = delete;
    SpectralTransform& operator=(SpectralTransform&&) = delete;
    OPENLBM_API ~SpectralTransform();

    // 2D scalar transforms:
    //   grid[nlat * nlon] <-> spec[nmodes]
    OPENLBM_API void g2s_2d(const double* grid_in, double* spec_out) const;
    OPENLBM_API void s2g_2d(const double* spec_in, double* grid_out) const;

    // Level-batched scalar transforms (single-threaded over `nlev` contiguous levels):
    //   grid[nlev * grid_stride] <-> spec[nlev * nmodes]
    //   If grid_stride == 0, defaults to nlat * nlon.
    OPENLBM_API void g2s_batch(const double* grid_in, double* spec_out, int nlev,
                               std::size_t grid_stride = 0) const;
    OPENLBM_API void s2g_batch(const double* spec_in, double* grid_out, int nlev,
                               std::size_t grid_stride = 0) const;

    // Multi-field level-batched scalar transforms (single-threaded over `nfields` fields,
    // each having `nlev` contiguous levels):
    //   grid_fields[f][k * grid_stride] <-> spec_fields[f][k * nmodes]
    //   Packs (field, level) slices into shared scalar panels to reuse Legendre tables.
    //   If grid_stride == 0, defaults to nlat * nlon.
    OPENLBM_API void g2s_multi_batch(const double* const* grid_fields, double* const* spec_fields,
                                     int nfields, int nlev, std::size_t grid_stride = 0) const;
    OPENLBM_API void s2g_multi_batch(const double* const* spec_fields, double* const* grid_fields,
                                     int nfields, int nlev, std::size_t grid_stride = 0) const;
    OPENLBM_API void g2s_batch_multi(const double* const* grid_in, double* const* spec_out,
                                     int nfields, int nlev, std::size_t grid_stride = 0) const;
    OPENLBM_API void s2g_batch_multi(const double* const* spec_in, double* const* grid_out,
                                     int nfields, int nlev, std::size_t grid_stride = 0) const;

    // 3D scalar transforms (OpenMP parallel across k = 0..nlev-1):
    //   grid[nlev * nlat * nlon] <-> spec[nlev * nmodes]
    OPENLBM_API void g2s_3d(const double* grid_in, double* spec_out) const;
    OPENLBM_API void s2g_3d(const double* spec_in, double* grid_out) const;

    // 2D horizontal gradient on the sphere from spectral scalar field f_spec[nmodes]:
    //   df_dx[nlat * nlon] = (1 / (a cos phi)) df/dlambda
    //   df_dy[nlat * nlon] = (1 / a) df/dphi
    OPENLBM_API void grad_2d(const double* f_spec, double* df_dx, double* df_dy) const;

    // 2D vector synthesis: spectral (vor, div)[nmodes] -> grid (u, v)[nlat * nlon]
    OPENLBM_API void vordiv_to_uv_2d(const double* vor_spec, const double* div_spec, double* u_grid,
                                     double* v_grid) const;

    // Level-batched vector synthesis (single-threaded over `nlev` contiguous levels):
    //   If grid_stride == 0, defaults to nlat * nlon.
    OPENLBM_API void vordiv_to_uv_batch(const double* vor_spec, const double* div_spec,
                                        double* u_grid, double* v_grid, int nlev,
                                        std::size_t grid_stride = 0) const;

    // 3D vector synthesis (OpenMP parallel across levels)
    OPENLBM_API void vordiv_to_uv_3d(const double* vor_spec, const double* div_spec, double* u_grid,
                                     double* v_grid) const;

    // 2D vector analysis: grid vector (A, B)[nlat * nlon] -> spectral curl and div [nmodes]:
    //   curl_spec = k . (nabla x (A, B)) = (1/(a cos phi)) [dB/dlambda - d(A cos phi)/dphi]
    //   div_spec  = nabla . (A, B)       = (1/(a cos phi)) [dA/dlambda + d(B cos phi)/dphi]
    // Either curl_spec or div_spec may be nullptr if not needed.
    OPENLBM_API void curl_div_2d(const double* A_grid, const double* B_grid, double* curl_spec,
                                 double* div_spec) const;

    // Level-batched vector analysis (single-threaded over `nlev` contiguous levels).
    // Either curl_spec or div_spec may be nullptr if not needed.
    // If grid_stride == 0, defaults to nlat * nlon.
    OPENLBM_API void curl_div_batch(const double* A_grid, const double* B_grid, double* curl_spec,
                                    double* div_spec, int nlev, std::size_t grid_stride = 0) const;

    // 2D/3D (u, v) -> (vor, div) convenience wrappers
    void uv_to_vordiv_2d(const double* u_grid, const double* v_grid, double* vor_spec,
                         double* div_spec) const {
        curl_div_2d(u_grid, v_grid, vor_spec, div_spec);
    }

    OPENLBM_API void uv_to_vordiv_3d(const double* u_grid, const double* v_grid, double* vor_spec,
                                     double* div_spec) const;

    // Compute zonal-mean spectral projection matrix for zonal wavenumber m (0 <= m <= T):
    //   M_out[i * Nm + j] = sum_{lat} (0.5 * w_lat) * P_{m+i}^m(mu) * g_lat[lat] * P_{m+j}^m(mu)
    // where Nm = T - m + 1. M_out must have size Nm * Nm.
    OPENLBM_API void zonal_projection_matrix(int m, const double* g_lat, double* M_out) const;

    // Approximate heap memory footprint in bytes
    OPENLBM_API std::size_t memory_bytes() const noexcept;

    // Pre-allocate at least `num_threads` per-worker scratch slots in the pool.
    OPENLBM_API void ensure_scratch_capacity(int num_threads) const;

    // Configured per-instance thread count (0 = OpenMP default).
    int num_threads() const noexcept { return num_threads_; }

    // Determine the active OpenMP team size for a parallel region with `work_items`
    // independent iterations (pass 0 to query the full active team size) and an optional
    // per-handle `requested_threads` budget (0 = OpenMP default).
    OPENLBM_API static int active_team_size(int work_items = 0, int requested_threads = 0) noexcept;

    struct ThreadScratch;

    // RAII checkout of disjoint per-worker scratch buffers reserved on the calling thread
    // before entering an OpenMP parallel region. Prevents heap allocations/exceptions inside
    // OpenMP workers and eliminates cross-team scratch aliasing when concurrent callers
    // share a const SpectralTransform instance.
    class TeamScratchLease {
    public:
        TeamScratchLease() = default;
        OPENLBM_API TeamScratchLease(const SpectralTransform& spec, int num_slots);
        OPENLBM_API ~TeamScratchLease() noexcept;
        TeamScratchLease(const TeamScratchLease&) = delete;
        TeamScratchLease& operator=(const TeamScratchLease&) = delete;
        OPENLBM_API TeamScratchLease(TeamScratchLease&& other) noexcept;
        OPENLBM_API TeamScratchLease& operator=(TeamScratchLease&& other) noexcept;

        int num_slots() const noexcept { return static_cast<int>(num_slots_); }

    private:
        friend class SpectralTransform;
        friend class ScopedWorkerScratch;
        static constexpr std::size_t kInlineSlots = 64;
        void release() noexcept;
        ThreadScratch& for_current_thread() const noexcept;
        ThreadScratch** slot_data() noexcept {
            return heap_slots_.empty() ? inline_slots_ : heap_slots_.data();
        }
        ThreadScratch* const* slot_data() const noexcept {
            return heap_slots_.empty() ? inline_slots_ : heap_slots_.data();
        }

        const SpectralTransform* spec_ = nullptr;
        std::size_t num_slots_ = 0;
        ThreadScratch* inline_slots_[kInlineSlots] = {};
        std::vector<ThreadScratch*> heap_slots_;
    };

    // Binds a worker thread inside an OpenMP parallel region to its pre-reserved slot
    // from a TeamScratchLease so 2D transform calls require zero allocations or locks.
    class ScopedWorkerScratch {
    public:
        OPENLBM_API explicit ScopedWorkerScratch(const TeamScratchLease& lease) noexcept;
        OPENLBM_API ~ScopedWorkerScratch() noexcept;
        ScopedWorkerScratch(const ScopedWorkerScratch&) = delete;
        ScopedWorkerScratch& operator=(const ScopedWorkerScratch&) = delete;

    private:
        const SpectralTransform* prev_spec_ = nullptr;
        ThreadScratch* prev_scratch_ = nullptr;
    };

private:
    const Grid& grid_;
    int T_ = 0;
    int nlat_ = 0;
    int nh_ = 0; // nlat / 2 (Northern Hemisphere latitudes)
    int nlon_ = 0;
    int num_threads_ = 0;

    static constexpr int kFftBatch = 4;

    // Precomputed stage-packed unit-stride twiddle tables for Stockham radix-4 / radix-2 FFT.
    // Stage s=1 (radix-4) is twiddle-free. For each radix-4 stage s >= 4 (4*s <= nlon),
    // packs (W_{4s}^k, W_{4s}^{2k}, W_{4s}^{3k}) contiguously for k = 0..s-1.
    // For odd log2(nlon), appends the final radix-2 stage (s = nlon/2) with W_N^k for k = 0..s-1.
    std::vector<double> stage_tw_re_;
    std::vector<double> stage_tw_im_;

    // Precomputed Northern Hemisphere Legendre tables (mu > 0, jh = 0..nh-1, jn = nlat-1-jh):
    // For each m = 0..T:
    //   even modes: n = m, m+2, ... <= T  (count = n_even[m])
    //   odd  modes: n = m+1, m+3, ... <= T (count = n_odd[m])
    // Stored contiguously as [mode_index * nh + jh] for unit-stride SIMD over jh!
    std::vector<int> even_offset_; // length T + 2 (in units of modes)
    std::vector<int> odd_offset_;  // length T + 2 (in units of modes)
    std::vector<int> even_count_;  // length T + 1
    std::vector<int> odd_count_;   // length T + 1

    std::vector<double> P_even_; // [total_even * nh]: P_n^m(mu_jn)
    std::vector<double> P_odd_;  // [total_odd  * nh]: P_n^m(mu_jn)
    std::vector<double> H_even_; // [total_even * nh]: (1-mu^2) dP_n^m/dmu (mu_jn)
    std::vector<double> H_odd_;  // [total_odd  * nh]: (1-mu^2) dP_n^m/dmu (mu_jn)

    // Precomputed NH quadrature weights and geometric factors (length nh)
    std::vector<double> w_half_nh_;    // 0.5 * weights[jn]
    std::vector<double> w_vec_nh_;     // 0.5 * weights[jn] / (a * cos(lat[jn]))
    std::vector<double> inv_a_cos_nh_; // 1 / (a * cos(lat[jn]))

    // Lazily allocated pool of reusable per-worker scratch buffers (zero heap allocations
    // inside OpenMP worker loops; slots are reserved on the calling thread before parallel
    // regions).
    mutable std::vector<std::unique_ptr<ThreadScratch>> owned_scratch_;
    mutable std::vector<ThreadScratch*> free_scratch_;
    mutable std::mutex scratch_mutex_;

    void init_scratch(ThreadScratch& sc) const;

    // Noexcept 2D and level-batched transform implementations operating on a caller-supplied
    // ThreadScratch
    void g2s_2d_impl(const double* grid_in, double* spec_out, ThreadScratch& sc) const noexcept;
    void s2g_2d_impl(const double* spec_in, double* grid_out, ThreadScratch& sc) const noexcept;
    void g2s_batch_impl(const double* grid_in, double* spec_out, int nlev, std::size_t grid_stride,
                        ThreadScratch& sc) const noexcept;
    void s2g_batch_impl(const double* spec_in, double* grid_out, int nlev, std::size_t grid_stride,
                        ThreadScratch& sc) const noexcept;
    void g2s_multi_batch_impl(const double* const* grid_fields, double* const* spec_fields,
                              int nfields, int nlev, std::size_t grid_stride,
                              ThreadScratch& sc) const noexcept;
    void s2g_multi_batch_impl(const double* const* spec_fields, double* const* grid_fields,
                              int nfields, int nlev, std::size_t grid_stride,
                              ThreadScratch& sc) const noexcept;
    void grad_2d_impl(const double* f_spec, double* df_dx, double* df_dy,
                      ThreadScratch& sc) const noexcept;
    void vordiv_to_uv_2d_impl(const double* vor_spec, const double* div_spec, double* u_grid,
                              double* v_grid, ThreadScratch& sc) const noexcept;
    void vordiv_to_uv_batch_impl(const double* vor_spec, const double* div_spec, double* u_grid,
                                 double* v_grid, int nlev, std::size_t grid_stride,
                                 ThreadScratch& sc) const noexcept;
    void curl_div_2d_impl(const double* A_grid, const double* B_grid, double* curl_spec,
                          double* div_spec, ThreadScratch& sc) const noexcept;
    void curl_div_batch_impl(const double* A_grid, const double* B_grid, double* curl_spec,
                             double* div_spec, int nlev, std::size_t grid_stride,
                             ThreadScratch& sc) const noexcept;
    void zonal_projection_matrix_impl(int m, const double* g_lat, double* M_out,
                                      ThreadScratch& sc) const noexcept;

    // Batched Stockham auto-sort mixed radix-4 / radix-2 FFT helpers across hemisphere pairs
    template <bool Inverse, int B>
    void fft_stockham_from_s4(double* in_re, double* in_im, double* alt_re, double* alt_im,
                              double*& out_re, double*& out_im) const noexcept;

    template <int B>
    void fft_forward_batch(int jh0, int buf_jh0, int buf_nh, const double* weights, double inv_n,
                           const double* grid_in, ThreadScratch& sc, double* s_re, double* s_im,
                           double* a_re, double* a_im) const noexcept;

    void fft_forward_grid_strip(int jh_begin, int jh_len, const double* grid_in,
                                const double* weights, double inv_n, ThreadScratch& sc,
                                double* s_re, double* s_im, double* a_re,
                                double* a_im) const noexcept;

    void fft_forward_grid(const double* grid_in, const double* weights, double inv_n,
                          ThreadScratch& sc, double* s_re, double* s_im, double* a_re,
                          double* a_im) const noexcept;

    template <bool Scaled, int B>
    void fft_inverse_batch(int jh0, int buf_jh0, int buf_nh, const double* scale,
                           const double* s_re, const double* s_im, const double* a_re,
                           const double* a_im, ThreadScratch& sc, double* grid_out) const noexcept;

    template <bool Scaled>
    void fft_inverse_grid_strip(int jh_begin, int jh_len, const double* scale, const double* s_re,
                                const double* s_im, const double* a_re, const double* a_im,
                                ThreadScratch& sc, double* grid_out) const noexcept;

    template <bool Scaled>
    void fft_inverse_grid(const double* scale, const double* s_re, const double* s_im,
                          const double* a_re, const double* a_im, ThreadScratch& sc,
                          double* grid_out) const noexcept;
};

} // namespace openlbm

#endif // OPENLBM_SPECTRAL_HPP
