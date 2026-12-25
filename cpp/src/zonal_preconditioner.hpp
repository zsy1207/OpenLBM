#ifndef OPENLBM_ZONAL_PRECONDITIONER_HPP
#define OPENLBM_ZONAL_PRECONDITIONER_HPP

#include <cstddef>
#include <memory>
#include <vector>

#include "openlbm/grid.hpp"
#include "openlbm/spectral.hpp"
#include "openlbm/state.hpp"

namespace openlbm::detail {

/**
 * Approximate inverse of the steady operator linearized about the zonal-mean basic state,
 * for zonal wavenumbers m >= 1 (each m decouples).
 *
 * For every (m, level) the vorticity and temperature equations keep zonal-mean advection,
 * the meridional gradients of absolute vorticity and temperature, and damping, and are
 * inverted exactly. Eliminating them leaves a dense Schur complement for (div, pi):
 *   - total wavenumbers n <= schur_cutoff() are solved with a dense LU per m;
 *   - the remaining tail n > schur_cutoff() keeps couplings |n - n'| <= 4 of equal parity
 *     as a block-tridiagonal system that is eliminated into the dense block.
 *
 * All tables are stored in single precision; the operator is only a preconditioner.
 * Thread safety: apply() is const and safe for concurrent callers with separate scratch.
 */
class ZonalPreconditioner {
public:
    /** Couplings of the linear operator, owned by LinearOperator. */
    struct Couplings {
        const std::vector<double>& hdiff_rate;     // temperature [T + 1]
        const std::vector<double>& hdiff_rate_mom; // vorticity and divergence [T + 1]
        const std::vector<double>& C_gw;           // [K * K]
        const std::vector<double>& cor_minus;      // [ncomplex]
        const std::vector<double>& cor_plus;       // [ncomplex]
        const std::vector<double>& cor_beta;       // [ncomplex]
    };

    /** Strided 3D basic-state fields read during preconditioner construction. */
    struct BasicStateView {
        const double* u = nullptr;       // [K * level_stride]
        const double* abs_vor = nullptr; // [K * level_stride]
        const double* T = nullptr;       // [K * level_stride]
        std::size_t level_stride = 0;
        const std::vector<double>& T0; // [K]
    };

    struct RebuildPlan;
    struct RebuildPlanDeleter {
        void operator()(RebuildPlan* p) const noexcept;
    };
    using RebuildPlanPtr = std::unique_ptr<RebuildPlan, RebuildPlanDeleter>;

    ZonalPreconditioner(const Grid& grid, const SpectralTransform& spec, const Config& cfg,
                        const BasicStateView& bs, const Couplings& op, int schur_cutoff);

    /**
     * Phase 1 (fallible staging) of a two-phase rebuild: allocates BuildInput, BuildScratch,
     * and any resized cutoff-dependent tables without mutating *this.
     *
     * Always computes double-precision zonal profiles and level intermediates so the rebuilt
     * Schur and tail tables are bit-identical to a fresh ZonalPreconditioner at the same state
     * and cutoff. When write_level_tables is false (budget-only cutoff change on the same basic
     * state), skips overwriting C_gw_, vor_inv_, temp_inv_, and vor_to_temp_ in place.
     */
    RebuildPlanPtr prepare_rebuild(const SpectralTransform& spec, const Config& cfg,
                                   const BasicStateView& bs, const Couplings& op, int schur_cutoff,
                                   bool write_level_tables) const;

    /**
     * Phase 2 (no-throw, zero-allocation commit): swaps any resized tables from plan and
     * overwrites persistent tables in place.
     */
    void commit_rebuild(RebuildPlanPtr plan) noexcept;

    /** Heap memory of the tables for a given cutoff in 0..T. */
    static std::size_t table_bytes(const Grid& grid, int schur_cutoff) noexcept;

    /** Largest cutoff in 0..max_cutoff whose tables fit into max_bytes, -1 if none does. */
    static int cutoff_for_budget(const Grid& grid, int max_cutoff, std::size_t max_bytes) noexcept;

    /** Number of floats of the scratch buffer passed to apply() for a given cutoff. */
    static std::size_t scratch_size_for(const Grid& grid, int schur_cutoff) noexcept;

    int schur_cutoff() const noexcept { return n_schur_; }

    /** Number of floats of the scratch buffer passed to apply(). */
    std::size_t scratch_size() const noexcept;

    /** Solve for the modes (m, n = m..T) of the state r into z, 1 <= m <= T. */
    void apply(int m, const double* r, double* z, float* scratch) const noexcept;

    std::size_t memory_bytes() const noexcept;

private:
    // One group of up to two consecutive same-parity modes of the tail (dim = modes * (K + 1)),
    // ordered from the smallest n. prev is the group (or, for the first one, the dense block)
    // with smaller n, next the group with larger n.
    struct TailBlock {
        int n0 = 0;            // smallest n of the group (step 2)
        int count = 0;         // modes in this group (1 or 2)
        int prev_count = 0;    // modes coupled below
        int next_count = 0;    // modes coupled above
        std::size_t inv = 0;   // B^{-1}                  [dim x dim]
        std::size_t upper = 0; // coupling to next group  [dim x next_dim]
        std::size_t lower = 0; // B^{-1} * coupling below [dim x prev_dim]
        std::size_t seam = 0;  // coupling dense -> first group [prev_dim x dim], first group only
    };
    struct BuildInput;
    struct BuildScratch;

    // Uninitialized heap buffer for large tables written in parallel by build_wavenumber().
    // Avoids single-threaded zero-fill and enables OpenMP parallel first-touch.
    struct UninitFloatBuffer {
        using value_type = float;
        std::unique_ptr<float[]> ptr;
        std::size_t count = 0;

        void allocate(std::size_t n) {
            ptr.reset(n > 0 ? new float[n] : nullptr);
            count = n;
        }
        void reset() noexcept {
            ptr.reset();
            count = 0;
        }
        void swap(UninitFloatBuffer& other) noexcept {
            ptr.swap(other.ptr);
            std::swap(count, other.count);
        }
        float* data() noexcept { return ptr.get(); }
        const float* data() const noexcept { return ptr.get(); }
        float& operator[](std::size_t i) noexcept { return ptr[i]; }
        const float& operator[](std::size_t i) const noexcept { return ptr[i]; }
        std::size_t size() const noexcept { return count; }
        std::size_t capacity() const noexcept { return count; }
    };

    void build_zonal_profiles(const SpectralTransform& spec, BuildInput& in) const;
    template <typename Visit>
    static void for_each_tail_block(int T, int B, int n_schur, Visit&& visit);
    static void layout_cutoff_mat_into(int T, int B, int n_schur, std::size_t schur_floats,
                                       std::vector<int>& tail_offset, std::vector<TailBlock>& tail,
                                       UninitFloatBuffer& cutoff_mat);
    void build_wavenumber(int m, const BuildInput& in, BuildScratch& sc,
                          bool write_level_tables) noexcept;
    void solve_vor_temp(int m, const float* vor_rhs, const float* temp_rhs, float* vor, float* temp,
                        float* tmp) const noexcept;

    const Grid& grid_;
    int K_ = 0;
    int B_ = 0; // K + 1
    int T_ = 0;
    int n_schur_ = 0;

    // Couplings in single precision, by complex mode index and level pair
    std::vector<float> lap_, cor_minus_, cor_plus_, hydro_G_, C_gw_;

    // Per (m, level): L_vor^{-1}, L_T^{-1} (split complex) and Im of the vor -> T coupling
    std::vector<std::size_t> level_offset_; // per m, in units of ld * Nm floats
    UninitFloatBuffer vor_inv_, temp_inv_, vor_to_temp_;

    // Equilibrated dense (div, pi) Schur complement per m and tail groups of chain (m, parity)
    // packed contiguously into a single cutoff-dependent buffer (Schur LU at [0, schur_total),
    // tail blocks at [schur_total, total)) so budget transitions release all cutoff matrices in
    // one allocation/deallocation without fragmenting the heap.
    std::vector<std::size_t> schur_offset_; // per m, floats
    std::vector<std::size_t> scale_offset_; // per m, elements
    std::vector<float> schur_row_, schur_col_;
    std::vector<int> schur_perm_;

    // Tail groups of chain (m, parity) at [tail_offset_[2 (m - 1) + parity], next)
    std::vector<int> tail_offset_;
    std::vector<TailBlock> tail_;
    UninitFloatBuffer cutoff_mat_;
};

} // namespace openlbm::detail

#endif // OPENLBM_ZONAL_PRECONDITIONER_HPP
