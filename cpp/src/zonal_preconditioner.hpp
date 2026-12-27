#ifndef OPENLBM_ZONAL_PRECONDITIONER_HPP
#define OPENLBM_ZONAL_PRECONDITIONER_HPP

#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>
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

    /** Tile-major packed 3D basic-state fields read during preconditioner construction. */
    struct BasicStateView {
        const double* packed = nullptr; // [ntiles][K][7][tile_size], ordered by grid.top_to_bot
        std::size_t ntiles = 0;
        std::size_t n2d = 0;
        std::size_t tile_size = 0;
        const std::vector<double>& T0; // [K]
    };

    struct CutoffChangePlan;
    struct CutoffChangePlanDeleter {
        void operator()(CutoffChangePlan* p) const noexcept;
    };
    using CutoffChangePlanPtr = std::unique_ptr<CutoffChangePlan, CutoffChangePlanDeleter>;

    ZonalPreconditioner(const Grid& grid, const SpectralTransform& spec, const Config& cfg,
                        const BasicStateView& bs, const Couplings& op, int schur_cutoff);

    /**
     * Phase 1 (fallible staging) of a cutoff-only budget switch for the same basic state:
     * stages BuildInput, BuildScratch, and a new unpublished ZonalPreconditioner sharing
     * immutable level tables (with uninitialized cutoff_mat_) without mutating *this or
     * touching physical pages of the new cutoff_mat_.
     */
    CutoffChangePlanPtr prepare_cutoff_change(const SpectralTransform& spec, const Config& cfg,
                                              const BasicStateView& bs, const Couplings& op,
                                              int schur_cutoff) const;

    /**
     * Phase 2 (no-throw, zero-allocation): populates the staged ZonalPreconditioner's
     * cutoff_mat_ in parallel (keeping shared immutable level tables intact) and publishes
     * it as an immutable shared_ptr<const ZonalPreconditioner>. Callers should drop their
     * reference to the replaced ZonalPreconditioner before calling finish_cutoff_change()
     * so old and new cutoff_mat_ buffers do not coexist in RSS when unshared.
     */
    static std::shared_ptr<const ZonalPreconditioner>
    finish_cutoff_change(CutoffChangePlanPtr plan) noexcept;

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

private:
    struct CutoffStageTag {};
    struct BuildInput;
    struct BuildScratch;
    struct DenseScratchPool;
    struct LevelTables;

    ZonalPreconditioner(CutoffStageTag, const Grid& grid,
                        std::shared_ptr<const LevelTables> level_tables, int schur_cutoff);

    // Uninitialized buffer for large tables and transient dense scratch written by
    // build_wavenumber(). Avoids single-threaded zero-fill, enables OpenMP parallel first-touch,
    // and maps large allocations directly via anonymous mmap on POSIX so releasing them returns
    // pages to the OS immediately rather than pinning holes in the glibc brk heap.
    template <typename T> struct UninitBuffer {
        static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
        using value_type = T;
        T* ptr = nullptr;
        std::size_t count = 0;

        UninitBuffer() = default;
        ~UninitBuffer() { reset(); }
        UninitBuffer(const UninitBuffer&) = delete;
        UninitBuffer& operator=(const UninitBuffer&) = delete;
        UninitBuffer(UninitBuffer&& other) noexcept : ptr(other.ptr), count(other.count) {
            other.ptr = nullptr;
            other.count = 0;
        }
        UninitBuffer& operator=(UninitBuffer&& other) noexcept {
            if (this != &other) {
                reset();
                ptr = other.ptr;
                count = other.count;
                other.ptr = nullptr;
                other.count = 0;
            }
            return *this;
        }

        void allocate(std::size_t n);
        void reset() noexcept;
        void swap(UninitBuffer& other) noexcept {
            std::swap(ptr, other.ptr);
            std::swap(count, other.count);
        }
        T* data() noexcept { return ptr; }
        const T* data() const noexcept { return ptr; }
        T& operator[](std::size_t i) noexcept { return ptr[i]; }
        const T& operator[](std::size_t i) const noexcept { return ptr[i]; }
        std::size_t size() const noexcept { return count; }
        std::size_t capacity() const noexcept { return count; }
    };
    using UninitFloatBuffer = UninitBuffer<float>;

    void build_zonal_profiles(const SpectralTransform& spec, BuildInput& in) const;
    template <typename Visit>
    static void for_each_tail_block(int T, int B, int n_schur, Visit&& visit);
    static void layout_cutoff_mat_into(int T, int B, int n_schur, std::size_t schur_floats,
                                       std::vector<int>& tail_offset, std::vector<TailBlock>& tail,
                                       UninitFloatBuffer& cutoff_mat);
    static void init_build_scratch(std::vector<BuildScratch>& scratch, DenseScratchPool& dense_pool,
                                   int K, int B, int T, int n_schur);
    void run_build_loop(const BuildInput& in, SpectralTransform::TeamScratchLease& lease,
                        std::vector<BuildScratch>& scratch, DenseScratchPool& dense_pool,
                        LevelTables* writable_levels) noexcept;
    void build_wavenumber(int m, const BuildInput& in, BuildScratch& sc,
                          DenseScratchPool& dense_pool, LevelTables* writable_levels) noexcept;

    const Grid& grid_;
    int K_ = 0;
    int B_ = 0; // K + 1
    int T_ = 0;
    int n_schur_ = 0;

    // Cutoff-independent couplings and per-(m, level) tables shared immutably across
    // cutoff-only budget switches.
    std::shared_ptr<const LevelTables> level_tables_;

    // Equilibrated dense (div, pi) Schur complement per m and tail groups of chain (m, parity)
    // packed contiguously into a single cutoff-dependent buffer (Schur LU at [0, schur_total),
    // tail blocks at [schur_total, total)) so budget transitions allocate and release all cutoff
    // matrices in one block without fragmenting the heap.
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
