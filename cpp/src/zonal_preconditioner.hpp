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

    /** Whether OPENLBM_SCHUR_PRECISION selects compact FP16 Schur storage (default: true). */
    static bool use_fp16_schur_precision() noexcept;

    /** Heap memory of the tables for a given cutoff in 0..T. */
    static std::size_t table_bytes(const Grid& grid, int schur_cutoff) noexcept;
    static std::size_t table_bytes(const Grid& grid, int schur_cutoff, bool use_fp16) noexcept;

    /** Largest cutoff in 0..max_cutoff whose tables fit into max_bytes, -1 if none does. */
    static int cutoff_for_budget(const Grid& grid, int max_cutoff, std::size_t max_bytes) noexcept;

    /** Number of floats of the scratch buffer passed to apply() for a given cutoff. */
    static std::size_t scratch_size_for(const Grid& grid, int schur_cutoff) noexcept;

    int schur_cutoff() const noexcept { return n_schur_; }
    bool uses_fp16_schur() const noexcept { return use_fp16_schur_; }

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
    struct LevelTables;

    ZonalPreconditioner(CutoffStageTag, const Grid& grid,
                        std::shared_ptr<const LevelTables> level_tables, int schur_cutoff,
                        bool use_fp16_schur);

    // Uninitialized buffer for large tables written in parallel by build_wavenumber().
    // Avoids single-threaded zero-fill, enables OpenMP parallel first-touch, and maps large
    // allocations directly via anonymous mmap on POSIX so releasing them returns pages to the OS
    // immediately rather than pinning holes in the glibc brk heap.
    struct UninitFloatBuffer {
        using value_type = float;
        float* ptr = nullptr;
        std::size_t count = 0;

        UninitFloatBuffer() = default;
        ~UninitFloatBuffer() { reset(); }
        UninitFloatBuffer(const UninitFloatBuffer&) = delete;
        UninitFloatBuffer& operator=(const UninitFloatBuffer&) = delete;
        UninitFloatBuffer(UninitFloatBuffer&& other) noexcept : ptr(other.ptr), count(other.count) {
            other.ptr = nullptr;
            other.count = 0;
        }
        UninitFloatBuffer& operator=(UninitFloatBuffer&& other) noexcept {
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
        void swap(UninitFloatBuffer& other) noexcept {
            std::swap(ptr, other.ptr);
            std::swap(count, other.count);
        }
        float* data() noexcept { return ptr; }
        const float* data() const noexcept { return ptr; }
        float& operator[](std::size_t i) noexcept { return ptr[i]; }
        const float& operator[](std::size_t i) const noexcept { return ptr[i]; }
        std::size_t size() const noexcept { return count; }
        std::size_t capacity() const noexcept { return count; }
    };

    // Byte-addressed uninitialized buffer for cutoff_mat_ (holding compact mixed-precision
    // FP16/FP32 Schur LU factors followed by FP32 tail blocks in a single allocation).
    struct UninitByteBuffer {
        using value_type = unsigned char;
        unsigned char* ptr = nullptr;
        std::size_t count = 0;

        UninitByteBuffer() = default;
        ~UninitByteBuffer() { reset(); }
        UninitByteBuffer(const UninitByteBuffer&) = delete;
        UninitByteBuffer& operator=(const UninitByteBuffer&) = delete;
        UninitByteBuffer(UninitByteBuffer&& other) noexcept : ptr(other.ptr), count(other.count) {
            other.ptr = nullptr;
            other.count = 0;
        }
        UninitByteBuffer& operator=(UninitByteBuffer&& other) noexcept {
            if (this != &other) {
                reset();
                ptr = other.ptr;
                count = other.count;
                other.ptr = nullptr;
                other.count = 0;
            }
            return *this;
        }

        void allocate(std::size_t bytes);
        void reset() noexcept;
        unsigned char* data() noexcept { return ptr; }
        const unsigned char* data() const noexcept { return ptr; }
        std::size_t size() const noexcept { return count; }
        std::size_t capacity() const noexcept { return count; }
    };

    void build_zonal_profiles(const SpectralTransform& spec, BuildInput& in) const;
    template <typename Visit>
    static void for_each_tail_block(int T, int B, int n_schur, Visit&& visit);
    static void layout_cutoff_mat_into(int T, int B, int n_schur, std::size_t schur_bytes,
                                       std::vector<int>& tail_offset, std::vector<TailBlock>& tail,
                                       UninitByteBuffer& cutoff_mat);
    static void init_build_scratch(std::vector<BuildScratch>& scratch, int K, int B, int T,
                                   int n_schur, bool use_fp16_schur);
    void run_build_loop(const BuildInput& in, SpectralTransform::TeamScratchLease& lease,
                        std::vector<BuildScratch>& scratch, LevelTables* writable_levels) noexcept;
    void build_wavenumber(int m, const BuildInput& in, BuildScratch& sc,
                          LevelTables* writable_levels) noexcept;

    const Grid& grid_;
    int K_ = 0;
    int B_ = 0; // K + 1
    int T_ = 0;
    int n_schur_ = 0;
    bool use_fp16_schur_ = true;

    // Cutoff-independent couplings and per-(m, level) tables shared immutably across
    // cutoff-only budget switches.
    std::shared_ptr<const LevelTables> level_tables_;

    // Equilibrated dense (div, pi) Schur complement per m and tail groups of chain (m, parity)
    // packed contiguously into a single cutoff-dependent buffer (Schur LU at [0,
    // tail_byte_offset_), FP32 tail blocks at [tail_byte_offset_, total)) so budget transitions
    // allocate and release all cutoff matrices in one block without fragmenting the heap.
    std::vector<std::size_t> schur_offset_; // per m, bytes
    std::vector<std::size_t> scale_offset_; // per m, elements
    std::vector<float> schur_row_, schur_col_;
    std::vector<int> schur_perm_;

    // Tail groups of chain (m, parity) at [tail_offset_[2 (m - 1) + parity], next)
    std::vector<int> tail_offset_;
    std::vector<TailBlock> tail_;
    std::size_t tail_byte_offset_ = 0;
    UninitByteBuffer cutoff_mat_;
};

} // namespace openlbm::detail

#endif // OPENLBM_ZONAL_PRECONDITIONER_HPP
