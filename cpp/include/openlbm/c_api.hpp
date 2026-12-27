#ifndef OPENLBM_C_API_HPP
#define OPENLBM_C_API_HPP

#include <stddef.h>
#include <stdint.h>

#include "openlbm/export.hpp"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Opaque handle owning a dry-LBM instance (grid, spectral transform engine,
 * basic state, linearized primitive-equation operator, and preconditioner).
 */
typedef struct OpenLBMHandle OpenLBMHandle;

/** Steady linear solver selection for L(x) + f = 0 (i.e. L(x) = -f). */
enum OpenLBMSolverType {
    OPENLBM_SOLVER_GMRES = 0,    /* Right-preconditioned restarted GMRES (FP64 basis, 640 MiB) */
    OPENLBM_SOLVER_BICGSTAB = 1, /* Right-preconditioned BiCGSTAB */
    OPENLBM_SOLVER_GMRES_LOWMEM = 2, /* Low-memory GMRES (FP32 basis, blocked ortho, 256 MiB cap) */
    OPENLBM_SOLVER_GCRODR = 3 /* Opt-in bounded flexible GCRO-DR (128 MiB cap + pooled slabs) */
};

/** Convergence residual norm used to gate steady-state solves against tol. */
enum OpenLBMResidualNorm {
    OPENLBM_NORM_ENERGY_SCALED =
        0,                    /* Physical energy-scaled norm: ||D_L (L(x) + f)||_2 / ||D_L f||_2 */
    OPENLBM_NORM_UNSCALED = 1 /* Legacy raw Euclidean 2-norm: ||L(x) + f||_2 / ||f||_2 */
};

/** Time-integration scheme selection for dx/dt = L(x) + f. */
enum OpenLBMTimeScheme {
    OPENLBM_SCHEME_SEMI_IMPLICIT = 0, /* IMEX Crank-Nicolson (unconditionally GW-stable) */
    OPENLBM_SCHEME_RK4 = 1            /* Explicit 4th-order Runge-Kutta */
};

/** Vertical sigma-coordinate discretization scheme selection. */
enum OpenLBMVerticalScheme {
    OPENLBM_VERTICAL_SIMMONS_BURRIDGE = 0, /* Simmons & Burridge (1981) Eq. (3.11) (default) */
    OPENLBM_VERTICAL_LEGACY_MIDPOINT = 1,  /* Legacy arithmetic midpoint + ln(sh_bot / s_full) */
    OPENLBM_VERTICAL_ARAKAWA_SUAREZ = 2 /* AS Exner differencing, historical top temperature face */
};

/**
 * Momentum (vorticity/divergence) horizontal hyper-diffusion convention.
 *
 * Migration policy (v0.1 -> current):
 * - OPENLBM_HDIFF_MOMENTUM_SHIFTED (0, default): Subtracts the n = 1 solid-body
 *   rotation eigenvalue (2/a^2)^p from vorticity and divergence hyper-diffusion
 *   so solid-body rotation (n = 1) is undamped by horizontal hyper-diffusion
 *   and the hyper-diffusion contribution conserves global angular momentum
 *   (other damping such as Rayleigh friction or external forcing can still
 *   alter angular momentum; in the T = 1 limit, momentum hyper-diffusion is
 *   identically zero).
 * - OPENLBM_HDIFF_MOMENTUM_LEGACY (1): Restores the v0.1 unshifted power law
 *   -nu * (n(n+1)/a^2)^p for vorticity and divergence (matching scalar T across
 *   all n = 1..T, including non-zero n = 1 damping at T = 1). Existing
 *   configurations requiring exact v0.1 divergence/vorticity damping should
 *   explicitly select OPENLBM_HDIFF_MOMENTUM_LEGACY.
 * - OPENLBM_HDIFF_MOMENTUM_HISTORICAL_SHIFTED (2): Subtracts the n = 1
 *   eigenvalue, but retains the scalar normalization at n = T, i.e.
 *   [(n(n+1)/(T(T+1)))^p - (2/(T(T+1)))^p] / hdiff_efold_sec.
 *   Momentum rates at n = 0, 1 are zero. At n = T >= 2 the rate is
 *   slightly smaller than 1/hdiff_efold_sec. This option matches the
 *   historical normalization, not an entire historical integration.
 */
enum OpenLBMHdiffMomentumMode {
    OPENLBM_HDIFF_MOMENTUM_SHIFTED = 0,
    OPENLBM_HDIFF_MOMENTUM_LEGACY = 1,
    OPENLBM_HDIFF_MOMENTUM_HISTORICAL_SHIFTED = 2
};

/**
 * Automatic Gaussian grid sizing convention when nlat == 0 or nlon == 0.
 *
 * - OPENLBM_GRID_SIZING_SMOOTH (0, full-V2 default): selects the smallest even
 *   5-smooth nlon (2^a * 3^b * 5^c, minimum 8) >= 3*T + 1 and the smallest even
 *   nlat >= ceil((3*T + 1) / 2), preserving quadratic dealiasing while eliminating
 *   power-of-two oversampling at truncations such as T31, T63, T106, and T127.
 * - OPENLBM_GRID_SIZING_LEGACY_POW2 (1): preserves legacy power-of-two nlon and
 *   nlat = nlon / 2 defaults (used by v0.1 openlbm_create() and older <=168-byte
 *   OpenLBMConfigV2 prefixes).
 */
enum OpenLBMGridSizingMode { OPENLBM_GRID_SIZING_SMOOTH = 0, OPENLBM_GRID_SIZING_LEGACY_POW2 = 1 };

/**
 * v0.1 model configuration passed to openlbm_create().
 * Kept binary-compatible with v0.1 (128 bytes on LP64 / x86-64).
 * Always initialize via openlbm_default_config() first so defaults are populated.
 * openlbm_create() preserves v0.1 legacy behavior (legacy midpoint vertical
 * discretization and legacy unshifted momentum hyper-diffusion). For new features
 * (custom sigma_half, vertical_scheme selection, Simmons-Burridge defaults, and
 * solid-body-preserving shifted/configurable hdiff_momentum_mode), use
 * OpenLBMConfigV2 with openlbm_create_v2().
 */
typedef struct OpenLBMConfig {
    int truncation;      /* Triangular truncation T (e.g., 21 for T21, 42 for T42) */
    int nlat;            /* Gaussian latitudes (0 = auto: 32 for T21, 64 for T42) */
    int nlon;            /* Longitudes, power of 2 (0 = auto: 64 for T21, 128 for T42) */
    int nlev;            /* Number of vertical sigma levels (e.g., 20) */
    const double* sigma; /* Optional length-nlev sigma levels in (0,1); NULL = default */

    /* Physical constants (SI units) */
    double radius;  /* Earth radius [m], default 6.371e6 */
    double omega;   /* Earth rotation rate [s^-1], default 7.292115e-5 */
    double gravity; /* Gravity [m s^-2], default 9.80665 */
    double r_gas;   /* Dry air gas constant [J kg^-1 K^-1], default 287.05 */
    double cp;      /* Specific heat at const p [J kg^-1 K^-1], default 1004.64 */
    double p_ref;   /* Reference surface pressure [Pa], default 100000.0 */

    /* Linear damping and hyper-diffusion */
    int hdiff_order; /* Hyper-diffusion order p in -nu * (n(n+1)/a^2)^p, default 2 (nabla^4) */
    double hdiff_efold_sec; /* e-folding time [s] at wavenumber T (<=0 disables), default 86400.0 */
    const double*
        rayleigh_vor; /* Optional length-nlev Rayleigh friction [s^-1] for vor; NULL = default */
    const double*
        rayleigh_div; /* Optional length-nlev Rayleigh friction [s^-1] for div; NULL = default */
    const double*
        newtonian_T;   /* Optional length-nlev Newtonian cooling [s^-1] for T; NULL = default */
    double pi_damping; /* Optional extra ln(ps) damping [s^-1] for all n>=0 (default 0.0) */

    int num_threads; /* OpenMP threads (0 = OpenMP default / all available cores) */
} OpenLBMConfig;

/** ABI version identifier for OpenLBMConfigV2. */
#define OPENLBM_CONFIG_V2_ABI_VERSION 2u

/**
 * Versioned, prefix-sized, append-only model configuration passed to openlbm_create_v2().
 * Coordinated as a single V2 layout across PR #34 (sigma_half, vertical_scheme),
 * PR #35 (reserved deprecated no-op slot allow_aliased_grid; linear grid bounds remain active
 * and callers can check quadratic dealiasing via openlbm_is_grid_quadratic()), and PR #30
 * (hdiff_momentum_mode). New V2 fields may only be appended at the end with zero representing
 * the default/unused value.
 * Always initialize via openlbm_default_config_v2(cfg, sizeof(*cfg), truncation, nlev)
 * so struct_size, abi_version, and defaults are populated.
 */
typedef struct OpenLBMConfigV2 {
    size_t
        struct_size; /* Caller's sizeof(OpenLBMConfigV2); must be >= OPENLBM_CONFIG_V2_MIN_SIZE */
    uint32_t abi_version; /* Must be OPENLBM_CONFIG_V2_ABI_VERSION (2) */
    int truncation;       /* Triangular truncation T (e.g., 21 for T21, 42 for T42) */
    int nlat;             /* Gaussian latitudes (0 = auto; even >= T + 1) */
    int nlon;             /* Longitudes, 5-smooth 2^a*3^b*5^c (0 = auto; >= 4 and >= 2*T + 2) */
    int nlev;             /* Number of vertical sigma levels (e.g., 20) */
    const double* sigma;  /* Optional length-nlev sigma levels in (0,1); NULL = default */

    /* Physical constants (SI units) */
    double radius;  /* Earth radius [m], default 6.371e6 */
    double omega;   /* Earth rotation rate [s^-1], default 7.292115e-5 */
    double gravity; /* Gravity [m s^-2], default 9.80665 */
    double r_gas;   /* Dry air gas constant [J kg^-1 K^-1], default 287.05 */
    double cp;      /* Specific heat at const p [J kg^-1 K^-1], default 1004.64 */
    double p_ref;   /* Reference surface pressure [Pa], default 100000.0 */

    /* Linear damping and hyper-diffusion
     * Scalar temperature always uses the unshifted form -nu_T * (n(n+1)/a^2)^p,
     * normalized to 1/hdiff_efold_sec at n = T (T >= 1).
     * Momentum (vor/div) convention is controlled by hdiff_momentum_mode:
     * - OPENLBM_HDIFF_MOMENTUM_SHIFTED (0, default): solid-body-preserving
     *   -nu_m * ((n(n+1)/a^2)^p - (2/a^2)^p) for n >= 2 (zero for n = 0, 1;
     *   identically 0 at T = 1).
     * - OPENLBM_HDIFF_MOMENTUM_LEGACY (1): v0.1 unshifted power law
     *   -nu * (n(n+1)/a^2)^p for n = 1..T (identical to scalar T).
     * - OPENLBM_HDIFF_MOMENTUM_HISTORICAL_SHIFTED (2): shifted numerator,
     *   unshifted scalar normalization; zero for n = 0, 1. */
    int hdiff_order;        /* Hyper-diffusion order p (default 2, nabla^4) */
    double hdiff_efold_sec; /* e-folding time [s] at wavenumber T (<=0 disables), default 86400.0 */
    const double*
        rayleigh_vor; /* Optional length-nlev Rayleigh friction [s^-1] for vor; NULL = default */
    const double*
        rayleigh_div; /* Optional length-nlev Rayleigh friction [s^-1] for div; NULL = default */
    const double*
        newtonian_T;   /* Optional length-nlev Newtonian cooling [s^-1] for T; NULL = default */
    double pi_damping; /* Optional extra ln(ps) damping [s^-1] for all n>=0 (default 0.0) */

    int num_threads; /* OpenMP threads (0 = OpenMP default / all available cores) */

    /* Append-only V2 extension fields (zero = default) */
    const double*
        sigma_half; /* Optional length-(nlev+1) half-level sigma interfaces [0..1]; NULL = auto */
    int vertical_scheme;     /* OpenLBMVerticalScheme (0 = SB, 1 = legacy midpoint, 2 = AS) */
    int allow_aliased_grid;  /* Reserved deprecated ABI slot (must be 0 or 1; no runtime effect).
                                Linear grid bounds remain active; call openlbm_is_grid_quadratic()
                                to check quadratic dealiasing. */
    int hdiff_momentum_mode; /* OpenLBMHdiffMomentumMode: 0 = SHIFTED (new full-V2 default), 1 =
                                LEGACY (v0.1 unshifted; default when field is absent in older V2
                                prefixes), 2 = HISTORICAL_SHIFTED */
    int _reserved_grid_sizing_pad; /* Reserved padding past 168-byte V2 prefix (zero) */
    int grid_sizing_mode;          /* OpenLBMGridSizingMode: 0 = SMOOTH (new full-V2 default), 1 =
                                      LEGACY_POW2 (default when field is absent in older <=168-byte V2
                                      prefixes and in v0.1 openlbm_create()) */
} OpenLBMConfigV2;

/**
 * Minimum valid struct_size for OpenLBMConfigV2 (base fields up through num_threads).
 * Callers built against older or newer append-only V2 headers pass sizeof(*cfg);
 * omitted trailing fields preserve older-client compatibility defaults (notably
 * OPENLBM_HDIFF_MOMENTUM_LEGACY when hdiff_momentum_mode is absent, and
 * OPENLBM_GRID_SIZING_LEGACY_POW2 when grid_sizing_mode is absent), while full
 * 176-byte configs initialized via openlbm_default_config_v2() default to
 * OPENLBM_HDIFF_MOMENTUM_SHIFTED and OPENLBM_GRID_SIZING_SMOOTH. Unknown non-zero
 * trailing bytes beyond sizeof(OpenLBMConfigV2) are rejected.
 */
#define OPENLBM_CONFIG_V2_MIN_SIZE (offsetof(OpenLBMConfigV2, num_threads) + sizeof(int))

/**
 * Diagnostic summary returned by steady and time-integration solvers (v0.1 ABI).
 *
 * For steady solves, converged, rel_residual, and abs_residual report the true
 * physical operator residual L(x) + f in the active convergence-gating norm:
 *   - Legacy v0.1 entry points (openlbm_solve_steady_spec, openlbm_solve_steady_grid)
 *     and openlbm_solve_steady_{spec,grid}_ex preserve the raw Euclidean 2-norm
 *     tol contract (OPENLBM_NORM_UNSCALED):
 *       abs_residual = ||L(x) + f||_2
 *       rel_residual = ||L(x) + f||_2 / ||f||_2
 *   - Explicit norm entry points (openlbm_solve_steady_spec_with_norm,
 *     openlbm_solve_steady_grid_with_norm) accept OPENLBM_NORM_ENERGY_SCALED
 *     (physical energy-scaled norm using orientation-independent EquationScale
 *     weights D_L, with surface-pressure sound-speed scale
 *     c_ref = sqrt(R * T_ref(sigma_max)) taken at the lowest / largest-sigma
 *     model level, invariant under vertical storage-order reversal):
 *       abs_residual = ||D_L (L(x) + f)||_2
 *       rel_residual = ||D_L (L(x) + f)||_2 / ||D_L f||_2
 *     or OPENLBM_NORM_UNSCALED.
 *
 * For time integration (openlbm_integrate_*), rel_residual and abs_residual
 * report the raw (unscaled) Euclidean 2-norm trailing tendency residual:
 *   - abs_residual = ||L(x) + f||_2  (or ||L(x)||_2 when f_spec is NULL or zero)
 *   - rel_residual = ||L(x) + f||_2 / ||f||_2 when ||f||_2 > 0, else abs_residual
 */
typedef struct OpenLBMSolveInfo {
    int converged;  /* 1 if physical residual in active norm <= tol (or time integration completed
                       cleanly), 0 otherwise */
    int iterations; /* Krylov iterations or time steps executed */
    int matvecs;    /* Number of linear operator L(x) evaluations */
    double rel_residual; /* Physical relative residual in active convergence norm (steady) or raw
                            Euclidean (integrate) */
    double abs_residual; /* Physical absolute residual in active convergence norm (steady) or raw
                            Euclidean (integrate) */
    double elapsed_sec;  /* Wall-clock duration [s] */
} OpenLBMSolveInfo;

/**
 * Extended diagnostic summary returned directly by openlbm_solve_steady_spec_ex(),
 * openlbm_solve_steady_grid_ex(), openlbm_solve_steady_spec_with_norm(),
 * openlbm_solve_steady_grid_with_norm(), openlbm_integrate_spec_ex(), and
 * openlbm_integrate_grid_ex().
 * Both physical (rel_residual, abs_residual) and gauge-pinned
 * (pinned_rel_residual, pinned_abs_residual) residuals are scaled consistently
 * with the selected residual_norm.
 * Callers MUST initialize struct_size = sizeof(OpenLBMSolveInfoEx) before calling
 * so future library versions can append fields safely without breaking ABI compatibility.
 */
typedef struct OpenLBMSolveInfoEx {
    size_t struct_size; /* Caller MUST set to sizeof(OpenLBMSolveInfoEx) before calling */
    int converged;  /* 1 if physical residual in selected norm <= tol (or time integration completed
                       cleanly), 0 otherwise */
    int iterations; /* Krylov iterations or time steps executed */
    int matvecs;    /* Number of linear operator L(x) evaluations */
    double rel_residual;  /* Physical relative residual in selected norm */
    double abs_residual;  /* Physical absolute residual in selected norm */
    double elapsed_sec;   /* Wall-clock duration [s] */
    int pinned_converged; /* 1 if gauge-pinned residual in selected norm <= tol (equals converged
                             when unpinned or time-integrated), 0 otherwise */
    double pinned_rel_residual; /* Gauge-pinned relative residual in selected norm */
    double pinned_abs_residual; /* Gauge-pinned absolute residual in selected norm */
} OpenLBMSolveInfoEx;

/**
 * Per-equation energy-scaled and unscaled physical residual diagnostics for L(x) + f = 0.
 *
 * Energy-scaled residuals apply the physical nondimensionalization weights D_L
 * (balancing vor/div, T, and pi equations to O(1) energy units). All weights are
 * invariant to vertical storage order (surface-to-top vs top-to-bottom): level
 * thicknesses dsigma and temperatures T_ref follow the physical sigma level, and
 * the surface-pressure weight uses c_ref = sqrt(R * T_ref(sigma_max)) at the
 * lowest (largest-sigma) model level:
 *   - abs_scaled               = ||D_L (L(x) + f)||_2
 *   - rel_scaled               = ||D_L (L(x) + f)||_2 / ||D_L f||_2
 *   - abs_unscaled             = ||L(x) + f||_2
 *   - rel_unscaled             = ||L(x) + f||_2 / ||f||_2
 *   - abs_scaled_{vor,div,T,pi}= ||(D_L (L(x) + f))_var||_2
 *   - rel_scaled_{vor,div,T,pi}= ||(D_L (L(x) + f))_var||_2 / ||D_L f||_2
 */
typedef struct OpenLBMResidualDiagnostics {
    double rel_scaled;
    double abs_scaled;
    double rel_unscaled;
    double abs_unscaled;
    double rel_scaled_vor;
    double rel_scaled_div;
    double rel_scaled_T;
    double rel_scaled_pi;
    double abs_scaled_vor;
    double abs_scaled_div;
    double abs_scaled_T;
    double abs_scaled_pi;
} OpenLBMResidualDiagnostics;

/* -------------------------------------------------------------------------
 * Lifecycle and metadata
 * ------------------------------------------------------------------------- */

/* Ownership: all OpenLBM handles must be destroyed by openlbm_destroy().
 * Other buffers are caller-owned, and pointers returned by last_error/version
 * are borrowed, read-only strings; callers must never free them. No CRT
 * allocation ownership crosses this ABI (including the Windows wheel DLL). */

/**
 * Populate v0.1 cfg with standard dry-LBM defaults for given (truncation, nlev).
 * Intended for legacy v0.1 callers of openlbm_create(). New callers should prefer
 * openlbm_default_config_v2() with openlbm_create_v2().
 */
OPENLBM_C_API void openlbm_default_config(OpenLBMConfig* cfg, int truncation, int nlev);

/**
 * Create a dry-LBM handle using the frozen v0.1 ABI configuration.
 * Intentionally preserves v0.1 legacy physics defaults:
 * - OPENLBM_VERTICAL_LEGACY_MIDPOINT vertical discretization
 * - OPENLBM_HDIFF_MOMENTUM_LEGACY unshifted momentum hyper-diffusion
 * These legacy defaults diverge from the modern defaults used by
 * openlbm_create_v2() / openlbm_create_v2_transient()
 * (OPENLBM_VERTICAL_SIMMONS_BURRIDGE and OPENLBM_HDIFF_MOMENTUM_SHIFTED) and
 * the Python DryLBM API. New callers should prefer openlbm_create_v2().
 * Returns NULL on invalid configuration.
 */
OPENLBM_C_API OpenLBMHandle* openlbm_create(const OpenLBMConfig* cfg);

/**
 * Populate a versioned/sized v2 config with standard dry-LBM defaults
 * (including Simmons-Burridge vertical discretization and
 * OPENLBM_HDIFF_MOMENTUM_SHIFTED) for given (truncation, nlev).
 * Zeroes all struct_size bytes and populates all fields fitting within struct_size.
 * Returns 0 on success, -1 if cfg is NULL or struct_size < OPENLBM_CONFIG_V2_MIN_SIZE.
 */
OPENLBM_C_API int openlbm_default_config_v2(OpenLBMConfigV2* cfg, size_t struct_size,
                                            int truncation, int nlev);

/**
 * Create a dry-LBM handle from a versioned/sized OpenLBMConfigV2.
 * Validates cfg->struct_size (>= OPENLBM_CONFIG_V2_MIN_SIZE, with any unknown
 * trailing bytes beyond sizeof(OpenLBMConfigV2) required to be zero) and
 * cfg->abi_version (== OPENLBM_CONFIG_V2_ABI_VERSION). Returns NULL on invalid configuration.
 */
OPENLBM_C_API OpenLBMHandle* openlbm_create_v2(const OpenLBMConfigV2* cfg);

/**
 * Create a dry-LBM handle intended only for time integration and operator evaluation.
 * Identical configuration and physical operator to openlbm_create_v2(), but no
 * steady-solver preconditioner tables are constructed, including after basic-state
 * rebinding. Steady solve functions return an error without modifying outputs.
 * This is not a hard total-memory limit. Use openlbm_create_v2() for steady solves.
 */
OPENLBM_C_API OpenLBMHandle* openlbm_create_v2_transient(const OpenLBMConfigV2* cfg);

/** Destroy a dry-LBM handle and release all memory. */
OPENLBM_C_API void openlbm_destroy(OpenLBMHandle* handle);

/**
 * Return last error message for this handle on the calling thread (empty string if none).
 * Errors are isolated per handle and per calling thread. The returned pointer is valid
 * on the calling thread until the next openlbm_last_error() call on the calling thread,
 * the next OpenLBM API call on this handle from the calling thread, or openlbm_destroy()
 * on this handle; copy the string if it must outlive those calls.
 *
 * If error bookkeeping cannot allocate under out-of-memory conditions, each handle falls
 * back to a preallocated fixed-capacity no-throw table (16 caller-thread slots of up to
 * 191 bytes each, with least-recently-used slot eviction if more than 16 threads
 * simultaneously hold allocation-free fallback errors on the same handle). In fallback
 * mode, openlbm_last_error() copies the matching slot into a calling-thread-local
 * snapshot buffer before releasing the handle mutex, so subsequent slot eviction by
 * other threads cannot overwrite or race with a previously returned pointer.
 *
 * When handle is NULL, returns the thread-local error from the most recent
 * handleless or null-handle API failure on the calling thread, or "null handle"
 * if none is recorded. Specifically:
 * - Updated/cleared by handleless failable APIs (openlbm_create(),
 *   openlbm_create_v2(), openlbm_create_v2_transient(),
 *   openlbm_default_config_v2(), openlbm_experimental_weak_ft_damping_profiles()),
 *   which clear the slot on entry and record a diagnostic message on failure.
 * - Updated to "null handle" by every handle-taking API invoked with a NULL
 *   handle, including both -1-returning functions and 0-returning size,
 *   dimension, and capability queries (openlbm_memory_bytes(),
 *   openlbm_get_precond_max_bytes(), openlbm_get_truncation(),
 *   openlbm_get_nlat(), openlbm_get_nlon(), openlbm_get_nlev(),
 *   openlbm_get_nmodes(), openlbm_get_state_size(), openlbm_is_grid_quadratic(),
 *   openlbm_get_num_threads()).
 * - Left unchanged by openlbm_last_error(), no-op destructors
 *   (openlbm_destroy(NULL), openlbm_free_prepared_basic_state(NULL)),
 *   openlbm_default_config(), pure process-wide metadata queries
 *   (openlbm_version(), openlbm_supports_solver_type(),
 *   openlbm_integrate_skips_null_info(), openlbm_avx2_analysis_panels_enabled(),
 *   openlbm_avx2_analysis_packed_enabled()),
 *   and API calls on non-NULL handles (which use that handle's own error slot).
 */
OPENLBM_C_API const char* openlbm_last_error(const OpenLBMHandle* handle);

/** Return library version string (e.g. "0.1.0"). */
OPENLBM_C_API const char* openlbm_version(void);

/**
 * Return 1 if the AVX2+FMA horizontal-reduction forward Legendre analysis panel
 * path is active in this process (default on AVX2+FMA hardware when OPENLBM_SIMD
 * is unset, "auto", or "avx2-fma-panels"), or 0 when overridden to baseline SSE2,
 * legacy AVX2 ("avx2-fma-legacy"), or packed AVX2 ("avx2-fma-packed").
 */
OPENLBM_C_API int openlbm_avx2_analysis_panels_enabled(void);

/**
 * Return 1 if the opted-in AVX2+FMA exact-order packed forward Legendre
 * analysis path is active in this process (e.g. OPENLBM_SIMD=avx2-fma-packed
 * on AVX2+FMA hardware), or 0 otherwise.
 */
OPENLBM_C_API int openlbm_avx2_analysis_packed_enabled(void);

/** Return approximate heap memory footprint of the handle in bytes. */
OPENLBM_C_API size_t openlbm_memory_bytes(const OpenLBMHandle* handle);

/**
 * Set the preconditioner memory budget in bytes (0 = default 1 GiB).
 *
 * Bounds the persistent single-precision tables of the zonal-mean preconditioner that
 * non-resting basic states use (level operators, dense Schur blocks and block-tridiagonal
 * tail). When they do not fit, the dense Schur blocks cover fewer total wavenumbers, and
 * below the size of the remaining tables the lightweight Thomas block-tridiagonal
 * preconditioner is used. Does NOT bound baseline Thomas block-tridiagonal tables (btd_*),
 * gravity-wave/IMEX matrices (gw_mat_, imex_*), persistent or transient per-thread
 * workspaces and peak build/apply/transform/preconditioner scratch (ws_, precond_ws_pool_,
 * TeamScratchLease), transient transactional rebuild candidates, grid or basic-state
 * buffers, or the GMRES basis vectors (separate 640 MiB cap for OPENLBM_SOLVER_GMRES,
 * 256 MiB cap for OPENLBM_SOLVER_GMRES_LOWMEM).
 *
 * A warm non-resting steady-capable handle rebuilds the preconditioner under the
 * new budget as needed. A cold ordinary handle or a resting handle stores the
 * resolved budget without allocating tables. A transient-only handle stores the
 * configured budget but never constructs steady tables. Returns 0 on success,
 * -1 on error.
 */
OPENLBM_C_API int openlbm_set_precond_max_bytes(OpenLBMHandle* handle, size_t max_bytes);

/** Return the active preconditioner memory budget in bytes (0 if handle is NULL). */
OPENLBM_C_API size_t openlbm_get_precond_max_bytes(const OpenLBMHandle* handle);

/* Grid and spectral dimension queries */
OPENLBM_C_API int openlbm_get_truncation(const OpenLBMHandle* handle);
OPENLBM_C_API int openlbm_get_nlat(const OpenLBMHandle* handle);
OPENLBM_C_API int openlbm_get_nlon(const OpenLBMHandle* handle);
OPENLBM_C_API int openlbm_get_nlev(const OpenLBMHandle* handle);

/**
 * Number of real spectral DOFs per 2D horizontal field: (T + 1)^2
 * (m=0 real modes for n=0..T, plus Re/Im pairs for 1<=m<=T, m<=n<=T).
 */
OPENLBM_C_API int openlbm_get_nmodes(const OpenLBMHandle* handle);

/** Total real state vector length: (3 * nlev + 1) * nmodes. */
OPENLBM_C_API int openlbm_get_state_size(const OpenLBMHandle* handle);

/**
 * Return 1 if the configured Gaussian grid satisfies the quadratic dealiasing
 * bound (nlon >= 3*T + 1 and 2*nlat >= 3*T + 1), and 0 otherwise (or if handle is NULL).
 */
OPENLBM_C_API int openlbm_is_grid_quadratic(const OpenLBMHandle* handle);

/**
 * Copy grid coordinates into caller-provided buffers (any pointer may be NULL):
 * - lat_deg[nlat]: Gaussian latitudes [deg], south-to-north
 * - lon_deg[nlon]: Uniform longitudes [deg], 0 .. 360*(nlon-1)/nlon
 * - gauss_weights[nlat]: Gaussian quadrature weights summing to 2.0
 * - sigma[nlev]: Vertical sigma levels
 */
OPENLBM_C_API int openlbm_get_grid(const OpenLBMHandle* handle, double* lat_deg, double* lon_deg,
                                   double* gauss_weights, double* sigma);

/**
 * Copy vertical discretization arrays into caller-provided buffers (any pointer may be NULL):
 * - sigma_half[nlev + 1]: Half-level sigma interfaces in user orientation
 * - dsigma[nlev]: Layer mass thicknesses in user level order (sum = 1.0)
 * - hydro_G[nlev * nlev]: Hydrostatic matrix G (row-major, user order)
 * - omega_W[nlev * nlev]: Adjoint adiabatic conversion matrix W (row-major, user order)
 */
OPENLBM_C_API int openlbm_get_vertical_grid(const OpenLBMHandle* handle, double* sigma_half,
                                            double* dsigma, double* hydro_G, double* omega_W);

/**
 * Return the effective clamped OpenMP thread count used by this handle
 * (1..omp_thread_cap() when built with OpenMP, 1 when built without OpenMP,
 * or 0 if handle is NULL). When created with num_threads == 0, reflects the
 * current OpenMP default team size clamped to [1, omp_thread_cap()].
 */
OPENLBM_C_API int openlbm_get_num_threads(const OpenLBMHandle* handle);

/**
 * Return the active momentum hyper-diffusion mode for this handle
 * (0 = SHIFTED, 1 = LEGACY, or 2 = HISTORICAL_SHIFTED),
 * or -1 if handle is NULL.
 * Exporting this symbol also advertises native support for
 * OpenLBMConfigV2.hdiff_momentum_mode (distinguishing 168-byte V2 libraries
 * from older 160-byte #34 V2 libraries).
 */
OPENLBM_C_API int openlbm_get_hdiff_momentum_mode(const OpenLBMHandle* handle);

/**
 * Return the active automatic grid sizing mode for this handle
 * (0 = SMOOTH, 1 = LEGACY_POW2), or -1 if handle is NULL.
 * Exporting this symbol also advertises native support for
 * OpenLBMConfigV2.grid_sizing_mode (distinguishing 176-byte V2 libraries
 * from older 168-byte V2 libraries).
 */
OPENLBM_C_API int openlbm_get_grid_sizing_mode(const OpenLBMHandle* handle);

/** Copy active damping profiles [s^-1] of length nlev (any pointer may be NULL). */
OPENLBM_C_API int openlbm_get_damping_profiles(const OpenLBMHandle* handle, double* rayleigh_vor,
                                               double* rayleigh_div, double* newtonian_T);

/**
 * Copy the active scalar configuration of this handle into a caller-sized
 * OpenLBMConfigV2 struct.
 * - out_cfg: required output pointer (must not be NULL). The caller MUST set
 *   out_cfg->struct_size = sizeof(*out_cfg) (>= OPENLBM_CONFIG_V2_MIN_SIZE)
 *   before calling.
 * - Respects prefix sizing: at most min(out_cfg->struct_size, sizeof(OpenLBMConfigV2))
 *   bytes are populated. If out_cfg->struct_size exceeds sizeof(OpenLBMConfigV2),
 *   trailing bytes are zero-filled and out_cfg->struct_size is updated to the
 *   number of bytes populated.
 * - All scalar configuration fields are populated with the active effective
 *   values of this handle (with abi_version = OPENLBM_CONFIG_V2_ABI_VERSION and
 *   allow_aliased_grid = 0). In particular, nlat, nlon, and num_threads report
 *   the effective resolved values matching openlbm_get_nlat(), openlbm_get_nlon(),
 *   and openlbm_get_num_threads() rather than raw 0 ("auto") request sentinels.
 * - All array pointer fields (sigma, sigma_half, rayleigh_vor, rayleigh_div,
 *   newtonian_T) are always set to NULL; callers should fetch arrays via
 *   openlbm_get_grid(), openlbm_get_vertical_grid(), and
 *   openlbm_get_damping_profiles().
 * Returns 0 on success, -1 on error (e.g. NULL handle, NULL out_cfg, or
 * out_cfg->struct_size < OPENLBM_CONFIG_V2_MIN_SIZE).
 */
OPENLBM_C_API int openlbm_get_config_v2(const OpenLBMHandle* handle, OpenLBMConfigV2* out_cfg);

/**
 * Return 1 if this handle was created in transient-only mode
 * (openlbm_create_v2_transient()), 0 for a full steady+transient handle,
 * or -1 if handle is NULL.
 */
OPENLBM_C_API int openlbm_is_transient_only(const OpenLBMHandle* handle);

/**
 * Return 1 if the active basic state is horizontally uniform resting
 * (set via openlbm_set_basic_state_rest() or initial handle creation),
 * 0 if a general 3D/grid basic state is active, or -1 if handle is NULL
 * (or basic state is uninitialized).
 */
OPENLBM_C_API int openlbm_is_basic_state_rest(const OpenLBMHandle* handle);

/**
 * Populate experimental weak free-tropospheric linear damping profiles [s^-1]
 * (piecewise-linear in timescale tau(sigma): 30 d free troposphere, 15/5/1 d PBL
 * transition, 0.5-15 d stratospheric sponge) and biharmonic diffusion e-folding
 * time (21600 s = 6 h) for a vertical grid of length nlev without modifying
 * OpenLBMConfig layout. This is an experimental profile and does not claim
 * equivalence with Watanabe & Kimoto (2000, QJRMS Appendix B).
 * - nlev: number of vertical levels in [1, 4096] (openlbm::kMaxNlev).
 * - sigma: optional length-nlev sigma levels in (0, 1); NULL uses default sigma levels.
 * - rayleigh_vor, rayleigh_div, newtonian_T: optional length-nlev output buffers [s^-1].
 * - hdiff_efold_sec: optional output pointer receiving 21600.0.
 * Returns 0 on success, -1 on invalid arguments (leaving outputs unchanged).
 */
OPENLBM_C_API int openlbm_experimental_weak_ft_damping_profiles(int nlev, const double* sigma,
                                                                double* rayleigh_vor,
                                                                double* rayleigh_div,
                                                                double* newtonian_T,
                                                                double* hdiff_efold_sec);

/* -------------------------------------------------------------------------
 * Basic state configuration
 * ------------------------------------------------------------------------- */

/**
 * Set a horizontally uniform resting basic state (u=0, v=0, T=T0(sigma), ps=ps0).
 * - T0_profile: optional length-nlev temperature [K]; NULL = standard atmosphere.
 * - ps0: uniform surface pressure [Pa]; <=0 uses cfg.p_ref.
 */
OPENLBM_C_API int openlbm_set_basic_state_rest(OpenLBMHandle* handle, const double* T0_profile,
                                               double ps0);

/**
 * Set a general 3D (or zonal-mean) basic state on the Gaussian grid.
 * All arrays are C-contiguous float64:
 * - u[nlev, nlat, nlon]  [m s^-1] (NULL = 0)
 * - v[nlev, nlat, nlon]  [m s^-1] (NULL = 0)
 * - T[nlev, nlat, nlon]  [K]      (NULL = standard atmosphere)
 * - ps[nlat, nlon]       [Pa]     (NULL = uniform p_ref)
 */
OPENLBM_C_API int openlbm_set_basic_state_grid(OpenLBMHandle* handle, const double* u,
                                               const double* v, const double* T, const double* ps);

/**
 * Extended variant of openlbm_set_basic_state_grid with explicit spectral
 * truncation control in a single transactional commit:
 * - truncate_spectral != 0: project (u, v, T, pi) onto truncation T and update
 *   ps = p_ref * exp(pi) before committing basic state and operator
 * - truncate_spectral == 0: preserve raw grid-space basic-state arrays
 */
OPENLBM_C_API int openlbm_set_basic_state_grid_ex(OpenLBMHandle* handle, const double* u,
                                                  const double* v, const double* T,
                                                  const double* ps, int truncate_spectral);

/**
 * Transactional grid-space basic-state setter with fused C++ sub-truncation
 * residual checking. Reuses the spectral transforms already computed for
 * basic-state diagnostics so resolved basic states complete in a single call.
 * - warn_threshold: relative unweighted L2 residual threshold (e.g. 1e-6); must
 *   be finite and >= 0.
 * - abort_on_exceed != 0: when max residual > warn_threshold, return 0 with
 *   *out_exceeded = 1 before building LinearOperator or mutating handle state.
 * - out_residuals: optional length-4 buffer receiving [rel_u, rel_v, rel_T, rel_ps]
 *   (NULL = ignore). Residuals for NULL input fields are reported as 0.0.
 * - out_exceeded: optional output flag set to 1 if max residual > warn_threshold,
 *   else 0 (NULL = ignore).
 */
OPENLBM_C_API int openlbm_set_basic_state_grid_checked(OpenLBMHandle* handle, const double* u,
                                                       const double* v, const double* T,
                                                       const double* ps, double warn_threshold,
                                                       int abort_on_exceed, double* out_residuals,
                                                       int* out_exceeded);

/**
 * Opaque handle owning a validated, partially transformed grid-space basic state
 * returned by openlbm_prepare_basic_state_grid_checked() when sub-truncation
 * residuals exceed warn_threshold. Bound to the originating OpenLBMHandle*,
 * which must remain alive until any openlbm_commit_prepared_basic_state() call
 * completes. Must always be released with openlbm_free_prepared_basic_state()
 * whether committed, failed, or uncommitted.
 */
typedef struct OpenLBMPreparedBasicState OpenLBMPreparedBasicState;

/**
 * Staged variant of openlbm_set_basic_state_grid_checked for warning-gated
 * commits without repeating validation, copying, bs.pi, or uv_to_vordiv_3d.
 * - warn_threshold: relative unweighted L2 residual threshold (e.g. 1e-6); must
 *   be finite and >= 0.
 * - out_residuals: optional length-4 buffer receiving [rel_u, rel_v, rel_T, rel_ps]
 *   (NULL = ignore). Residuals for NULL input fields are reported as 0.0.
 * - out_exceeded: optional output flag set to 1 if max residual > warn_threshold,
 *   else 0 (NULL = ignore).
 * - out_prepared: required output pointer (must not be NULL). Always initialized
 *   to NULL. When max residual <= warn_threshold, commits immediately and leaves
 *   *out_prepared == NULL. When max residual > warn_threshold, returns 0 without
 *   mutating handle state and stores a staged handle in *out_prepared for a
 *   subsequent openlbm_commit_prepared_basic_state() or
 *   openlbm_free_prepared_basic_state() call.
 */
OPENLBM_C_API int
openlbm_prepare_basic_state_grid_checked(OpenLBMHandle* handle, const double* u, const double* v,
                                         const double* T, const double* ps, double warn_threshold,
                                         double* out_residuals, int* out_exceeded,
                                         OpenLBMPreparedBasicState** out_prepared);

/**
 * Finish diagnostics and commit a staged basic state produced by
 * openlbm_prepare_basic_state_grid_checked() for the same live handle.
 * - Lifetime: `handle` must be the same live OpenLBMHandle* that created
 *   `prepared` (calling commit after openlbm_destroy(handle) is undefined
 *   behavior).
 * - Validation: NULL pointers or mismatched handles return -1 with an error
 *   message on handle without mutating handle state or consuming `prepared`.
 * - Single-use semantics: once a valid (handle, prepared) commit begins,
 *   `prepared` is consumed even if finishing diagnostics or publishing to
 *   `handle` fails (in which case `handle`'s previously committed basic state
 *   and operator remain intact, and any subsequent commit attempt returns -1).
 * - Ownership: caller always retains responsibility for freeing `prepared` via
 *   openlbm_free_prepared_basic_state().
 */
OPENLBM_C_API int openlbm_commit_prepared_basic_state(OpenLBMHandle* handle,
                                                      OpenLBMPreparedBasicState* prepared);

/**
 * Release a staged basic state handle (NULL is a no-op). Does not access the
 * originating OpenLBMHandle* and may safely be called before or after
 * openlbm_destroy(handle).
 */
OPENLBM_C_API void openlbm_free_prepared_basic_state(OpenLBMPreparedBasicState* prepared);

/** Copy current basic state grid fields into caller buffers (any pointer may be NULL). */
OPENLBM_C_API int openlbm_get_basic_state_grid(const OpenLBMHandle* handle, double* u, double* v,
                                               double* T, double* ps);

/**
 * Spectrally truncate the current basic state (u, v, T, pi) to truncation T,
 * update ps = p_ref * exp(pi), and recompute all basic-state diagnostics and
 * linear operator preconditioners.
 */
OPENLBM_C_API int openlbm_truncate_basic_state(OpenLBMHandle* handle);

/* -------------------------------------------------------------------------
 * Spectral transforms & state packing
 * ------------------------------------------------------------------------- */

/** 2D scalar Gaussian grid [nlat, nlon] -> real spectral [nmodes]. */
OPENLBM_C_API int openlbm_grid_to_spec_2d(const OpenLBMHandle* handle, const double* grid,
                                          double* spec);

/** 2D real spectral [nmodes] -> scalar Gaussian grid [nlat, nlon]. */
OPENLBM_C_API int openlbm_spec_to_grid_2d(const OpenLBMHandle* handle, const double* spec,
                                          double* grid);

/** 3D scalar Gaussian grid [nlev, nlat, nlon] -> real spectral [nlev, nmodes]. */
OPENLBM_C_API int openlbm_grid_to_spec_3d(const OpenLBMHandle* handle, const double* grid,
                                          double* spec);

/** 3D real spectral [nlev, nmodes] -> scalar Gaussian grid [nlev, nlat, nlon]. */
OPENLBM_C_API int openlbm_spec_to_grid_3d(const OpenLBMHandle* handle, const double* spec,
                                          double* grid);

/** Vector transform: (u, v)[nlev, nlat, nlon] -> spectral (vor, div)[nlev, nmodes]. */
OPENLBM_C_API int openlbm_uv_to_vordiv(const OpenLBMHandle* handle, const double* u,
                                       const double* v, double* vor_spec, double* div_spec);

/** Inverse vector transform: spectral (vor, div)[nlev, nmodes] -> (u, v)[nlev, nlat, nlon]. */
OPENLBM_C_API int openlbm_vordiv_to_uv(const OpenLBMHandle* handle, const double* vor_spec,
                                       const double* div_spec, double* u, double* v);

/**
 * Pack grid fields (vor, div, T, ps_or_pi) into a spectral state vector [state_size].
 * Layout of state_spec: [vor (nlev*nmodes), div (nlev*nmodes), T (nlev*nmodes), pi (nmodes)].
 * Any input pointer may be NULL (treated as zero).
 * If ps_is_pa != 0, ps_or_pi [Pa or Pa/s] is divided by basic-state ps_bar to form pi = ps'/ps_bar.
 * The global means of vor and div are set to zero, as for every wind field on the sphere. This
 * also applies to the forcing of all openlbm_*_grid*() solvers and integrators.
 */
OPENLBM_C_API int openlbm_state_grid_to_spec(const OpenLBMHandle* handle, const double* vor,
                                             const double* div, const double* T,
                                             const double* ps_or_pi, int ps_is_pa,
                                             double* state_spec);

/**
 * Unpack spectral state vector [state_size] to grid diagnostics:
 * u, v, vor, div, T [nlev, nlat, nlon] and ps [nlat, nlon] (perturbation in Pa: ps_bar * pi).
 * Any output pointer may be NULL.
 */
OPENLBM_C_API int openlbm_state_spec_to_grid(const OpenLBMHandle* handle, const double* state_spec,
                                             double* u, double* v, double* vor, double* div,
                                             double* T, double* ps);

/* -------------------------------------------------------------------------
 * Linear operator, steady solver, and time integration
 * ------------------------------------------------------------------------- */

/**
 * Apply the linearized dry primitive-equation operator: y_spec = L(x_spec).
 * Each buffer must span openlbm_get_state_size(handle) doubles. The buffers must
 * not overlap, even partially. On overlap returns -1, sets openlbm_last_error(),
 * and leaves the caller's buffers unchanged.
 * Strictly linear: L(a*x + b*y) = a*L(x) + b*L(y).
 */
OPENLBM_C_API int openlbm_apply_operator(const OpenLBMHandle* handle, const double* x_spec,
                                         double* y_spec);

/**
 * Return 1 if the native library supports the given OpenLBMSolverType value
 * (OPENLBM_SOLVER_GMRES, OPENLBM_SOLVER_BICGSTAB, OPENLBM_SOLVER_GMRES_LOWMEM,
 * or OPENLBM_SOLVER_GCRODR), and 0 otherwise.
 *
 * Exporting this symbol advertises native support for opt-in solver modes added
 * after v0.1 (such as OPENLBM_SOLVER_GMRES_LOWMEM and OPENLBM_SOLVER_GCRODR),
 * allowing callers to fail
 * explicitly rather than silently falling back to default GMRES on older v0.1
 * libraries that ignore unknown solver_type values.
 */
OPENLBM_C_API int openlbm_supports_solver_type(int solver_type);

/**
 * Matrix-free steady-state solver for L(x) + f = 0 (i.e. L(x) = -f) in spectral space.
 * Preserves the v0.1 unscaled Euclidean 2-norm tol contract (OPENLBM_NORM_UNSCALED);
 * use openlbm_solve_steady_spec_with_norm() with OPENLBM_NORM_ENERGY_SCALED for
 * physically balanced energy-scaled convergence gating.
 * When cfg.pi_damping <= 1e-12, the Krylov solver internally pins the singular n=0
 * surface-pressure null mode (L_pinned(x) = L(x) - 1e-6 * x_pi[0] * e_pi0) to keep the
 * iteration nonsingular, then evaluates both the physical residual and the gauge-pinned
 * residual in the selected norm. info->converged is 1 only when the physical relative
 * residual meets tol; incompatible forcing (e.g. a net mass source with no physical
 * steady solution) is distinguished by converged == 0 while pinned_converged == 1
 * (returned via openlbm_solve_steady_spec_ex() / openlbm_solve_steady_spec_with_norm()).
 * - f_spec[state_size]: forcing tendency vector.
 * - x_spec[state_size]: output steady-state spectral perturbation. May overlap f_spec; the
 *   solver captures the forcing before initializing the solution to zero.
 * - tol: unscaled relative residual tolerance ||L(x) + f||_2 / ||f||_2 (<=0 defaults to 1e-8).
 * - max_iter: maximum iterations (<=0 defaults to 200).
 * - restart: GMRES/GCRO-DR Krylov restart dimension m (<=0 defaults to 30; ignored by BiCGSTAB).
 *   The Krylov space grows in steps of this size while retained Krylov buffers stay below
 *   640 MiB for OPENLBM_SOLVER_GMRES (FP64 V + FP32 Z) or 256 MiB for
 *   OPENLBM_SOLVER_GMRES_LOWMEM (FP32 V + FP32 Z with outer FP64 refresh), allocated on
 *   demand and not included in openlbm_memory_bytes().
 *   For OPENLBM_SOLVER_GCRODR, the bounded flexible subspace and harmonic Ritz recycling stay
 *   below 128 MiB per solve with pooled Krylov slab reuse bounded separately for retained/leased
 *   bytes and accounted for in openlbm_memory_bytes().
 * - solver_type: OPENLBM_SOLVER_GMRES (0), OPENLBM_SOLVER_BICGSTAB (1),
 *   OPENLBM_SOLVER_GMRES_LOWMEM (2), or OPENLBM_SOLVER_GCRODR (3).
 * - info: optional v0.1 diagnostic output struct (may be NULL).
 */
OPENLBM_C_API int openlbm_solve_steady_spec(const OpenLBMHandle* handle, const double* f_spec,
                                            double* x_spec, double tol, int max_iter, int restart,
                                            int solver_type, OpenLBMSolveInfo* info);

/**
 * Same as openlbm_solve_steady_spec_ex(), with explicit selection of the convergence
 * residual norm: OPENLBM_NORM_ENERGY_SCALED (0, physically balanced dry-energy norm)
 * or OPENLBM_NORM_UNSCALED (1, legacy raw Euclidean 2-norm tol contract).
 * Both physical and gauge-pinned residuals in info_ex are scaled consistently with
 * residual_norm. See openlbm_solve_steady_spec_ex() for info_ex->struct_size rules.
 */
OPENLBM_C_API int openlbm_solve_steady_spec_with_norm(const OpenLBMHandle* handle,
                                                      const double* f_spec, double* x_spec,
                                                      double tol, int max_iter, int restart,
                                                      int solver_type, int residual_norm,
                                                      OpenLBMSolveInfoEx* info_ex);

/**
 * Compute per-equation energy-scaled residuals (vor, div, T, pi) and unscaled
 * Euclidean 2-norm residuals for any spectral (f_spec, x_spec) pair.
 * - f_spec[state_size]: forcing tendency vector.
 * - x_spec[state_size]: spectral perturbation vector.
 * - diag: output diagnostic struct (must be non-NULL).
 */
OPENLBM_C_API int openlbm_compute_residual_diagnostics(const OpenLBMHandle* handle,
                                                       const double* f_spec, const double* x_spec,
                                                       OpenLBMResidualDiagnostics* diag);

/**
 * Convenience grid-to-grid steady solver for L(x) + f = 0.
 * Preserves the v0.1 unscaled Euclidean 2-norm tol contract (OPENLBM_NORM_UNSCALED);
 * use openlbm_solve_steady_grid_with_norm() with OPENLBM_NORM_ENERGY_SCALED for
 * physically balanced energy-scaled convergence gating.
 * Any forcing pointer may be NULL (zero). Any output pointer may be NULL.
 * - f_vor, f_div [nlev, nlat, nlon] [s^-2]
 * - f_T          [nlev, nlat, nlon] [K s^-1]
 * - f_ps         [nlat, nlon]       [Pa s^-1 if f_ps_is_pa!=0, else s^-1 for d(ln ps)/dt]
 * - out_u, out_v, out_vor, out_div, out_T [nlev, nlat, nlon]; out_ps [nlat, nlon] [Pa]
 */
OPENLBM_C_API int openlbm_solve_steady_grid(const OpenLBMHandle* handle, const double* f_vor,
                                            const double* f_div, const double* f_T,
                                            const double* f_ps, int f_ps_is_pa, double tol,
                                            int max_iter, int restart, int solver_type,
                                            double* out_u, double* out_v, double* out_vor,
                                            double* out_div, double* out_T, double* out_ps,
                                            OpenLBMSolveInfo* info);

/**
 * Same as openlbm_solve_steady_grid_ex(), with explicit selection of the convergence
 * residual norm: OPENLBM_NORM_ENERGY_SCALED (0) or OPENLBM_NORM_UNSCALED (1),
 * sized OpenLBMSolveInfoEx diagnostics (may be NULL), and an optional residual
 * diagnostics output struct (may be NULL).
 * See openlbm_solve_steady_spec_ex() for info_ex->struct_size rules.
 */
OPENLBM_C_API int openlbm_solve_steady_grid_with_norm(
    const OpenLBMHandle* handle, const double* f_vor, const double* f_div, const double* f_T,
    const double* f_ps, int f_ps_is_pa, double tol, int max_iter, int restart, int solver_type,
    int residual_norm, double* out_u, double* out_v, double* out_vor, double* out_div,
    double* out_T, double* out_ps, OpenLBMSolveInfoEx* info_ex, OpenLBMResidualDiagnostics* diag);

/**
 * Return 1 if openlbm_integrate_spec() and openlbm_integrate_spec_ex() (as well
 * as their grid wrappers) skip the trailing tendency-residual operator evaluation
 * when the info output pointer is NULL, and 0 otherwise.
 *
 * Exporting this symbol advertises that passing NULL info avoids the extra
 * trailing matvec, allowing callers (such as chunked trajectory drivers) to
 * aggregate truthful matvec counts on both current and older native libraries.
 */
OPENLBM_C_API int openlbm_integrate_skips_null_info(void);

/**
 * Integrate dx/dt = L(x) + f in spectral space for nsteps steps of size dt [s].
 * - x0_spec[state_size]: optional initial spectral state (NULL = zero).
 * - f_spec[state_size]: optional constant forcing spectral vector (NULL = zero).
 * - dt: time step [s] (> 0).
 * - nsteps: number of steps (>= 0).
 * - scheme: OPENLBM_SCHEME_SEMI_IMPLICIT (0) or OPENLBM_SCHEME_RK4 (1).
 * - x_out_spec[state_size]: output final spectral state (may overlap x0_spec or f_spec).
 * - info: optional diagnostic struct (may be NULL).
 */
OPENLBM_C_API int openlbm_integrate_spec(const OpenLBMHandle* handle, const double* x0_spec,
                                         const double* f_spec, double dt, int nsteps, int scheme,
                                         double* x_out_spec, OpenLBMSolveInfo* info);

/**
 * Convenience grid-to-grid time integration starting from zero perturbation
 * with constant forcing (f_vor, f_div, f_T, f_ps).
 * For non-zero initial grid states or multi-chunk restarts, use
 * openlbm_integrate_grid_from_state_ex().
 */
OPENLBM_C_API int openlbm_integrate_grid(const OpenLBMHandle* handle, const double* f_vor,
                                         const double* f_div, const double* f_T, const double* f_ps,
                                         int f_ps_is_pa, double dt, int nsteps, int scheme,
                                         double* out_u, double* out_v, double* out_vor,
                                         double* out_div, double* out_T, double* out_ps,
                                         OpenLBMSolveInfo* info);

/**
 * Extended steady-state spectral solver returning sized OpenLBMSolveInfoEx diagnostics
 * (including physical vs. gauge-pinned residual fields) directly in the same call.
 * Intentionally preserves the legacy v0.1 OPENLBM_NORM_UNSCALED convergence-gating
 * norm for backward compatibility; use openlbm_solve_steady_spec_with_norm() with
 * OPENLBM_NORM_ENERGY_SCALED for physically balanced energy-scaled convergence gating
 * (matching the Python DryLBM default).
 * - info_ex: optional extended diagnostic output struct (may be NULL). When non-NULL,
 *   the caller MUST initialize info_ex->struct_size = sizeof(OpenLBMSolveInfoEx) before
 *   calling. At most min(info_ex->struct_size, sizeof(OpenLBMSolveInfoEx)) bytes are
 *   written; if info_ex->struct_size exceeds sizeof(OpenLBMSolveInfoEx), trailing bytes
 *   are zero-filled and info_ex->struct_size is updated to the number of bytes populated.
 *   Returns -1 if info_ex != NULL and info_ex->struct_size < sizeof(size_t).
 */
OPENLBM_C_API int openlbm_solve_steady_spec_ex(const OpenLBMHandle* handle, const double* f_spec,
                                               double* x_spec, double tol, int max_iter,
                                               int restart, int solver_type,
                                               OpenLBMSolveInfoEx* info_ex);

/**
 * Extended grid-to-grid steady solver returning sized OpenLBMSolveInfoEx diagnostics
 * directly in the same call (see openlbm_solve_steady_spec_ex() for info_ex rules).
 * Intentionally preserves the legacy v0.1 OPENLBM_NORM_UNSCALED convergence-gating
 * norm for backward compatibility; use openlbm_solve_steady_grid_with_norm() with
 * OPENLBM_NORM_ENERGY_SCALED for physically balanced energy-scaled convergence gating
 * (matching the Python DryLBM default).
 */
OPENLBM_C_API int openlbm_solve_steady_grid_ex(const OpenLBMHandle* handle, const double* f_vor,
                                               const double* f_div, const double* f_T,
                                               const double* f_ps, int f_ps_is_pa, double tol,
                                               int max_iter, int restart, int solver_type,
                                               double* out_u, double* out_v, double* out_vor,
                                               double* out_div, double* out_T, double* out_ps,
                                               OpenLBMSolveInfoEx* info_ex);

/**
 * Extended spectral time integration returning sized OpenLBMSolveInfoEx diagnostics
 * directly in the same call (see openlbm_solve_steady_spec_ex() for info_ex rules).
 */
OPENLBM_C_API int openlbm_integrate_spec_ex(const OpenLBMHandle* handle, const double* x0_spec,
                                            const double* f_spec, double dt, int nsteps, int scheme,
                                            double* x_out_spec, OpenLBMSolveInfoEx* info_ex);

/**
 * Extended grid-to-grid time integration starting from zero perturbation,
 * returning sized OpenLBMSolveInfoEx diagnostics directly in the same call
 * (see openlbm_solve_steady_spec_ex() for info_ex rules).
 * For non-zero initial grid states or multi-chunk restarts, use
 * openlbm_integrate_grid_from_state_ex().
 */
OPENLBM_C_API int openlbm_integrate_grid_ex(const OpenLBMHandle* handle, const double* f_vor,
                                            const double* f_div, const double* f_T,
                                            const double* f_ps, int f_ps_is_pa, double dt,
                                            int nsteps, int scheme, double* out_u, double* out_v,
                                            double* out_vor, double* out_div, double* out_T,
                                            double* out_ps, OpenLBMSolveInfoEx* info_ex);

/**
 * Extended grid-to-grid time integration starting from an optional initial grid
 * perturbation (x0_vor, x0_div, x0_T, x0_ps) with optional constant forcing
 * (f_vor, f_div, f_T, f_ps), returning grid outputs and sized OpenLBMSolveInfoEx
 * diagnostics in one call.
 * - Any initial state pointer (x0_vor, x0_div, x0_T, x0_ps) may be NULL (treated
 *   as zero). When at least one is non-NULL, the initial state is packed into
 *   spectral space via openlbm_state_grid_to_spec() (with x0_ps_is_pa != 0
 *   interpreting x0_ps in Pa and dividing by basic-state ps_bar, else ln(ps)).
 * - Any forcing pointer (f_vor, f_div, f_T, f_ps) may be NULL (treated as zero).
 * - Any output pointer (out_u, out_v, out_vor, out_div, out_T, out_ps) may be NULL.
 * - Output buffers may alias input buffers (e.g. out_vor == x0_vor) for in-place
 *   multi-chunk restarts because inputs are transformed before outputs are written.
 * - info_ex: optional extended diagnostic struct (may be NULL; see
 *   openlbm_solve_steady_spec_ex() for info_ex->struct_size rules).
 */
OPENLBM_C_API int openlbm_integrate_grid_from_state_ex(
    const OpenLBMHandle* handle, const double* x0_vor, const double* x0_div, const double* x0_T,
    const double* x0_ps, int x0_ps_is_pa, const double* f_vor, const double* f_div,
    const double* f_T, const double* f_ps, int f_ps_is_pa, double dt, int nsteps, int scheme,
    double* out_u, double* out_v, double* out_vor, double* out_div, double* out_T, double* out_ps,
    OpenLBMSolveInfoEx* info_ex);

#ifdef __cplusplus
}
#endif

#endif /* OPENLBM_C_API_HPP */
