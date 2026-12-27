#ifndef OPENLBM_CPU_DISPATCH_HPP
#define OPENLBM_CPU_DISPATCH_HPP

#include <cstdint>

namespace openlbm::detail {

// Raw CPUID / XCR0 register snapshot used to evaluate x86-64 ISA eligibility.
struct CpuIdFeatures {
    std::uint32_t max_basic_leaf = 0;
    std::uint32_t leaf1_ecx = 0;
    std::uint64_t xcr0 = 0;
    std::uint32_t leaf7_ebx = 0;
    std::uint32_t max_ext_leaf = 0;
    std::uint32_t ext1_ecx = 0;
};

// Evaluates whether a CPUID/XCR0 snapshot supports all instructions permitted
// in the AVX2+FMA translation units. When require_msvc_arch_avx2_extensions is
// true (MSVC /arch:AVX2), also requires F16C, MOVBE, POPCNT, BMI1, BMI2, and LZCNT.
bool cpuid_features_support_avx2_dispatch(const CpuIdFeatures& features,
                                          bool require_msvc_arch_avx2_extensions) noexcept;

// Evaluates whether a CPUID/XCR0 snapshot supports AVX2+FMA plus F16C (leaf 1
// ECX bit 29) required by F16C-enabled AVX2 translation units.
bool cpuid_features_support_f16c_dispatch(const CpuIdFeatures& features,
                                          bool require_msvc_arch_avx2_extensions) noexcept;

// Returns true when the current x86-64 CPU and OS support the full instruction
// set required by the AVX2+FMA translation units (cached once on first call).
// Always false on non-x86-64 targets or when dual-ISA dispatch is not compiled in.
bool cpu_supports_avx2_fma() noexcept;

// Returns true when the current x86-64 CPU and OS support AVX2+FMA and F16C
// (cached once on first call). Always false on non-x86-64 targets or when
// dual-ISA dispatch is not compiled in.
bool cpu_supports_avx2_fma_f16c() noexcept;

// Returns true when runtime dispatch should route hot kernels to the AVX2+FMA
// translation units. Respects OPENLBM_SIMD ("sse2", "baseline", "off", "0")
// and the internal testing override hook.
bool use_avx2_fma() noexcept;

// Returns true when runtime dispatch should route F16C-enabled kernels to the
// AVX2+FMA+F16C translation units. Requires cpu_supports_avx2_fma_f16c() and
// respects OPENLBM_SIMD ("sse2", "baseline", "off", "0") and testing overrides.
bool use_avx2_fma_f16c() noexcept;

// Returns true when the opted-in AVX2+FMA horizontal-reduction forward Legendre
// analysis panels should be used. Requires use_avx2_fma() == true AND either
// OPENLBM_SIMD="avx2-fma-panels" (case-insensitive) or the internal testing
// override hook. Disabled by default to preserve established checkpoint identity.
bool use_avx2_fma_analysis_panels() noexcept;

// Returns true when the opted-in AVX2+FMA exact-order packed forward Legendre
// analysis kernels should be used. Requires use_avx2_fma() == true,
// use_avx2_fma_analysis_panels() == false, AND either
// OPENLBM_SIMD="avx2-fma-packed" (case-insensitive) or the internal testing
// override hook. Disabled by default to preserve established checkpoint identity.
bool use_avx2_fma_analysis_packed() noexcept;

// Internal hook for unit tests to force the baseline SSE2 path on AVX2 hardware.
void set_force_baseline_for_testing(bool force_baseline) noexcept;

// Internal hook for unit tests to enable/disable the opted-in AVX2+FMA
// horizontal-reduction analysis panels on AVX2 hardware.
void set_avx2_fma_analysis_panels_for_testing(bool enable) noexcept;

// Internal hook for unit tests to enable/disable the opted-in AVX2+FMA
// exact-order packed analysis kernels on AVX2 hardware.
void set_avx2_fma_analysis_packed_for_testing(bool enable) noexcept;

} // namespace openlbm::detail

// Shared dual-ISA kernel declaration and runtime dispatch helpers.
//
// Each dual-ISA kernel is compiled into openlbm::kernels::baseline and, when
// OPENLBM_ENABLE_AVX2_DISPATCH is defined, into openlbm::kernels::avx2.
// OPENLBM_DUAL_ISA_KERNEL / OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT declare the kernel
// once across active ISA namespaces and generate an inline openlbm::detail
// dispatch wrapper that evaluates openlbm::detail::use_avx2_fma() on each call.
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH)
#define OPENLBM_DETAIL_DECLARE_AVX2_KERNEL(ret_type, kernel_name, params, qualifiers)              \
    namespace openlbm::kernels::avx2 {                                                             \
    ret_type kernel_name params qualifiers;                                                        \
    }
#define OPENLBM_DETAIL_DISPATCH_CALL(kernel_name, args)                                            \
    return ::openlbm::detail::use_avx2_fma() ? ::openlbm::kernels::avx2::kernel_name args          \
                                             : ::openlbm::kernels::baseline::kernel_name args
#define OPENLBM_DETAIL_DISPATCH_F16C_CALL(kernel_name, args)                                       \
    return ::openlbm::detail::use_avx2_fma_f16c() ? ::openlbm::kernels::avx2::kernel_name args     \
                                                  : ::openlbm::kernels::baseline::kernel_name args
#define OPENLBM_DETAIL_DISPATCH_PANEL_CALL(kernel_name, panel_kernel_name, packed_kernel_name,     \
                                           args)                                                   \
    if (::openlbm::detail::use_avx2_fma_analysis_panels()) {                                       \
        return ::openlbm::kernels::avx2::panel_kernel_name args;                                   \
    }                                                                                              \
    if (::openlbm::detail::use_avx2_fma_analysis_packed()) {                                       \
        return ::openlbm::kernels::avx2::packed_kernel_name args;                                  \
    }                                                                                              \
    OPENLBM_DETAIL_DISPATCH_CALL(kernel_name, args)
#else
#define OPENLBM_DETAIL_DECLARE_AVX2_KERNEL(ret_type, kernel_name, params, qualifiers)
#define OPENLBM_DETAIL_DISPATCH_CALL(kernel_name, args)                                            \
    return ::openlbm::kernels::baseline::kernel_name args
#define OPENLBM_DETAIL_DISPATCH_F16C_CALL(kernel_name, args)                                       \
    return ::openlbm::kernels::baseline::kernel_name args
#define OPENLBM_DETAIL_DISPATCH_PANEL_CALL(kernel_name, panel_kernel_name, packed_kernel_name,     \
                                           args)                                                   \
    return ::openlbm::kernels::baseline::kernel_name args
#endif

// Dispatches a call to openlbm::kernels::avx2::kernel_name(...) when dual-ISA
// dispatch is enabled and active, or openlbm::kernels::baseline::kernel_name(...)
// otherwise. Valid for both void and value-returning kernels.
#define OPENLBM_DISPATCH_KERNEL(kernel_name, ...)                                                  \
    OPENLBM_DETAIL_DISPATCH_CALL(kernel_name, (__VA_ARGS__))

// Declares a dual-ISA kernel in openlbm::kernels::baseline and (under
// OPENLBM_ENABLE_AVX2_DISPATCH) openlbm::kernels::avx2. Must be invoked at
// global namespace scope.
#define OPENLBM_DETAIL_DECLARE_DUAL_ISA_KERNEL(ret_type, kernel_name, params, qualifiers)          \
    namespace openlbm::kernels::baseline {                                                         \
    ret_type kernel_name params qualifiers;                                                        \
    }                                                                                              \
    OPENLBM_DETAIL_DECLARE_AVX2_KERNEL(ret_type, kernel_name, params, qualifiers)

// Declares a dual-ISA kernel and defines its inline runtime-dispatch wrapper in
// openlbm::detail. Must be invoked at global namespace scope and terminated
// with a semicolon.
#define OPENLBM_DETAIL_DUAL_ISA_KERNEL(ret_type, dispatch_name, kernel_name, params, args,         \
                                       qualifiers)                                                 \
    OPENLBM_DETAIL_DECLARE_DUAL_ISA_KERNEL(ret_type, kernel_name, params, qualifiers)              \
    namespace openlbm::detail {                                                                    \
    inline ret_type dispatch_name params qualifiers {                                              \
        OPENLBM_DETAIL_DISPATCH_CALL(kernel_name, args);                                           \
    }                                                                                              \
    }                                                                                              \
    static_assert(true)

#define OPENLBM_DUAL_ISA_KERNEL(ret_type, dispatch_name, kernel_name, params, args)                \
    OPENLBM_DETAIL_DUAL_ISA_KERNEL(ret_type, dispatch_name, kernel_name, params, args, )

#define OPENLBM_DUAL_ISA_KERNEL_NOEXCEPT(ret_type, dispatch_name, kernel_name, params, args)       \
    OPENLBM_DETAIL_DUAL_ISA_KERNEL(ret_type, dispatch_name, kernel_name, params, args, noexcept)

#define OPENLBM_DETAIL_DUAL_ISA_F16C_KERNEL(ret_type, dispatch_name, kernel_name, params, args,    \
                                            qualifiers)                                            \
    OPENLBM_DETAIL_DECLARE_DUAL_ISA_KERNEL(ret_type, kernel_name, params, qualifiers)              \
    namespace openlbm::detail {                                                                    \
    inline ret_type dispatch_name params qualifiers {                                              \
        OPENLBM_DETAIL_DISPATCH_F16C_CALL(kernel_name, args);                                      \
    }                                                                                              \
    }                                                                                              \
    static_assert(true)

#define OPENLBM_DUAL_ISA_F16C_KERNEL(ret_type, dispatch_name, kernel_name, params, args)           \
    OPENLBM_DETAIL_DUAL_ISA_F16C_KERNEL(ret_type, dispatch_name, kernel_name, params, args, )

#define OPENLBM_DUAL_ISA_F16C_KERNEL_NOEXCEPT(ret_type, dispatch_name, kernel_name, params, args)  \
    OPENLBM_DETAIL_DUAL_ISA_F16C_KERNEL(ret_type, dispatch_name, kernel_name, params, args,        \
                                        noexcept)

// Declares a dual-ISA kernel plus opt-in AVX2+FMA analysis-panel and packed
// variants in openlbm::kernels::avx2 (under OPENLBM_ENABLE_AVX2_DISPATCH) and
// defines its inline runtime-dispatch wrapper in openlbm::detail. Must be
// invoked at global namespace scope and terminated with a semicolon.
#define OPENLBM_DETAIL_DUAL_ISA_PANEL_KERNEL(ret_type, dispatch_name, kernel_name,                 \
                                             panel_kernel_name, packed_kernel_name, params, args,  \
                                             qualifiers)                                           \
    OPENLBM_DETAIL_DECLARE_DUAL_ISA_KERNEL(ret_type, kernel_name, params, qualifiers)              \
    OPENLBM_DETAIL_DECLARE_AVX2_KERNEL(ret_type, panel_kernel_name, params, qualifiers)            \
    OPENLBM_DETAIL_DECLARE_AVX2_KERNEL(ret_type, packed_kernel_name, params, qualifiers)           \
    namespace openlbm::detail {                                                                    \
    inline ret_type dispatch_name params qualifiers {                                              \
        OPENLBM_DETAIL_DISPATCH_PANEL_CALL(kernel_name, panel_kernel_name, packed_kernel_name,     \
                                           args);                                                  \
    }                                                                                              \
    }                                                                                              \
    static_assert(true)

#define OPENLBM_DUAL_ISA_PANEL_KERNEL_NOEXCEPT(                                                    \
    ret_type, dispatch_name, kernel_name, panel_kernel_name, packed_kernel_name, params, args)     \
    OPENLBM_DETAIL_DUAL_ISA_PANEL_KERNEL(ret_type, dispatch_name, kernel_name, panel_kernel_name,  \
                                         packed_kernel_name, params, args, noexcept)

#endif // OPENLBM_CPU_DISPATCH_HPP
