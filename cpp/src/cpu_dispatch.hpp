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

// Returns true when the current x86-64 CPU and OS support the full instruction
// set required by the AVX2+FMA translation units (cached once on first call).
// Always false on non-x86-64 targets or when dual-ISA dispatch is not compiled in.
bool cpu_supports_avx2_fma() noexcept;

// Returns true when runtime dispatch should route hot kernels to the AVX2+FMA
// translation units. Respects OPENLBM_SIMD ("sse2", "baseline", "off", "0")
// and the internal testing override hook.
bool use_avx2_fma() noexcept;

// Returns true when the opted-in AVX2+FMA horizontal-reduction forward Legendre
// analysis panels should be used. Requires use_avx2_fma() == true AND either
// OPENLBM_SIMD="avx2-fma-panels" (case-insensitive) or the internal testing
// override hook. Disabled by default to preserve established checkpoint identity.
bool use_avx2_fma_analysis_panels() noexcept;

// Internal hook for unit tests to force the baseline SSE2 path on AVX2 hardware.
void set_force_baseline_for_testing(bool force_baseline) noexcept;

// Internal hook for unit tests to enable/disable the opted-in AVX2+FMA
// horizontal-reduction analysis panels on AVX2 hardware.
void set_avx2_fma_analysis_panels_for_testing(bool enable) noexcept;

} // namespace openlbm::detail

#endif // OPENLBM_CPU_DISPATCH_HPP
