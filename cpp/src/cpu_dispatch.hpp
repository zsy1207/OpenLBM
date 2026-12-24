#ifndef OPENLBM_DETAIL_CPU_DISPATCH_HPP
#define OPENLBM_DETAIL_CPU_DISPATCH_HPP

#include <cstdint>

#if defined(__GNUC__) || defined(__clang__)
#  define OPENLBM_INTERNAL __attribute__((visibility("hidden")))
#  define OPENLBM_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#  define OPENLBM_INTERNAL
#  define OPENLBM_NOINLINE __declspec(noinline)
#else
#  define OPENLBM_INTERNAL
#  define OPENLBM_NOINLINE
#endif

namespace openlbm::detail {

struct CpuIdSnapshot {
    unsigned int max_leaf = 0;
    unsigned int leaf1_ecx = 0;
    unsigned int leaf7_ebx = 0;
    unsigned int max_ext_leaf = 0;
    unsigned int ext_leaf1_ecx = 0;
    std::uint64_t xcr0 = 0;
};

// Pure decision helper for x86-64 AVX2+FMA feature gating.
// Always requires CPUID max_leaf >= 7, SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT,
// XSAVE, OSXSAVE, AVX, FMA, AVX2, and XCR0 XMM+YMM (0x6) — covering every ISA
// feature implied by GCC/Clang `-mavx2 -mfma`.
// When require_msvc_avx2_extras is true (used on MSVC where `/arch:AVX2` also
// enables BMI1, BMI2, F16C, LZCNT, and MOVBE), every one of those features is
// gated as well.
OPENLBM_INTERNAL bool supports_avx2_fma_from_cpuid(
    const CpuIdSnapshot& snap,
    bool require_msvc_avx2_extras
) noexcept;

#if defined(OPENLBM_ENABLE_RUNTIME_AVX2) && (defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC)))
// Returns true if the host CPU and OS support the active compiler's AVX2+FMA ISA
// (verified once per process via CPUID + XGETBV) and OPENLBM_DISABLE_AVX2 is not set.
OPENLBM_INTERNAL bool use_avx2_fma() noexcept;
#else
inline bool use_avx2_fma() noexcept {
    return false;
}
#endif

}  // namespace openlbm::detail

#endif  // OPENLBM_DETAIL_CPU_DISPATCH_HPP
