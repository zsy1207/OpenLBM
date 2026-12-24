#ifndef OPENLBM_DETAIL_CPU_DISPATCH_HPP
#define OPENLBM_DETAIL_CPU_DISPATCH_HPP

namespace openlbm::detail {

#if defined(OPENLBM_ENABLE_RUNTIME_AVX2) && (defined(__x86_64__) || defined(_M_X64))
// Returns true if the host CPU and OS support AVX2 + FMA (verified once per process
// via CPUID + XGETBV) and OPENLBM_DISABLE_AVX2 is not set.
bool use_avx2_fma() noexcept;
#else
inline bool use_avx2_fma() noexcept {
    return false;
}
#endif

}  // namespace openlbm::detail

#endif  // OPENLBM_DETAIL_CPU_DISPATCH_HPP
