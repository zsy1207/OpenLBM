#ifndef OPENLBM_CPU_DISPATCH_HPP
#define OPENLBM_CPU_DISPATCH_HPP

namespace openlbm::detail {

// Returns true when the current x86-64 CPU and OS support AVX2, FMA, OSXSAVE,
// and XCR0 XMM+YMM state (cached once on first call). Always false on non-x86-64
// targets or when dual-ISA dispatch is not compiled in.
bool cpu_supports_avx2_fma() noexcept;

// Returns true when runtime dispatch should route hot kernels to the AVX2+FMA
// translation units. Respects OPENLBM_SIMD ("sse2", "baseline", "off", "0")
// and the internal testing override hook.
bool use_avx2_fma() noexcept;

// Internal hook for unit tests to force the baseline SSE2 path on AVX2 hardware.
void set_force_baseline_for_testing(bool force_baseline) noexcept;

} // namespace openlbm::detail

#endif // OPENLBM_CPU_DISPATCH_HPP
