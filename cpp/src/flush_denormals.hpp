#ifndef OPENLBM_FLUSH_DENORMALS_HPP
#define OPENLBM_FLUSH_DENORMALS_HPP

#include <cstdint>

#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64) ||                                  \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
#define OPENLBM_HAS_X86_MXCSR 1
#include <xmmintrin.h>
#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE3__)
#define OPENLBM_HAS_X86_DAZ 1
#if defined(__SSE3__) || defined(_M_X64)
#include <pmmintrin.h>
#endif
#else
#define OPENLBM_HAS_X86_DAZ 0
#endif
#else
#define OPENLBM_HAS_X86_MXCSR 0
#define OPENLBM_HAS_X86_DAZ 0
#endif

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#define OPENLBM_HAS_AARCH64_FPCR 1
#else
#define OPENLBM_HAS_AARCH64_FPCR 0
#endif

namespace openlbm::detail {

// Thread-local RAII guard that flushes subnormals inside float32 preconditioner kernels
// and restores the calling thread's FP control register on scope exit.
//
// Platform behavior:
// - x86_64 (GCC/Clang __x86_64__, MSVC _M_X64) and SSE3+ (__SSE3__):
//   enables both FTZ (_MM_FLUSH_ZERO_ON) and DAZ (MXCSR bit 6) in MXCSR.
// - 32-bit x86 with SSE/SSE2 but without __SSE3__ (__SSE__ or MSVC _M_IX86_FP >= 1):
//   enables FTZ only and intentionally omits DAZ, because pre-DAZ SSE/early-SSE2
//   CPUs lack bit 6 in MXCSR_MASK and raise #GP on LDMXCSR if DAZ is set.
// - AArch64 (__aarch64__ on GCC/Clang):
//   sets FPCR bit 24 (FZ), which flushes both denormal inputs and outputs.
// - Other targets (including MSVC ARM64 _M_ARM64 and non-SSE ISAs):
//   compiles cleanly as a no-op with standard IEEE-754 gradual underflow.
struct ScopedFlushDenormals {
    ScopedFlushDenormals() noexcept {
#if OPENLBM_HAS_X86_MXCSR
        prev_mxcsr_ = _mm_getcsr();
        unsigned int flush_bits = _MM_FLUSH_ZERO_ON;
#if OPENLBM_HAS_X86_DAZ
#ifdef _MM_DENORMALS_ZERO_ON
        flush_bits |= _MM_DENORMALS_ZERO_ON;
#else
        // MXCSR bit 6 (DAZ): architecturally supported on all x86_64 CPUs
        // even when compiling for baseline -march=x86-64 without -msse3.
        flush_bits |= 0x0040U;
#endif
#endif
        _mm_setcsr(prev_mxcsr_ | flush_bits);
#elif OPENLBM_HAS_AARCH64_FPCR
        std::uint64_t fpcr = 0;
        asm volatile("mrs %0, fpcr" : "=r"(fpcr));
        prev_fpcr_ = fpcr;
        const std::uint64_t next_fpcr = fpcr | (1ULL << 24);
        asm volatile("msr fpcr, %0" : : "r"(next_fpcr));
#endif
    }

    ~ScopedFlushDenormals() noexcept {
#if OPENLBM_HAS_X86_MXCSR
        _mm_setcsr(prev_mxcsr_);
#elif OPENLBM_HAS_AARCH64_FPCR
        asm volatile("msr fpcr, %0" : : "r"(prev_fpcr_));
#endif
    }

    ScopedFlushDenormals(const ScopedFlushDenormals&) = delete;
    ScopedFlushDenormals& operator=(const ScopedFlushDenormals&) = delete;

private:
#if OPENLBM_HAS_X86_MXCSR
    unsigned int prev_mxcsr_ = 0;
#elif OPENLBM_HAS_AARCH64_FPCR
    std::uint64_t prev_fpcr_ = 0;
#endif
};

} // namespace openlbm::detail

#endif // OPENLBM_FLUSH_DENORMALS_HPP
