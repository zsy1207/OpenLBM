#include "cpu_dispatch.hpp"

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(OPENLBM_ENABLE_RUNTIME_AVX2) && (defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC)))
#  if defined(_MSC_VER)
#    include <intrin.h>
#  elif defined(__GNUC__) || defined(__clang__)
#    include <cpuid.h>
#  endif
#endif

namespace openlbm::detail {

bool supports_avx2_fma_from_cpuid(
    const CpuIdSnapshot& snap,
    bool require_msvc_avx2_extras
) noexcept {
    if (snap.max_leaf < 7u) {
        return false;
    }

    // Leaf 1 ECX bits:
    constexpr unsigned int kSse3Bit = 1u << 0;
    constexpr unsigned int kSsse3Bit = 1u << 9;
    constexpr unsigned int kFmaBit = 1u << 12;
    constexpr unsigned int kSse41Bit = 1u << 19;
    constexpr unsigned int kSse42Bit = 1u << 20;
    constexpr unsigned int kMovbeBit = 1u << 22;
    constexpr unsigned int kPopcntBit = 1u << 23;
    constexpr unsigned int kXsaveBit = 1u << 26;
    constexpr unsigned int kOsxsaveBit = 1u << 27;
    constexpr unsigned int kAvxBit = 1u << 28;
    constexpr unsigned int kF16cBit = 1u << 29;

    // Leaf 7 subleaf 0 EBX bits:
    constexpr unsigned int kBmi1Bit = 1u << 3;
    constexpr unsigned int kAvx2Bit = 1u << 5;
    constexpr unsigned int kBmi2Bit = 1u << 8;

    // Extended leaf 0x80000001 ECX bits:
    constexpr unsigned int kLzcntBit = 1u << 5;

    // GCC/Clang `-mavx2 -mfma` (and MSVC `/arch:AVX2`) enable SSE3, SSSE3,
    // SSE4.1, SSE4.2 (incl. CRC32), POPCNT, XSAVE, AVX, FMA, and AVX2.
    // VM/hypervisor CPUID masks can clear any of these bits independently, so
    // gate every ISA feature the compiler is allowed to emit.
    constexpr unsigned int kBaseLeaf1Mask =
        kSse3Bit | kSsse3Bit | kFmaBit | kSse41Bit | kSse42Bit |
        kPopcntBit | kXsaveBit | kOsxsaveBit | kAvxBit;
    if ((snap.leaf1_ecx & kBaseLeaf1Mask) != kBaseLeaf1Mask) {
        return false;
    }
    if ((snap.leaf7_ebx & kAvx2Bit) == 0u) {
        return false;
    }

    constexpr std::uint64_t kXmmYmmStateBits = 0x6ULL;
    if ((snap.xcr0 & kXmmYmmStateBits) != kXmmYmmStateBits) {
        return false;
    }

    if (require_msvc_avx2_extras) {
        constexpr unsigned int kMsvcLeaf1Mask = kMovbeBit | kF16cBit;
        constexpr unsigned int kMsvcLeaf7Mask = kBmi1Bit | kBmi2Bit;
        if ((snap.leaf1_ecx & kMsvcLeaf1Mask) != kMsvcLeaf1Mask) {
            return false;
        }
        if ((snap.leaf7_ebx & kMsvcLeaf7Mask) != kMsvcLeaf7Mask) {
            return false;
        }
        if (snap.max_ext_leaf < 0x80000001u || (snap.ext_leaf1_ecx & kLzcntBit) == 0u) {
            return false;
        }
    }

    return true;
}

#if defined(OPENLBM_ENABLE_RUNTIME_AVX2) && (defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC)))

namespace {

bool read_env_flag(const char* name) noexcept {
    const char* env_val = nullptr;
#if defined(_MSC_VER)
    char env_buf[64] = {};
    std::size_t env_len = 0;
    if (getenv_s(&env_len, env_buf, sizeof(env_buf), name) == 0 && env_len > 1) {
        env_val = env_buf;
    }
#else
    env_val = std::getenv(name);
#endif
    if (env_val == nullptr || env_val[0] == '\0') {
        return false;
    }
    if (std::strcmp(env_val, "1") == 0) {
        return true;
    }
    if (std::strcmp(env_val, "0") == 0) {
        return false;
    }
    char lower[16] = {};
    std::size_t n = 0;
    while (env_val[n] != '\0' && n + 1 < sizeof(lower)) {
        lower[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(env_val[n])));
        ++n;
    }
    lower[n] = '\0';
    return std::strcmp(lower, "true") == 0 ||
           std::strcmp(lower, "yes") == 0 ||
           std::strcmp(lower, "on") == 0;
}

bool cpu_supports_avx2_fma() noexcept {
    CpuIdSnapshot snap{};

#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    snap.max_leaf = static_cast<unsigned int>(regs[0]);
    if (snap.max_leaf < 7u) {
        return false;
    }
    __cpuid(regs, 1);
    snap.leaf1_ecx = static_cast<unsigned int>(regs[2]);
    __cpuidex(regs, 7, 0);
    snap.leaf7_ebx = static_cast<unsigned int>(regs[1]);

    __cpuid(regs, static_cast<int>(0x80000000u));
    snap.max_ext_leaf = static_cast<unsigned int>(regs[0]);
    if (snap.max_ext_leaf >= 0x80000001u) {
        __cpuid(regs, static_cast<int>(0x80000001u));
        snap.ext_leaf1_ecx = static_cast<unsigned int>(regs[2]);
    }
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) == 0 || eax < 7u) {
        return false;
    }
    snap.max_leaf = eax;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) {
        return false;
    }
    snap.leaf1_ecx = ecx;
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) == 0) {
        return false;
    }
    snap.leaf7_ebx = ebx;

    if (__get_cpuid(0x80000000u, &eax, &ebx, &ecx, &edx) != 0) {
        snap.max_ext_leaf = eax;
        if (snap.max_ext_leaf >= 0x80000001u &&
            __get_cpuid(0x80000001u, &eax, &ebx, &ecx, &edx) != 0) {
            snap.ext_leaf1_ecx = ecx;
        }
    }
#else
    return false;
#endif

    // Only execute XGETBV(0) after confirming CPUID.1:ECX.OSXSAVE[bit 27].
    constexpr unsigned int kOsxsaveBit = 1u << 27;
    if ((snap.leaf1_ecx & kOsxsaveBit) != 0u) {
#if defined(_MSC_VER)
        snap.xcr0 = _xgetbv(0);
#elif defined(__GNUC__) || defined(__clang__)
        unsigned int xcr0_lo = 0;
        unsigned int xcr0_hi = 0;
        // Emit raw XGETBV opcode (0F 01 D0) so baseline -march=x86-64 builds do not
        // require -mxsave in the assembler while OSXSAVE has already been verified above.
        __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0"
                             : "=a"(xcr0_lo), "=d"(xcr0_hi)
                             : "c"(0u));
        snap.xcr0 = (static_cast<std::uint64_t>(xcr0_hi) << 32) | static_cast<std::uint64_t>(xcr0_lo);
#endif
    }

#if defined(_MSC_VER)
    // Microsoft /arch:AVX2 enables AVX, AVX2, FMA, BMI1, BMI2, F16C, LZCNT, MOVBE, POPCNT.
    constexpr bool kRequireMsvcAvx2Extras = true;
#else
    // GCC/Clang compile *_avx2.cpp with -mavx2 -mfma only.
    constexpr bool kRequireMsvcAvx2Extras = false;
#endif
    return supports_avx2_fma_from_cpuid(snap, kRequireMsvcAvx2Extras);
}

bool detect_avx2_fma_once() noexcept {
    const bool disabled = read_env_flag("OPENLBM_DISABLE_AVX2");
    const bool enabled = !disabled && cpu_supports_avx2_fma();
    if (read_env_flag("OPENLBM_DISPATCH_TRACE")) {
        std::fprintf(stderr, "[openlbm] dispatch=%s\n", enabled ? "avx2" : "baseline");
        std::fflush(stderr);
    }
    return enabled;
}

}  // namespace

bool use_avx2_fma() noexcept {
    static const bool enabled = detect_avx2_fma_once();
    return enabled;
}

#endif  // defined(OPENLBM_ENABLE_RUNTIME_AVX2) && (defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC)))

}  // namespace openlbm::detail
