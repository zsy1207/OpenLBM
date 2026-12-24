#include "cpu_dispatch.hpp"

#if defined(OPENLBM_ENABLE_RUNTIME_AVX2) && (defined(__x86_64__) || defined(_M_X64))

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif

namespace openlbm::detail {

namespace {

bool env_disables_avx2() noexcept {
    const char* env_val = nullptr;
#if defined(_MSC_VER)
    char env_buf[64] = {};
    std::size_t env_len = 0;
    if (getenv_s(&env_len, env_buf, sizeof(env_buf), "OPENLBM_DISABLE_AVX2") == 0 && env_len > 1) {
        env_val = env_buf;
    }
#else
    env_val = std::getenv("OPENLBM_DISABLE_AVX2");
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
    // Accept case-insensitive "true", "yes", "on" as disable flags.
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
    unsigned int max_leaf = 0;
    unsigned int leaf1_ecx = 0;
    unsigned int leaf7_ebx = 0;

#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    max_leaf = static_cast<unsigned int>(regs[0]);
    if (max_leaf < 7u) {
        return false;
    }
    __cpuid(regs, 1);
    leaf1_ecx = static_cast<unsigned int>(regs[2]);
    __cpuidex(regs, 7, 0);
    leaf7_ebx = static_cast<unsigned int>(regs[1]);
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) == 0 || eax < 7u) {
        return false;
    }
    max_leaf = eax;
    (void)max_leaf;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) {
        return false;
    }
    leaf1_ecx = ecx;
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) == 0) {
        return false;
    }
    leaf7_ebx = ebx;
#else
    return false;
#endif

    // Leaf 1 ECX: bit 12 = FMA, bit 27 = OSXSAVE, bit 28 = AVX.
    constexpr unsigned int kFmaBit = 1u << 12;
    constexpr unsigned int kOsxsaveBit = 1u << 27;
    constexpr unsigned int kAvxBit = 1u << 28;
    // Leaf 7 subleaf 0 EBX: bit 5 = AVX2.
    constexpr unsigned int kAvx2Bit = 1u << 5;

    if ((leaf1_ecx & (kFmaBit | kOsxsaveBit | kAvxBit)) != (kFmaBit | kOsxsaveBit | kAvxBit)) {
        return false;
    }
    if ((leaf7_ebx & kAvx2Bit) == 0u) {
        return false;
    }

    // Verify OS saves both XMM (bit 1) and YMM (bit 2) register state via XGETBV(0).
    std::uint64_t xcr0 = 0;
#if defined(_MSC_VER)
    xcr0 = _xgetbv(0);
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int xcr0_lo = 0;
    unsigned int xcr0_hi = 0;
    // Emit raw XGETBV opcode (0F 01 D0) so baseline -march=x86-64 builds do not
    // require -mxsave in the assembler while OSXSAVE has already been verified above.
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0"
                         : "=a"(xcr0_lo), "=d"(xcr0_hi)
                         : "c"(0u));
    xcr0 = (static_cast<std::uint64_t>(xcr0_hi) << 32) | static_cast<std::uint64_t>(xcr0_lo);
#endif
    constexpr std::uint64_t kXmmYmmStateBits = 0x6ULL;
    return (xcr0 & kXmmYmmStateBits) == kXmmYmmStateBits;
}

bool detect_avx2_fma_once() noexcept {
    if (env_disables_avx2()) {
        return false;
    }
    return cpu_supports_avx2_fma();
}

}  // namespace

bool use_avx2_fma() noexcept {
    static const bool enabled = detect_avx2_fma_once();
    return enabled;
}

}  // namespace openlbm::detail

#endif  // defined(OPENLBM_ENABLE_RUNTIME_AVX2) && (defined(__x86_64__) || defined(_M_X64))
