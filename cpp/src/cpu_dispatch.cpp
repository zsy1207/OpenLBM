#include "cpu_dispatch.hpp"

#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(OPENLBM_WHEEL_C_ABI_ONLY)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if defined(OPENLBM_ENABLE_AVX2_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

namespace openlbm::detail {

namespace {

std::atomic<bool> g_force_baseline_for_testing{false};

#if defined(OPENLBM_ENABLE_AVX2_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))

bool detect_avx2_fma_hardware() noexcept {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }

    __cpuid(regs, 1);
    const std::uint32_t ecx1 = static_cast<std::uint32_t>(regs[2]);
    constexpr std::uint32_t kBitFma = 1u << 12;
    constexpr std::uint32_t kBitOsxsave = 1u << 27;
    constexpr std::uint32_t kBitAvx = 1u << 28;
    if ((ecx1 & (kBitFma | kBitOsxsave | kBitAvx)) != (kBitFma | kBitOsxsave | kBitAvx)) {
        return false;
    }

    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ULL) != 0x6ULL) {
        return false;
    }

    __cpuidex(regs, 7, 0);
    const std::uint32_t ebx7 = static_cast<std::uint32_t>(regs[1]);
    constexpr std::uint32_t kBitAvx2 = 1u << 5;
    return (ebx7 & kBitAvx2) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7u) {
        return false;
    }

    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    constexpr unsigned int kBitFma = 1u << 12;
    constexpr unsigned int kBitOsxsave = 1u << 27;
    constexpr unsigned int kBitAvx = 1u << 28;
    if ((ecx & (kBitFma | kBitOsxsave | kBitAvx)) != (kBitFma | kBitOsxsave | kBitAvx)) {
        return false;
    }

    std::uint32_t xcr0_lo = 0;
    std::uint32_t xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
    if ((xcr0_lo & 0x6u) != 0x6u) {
        return false;
    }

    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    constexpr unsigned int kBitAvx2 = 1u << 5;
    return (ebx & kBitAvx2) != 0;
#else
    return false;
#endif
}

bool equals_ignore_case(const char* a, const char* b) noexcept {
    while (*a != '\0' && *b != '\0') {
        const unsigned char ca = static_cast<unsigned char>(*a++);
        const unsigned char cb = static_cast<unsigned char>(*b++);
        if (std::tolower(ca) != std::tolower(cb)) {
            return false;
        }
    }
    return *a == '\0' && *b == '\0';
}

bool detect_env_force_baseline() noexcept {
    const char* env_val = nullptr;
#if defined(OPENLBM_WHEEL_C_ABI_ONLY)
    constexpr DWORD env_capacity = 64;
    wchar_t wide_buf[env_capacity] = {};
    char env_buf[env_capacity] = {};
    const DWORD env_len = GetEnvironmentVariableW(L"OPENLBM_SIMD", wide_buf, env_capacity);
    if (env_len > 0 && env_len < env_capacity) {
        bool ascii = true;
        for (DWORD i = 0; i < env_len; ++i) {
            const auto c = static_cast<unsigned int>(wide_buf[i]);
            if (c > 0x7fU) {
                ascii = false;
                break;
            }
            env_buf[i] = static_cast<char>(c);
        }
        if (ascii) {
            env_val = env_buf;
        }
    }
#elif defined(_MSC_VER)
    char env_buf[64] = {};
    std::size_t env_len = 0;
    if (getenv_s(&env_len, env_buf, sizeof(env_buf), "OPENLBM_SIMD") == 0 && env_len > 1) {
        env_val = env_buf;
    }
#else
    env_val = std::getenv("OPENLBM_SIMD");
#endif
    if (env_val == nullptr || env_val[0] == '\0') {
        return false;
    }
    return equals_ignore_case(env_val, "sse2") || equals_ignore_case(env_val, "baseline") ||
           equals_ignore_case(env_val, "off") || equals_ignore_case(env_val, "0");
}

#endif // defined(OPENLBM_ENABLE_AVX2_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))

} // namespace

bool cpu_supports_avx2_fma() noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))
    static const bool supported = detect_avx2_fma_hardware();
    return supported;
#else
    return false;
#endif
}

bool use_avx2_fma() noexcept {
#if defined(OPENLBM_ENABLE_AVX2_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))
    if (!cpu_supports_avx2_fma()) {
        return false;
    }
    static const bool env_force_baseline = detect_env_force_baseline();
    if (env_force_baseline) {
        return false;
    }
    return !g_force_baseline_for_testing.load(std::memory_order_relaxed);
#else
    return false;
#endif
}

void set_force_baseline_for_testing(bool force_baseline) noexcept {
    g_force_baseline_for_testing.store(force_baseline, std::memory_order_relaxed);
}

} // namespace openlbm::detail
