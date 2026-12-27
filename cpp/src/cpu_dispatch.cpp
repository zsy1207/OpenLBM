#include "baseline_isa_guard.hpp"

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

#if defined(OPENLBM_ENABLE_AVX2_DISPATCH) &&                                                       \
    (defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC)))
#define OPENLBM_X86_64_AVX2_DISPATCH 1
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#else
#define OPENLBM_X86_64_AVX2_DISPATCH 0
#endif

namespace openlbm::detail {

namespace {

std::atomic<bool> g_force_baseline_for_testing{false};
std::atomic<bool> g_enable_avx2_analysis_panels_for_testing{false};
std::atomic<bool> g_enable_avx2_analysis_packed_for_testing{false};
std::atomic<bool> g_force_avx2_analysis_legacy_for_testing{false};

#if OPENLBM_X86_64_AVX2_DISPATCH

bool detect_cpuid_features(CpuIdFeatures& features, bool& require_msvc_extensions) noexcept {
    features = CpuIdFeatures{};
#if defined(_MSC_VER)
    require_msvc_extensions = true;
    int regs[4] = {0, 0, 0, 0};
    __cpuid(regs, 0);
    features.max_basic_leaf = static_cast<std::uint32_t>(regs[0]);
    if (features.max_basic_leaf < 7u) {
        return false;
    }

    __cpuid(regs, 1);
    features.leaf1_ecx = static_cast<std::uint32_t>(regs[2]);
    constexpr std::uint32_t kBitOsxsave = 1u << 27;
    if ((features.leaf1_ecx & kBitOsxsave) == 0u) {
        return false;
    }

    features.xcr0 = static_cast<std::uint64_t>(_xgetbv(0));

    __cpuidex(regs, 7, 0);
    features.leaf7_ebx = static_cast<std::uint32_t>(regs[1]);

    __cpuid(regs, static_cast<int>(0x80000000u));
    features.max_ext_leaf = static_cast<std::uint32_t>(regs[0]);
    if (features.max_ext_leaf >= 0x80000001u) {
        __cpuid(regs, static_cast<int>(0x80000001u));
        features.ext1_ecx = static_cast<std::uint32_t>(regs[2]);
    }
    return true;
#elif defined(__GNUC__) || defined(__clang__)
    require_msvc_extensions = false;
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    features.max_basic_leaf = eax;
    if (features.max_basic_leaf < 7u) {
        return false;
    }

    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    features.leaf1_ecx = ecx;
    constexpr std::uint32_t kBitOsxsave = 1u << 27;
    if ((features.leaf1_ecx & kBitOsxsave) == 0u) {
        return false;
    }

    std::uint32_t xcr0_lo = 0;
    std::uint32_t xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
    features.xcr0 = (static_cast<std::uint64_t>(xcr0_hi) << 32) | xcr0_lo;

    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
    features.leaf7_ebx = ebx;
    return true;
#else
    require_msvc_extensions = false;
    return false;
#endif
}

bool detect_avx2_fma_hardware() noexcept {
    CpuIdFeatures features{};
    bool require_msvc_extensions = false;
    if (!detect_cpuid_features(features, require_msvc_extensions)) {
        return false;
    }
    return cpuid_features_support_avx2_dispatch(features, require_msvc_extensions);
}

bool detect_avx2_fma_f16c_hardware() noexcept {
    CpuIdFeatures features{};
    bool require_msvc_extensions = false;
    if (!detect_cpuid_features(features, require_msvc_extensions)) {
        return false;
    }
    return cpuid_features_support_avx2_f16c_dispatch(features, require_msvc_extensions);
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

struct EnvSimdConfig {
    bool force_baseline = false;
    bool avx2_analysis_panels = true;
    bool avx2_analysis_packed = false;
};

EnvSimdConfig detect_env_simd_config() noexcept {
    EnvSimdConfig cfg{};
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
        return cfg;
    }
    if (equals_ignore_case(env_val, "sse2") || equals_ignore_case(env_val, "baseline") ||
        equals_ignore_case(env_val, "off") || equals_ignore_case(env_val, "0")) {
        cfg.force_baseline = true;
        cfg.avx2_analysis_panels = false;
    } else if (equals_ignore_case(env_val, "auto") ||
               equals_ignore_case(env_val, "avx2-fma-panels")) {
        cfg.avx2_analysis_panels = true;
        cfg.avx2_analysis_packed = false;
    } else if (equals_ignore_case(env_val, "avx2-fma-packed")) {
        cfg.avx2_analysis_panels = false;
        cfg.avx2_analysis_packed = true;
    } else if (equals_ignore_case(env_val, "avx2-fma-legacy")) {
        cfg.avx2_analysis_panels = false;
        cfg.avx2_analysis_packed = false;
    }
    return cfg;
}

const EnvSimdConfig& cached_env_simd_config() noexcept {
    static const EnvSimdConfig cfg = detect_env_simd_config();
    return cfg;
}

#endif // OPENLBM_X86_64_AVX2_DISPATCH

} // namespace

bool cpuid_features_support_avx2_dispatch(const CpuIdFeatures& features,
                                          bool require_msvc_arch_avx2_extensions) noexcept {
    if (features.max_basic_leaf < 7u) {
        return false;
    }

    constexpr std::uint32_t kBitSse3 = 1u << 0;
    constexpr std::uint32_t kBitSsse3 = 1u << 9;
    constexpr std::uint32_t kBitFma = 1u << 12;
    constexpr std::uint32_t kBitSse41 = 1u << 19;
    constexpr std::uint32_t kBitSse42 = 1u << 20;
    constexpr std::uint32_t kBitMovbe = 1u << 22;
    constexpr std::uint32_t kBitPopcnt = 1u << 23;
    constexpr std::uint32_t kBitOsxsave = 1u << 27;
    constexpr std::uint32_t kBitAvx = 1u << 28;
    constexpr std::uint32_t kBitF16c = 1u << 29;

    constexpr std::uint32_t kRequiredLeaf1 =
        kBitSse3 | kBitSsse3 | kBitFma | kBitSse41 | kBitSse42 | kBitPopcnt | kBitOsxsave | kBitAvx;
    if ((features.leaf1_ecx & kRequiredLeaf1) != kRequiredLeaf1) {
        return false;
    }

    // XCR0 bit 1 (XMM) and bit 2 (YMM) must both be enabled by the OS.
    if ((features.xcr0 & 0x6ULL) != 0x6ULL) {
        return false;
    }

    constexpr std::uint32_t kBitBmi1 = 1u << 3;
    constexpr std::uint32_t kBitAvx2 = 1u << 5;
    constexpr std::uint32_t kBitBmi2 = 1u << 8;
    if ((features.leaf7_ebx & kBitAvx2) == 0u) {
        return false;
    }

    if (require_msvc_arch_avx2_extensions) {
        // MSVC /arch:AVX2 permits emitting F16C, MOVBE, BMI1, BMI2, and LZCNT
        // in addition to SSE3..SSE4.2, POPCNT, AVX, FMA, and AVX2.
        constexpr std::uint32_t kMsvcLeaf1Extra = kBitMovbe | kBitF16c;
        if ((features.leaf1_ecx & kMsvcLeaf1Extra) != kMsvcLeaf1Extra) {
            return false;
        }
        constexpr std::uint32_t kMsvcLeaf7Extra = kBitBmi1 | kBitBmi2;
        if ((features.leaf7_ebx & kMsvcLeaf7Extra) != kMsvcLeaf7Extra) {
            return false;
        }
        constexpr std::uint32_t kBitLzcnt = 1u << 5;
        if (features.max_ext_leaf < 0x80000001u || (features.ext1_ecx & kBitLzcnt) == 0u) {
            return false;
        }
    }

    return true;
}

bool cpuid_features_support_avx2_f16c_dispatch(const CpuIdFeatures& features,
                                               bool require_msvc_arch_avx2_extensions) noexcept {
    constexpr std::uint32_t kBitF16c = 1u << 29;
    return cpuid_features_support_avx2_dispatch(features, require_msvc_arch_avx2_extensions) &&
           ((features.leaf1_ecx & kBitF16c) != 0u);
}

bool cpu_supports_avx2_fma() noexcept {
#if OPENLBM_X86_64_AVX2_DISPATCH
    static const bool supported = detect_avx2_fma_hardware();
    return supported;
#else
    return false;
#endif
}

bool cpu_supports_avx2_fma_f16c() noexcept {
#if OPENLBM_X86_64_AVX2_DISPATCH
    static const bool supported = detect_avx2_fma_f16c_hardware();
    return supported;
#else
    return false;
#endif
}

bool use_avx2_fma() noexcept {
#if OPENLBM_X86_64_AVX2_DISPATCH
    if (!cpu_supports_avx2_fma()) {
        return false;
    }
    if (cached_env_simd_config().force_baseline) {
        return false;
    }
    return !g_force_baseline_for_testing.load(std::memory_order_relaxed);
#else
    return false;
#endif
}

bool use_avx2_fma_f16c() noexcept {
#if OPENLBM_X86_64_AVX2_DISPATCH
    if (!cpu_supports_avx2_fma_f16c()) {
        return false;
    }
    if (cached_env_simd_config().force_baseline) {
        return false;
    }
    return !g_force_baseline_for_testing.load(std::memory_order_relaxed);
#else
    return false;
#endif
}

bool use_avx2_fma_analysis_panels() noexcept {
#if OPENLBM_X86_64_AVX2_DISPATCH
    if (!use_avx2_fma()) {
        return false;
    }
    if (g_enable_avx2_analysis_panels_for_testing.load(std::memory_order_relaxed)) {
        return true;
    }
    if (g_force_avx2_analysis_legacy_for_testing.load(std::memory_order_relaxed) ||
        g_enable_avx2_analysis_packed_for_testing.load(std::memory_order_relaxed)) {
        return false;
    }
    return cached_env_simd_config().avx2_analysis_panels;
#else
    return false;
#endif
}

bool use_avx2_fma_analysis_packed() noexcept {
#if OPENLBM_X86_64_AVX2_DISPATCH
    if (!use_avx2_fma() || use_avx2_fma_analysis_panels()) {
        return false;
    }
    if (g_enable_avx2_analysis_packed_for_testing.load(std::memory_order_relaxed)) {
        return true;
    }
    if (g_force_avx2_analysis_legacy_for_testing.load(std::memory_order_relaxed)) {
        return false;
    }
    return cached_env_simd_config().avx2_analysis_packed;
#else
    return false;
#endif
}

void set_force_baseline_for_testing(bool force_baseline) noexcept {
    g_force_baseline_for_testing.store(force_baseline, std::memory_order_relaxed);
}

void set_avx2_fma_analysis_panels_for_testing(bool enable) noexcept {
    g_enable_avx2_analysis_panels_for_testing.store(enable, std::memory_order_relaxed);
}

void set_avx2_fma_analysis_packed_for_testing(bool enable) noexcept {
    g_enable_avx2_analysis_packed_for_testing.store(enable, std::memory_order_relaxed);
}

void set_avx2_fma_analysis_legacy_for_testing(bool enable) noexcept {
    g_force_avx2_analysis_legacy_for_testing.store(enable, std::memory_order_relaxed);
}

} // namespace openlbm::detail
