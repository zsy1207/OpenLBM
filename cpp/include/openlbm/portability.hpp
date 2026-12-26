#ifndef OPENLBM_PORTABILITY_HPP
#define OPENLBM_PORTABILITY_HPP

/*
 * Portable pointer-aliasing qualifier macro for OpenLBM public headers and
 * implementation files.
 *
 * Expands to __restrict on MSVC, __restrict__ on GCC/Clang, and empty on
 * other compilers. Safe to use in installed public headers consumed by
 * downstream projects that do not inherit OpenLBM's PRIVATE CMake definitions.
 */
#ifndef OPENLBM_RESTRICT
#if defined(_MSC_VER)
#define OPENLBM_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define OPENLBM_RESTRICT __restrict__
#else
#define OPENLBM_RESTRICT
#endif
#endif

/*
 * Portable loop-independence hint macro for innermost SIMD loops whose
 * pointer disjointness is proven by caller invariants but not statically
 * deducible through context structs.
 *
 * Expands to Clang's assume_safety pragma on Clang (checked first since Clang
 * also defines __GNUC__ or _MSC_VER), GCC's ivdep pragma on GCC, MSVC's
 * loop(ivdep) pragma on MSVC, and empty on other compilers. Works regardless
 * of whether OpenMP is enabled.
 */
#ifndef OPENLBM_SIMD_IVDEP
#if defined(__clang__)
#define OPENLBM_SIMD_IVDEP _Pragma("clang loop vectorize(assume_safety)")
#elif defined(__GNUC__)
#define OPENLBM_SIMD_IVDEP _Pragma("GCC ivdep")
#elif defined(_MSC_VER)
#define OPENLBM_SIMD_IVDEP __pragma(loop(ivdep))
#else
#define OPENLBM_SIMD_IVDEP
#endif
#endif

#endif // OPENLBM_PORTABILITY_HPP
