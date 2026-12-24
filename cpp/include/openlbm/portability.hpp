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
#  if defined(_MSC_VER)
#    define OPENLBM_RESTRICT __restrict
#  elif defined(__GNUC__) || defined(__clang__)
#    define OPENLBM_RESTRICT __restrict__
#  else
#    define OPENLBM_RESTRICT
#  endif
#endif

#endif  // OPENLBM_PORTABILITY_HPP
