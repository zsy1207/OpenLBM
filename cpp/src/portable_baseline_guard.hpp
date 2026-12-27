#pragma once

#if defined(OPENLBM_PORTABLE_BASELINE_TU) && (defined(__AVX__) || defined(__AVX2__))
#error "Portable x86-64 baseline translation units must not be compiled with AVX or AVX2 enabled"
#endif
