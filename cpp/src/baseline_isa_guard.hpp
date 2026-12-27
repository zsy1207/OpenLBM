#pragma once

#if defined(OPENLBM_BASELINE_ISA_GUARD) && (defined(__AVX__) || defined(__AVX2__))
#error "Portable baseline translation units must not be compiled with AVX or AVX2 enabled"
#endif
