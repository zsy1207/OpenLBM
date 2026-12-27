#pragma once

#if defined(OPENLBM_PORTABLE_BASELINE_TU) &&                                                       \
    (defined(__AVX__) || defined(__AVX2__) || defined(__F16C__))
#error "Portable baseline translation unit must not be compiled with AVX, AVX2, or F16C enabled."
#endif

#if defined(OPENLBM_ENABLE_AVX2_DISPATCH) && !defined(OPENLBM_ZONAL_F16C_TU) && defined(__F16C__)
#error "Ordinary portable AVX2 translation unit must not be compiled with F16C enabled."
#endif

#if defined(_MSC_VER) && defined(OPENLBM_PORTABLE_BASELINE_TU)
#pragma code_seg(".lbmbase")
#endif
