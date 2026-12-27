#if defined(_MSC_VER)
#pragma code_seg(".lbmavx2")
#endif
#define OPENLBM_KERNEL_NAMESPACE avx2
#define OPENLBM_AVX2_ANALYSIS_PANELS_TU 1
#include "spectral_kernels.cpp"
#if defined(_MSC_VER)
#pragma code_seg()
#endif
