#if defined(_MSC_VER)
#pragma code_seg(".lbmavx2")
#endif
#define OPENLBM_KERNEL_NAMESPACE avx2
#include "zonal_preconditioner_kernels.cpp"
#if defined(_MSC_VER)
#pragma code_seg()
#endif
