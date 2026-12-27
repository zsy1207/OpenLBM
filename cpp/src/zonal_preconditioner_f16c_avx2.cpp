#if defined(_MSC_VER)
#pragma code_seg(".lbmavx2")
#endif
#define OPENLBM_KERNEL_NAMESPACE avx2
#define OPENLBM_ZONAL_F16C_TU 1
#include "zonal_preconditioner_kernels.cpp"
#if defined(_MSC_VER)
#pragma code_seg()
#endif
