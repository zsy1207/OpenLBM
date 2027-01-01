#if defined(_MSC_VER)
#pragma code_seg(".lbmavx2")
#endif
#if defined(_MSC_VER) && defined(__clang__)
// clang-cl rejects a command-line contract override alongside /fp:precise.
#pragma clang fp contract(off)
#endif
#define OPENLBM_KERNEL_NAMESPACE avx2
#include "ordered_kernels.cpp"
#if defined(_MSC_VER)
#pragma code_seg()
#endif
