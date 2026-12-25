#pragma once

#ifdef __CUDACC__
#define SRE_HD __host__ __device__ inline
#define SRE_HD_PART __host__ __device__ __forceinline__
#define SRE_DEVICE __device__
// Mapped phase templates instantiate on the host for graph capture and on the device inside TeamMapping.
#define SRE_MAPPED _Pragma("nv_exec_check_disable")
#else
#include <math.h>
#define SRE_HD inline
#define SRE_HD_PART inline
#define SRE_DEVICE
#define SRE_MAPPED
#endif
