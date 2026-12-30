#pragma once

#include "sre/runtime/host_device.hpp"

namespace sre
{
    // One Newton step on rcp.approx.ftz.f32 reaches full FP32 precision while skipping the slow software subnormal
    // path of hardware division.
    SRE_HD float reciprocal(float x)
    {
#ifdef __CUDA_ARCH__
        float estimate;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(estimate) : "f"(x));
        return fmaf(estimate, fmaf(-x, estimate, 1.0f), estimate);
#else
        return 1.0f / x;
#endif
    }
    SRE_HD double reciprocal(double x)
    {
#ifdef __CUDA_ARCH__
        return __drcp_rn(x);
#else
        return 1.0 / x;
#endif
    }
} // namespace sre
