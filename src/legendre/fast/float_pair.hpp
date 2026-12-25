#pragma once

namespace sre::legendre
{
    // On GPUs without full-rate FP64 units, one warp FP64 instruction costs roughly 50x an FP32 instruction, whereas
    // a FloatPair multiply-add into a three-word PairSum takes 24 FP32 instructions. Running the Legendre-Chebyshev
    // connection in FloatPair more than doubles throughput at near-double accuracy.
    struct FloatPair
    {
        float hi;
        float lo;
    };
} // namespace sre::legendre
