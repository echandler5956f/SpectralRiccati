#pragma once

#ifndef __CUDACC__

#include <cmath>

// Host execution sets the floating-point rounding mode per thread rather than per instruction. Callers invoke these
// CUDA intrinsic stand-ins inside an upward-rounding scope, where double negation flips an upward operation into a
// downward bound.
inline float __fadd_ru(float a, float b) { return a + b; }
inline float __fmul_ru(float a, float b) { return a * b; }
inline float __fmaf_ru(float a, float b, float c) { return std::fmaf(a, b, c); }
inline float __fdiv_ru(float a, float b) { return a / b; }
inline float __frcp_ru(float a) { return 1.0f / a; }
inline float __fsqrt_ru(float a) { return std::sqrt(a); }
inline float __fadd_rd(float a, float b) { return -(-a - b); }
inline float __fmul_rd(float a, float b) { return -(-a * b); }
inline float __fmaf_rd(float a, float b, float c) { return -std::fmaf(-a, b, -c); }
inline float __frcp_rn(float a) { return 1.0f / a; }
inline float __fdividef(float a, float b) { return a / b; }
inline float __expf(float a) { return std::exp(a); }

#endif
