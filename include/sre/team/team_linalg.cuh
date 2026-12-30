#pragma once

#include "sre/linalg/double_float.hpp"
#include "sre/linalg/matrix.hpp"
#include "sre/runtime/entry_runs.hpp"
#include "sre/team/team.cuh"

#include <numeric>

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

#ifdef __CUDA_ARCH__
    template <int W>
    __device__ float teamShuffle(const Team<W> &team, float x, int lane)
    {
        return __shfl_sync(team.mask, x, lane, W);
    }
    template <int W>
    __device__ double teamShuffle(const Team<W> &team, double x, int lane)
    {
        return __shfl_sync(team.mask, x, lane, W);
    }
    template <int W>
    __device__ DoubleFloat teamShuffle(const Team<W> &team, DoubleFloat x, int lane)
    {
        return DoubleFloat::fromParts(teamShuffle(team, x.hi, lane), teamShuffle(team, x.lo, lane));
    }

    template <int W>
    __device__ unsigned long long teamMax(const Team<W> &team, unsigned long long x)
    {
        if constexpr (W == kWarpLanes)
        {
            const unsigned high = warpMax(team.mask, unsigned(x >> 32));
            return static_cast<unsigned long long>(high) << 32 |
                   warpMax(team.mask, unsigned(x >> 32) == high ? unsigned(x) : 0u);
        }
        else return team.reduce(x, [](unsigned long long a, unsigned long long b) { return a > b ? a : b; });
    }

    template <int W>
    __device__ int teamFirstLargest(const Team<W> &team, unsigned key)
    {
        if constexpr (W == kWarpLanes) return __ffs(__ballot_sync(team.mask, key == warpMax(team.mask, key))) - 1;
        else
        {
            const unsigned long long ranked = static_cast<unsigned long long>(key) << 32 | unsigned(W - 1 - team.lane);
            return W - 1 - int(unsigned(teamMax(team, ranked)));
        }
    }

    template <int W>
    __device__ int teamLargest(const Team<W> &team, float x, bool offer)
    {
        return teamFirstLargest(team, offer ? __float_as_uint(fabsf(x)) + 1u : 0u);
    }
    template <int W>
    __device__ int teamLargest(const Team<W> &team, double x, bool offer)
    {
        // Adding 2^32 to the IEEE-754 magnitude bits ranks every participating lane, including exact zeros, above
        // excluded lanes in one integer max reduction.
        constexpr unsigned long long kOffered = 1ull << 32;
        const unsigned long long key = offer ? __double_as_longlong(fabs(x)) + kOffered : 0ull;
        return teamFirstLargest(team, key == teamMax(team, key));
    }
    template <int W>
    __device__ int teamLargest(const Team<W> &team, DoubleFloat x, bool offer)
    {
        return teamLargest(team, x.hi, offer);
    }
#endif

    template <int Count, class Real, int W>
    SRE_HD void teamCopy(const Team<W> &team, const Real *in, Real *out)
    {
        team.template forEach<Count>([&](int e) { out[e] = in[e]; });
        team.sync();
    }

    template <int N, class Real, int W>
    SRE_HD void teamIdentity(const Team<W> &team, Real *out)
    {
        team.template forEach<N * N>([&](int e) { out[e] = e / N == e % N ? Real(1) : Real(0); });
        team.sync();
    }

    template <int N, class Real, int W>
    SRE_HD void teamSymmetrize(const Team<W> &team, Real *m)
    {
        team.template forEach<N * N>(
            [&](int e)
            {
                const int r = e / N, c = e % N;
                if (c <= r) return;
                const Real v = Real(0.5) * (m[r * N + c] + m[c * N + r]);
                m[r * N + c] = m[c * N + r] = v;
            });
        team.sync();
    }

    template <int N, class Real, int W>
    SRE_HD void teamSymmetrizePair(const Team<W> &team, Real *m, Real *k)
    {
        team.template forEach<N * N>(
            [&](int e)
            {
                const int r = e / N, c = e % N;
                if (c <= r) return;
                const Real u = Real(0.5) * (m[r * N + c] + m[c * N + r]), v = Real(0.5) * (k[r * N + c] + k[c * N + r]);
                m[r * N + c] = m[c * N + r] = u;
                k[r * N + c] = k[c * N + r] = v;
            });
        team.sync();
    }

    // Omitting the trailing barrier lets callers fuse independent matrix products into one synchronization pass.
    // Full-warp FP32 products above 8x8x8 tile across a 4x8 lane grid, while general warp segments stream aligned
    // vector runs of A against register-resident columns of B.
    template <int R, int K, int C, bool TransposeA = false, bool TransposeB = false, int StrideA = TransposeA ? R : K,
              int StrideB = TransposeB ? K : C, int StrideOut = C, class Real, int W>
    SRE_HD void teamMultiplyInPass(const Team<W> &team, const Real *a, const Real *b, Real *out, Real alpha = Real(1),
                                   Real beta = Real(0))
    {
        if constexpr (Team<W>::Block)
        {
            blockMultiply<R, K, C, TransposeA, TransposeB, StrideA, StrideB, StrideOut>(team, a, b, out, alpha, out,
                                                                                        beta);
        }
        else if constexpr (W == kWarpLanes && std::is_same_v<Real, float> && R > 8 && C > 8 && K > 8)
        {
            constexpr int Rows = (R + 3) / 4, Cols = (C + 7) / 8;
            const int row = team.lane / 8, col = team.lane % 8;
            Real sum[Rows][Cols] = {};
#pragma unroll 2
            for (int k = 0; k < K; ++k)
            {
                Real x[Rows], y[Cols];
#pragma unroll
                for (int i = 0; i < Rows; ++i)
                {
                    const int r = row + 4 * i < R ? row + 4 * i : R - 1;
                    x[i] = TransposeA ? a[k * StrideA + r] : a[r * StrideA + k];
                }
#pragma unroll
                for (int j = 0; j < Cols; ++j)
                {
                    const int c = col + 8 * j < C ? col + 8 * j : C - 1;
                    y[j] = TransposeB ? b[c * StrideB + k] : b[k * StrideB + c];
                }
#pragma unroll
                for (int i = 0; i < Rows; ++i)
#pragma unroll
                    for (int j = 0; j < Cols; ++j) sum[i][j] = multiplyAdd(x[i], y[j], sum[i][j]);
            }
#pragma unroll
            for (int i = 0; i < Rows; ++i)
#pragma unroll
                for (int j = 0; j < Cols; ++j)
                {
                    const int r = row + 4 * i, c = col + 8 * j;
                    if (r < R && c < C)
                    {
                        Real &o = out[r * StrideOut + c];
                        o = alpha * sum[i][j] + (beta == Real(0) ? Real(0) : beta * o);
                    }
                }
        }
        else
        {
            constexpr int Groups = C >= W ? 1 : W / C;
            constexpr int Rows = (R + Groups - 1) / Groups;
            constexpr int Passes = (C + W - 1) / W;
            constexpr int Run = W == 1        ? 1
                                : !TransposeA ? alignedRun<Real>(std::gcd(StrideA, K))
                                : Groups == 1 ? alignedRun<Real>(std::gcd(StrideA, R))
                                              : 1;
            const int g = team.lane / C;
            for (int pass = 0; pass < Passes; ++pass)
            {
                const int c = C >= W ? team.lane + pass * W : team.lane % C;
                if (c >= C || g >= Groups) continue;
                Real column[K], sum[Rows] = {};
#pragma unroll
                for (int k = 0; k < K; ++k) column[k] = TransposeB ? b[c * StrideB + k] : b[k * StrideB + c];
                auto row = [&](int i) { return g + i * Groups < R ? g + i * Groups : R - 1; };
                if constexpr (TransposeA)
                {
#pragma unroll
                    for (int k = 0; k < K; ++k)
#pragma unroll
                        for (int i = 0; i < Rows; i += Run)
                        {
                            const EntryRun<Run, Real> entries = loadRun<Run>(a + k * StrideA + row(i));
#pragma unroll
                            for (int u = 0; u < Run; ++u) sum[i + u] = multiplyAdd(entries.v[u], column[k], sum[i + u]);
                        }
                }
                else
                {
#pragma unroll
                    for (int k = 0; k < K; k += Run)
                    {
                        EntryRun<Run, Real> entries[Rows];
#pragma unroll
                        for (int i = 0; i < Rows; ++i) entries[i] = loadRun<Run>(a + row(i) * StrideA + k);
#pragma unroll
                        for (int u = 0; u < Run; ++u)
#pragma unroll
                            for (int i = 0; i < Rows; ++i) sum[i] = multiplyAdd(entries[i].v[u], column[k + u], sum[i]);
                    }
                }
#pragma unroll
                for (int i = 0; i < Rows; ++i)
                {
                    const int r = g + i * Groups;
                    if (r < R)
                        out[r * StrideOut + c] =
                            alpha * sum[i] + (beta == Real(0) ? Real(0) : beta * out[r * StrideOut + c]);
                }
            }
        }
    }

    template <int R, int K, int C, bool TransposeA = false, bool TransposeB = false, int StrideA = TransposeA ? R : K,
              int StrideB = TransposeB ? K : C, int StrideOut = C, class Real, int W>
    SRE_HD void teamMultiply(const Team<W> &team, const Real *a, const Real *b, Real *out, Real alpha = Real(1),
                             Real beta = Real(0))
    {
        teamMultiplyInPass<R, K, C, TransposeA, TransposeB, StrideA, StrideB, StrideOut>(team, a, b, out, alpha, beta);
        team.sync();
    }
} // namespace sre

#include "sre/team/team_block_linalg.cuh"
#include "sre/team/team_inverse.cuh"
