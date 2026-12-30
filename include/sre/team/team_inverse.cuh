#pragma once

#include "sre/linalg/double_float.hpp"
#include "sre/team/team.cuh"
#include "sre/team/team_linalg.cuh"

namespace sre
{
    // Gauss-Jordan elimination with partial column pivoting inverts an N x N matrix in N parallel warp sweeps instead
    // of 2N sequential triangular substitutions. Deferring physical row swaps leaves row k of A^{-1} in pivot row p_k
    // with column k' at p_{k'} until writeback. Warp teams hold one row per lane in registers, while block teams
    // factor column strips across warps.
    template <int N, int Stride = N, class Real, int W>
    SRE_HD void teamInverse(const Team<W> &team, Real *a)
    {
        if constexpr (Team<W>::Cluster)
        {
            if (team.rank() == 0) teamInverse<N, Stride>(team.block(), a);
            team.sync();
        }
        else if constexpr (Team<W>::Block)
        {
            blockInverse<N, Stride>(team, a, a);
        }
        else
        {
            static_assert(Stride == N, "warp teams and threads invert contiguous matrices");
            int pivots[N];
#ifdef __CUDA_ARCH__
            if constexpr (W > 1)
            {
                static_assert(N <= W, "a lane per row");
                const int r = team.lane;
                Real row[N], pivot_row[N];
#pragma unroll
                for (int c = 0; c < N; ++c) row[c] = r < N ? a[r * N + c] : Real(0);
                bool used = r >= N;
                int step = 0;
#pragma unroll
                for (int k = 0; k < N; ++k)
                {
                    const int p = teamLargest(team, row[k], !used);
                    pivots[k] = p;
                    if (r == p)
                    {
                        const Real inverse = reciprocal(row[k]);
#pragma unroll
                        for (int c = 0; c < N; ++c) row[c] = c == k ? inverse : row[c] * inverse;
                        used = true;
                        step = k;
                    }
#pragma unroll
                    for (int c = 0; c < N; ++c) pivot_row[c] = teamShuffle(team, row[c], p);
                    if (r != p)
                    {
                        const Real f = row[k];
#pragma unroll
                        for (int c = 0; c < N; ++c)
                            row[c] = c == k ? -f * pivot_row[k] : multiplyAdd(-f, pivot_row[c], row[c]);
                    }
                }
                if (r < N)
#pragma unroll
                    for (int c = 0; c < N; ++c) a[step * N + pivots[c]] = row[c];
                team.sync();
                return;
            }
#endif
            static_assert(N <= 64, "the unused rows fit a 64-bit mask");
            unsigned long long used = 0;
            int steps[N];
            for (int k = 0; k < N; ++k)
            {
                // Taking the first unused row unconditionally ensures NaN columns still choose a valid row and
                // propagate NaNs.
                int p = -1;
                Real largest = Real(0);
                for (int r = 0; r < N; ++r)
                    if (!(used >> r & 1ull) && (p < 0 || magnitude(a[r * N + k]) > largest))
                        largest = magnitude(a[r * N + k]), p = r;
                pivots[k] = p;
                steps[p] = k;
                used |= 1ull << p;
                const Real inverse = reciprocal(a[p * N + k]);
                for (int c = 0; c < N; ++c) a[p * N + c] = c == k ? inverse : a[p * N + c] * inverse;
                for (int r = 0; r < N; ++r)
                {
                    if (r == p) continue;
                    const Real f = a[r * N + k];
                    for (int c = 0; c < N; ++c)
                        a[r * N + c] = c == k ? -f * a[p * N + k] : multiplyAdd(-f, a[p * N + c], a[r * N + c]);
                }
            }
            Real copy[N * N];
            for (int e = 0; e < N * N; ++e) copy[e] = a[e];
            for (int r = 0; r < N; ++r)
                for (int c = 0; c < N; ++c) a[steps[r] * N + pivots[c]] = copy[r * N + c];
        }
    }
} // namespace sre

#include "sre/team/team_block_inverse.cuh"
