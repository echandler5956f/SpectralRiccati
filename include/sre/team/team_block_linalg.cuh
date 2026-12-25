#pragma once

#include "sre/linalg/double_float.hpp"
#include "sre/team/team.cuh"
#include "sre/team/team_block_product.cuh"

namespace sre
{
    // Outputs smaller than 16x16 compute directly per lane because shared-memory staging overhead would exceed the
    // saved global reads.
    inline constexpr int kBlockProductSide = 16;

#ifdef __CUDA_ARCH__
    // Slicing the longer output axis into multiples of four scalars preserves 16-byte operand alignment on every
    // cluster rank.
    template <int R, int K, int C, bool TransposeA, bool TransposeB, int StrideA, int StrideB, int StrideOut,
              class Real, int W>
    __device__ void clusterProduct(const Team<W> &team, const Real *a, const Real *b, Real *out, Real alpha, Real beta)
    {
        constexpr bool Rows = R >= C;
        constexpr int Side = Rows ? R : C, Slab = ((Side + Team<W>::Ranks - 1) / Team<W>::Ranks + 3) / 4 * 4;
        constexpr int LastRank = (Side - 1) / Slab, LastExtent = Side - LastRank * Slab;
        auto slab = [&]<int Extent>(int first)
        {
            if constexpr (Rows)
                blockProduct<Slab, K, C, TransposeA, TransposeB, StrideA, StrideB, StrideOut, Extent, C>(
                    team.block(), TransposeA ? a + first : a + first * StrideA, b, out + first * StrideOut, alpha,
                    beta);
            else
                blockProduct<R, K, Slab, TransposeA, TransposeB, StrideA, StrideB, StrideOut, R, Extent>(
                    team.block(), a, TransposeB ? b + first * StrideB : b + first, out + first, alpha, beta);
        };
        const int rank = team.rank();
        if (rank < LastRank) slab.template operator()<Slab>(rank * Slab);
        else if (rank == LastRank) slab.template operator()<LastExtent>(rank * Slab);
    }
#endif

    template <int R, int K, int C, bool TransposeA, bool TransposeB, int StrideA, int StrideB, int StrideOut,
              class Real, int W>
    SRE_HD void blockMultiply(const Team<W> &team, const Real *a, const Real *b, Real *out, Real alpha, Real beta)
    {
#ifdef __CUDA_ARCH__
        if constexpr (R >= kBlockProductSide && C >= kBlockProductSide)
        {
            if constexpr (Team<W>::Cluster)
                clusterProduct<R, K, C, TransposeA, TransposeB, StrideA, StrideB, StrideOut>(team, a, b, out, alpha,
                                                                                             beta);
            else
                blockProduct<R, K, C, TransposeA, TransposeB, StrideA, StrideB, StrideOut>(team, a, b, out, alpha,
                                                                                           beta);
        }
        else
            for (int e = team.lane; e < R * C; e += W)
            {
                const int r = e / C, c = e % C;
                Real sum = 0;
                for (int k = 0; k < K; ++k)
                    sum = multiplyAdd(TransposeA ? a[k * StrideA + r] : a[r * StrideA + k],
                                      TransposeB ? b[c * StrideB + k] : b[k * StrideB + c], sum);
                Real &o = out[r * StrideOut + c];
                o = alpha * sum + (beta == Real(0) ? Real(0) : beta * o);
            }
#endif
    }
} // namespace sre
