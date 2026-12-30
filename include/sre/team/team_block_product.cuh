#pragma once

#include "sre/linalg/double_float.hpp"
#include "sre/team/block_product_plan.hpp"
#include "sre/team/block_staging.cuh"

#include <type_traits>

namespace sre
{
#ifdef __CUDA_ARCH__
    // Vectorized 4-scalar packet writes fill whole L2 cache sectors instead of issuing partial sector transactions.
    template <class ColumnAxis, int Cols, int TN>
    struct OutputRow
    {
        int first, tile;

        __device__ int column(int j) const { return first + ColumnAxis::position(j, tile); }

        template <class Real>
        __device__ void load(const Real *from, Real (&to)[TN]) const
        {
            forPackets(packetsAligned(from + first, kPacket),
                       [&](auto count, int j) { loadPacket<count>(from + column(j), to + j); });
        }
        template <class Real>
        __device__ void store(const Real (&from)[TN], Real *to) const
        {
            forPackets(packetsAligned(to + first, kPacket),
                       [&](auto count, int j) { storePacket<count>(from + j, to + column(j)); });
        }

    private:
        template <class F>
        __device__ void forPackets(bool aligned, F &&f) const
        {
            constexpr int Packet = ColumnAxis::Packet;
#pragma unroll
            for (int j = 0; j < TN; j += Packet)
                if (Packet > 1 && j + Packet <= TN && aligned && column(j) + Packet <= Cols)
                    f(std::integral_constant<int, Packet>(), j);
                else
#pragma unroll
                    for (int q = j; q < j + Packet && q < TN; ++q)
                        if (column(q) < Cols) f(std::integral_constant<int, 1>(), q);
        }
    };

    // Compiling one out-of-line body per matrix shape isolates the tile accumulators from the caller's live registers.
    template <int R, int K, int C, bool TransposeA, bool TransposeB, int StrideA, int StrideB, int StrideOut,
              int StrideBase = StrideOut, int Rows = R, int Cols = C, class Real, int W>
    __device__ __noinline__ void blockProduct(Team<W> team, const Real *a, const Real *b, Real *out, Real alpha,
                                              const Real *base, Real beta)
    {
        using Plan = BlockProductPlan<R, K, C, TransposeA, TransposeB, Real, W>;
        constexpr TileGrid Grid = Plan::Grid;
        constexpr int TM = Plan::TM, TN = Plan::TN, PM = Plan::PM, PN = Plan::PN, BK = Plan::BK;
        constexpr int Stages = Plan::Stages, Chunks = Plan::Chunks, LdA = Plan::LdA, LdB = Plan::LdB;
        constexpr int Ahead = Stages > 1 ? Stages - 1 : 1;
        constexpr bool KMajorA = Plan::StagingA == Staging::KMajor, KMajorB = Plan::StagingB == Staging::KMajor;
        using RowAxis = TileAxis<Plan::StagingA, TM, Plan::GM>;
        using ColumnAxis = TileAxis<Plan::StagingB, TN, Plan::GN>;
        Real *const ring = reinterpret_cast<Real *>(team.scratch);
        const int tile_row = team.lane / Plan::GN, tile_column = team.lane % Plan::GN;
        const bool computes = tile_row < Plan::GM;

        for (int pass = 0; pass < Grid.passes(); ++pass)
        {
            const int m0 = pass / Grid.columnPanels() * PM, n0 = pass % Grid.columnPanels() * PN;
            const Real *slab_a = a + (KMajorA ? m0 : m0 * StrideA), *slab_b = b + (KMajorB ? n0 : n0 * StrideB);
            const bool packets_a = packetsAligned(slab_a, StrideA), packets_b = packetsAligned(slab_b, StrideB);
            auto fetch = [&](int c)
            {
                Real *as = ring + c % Stages * Plan::StageSize, *bs = as + Plan::SizeA;
                const int k0 = c * BK;
                if constexpr (KMajorA)
                    stagePanel<BK, PM, StrideA, LdA>(team, slab_a + k0 * StrideA, K - k0, Rows - m0, packets_a, as);
                else stagePanel<PM, BK, StrideA, LdA>(team, slab_a + k0, Rows - m0, K - k0, packets_a, as);
                if constexpr (KMajorB)
                    stagePanel<BK, PN, StrideB, LdB>(team, slab_b + k0 * StrideB, K - k0, Cols - n0, packets_b, bs);
                else stagePanel<PN, BK, StrideB, LdB>(team, slab_b + k0, Cols - n0, K - k0, packets_b, bs);
                commitCopies();
            };

            Real sum[TM][TN];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) sum[i][j] = Real(0);
#pragma unroll
            for (int c = 0; c < Ahead; ++c)
                if (c < Chunks) fetch(c);
                else commitCopies();
            for (int c = 0; c < Chunks; ++c)
            {
                waitForCopies<Ahead - 1>();
                __syncthreads();
                if (c + Ahead < Chunks) fetch(c + Ahead);
                else commitCopies();
                const Real *as = ring + c % Stages * Plan::StageSize, *bs = as + Plan::SizeA;
                if (computes)
#pragma unroll 2
                    for (int k = 0; k < BK; k += kPacket)
                    {
                        Real x[kPacket][TM], y[kPacket][TN];
#pragma unroll
                        for (int q = 0; q < kPacket; ++q)
                        {
                            RowAxis::template load<LdA>(as, tile_row, k, q, x);
                            ColumnAxis::template load<LdB>(bs, tile_column, k, q, y);
#pragma unroll
                            for (int i = 0; i < TM; ++i)
#pragma unroll
                                for (int j = 0; j < TN; ++j) sum[i][j] = multiplyAdd(x[q][i], y[q][j], sum[i][j]);
                        }
                    }
            }
            waitForCopies<0>();
            if (computes)
#pragma unroll
                for (int i = 0; i < TM; ++i)
                {
                    const int r = m0 + RowAxis::position(i, tile_row);
                    if (r >= Rows) continue;
                    OutputRow<ColumnAxis, Cols, TN> row{n0, tile_column};
                    // Batching all TN loads from base before scaling and writing out overlaps their memory latency.
                    Real sums[TN] = {};
                    if (beta != Real(0)) row.load(base + r * StrideBase, sums);
#pragma unroll
                    for (int j = 0; j < TN; ++j) sums[j] = multiplyAdd(alpha, sum[i][j], beta * sums[j]);
                    row.store(sums, out + r * StrideOut);
                }
            __syncthreads();
        }
    }
#endif
} // namespace sre
