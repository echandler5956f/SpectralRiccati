#pragma once

#include "sre/linalg/double_float.hpp"
#include "sre/team/team.cuh"

#include <cstdint>
#include <type_traits>

namespace sre
{
    // Preserving each operand's native contiguous axis in shared memory lets 16-byte cp.async copies stream K in
    // 2- or 3-stage ring buffers without an on-chip transpose. Padding each staged row by one 4-scalar quad staggers
    // shared-memory banks across neighboring rows.
    enum class Staging
    {
        KMajor,
        KContiguous
    };

    template <int R, int K, int C, bool TransposeA, bool TransposeB, class Real, int W>
    struct BlockProduct
    {
        static constexpr Staging StagingA = TransposeA ? Staging::KMajor : Staging::KContiguous;
        static constexpr Staging StagingB = TransposeB ? Staging::KContiguous : Staging::KMajor;
        static constexpr int T = ((R + 3) / 4) * ((C + 3) / 4) <= W ? 4 : 8;
        static constexpr int TilesM = (R + T - 1) / T, TilesN = (C + T - 1) / T;
        static constexpr int Side = []
        {
            int s = 1;
            while ((s + 1) * (s + 1) <= W) ++s;
            return s;
        }();
        static constexpr int GN = TilesM * TilesN <= W ? TilesN : (TilesN < Side ? TilesN : Side);
        static constexpr int GM = TilesM < W / GN ? TilesM : W / GN, Threads = GM * GN;
        static constexpr int PM = GM * T, PN = GN * T, PassesM = (R + PM - 1) / PM, PassesN = (C + PN - 1) / PN;

        static constexpr int rowLength(Staging staging, int panel, int depth)
        {
            return (staging == Staging::KMajor ? panel : depth) + 4;
        }
        static constexpr int stageSize(Staging staging, int panel, int depth)
        {
            return (staging == Staging::KMajor ? depth : panel) * rowLength(staging, panel, depth);
        }
        static constexpr bool fits(int depth, int stages)
        {
            return stages * (stageSize(StagingA, PM, depth) + stageSize(StagingB, PN, depth)) * int(sizeof(Real)) <=
                   int(kBlockTeamScratch);
        }
        static constexpr int chooseDepth()
        {
            constexpr int depths[] = {32, 24, 16, 8, 4};
            int deepest = 4;
            for (int d : depths)
                if (fits(d, 2))
                {
                    deepest = d;
                    break;
                }
            for (int d : depths)
                if (d <= deepest && 3 * d >= 2 * deepest && K % d == 0) return d;
            return deepest;
        }
        static constexpr int BK = chooseDepth(), Stages = fits(BK, 3) ? 3 : 2, Chunks = (K + BK - 1) / BK;
        static constexpr int LdA = rowLength(StagingA, PM, BK), LdB = rowLength(StagingB, PN, BK);
        static constexpr int SizeA = stageSize(StagingA, PM, BK), StageSize = SizeA + stageSize(StagingB, PN, BK);
        static_assert(fits(BK, Stages), "the ring fits the scratch");
    };

#ifdef __CUDA_ARCH__
    template <int Bytes>
    __device__ void copyAsync(void *to, const void *from)
    {
        const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(to));
#if __CUDA_ARCH__ >= 800
        if constexpr (Bytes == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(address), "l"(from));
        else if constexpr (Bytes == 8)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(address), "l"(from));
        else asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(address), "l"(from));
#else
        using Word = std::conditional_t<Bytes == 16, uint4, std::conditional_t<Bytes == 8, uint2, unsigned>>;
        *reinterpret_cast<Word *>(to) = *reinterpret_cast<const Word *>(from);
#endif
    }
    __device__ inline void commitCopies()
    {
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;");
#endif
    }
    template <int Pending>
    __device__ void waitForCopies()
    {
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group %0;" ::"n"(Pending));
#endif
    }

    template <int Rows, int Length, int Stride, int Ld, class Real, int W>
    __device__ void stagePanel(const Team<W> &team, const Real *from, int rows, int length, bool quads, Real *to)
    {
        constexpr int Quads = Length / 4, PieceEntries = int(16 / sizeof(Real)), Pieces = 4 / PieceEntries;
        if (quads)
            for (int e = team.lane; e < Rows * Quads; e += W)
            {
                const int r = e / Quads, j = 4 * (e % Quads);
                if (r < rows && j + 4 <= length)
#pragma unroll
                    for (int piece = 0; piece < Pieces; ++piece)
                        copyAsync<16>(to + r * Ld + j + piece * PieceEntries,
                                      from + r * Stride + j + piece * PieceEntries);
                else
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                        if (r < rows && j + q < length)
                            copyAsync<sizeof(Real)>(to + r * Ld + j + q, from + r * Stride + j + q);
                        else to[r * Ld + j + q] = Real(0);
            }
        else
            for (int e = team.lane; e < Rows * Length; e += W)
            {
                const int r = e / Length, j = e % Length;
                if (r < rows && j < length) copyAsync<sizeof(Real)>(to + r * Ld + j, from + r * Stride + j);
                else to[r * Ld + j] = Real(0);
            }
    }

    template <class Real>
    __device__ void loadQuad(const Real *from, Real *to)
    {
        if constexpr (std::is_same_v<Real, float>)
        {
            const float4 v = *reinterpret_cast<const float4 *>(from);
            to[0] = v.x, to[1] = v.y, to[2] = v.z, to[3] = v.w;
        }
        else
#pragma unroll
            for (int q = 0; q < 4; ++q) to[q] = from[q];
    }

    template <Staging S, int G>
    __device__ int tileIndex(int i, int index)
    {
        if constexpr (S == Staging::KMajor) return i / 4 * 4 * G + 4 * index + i % 4;
        else return i * G + index;
    }

    template <Staging S, int T, int G, int Ld, class Real>
    __device__ void operandQuads(const Real *stage, int index, int k, Real (&x)[4][T])
    {
        if constexpr (S == Staging::KMajor)
#pragma unroll
            for (int i = 0; i < T; i += 4)
#pragma unroll
                for (int q = 0; q < 4; ++q)
                {
                    Real v[4];
                    loadQuad(stage + (k + q) * Ld + tileIndex<S, G>(i, index), v);
#pragma unroll
                    for (int p = 0; p < 4; ++p) x[q][i + p] = v[p];
                }
        else
#pragma unroll
            for (int i = 0; i < T; ++i)
            {
                Real v[4];
                loadQuad(stage + tileIndex<S, G>(i, index) * Ld + k, v);
#pragma unroll
                for (int q = 0; q < 4; ++q) x[q][i] = v[q];
            }
    }

    template <int R, int K, int C, bool TransposeA, bool TransposeB, int StrideA, int StrideB, int StrideOut,
              int Rows = R, int Cols = C, class Real, int W>
    __device__ void blockProduct(const Team<W> &team, const Real *a, const Real *b, Real *out, Real alpha, Real beta)
    {
        using Shape = BlockProduct<R, K, C, TransposeA, TransposeB, Real, W>;
        constexpr int T = Shape::T, GN = Shape::GN, PM = Shape::PM, PN = Shape::PN, BK = Shape::BK;
        constexpr int Stages = Shape::Stages, Chunks = Shape::Chunks, LdA = Shape::LdA, LdB = Shape::LdB;
        constexpr bool KMajorA = Shape::StagingA == Staging::KMajor, KMajorB = Shape::StagingB == Staging::KMajor;
        auto aligned = [](const Real *x, int stride)
        { return (reinterpret_cast<std::uintptr_t>(x) | std::uintptr_t(stride * sizeof(Real))) % 16 == 0; };
        const bool quads_a = aligned(a, StrideA), quads_b = aligned(b, StrideB);
        Real *const ring = reinterpret_cast<Real *>(team.scratch);
        const int t = team.lane, tm = t / GN, tn = t % GN;
        const bool computes = t < Shape::Threads;

        for (int pass = 0; pass < Shape::PassesM * Shape::PassesN; ++pass)
        {
            const int m0 = pass / Shape::PassesN * PM, n0 = pass % Shape::PassesN * PN;
            auto fetch = [&](int c)
            {
                Real *as = ring + c % Stages * Shape::StageSize, *bs = as + Shape::SizeA;
                const int k0 = c * BK;
                if constexpr (KMajorA)
                    stagePanel<BK, PM, StrideA, LdA>(team, a + k0 * StrideA + m0, K - k0, Rows - m0, quads_a, as);
                else stagePanel<PM, BK, StrideA, LdA>(team, a + m0 * StrideA + k0, Rows - m0, K - k0, quads_a, as);
                if constexpr (KMajorB)
                    stagePanel<BK, PN, StrideB, LdB>(team, b + k0 * StrideB + n0, K - k0, Cols - n0, quads_b, bs);
                else stagePanel<PN, BK, StrideB, LdB>(team, b + n0 * StrideB + k0, Cols - n0, K - k0, quads_b, bs);
                commitCopies();
            };

            Real acc[T][T];
#pragma unroll
            for (int i = 0; i < T; ++i)
#pragma unroll
                for (int j = 0; j < T; ++j) acc[i][j] = Real(0);
#pragma unroll
            for (int c = 0; c < Stages - 1; ++c)
                if (c < Chunks) fetch(c);
                else commitCopies();
            for (int c = 0; c < Chunks; ++c)
            {
                waitForCopies<Stages - 2>();
                __syncthreads();
                if (c + Stages - 1 < Chunks) fetch(c + Stages - 1);
                else commitCopies();
                const Real *as = ring + c % Stages * Shape::StageSize, *bs = as + Shape::SizeA;
                if (computes)
#pragma unroll 2
                    for (int k = 0; k < BK; k += 4)
                    {
                        Real x[4][T], y[4][T];
                        operandQuads<Shape::StagingA, T, Shape::GM, LdA>(as, tm, k, x);
                        operandQuads<Shape::StagingB, T, GN, LdB>(bs, tn, k, y);
#pragma unroll
                        for (int q = 0; q < 4; ++q)
#pragma unroll
                            for (int i = 0; i < T; ++i)
#pragma unroll
                                for (int j = 0; j < T; ++j) acc[i][j] = multiplyAdd(x[q][i], y[q][j], acc[i][j]);
                    }
            }
            waitForCopies<0>();
            if (computes)
#pragma unroll
                for (int i = 0; i < T; ++i)
                {
                    // Pre-loading all T destination entries overlaps read latency before stores write back.
                    const int r = m0 + tileIndex<Shape::StagingA, Shape::GM>(i, tm);
                    Real old[T];
#pragma unroll
                    for (int j = 0; j < T; ++j)
                    {
                        const int col = n0 + tileIndex<Shape::StagingB, GN>(j, tn);
                        old[j] = beta != Real(0) && r < Rows && col < Cols ? out[r * StrideOut + col] : Real(0);
                    }
#pragma unroll
                    for (int j = 0; j < T; ++j)
                    {
                        const int col = n0 + tileIndex<Shape::StagingB, GN>(j, tn);
                        if (r < Rows && col < Cols) out[r * StrideOut + col] = alpha * acc[i][j] + beta * old[j];
                    }
                }
            __syncthreads();
        }
    }
#endif
} // namespace sre
