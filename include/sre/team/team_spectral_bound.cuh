#pragma once

#include "sre/team/column_strips.cuh"
#include "sre/team/team_norms.cuh"
#include "sre/team/tile_entries.cuh"

namespace sre
{
    // For any positive vector x > 0, Collatz-Wielandt bounds ||B||_2^2 <= max_i (|B|^T |B| x)_i / x_i. Upward-rounded
    // power sweeps steer x toward the Perron vector before evaluating that ratio on the final sweep, while
    // kWeightFloor keeps x_i > 0 on uncoupled coordinates.
    inline constexpr int kSpectralSweeps = 6;
    inline constexpr float kWeightFloor = 0x1p-20f, kSmallestSpectrum = 1e-30f;

    template <int N, int W>
    struct SpectralBoundWork
    {
        TeamMatrix<float, N, 1, W> weights, image, sums;
        SRE_HD explicit SpectralBoundWork(TeamArena<W> &arena) : weights(arena), image(arena), sums(arena) {}
    };

#ifdef __CUDA_ARCH__
    template <int N, int Warps>
    struct PowerIteration
    {
        float strip_sums[Warps][N], weights[N], image[N];
    };

    template <int N, int Stride, int W>
    __device__ __noinline__ float blockSpectralBound(Team<W> team, const float *b)
    {
        using Strips = ColumnStrips<N, W>;
        using Iteration = PowerIteration<N, Strips::Warps>;
        constexpr int Slots = Strips::Slots, Width = Strips::Width;
        static_assert(sizeof(Iteration) <= blockTeamScratch(W), "the iteration fits the scratch");
        const Strips strips(team);
        const auto block = team.block();
        const Team<kWarpLanes> warp{strips.lane};
        const auto add = [](float x, float y) { return __fadd_ru(x, y); };
        Iteration &shared = *reinterpret_cast<Iteration *>(team.scratch);
        float v[Slots][Width];
        strips.template load<Stride>(b, reinterpret_cast<float *>(team.scratch), v);
        block.sync();
        block.template forEach<N>([&](int e) { shared.weights[e] = 1.0f; });
        const auto greater = [](float x, float y) { return fmaxf(x, y); };
        for (int sweep = 1;; ++sweep)
        {
            float rows[Slots] = {}, x[Width], sums[Width], largest = 0.0f;
            block.sync();
#pragma unroll
            for (int c = 0; c < Width; ++c)
            {
                x[c] = strips.column(c) < N ? shared.weights[strips.column(c)] : 1.0f;
#pragma unroll
                for (int i = 0; i < Slots; ++i) rows[i] = __fmaf_ru(fabsf(v[i][c]), x[c], rows[i]);
            }
#pragma unroll
            for (int i = 0; i < Slots; ++i)
                if (strips.row(i) < N) shared.strip_sums[strips.warp][strips.row(i)] = rows[i];
            block.sync();
            block.template forEach<N>(
                [&](int r)
                {
                    float sum = 0.0f;
#pragma unroll
                    for (int k = 0; k < Strips::Warps; ++k) sum = __fadd_ru(sum, shared.strip_sums[k][r]);
                    shared.image[r] = sum;
                });
            block.sync();
#pragma unroll
            for (int i = 0; i < Slots; ++i) rows[i] = strips.row(i) < N ? shared.image[strips.row(i)] : 0.0f;
#pragma unroll
            for (int c = 0; c < Width; ++c)
            {
                float sum = 0.0f;
#pragma unroll
                for (int i = 0; i < Slots; ++i) sum = __fmaf_ru(fabsf(v[i][c]), rows[i], sum);
                sums[c] = warp.reduce(sum, add);
                largest = fmaxf(largest, sums[c]);
            }
            if (sweep == kSpectralSweeps)
            {
                float ratio = 0.0f;
#pragma unroll
                for (int c = 0; c < Width; ++c) ratio = fmaxf(ratio, __fdiv_ru(sums[c], x[c]));
                ratio = block.reduce(ratio, greater);
                team.sync();
                return __fsqrt_ru(ratio);
            }
            const float scale = __frcp_rn(block.reduce(largest, greater) + kSmallestSpectrum);
#pragma unroll
            for (int c = 0; c < Width; ++c)
                if (strips.lane == c % kWarpLanes && strips.column(c) < N)
                    shared.weights[strips.column(c)] = sums[c] * scale + kWeightFloor;
        }
    }
#endif

    template <int N, int Stride, bool Padded, int W>
    SRE_DEVICE float teamSpectralBound(const Team<W> &team, Tile<float, N, N, Stride, false, Padded> b,
                                       SpectralBoundWork<N, W> &work)
    {
#ifdef __CUDA_ARCH__
        if constexpr (Team<W>::Block) return blockSpectralBound<N, Stride>(team, b.entries);
#endif
        const TeamTile<float, N, 1, W> weights = work.weights.tile(), image = work.image.tile(),
                                       sums = work.sums.tile();
        teamForEntriesInPass(team, [](auto &x) { x = x < 0.0f ? -x : x; }, b);
        teamForEntriesInPass(team, [](auto &x) { x = std::remove_reference_t<decltype(x)>{} + 1.0f; }, weights);
        team.sync();
        for (int sweep = 1;; ++sweep)
        {
            teamAssignUpward(team, image, b * weights);
            teamAssignUpward(team, sums, transpose(b) * image);
            if (sweep == kSpectralSweeps)
                return __fsqrt_ru(teamMaximum<N>(team, [&](int e) { return __fdiv_ru(sums[e], weights[e]); }));
            const float scale = __frcp_rn(teamMaximum<N>(team, [&](int e) { return sums[e]; }) + kSmallestSpectrum);
            teamForEntries(team, [&](auto &x, const auto &sum) { x = sum * scale + kWeightFloor; }, weights, sums);
        }
    }
} // namespace sre
