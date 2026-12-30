#pragma once

#include "sre/team/team_block_panels.cuh"

namespace sre
{
#ifdef __CUDA_ARCH__
    // Staging 32 rows at a time through shared memory unpermutes row steps[r] and column pivots[c] into aligned packet
    // stores.
    template <int N, int Stride, class Real, int W, int Slots, int Width>
    __device__ void storePermuted(const Team<W> &team, const InverseStrips<N, Real, W> &strips,
                                  const Real (&v)[Slots][Width], InverseScratch<N, Real, W> &scratch, Real *out)
    {
        constexpr int Size = InverseStrips<N, Real, W>::Size, PerRow = (N + kPacket - 1) / kPacket;
        using StagedRow = Real[Size + kPacket];
        static_assert(kWarpLanes * sizeof(StagedRow) <= InverseScratch<N, Real, W>::StagedBytes,
                      "the gathered rows fit the scratch");
        StagedRow *staged = reinterpret_cast<StagedRow *>(scratch.staged());
        const bool aligned = packetsAligned(out, Stride);
        int columns[Width];
#pragma unroll
        for (int c = 0; c < Width; ++c) columns[c] = strips.column(c) < Size ? scratch.pivots[strips.column(c)] : Size;
        for (int i = 0; i < Slots; ++i)
        {
            Real row[Width];
#pragma unroll
            for (int slot = 0; slot < Slots; ++slot)
#pragma unroll
                for (int c = 0; c < Width; ++c) row[c] = slot == i ? v[slot][c] : row[c];
            if (strips.row(i) < Size)
#pragma unroll
                for (int c = 0; c < Width; ++c) staged[strips.lane][columns[c]] = row[c];
            __syncthreads();
            for (int packet = team.lane; packet < kWarpLanes * PerRow; packet += W)
            {
                const int r = packet / PerRow, c = packet % PerRow * kPacket;
                const int step = scratch.steps[i * kWarpLanes + r];
                if (unsigned(step) >= unsigned(N)) continue;
                if (aligned && c + kPacket <= N) storePacket<kPacket>(staged[r] + c, out + step * Stride + c);
                else
#pragma unroll
                    for (int q = 0; q < kPacket; ++q)
                        if (c + q < N) out[step * Stride + c + q] = staged[r][c + q];
            }
            __syncthreads();
        }
    }

    // Compiling blocked Gauss-Jordan elimination out of line per matrix size isolates the column-strip registers from
    // caller kernels.
    template <int N, int Stride, int StrideOut, bool Transposed, class Real, int W>
    __device__ __noinline__ void stripInverse(Team<W> team, const Real *a, Real *out)
    {
        using Scratch = InverseScratch<N, Real, W>;
        using Strips = typename Scratch::Strips;
        static_assert(sizeof(Scratch) == Scratch::Memory.bytes(sizeof(Real)), "largestInverse counts these bytes");
        static_assert(sizeof(Scratch) <= blockTeamScratch(W), "the inverse fits the scratch");
        const Strips strips(team);
        Scratch &scratch = *reinterpret_cast<Scratch *>(team.scratch);
        Real v[Strips::Slots][Strips::Width];
        strips.template load<Stride, Transposed, Scratch::StagedBytes>(a, scratch.staged(), v);
        team.template forEach<Scratch::Rows>([&](int r) { scratch.steps[r] = kUnpivoted; });
        __syncthreads();
        for (int panel = 0; panel < Strips::Panels; ++panel)
        {
            if (strips.owns(panel * Scratch::Panel)) factorPanel(strips, panel, v, scratch);
            __syncthreads();
            applyPanel(strips, panel, v, scratch);
        }
        __syncthreads();
        storePermuted<N, StrideOut>(team, strips, v, scratch, out);
    }
#endif

    template <int N, int Stride, int StrideOut = Stride, bool Transposed = false, class Real, int W>
    SRE_HD void blockInverse(const Team<W> &team, const Real *a, Real *out)
    {
#ifdef __CUDA_ARCH__
        stripInverse<N, Stride, StrideOut, Transposed>(team, a, out);
        __syncthreads();
#endif
    }
} // namespace sre
