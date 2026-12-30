#pragma once

#include "sre/team/team.cuh"

#include <algorithm>

namespace sre
{
#ifdef __CUDA_ARCH__
    // ColumnStrips distributes an N x N matrix across the registers of a block team. Each warp holds consecutive column
    // panels, and each lane holds rows lane, lane + 32, ..., padded to a full panel with an identity border. Functions
    // holding strips compile out of line so strip registers do not spill into caller kernels.
    template <int N, int W, int Panel = 1>
    struct ColumnStrips
    {
        static constexpr int Panels = (N + Panel - 1) / Panel, Size = Panels * Panel;
        static constexpr int Warps = Team<W>::BlockLanes / kWarpLanes, PerWarp = (Panels + Warps - 1) / Warps;
        static constexpr int Width = PerWarp * Panel, Slots = (Size + kWarpLanes - 1) / kWarpLanes;
        int warp, lane;

        __device__ explicit ColumnStrips(const Team<W> &team)
            : warp(team.block().lane / kWarpLanes), lane(team.lane % kWarpLanes)
        {
        }
        __device__ int row(int slot) const { return slot * kWarpLanes + lane; }
        __device__ int column(int c) const { return warp * Width + c; }
        __device__ bool owns(int k) const { return k / Width == warp; }

        template <int Stride, bool Transposed, class Real>
        __device__ Real entry(const Real *a, int r, int c) const
        {
            return r < N && c < N ? a[Transposed ? c * Stride + r : r * Stride + c] : Real(r == c ? 1 : 0);
        }
        // Odd-strided shared-memory staging transposes coalesced global reads into per-lane strips without bank
        // conflicts.
        template <int Stride, bool Transposed = false, unsigned long Bytes = blockTeamScratch(W), class Real>
        __device__ void load(const Real *a, Real *staged, Real (&v)[Slots][Width]) const
        {
            constexpr int PerLane = Bytes / (Warps * kWarpLanes * sizeof(Real));
            static_assert(PerLane > 0, "every lane stages an entry");
            constexpr int Part = std::min(Width, (PerLane - 1) | 1), StagedRow = Part | 1;
            Real *rows = staged + warp * kWarpLanes * StagedRow;
#pragma unroll
            for (int first = 0; first < Width; first += Part)
            {
                Real fetched[Slots][Part];
#pragma unroll
                for (int i = 0; i < Slots; ++i)
#pragma unroll
                    for (int m = 0; m < Part; ++m)
                    {
                        const int e = (i * Part + m) * kWarpLanes + lane;
                        fetched[i][m] = entry<Stride, Transposed>(a, e / Part, column(first + e % Part));
                    }
#pragma unroll
                for (int i = 0; i < Slots; ++i)
                {
#pragma unroll
                    for (int m = 0; m < Part; ++m)
                    {
                        const int e = m * kWarpLanes + lane;
                        rows[e / Part * StagedRow + e % Part] = fetched[i][m];
                    }
                    __syncwarp();
#pragma unroll
                    for (int m = 0; m < Part; ++m)
                        if (first + m < Width) v[i][first + m] = rows[lane * StagedRow + m];
                    __syncwarp();
                }
            }
        }
    };
#endif
} // namespace sre
