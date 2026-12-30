#pragma once

#include "sre/team/block_product_plan.hpp"
#include "sre/team/team.cuh"

#include <cstdint>
#include <type_traits>

namespace sre
{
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

    template <class Real>
    __device__ bool packetsAligned(const Real *x, int stride)
    {
        return (reinterpret_cast<std::uintptr_t>(x) | std::uintptr_t(stride * sizeof(Real))) % 16 == 0;
    }

    template <int Rows, int Length, int Stride, int Ld, class Real, int W>
    __device__ void stagePanel(const Team<W> &team, const Real *from, int rows, int length, bool packets, Real *to)
    {
        constexpr int Packets = (Length + kPacket - 1) / kPacket, PieceEntries = int(16 / sizeof(Real)),
                      Pieces = kPacket / PieceEntries;
        if (packets)
            for (int e = team.lane; e < Rows * Packets; e += W)
            {
                const int r = e / Packets, j = kPacket * (e % Packets);
                if (r < rows && j + kPacket <= length)
#pragma unroll
                    for (int piece = 0; piece < Pieces; ++piece)
                        copyAsync<16>(to + r * Ld + j + piece * PieceEntries,
                                      from + r * Stride + j + piece * PieceEntries);
                else
#pragma unroll
                    for (int q = 0; q < kPacket; ++q)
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

    template <int Count, class Real>
    __device__ void loadPacket(const Real *from, Real *to)
    {
        if constexpr (std::is_same_v<Real, float> && Count == 4)
        {
            const float4 v = *reinterpret_cast<const float4 *>(from);
            to[0] = v.x, to[1] = v.y, to[2] = v.z, to[3] = v.w;
        }
        else if constexpr (std::is_same_v<Real, float> && Count == 2)
        {
            const float2 v = *reinterpret_cast<const float2 *>(from);
            to[0] = v.x, to[1] = v.y;
        }
        else
#pragma unroll
            for (int q = 0; q < Count; ++q) to[q] = from[q];
    }

    template <int Count, class Real>
    __device__ void storePacket(const Real *from, Real *to)
    {
        if constexpr (std::is_same_v<Real, float> && Count == 4)
            *reinterpret_cast<float4 *>(to) = {from[0], from[1], from[2], from[3]};
        else if constexpr (std::is_same_v<Real, float> && Count == 2)
            *reinterpret_cast<float2 *>(to) = {from[0], from[1]};
        else
#pragma unroll
            for (int q = 0; q < Count; ++q) to[q] = from[q];
    }

    // Interleaving 4-scalar packets across the G tiles spreads adjacent lanes over distinct shared-memory banks,
    // falling back to a 2-scalar tail packet when T is not a multiple of four.
    template <Staging S, int T, int G>
    struct TileAxis
    {
        static constexpr int Packet = S == Staging::KContiguous ? 1 : kPacket;
        static constexpr int Whole = T / Packet * Packet, Rest = T - Whole;

        __device__ static int position(int i, int index)
        {
            if (i < Whole) return i / Packet * Packet * G + Packet * index + i % Packet;
            return Whole * G + Rest * index + i - Whole;
        }

        template <int Ld, class Real>
        __device__ static void load(const Real *stage, int index, int k, int q, Real (&x)[kPacket][T])
        {
            if constexpr (S == Staging::KMajor)
            {
                const Real *row = stage + (k + q) * Ld;
#pragma unroll
                for (int i = 0; i < Whole; i += Packet) loadPacket<Packet>(row + position(i, index), x[q] + i);
                if constexpr (Rest > 0) loadPacket<Rest>(row + position(Whole, index), x[q] + Whole);
            }
            else if (q == 0)
#pragma unroll
                for (int i = 0; i < T; ++i)
                {
                    Real v[kPacket];
                    loadPacket<kPacket>(stage + position(i, index) * Ld + k, v);
#pragma unroll
                    for (int step = 0; step < kPacket; ++step) x[step][i] = v[step];
                }
        }
    };
#endif
} // namespace sre
