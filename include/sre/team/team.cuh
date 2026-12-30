#pragma once

#include "sre/runtime/host_device.hpp"
#include "sre/team/row_stride.hpp"

namespace sre
{
    inline constexpr int kWarpLanes = 32;
    inline constexpr int kBlockTeamLanes = 512;
    inline constexpr int kClusterBlocks = 8;
    // Narrow block teams claim kLaneScratch bytes of shared memory per lane so multiple blocks co-reside on one SM
    // while leaving capacity for L1 cache.
    inline constexpr unsigned long kLaneScratch = 192, kBlockTeamScratch = 48 * 1024;
    SRE_HD constexpr unsigned long blockTeamScratch(int width)
    {
        return width * kLaneScratch < kBlockTeamScratch ? width * kLaneScratch : kBlockTeamScratch;
    }

    // GPUs before Hopper (compute capability 9.0) lack thread-block clusters and never launch one.
    SRE_HD void clusterBarrier()
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
    }

#ifdef __CUDA_ARCH__
    template <class T>
    __device__ const T *sharedOfRank(const T *shared, [[maybe_unused]] int rank)
    {
#if __CUDA_ARCH__ >= 900
        asm("mapa.shared::cluster.u64 %0, %1, %2;" : "=l"(shared) : "l"(shared), "r"(rank));
#endif
        return shared;
    }

    // Compute capabilities below 8.0 lack hardware __reduce_max_sync and fall back to butterfly warp shuffles.
    __device__ inline unsigned warpMax(unsigned mask, unsigned x)
    {
#if __CUDA_ARCH__ >= 800
        return __reduce_max_sync(mask, x);
#else
        for (int offset = kWarpLanes / 2; offset > 0; offset /= 2) x = max(x, __shfl_xor_sync(mask, x, offset));
        return x;
#endif
    }
#endif

    // Team<W> unifies cooperative linear algebra across a single GPU thread, a warp or subwarp, a multi-warp thread
    // block, a multi-block cluster, or a CPU SIMD thread (W = kVectorThread). Multi-lane GPU teams carve
    // 16-byte-aligned scratch arrays from TeamArena, single-lane GPU teams hold them in registers, and CPU vector
    // threads align scratch arrays to 64-byte cache lines.
    template <int W>
    struct Team
    {
        static_assert((W & (W - 1)) == 0 && W <= kClusterBlocks * kBlockTeamLanes,
                      "a team is a power-of-two group of lanes, at most a portable cluster of blocks");
        static constexpr int Width = W == kVectorThread ? 1 : W;
        static constexpr bool Block = W > kWarpLanes, Cluster = W > kBlockTeamLanes;
        static constexpr int BlockLanes = Cluster ? kBlockTeamLanes : Width, Ranks = Width / BlockLanes;
        int lane;
        unsigned mask = 0xffffffffu;
        char *scratch = nullptr;

        SRE_HD int rank() const { return lane / BlockLanes; }
        SRE_HD Team<BlockLanes> block() const { return {lane % BlockLanes, mask, scratch}; }

        template <class F>
        SRE_HD void forRange(int begin, int end, F &&f) const
        {
            for (int e = begin + lane; e < end; e += Width) f(e);
        }
        template <int Count, class F>
        SRE_HD void forEach(F &&f) const
        {
            if constexpr (Width == 1)
            {
#pragma unroll
                for (int e = 0; e < Count; ++e) f(e);
            }
            else
                for (int e = lane; e < Count; e += W) f(e);
        }
        template <int Count, class Load, class Store>
        SRE_HD void forEachStaged(Load &&load, Store &&store) const
        {
            constexpr int PerLane = (Count + Width - 1) / Width, Batch = PerLane < kWarpLanes ? PerLane : kWarpLanes;
            for (int first = lane; first < Count; first += Batch * Width)
            {
                decltype(load(0)) staged[Batch];
#pragma unroll
                for (int i = 0; i < Batch; ++i)
                    if (first + i * Width < Count) staged[i] = load(first + i * Width);
#pragma unroll
                for (int i = 0; i < Batch; ++i)
                    if (first + i * Width < Count) store(first + i * Width, staged[i]);
            }
        }
        template <class T, class Op>
        SRE_HD T reduce(T x, [[maybe_unused]] Op op) const
        {
#ifdef __CUDA_ARCH__
            constexpr int Segment = Block ? kWarpLanes : W;
            if constexpr (W > 1)
                for (int offset = Segment / 2; offset > 0; offset /= 2)
                    x = op(x, __shfl_xor_sync(mask, x, offset, Segment));
            if constexpr (Block)
                x = combine<BlockLanes / kWarpLanes>(x, op, lane % BlockLanes / kWarpLanes,
                                                     [](const T *partials, int warp) { return partials + warp; });
            if constexpr (Cluster)
                x = combine<Ranks>(x, op, 0, [](const T *partials, int rank) { return sharedOfRank(partials, rank); });
#endif
            return x;
        }
        template <class T>
        SRE_HD T sum(T x) const
        {
            return reduce(x, [](T a, T b) { return a + b; });
        }
        SRE_HD void sync() const
        {
#ifdef __CUDA_ARCH__
            if constexpr (Cluster) clusterBarrier();
            else if constexpr (Block) __syncthreads();
            else if constexpr (W > 1) __syncwarp(mask);
#endif
        }

    private:
#ifdef __CUDA_ARCH__
        template <int Count, class T, class Op, class Locate>
        __device__ T combine(T x, Op op, int own, Locate locate) const
        {
            T *partials = reinterpret_cast<T *>(scratch);
            sync();
            if (lane % kWarpLanes == 0 && (own > 0 || lane % BlockLanes == 0)) partials[own] = x;
            sync();
            x = *locate(partials, 0);
            for (int k = 1; k < Count; ++k) x = op(x, *locate(partials, k));
            sync();
            return x;
        }
#endif
    };

    template <class T, int Count, int W>
    struct TeamArray
    {
        T *v;
        SRE_HD T *data() const { return v; }
    };

    template <class T, int Count>
    struct TeamArray<T, Count, 1>
    {
        T v[Count];
        SRE_HD T *data() { return v; }
        SRE_HD const T *data() const { return v; }
    };

    template <int W>
    struct TeamArena
    {
        char *base;
        unsigned long used = 0;

        // Implicit conversion carves the next 16-byte-aligned slice so Work member initializers need not repeat each
        // TeamArray's type and length.
        template <class T, int Count>
        SRE_HD operator TeamArray<T, Count, W>()
        {
            if constexpr (W == 1) return {};
            else
            {
                constexpr unsigned long kAlignment = W == kVectorThread ? 64 : 16;
                TeamArray<T, Count, W> out{reinterpret_cast<T *>(base + used)};
                used += (Count * sizeof(T) + kAlignment - 1) / kAlignment * kAlignment;
                return out;
            }
        }
    };

    template <int W, class F>
    SRE_HD unsigned long teamBytes()
    {
        TeamArena<W> arena{nullptr};
        typename F::template Work<W> work(arena);
        return arena.used;
    }
} // namespace sre
