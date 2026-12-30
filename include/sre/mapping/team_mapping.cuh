#pragma once

#include "sre/legendre/dense_products.cuh"
#include "sre/runtime/batch_mask.hpp"
#include "sre/team/part_lanes.cuh"
#include "sre/team/team_kernels.cuh"

#include <algorithm>

namespace sre
{
    // TeamMapping fuses a subprogram for one problem into a persistent kernel on one thread block or a multi-block
    // cluster, pre-shifting batch pointers so every phase addresses local problem 0. In a multi-block cluster, rank 0
    // executes single-block phases while auxiliary ranks join distributed phases and meet every control barrier in
    // lockstep.
    template <int L>
    struct TeamMapping
    {
        using Condition = BatchMask;
        struct Fork
        {
        };

        Team<L> team;
        DenseProductTables tables;
        char *shared, *workspace;
        unsigned long capacity;
        int rank, ranks;
        Condition innermost;
        bool enabled;

        __device__ TeamMapping(int lane, int block_rank, int block_ranks, const DenseProductTables &dense, char *memory,
                               unsigned long bytes, char *global, BatchMask launched)
            : team{lane, 0xffffffffu, nullptr}, tables(dense), shared(memory), workspace(global), capacity(bytes),
              rank(block_rank), ranks(block_ranks), innermost(launched), enabled(launched.keeps(0))
        {
        }

        __device__ Condition condition(const int *flags, int keep = 1) const { return {flags, keep}; }

        template <int W, class F>
        __device__ void items(long count, const F &f)
        {
            if (!enabled || rank != 0) return;
            stride<W>(count, f, 0, L / W);
            team.sync();
        }

        template <int W, class F>
        __device__ void spreadItems(long count, const F &f)
        {
            if (!enabled) return;
            constexpr int Teams = L / W;
            barrier();
            stride<W>(count, f, rank * Teams, ranks * Teams);
            barrier();
        }

        template <int W, class F>
        __device__ void lightItems(long count, const F &f)
        {
            if constexpr (W > 1)
                if (count * W > long(ranks) * L) return lightItems<W / 2>(count, f);
            spreadItems<W>(count, f);
        }

        template <class F>
        __device__ void partItems(long count, int, const F &f)
        {
            if (!enabled) return;
            barrier();
            const PartLanes lanes = threadPartLanes(partTeamWidth(f.parts(0), widestPartTeam(count, long(ranks) * L)));
            const long warps = (count * lanes.width + kWarpLanes - 1) / kWarpLanes;
            for (long warp = team.lane / kWarpLanes * ranks + rank; warp < warps; warp += L / kWarpLanes * ranks)
            {
                const long item = (warp * kWarpLanes + team.lane % kWarpLanes) / lanes.width;
                if (item < count) f(lanes, 0, int(item));
            }
            barrier();
        }

        template <class F>
        __device__ void threads(long count, const F &f)
        {
            if (!enabled || rank != 0) return;
            for (long entry = team.lane; entry < count; entry += L) f(0, int(entry));
            team.sync();
        }

        // Two cluster barriers bracket f(0) so every rank finishes reading condition flags at prior loop boundaries
        // before lane 0 mutates them, and sees the updated flags before control flow branches.
        template <class F, class... Conditions>
        __device__ void control(const F &f, const Conditions &...)
        {
            if (!enabled) return;
            barrier();
            if (rank == 0 && team.lane == 0) f(0);
            barrier();
            enabled = innermost.keeps(0);
        }
        template <class... Conditions>
        __device__ void vote(const Conditions &...)
        {
        }

        template <class Body>
        __device__ void loop(const Condition &c, Body &&body)
        {
            const Condition outer = enter(c);
            for (; enabled; enabled = c.keeps(0)) body();
            leave(outer);
        }
        template <class Body>
        __device__ void branch(const Condition &c, Body &&body)
        {
            const Condition outer = enter(c);
            if (enabled) body();
            leave(outer);
        }
        template <class Body>
        __device__ void repeat(int count, const Condition &c, Body &&body)
        {
            const Condition outer = enter(c);
            for (int j = 0; j < count && enabled; ++j, enabled = c.keeps(0)) body(j);
            leave(outer);
        }

        template <class Body>
        __device__ Fork fork(Body &&body)
        {
            body();
            return {};
        }
        __device__ void join(Fork) {}

        template <class Field>
        __device__ void transform(Product product, const Field *in, Field *out, int fields)
        {
            if (!enabled || rank != 0) return;
            char *staged = denseStagingBytes(tables, fields) <= capacity ? shared : workspace;
            denseProduct(team, tables, product, in, out, fields, staged);
        }

        template <class Program>
        __device__ void fuse(const Program &program)
        {
            program(*this);
        }

    private:
        template <int W, class F>
        __device__ void stride(long count, const F &f, int first, int slots)
        {
            static_assert(!Team<W>::Block, "a problem's blocks hand out warp-segment teams");
            const unsigned long bytes = W == 1 ? 0 : teamBytes<W, F>();
            char *arenas = L / W * bytes <= capacity ? shared : workspace;
            for (long item = first + team.lane / W; item < count; item += slots)
            {
                TeamArena<W> arena{arenas + team.lane / W * bytes};
                typename F::template Work<W> work(arena);
                f(segmentTeam<W>(), 0, int(item), work);
            }
        }

        __device__ void barrier() const
        {
            if (ranks == 1) __syncthreads();
            else clusterBarrier();
        }

        __device__ Condition enter(const Condition &c)
        {
            const Condition outer = innermost;
            innermost = c;
            enabled = c.keeps(0);
            return outer;
        }
        __device__ void leave(const Condition &outer)
        {
            innermost = outer;
            enabled = outer.keeps(0);
        }
    };

    template <class Program>
    constexpr int teamLanesOf()
    {
        if constexpr (requires { Program::TeamLanes; }) return Program::TeamLanes;
        else return kBlockTeamLanes;
    }
    template <class Program>
    inline constexpr int TeamLanesOf = teamLanesOf<Program>();
    // Single-warp subprograms such as ScanTop reserve zero shared memory and pack 16 blocks per SM.
    SRE_HD constexpr int teamBlocks(int lanes) { return lanes == kWarpLanes ? kBlockTeamLanes / kWarpLanes : 1; }

    template <class Program>
    __global__ void __launch_bounds__(TeamLanesOf<Program>, teamBlocks(TeamLanesOf<Program>))
        problemTeamsKernel(Program program, DenseProductTables tables, BatchMask mask, long first, long end, int ranks,
                           unsigned long capacity, char *workspace, unsigned long workspace_bytes)
    {
        extern __shared__ __align__(16) char shared[];
        const long teams = gridDim.x / ranks;
        for (long b = first + blockIdx.x / ranks; b < end; b += teams)
        {
            TeamMapping<TeamLanesOf<Program>> map(threadIdx.x, blockIdx.x % ranks, ranks, tables, shared, capacity,
                                                  workspace + blockIdx.x * workspace_bytes,
                                                  {mask.flags ? mask.flags + b : nullptr, mask.keep});
            program.from(b)(map);
        }
    }
} // namespace sre
