#pragma once

#include "sre/legendre/dense_product_tables.hpp"
#include "sre/legendre/dense_products.cuh"
#include "sre/mapping/team_mapping.cuh"
#include "sre/runtime/batch_mask.hpp"
#include "sre/runtime/host_device.hpp"
#include "sre/team/part_lanes.cuh"
#include "sre/team/team_kernels.cuh"

#include <algorithm>

namespace sre
{
    struct FusedRequirements
    {
        unsigned long block_bytes;
        long ranks;
    };

    // TeamWorkspace dry-runs a mapped program once to size its per-block global fallback workspace and peak cluster
    // rank count.
    struct TeamWorkspace
    {
        using Condition = BatchMask;
        struct Fork
        {
        };
        int lanes;
        DenseProductTables tables;
        unsigned long bytes = 0;
        long ranks = 1;

        SRE_HD Condition condition(const int *, int = 1) const { return {}; }
        template <int W, class F>
        SRE_HD void items(long, const F &)
        {
            if constexpr (W > 1) bytes = std::max(bytes, teamBytes<W, F>() * (lanes / W));
        }
        template <int W, class F>
        SRE_HD void spreadItems(long count, const F &f)
        {
            items<W>(count, f);
            ranks = std::max(ranks, (count * W + lanes - 1) / lanes);
        }
        template <int W, class F>
        SRE_HD void lightItems(long count, const F &f)
        {
            items<W>(count, f);
            if constexpr (W > 1)
                if (count * W > lanes) lightItems<W / 2>(count, f);
        }
        template <class F>
        SRE_HD void partItems(long count, int parts, const F &)
        {
            ranks = std::max(ranks, (count * partTeamWidth(parts, kWarpLanes) + lanes - 1) / lanes);
        }
        template <class F>
        SRE_HD void threads(long, const F &)
        {
        }
        template <class F, class... Conditions>
        SRE_HD void control(const F &, const Conditions &...)
        {
        }
        template <class... Conditions>
        SRE_HD void vote(const Conditions &...)
        {
        }
        template <class Body>
        SRE_HD void loop(const Condition &, Body &&body)
        {
            body();
        }
        template <class Body>
        SRE_HD void branch(const Condition &, Body &&body)
        {
            body();
        }
        template <class Body>
        SRE_HD void repeat(int, const Condition &, Body &&body)
        {
            body(0);
        }
        template <class Body>
        SRE_HD Fork fork(Body &&body)
        {
            body();
            return {};
        }
        SRE_HD void join(Fork) {}
        template <class Field>
        SRE_HD void transform(Product, const Field *, Field *, int fields)
        {
            bytes = std::max(bytes, denseStagingBytes(tables, fields));
        }
        template <class Program>
        SRE_HD void fuse(const Program &program)
        {
            program(*this);
        }
    };

    template <class Program>
    SRE_HD FusedRequirements fusedRequirements(const Program &program, const DenseProductTables &tables)
    {
        TeamWorkspace measure{TeamLanesOf<Program>, tables};
        program(measure);
        return {measure.bytes, measure.ranks};
    }
} // namespace sre
