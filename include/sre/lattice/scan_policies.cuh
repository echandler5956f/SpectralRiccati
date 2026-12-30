#pragma once

#include "sre/lattice/view_factor_kernels.cuh"
#include "sre/linalg/double_float.hpp"
#include "sre/scan/scan_plan.hpp"
#include "sre/team/team_triple.cuh"

namespace sre
{
    // Recursive time scans in Algorithm 2 compose condensed view triples by (48).
    // Backward sweeps store values at each view's right endpoint, while forward sweeps store them at the left endpoint.
    template <class Real, int N>
    struct TripleLevels
    {
        LeveledFields<FieldReal<Real>> triples;
        LeveledFields<FieldReal<Real>> values;

        struct Fields
        {
            FieldReal<Real> *triples, *values;
            long stride;
        };
        SRE_HD Fields at(const ScanPlan &plan, int b, int level) const
        {
            long stride;
            FieldReal<Real> *triple = triples.view(plan, b, level, stride);
            return {triple, values.view(plan, b, level, stride), stride};
        }

        template <int W>
        struct Work
        {
            TripleArrays<Real, N, W> run_triple, item_triple, out_triple;
            MergeWork<Real, N, W> merge;
            TeamMatrix<Real, N, N, W> value_matrix;
            SRE_HD explicit Work(TeamArena<W> &arena)
                : run_triple(arena), item_triple(arena), out_triple(arena), merge(arena), value_matrix(arena)
            {
            }
            SRE_HD TripleTiles<Real, N, W> run() { return run_triple.tiles(); }
            SRE_HD TripleTiles<Real, N, W> item() { return item_triple.tiles(); }
            SRE_HD TripleTiles<Real, N, W> out() { return out_triple.tiles(); }
            SRE_HD TeamTile<Real, N, N, W> value() { return value_matrix.tile(); }
        };

        template <int W>
        SRE_HD void load(const Team<W> &team, const Fields &at, int i, TripleTiles<Real, N, W> triple) const
        {
            teamLoadTriple(team, viewItem<W, TripleSize<N>, ViewLayoutFor<N>>(at.triples, at.stride, i), triple);
        }
        template <int W>
        SRE_HD void store(const Team<W> &team, const Fields &at, int i, TripleTiles<Real, N, W> triple) const
        {
            teamStoreTriple(team, triple, viewItem<W, TripleSize<N>, ViewLayoutFor<N>>(at.triples, at.stride, i));
        }
        template <int W>
        SRE_HD void combine(const Team<W> &team, TripleTiles<Real, N, W> left, TripleTiles<Real, N, W> right,
                            TripleTiles<Real, N, W> out, Work<W> &work) const
        {
            teamMerge(team, left, right, work.merge, out);
        }
        template <int W>
        SRE_HD void loadValue(const Team<W> &team, const Fields &at, int i, TeamTile<Real, N, N, W> value) const
        {
            teamLoad(team, viewItem<W, TriangleSize<N>, ViewLayoutFor<N>>(at.values, at.stride, i), value);
        }
        template <class Sweep, int W>
        SRE_HD void advanceBy(const Sweep &sweep, const Team<W> &team, const Fields &at, int i,
                              TeamTile<Real, N, N, W> value, Work<W> &work) const
        {
            load(team, at, i, work.item());
            sweep.apply(team, work.item(), value, work);
        }
        template <int W>
        SRE_HD void storeValue(const Team<W> &team, const Fields &at, int i, TeamTile<Real, N, N, W> value) const
        {
            teamStore(team, value, viewItem<W, TriangleSize<N>, ViewLayoutFor<N>>(at.values, at.stride, i));
        }
    };

    template <class Real, int N>
    struct RiccatiSweep : TripleLevels<Real, N>
    {
        static constexpr bool Backward = true;
        const double *terminal_hessians;
        long long *morse_indices;

        template <int W>
        SRE_HD void initial(const Team<W> &team, int b, TeamTile<Real, N, N, W> value) const
        {
            if (team.lane == 0) morse_indices[b] = 0;
            teamLoad(team, adjacentItem<TriangleSize<N>>(terminal_hessians + long(b) * TriangleSize<N>), value);
        }
        template <int W>
        SRE_HD void apply(const Team<W> &team, TripleTiles<Real, N, W> run, TeamTile<Real, N, N, W> value,
                          typename TripleLevels<Real, N>::template Work<W> &work) const
        {
            teamRiccatiMap(team, run, value, work.merge);
        }
        template <int W>
        SRE_HD void advance(const Team<W> &team, const typename TripleLevels<Real, N>::Fields &at, int i,
                            TeamTile<Real, N, N, W> value, typename TripleLevels<Real, N>::template Work<W> &work) const
        {
            this->advanceBy(*this, team, at, i, value, work);
        }
    };

    template <class Real, int N>
    struct KalmanSweep : TripleLevels<Real, N>
    {
        static constexpr bool Backward = false;

        template <int W>
        SRE_HD void initial(const Team<W> &team, int, TeamTile<Real, N, N, W> value) const
        {
            teamZeroInPass(team, value);
            team.sync();
        }
        template <int W>
        SRE_HD void apply(const Team<W> &team, TripleTiles<Real, N, W> run, TeamTile<Real, N, N, W> value,
                          typename TripleLevels<Real, N>::template Work<W> &work) const
        {
            teamKalmanMap(team, run, value, work.merge);
        }
        template <int W>
        SRE_HD void advance(const Team<W> &team, const typename TripleLevels<Real, N>::Fields &at, int i,
                            TeamTile<Real, N, N, W> value, typename TripleLevels<Real, N>::template Work<W> &work) const
        {
            this->advanceBy(*this, team, at, i, value, work);
        }
    };

    // Storing closed-loop transitions relative to the identity preserves low-order mantissa digits across narrow views.
    template <class Real, int N>
    struct TransitionProducts
    {
        LeveledFields<FieldReal<Real>> transitions;

        SRE_HD TransitionProducts from(const ScanPlan &plan, long b) const { return {transitions.from(plan, b)}; }

        struct Fields
        {
            FieldReal<Real> *transitions;
            long stride;
        };
        SRE_HD Fields at(const ScanPlan &plan, int b, int level) const
        {
            long stride;
            FieldReal<Real> *field = transitions.view(plan, b, level, stride);
            return {field, stride};
        }

        template <int W>
        struct Work
        {
            TeamMatrix<Real, N, N, W> run_product, item_product, out_product;
            SRE_HD explicit Work(TeamArena<W> &arena) : run_product(arena), item_product(arena), out_product(arena) {}
            SRE_HD TeamTile<Real, N, N, W> run() { return run_product.tile(); }
            SRE_HD TeamTile<Real, N, N, W> item() { return item_product.tile(); }
            SRE_HD TeamTile<Real, N, N, W> out() { return out_product.tile(); }
        };

        template <int W>
        SRE_HD void load(const Team<W> &team, const Fields &at, int i, TeamTile<Real, N, N, W> transition) const
        {
            teamLoad(team, viewItem<W, N * N, ViewLayoutFor<N>>(at.transitions, at.stride, i), transition);
        }
        template <int W>
        SRE_HD void store(const Team<W> &team, const Fields &at, int i, TeamTile<Real, N, N, W> transition) const
        {
            teamStore(team, transition, viewItem<W, N * N, ViewLayoutFor<N>>(at.transitions, at.stride, i));
        }
        template <int W>
        SRE_HD void combine(const Team<W> &team, TeamTile<Real, N, N, W> left, TeamTile<Real, N, N, W> right,
                            TeamTile<Real, N, N, W> out, Work<W> &) const
        {
            teamAssign(team, out, right * left);
            teamForEntries(team, [](auto &z, const auto &y, const auto &x) { z += y + x; }, out, right, left);
        }
    };
} // namespace sre
