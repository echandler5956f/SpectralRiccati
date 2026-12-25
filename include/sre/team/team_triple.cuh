#pragma once

#include "sre/team/team_fields.cuh"
#include "sre/team/tile_entries.cuh"
#include "sre/team/tile_products.cuh"

namespace sre
{
    // Each view triple (D, Sigma, Omega) represents the condensed two-point relation of Section VI-E and (47)-(48).
    // Storing the increment D = F - I rather than F preserves low-order digits when short-view transitions near the
    // identity are composed across long horizons.
    template <class Real, int N, int W>
    struct TripleTiles
    {
        TeamTile<Real, N, N, W> transition_increment, covariance, curvature;
    };

    template <class Real, int N, int W>
    struct TripleArrays
    {
        TeamMatrix<Real, N, N, W> transition_increment, covariance, curvature;

        SRE_HD explicit TripleArrays(TeamArena<W> &arena)
            : transition_increment(arena), covariance(arena), curvature(arena)
        {
        }
        SRE_HD TripleTiles<Real, N, W> tiles()
        {
            return {transition_increment.tile(), covariance.tile(), curvature.tile()};
        }
    };

    template <class Item, class Real, int N, int W>
    SRE_HD void teamLoadTriple(const Team<W> &team, Item item, TripleTiles<Real, N, W> triple)
    {
        constexpr int Dense = N * N, Triangle = TriangleSize<N>;
        teamLoad(team, item.template part<Dense>(0), triple.transition_increment);
        teamLoad(team, item.template part<Triangle>(Dense), triple.covariance);
        teamLoad(team, item.template part<Triangle>(Dense + Triangle), triple.curvature);
    }
    template <class Item, class Real, int N, int W>
    SRE_HD void teamStoreTriple(const Team<W> &team, TripleTiles<Real, N, W> triple, Item item)
    {
        constexpr int Dense = N * N, Triangle = TriangleSize<N>;
        teamStore(team, triple.transition_increment, item.template part<Dense>(0));
        teamStore(team, triple.covariance, item.template part<Triangle>(Dense));
        teamStore(team, triple.curvature, item.template part<Triangle>(Dense + Triangle));
    }

    template <class Real, int N, int W>
    struct MergeWork
    {
        TeamMatrix<Real, N, N, W> resolvent, closed_loop, regulated_covariance, product;

        SRE_HD explicit MergeWork(TeamArena<W> &arena)
            : resolvent(arena), closed_loop(arena), regulated_covariance(arena), product(arena)
        {
        }
    };

    template <class Real, int N, int W>
    SRE_HD void teamClosedLoop(const Team<W> &team, TeamTile<Real, N, N, W> transition_increment,
                               TeamTile<Real, N, N, W> covariance, TeamTile<Real, N, N, W> hessian,
                               TeamTile<Real, N, N, W> resolvent, TeamTile<Real, N, N, W> closed_loop,
                               TeamTile<Real, N, N, W> product)
    {
        teamAssign(team, product, covariance * hessian);
        teamForEntries(
            team, [](auto &m, auto &x, const auto &increment) { m = x, x = increment - x; }, resolvent, product,
            transition_increment);
        teamShiftDiagonalInPass(team, resolvent, Real(1));
        team.sync();
        teamInverse(team, resolvent);
        teamAssign(team, closed_loop, resolvent * product);
    }

    // Associative composition in (48) merges two adjacent view triples in incremental transition form.
    template <class Real, int N, int W>
    SRE_HD void teamMerge(const Team<W> &team, TripleTiles<Real, N, W> left, TripleTiles<Real, N, W> right,
                          MergeWork<Real, N, W> &work, TripleTiles<Real, N, W> out)
    {
        const TeamTile<Real, N, N, W> resolvent = work.resolvent.tile(), closed_loop = work.closed_loop.tile(),
                                      regulated_covariance = work.regulated_covariance.tile(),
                                      product = work.product.tile();
        teamClosedLoop(team, left.transition_increment, left.covariance, right.curvature, resolvent, closed_loop,
                       product);
        teamAssign(team, product, right.curvature * closed_loop);
        teamForEntriesInPass(
            team, [](auto &x, auto &z, const auto &right, const auto &left) { x += right, z = left + x; }, product,
            out.curvature, right.curvature, left.curvature);
        teamForEntriesInPass(
            team, [](auto &z, const auto &right, const auto &x) { z = right + x; }, out.transition_increment,
            right.transition_increment, closed_loop);
        team.sync();
        teamAdd(team, symmetric(out.curvature), transpose(left.transition_increment) * product);
        teamSymmetrize(team, out.curvature);
        teamAdd(team, out.transition_increment, right.transition_increment * closed_loop);
        teamAssign(team, regulated_covariance, resolvent * left.covariance);
        teamAssign(team, product, right.transition_increment * regulated_covariance);
        teamForEntries(
            team, [](auto &x, auto &z, const auto &regulated, const auto &right) { x += regulated, z = right + x; },
            product, out.covariance, regulated_covariance, right.covariance);
        teamAdd(team, symmetric(out.covariance), product * transpose(right.transition_increment));
        teamSymmetrize(team, out.covariance);
    }

    // The backward Riccati boundary map in (48a) updates the cost-to-go Hessian across a view summary in place.
    template <class Real, int N, int W>
    SRE_HD void teamRiccatiMap(const Team<W> &team, TripleTiles<Real, N, W> run, TeamTile<Real, N, N, W> hessian,
                               MergeWork<Real, N, W> &work)
    {
        const TeamTile<Real, N, N, W> resolvent = work.resolvent.tile(), closed_loop = work.closed_loop.tile(),
                                      product = work.product.tile();
        teamClosedLoop(team, run.transition_increment, run.covariance, hessian, resolvent, closed_loop, product);
        teamAssign(team, product, hessian * closed_loop);
        teamForEntries(
            team, [](auto &x, auto &p, const auto &curvature) { x += p, p = curvature + x; }, product, hessian,
            run.curvature);
        teamAdd(team, symmetric(hessian), transpose(run.transition_increment) * product);
        teamSymmetrize(team, hessian);
    }

    // The forward Kalman boundary map in (48b) updates the state covariance across a view summary in place.
    template <class Real, int N, int W>
    SRE_HD void teamKalmanMap(const Team<W> &team, TripleTiles<Real, N, W> run, TeamTile<Real, N, N, W> covariance,
                              MergeWork<Real, N, W> &work)
    {
        const TeamTile<Real, N, N, W> resolvent = work.resolvent.tile(), updated_covariance = work.closed_loop.tile(),
                                      product = work.product.tile();
        teamIdentity(team, resolvent);
        teamAdd(team, resolvent, covariance * run.curvature);
        teamInverse(team, resolvent);
        teamAssign(team, updated_covariance, resolvent * covariance);
        teamAssign(team, product, run.transition_increment * updated_covariance);
        teamForEntries(
            team, [](auto &x, auto &sigma, const auto &updated, const auto &covariance)
            { x += updated, sigma = covariance + x; }, product, covariance, updated_covariance, run.covariance);
        teamAdd(team, symmetric(covariance), product * transpose(run.transition_increment));
        teamSymmetrize(team, covariance);
    }
} // namespace sre
