#pragma once

#include "sre/linalg/packed_hamiltonian.hpp"
#include "sre/team/tile_entries.cuh"
#include "sre/team/tile_products.cuh"

#include <type_traits>

namespace sre
{
    // Every 2N x 2N Hamiltonian H = [A, -N; -Q, -A^T] in (17)-(18) and Algorithm 1 stores only its three N x N
    // blocks [A, N, Q] with N and Q kept symmetric. A full 2N x 2N matrix is materialized only for the resolvent
    // pivot I + H G_k in (26).
    template <int N>
    inline constexpr int HamiltonianSize = 3 * N * N;

    template <int N, class Real>
    SRE_HD Real *authorityBlock(Real *h)
    {
        return h + N * N;
    }
    template <int N, class Real>
    SRE_HD Real *curvatureBlock(Real *h)
    {
        return h + 2 * N * N;
    }

    template <int N, class Real, int W>
    struct HamiltonianView
    {
        TeamTile<Real, 3 * N, N, W> blocks;

        SRE_HD_PART operator HamiltonianView<N, const Real, W>() const
            requires(!std::is_const_v<Real>)
        {
            return {blocks};
        }
        SRE_HD_PART TeamTile<Real, N, N, W> drift() const { return blocks.template rows<N>(0); }
        SRE_HD_PART TeamTile<Real, N, N, W> authority() const { return blocks.template rows<N>(N); }
        SRE_HD_PART TeamTile<Real, N, N, W> curvature() const { return blocks.template rows<N>(2 * N); }
    };

    template <int N, class Real, int W, class Value>
    SRE_HD void teamExpandHamiltonian(const Team<W> &team, Value &&value, HamiltonianView<N, Real, W> h)
    {
        constexpr int T = TriangleSize<N>, E = PackedHamiltonianSize<N>, Width = Team<W>::Width;
#pragma unroll
        for (int l = 0; l < (E + Width - 1) / Width; ++l)
        {
            const int e = team.lane + l * Width;
            if (e >= E) continue;
            const Real x = value(l);
            if (e < N * N)
            {
                h.drift()[e] = x;
                continue;
            }
            int r, c;
            packedEntry<N>((e - N * N) % T, r, c);
            const auto block = e < N * N + T ? h.authority() : h.curvature();
            block(r, c) = block(c, r) = x;
        }
        team.sync();
    }

    template <int N, class Real, int W>
    SRE_HD void teamApplyHamiltonian(const Team<W> &team, const Real *h, const Real *x, Real *y, Real alpha = Real(1),
                                     Real beta = Real(0))
    {
        const Real *n = authorityBlock<N>(h), *q = curvatureBlock<N>(h);
        team.template forEach<2 * N>(
            [&](int r)
            {
                Real sum = 0;
                if (r < N)
                    for (int c = 0; c < N; ++c) sum += h[r * N + c] * x[c] - n[r * N + c] * x[N + c];
                else
                    for (int c = 0; c < N; ++c) sum -= q[(r - N) * N + c] * x[c] + h[c * N + r - N] * x[N + c];
                y[r] = alpha * sum + (beta == Real(0) ? Real(0) : beta * y[r]);
            });
        team.sync();
    }

    // For J = [0, I; -I, 0] and x = [x1; x2], y1 accumulates the bottom rows (-y_1) and y2 the top rows (y_2) of J H x.
    template <class H, class In, class Out, class Real, int W>
    SRE_HD_PART void teamSwappedProductInPass(const Team<W> &team, H h, In x1, In x2, Out y1, Out y2, Real keep)
    {
        teamAccumulateInPass(team, y1, h.authority() * x2 - h.drift() * x1, keep);
        teamAccumulateInPass(team, y2, -(h.curvature() * x1 + transpose(h.drift()) * x2), keep);
    }
    template <class H, class In, class Out, int W>
    SRE_HD void teamAddProductOfSwapped(const Team<W> &team, H h, In x, Out out)
    {
        constexpr int N = decltype(h.drift())::Rows;
        const auto x1 = x.template rows<N>(0), x2 = x.template rows<N>(N);
        const auto y1 = out.template rows<N>(0), y2 = out.template rows<N>(N);
        teamAddInPass(team, y1, h.drift() * x2 + h.authority() * x1);
        teamAddInPass(team, y2, transpose(h.drift()) * x1 - h.curvature() * x2);
        team.sync();
    }

    template <class H, class In, class Out, int W>
    SRE_HD void teamSubtractHamiltonianProduct(const Team<W> &team, H h, In x, Out out)
    {
        constexpr int N = decltype(h.drift())::Rows;
        const auto x1 = x.template rows<N>(0), x2 = x.template rows<N>(N);
        const auto y1 = out.template rows<N>(0), y2 = out.template rows<N>(N);
        teamAddInPass(team, y1, h.authority() * x2 - h.drift() * x1);
        teamAddInPass(team, y2, h.curvature() * x1 + transpose(h.drift()) * x2);
        team.sync();
    }

    // Mode k sees the return path G_k = (tau zeta_{k+1})^2 H_breve_{k+1} in (22a)-(22c) and (25), with zeta_{k+1}
    // from (8) and H_breve_s = 0 at the top mode. At the mean mode k = 0, Gauss-Legendre symplecticity X_{00} = 1/2
    // shifts Upsilon_0 by -(tau / 2) I and terminal curvature Q_f adds tau Q_f to Xi_0.
    template <int N, class Real, int W>
    SRE_HD void teamReturnPath(const Team<W> &team, const Real *effective_above, Real coupling, Real tau,
                               bool mean_mode, const Real *terminal_hessian, Real *g)
    {
        const Real scale = coupling * coupling;
        team.template forEach<HamiltonianSize<N>>(
            [&](int e)
            {
                const int block = e / (N * N), i = e % (N * N);
                Real value = effective_above ? scale * effective_above[e] : Real(0);
                if (mean_mode)
                {
                    if (block == 0 && i / N == i % N) value -= Real(0.5) * tau;
                    if (block == 2 && terminal_hessian) value += tau * terminal_hessian[i];
                }
                g[e] = value;
            });
        team.sync();
    }

    template <class Real, int N, int W>
    struct ResolventWork
    {
        TeamMatrix<Real, 2 * N, 2 * N, W> resolvent, symmetric_data;

        SRE_HD explicit ResolventWork(TeamArena<W> &arena) : resolvent(arena), symmetric_data(arena) {}
    };

    // In (25), the return path G_k = [Upsilon_k, -Pi_k; -Xi_k, -Upsilon_k^T] shares the Hamiltonian block layout of H
    // with echo, back-feed, and forward-feed in place of A, N, and Q.
    template <int N, class Real, int W>
    struct DenseReturnPath
    {
        HamiltonianView<N, const Real, W> path;

        SRE_HD HamiltonianView<N, const Real, W> blocks() const { return path; }
        template <class In, class Out>
        SRE_HD void applySwapped(const Team<W> &team, In x, Out out) const
        {
            teamSwappedProductInPass(team, path, x.template rows<N>(0), x.template rows<N>(N), out.template rows<N>(N),
                                     out.template rows<N>(0), Real(0));
            team.sync();
        }
    };

    // Symmetrizing D = -H J = [-N, -A; -A^T, Q] rewrites the transposed resolvent pivot as (I + H G)^T = I + J G D.
    template <int N, class Real, int W, class Path>
    SRE_HD void teamTransposedPivot(const Team<W> &team, HamiltonianView<N, const Real, W> H, const Path &path,
                                    ResolventWork<Real, N, W> &work)
    {
        const TeamTile<Real, 2 * N, 2 * N, W> data = work.symmetric_data.tile(), pivot = work.resolvent.tile();
        teamCopyScaledInPass(team, data.quadrant(0, 0), Real(-1), H.authority());
        teamCopyScaledInPass(team, data.quadrant(0, 1), Real(-1), H.drift());
        teamCopyScaledInPass(team, data.quadrant(1, 0), Real(-1), transpose(H.drift()));
        teamCopyInPass(team, data.quadrant(1, 1), H.curvature());
        team.sync();
        path.applySwapped(team, data, pivot);
        teamShiftDiagonalInPass(team, pivot, Real(1));
        team.sync();
    }

    // Given the leading slot rows of R as columns of R^T, these three products recover slot zero of H_breve = R H
    // directly.
    template <class Columns, class Real, int P, int N, int W>
    SRE_HD void teamResolvedSlot(const Team<W> &team, Columns states, Columns costates,
                                 HamiltonianView<P, const Real, W> H, HamiltonianView<N, Real, W> effective)
    {
        const auto r11 = transpose(states.template rows<P>(0)), r12 = transpose(states.template rows<P>(P)),
                   r21 = transpose(costates.template rows<P>(0)), r22 = transpose(costates.template rows<P>(P));
        const auto drift = H.drift().template block<P, N>(0, 0), authority = H.authority().template block<P, N>(0, 0),
                   curvature = H.curvature().template block<P, N>(0, 0);
        teamAssignInPass(team, effective.drift(), r11 * drift - r12 * curvature);
        teamAssignInPass(team, symmetric(effective.authority()),
                         r11 * authority + r12 * transpose(H.drift().template rows<N>(0)));
        teamAssignInPass(team, symmetric(effective.curvature()), r22 * curvature - r21 * drift);
        team.sync();
        teamSymmetrizePair(team, effective.authority(), effective.curvature());
    }

    // When Q_hat_k can become singular or indefinite, (26) evaluates H_breve_k = (I + H G_k)^{-1} H directly through
    // one 2N x 2N partial-pivoted inversion, which leaves the transposed resolvent in work.
    template <int N, class Real, int W, class Path>
    SRE_HD void teamResolventStep(const Team<W> &team, HamiltonianView<N, const Real, W> H, const Path &path,
                                  ResolventWork<Real, N, W> &work, HamiltonianView<N, Real, W> effective)
    {
        teamTransposedPivot(team, H, path, work);
        const auto resolvent = work.resolvent.tile();
        teamInverse(team, resolvent);
        teamResolvedSlot(team, resolvent.template block<2 * N, N>(0, 0), resolvent.template block<2 * N, N>(0, N), H,
                         effective);
    }
} // namespace sre
