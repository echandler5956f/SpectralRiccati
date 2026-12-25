#pragma once

#include "sre/team/team_linalg.cuh"
#include "sre/team/tile.cuh"

#include <utility>

namespace sre
{
    // GPU teams invoke f on one scalar entry per lane while Team<kVectorThread> invokes f on whole SIMD registers, so
    // generic auto-reference lambdas execute unchanged on both devices.
    template <class F, class Real, int R, int C, int Stride, bool Transposed, bool Padded, class... Tiles, int W>
    SRE_HD_PART void teamForEntriesInPass(const Team<W> &team, F &&f,
                                          Tile<Real, R, C, Stride, Transposed, Padded> first, Tiles... others)
    {
        team.template forEach<R * C>([&](int e) { f(first[e], others[e]...); });
    }
    template <class F, class... Tiles, int W>
    SRE_HD_PART void teamForEntries(const Team<W> &team, F &&f, Tiles... tiles)
    {
        teamForEntriesInPass(team, f, tiles...);
        team.sync();
    }

    template <class Out, int W>
    SRE_HD_PART void teamZeroInPass(const Team<W> &team, Out out)
    {
        teamForEntriesInPass(team, [](auto &x) { x = std::remove_reference_t<decltype(x)>{}; }, out);
    }
    template <class Out, class In, int W>
    SRE_HD_PART void teamCopyInPass(const Team<W> &team, Out out, In in)
    {
        teamForEntriesInPass(team, [](auto &y, const auto &x) { y = x; }, out, in);
    }
    template <class Real, class Out, class In, int W>
    SRE_HD_PART void teamCopyScaledInPass(const Team<W> &team, Out out, Real scale, In in)
    {
        teamForEntriesInPass(team, [scale](auto &y, const auto &x) { y = scale * x; }, out, in);
    }
    template <class Real, class Out, class In, int W>
    SRE_HD_PART void teamAddScaledInPass(const Team<W> &team, Out out, Real scale, In in)
    {
        teamForEntriesInPass(team, [scale](auto &y, const auto &x) { y += scale * x; }, out, in);
    }

    template <class Real, int R, int C, int Stride, bool Padded, class In, int W>
    SRE_HD_PART void teamCopy(const Team<W> &team, Tile<Real, R, C, Stride, false, Padded> out, In in)
    {
        teamCopyInPass(team, out, in);
        team.sync();
    }

    template <class Real, int N, int Stride, bool Padded, int W>
    SRE_HD_PART void teamShiftDiagonalInPass(const Team<W> &team, Tile<Real, N, N, Stride, false, Padded> out,
                                             std::type_identity_t<Real> shift)
    {
        team.template forEach<N>([&](int i) { out(i, i) += shift; });
    }

    template <class Real, int N, int Stride, bool Padded, int W>
    SRE_HD_PART void teamIdentity(const Team<W> &team, Tile<Real, N, N, Stride, false, Padded> out)
    {
        team.template forEach<N * N>([&](int e) { out[e] = e / N == e % N ? Real(1) : Real(0); });
        team.sync();
    }
    template <class Real, int N, int Stride, bool Padded, int W>
    SRE_HD_PART void teamInverse(const Team<W> &team, Tile<Real, N, N, Stride, false, Padded> a)
    {
        static_assert(Stride == N, "lanes invert contiguous matrices");
        teamInverse<N>(team, a.entries);
    }
    template <class Real, int N, int Stride, bool Padded, int W>
    SRE_HD_PART void teamSymmetrize(const Team<W> &team, Tile<Real, N, N, Stride, false, Padded> a)
    {
        static_assert(Stride == N, "lanes symmetrize contiguous matrices");
        teamSymmetrize<N>(team, a.entries);
    }
    template <class Real, int N, int Stride, bool Padded, int W>
    SRE_HD_PART void teamSymmetrizePair(const Team<W> &team, Tile<Real, N, N, Stride, false, Padded> a,
                                        Tile<Real, N, N, Stride, false, Padded> b)
    {
        static_assert(Stride == N, "lanes symmetrize contiguous matrices");
        teamSymmetrizePair<N>(team, a.entries, b.entries);
    }
} // namespace sre
