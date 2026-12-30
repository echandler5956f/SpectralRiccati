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
    SRE_HD_PART void teamShiftDiagonal(const Team<W> &team, Tile<Real, N, N, Stride, false, Padded> out,
                                       std::type_identity_t<Real> shift)
    {
        teamShiftDiagonalInPass(team, out, shift);
        team.sync();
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
        teamInverse<N, Stride>(team, a.entries);
    }
    template <class Real, int N, int StrideOut, bool PaddedOut, int Stride, bool Transposed, bool Padded, int W>
    SRE_HD_PART void teamInverse(const Team<W> &team, Tile<Real, N, N, StrideOut, false, PaddedOut> out,
                                 Tile<Real, N, N, Stride, Transposed, Padded> a)
    {
        if constexpr (Team<W>::Block && !Team<W>::Cluster)
            blockInverse<N, Stride, StrideOut, Transposed>(team, a.entries, out.entries);
        else
        {
            teamCopy(team, out, a);
            teamInverse(team, out);
        }
    }
    template <bool Transposed, class Matrix>
    SRE_HD_PART auto transposeIf(Matrix a)
    {
        if constexpr (Transposed) return transpose(a);
        else return a;
    }

    // Closing a Riccati or Kalman step in (48) inverts I + M P, where scales in M and P can differ by ten orders of
    // magnitude. CPU threads search pivots across each row, whereas GPU teams search down each column. GPU teams
    // therefore invert (I + M P)^T = I + P M so pivot selection follows P rather than M, and resolventIn views the
    // result as (I + M P)^{-1} on both backends.
    template <int W, class Matrix>
    SRE_HD_PART auto resolventIn(Matrix tile)
    {
        return transposeIf<W != kVectorThread>(tile);
    }
    template <class Real, int N, int Stride, bool Padded, class Matrix, int W>
    SRE_HD_PART void teamResolvent(const Team<W> &team, Tile<Real, N, N, Stride, false, Padded> out, Matrix loop)
    {
        teamCopy(team, out, resolventIn<W>(loop));
        teamShiftDiagonal(team, out, Real(1));
        teamInverse(team, out);
    }

    // Block teams retain both triangles of a symmetric product in global memory, deferring symmetrization until packed
    // storage to avoid an extra read-modify-write pass.
    template <class Real, int N, int Stride, bool Padded, int W>
    SRE_HD_PART void teamSymmetrize(const Team<W> &team, Tile<Real, N, N, Stride, false, Padded> a)
    {
        if constexpr (!Team<W>::Block)
        {
            static_assert(Stride == N, "warp teams average contiguous matrices");
            teamSymmetrize<N>(team, a.entries);
        }
    }
    template <class Real, int N, int Stride, bool Padded, int W>
    SRE_HD_PART void teamSymmetrizePair(const Team<W> &team, Tile<Real, N, N, Stride, false, Padded> a,
                                        Tile<Real, N, N, Stride, false, Padded> b)
    {
        if constexpr (!Team<W>::Block)
        {
            static_assert(Stride == N, "warp teams average contiguous matrices");
            teamSymmetrizePair<N>(team, a.entries, b.entries);
        }
    }
} // namespace sre
