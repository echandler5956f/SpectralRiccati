#pragma once

#include "sre/banded/superblock_geometry.hpp"
#include "sre/runtime/host_device.hpp"

namespace sre
{
    // Algorithm 2 selects each view's truncation depth using an upward-rounded FP32 backward-error bound on the
    // condensed mean mode. One pass of data and integration is bounded entrywise by N(J) = sum_k h_k |P_k(J)| kappa,
    // where h_k bounds local mode k, P_k(J) evaluates (41)-(42), and kappa carries the weights ζ_m of (8). The
    // truncated and infinite Jacobi matrices yield N^S and N^inf, while N^sh retains the entries on which both agree.
    // Truncation at depth S perturbs the mean mode by at most
    // eps(S) = y^T (N^S - N^sh) z_1 + y^T ((N^inf - N^sh) z + N^inf t). Here y, z_1, and (z, t) solve the systems
    // of I - N^sh, I - N^S, and I - N^inf for the low-mode weights, with t collecting modes past S. Each I - N is a
    // Z-matrix whose positive pivotless LU pivots certify a nonsingular M-matrix with nonnegative inverse. Candidate
    // truncations differ from H = I - N^inf only on a small trailing corner, so one shared banded LU factorization
    // serves every candidate depth.

    // Modes past an explicit head of S + kMajorantTail - 1 enter through a geometric row-sum factor theta < 1.
    inline constexpr int kMajorantTail = 40;

    struct CandidateDepths
    {
        int rho, full_depth;

        SRE_HD constexpr int modes() const { return superblockModes(rho); }
        SRE_HD constexpr int count() const { return (full_depth - 1 + modes() - 1) / modes(); }
        SRE_HD constexpr int first() const { return (rho + modes() - 1) / modes(); }
        SRE_HD constexpr int size() const { return count() > first() ? count() - first() + 1 : 1; }
        SRE_HD constexpr int bounded() const { return size() - 1; }

        SRE_HD constexpr int top(int c) const { return c + 1 == size() ? count() : first() + c; }
        SRE_HD constexpr int depth(int c) const { return c + 1 == size() ? full_depth : (first() + c) * modes() + 1; }
    };

    template <int Rho, int Depth>
    struct FixedCandidateDepths
    {
        static constexpr int Size = CandidateDepths{Rho, Depth}.size(), Bounded = Size - 1;

        SRE_HD static constexpr int top(int c) { return CandidateDepths{Rho, Depth}.top(c); }
        SRE_HD static constexpr int depth(int c) { return CandidateDepths{Rho, Depth}.depth(c); }
    };

    struct MajorantShape
    {
        int depth, last_mode, edge, head, corner;
        SRE_HD constexpr MajorantShape(int truncation, int rho)
            : depth(truncation), last_mode(truncation - 1), edge(truncation - rho + 1),
              head(truncation + kMajorantTail - 1), corner(truncation + kMajorantTail - 1 - rho)
        {
        }
    };

    // Trailing-corner blocks tabulate N^S, N^sh, N^S - N^sh, and N^inf - N^sh for each candidate depth.
    enum class Majorant
    {
        Truncated,
        Shared,
        NotShared,
        InfiniteRest,
    };

    struct DepthBoundLayout
    {
        static constexpr int Kinds = 4;
        CandidateDepths candidates;

        SRE_HD constexpr int half() const { return candidates.rho; }
        SRE_HD constexpr int width() const { return 2 * half() + 1; }
        SRE_HD constexpr int block() const { return candidates.rho - 1; }
        SRE_HD constexpr int head() const
        {
            return MajorantShape(candidates.depth(candidates.bounded() - 1), candidates.rho).head;
        }
        SRE_HD constexpr int bandEntries() const { return head() * width(); }
        SRE_HD constexpr int blockEntries() const { return candidates.bounded() * Kinds * block() * block(); }
        SRE_HD constexpr int plane() const { return bandEntries() + blockEntries(); }
        SRE_HD constexpr int zetaEntries() const { return head() + 1; }
        SRE_HD constexpr int size() const
        {
            return candidates.rho * plane() + candidates.rho * candidates.rho + zetaEntries() + candidates.rho;
        }

        SRE_HD constexpr int bandAt(int k, int m, int l) const
        {
            return k * plane() + (m - 1) * width() + l - m + half();
        }
        SRE_HD constexpr int blockAt(int k, int c, Majorant kind, int m, int l) const
        {
            const int edge = MajorantShape(candidates.depth(c), candidates.rho).edge;
            return k * plane() + bandEntries() + ((c * Kinds + int(kind)) * block() + m - edge) * block() + l - edge;
        }
        SRE_HD constexpr int lowAt(int l) const { return candidates.rho * plane() + (l - 1) * candidates.rho; }
        SRE_HD constexpr int zetaAt(int m) const { return lowAt(candidates.rho + 1) + m - 1; }
        SRE_HD constexpr int growthAt(int k) const { return zetaAt(zetaEntries() + 1) + k; }
    };

    template <int Rho, int Depth>
    struct DepthBoundTables
    {
        using Candidates = FixedCandidateDepths<Rho, Depth>;
        static constexpr DepthBoundLayout Layout{{Rho, Depth}};
        static constexpr int Half = Layout.half(), Width = Layout.width(), Kinds = DepthBoundLayout::Kinds;
        static constexpr int Block = Layout.block(), Head = Layout.head(), BandEntries = Layout.bandEntries();
        static constexpr int BlockEntries = Layout.blockEntries(), Plane = Layout.plane(), Size = Layout.size();
        static constexpr int WorkSize = 2 * BandEntries + 2 * Head + 2 * Rho + BlockEntries;
        const float *entries;

        SRE_HD float band(int k, int e) const { return entries[k * Plane + e]; }
        SRE_HD float block(int k, int e) const { return entries[k * Plane + BandEntries + e]; }
        SRE_HD const float *low(int l) const { return entries + layout().lowAt(l); }
        SRE_HD float zeta(int m) const { return entries[layout().zetaAt(m)]; }
        SRE_HD float growth(int k) const { return entries[layout().growthAt(k)]; }

        SRE_HD static constexpr DepthBoundLayout layout() { return {{Rho, Depth}}; }
    };
} // namespace sre
