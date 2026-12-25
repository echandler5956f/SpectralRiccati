#pragma once

#include "sre/banded/depth_bound.hpp"
#include "sre/banded/majorant_lu.cuh"

namespace sre
{
    template <int Rho, int Depth>
    struct MajorantWork
    {
        using Tables = DepthBoundTables<Rho, Depth>;
        static constexpr int Head = Tables::Head, Width = Tables::Width, Block = Tables::Block;
        static constexpr int CandidateBlocks = Tables::Kinds * Block * Block;
        float *work;

        SRE_DEVICE BandedLu<Rho> lu() const { return {work, work + Head * Width, work + Head * Width + Head}; }
        SRE_DEVICE float *output_weights() const { return work + Head * Width + 2 * Head; }
        SRE_DEVICE float *input_weights() const { return output_weights() + Rho; }
        SRE_DEVICE float *band() const { return input_weights() + Rho; }
        SRE_DEVICE float *blocks(int candidate) const { return band() + Head * Width + candidate * CandidateBlocks; }
    };

    // Each candidate depth differs from the shared infinite-head matrix H only on a small trailing corner.
    // Single-lane register elimination factors that corner and back-substitutes through H's shared upper band to bound
    // the truncation error.
    template <int Rho, int Depth>
    SRE_DEVICE float candidateBound(DepthBoundTables<Rho, Depth> tables, MajorantWork<Rho, Depth> majorants,
                                    int candidate, float row_beta, int pivots)
    {
        using Work = MajorantWork<Rho, Depth>;
        constexpr int Block = Work::Block, Width = Work::Width, BackSteps = kMajorantTail - 2, KeptModes = 2 * Rho - 1;
        static_assert(KeptModes <= BackSteps, "the head's back substitution reaches every z eps reads");
        const MajorantShape shape(DepthCandidates<Rho, Depth>::depth(candidate), Rho);
        const int edge = shape.edge - 1, last = shape.last_mode - 1, corner = shape.corner - 1;
        const float theta = __fmul_ru(2.0f * tables.weight(shape.head + 1 - Rho), row_beta);
        if (!(theta < 1.0f) || pivots < corner) return INFINITY;
        const float fold = __fdiv_ru(__fmul_ru(theta, theta), __fadd_rd(1.0f, -theta));
        const BandedLu<Rho> lu = majorants.lu();
        const float *output_weights = majorants.output_weights(), *input_weights = majorants.input_weights(),
                    *band = majorants.band(), *blocks = majorants.blocks(candidate);
        auto majorant = [&](int i, int j) { return band[i * Width + j - i + Rho]; };
        auto block = [&](Majorant kind, int i, int j)
        { return blocks[(int(kind) * Block + i - edge) * Block + j - edge]; };
        auto lowModes = [](const float *x) { return [x](int i) { return i < Rho ? x[i] : 0.0f; }; };

        float tail[Rho + 1][Rho + 1], y[Rho], z1[Rho], z[Rho + 1];
        if (!factorTail<Block>(lu, edge, [&](int i, int j) { return block(Majorant::Shared, i, j); }, tail))
            return INFINITY;
        solveTailTransposed<Block>(lu, edge, tail, lowModes(output_weights), y + 1);
        y[0] = lu.transposed_forward[edge - 1];
#pragma unroll
        for (int p = 0; p < Block; ++p) y[0] = __fmaf_ru(lu.multiplier(edge + p, edge - 1), y[1 + p], y[0]);
        if (!factorTail<Block>(lu, edge, [&](int i, int j) { return block(Majorant::Truncated, i, j); }, tail))
            return INFINITY;
        solveTail<Block>(lu, edge, tail, lowModes(input_weights), z1);
        if (!factorTail<Rho + 1>(lu, corner, [&](int i, int j) { return __fadd_ru(majorant(i, j), fold); }, tail))
            return INFINITY;
        solveTail<Rho + 1>(lu, corner, tail, [](int) { return 0.0f; }, z);
        float window[Rho], kept[KeptModes];
#pragma unroll
        for (int d = 0; d < Rho; ++d) window[d] = z[d];
#pragma unroll
        for (int s = 0; s < BackSteps; ++s)
        {
            const int i = corner - 1 - s;
            float sum = lu.forward[i];
#pragma unroll
            for (int d = Rho; d >= 1; --d) sum = __fmaf_ru(lu.at(i, i + d), window[d - 1], sum);
            const float zi = __fmul_ru(sum, lu.at(i, i));
#pragma unroll
            for (int d = Rho - 1; d > 0; --d) window[d] = window[d - 1];
            window[0] = zi;
            if (s >= BackSteps - KeptModes) kept[s - (BackSteps - KeptModes)] = zi;
        }
        auto zAt = [&](int p) { return kept[KeptModes - 1 - p]; };

        float eps = 0.0f;
#pragma unroll
        for (int row = 0; row < Rho; ++row)
        {
            const int m = edge - 1 + row;
            float sum = 0.0f;
#pragma unroll
            for (int p = 0; row >= 1 && p < Block; ++p)
            {
                sum = __fmaf_ru(block(Majorant::NotShared, m, edge + p), z1[p], sum);
                sum = __fmaf_ru(block(Majorant::InfiniteRest, m, edge + p), zAt(p), sum);
            }
#pragma unroll
            for (int d = 1; d <= row + 1; ++d) sum = __fmaf_ru(majorant(m, last + d), zAt(last + d - edge), sum);
            eps = __fmaf_ru(y[row], sum, eps);
        }
        return eps;
    }

    template <int Rho, int Depth, int W>
    SRE_DEVICE int teamFactorMajorant(const Team<W> &team, DepthBoundTables<Rho, Depth> tables,
                                      const float (&norm_bounds)[Rho], float *work)
    {
        using Tables = DepthBoundTables<Rho, Depth>;
        using Work = MajorantWork<Rho, Depth>;
        constexpr int Half = Tables::Half, Width = Tables::Width, Head = Tables::Head;
        const Work majorants{work};
        const BandedLu<Rho> lu = majorants.lu();
        float *output_weights = majorants.output_weights(), *input_weights = majorants.input_weights(),
              *band = majorants.band();
        auto weighted = [&](const float *m)
        {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < Rho; ++k) sum = __fmaf_ru(norm_bounds[k], m[k], sum);
            return sum;
        };
        auto weightedPlanes = [&](int e, auto plane)
        {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < Rho; ++k) sum = __fmaf_ru(norm_bounds[k], plane(k, e), sum);
            return sum;
        };
        team.forRange(0, Tables::BandEntries,
                      [&](int e)
                      {
                          const float majorant = weightedPlanes(e, [&](int k, int x) { return tables.band(k, x); });
                          band[e] = majorant;
                          lu.factors[e] = e % Width == Half ? __fadd_ru(majorant, -1.0f) : majorant;
                      });
        team.forRange(
            0, Tables::BlockEntries, [&](int e)
            { majorants.blocks(0)[e] = weightedPlanes(e, [&](int k, int x) { return tables.block(k, x); }); });
        team.forRange(0, Head,
                      [&](int i)
                      {
                          const int m = i + 1;
                          float output_weight = 0.0f, input_weight = 0.0f;
                          if (m <= Rho)
                          {
                              output_weight = m == 1 ? tables.weight(1) : 0.0f;
                              if (m >= 2)
                                  output_weight = __fmaf_ru(norm_bounds[m - 1], tables.weight(m), output_weight);
                              if (m + 1 < Rho)
                                  output_weight = __fmaf_ru(norm_bounds[m + 1], tables.weight(m + 1), output_weight);
                              input_weight = __fmaf_ru(tables.weight(1), weighted(tables.low(m)),
                                                       m < Rho ? __fadd_ru(norm_bounds[m], 1.0f) : 0.0f);
                              output_weights[i] = output_weight;
                              input_weights[i] = input_weight;
                          }
                          lu.forward[i] = input_weight;
                          lu.transposed_forward[i] = output_weight;
                      });
        team.sync();
        return teamFactorBanded(team, lu, Head - Rho - 1);
    }

    template <int Rho, int Depth>
    SRE_DEVICE float majorantRowBound(DepthBoundTables<Rho, Depth> tables, const float (&norm_bounds)[Rho])
    {
        float row_beta = 0.0f;
        for (int k = 0; k < Rho; ++k) row_beta = __fmaf_ru(norm_bounds[k], tables.growth(k), row_beta);
        return row_beta;
    }

    // Lanes stride across candidate depths in parallel, each stopping at its first certified bound within eps before a
    // min-reduction selects the shallowest depth.
    template <int Rho, int Depth, int W>
    SRE_DEVICE int teamCertifiedCandidate(const Team<W> &team, DepthBoundTables<Rho, Depth> tables,
                                          const float (&norm_bounds)[Rho], float eps, float *work)
    {
        constexpr int Bounded = DepthCandidates<Rho, Depth>::Bounded;
        const int pivots = teamFactorMajorant(team, tables, norm_bounds, work);
        const float row_beta = majorantRowBound(tables, norm_bounds);
        const MajorantWork<Rho, Depth> majorants{work};
        int c = team.lane;
        while (c < Bounded && !(candidateBound(tables, majorants, c, row_beta, pivots) <= eps)) c += Team<W>::Width;
        return team.reduce(c < Bounded ? c : Bounded, [](int a, int b) { return a < b ? a : b; });
    }
} // namespace sre
