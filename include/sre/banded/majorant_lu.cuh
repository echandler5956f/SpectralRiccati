#pragma once

#include "sre/runtime/directed_rounding.hpp"
#include "sre/team/team.cuh"

namespace sre
{
    // Pivotless elimination on a Z-matrix keeps off-diagonal magnitudes nonnegative while monotonically decreasing the
    // diagonal pivots. Storing negated unfactored diagonals lets upward-rounded fused multiply-adds round pivot lower
    // bounds downward, so strictly positive pivots certify an M-matrix.
    template <int Half>
    struct BandedLu
    {
        static constexpr int Width = 2 * Half + 1;
        float *factors, *forward, *transposed_forward;
        SRE_DEVICE float &at(int i, int j) const { return factors[i * Width + j - i + Half]; }
        SRE_DEVICE float multiplier(int i, int k) const { return __fmul_ru(at(i, k), at(k, k)); }
    };

    template <int Half, int W>
    SRE_DEVICE int teamFactorBanded(const Team<W> &team, BandedLu<Half> lu, int steps)
    {
        constexpr int Side = Half + 1, Entries = Side * Side - 1, Lanes = Team<W>::Width,
                      Slots = (Entries + Lanes - 1) / Lanes;
        constexpr int Width = BandedLu<Half>::Width;
        float *target[Slots];
        int stride[Slots], left[Slots], right[Slots];
#pragma unroll
        for (int s = 0; s < Slots; ++s)
        {
            const int e = team.lane + s * Lanes, row = e / Side, column = e % Side;
            target[s] = row < Half ? (column < Half ? &lu.at(1 + row, 1 + column) : &lu.forward[1 + row])
                                   : &lu.transposed_forward[1 + column];
            stride[s] = row < Half && column < Half ? Width : 1;
            left[s] = row < Half ? int(&lu.at(1 + row, 0) - lu.factors) : -1;
            right[s] = column < Half ? int(&lu.at(0, 1 + column) - lu.factors) : -1;
        }
        for (int k = 0; k < steps; ++k)
        {
            const float *base = lu.factors + k * Width;
            const float pivot = -base[Half];
            if (!(pivot > 0.0f)) return k;
            const float inverse = __frcp_ru(pivot), forward_k = lu.forward[k],
                        transposed_forward_k = lu.transposed_forward[k];
            float left_value[Slots], right_value[Slots], value[Slots];
#pragma unroll
            for (int s = 0; s < Slots; ++s)
                if (team.lane + s * Lanes < Entries)
                {
                    left_value[s] = left[s] >= 0 ? base[left[s]] : transposed_forward_k;
                    right_value[s] = right[s] >= 0 ? base[right[s]] : forward_k;
                    value[s] = target[s][k * stride[s]];
                }
#pragma unroll
            for (int s = 0; s < Slots; ++s)
                if (team.lane + s * Lanes < Entries)
                    target[s][k * stride[s]] = __fmaf_ru(__fmul_ru(left_value[s], inverse), right_value[s], value[s]);
            team.sync();
            if (team.lane == 0)
            {
                lu.at(k, k) = inverse;
                lu.transposed_forward[k] = __fmul_ru(transposed_forward_k, inverse);
            }
            team.sync();
        }
        return steps;
    }

    template <int Size, int Half, class Entry>
    SRE_DEVICE bool factorTail(BandedLu<Half> lu, int start, Entry entry, float (&tail)[Half + 1][Half + 1])
    {
#pragma unroll
        for (int i = 0; i < Size; ++i)
#pragma unroll
            for (int j = 0; j < Size; ++j)
            {
                const float majorant = entry(start + i, start + j);
                float sum = i == j ? __fadd_rd(1.0f, -majorant) : majorant;
#pragma unroll
                for (int d = 1; d + (i > j ? i : j) <= Half; ++d)
                    if (start - d >= 0)
                        sum = i == j ? __fmaf_rd(-lu.multiplier(start + i, start - d), lu.at(start - d, start + j), sum)
                                     : __fmaf_ru(lu.multiplier(start + i, start - d), lu.at(start - d, start + j), sum);
                tail[i][j] = sum;
            }
#pragma unroll
        for (int p = 0; p < Size; ++p)
        {
            if (!(tail[p][p] > 0.0f)) return false;
            const float inverse = __frcp_ru(tail[p][p]);
#pragma unroll
            for (int i = p + 1; i < Size; ++i) tail[i][p] = __fmul_ru(tail[i][p], inverse);
#pragma unroll
            for (int i = p + 1; i < Size; ++i)
#pragma unroll
                for (int j = p + 1; j < Size; ++j)
                    tail[i][j] = i == j ? __fmaf_rd(-tail[i][p], tail[p][j], tail[i][j])
                                        : __fmaf_ru(tail[i][p], tail[p][j], tail[i][j]);
            tail[p][p] = inverse;
        }
        return true;
    }

    template <int Size, int Half, class Rhs>
    SRE_DEVICE void solveTail(BandedLu<Half> lu, int start, const float (&tail)[Half + 1][Half + 1], Rhs rhs, float *x)
    {
#pragma unroll
        for (int i = 0; i < Size; ++i)
        {
            float sum = rhs(start + i);
#pragma unroll
            for (int d = 1; d + i <= Half; ++d)
                if (start - d >= 0) sum = __fmaf_ru(lu.multiplier(start + i, start - d), lu.forward[start - d], sum);
#pragma unroll
            for (int p = 0; p < i; ++p) sum = __fmaf_ru(tail[i][p], x[p], sum);
            x[i] = sum;
        }
#pragma unroll
        for (int i = Size - 1; i >= 0; --i)
        {
#pragma unroll
            for (int p = i + 1; p < Size; ++p) x[i] = __fmaf_ru(tail[i][p], x[p], x[i]);
            x[i] = __fmul_ru(x[i], tail[i][i]);
        }
    }

    template <int Size, int Half, class Rhs>
    SRE_DEVICE void solveTailTransposed(BandedLu<Half> lu, int start, const float (&tail)[Half + 1][Half + 1], Rhs rhs,
                                        float *x)
    {
#pragma unroll
        for (int i = 0; i < Size; ++i)
        {
            float sum = rhs(start + i);
#pragma unroll
            for (int d = 1; d + i <= Half; ++d)
                if (start - d >= 0) sum = __fmaf_ru(lu.at(start - d, start + i), lu.transposed_forward[start - d], sum);
#pragma unroll
            for (int p = 0; p < i; ++p) sum = __fmaf_ru(tail[p][i], x[p], sum);
            x[i] = __fmul_ru(sum, tail[i][i]);
        }
#pragma unroll
        for (int i = Size - 1; i >= 0; --i)
#pragma unroll
            for (int p = i + 1; p < Size; ++p) x[i] = __fmaf_ru(tail[p][i], x[p], x[i]);
    }
} // namespace sre
