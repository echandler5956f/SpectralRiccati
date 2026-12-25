#pragma once

#include "sre/cpu/rows/lanes.hpp"
#include "sre/cpu/rows/row_product.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace sre::cpu
{
    // RowInverse inverts an N x N row-padded matrix in place via panel-blocked Gauss-Jordan elimination with column
    // pivoting. Factoring panels of kPivots rows converts trailing updates into matrix products, while outer panels of
    // kBlock rows keep working panels resident in L1 cache.
    template <class Real, int N, int Stride>
    class RowInverse
    {
        static constexpr int Size = RegisterLanes<Real>, Registers = (N + Size - 1) / Size;
        static constexpr int kPivots = 8, PivotRegisters = kPivots / Size;
        static constexpr int kBlock = 48, Block = std::min(kBlock, N);
        static_assert(Registers * Size <= Stride, "the rows are padded to whole registers");

    public:
        static void apply(Real *a)
        {
            RowInverse inverse(a);
            inverse.template reduceBlocks<0>();
            for (int k = N - 1; k >= 0; --k)
                if (inverse.pivots_[k] != k)
                    for (int v = 0; v < Registers; ++v)
                        std::swap(inverse.row(k, v), inverse.row(inverse.pivots_[k], v));
        }

    private:
        explicit RowInverse(Real *a) : a_(a) {}

        SRE_LANES Lanes<Real> &row(int r, int v) { return reinterpret_cast<Lanes<Real> &>(a_[r * Stride + v * Size]); }
        SRE_LANES Lanes<Real> &pivotRow(int j, int v)
        {
            return reinterpret_cast<Lanes<Real> &>(pivot_rows_[j][v * Size]);
        }

        template <int First>
        void reduceBlocks()
        {
            if constexpr (First < N)
            {
                constexpr int Count = std::min(Block, N - First);
                reducePivots<First, First + Count, First>();
                if constexpr (Count < N)
                {
                    updateRows<First, Count, 0, First>();
                    updateRows<First, Count, First + Count, N>();
                }
                reduceBlocks<First + Count>();
            }
        }

        template <int Begin, int End, int First>
        void reducePivots()
        {
            if constexpr (First < End)
            {
                constexpr int Count = std::min(kPivots, End - First);
                reduce<Count>(First, Begin, End);
                reducePivots<Begin, End, First + Count>();
            }
        }

        template <int First, int Count, int Begin, int End>
        void updateRows()
        {
            if constexpr (Begin < End)
            {
                constexpr int FactorStride = wholeRegisters<Real, Count>();
                alignas(64) Real factors[(End - Begin) * FactorStride];
                for (int r = Begin; r < End; ++r)
                {
                    Real *entries = a_ + r * Stride;
                    for (int k = First; k < First + Count; ++k) std::swap(entries[k], entries[pivots_[k]]);
                    std::copy_n(entries + First, Count, factors + (r - Begin) * FactorStride);
                    std::fill_n(entries + First, Count, Real(0));
                }
                const RowTerm<Real, false, false, false> term{factors, FactorStride, a_ + First * Stride, Stride,
                                                              Count};
                RowProduct<Real, End - Begin, N, true, Count>::apply(a_ + Begin * Stride, Stride, Real(1), term);
            }
        }

        // Symplectically balanced systems almost always pivot on the diagonal, so a single SIMD threshold test and
        // predicted branch skip the scalar column scan in the common case.
        SRE_LANES int pivotColumn(int j, int k)
        {
            const Lanes<Real> bound = std::abs(pivot_rows_[j][k]) + Lanes<Real>{};
            decltype(bound > bound) larger{};
            for (int v = k / Size; v < Registers; ++v)
            {
                Lanes<Real> x = pivotRow(j, v);
                if (v == k / Size) x *= LaneMasks<Real>::from(k % Size);
                larger |= (x > bound) | (x < -bound);
            }
            const __m256i &any = reinterpret_cast<__m256i &>(larger);
            if (_mm256_testz_si256(any, any)) [[likely]]
                return k;
            int column = k;
            for (int c = k + 1; c < N; ++c)
                if (std::abs(pivot_rows_[j][c]) > std::abs(pivot_rows_[j][column])) column = c;
            return column;
        }

        template <int Count>
        void reduce(int first, int begin, int end)
        {
            // Tail lanes past column N are masked to zero so uninitialized register padding never triggers a false
            // off-diagonal pivot.
            for (int j = 0; j < Count; ++j)
            {
                for (int v = 0; v < Registers; ++v) pivotRow(j, v) = row(first + j, v);
                pivotRow(j, Registers - 1) *= LaneMasks<Real>::before(N - (Registers - 1) * Size);
            }
            for (int j = 0; j < Count; ++j)
            {
                const int k = first + j, column = pivotColumn(j, k);
                pivots_[k] = column;
                if (column != k) exchangeColumns<Count>(first, begin, end, k, column);
                eliminate<Count>(j, k);
            }
            for (int r = begin; r < end; ++r)
                if (r < first || r >= first + Count) update<Count>(r, first);
            for (int j = 0; j < Count; ++j)
                for (int v = 0; v < Registers; ++v) row(first + j, v) = pivotRow(j, v);
        }

        template <int Count>
        [[gnu::cold]] void exchangeColumns(int first, int begin, int end, int k, int column)
        {
            for (int i = 0; i < Count; ++i) std::swap(pivot_rows_[i][k], pivot_rows_[i][column]);
            for (int r = begin; r < end; ++r)
                if (r < first || r >= first + Count) std::swap(a_[r * Stride + k], a_[r * Stride + column]);
        }

        // With -1 in the pivot lane of multipliers, the reciprocal pivot column updates in the same SIMD FMA sweep as
        // the remaining columns.
        template <int Count>
        SRE_LANES void eliminate(int j, int k)
        {
            const Real inverse = Real(1) / pivot_rows_[j][k];
            const int own = k / Size;
            const Lanes<Real> others = LaneMasks<Real>::except(k % Size);
            Lanes<Real> multipliers[Registers];
            for (int v = 0; v < Registers; ++v) multipliers[v] = pivotRow(j, v);
            multipliers[own] = multipliers[own] * others + (others - Real(1));
            for (int i = 0; i < Count; ++i)
            {
                if (i == j) continue;
                const Real x = pivot_rows_[i][k] * inverse;
                pivotRow(i, own) *= others;
                for (int v = 0; v < Registers; ++v) pivotRow(i, v) -= multipliers[v] * x;
            }
            for (int v = 0; v < Registers; ++v) pivotRow(j, v) = multipliers[v] * -inverse;
        }

        template <int Count>
        SRE_LANES void update(int r, int first)
        {
            const int own = first / Size;
            alignas(64) Real factors[kPivots] = {};
            Lanes<Real> sum[Registers];
            for (int v = 0; v < Registers; ++v) sum[v] = row(r, v);
            for (int v = own; v < own + PivotRegisters && v < Registers; ++v)
            {
                reinterpret_cast<Lanes<Real> &>(factors[(v - own) * Size]) = sum[v];
                sum[v] = Lanes<Real>{};
            }
            for (int j = 0; j < Count; ++j)
                for (int v = 0; v < Registers; ++v) sum[v] += pivotRow(j, v) * factors[j];
            for (int v = 0; v < Registers; ++v) row(r, v) = sum[v];
        }

        Real *a_;
        alignas(64) Real pivot_rows_[kPivots][Registers * Size];
        int pivots_[N];
    };
} // namespace sre::cpu
