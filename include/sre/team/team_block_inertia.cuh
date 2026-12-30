#pragma once

#include "sre/linalg/double_float.hpp"
#include "sre/linalg/reciprocal.hpp"
#include "sre/team/column_strips.cuh"
#include "sre/team/pivot_search.cuh"
#include "sre/team/row_mask.hpp"

namespace sre
{
    inline constexpr double kBunchKaufmanThreshold = 0.6403882032022076;

#ifdef __CUDA_ARCH__
    // Selecting unconditionally after reading every entry keeps the array in registers, whereas guarding the read
    // introduces runtime indexing that spills the array to local memory.
    template <class T>
    __device__ T selected(bool chosen, const T value, const T otherwise)
    {
        return chosen ? value : otherwise;
    }

    // At each elimination step, the warp owning the pivot column publishes it in shared memory so all warps can update
    // their register strips.
    template <int N, class Real>
    struct PublishedColumn
    {
        Real entries[N], largest, diagonal;
        int largest_row;

        template <int W, int Slots, int Width>
        __device__ void publish(const ColumnStrips<N, W> &strips, const Real (&v)[Slots][Width], int k,
                                const bool (&live)[Slots], int excluded)
        {
            const Team<kWarpLanes> team{strips.lane};
            Real top = Real(0);
            int top_row = -1;
#pragma unroll
            for (int i = 0; i < Slots; ++i)
            {
                const int r = strips.row(i);
                Real x = Real(0);
#pragma unroll
                for (int c = 0; c < Width; ++c) x = selected(c == k % Width, v[i][c], x);
                if (!live[i]) x = Real(0);
                if (r < N) entries[r] = x;
                if (live[i] && r != excluded && (top_row < 0 || magnitude(x) > magnitude(top))) top = x, top_row = r;
            }
            if (strips.lane == 0) largest_row = -1;
            __syncwarp();
            if (strips.lane == teamLargest(team, top, top_row >= 0)) largest = top, largest_row = top_row;
            __syncwarp();
            if (strips.lane == 0) diagonal = entries[k];
        }
    };

    template <int N, int W, class Real, int Slots, int Width>
    __device__ void subtractOuterProduct(const ColumnStrips<N, W> &strips, Real a,
                                         const PublishedColumn<N, Real> &first, Real b,
                                         const PublishedColumn<N, Real> &second, const PublishedColumn<N, Real> &column,
                                         Real (&v)[Slots][Width])
    {
        Real f[Slots];
#pragma unroll
        for (int i = 0; i < Slots; ++i)
        {
            const int e = strips.row(i) < N ? strips.row(i) : 0;
            f[i] = -(a * first.entries[e] + (b == Real(0) ? Real(0) : b * second.entries[e]));
        }
#pragma unroll
        for (int c = 0; c < Width; ++c)
        {
            const Real x = column.entries[strips.column(c) < N ? strips.column(c) : 0];
#pragma unroll
            for (int i = 0; i < Slots; ++i) v[i][c] = multiplyAdd(f[i], x, v[i][c]);
        }
    }

    // Bunch-Kaufman 1x1 and 2x2 pivoting counts negative eigenvalues on symmetric column strips, where each published
    // pivot column also supplies the corresponding pivot row.
    template <int N, int Stride, class Real, int W>
    __device__ __noinline__ int blockNegativeEigenvalues(Team<W> team, const Real *a)
    {
        using Strips = ColumnStrips<N, W>;
        using Column = PublishedColumn<N, Real>;
        constexpr int Slots = Strips::Slots, Width = Strips::Width;
        static_assert(2 * sizeof(Column) <= blockTeamScratch(W), "the published columns fit the scratch");
        const Real threshold = Real(kBunchKaufmanThreshold);
        const Strips strips(team);
        Column *published = reinterpret_cast<Column *>(team.scratch);
        Real v[Slots][Width];
        strips.template load<Stride>(a, reinterpret_cast<Real *>(team.scratch), v);
        bool live[Slots];
#pragma unroll
        for (int i = 0; i < Slots; ++i) live[i] = strips.row(i) < N;
        RowMask<N> left;
        int negative = 0, columns_left = strips.column(Width) <= N ? Width : N - strips.column(0);
        for (int k = 0; k < N; k += !left.contains(k))
        {
            if (!left.contains(k)) continue;
            __syncthreads();
            if (strips.owns(k)) published[0].publish(strips, v, k, live, k);
            __syncthreads();
            const Real akk = published[0].diagonal;
            const int r = published[0].largest_row;
            const Real lambda = r < 0 ? Real(0) : magnitude(published[0].largest);
            int p = k, q = -1;
            Real arr = Real(0);
            if (magnitude(akk) < threshold * lambda)
            {
                if (strips.owns(r)) published[1].publish(strips, v, r, live, r);
                __syncthreads();
                arr = published[1].diagonal;
                const Real sigma = magnitude(published[1].largest);
                if (magnitude(akk) * sigma < threshold * lambda * lambda)
                    (magnitude(arr) >= threshold * sigma ? p : q) = r;
            }
            const Column &first = published[p == k ? 0 : 1], &second = published[1];
            const Real d = first.diagonal, b = q < 0 ? Real(0) : first.entries[q];
            const Real determinant = q < 0 ? d : d * arr - b * b;
            const Real inverse = determinant == Real(0) ? Real(0) : reciprocal(determinant);
            const Real pp = q < 0 ? inverse : arr * inverse, pq = -b * inverse, qq = q < 0 ? Real(0) : d * inverse;
            negative += q >= 0 || d < Real(0);
            left.remove(p);
            columns_left -= strips.owns(p);
            if (q >= 0) left.remove(q), columns_left -= strips.owns(q);
            if (columns_left <= 0) continue;
#pragma unroll
            for (int i = 0; i < Slots; ++i) live[i] = live[i] && strips.row(i) != p && strips.row(i) != q;
            subtractOuterProduct(strips, pp, first, pq, second, first, v);
            if (q >= 0) subtractOuterProduct(strips, pq, first, qq, second, second, v);
        }
        __syncthreads();
        return negative;
    }

    // Counting uneliminated row indices below p records each pivot's swap parity without moving rows in registers.
    template <int N, int Stride, class Real, int W>
    __device__ __noinline__ int blockDeterminantSign(Team<W> team, const Real *a)
    {
        using Strips = ColumnStrips<N, W>;
        constexpr int Slots = Strips::Slots, Width = Strips::Width;
        const Strips strips(team);
        PublishedColumn<N, Real> &pivot = *reinterpret_cast<PublishedColumn<N, Real> *>(team.scratch);
        Real v[Slots][Width];
        strips.template load<Stride>(a, reinterpret_cast<Real *>(team.scratch), v);
        bool live[Slots];
#pragma unroll
        for (int i = 0; i < Slots; ++i) live[i] = strips.row(i) < N;
        RowMask<N> rows;
        int sign = 1;
        for (int k = 0; k < N && sign != 0; ++k)
        {
            __syncthreads();
            if (strips.owns(k)) pivot.publish(strips, v, k, live, -1);
            __syncthreads();
            const int p = pivot.largest_row;
            const Real d = pivot.largest, inverse = d == Real(0) ? Real(0) : reciprocal(d);
            const bool odd = rows.countBelow(p) % 2 == 1;
            sign = d == Real(0) ? 0 : (d < Real(0)) != odd ? -sign : sign;
            rows.remove(p);
            if (strips.column(Width - 1) <= k) continue;
            Real f[Slots];
#pragma unroll
            for (int i = 0; i < Slots; ++i)
            {
                live[i] = live[i] && strips.row(i) != p;
                f[i] = live[i] ? -pivot.entries[strips.row(i)] * inverse : Real(0);
            }
#pragma unroll
            for (int c = 0; c < Width; ++c)
            {
                Real x = Real(0);
#pragma unroll
                for (int i = 0; i < Slots; ++i) x = selected(i == p / kWarpLanes, v[i][c], x);
                const Real y = teamShuffle(Team<kWarpLanes>{strips.lane}, x, p % kWarpLanes);
#pragma unroll
                for (int i = 0; i < Slots; ++i) v[i][c] = multiplyAdd(f[i], y, v[i][c]);
            }
        }
        __syncthreads();
        return sign;
    }
#endif
} // namespace sre
