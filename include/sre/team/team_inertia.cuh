#pragma once

#include "sre/linalg/matrix.hpp"
#include "sre/team/team_linalg.cuh"
#include "sre/team/tile.cuh"

namespace sre
{
    // Bunch-Kaufman LDL^T inertia and Gaussian determinant signs track the Haynsworth KKT inertia of Theorem 2 and
    // the conjugate-point index of Section V. Bitmasks record eliminated rows in place so warp teams keep one row
    // per lane in registers without physical swaps.
    inline constexpr double kBunchKaufmanThreshold = 0.6403882032022076;

#ifdef __CUDA_ARCH__
    template <int Rows, class Real, int W>
    __device__ int warpNegativeEigenvalues(const Team<W> &team, const Real *a)
    {
        static_assert(Rows <= W, "a lane per row");
        const Real alpha = Real(kBunchKaufmanThreshold);
        unsigned long long done = 0;
        int negative = 0;
        auto left = [&](int i) { return !(done >> i & 1ull); };
        const int i = team.lane;
        Real row[Rows], first[Rows], second[Rows];
#pragma unroll
        for (int c = 0; c < Rows; ++c) row[c] = i < Rows ? a[i * Rows + c] : Real(0);
        // Unrolled predication indexes row[] at compile time so the register array never spills to local memory.
        auto entry = [&](int c)
        {
            Real x = Real(0);
#pragma unroll
            for (int l = 0; l < Rows; ++l) x = l == c ? row[l] : x;
            return x;
        };
        for (int k = 0; k < Rows; k += !left(k))
        {
            if (!left(k)) continue;
            const bool mine = i < Rows && left(i);
            const Real column = entry(k), diagonal = entry(i);
            const bool offer = mine && i != k;
            const int r = teamLargest(team, column, offer);
            const bool offered = (~done & ((1ull << Rows) - 1) & ~(1ull << k)) != 0;
            const Real largest = teamShuffle(team, column, r), lambda = offered ? magnitude(largest) : Real(0);
            const Real akk = teamShuffle(team, column, k);
            Real own = Real(0);
#pragma unroll
            for (int c = 0; c < Rows; ++c)
                if (c != i && left(c) && magnitude(row[c]) > own) own = magnitude(row[c]);
            const Real sigma = teamShuffle(team, own, r), arr = teamShuffle(team, diagonal, r);
            int p = k, q = -1;
            if (magnitude(akk) < alpha * lambda && magnitude(akk) * sigma < alpha * lambda * lambda)
            {
                if (magnitude(arr) >= alpha * sigma) p = r;
                else q = r;
            }
            done |= 1ull << p;
            if (q < 0)
            {
                const Real d = teamShuffle(team, diagonal, p);
                negative += d < Real(0);
                if (d == Real(0)) continue;
                const Real f = entry(p) * reciprocal(d);
#pragma unroll
                for (int c = 0; c < Rows; ++c) first[c] = teamShuffle(team, row[c], p);
                if (mine && i != p)
#pragma unroll
                    for (int c = 0; c < Rows; ++c) row[c] = multiplyAdd(-f, first[c], row[c]);
            }
            else
            {
                done |= 1ull << q;
                ++negative;
                const Real b = teamShuffle(team, column, q), inverse = reciprocal(akk * arr - b * b);
                const Real fp = entry(p), fq = entry(q);
                const Real gp = (fp * arr - fq * b) * inverse, gq = (fq * akk - fp * b) * inverse;
#pragma unroll
                for (int c = 0; c < Rows; ++c)
                {
                    first[c] = teamShuffle(team, row[c], p);
                    second[c] = teamShuffle(team, row[c], q);
                }
                if (mine && i != p && i != q)
#pragma unroll
                    for (int c = 0; c < Rows; ++c) row[c] -= gp * first[c] + gq * second[c];
            }
        }
        return negative;
    }
#endif

    template <int Rows>
    class RowMask
    {
    public:
        SRE_HD RowMask()
        {
            for (int w = 0; w < kWords; ++w) words_[w] = below(Rows - w * kBits);
        }
        SRE_HD bool contains(int row) const { return words_[row / kBits] >> row % kBits & 1ull; }
        SRE_HD void remove(int row) { words_[row / kBits] &= ~(1ull << row % kBits); }
        SRE_HD int countBelow(int row) const
        {
            int count = 0;
            // NVCC 13.4 lowers 64-bit standard popcount to host-only __builtin_popcountl, so device code calls
            // __builtin_popcountll directly.
            for (int w = 0; w < kWords; ++w) count += __builtin_popcountll(words_[w] & below(row - w * kBits));
            return count;
        }

    private:
        static constexpr int kBits = 64, kWords = (Rows + kBits - 1) / kBits;
        SRE_HD static unsigned long long below(int row)
        {
            return row <= 0 ? 0ull : row >= kBits ? ~0ull : (1ull << row) - 1;
        }
        unsigned long long words_[kWords];
    };

    template <int Cols, class Real, int W>
    SRE_HD int teamLargestEntry(const Team<W> &team, const Real *row, int excluded)
    {
        int column = -1;
        double largest = 0;
        team.forRange(0, Cols,
                      [&](int c)
                      {
                          if (c == excluded) return;
                          const double size = double(magnitude(row[c]));
                          if (column < 0 || size > largest) largest = size, column = c;
                      });
#ifdef __CUDA_ARCH__
        if constexpr (W > 1) return __shfl_sync(team.mask, column, teamLargest(team, largest, column >= 0), W);
#endif
        return column;
    }

    // Zeroing eliminated pivot columns explicitly ensures roundoff residuals are never selected over true nonzeros in
    // subsequent pivot searches.
    template <int Rows, int Pivots, class Matrix, class Multipliers, int W>
    SRE_HD void teamEliminate(const Team<W> &team, Matrix a, const RowMask<Rows> &left, const int (&pivot_rows)[Pivots],
                              const int (&pivot_columns)[Pivots], Multipliers &&multipliers)
    {
        using Real = typename Matrix::Scalar;
        team.forRange(0, Rows,
                      [&](int i)
                      {
                          if (!left.contains(i)) return;
                          Real factors[Pivots];
                          multipliers(i, factors);
                          for (int j = 0; j < Rows; ++j)
                          {
                              Real update = factors[0] * a(pivot_rows[0], j);
                              for (int p = 1; p < Pivots; ++p) update += factors[p] * a(pivot_rows[p], j);
                              a(i, j) -= update;
                          }
                          for (int p = 0; p < Pivots; ++p) a(i, pivot_columns[p]) = Real(0);
                      });
        team.sync();
    }

    template <class Real, int Rows, int Stride, bool Padded, int W>
    SRE_HD int distributedNegativeEigenvalues(const Team<W> &team, Tile<Real, Rows, Rows, Stride, false, Padded> a)
    {
        const Real alpha = Real(kBunchKaufmanThreshold);
        RowMask<Rows> left;
        int negative = 0;
        for (int k = 0; k < Rows; k += !left.contains(k))
        {
            if (!left.contains(k)) continue;
            const int r = teamLargestEntry<Rows>(team, &a(k, 0), k);
            const Real lambda = r < 0 ? Real(0) : magnitude(a(k, r)), diagonal = magnitude(a(k, k));
            int p = k, q = -1;
            if (diagonal < alpha * lambda)
            {
                const Real sigma = magnitude(a(r, teamLargestEntry<Rows>(team, &a(r, 0), r)));
                if (diagonal * sigma < alpha * lambda * lambda)
                {
                    if (magnitude(a(r, r)) >= alpha * sigma) p = r;
                    else q = r;
                }
            }
            left.remove(p);
            if (q < 0)
            {
                const Real d = a(p, p);
                negative += d < Real(0);
                if (d == Real(0)) continue;
                const Real inverse = reciprocal(d);
                teamEliminate(team, a, left, {p}, {p}, [&](int i, Real(&f)[1]) { f[0] = a(i, p) * inverse; });
                continue;
            }
            left.remove(q);
            ++negative;
            const Real b = a(p, q), inverse = reciprocal(a(p, p) * a(q, q) - b * b);
            const Real dpp = a(q, q) * inverse, dqq = a(p, p) * inverse, dpq = -b * inverse;
            teamEliminate(team, a, left, {p, q}, {p, q},
                          [&](int i, Real(&f)[2])
                          {
                              const Real ip = a(i, p), iq = a(i, q);
                              f[0] = ip * dpp + iq * dpq;
                              f[1] = ip * dpq + iq * dqq;
                          });
        }
        return negative;
    }

    template <class Real, int Rows, int Stride, bool Padded, int W>
    SRE_HD int teamNegativeEigenvalues(const Team<W> &team, Tile<Real, Rows, Rows, Stride, false, Padded> a)
    {
#ifdef __CUDA_ARCH__
        if constexpr (W > 1 && Rows <= W) return warpNegativeEigenvalues<Rows>(team, a.entries);
        else
#endif
            return distributedNegativeEigenvalues(team, a);
    }

#ifdef __CUDA_ARCH__
    template <int N, class Real, int W>
    __device__ int warpDeterminantSign(const Team<W> &team, const Real *a)
    {
        static_assert(N <= W, "a lane per row");
        int sign = 1;
        const int i = team.lane;
        Real row[N], pivot_row[N];
#pragma unroll
        for (int c = 0; c < N; ++c) row[c] = i < N ? a[i * N + c] : Real(0);
        unsigned long long pivoted = 0;
        auto used = [&] { return i >= N || (pivoted >> i & 1ull); };
#pragma unroll
        for (int k = 0; k < N; ++k)
        {
            const int p = teamLargest(team, row[k], !used());
            const Real pivot = teamShuffle(team, row[k], p);
            if (pivot == Real(0)) return 0;
            if ((pivot < Real(0)) != (__popcll(~pivoted & ((1ull << p) - 1)) % 2 == 1)) sign = -sign;
            pivoted |= 1ull << p;
            const Real f = row[k] * reciprocal(pivot);
#pragma unroll
            for (int c = k + 1; c < N; ++c) pivot_row[c] = teamShuffle(team, row[c], p);
            if (!used())
#pragma unroll
                for (int c = k + 1; c < N; ++c) row[c] = multiplyAdd(-f, pivot_row[c], row[c]);
        }
        return sign;
    }
#endif

    // Column pivoting along consecutive rows tracks the same parity as standard row-pivoted Gaussian elimination since
    // det(A^T) = det(A).
    template <class Real, int N, int Stride, bool Padded, int W>
    SRE_HD int distributedDeterminantSign(const Team<W> &team, Tile<Real, N, N, Stride, false, Padded> a)
    {
        int sign = 1;
        RowMask<N> rows, columns;
        for (int k = 0; k < N; ++k)
        {
            const int p = teamLargestEntry<N>(team, &a(k, 0), -1);
            const Real pivot = a(k, p);
            if (pivot == Real(0)) return 0;
            if ((pivot < Real(0)) != (columns.countBelow(p) % 2 == 1)) sign = -sign;
            rows.remove(k);
            columns.remove(p);
            const Real inverse = reciprocal(pivot);
            teamEliminate(team, a, rows, {k}, {p}, [&](int i, Real(&f)[1]) { f[0] = a(i, p) * inverse; });
        }
        return sign;
    }

    template <class Real, int N, int Stride, bool Padded, int W>
    SRE_HD int teamDeterminantSign(const Team<W> &team, Tile<Real, N, N, Stride, false, Padded> a)
    {
#ifdef __CUDA_ARCH__
        if constexpr (W > 1 && N <= W) return warpDeterminantSign<N>(team, a.entries);
        else
#endif
            return distributedDeterminantSign(team, a);
    }
} // namespace sre
