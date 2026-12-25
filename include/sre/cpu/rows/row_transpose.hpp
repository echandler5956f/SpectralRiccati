#pragma once

#include "sre/cpu/rows/lanes.hpp"

#include <algorithm>
#include <utility>

namespace sre::cpu
{
    // LaneTranspose transposes a square register tile in log2(Size) butterfly shuffle stages.
    template <class Real>
    class LaneTranspose
    {
    public:
        static constexpr int Size = RegisterLanes<Real>;
        SRE_LANES static void apply(Lanes<Real> (&tile)[Size]) { exchange<Size / 2>(tile); }

    private:
        template <int Distance>
        SRE_LANES static void exchange(Lanes<Real> (&tile)[Size])
        {
            for (int first = 0; first < Size; ++first)
                if (!(first & Distance))
                    exchangePair<Distance>(tile[first], tile[first + Distance],
                                           std::make_integer_sequence<int, Size>{});
            if constexpr (Distance > 1) exchange<Distance / 2>(tile);
        }

        template <int D, int... L>
        SRE_LANES static void exchangePair(Lanes<Real> &a, Lanes<Real> &b, std::integer_sequence<int, L...>)
        {
            const Lanes<Real> first = __builtin_shufflevector(a, b, ((L & D) ? Size + L - D : L)...);
            b = __builtin_shufflevector(a, b, ((L & D) ? Size + L : L + D)...);
            a = first;
        }
    };

    template <class Real>
    SRE_LANES void loadTransposed(const Real *in, long stride, int rows, Lanes<Real> (&tile)[RegisterLanes<Real>])
    {
        for (int i = 0; i < RegisterLanes<Real>; ++i)
            tile[i] = i < rows ? loadLanes<Real>(in + i * stride) : Lanes<Real>{};
        LaneTranspose<Real>::apply(tile);
    }

    template <int R, int C, bool Padded, class Real>
    void transposeRows(const Real *in, long in_stride, Real *out, long out_stride)
    {
        constexpr int Size = RegisterLanes<Real>;
        for (int r = 0; r < R; r += Size)
            for (int c = 0; c < C; c += Size)
            {
                Lanes<Real> tile[Size];
                loadTransposed<Real>(in + r * in_stride + c, in_stride, R - r, tile);
                for (int i = 0; i < Size && c + i < C; ++i)
                {
                    Real *to = out + (c + i) * out_stride + r;
                    if (Padded || R - r >= Size) storeLanes<Real>(to, tile[i]);
                    else storeFirstLanes<Real>(to, tile[i], R - r);
                }
            }
    }

    template <int N, class Real>
    void mirrorUpperRows(Real *a, long stride)
    {
        constexpr int Size = RegisterLanes<Real>;
        for (int r = 0; r < N; r += Size)
            for (int c = 0; c <= r; c += Size)
            {
                Lanes<Real> tile[Size];
                loadTransposed<Real>(a + c * stride + r, stride, N - c, tile);
                for (int i = 0; i < std::min(Size, N - r); ++i)
                {
                    Real *to = a + (r + i) * stride + c;
                    if (r == c) tile[i] = LaneMasks<Real>::from(i) > Lanes<Real>{} ? loadLanes<Real>(to) : tile[i];
                    storeLanes<Real>(to, tile[i]);
                }
            }
    }
} // namespace sre::cpu
