#pragma once

#include "sre/cpu/rows/lanes.hpp"
#include "sre/cpu/rows/row_transpose.hpp"
#include "sre/team/tile.cuh"

#include <type_traits>
#include <utility>

namespace sre::cpu
{
    // Transposed tiles materialize into contiguous row-padded stack buffers so SIMD loads stream sequentially across
    // each row.
    template <class Tile>
    class TileRows;
    template <class Real, int R, int C, int Stride, bool Padded>
    class TileRows<Tile<Real, R, C, Stride, false, Padded>>
    {
    public:
        static constexpr bool kPadded = Padded;
        explicit TileRows(Tile<Real, R, C, Stride, false, Padded> a) : entries_(a.entries) {}
        SRE_LANES Real *row(int r) const { return entries_ + r * Stride; }

    private:
        Real *entries_;
    };
    template <class Real, int R, int C, int Stride, bool Padded>
    class TileRows<Tile<Real, R, C, Stride, true, Padded>>
    {
    public:
        static constexpr bool kPadded = true;
        explicit TileRows(Tile<Real, R, C, Stride, true, Padded> a)
        {
            transposeRows<C, R, true>(static_cast<const Real *>(a.entries), Stride, entries_, kStride);
        }
        SRE_LANES const Real *row(int r) const { return entries_ + r * kStride; }

    private:
        static constexpr int kStride = wholeRegisters<std::remove_const_t<Real>, C>();
        alignas(64) std::remove_const_t<Real> entries_[R * kStride];
    };
    template <class Real, int R, int C, int Stride, bool Transposed, bool Padded>
    TileRows(Tile<Real, R, C, Stride, Transposed, Padded>) -> TileRows<Tile<Real, R, C, Stride, Transposed, Padded>>;

    // RowEntries streams SIMD registers across Count entries and writes back only arguments accepted by non-const
    // reference so read-only tiles shared across threads are never dirtied.
    template <int Count, bool... Padded>
    class RowEntries
    {
    public:
        template <class F, class... Real>
        SRE_LANES static void apply(F &f, Real *...x)
        {
            applyAlong(f, std::make_integer_sequence<int, sizeof...(Real)>{}, x...);
        }

    private:
        template <class Real, int Held, bool Whole, bool Written>
        struct Register
        {
            Real *home;
            Lanes<std::remove_const_t<Real>> lanes;

            SRE_LANES explicit Register(Real *x)
                : home(x), lanes(Whole ? loadLanes<std::remove_const_t<Real>>(x)
                                       : loadFirstLanes<std::remove_const_t<Real>>(x, Held))
            {
            }
            SRE_LANES void store() const
            {
                if constexpr (!Written) return;
                else if constexpr (Whole) storeLanes<Real>(home, lanes);
                else storeFirstLanes<Real>(home, lanes, Held);
            }
        };

        // An rvalue probe in slot I detects whether F binds that parameter by non-const lvalue reference.
        template <class F, int I, class... Real>
        static constexpr bool writes()
        {
            return []<int... J>(std::integer_sequence<int, J...>)
            {
                return !std::is_invocable_v<F &, std::conditional_t<J == I, Real, Real &>...>;
            }(std::make_integer_sequence<int, sizeof...(Real)>{});
        }

        template <class F, int... I, class... Real>
        SRE_LANES static void applyAlong(F &f, std::integer_sequence<int, I...>, Real *...x)
        {
            constexpr int Size = RegisterLanes<std::common_type_t<std::remove_const_t<Real>...>>;
            int c = 0;
            for (; c + Size <= Count; c += Size)
                applyTo(f, Register<Real, Size, true, writes<F, I, Real...>()>(x + c)...);
            if constexpr (Count % Size > 0)
                applyTo(f, Register<Real, Count % Size, Padded, writes<F, I, Real...>()>(x + c)...);
        }

        template <class F, class... Registers>
        SRE_LANES static void applyTo(F &f, Registers... registers)
        {
            f(registers.lanes...);
            (registers.store(), ...);
        }
    };
} // namespace sre::cpu
