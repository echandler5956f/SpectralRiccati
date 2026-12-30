#pragma once

#include "sre/runtime/host_device.hpp"
#include "sre/team/row_stride.hpp"

#include <type_traits>

namespace sre
{
    template <class T, int Entries_, class Stride>
    struct FieldItem
    {
        using Scalar = std::remove_const_t<T>;
        static constexpr int Entries = Entries_;
        T *first;
        Stride stride;

        SRE_HD_PART T &operator[](int e) const { return first[e * stride]; }
        template <int Count>
        SRE_HD_PART FieldItem<T, Count, Stride> part(int begin) const
        {
            return {first + begin * stride, stride};
        }
    };
    struct Adjacent
    {
        SRE_HD_PART constexpr operator int() const { return 1; }
    };
    template <int Entries, class T>
    SRE_HD_PART FieldItem<T, Entries, Adjacent> adjacentItem(T *entries)
    {
        return {entries, {}};
    }

    // Batched device fields store entry e of item i at field[e * stride + i] so adjacent lanes issue coalesced memory
    // transactions across items.
    template <class T, int Entries>
    struct ItemField
    {
        T *data;

        SRE_HD_PART operator ItemField<const T, Entries>() const
            requires(!std::is_const_v<T>)
        {
            return {data};
        }
        template <class Items>
        SRE_HD_PART FieldItem<T, Entries, Items> at(long b, Items items, long i) const
        {
            return {data + b * Entries * items + i, items};
        }
        template <class Items>
        SRE_HD_PART T &operator()(long b, int e, Items items, long i) const
        {
            return data[(b * Entries + e) * items + i];
        }
        SRE_HD static long size(long items) { return Entries * items; }
    };

    // Per-view teams with 2N <= 16 pack multiple views per warp and interleave entries across views for coalescing.
    // Larger GPU teams span at least one warp and store each view contiguously with 16-byte padding, while
    // Team<kVectorThread> packs each view without padding for SIMD loads.
    enum class ViewLayout
    {
        Interleaved,
        Adjacent
    };
    template <int N>
    inline constexpr ViewLayout ViewLayoutFor = 2 * N > 16 ? ViewLayout::Adjacent : ViewLayout::Interleaved;

    SRE_HD constexpr int storedEntries(int entries, ViewLayout layout)
    {
        return layout == ViewLayout::Adjacent ? (entries + kPacket - 1) / kPacket * kPacket : entries;
    }

    template <int W, int Entries, ViewLayout Layout, class T, class Items>
    SRE_HD_PART auto viewItem(T *field, Items views, long view)
    {
        if constexpr (W == kVectorThread || Layout == ViewLayout::Adjacent)
            return adjacentItem<Entries>(field + view * storedEntries(Entries, Layout));
        else return FieldItem<T, Entries, Items>{field + view, views};
    }

    template <class T, int Entries, ViewLayout Layout>
    struct ViewField
    {
        static constexpr int Stored = storedEntries(Entries, Layout);
        T *data;

        SRE_HD_PART operator ViewField<const T, Entries, Layout>() const
            requires(!std::is_const_v<T>)
        {
            return {data};
        }
        template <int W, class Items>
        SRE_HD_PART auto at(long b, Items views, long view) const
        {
            return viewItem<W, Entries, Layout>(data + b * Stored * views, views, view);
        }
        SRE_HD static long size(long views) { return Stored * views; }
    };
    template <int N, class T, int Entries>
    using StateViewField = ViewField<T, Entries, ViewLayoutFor<N>>;

    template <class T, int Entries>
    struct ProblemField
    {
        T *data;

        SRE_HD_PART T *at(long b) const { return data + b * Entries; }
        SRE_HD_PART T &operator()(long b, int e) const { return data[b * Entries + e]; }
        SRE_HD static long size(long) { return Entries; }
    };

    template <class Visit, class... Fields>
    SRE_HD void visitFields(Visit &&visit, long items, Fields &...fields)
    {
        (visit(fields.data, Fields::size(items)), ...);
    }
} // namespace sre
