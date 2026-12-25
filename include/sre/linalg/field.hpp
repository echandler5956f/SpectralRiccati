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

    // View fields are accessed only by per-view teams, so GPU warp teams interleave entries across views for
    // coalescing while Team<kVectorThread> packs each view's entries contiguously for SIMD loads.
    template <int W, int Entries, class T, class Items>
    SRE_HD_PART auto viewItem(T *field, Items views, long view)
    {
        if constexpr (W == kVectorThread) return adjacentItem<Entries>(field + view * Entries);
        else return FieldItem<T, Entries, Items>{field + view, views};
    }

    template <class T, int Entries>
    struct ViewField
    {
        T *data;

        SRE_HD_PART operator ViewField<const T, Entries>() const
            requires(!std::is_const_v<T>)
        {
            return {data};
        }
        template <int W, class Items>
        SRE_HD_PART auto at(long b, Items views, long view) const
        {
            return viewItem<W, Entries>(data + b * Entries * views, views, view);
        }
        SRE_HD static long size(long views) { return Entries * views; }
    };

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
