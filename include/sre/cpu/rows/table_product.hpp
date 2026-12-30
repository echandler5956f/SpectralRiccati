#pragma once

#include "sre/cpu/rows/row_tile.hpp"

#include <algorithm>

namespace sre::cpu
{
    // TableProduct multiplies Fields interleaved input fields against L1-sized column tiles of a shared dense transform
    // matrix, reusing each loaded table vector across all Fields accumulators.
    struct TableProduct
    {
        static constexpr int Fields = 4, Wide = 3, TileColumns = Wide * RegisterLanes<double>;

        static constexpr int tiles(int columns) { return (columns + TileColumns - 1) / TileColumns; }

        static void apply(const double *in, int inner, const double *table, long step, int columns, double *out,
                          long out_stride)
        {
            for (int tile = 0; tile < tiles(columns); ++tile)
                applyTile(in, inner, table, step, columns, tile, out, out_stride);
        }
        static void applyTile(const double *in, int inner, const double *table, long step, int columns, int tile,
                              double *out, long out_stride)
        {
            constexpr int Size = RegisterLanes<double>;
            int c = tile * TileColumns;
            columns = std::min(columns, c + TileColumns);
            auto advance = [&]<int Registers, bool Whole>()
            {
                const RowTerm<double, true, false, false> term{in, Fields, table + c, step, inner};
                RowTile<double, Fields, Registers, Whole>::apply(out + c, out_stride, 0.0, columns - c, term);
                c += Registers * Size;
            };
            if (c + TileColumns <= columns) advance.template operator()<Wide, true>();
            while (c + Size <= columns) advance.template operator()<1, true>();
            if (c < columns) advance.template operator()<1, false>();
        }
    };
} // namespace sre::cpu
