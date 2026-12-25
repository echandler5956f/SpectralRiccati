#pragma once

#include "sre/cpu/rows/row_tile.hpp"

namespace sre::cpu
{
    // TableProduct multiplies Fields interleaved input fields against a shared dense transform matrix, reusing each
    // loaded table vector across all Fields accumulators.
    struct TableProduct
    {
        static constexpr int Fields = 4;

        static void apply(const double *in, int inner, const double *table, long step, int columns, double *out,
                          long out_stride)
        {
            constexpr int Size = RegisterLanes<double>, Wide = 3;
            int c = 0;
            auto advance = [&]<int Registers, bool Whole>()
            {
                const RowTerm<double, true, false, false> term{in, Fields, table + c, step, inner};
                RowTile<double, Fields, Registers, Whole>::apply(out + c, out_stride, 0.0, columns - c, term);
                c += Registers * Size;
            };
            while (c + Wide * Size <= columns) advance.template operator()<Wide, true>();
            while (c + Size <= columns) advance.template operator()<1, true>();
            if (c < columns) advance.template operator()<1, false>();
        }
    };
} // namespace sre::cpu
