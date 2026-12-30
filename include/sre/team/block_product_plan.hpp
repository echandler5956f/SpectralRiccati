#pragma once

#include "sre/team/team.cuh"

namespace sre
{
    // Preserving each operand's native contiguous axis in shared memory lets 16-byte cp.async copies stream K in
    // 2- or 3-stage ring buffers without an on-chip transpose. Padding each staged row by one 4-scalar quad staggers
    // shared-memory banks across neighboring rows.
    enum class Staging
    {
        KMajor,
        KContiguous
    };

    struct TileSides
    {
        int rows, columns;

        constexpr int area() const { return rows * columns; }
    };

    struct TileGrid
    {
        TileSides sides;
        int tile_rows, tile_columns, panel_rows, panel_columns;

        constexpr int lanes() const { return panel_rows * panel_columns; }
        constexpr int rowPanels() const { return (tile_rows + panel_rows - 1) / panel_rows; }
        constexpr int columnPanels() const { return (tile_columns + panel_columns - 1) / panel_columns; }
        constexpr int passes() const { return rowPanels() * columnPanels(); }
    };

    template <int R, int K, int C, bool TransposeA, bool TransposeB, class Real, int W>
    struct BlockProductPlan
    {
        static constexpr Staging StagingA = TransposeA ? Staging::KMajor : Staging::KContiguous;
        static constexpr Staging StagingB = TransposeB ? Staging::KContiguous : Staging::KMajor;

        static constexpr TileGrid gridOf(TileSides sides)
        {
            TileGrid grid{sides, (R + sides.rows - 1) / sides.rows, (C + sides.columns - 1) / sides.columns, 0, 0};
            const bool by_rows = R >= C;
            const int length = by_rows ? grid.tile_rows : grid.tile_columns;
            const int across = by_rows ? grid.tile_columns : grid.tile_rows, most = across < W ? W / across : 1;
            const int slabs = (length + most - 1) / most, slab = (length + slabs - 1) / slabs;
            grid.panel_rows = by_rows ? slab : across;
            grid.panel_columns = by_rows ? across : slab;
            return grid;
        }
        // Each pass restages the operands, so chooseGrid selects the smallest register tile that requires no extra
        // passes and therefore activates the most lanes.
        static constexpr TileGrid chooseGrid()
        {
            constexpr int lengths[] = {4, 6, 8};
            TileGrid best = gridOf({8, 8});
            for (int rows : lengths)
                for (int columns : lengths)
                {
                    const TileGrid grid = gridOf({rows, columns});
                    if (grid.passes() <= best.passes() && grid.sides.area() < best.sides.area()) best = grid;
                }
            return best;
        }
        static constexpr TileGrid Grid = chooseGrid();
        static constexpr int TM = Grid.sides.rows, TN = Grid.sides.columns, GM = Grid.panel_rows,
                             GN = Grid.panel_columns, PM = GM * TM, PN = GN * TN;

        static constexpr int rowLength(Staging staging, int panel, int depth)
        {
            return (staging == Staging::KMajor ? (panel + kPacket - 1) / kPacket * kPacket : depth) + kPacket;
        }
        static constexpr int stageSize(Staging staging, int panel, int depth)
        {
            return (staging == Staging::KMajor ? depth : panel) * rowLength(staging, panel, depth);
        }
        static constexpr bool fits(int depth, int stages)
        {
            return stages * (stageSize(StagingA, PM, depth) + stageSize(StagingB, PN, depth)) * int(sizeof(Real)) <=
                   int(blockTeamScratch(W));
        }
        // Operands that fit completely in one buffer skip multi-stage ring buffering and partial tail chunks.
        static constexpr int chooseDepth()
        {
            constexpr int Whole = (K + kPacket - 1) / kPacket * kPacket;
            if (fits(Whole, 1)) return Whole;
            constexpr int depths[] = {32, 24, 16, 8, 4};
            int deepest = 4;
            for (int d : depths)
                if (fits(d, 2))
                {
                    deepest = d;
                    break;
                }
            for (int d : depths)
                if (d <= deepest && 3 * d >= 2 * deepest && K % d == 0) return d;
            return deepest;
        }
        static constexpr int BK = chooseDepth(), Chunks = (K + BK - 1) / BK;
        static constexpr int Stages = Chunks == 1 ? 1 : fits(BK, 3) ? 3 : 2;
        static constexpr int LdA = rowLength(StagingA, PM, BK), LdB = rowLength(StagingB, PN, BK);
        static constexpr int SizeA = stageSize(StagingA, PM, BK), StageSize = SizeA + stageSize(StagingB, PN, BK);
        static_assert(fits(BK, Stages), "the ring fits the scratch");
        static_assert(Grid.lanes() <= W, "tile panel exceeds team width");
    };
} // namespace sre
