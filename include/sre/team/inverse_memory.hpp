#pragma once

#include "sre/team/team.cuh"

namespace sre
{
    inline constexpr int kPivotRowBits = 8;

    // Panel width balances per-warp factorization throughput against inter-panel synchronization overhead.
    inline constexpr int kWidestPanel = 12, kNarrowestPanel = 6;
    constexpr int panelColumns(int n, int warps)
    {
        const int strip = (n + warps - 1) / warps, panels = (strip + kWidestPanel - 1) / kWidestPanel;
        const int columns = (strip + panels - 1) / panels;
        return columns < kNarrowestPanel ? kNarrowestPanel : columns;
    }
    constexpr int wholePackets(int entries) { return (entries + kPacket - 1) / kPacket * kPacket; }

    // InverseMemory sizes the shared scratch of a block team's matrix inversion, padding each panel row to an odd
    // number of 4-scalar packets to spread warp rows across shared-memory banks.
    struct InverseMemory
    {
        int warps, panel, size, strip, rows, panel_row;

        constexpr InverseMemory(int n, int lanes)
            : warps(lanes / kWarpLanes), panel(panelColumns(n, warps)), size((n + panel - 1) / panel * panel),
              strip((size / panel + warps - 1) / warps * panel),
              rows((size + kWarpLanes - 1) / kWarpLanes * kWarpLanes),
              panel_row((wholePackets(panel) / kPacket | 1) * kPacket)
        {
        }
        constexpr unsigned long bytes(unsigned long scalar) const
        {
            const unsigned long pivots = wholePackets(size) + rows, inverses = wholePackets(panel),
                                panels = 2ul * rows * panel_row, pivot_rows = 1ul * warps * panel * wholePackets(strip);
            return pivots * sizeof(int) + (inverses + panels + pivot_rows) * scalar;
        }
    };

    constexpr int largestInverse(unsigned long scalar)
    {
        const auto fits = [scalar](const InverseMemory &memory)
        { return memory.rows <= 1 << kPivotRowBits && memory.bytes(scalar) <= blockTeamScratch(kBlockTeamLanes); };
        int n = 0;
        while (fits({n + 1, kBlockTeamLanes})) ++n;
        return n;
    }
} // namespace sre
