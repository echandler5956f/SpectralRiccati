#pragma once

#include "sre/runtime/host_device.hpp"

namespace sre
{
    SRE_HD constexpr int superblockModes(int rho) { return rho > 1 ? rho - 1 : 1; }
    template <int Rho>
    inline constexpr int SuperblockModes = superblockModes(Rho);

    // Local polynomial Hamiltonians couple Legendre modes up to Rho - 1 apart through J in (41), while X in (8)
    // couples adjacent modes. Grouping oscillatory degrees 1..Depth - 1 into superblocks of Modes = max(1, Rho - 1)
    // modes makes the truncated view system (42) block-tridiagonal above mode 0. Within superblock K, slot 0 holds
    // the lowest degree and passes the return path down to K - 1, while slot Last borders K + 1 above. Each
    // superblock vector stacks all state slots ahead of all costate slots.
    template <int N, int Rho, int Depth>
    struct SuperblockGeometry
    {
        static_assert(Depth >= Rho && Depth >= 2, "view depth must be at least max(rho, 2)");
        static constexpr int Modes = SuperblockModes<Rho>;
        static constexpr int Count = (Depth - 1 + Modes - 1) / Modes;
        static constexpr int TopModes = Depth - 1 - (Count - 1) * Modes;
        static constexpr int States = N * Modes, Size = 2 * States;
        static constexpr int Last = Modes - 1;

        SRE_HD static int mode(int superblock, int slot) { return 1 + (superblock - 1) * Modes + slot; }
        SRE_HD static bool holds(int superblock, int slot) { return slot < Modes && mode(superblock, slot) < Depth; }
    };
} // namespace sre
