#pragma once

#include "sre/runtime/host_device.hpp"

namespace sre
{
    SRE_HD constexpr int superblockModes(int rho) { return rho > 1 ? rho - 1 : 1; }
    template <int Rho>
    inline constexpr int SuperblockModes = superblockModes(Rho);

    // Local polynomial Hamiltonians couple Legendre modes up to Rho - 1 apart through J in (41), while X in (8)
    // couples adjacent modes. Grouping oscillatory modes into superblocks of width SuperblockModes renders the
    // truncated view system (42) block-tridiagonal above the mean mode. Within each superblock vector, all Padded state
    // rows precede the Padded costate rows.
    template <int N, int Rho, int Depth, int Padding>
    struct SuperblockGeometry
    {
        static_assert(Depth >= Rho && Depth >= 2, "the chain resolves the data's modes above the mean");
        static constexpr int Modes = SuperblockModes<Rho>;
        static constexpr int Count = (Depth - 1 + Modes - 1) / Modes;
        static constexpr int TopModes = Depth - 1 - (Count - 1) * Modes;
        static constexpr int Padded = (N * Modes + Padding - 1) / Padding * Padding, Size = 2 * Padded;
        static constexpr int Last = Modes - 1;

        SRE_HD static int mode(int superblock, int slot) { return 1 + (superblock - 1) * Modes + slot; }
        SRE_HD static bool holds(int superblock, int slot) { return slot < Modes && mode(superblock, slot) < Depth; }

        template <class Visit>
        SRE_HD_PART static void forHeldSlots(int superblock, Visit &&visit)
        {
            for (int slot = 0; slot < Modes; ++slot)
                if (holds(superblock, slot)) visit(slot, mode(superblock, slot));
        }
    };
} // namespace sre
