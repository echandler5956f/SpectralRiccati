#pragma once

#include "sre/runtime/host_device.hpp"

namespace sre
{
    // RowMask records which rows remain unpivoted during in-place elimination and counts remaining rows above a pivot
    // to track permutation parity without swapping rows in memory.
    template <int Rows>
    class RowMask
    {
    public:
        SRE_HD RowMask()
        {
            for (int w = 0; w < kWords; ++w) words_[w] = below(Rows - w * kBits);
        }
        SRE_HD bool contains(int row) const { return words_[row / kBits] >> row % kBits & 1ull; }
        SRE_HD void remove(int row) { words_[row / kBits] &= ~(1ull << row % kBits); }
        SRE_HD int countBelow(int row) const
        {
            int count = 0;
            // NVCC 13.4 lowers 64-bit standard popcount to host-only __builtin_popcountl, so device code calls
            // __builtin_popcountll directly.
            for (int w = 0; w < kWords; ++w) count += __builtin_popcountll(words_[w] & below(row - w * kBits));
            return count;
        }

    private:
        static constexpr int kBits = 64, kWords = (Rows + kBits - 1) / kBits;
        SRE_HD static unsigned long long below(int row)
        {
            return row <= 0 ? 0ull : row >= kBits ? ~0ull : (1ull << row) - 1;
        }
        unsigned long long words_[kWords];
    };
} // namespace sre
