#pragma once

#include "sre/runtime/batch_mask.hpp"

namespace sre::legendre
{
    inline constexpr int ChunkFields = 8;

    // Batched cuFFT plans transform all count fields in a chunk unconditionally, so intermediate stages process the
    // whole chunk and only the final output stage masks inactive problems.
    struct FieldChunk
    {
        BatchItems call;
        long first;
        int count;

        SRE_HD bool writes(int c) const { return !call.skips(first + c); }
    };

    inline FieldChunk wholeChunk(int count) { return {BatchItems{count}, 0, count}; }
} // namespace sre::legendre
