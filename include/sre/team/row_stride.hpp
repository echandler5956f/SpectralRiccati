#pragma once

namespace sre
{
    // Sentinel width kVectorThread tags a single CPU thread whose lanes map to SIMD vector registers.
    inline constexpr int kVectorThread = 0;
    inline constexpr int kRegisterBytes = 32;

    template <class Real, int Cols>
    constexpr int wholeRegisters()
    {
        constexpr int Lanes = kRegisterBytes / int(sizeof(Real));
        return (Cols + Lanes - 1) / Lanes * Lanes;
    }

    inline constexpr int kPacket = 4;

    // Matrix rows on Team<kVectorThread> pad to whole SIMD registers so full-width vector stores never cross row
    // boundaries, while column vectors remain contiguous.
    template <class Real, int Cols, int W>
    constexpr int rowStride()
    {
        return W == kVectorThread && Cols > 1 ? wholeRegisters<Real, Cols>() : Cols;
    }
} // namespace sre
