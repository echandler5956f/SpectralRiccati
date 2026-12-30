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

    // Matrix rows pad to whole SIMD registers on Team<kVectorThread> and to 4-scalar packets for 16-byte cp.async
    // copies on block teams. Column vectors and warp-team rows remain contiguous.
    inline constexpr int kWidestWarpTeam = 32, kPacket = 4;

    template <class Real, int Cols, int W>
    constexpr int rowStride()
    {
        if (Cols == 1) return 1;
        if (W == kVectorThread) return wholeRegisters<Real, Cols>();
        return W > kWidestWarpTeam ? (Cols + kPacket - 1) / kPacket * kPacket : Cols;
    }
} // namespace sre
