#pragma once

namespace sre
{
    // Extended-precision table setup and device table memory cap parity-split dense transforms at 2048 stages.
    // At that crossover a single dense product still outruns the fast transform.
    inline constexpr int DenseMaxStages = 2048;
} // namespace sre
