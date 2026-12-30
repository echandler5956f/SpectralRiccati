#pragma once

#include "sre/cpu/rows/lanes.hpp"
#include "sre/cpu/runtime/floating_point_scopes.hpp"
#include "sre/cpu/team/vector_team.hpp"
#include "sre/team/team_norms.cuh"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace sre
{
    // Noinline barriers on both wrapper and body prevent the optimizer from hoisting floating-point operations across
    // _mm_setcsr in UpwardRounding.
    template <class F>
    [[gnu::noinline]] auto teamRoundUpward(const Team<kVectorThread> &, F &&f)
    {
        const cpu::UpwardRounding upward;
        return [&]() __attribute__((noinline)) { return f(); }();
    }

    template <int R, int C, int Stride>
    float teamFrobenius(const Team<kVectorThread> &, Tile<float, R, C, Stride, false, true> a)
    {
        // One vector accumulator per column strip hides floating-point addition latency across rows.
        constexpr int Size = cpu::RegisterLanes<float>, Registers = (C + Size - 1) / Size;
        cpu::Lanes<float> sums[Registers] = {}, total{};
        for (int r = 0; r < R; ++r)
            for (int v = 0; v < Registers; ++v)
            {
                const cpu::Lanes<float> x = cpu::loadLanes<float>(&a(r, v * Size));
                sums[v] += x * x;
            }
        // Scratch padding past column C may hold NaNs and is zeroed before horizontal reduction.
        float *const last = reinterpret_cast<float *>(&sums[Registers - 1]);
        std::fill(last + C - (Registers - 1) * Size, last + Size, 0.0f);
        for (const cpu::Lanes<float> &sum : sums) total += sum;
        float sum = 0.0f;
        for (int lane = 0; lane < Size; ++lane) sum += total[lane];
        return std::sqrt(sum);
    }

    template <class Matrix, int R, int C>
    void teamAssignUpward(const Team<kVectorThread> &team, Tile<float, R, 1> out,
                          TileProduct<Matrix, Tile<float, C, 1>> product)
    {
        teamAssign(team, out, product);
    }

    template <class Out, class Real, class In>
    void teamConvertScaledInPass(const Team<kVectorThread> &team, Out out, Real scale, In in)
    {
        using Scalar = typename Out::Scalar;
        if constexpr (std::is_same_v<Real, Scalar>) teamCopyScaledInPass(team, out, scale, in);
        else
        {
            const cpu::TileRows rows(in);
            for (int r = 0; r < Out::Rows; ++r)
                for (int c = 0; c < Out::Count / Out::Rows; ++c) out(r, c) = Scalar(scale * rows.row(r)[c]);
        }
    }

    SRE_LANES cpu::Lanes<float> teamRoot(const Team<kVectorThread> &, const cpu::Lanes<float> &x)
    {
        const __m256 root = _mm256_sqrt_ps(reinterpret_cast<const __m256 &>(x));
        return reinterpret_cast<const cpu::Lanes<float> &>(root);
    }

    template <int N>
    bool teamConverged(const Team<kVectorThread> &, Tile<float, N, 1> ratios)
    {
        constexpr float kTolerance = 0.05f;
        return std::all_of(ratios.entries, ratios.entries + N,
                           [](float ratio) { return std::abs(ratio - 1.0f) < kTolerance; });
    }
} // namespace sre
