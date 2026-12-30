#pragma once

#include "sre/team/tile.cuh"

#include <cstddef>
#include <vector>

namespace sre::test
{
    template <int R, int C, int W, class Real>
    std::vector<Real> tileEntries(const std::vector<double> &dense)
    {
        constexpr int Stride = TeamTile<Real, R, C, W>::kStride;
        std::vector<Real> tile(std::size_t(R) * Stride);
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) tile[std::size_t(r) * Stride + c] = Real(dense[std::size_t(r) * C + c]);
        return tile;
    }
    template <int R, int C, int W, class Real>
    std::vector<double> denseEntries(const std::vector<Real> &tile)
    {
        constexpr int Stride = TeamTile<Real, R, C, W>::kStride;
        std::vector<double> dense(std::size_t(R) * C);
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) dense[std::size_t(r) * C + c] = double(tile[std::size_t(r) * Stride + c]);
        return dense;
    }
    inline std::vector<double> transposedEntries(const std::vector<double> &a, int rows)
    {
        const std::size_t columns = a.size() / rows;
        std::vector<double> out(a.size());
        for (int r = 0; r < rows; ++r)
            for (std::size_t c = 0; c < columns; ++c) out[c * rows + r] = a[r * columns + c];
        return out;
    }
    template <int R, int C, int W, class Real>
    inline constexpr std::size_t TileEntries = std::size_t(R) * TeamTile<Real, R, C, W>::kStride;
} // namespace sre::test
