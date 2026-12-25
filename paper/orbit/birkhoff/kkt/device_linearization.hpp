#pragma once

#include "../transfer/linearization.hpp"
#include "sre/runtime/device_buffer.hpp"

#include <vector>

namespace birkhoff
{
    struct DeviceLinearization
    {
        DeviceLinearization(int num_nodes, const std::vector<long> &chunk_counts)
            : state_jacobian(std::size_t(BlockEntries) * num_nodes),
              substitution_blocks(std::size_t(BlockEntries) * num_nodes),
              control_jacobian(std::size_t(StateSize) * num_nodes)
        {
            for (const long count : chunk_counts) chunk_maps.emplace_back(std::size_t(BlockEntries) * count);
        }

        sre::DeviceBuffer<double> state_jacobian, substitution_blocks, control_jacobian;
        std::vector<sre::DeviceBuffer<double>> chunk_maps;
    };
} // namespace birkhoff
