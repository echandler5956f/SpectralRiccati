#pragma once

#include "../linalg/node_blocks.hpp"

namespace birkhoff
{
    struct TransferLayout
    {
        int num_nodes;

        int primalSize() const { return (StateSize + 1) * num_nodes + StateSize; }
        int dualSize() const { return StateSize * num_nodes + StateSize; }
        int controlOffset() const { return StateSize * num_nodes; }
        int finalStateOffset() const { return (StateSize + 1) * num_nodes; }
        int boundaryOffset() const { return StateSize * num_nodes; }
    };
} // namespace birkhoff
