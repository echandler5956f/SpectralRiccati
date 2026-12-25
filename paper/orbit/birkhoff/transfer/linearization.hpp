#pragma once

#include "../linalg/node_blocks.hpp"

namespace birkhoff
{
    // Each 4x4 block in substitution_blocks caches the inverse of I - (w_k / 2) G_k for the trapezoidal Birkhoff
    // preconditioner in [19].
    struct Linearization
    {
        explicit Linearization(int num_nodes)
            : dynamics(StateSize * num_nodes), control_jacobian(StateSize * num_nodes),
              state_jacobian(StateSize, StateSize * num_nodes), substitution_blocks(StateSize, StateSize * num_nodes)
        {
        }

        Vector dynamics;
        Vector control_jacobian;
        Matrix state_jacobian;
        Matrix substitution_blocks;
    };
} // namespace birkhoff
