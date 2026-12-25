#include "orbit_transfer.hpp"

#include <algorithm>

namespace birkhoff
{
    namespace
    {
        constexpr double kPropagationStep = 1e-2;

        Vector nodeWeights(const Vector &w, int blocks, int size)
        {
            Vector weights(size);
            std::fill_n(weights.data(), size, 1.0);
            for (int block = 0; block < blocks; ++block)
                std::copy_n(w.data(), w.size(), weights.data() + block * w.size());
            return weights;
        }

        void propagate(const OrbitDynamics &dynamics, const double *y, double h, double *out)
        {
            double k1[StateSize], k2[StateSize], k3[StateSize], k4[StateSize], stage[StateSize];
            dynamics.evaluate(y, 0.0, k1);
            for (int c = 0; c < StateSize; ++c) stage[c] = y[c] + 0.5 * h * k1[c];
            dynamics.evaluate(stage, 0.0, k2);
            for (int c = 0; c < StateSize; ++c) stage[c] = y[c] + 0.5 * h * k2[c];
            dynamics.evaluate(stage, 0.0, k3);
            for (int c = 0; c < StateSize; ++c) stage[c] = y[c] + h * k3[c];
            dynamics.evaluate(stage, 0.0, k4);
            for (int c = 0; c < StateSize; ++c) out[c] = y[c] + h / 6.0 * (k1[c] + 2.0 * k2[c] + 2.0 * k3[c] + k4[c]);
        }
    } // namespace

    OrbitTransfer::OrbitTransfer(BirkhoffOperator &op, double thrust_acceleration, double final_time)
        : op_(op), final_time_(final_time), dynamics_{thrust_acceleration}, layout_{op.get_num_nodes()},
          objective_(layout_, op.get_weights()), constraint_(op, dynamics_, final_time),
          spaces_(nodeWeights(op.get_weights(), StateSize + 1, layout_.primalSize()),
                  nodeWeights(op.get_weights(), StateSize, layout_.dualSize()))
    {
    }

    Vector OrbitTransfer::coldStart() const
    {
        const int nn = layout_.num_nodes;
        Vector x(layout_.primalSize());
        // Advancing one fixed h = 10^-2 RK4 spine and taking a single fractional substep to each node makes the
        // initial trajectory independent of polynomial degree N.
        double grid_state[StateSize], node_state[StateSize];
        std::copy(OrbitConstraint::InitialState.begin(), OrbitConstraint::InitialState.end(), grid_state);
        double grid_time = 0.0;
        for (int k = 0; k < nn; ++k)
        {
            const double node_time = 0.5 * (op_.get_nodes()[k] + 1.0) * final_time_;
            while (grid_time + kPropagationStep <= node_time)
            {
                propagate(dynamics_, grid_state, kPropagationStep, grid_state);
                grid_time += kPropagationStep;
            }
            propagate(dynamics_, grid_state, node_time - grid_time, node_state);
            for (int c = 0; c < StateSize; ++c) x[c * nn + k] = node_state[c];
            x[layout_.controlOffset() + k] = 0.0;
        }
        for (int c = 0; c < StateSize; ++c) x[layout_.finalStateOffset() + c] = x[c * nn + nn - 1];
        return x;
    }
} // namespace birkhoff
