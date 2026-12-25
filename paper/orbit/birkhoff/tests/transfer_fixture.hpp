#pragma once

#include "kkt/augmented_solver.hpp"
#include "transfer/orbit_transfer.hpp"

#include <cmath>
#include <random>

namespace birkhoff::test
{
    // Keeping a * T = 0.6 over T = 12 lets 49 Chebyshev nodes resolve the dynamics smoothly with
    // well-conditioned KKT blocks.
    struct TransferFixture
    {
        BirkhoffOperator op{48};
        OrbitTransfer transfer{op, 5e-2, 12.0};
        Vector x = transfer.coldStart();
        Linearization lin{op.get_num_nodes()};
        std::mt19937_64 rng{3};

        TransferFixture()
        {
            std::normal_distribution<double> normal(0.0, 0.3);
            for (int k = 0; k < op.get_num_nodes(); ++k) x[transfer.get_layout().controlOffset() + k] = normal(rng);
            transfer.get_constraint().linearize(x, lin);
        }

        Vector randomVector(int size)
        {
            Vector v(size);
            std::normal_distribution<double> normal;
            for (int i = 0; i < size; ++i) v[i] = normal(rng);
            return v;
        }
    };

    inline double relativeError(const Vector &a, const Vector &b)
    {
        double difference = 0.0, scale = 0.0;
        for (int i = 0; i < a.size(); ++i)
        {
            difference += (a[i] - b[i]) * (a[i] - b[i]);
            scale += b[i] * b[i];
        }
        return std::sqrt(difference / scale);
    }
} // namespace birkhoff::test
