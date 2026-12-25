#include "dual_quaternion_state.hpp"

#include "quadrotor/model/quaternion.cuh"

#include <Eigen/Core>

namespace sre_mpc
{
    using namespace sre::quadrotor;

    DualQuaternionState encode(const flight::State &state)
    {
        const Eigen::Vector4d attitude = state.segment<4>(flight::kAttitude).normalized();
        const Eigen::Vector4d half_position{0.5 * state(flight::kPosition), 0.5 * state(flight::kPosition + 1),
                                            0.5 * state(flight::kPosition + 2), 0.0};
        DualQuaternionState encoded;
        multiply(half_position.data(), attitude.data(), encoded.data() + Qd);
        for (int k = 0; k < 4; ++k) encoded[Qr + k] = attitude(k);
        for (int k = 0; k < 3; ++k)
        {
            encoded[V + k] = state(flight::kVelocity + k);
            encoded[Omega + k] = state(flight::kBodyRate + k);
        }
        return encoded;
    }

    DualQuaternionState encodeNear(const flight::State &state, const DualQuaternionState &neighbour)
    {
        DualQuaternionState encoded = encode(state);
        if (oppositePoses(encoded.data() + Qr, neighbour.data() + Qr))
            for (int k = 0; k < PoseSize; ++k) encoded[k] = -encoded[k];
        return encoded;
    }
} // namespace sre_mpc
