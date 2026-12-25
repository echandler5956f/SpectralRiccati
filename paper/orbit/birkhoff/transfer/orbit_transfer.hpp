#pragma once

#include "../linalg/scaled_spaces.hpp"
#include "orbit_constraint.hpp"
#include "orbit_objective.hpp"

namespace birkhoff
{
    inline constexpr double kBenchmarkFinalTime = 12000.0;
    inline constexpr double kBenchmarkThrustAcceleration = 5e-5;

    class OrbitTransfer
    {
    public:
        OrbitTransfer(BirkhoffOperator &op, double thrust_acceleration, double final_time);

        const TransferLayout &get_layout() const { return layout_; }
        const OrbitObjective &get_objective() const { return objective_; }
        OrbitConstraint &get_constraint() { return constraint_; }
        const ScaledSpaces &get_spaces() const { return spaces_; }

        Vector coldStart() const;

    private:
        const BirkhoffOperator &op_;
        double final_time_;
        OrbitDynamics dynamics_;
        TransferLayout layout_;
        OrbitObjective objective_;
        OrbitConstraint constraint_;
        ScaledSpaces spaces_;
    };
} // namespace birkhoff
