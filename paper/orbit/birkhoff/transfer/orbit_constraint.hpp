#pragma once

#include "../grid/birkhoff_operator.hpp"
#include "linearization.hpp"
#include "orbit_dynamics.hpp"
#include "transfer_layout.hpp"

#include <array>

namespace birkhoff
{
    // The initial-value Birkhoff defect from [19] couples X - y(0) * 1 - B^a V = 0 with the endpoint consistency
    // condition x^b - y(0) - w^T V = 0.
    class OrbitConstraint
    {
    public:
        static constexpr std::array<double, StateSize> InitialState = {1.0, 0.0, 1.0, 0.0};

        OrbitConstraint(BirkhoffOperator &op, OrbitDynamics dynamics, double final_time);

        void linearize(const Vector &x, Linearization &lin) const;
        void evaluate(const Vector &x, const Linearization &lin, Vector &c);
        void applyJacobian(const Linearization &lin, const Vector &v, Vector &jv);
        void applyAdjointJacobian(const Linearization &lin, const Vector &l, Vector &ajl);
        void applyAdjointHessian(const Vector &x, const Vector &l, const Vector &v, Vector &ahv);

    private:
        void multiplierWeights(const Vector &l, double *mu);
        double quadrature(int comp) const;

        BirkhoffOperator &op_;
        TransferLayout layout_;
        OrbitDynamics dynamics_;
        double final_time_;
        Vector work_;
    };
} // namespace birkhoff
