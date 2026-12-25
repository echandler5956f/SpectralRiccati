#include "quasinormal_step.hpp"

#include <cmath>

namespace birkhoff
{
    QuasinormalStep::QuasinormalStep(KktProblem &kkt)
        : kkt_(kkt), cauchy_(kkt.primalVector()), cauchy_dual_(kkt.primalVector()), correction_(kkt.primalVector()),
          residual_(kkt.dualVector()), dual_work_(kkt.dualVector())
    {
    }

    void QuasinormalStep::compute(const LinearizedPoint &point, const Vector &c, double radius, Vector &n)
    {
        const ScaledSpaces &spaces = kkt_.get_spaces();
        OrbitConstraint &constraint = kkt_.get_constraint();
        spaces.constraintToDual(c, dual_work_);
        constraint.applyAdjointJacobian(point.host, dual_work_, cauchy_dual_);
        spaces.dualToPrimal(cauchy_dual_, cauchy_);
        constraint.applyJacobian(point.host, cauchy_, residual_);
        const double curvature = spaces.dotConstraint(residual_, residual_);
        if (curvature != 0.0) scale(-spaces.dotPrimal(cauchy_, cauchy_) / curvature, cauchy_);

        const double cauchy_norm = spaces.normPrimal(cauchy_);
        if (cauchy_norm >= radius)
        {
            copy(cauchy_, n);
            scale(radius / cauchy_norm, n);
            return;
        }

        constraint.applyJacobian(point.host, cauchy_, residual_);
        axpy(1.0, c, residual_);
        scale(-1.0, residual_);
        spaces.primalToDual(cauchy_, cauchy_dual_);
        scale(-1.0, cauchy_dual_);
        kkt_.solve(point, cauchy_dual_, residual_, correction_, dual_work_);
        copy(correction_, n);
        axpy(1.0, cauchy_, n);
        if (spaces.normPrimal(n) <= radius) return;

        // Fused multiply-add in the dogleg sphere intersection matches recorded rounding on ill-conditioned SQP steps.
        const double a = spaces.dotPrimal(correction_, correction_);
        const double b = spaces.dotPrimal(correction_, cauchy_);
        const double c0 = std::fma(-radius, radius, cauchy_norm * cauchy_norm);
        const double tau = (-b + std::sqrt(std::fma(b, b, -(a * c0)))) / a;
        copy(cauchy_, n);
        axpy(tau, correction_, n);
    }
} // namespace birkhoff
