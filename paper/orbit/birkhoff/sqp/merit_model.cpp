#include "merit_model.hpp"

#include <cmath>

namespace birkhoff
{
    namespace
    {
        constexpr double kAcceptanceRatio = 1e-8;
        constexpr double kPredictedReductionFloor = 1e-8;
        constexpr double kProjectionToleranceReduction = 1e-3;
        constexpr double kMinProjectionTolerance = 1e-16;
        constexpr double kRelativeObjectiveChangeFloor = 1e-12;
        constexpr double kNegligibleObjectiveChange = 1e-14;
        constexpr double kMaxErrorShare = 0.5 * (1.0 - kAcceptanceRatio);
    } // namespace

    void Evaluation::evaluate(KktProblem &kkt, const Vector &x)
    {
        value = kkt.get_objective().value(x);
        kkt.get_objective().gradient(x, gradient);
        kkt.get_constraint().evaluate(x, point.host, constraint);
    }

    MeritModel::MeritModel(KktProblem &kkt) : kkt_(kkt), x_trial_(kkt.primalVector()) {}

    double MeritModel::predictReduction(const Vector &x, const Vector &l, const Evaluation &current,
                                        CompositeStep &step, MeritWork &work, Evaluation &trial, Vector &l_trial)
    {
        const ScaledSpaces &spaces = kkt_.get_spaces();
        OrbitConstraint &constraint = kkt_.get_constraint();
        constraint.applyJacobian(current.point.host, step.normal, work.linearized_constraint);
        axpy(1.0, current.constraint, work.linearized_constraint);
        const double constraint_decrease = spaces.dotConstraint(current.constraint, current.constraint) -
                                           spaces.dotConstraint(work.linearized_constraint, work.linearized_constraint);
        constraint.applyAdjointJacobian(current.point.host, l, work.adjoint);
        copy(current.gradient, work.lagrangian_gradient);
        axpy(1.0, work.adjoint, work.lagrangian_gradient);
        copy(step.tangential, work.unprojected);

        double predicted = 1.0;
        for (double tolerance = kkt_.get_solver().get_relative_tolerance(); tolerance >= kMinProjectionTolerance;
             tolerance *= kProjectionToleranceReduction)
        {
            // In ROL's default setting this loop variable only caps the re-projection count while each GPU KKT solve
            // continues to run at its nominal GMRES tolerance.
            spaces.primalToDual(work.unprojected, work.unprojected_dual);
            kkt_.project(current.point, work.unprojected_dual, step.tangential);
            constraint.applyJacobian(current.point.host, step.tangential, work.projection_error);
            copy(step.tangential, step.total);
            axpy(1.0, step.normal, step.total);
            kkt_.applyLagrangianHessian(x, l, step.normal, work.normal_curvature);
            kkt_.applyLagrangianHessian(x, l, work.unprojected, work.tangential_curvature);

            copy(x, x_trial_);
            axpy(1.0, step.total, x_trial_);
            kkt_.linearize(x_trial_, trial.point);
            trial.evaluate(kkt_, x_trial_);
            copy(l, l_trial);
            kkt_.updateMultiplier(trial.point, trial.gradient, l_trial);
            copy(l_trial, work.multiplier_change);
            axpy(-1.0, l, work.multiplier_change);

            double model_decrease = -spaces.dotPrimal(step.projected_gradient, work.unprojected);
            model_decrease -= dot(step.normal, work.lagrangian_gradient);
            model_decrease -= 0.5 * dot(step.normal, work.normal_curvature);
            model_decrease -= 0.5 * dot(work.unprojected, work.tangential_curvature);
            model_decrease -= dot(work.linearized_constraint, work.multiplier_change);
            if (model_decrease < -0.5 * penalty_ * constraint_decrease)
                penalty_ = -2.0 * model_decrease / constraint_decrease + kPredictedReductionFloor;
            predicted = model_decrease + penalty_ * constraint_decrease;

            const double error =
                -dot(work.projection_error, work.multiplier_change) -
                penalty_ * spaces.dotConstraint(work.projection_error, work.projection_error) -
                2.0 * penalty_ * spaces.dotConstraint(work.projection_error, work.linearized_constraint);
            if (!(std::abs(error) / predicted > kMaxErrorShare)) break;
        }
        return predicted;
    }

    double MeritModel::actualReduction(const Vector &l, const Evaluation &current, const Evaluation &trial,
                                       const Vector &l_trial) const
    {
        const ScaledSpaces &spaces = kkt_.get_spaces();
        double value_decrease = current.value - trial.value;
        if (std::abs(value_decrease / (current.value + 1e-24)) < kRelativeObjectiveChangeFloor)
            value_decrease = kNegligibleObjectiveChange;
        return value_decrease + (dot(current.constraint, l) - dot(trial.constraint, l_trial)) +
               penalty_ * (spaces.dotConstraint(current.constraint, current.constraint) -
                           spaces.dotConstraint(trial.constraint, trial.constraint));
    }
} // namespace birkhoff
