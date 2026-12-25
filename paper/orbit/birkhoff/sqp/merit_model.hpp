#pragma once

#include "kkt_problem.hpp"

namespace birkhoff
{
    struct Evaluation
    {
        explicit Evaluation(const KktProblem &kkt)
            : point(kkt.makePoint()), gradient(kkt.primalVector()), constraint(kkt.dualVector())
        {
        }

        void evaluate(KktProblem &kkt, const Vector &x);

        LinearizedPoint point;
        double value = 0.0;
        Vector gradient;
        Vector constraint;
    };

    struct CompositeStep
    {
        explicit CompositeStep(const KktProblem &kkt)
            : normal(kkt.primalVector()), tangential(kkt.primalVector()), cauchy(kkt.primalVector()),
              projected_gradient(kkt.primalVector()), total(kkt.primalVector())
        {
        }

        Vector normal, tangential, cauchy, projected_gradient, total;
    };

    // Allocating MeritWork per trial loop matches ROL's workspace lifetime for 17-digit KKT reproducibility.
    struct MeritWork
    {
        explicit MeritWork(const KktProblem &kkt)
            : adjoint(kkt.primalVector()), linearized_constraint(kkt.dualVector()), unprojected(kkt.primalVector()),
              unprojected_dual(kkt.primalVector()), beyond_cauchy(kkt.primalVector()),
              multiplier_change(kkt.dualVector()), projection_error(kkt.dualVector()),
              normal_curvature(kkt.primalVector()), tangential_curvature(kkt.primalVector()),
              lagrangian_gradient(kkt.primalVector())
        {
        }

        Vector adjoint, linearized_constraint, unprojected, unprojected_dual, beyond_cauchy, multiplier_change,
            projection_error, normal_curvature, tangential_curvature, lagrangian_gradient;
    };

    // Step acceptance and penalty updates follow ROL's Fletcher augmented-Lagrangian merit function [19].
    class MeritModel
    {
    public:
        explicit MeritModel(KktProblem &kkt);

        double predictReduction(const Vector &x, const Vector &l, const Evaluation &current, CompositeStep &step,
                                MeritWork &work, Evaluation &trial, Vector &l_trial);
        double actualReduction(const Vector &l, const Evaluation &current, const Evaluation &trial,
                               const Vector &l_trial) const;

    private:
        KktProblem &kkt_;
        double penalty_ = 1.0;
        Vector x_trial_;
    };
} // namespace birkhoff
