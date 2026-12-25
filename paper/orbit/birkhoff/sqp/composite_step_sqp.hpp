#pragma once

#include "iteration_history.hpp"
#include "merit_model.hpp"
#include "quasinormal_step.hpp"
#include "tangential_step.hpp"

#include <chrono>
#include <cstdio>
#include <vector>

namespace birkhoff
{
    struct CompositeStepSettings
    {
        double initial_radius = 1e2;
        double gradient_tolerance = 1e-6;
        double constraint_tolerance = 1e-6;
        double step_tolerance = 1e-12;
        int max_iterations = 100;
    };

    enum class CompositeStepStatus
    {
        Converged,
        StepTolerance,
        MaxIterations
    };

    // Fletcher composite-step trust-region SQP reproduces Trilinos ROL on the Birkhoff orbital transfer [19].
    // Inner products, dual pairings, multiplier updates, and iterative null-space projections follow
    // Heinkenschloss and Ridzal.
    class CompositeStepSqp
    {
    public:
        CompositeStepSqp(OrbitTransfer &transfer, AugmentedSolver &solver, const CompositeStepSettings &settings,
                         std::FILE *log);

        CompositeStepStatus run(Vector &x, Vector &l);

        const std::vector<IterationRecord> &get_history() const { return history_; }

    private:
        void updateOptimality(const Vector &x, Vector &l);
        void computeStep(const Vector &x, const Vector &l);
        double findTrial(const Vector &x, const Vector &l);
        bool updateRadius(double actual, double predicted, Vector &x);
        void record(bool accepted, double step_norm);

        KktProblem kkt_;
        CompositeStepSettings settings_;
        std::FILE *log_;
        QuasinormalStep quasinormal_;
        TangentialStep tangential_;
        MeritModel merit_;

        double radius_;
        Evaluation current_, trial_;
        CompositeStep step_;
        Vector l_trial_, lagrangian_gradient_;
        TangentialResult tangential_result_{0, TangentialExit::Converged};
        double constraint_norm_ = 0.0, gradient_norm_ = 0.0;
        double step_norm_ = 0.0, normal_norm_ = 0.0, tangential_norm_ = 0.0;

        std::chrono::steady_clock::time_point start_;
        std::vector<IterationRecord> history_;
    };
} // namespace birkhoff
