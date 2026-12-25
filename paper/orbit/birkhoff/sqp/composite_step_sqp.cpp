#include "composite_step_sqp.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace birkhoff
{
    namespace
    {
        constexpr double kQuasinormalFraction = 0.8;
        constexpr double kAcceptanceRatio = 1e-8;
        constexpr double kMaxTangentialToStep = 2.0;
        constexpr int MaxTrials = 10;
        constexpr double kNegligibleReduction = 1e-12;
    } // namespace

    CompositeStepSqp::CompositeStepSqp(OrbitTransfer &transfer, AugmentedSolver &solver,
                                       const CompositeStepSettings &settings, std::FILE *log)
        : kkt_(transfer, solver), settings_(settings), log_(log), quasinormal_(kkt_), tangential_(kkt_), merit_(kkt_),
          radius_(settings.initial_radius), current_(kkt_), trial_(kkt_), step_(kkt_), l_trial_(kkt_.dualVector()),
          lagrangian_gradient_(kkt_.primalVector())
    {
    }

    CompositeStepStatus CompositeStepSqp::run(Vector &x, Vector &l)
    {
        start_ = std::chrono::steady_clock::now();
        printHeader(log_);
        kkt_.linearize(x, current_.point);
        updateOptimality(x, l);
        record(false, 0.0);
        while (!(gradient_norm_ <= settings_.gradient_tolerance && constraint_norm_ <= settings_.constraint_tolerance))
        {
            if (history_.size() > 1 && step_norm_ <= settings_.step_tolerance)
                return CompositeStepStatus::StepTolerance;
            if (int(history_.size()) > settings_.max_iterations) return CompositeStepStatus::MaxIterations;
            const double predicted = findTrial(x, l);
            const double actual = merit_.actualReduction(l, current_, trial_, l_trial_);
            step_norm_ = kkt_.get_spaces().normPrimal(step_.total);
            normal_norm_ = kkt_.get_spaces().normPrimal(step_.normal);
            tangential_norm_ = kkt_.get_spaces().normPrimal(step_.tangential);
            const bool accepted = updateRadius(actual, predicted, x);
            updateOptimality(x, l);
            record(accepted, step_norm_);
        }
        return CompositeStepStatus::Converged;
    }

    void CompositeStepSqp::updateOptimality(const Vector &x, Vector &l)
    {
        current_.evaluate(kkt_, x);
        kkt_.updateMultiplier(current_.point, current_.gradient, l);
        kkt_.lagrangianGradient(current_.point, l, current_.gradient, lagrangian_gradient_);
        gradient_norm_ = kkt_.get_spaces().normPrimalDual(lagrangian_gradient_);
        constraint_norm_ = kkt_.get_spaces().normConstraint(current_.constraint);
    }

    void CompositeStepSqp::computeStep(const Vector &x, const Vector &l)
    {
        quasinormal_.compute(current_.point, current_.constraint, kQuasinormalFraction * radius_, step_.normal);
        tangential_result_ = tangential_.compute(current_.point, x, l, lagrangian_gradient_, step_.normal, radius_,
                                                 step_.tangential, step_.cauchy, step_.projected_gradient);
    }

    double CompositeStepSqp::findTrial(const Vector &x, const Vector &l)
    {
        const ScaledSpaces &spaces = kkt_.get_spaces();
        computeStep(x, l);
        MeritWork work(kkt_);
        double predicted = 0.0;
        for (int trial = 0; trial < MaxTrials; ++trial)
        {
            const double tangential_norm = spaces.normPrimal(step_.tangential);
            copy(step_.cauchy, work.beyond_cauchy);
            axpy(-1.0, step_.tangential, work.beyond_cauchy);
            const bool beyond_cauchy = spaces.normPrimal(work.beyond_cauchy) > 0.0;
            predicted = merit_.predictReduction(x, l, current_, step_, work, trial_, l_trial_);
            if (tangential_norm / spaces.normPrimal(step_.total) < kMaxTangentialToStep) break;
            if (beyond_cauchy) copy(step_.cauchy, step_.tangential);
            else computeStep(x, l);
        }
        return predicted;
    }

    bool CompositeStepSqp::updateRadius(double actual, double predicted, Vector &x)
    {
        const bool negligible = std::abs(actual) < kNegligibleReduction && std::abs(predicted) < kNegligibleReduction;
        const double ratio = negligible ? 1.0 : actual / predicted;
        if (!(ratio >= kAcceptanceRatio))
        {
            radius_ = 0.5 * std::max(normal_norm_, tangential_norm_);
            return false;
        }
        axpy(1.0, step_.total, x);
        if (ratio >= 0.9) radius_ = std::max(7.0 * step_norm_, radius_);
        else if (ratio >= 0.8) radius_ = std::max(2.0 * step_norm_, radius_);
        std::swap(current_.point, trial_.point);
        return true;
    }

    void CompositeStepSqp::record(bool accepted, double step_norm)
    {
        const KrylovStatistics &solves = kkt_.get_solver().get_statistics();
        history_.push_back({int(history_.size()), current_.value, constraint_norm_, gradient_norm_, step_norm, radius_,
                            normal_norm_, tangential_norm_, tangential_result_, accepted, solves.calls,
                            solves.iterations,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count()});
        printRow(log_, history_.back());
    }
} // namespace birkhoff
