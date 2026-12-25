#include "tangential_step.hpp"

#include <cmath>
#include <vector>

namespace birkhoff
{
    namespace
    {
        constexpr int MaxIterations = 20;
        constexpr double kRelativeTolerance = 1e-2;
        constexpr double kZeroDecreaseTolerance = 1e-12;

        struct Directions
        {
            std::vector<Vector> directions, curvatures;

            const Vector &append(const ScaledSpaces &spaces, const Vector &projection)
            {
                Vector &p = directions.emplace_back(projection.size());
                copy(projection, p);
                scale(-1.0, p);
                for (std::size_t j = 0; j < curvatures.size(); ++j)
                {
                    const double component =
                        spaces.dotPrimal(p, curvatures[j]) / spaces.dotPrimal(directions[j], curvatures[j]);
                    axpy(-component, directions[j], p);
                }
                return p;
            }
        };

        void moveToRadius(const ScaledSpaces &spaces, const Vector &p, bool ascent, double radius, Vector &t)
        {
            const double a = spaces.dotPrimal(p, p);
            const double b = ascent ? -spaces.dotPrimal(p, t) : spaces.dotPrimal(p, t);
            const double c = spaces.dotPrimal(t, t) - radius * radius;
            // Fused multiply-add in b^2 - a c matches the recorded trust-region boundary rounding.
            axpy((-b + std::sqrt(std::fma(-a, c, b * b))) / a, p, t);
        }
    } // namespace

    TangentialResult TangentialStep::compute(const LinearizedPoint &point, const Vector &x, const Vector &l,
                                             const Vector &g, const Vector &n, double radius, Vector &t, Vector &cauchy,
                                             Vector &projected_gradient)
    {
        const ScaledSpaces &spaces = kkt_.get_spaces();
        // Fresh BLASFEO working vectors per subproblem preserve ROL's memory lifetime and 17-digit KKT
        // reproducibility.
        Vector residual(t.size()), projection(t.size()), previous(t.size()), curvature(t.size());
        setZero(t);
        setZero(cauchy);
        kkt_.applyLagrangianHessian(x, l, n, residual);
        axpy(1.0, g, residual);
        if (spaces.normPrimalDual(residual) == 0.0)
        {
            setZero(projected_gradient);
            return {0, TangentialExit::Converged};
        }

        Directions conjugate;
        ProjectedResiduals projected;
        projected.projection_norms.reserve(MaxIterations + 1);
        const auto keepResidual = [&]
        { spaces.dualToPrimal(residual, projected.residuals.emplace_back(residual.size())); };
        for (int iteration = 1; iteration < MaxIterations; ++iteration)
        {
            if (iteration == 2) copy(t, cauchy);
            kkt_.project(point, residual, projection);
            copy(projection, projected.projections.emplace_back(projection.size()));
            const double projection_norm = spaces.normPrimal(projection);
            projected.projection_norms.push_back(projection_norm);
            if (iteration == 1)
            {
                copy(projection, projected_gradient);
                if (projection_norm == 0.0) return {0, TangentialExit::Converged};
                spaces.primalToDual(projected_gradient, residual);
                keepResidual();
            }
            if (projection_norm / projected.projection_norms.front() < kRelativeTolerance)
                return {iteration - 1, TangentialExit::Converged};
            if (projected.lostOrthogonality(spaces)) return {iteration, TangentialExit::LostOrthogonality};

            const Vector &p = conjugate.append(spaces, projection);
            kkt_.applyLagrangianHessian(x, l, p, curvature);
            Vector &hp = conjugate.curvatures.emplace_back(curvature.size());
            spaces.dualToPrimal(curvature, hp);
            const double php = spaces.dotPrimal(p, hp);
            const double rp = spaces.dotPrimal(p, projected.residuals.back());
            const bool zero_decrease =
                std::abs(rp) < kZeroDecreaseTolerance * spaces.normPrimal(p) * spaces.normPrimalDual(residual);
            if (php > 0.0 && zero_decrease) return {iteration, TangentialExit::ZeroDecrease};

            copy(t, previous);
            if (php > 0.0) axpy(-rp / php, p, t);
            if (php <= 0.0 || spaces.normPrimal(t) >= radius)
            {
                copy(previous, t);
                moveToRadius(spaces, p, !zero_decrease && rp > 0.0, radius, t);
                if (iteration == 1) copy(t, cauchy);
                return {iteration, php <= 0.0 ? TangentialExit::NegativeCurvature : TangentialExit::RadiusReached};
            }
            spaces.primalToDual(hp, curvature);
            axpy(-rp / php, curvature, residual);
            keepResidual();
        }
        return {MaxIterations, TangentialExit::IterationLimit};
    }
} // namespace birkhoff
