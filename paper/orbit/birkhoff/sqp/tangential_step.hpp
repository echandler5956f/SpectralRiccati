#pragma once

#include "kkt_problem.hpp"
#include "projected_residuals.hpp"

namespace birkhoff
{
    enum class TangentialExit
    {
        Converged = 0,
        IterationLimit = 1,
        NegativeCurvature = 2,
        RadiusReached = 3,
        LostOrthogonality = 4,
        ZeroDecrease = 5
    };

    struct TangentialResult
    {
        int iterations;
        TangentialExit exit;
    };

    // Projected Steihaug-Toint conjugate gradients minimize the quadratic Lagrangian model over the linearized
    // constraint null space within the trust region [19]. Iterative GPU null-space projections lose exact
    // conjugacy, so search directions re-orthogonalize explicitly in the reduced Hessian inner product.
    class TangentialStep
    {
    public:
        explicit TangentialStep(KktProblem &kkt) : kkt_(kkt) {}

        TangentialResult compute(const LinearizedPoint &point, const Vector &x, const Vector &l, const Vector &g,
                                 const Vector &n, double radius, Vector &t, Vector &cauchy, Vector &projected_gradient);

    private:
        KktProblem &kkt_;
    };
} // namespace birkhoff
