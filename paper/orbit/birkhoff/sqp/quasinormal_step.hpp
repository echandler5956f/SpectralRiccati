#pragma once

#include "kkt_problem.hpp"

namespace birkhoff
{
    // A Powell dogleg step reduces linearized feasibility ||J n + c||_C^2 within the quasi-normal trust region [19].
    class QuasinormalStep
    {
    public:
        explicit QuasinormalStep(KktProblem &kkt);

        void compute(const LinearizedPoint &point, const Vector &c, double radius, Vector &n);

    private:
        KktProblem &kkt_;
        Vector cauchy_, cauchy_dual_, correction_;
        Vector residual_, dual_work_;
    };
} // namespace birkhoff
