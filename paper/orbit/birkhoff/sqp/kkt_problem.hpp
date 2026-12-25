#pragma once

#include "../kkt/augmented_solver.hpp"
#include "../transfer/orbit_transfer.hpp"

namespace birkhoff
{
    struct LinearizedPoint
    {
        Linearization host;
        DeviceLinearization device;
    };

    class KktProblem
    {
    public:
        KktProblem(OrbitTransfer &transfer, AugmentedSolver &solver);

        const ScaledSpaces &get_spaces() const { return transfer_.get_spaces(); }
        const OrbitObjective &get_objective() const { return transfer_.get_objective(); }
        OrbitConstraint &get_constraint() { return transfer_.get_constraint(); }
        const AugmentedSolver &get_solver() const { return solver_; }
        Vector primalVector() const { return Vector(transfer_.get_layout().primalSize()); }
        Vector dualVector() const { return Vector(transfer_.get_layout().dualSize()); }

        LinearizedPoint makePoint() const;
        void linearize(const Vector &x, LinearizedPoint &point);

        void lagrangianGradient(const LinearizedPoint &point, const Vector &l, const Vector &gf, Vector &g);
        void applyLagrangianHessian(const Vector &x, const Vector &l, const Vector &v, Vector &hv);

        void solve(const LinearizedPoint &point, const Vector &b1, const Vector &b2, Vector &v1, Vector &v2);
        void project(const LinearizedPoint &point, const Vector &b, Vector &v);
        void updateMultiplier(const LinearizedPoint &point, const Vector &gf, Vector &l);

    private:
        OrbitTransfer &transfer_;
        AugmentedSolver &solver_;
        Vector dual_zero_, primal_work_, primal_solution_, dual_solution_;
    };
} // namespace birkhoff
