#include "kkt_problem.hpp"

namespace birkhoff
{
    KktProblem::KktProblem(OrbitTransfer &transfer, AugmentedSolver &solver)
        : transfer_(transfer), solver_(solver), dual_zero_(dualVector()), primal_work_(primalVector()),
          primal_solution_(primalVector()), dual_solution_(dualVector())
    {
        setZero(dual_zero_);
    }

    LinearizedPoint KktProblem::makePoint() const
    {
        return {Linearization(transfer_.get_layout().num_nodes), solver_.makeLinearization()};
    }

    void KktProblem::linearize(const Vector &x, LinearizedPoint &point)
    {
        get_constraint().linearize(x, point.host);
        solver_.upload(point.host, point.device);
    }

    void KktProblem::lagrangianGradient(const LinearizedPoint &point, const Vector &l, const Vector &gf, Vector &g)
    {
        get_constraint().applyAdjointJacobian(point.host, l, primal_work_);
        copy(gf, g);
        axpy(1.0, primal_work_, g);
    }

    void KktProblem::applyLagrangianHessian(const Vector &x, const Vector &l, const Vector &v, Vector &hv)
    {
        get_objective().applyHessian(x, v, hv);
        get_constraint().applyAdjointHessian(x, l, v, primal_work_);
        axpy(1.0, primal_work_, hv);
    }

    void KktProblem::solve(const LinearizedPoint &point, const Vector &b1, const Vector &b2, Vector &v1, Vector &v2)
    {
        solver_.solve(point.device, b1, b2, v1, v2);
    }

    void KktProblem::project(const LinearizedPoint &point, const Vector &b, Vector &v)
    {
        solve(point, b, dual_zero_, v, dual_solution_);
    }

    void KktProblem::updateMultiplier(const LinearizedPoint &point, const Vector &gf, Vector &l)
    {
        get_constraint().applyAdjointJacobian(point.host, l, primal_work_);
        axpy(1.0, gf, primal_work_);
        scale(-1.0, primal_work_);
        solve(point, primal_work_, dual_zero_, primal_solution_, dual_solution_);
        axpy(1.0, dual_solution_, l);
    }
} // namespace birkhoff
