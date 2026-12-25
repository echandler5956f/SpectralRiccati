namespace sre
{
    // Model defines a damped pendulum with exact Lagrangian Hessians and control-cost weight scaled by parameter p.
    struct Model
    {
        static constexpr int State = 2, Control = 1, Parameters = 1;

        SRE_HD static void linearize(const double *x, const double *u, const double *costate, const double *p,
                                     const StageArrays<2, 1> &stage)
        {
            evaluate(x, u, p, stage.dynamics, stage.control_gradient[0]);
            const double jacobian[4] = {0.0, 1.0, cos(x[0]), -0.15};
            for (int e = 0; e < 4; ++e) stage.state_jacobian[e] = jacobian[e];
            stage.control_jacobian[0] = 0.0;
            stage.control_jacobian[1] = 1.0;
            stage.state_hessian[0] = 2.0 * cos(x[0]) - costate[1] * sin(x[0]);
            stage.state_hessian[1] = stage.state_hessian[2] = 0.0;
            stage.state_hessian[3] = 4.0;
            stage.control_hessian[0] = 0.16 * p[0];
            stage.cross_hessian[0] = stage.cross_hessian[1] = 0.0;
            stage.state_gradient[0] = 2.0 * sin(x[0]);
            stage.state_gradient[1] = 4.0 * x[1];
            stage.control_gradient[0] = 0.16 * p[0] * u[0];
        }

        SRE_HD static void terminal(const double *x, const double *, const TerminalArrays<2> &terminal)
        {
            for (int e = 0; e < 4; ++e) terminal.hessian[e] = e % 3 == 0 ? 10.0 : 0.0;
            for (int e = 0; e < 2; ++e) terminal.gradient[e] = 10.0 * x[e];
        }

        template <class Real>
        SRE_HD static void evaluate(const Real *x, const Real *u, const Real *p, Real *dynamics, Real &cost)
        {
            dynamics[0] = x[1];
            dynamics[1] = sin(x[0]) - Real(0.15) * x[1] + u[0];
            cost = Real(2.0) * (Real(1.0) - cos(x[0])) + Real(2.0) * x[1] * x[1] + Real(0.08) * p[0] * u[0] * u[0];
        }

        template <class Real>
        SRE_HD static void terminalCost(const Real *x, const Real *, Real &cost)
        {
            cost = Real(5.0) * (x[0] * x[0] + x[1] * x[1]);
        }
    };
    using Problem = PointwiseProblem<Model>;
} // namespace sre
