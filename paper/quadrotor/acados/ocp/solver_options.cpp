#include "solver_options.hpp"

#include <string>

extern "C"
{
#include <acados/sim/sim_collocation_utils.h>
}

namespace acados_mpc
{
    void planSolver(ocp_nlp_plan_t &plan, int intervals)
    {
        plan.nlp_solver = SQP_RTI;
        plan.ocp_qp_solver_plan.qp_solver = FULL_CONDENSING_HPIPM;
        plan.regularization = NO_REGULARIZE;
        plan.globalization = FIXED_STEP;
        for (int stage = 0; stage <= intervals; ++stage)
        {
            plan.nlp_cost[stage] = NONLINEAR_LS;
            plan.nlp_constraints[stage] = BGH;
        }
        for (int stage = 0; stage < intervals; ++stage)
        {
            plan.nlp_dynamics[stage] = CONTINUOUS_MODEL;
            plan.sim_solver_plan[stage].sim_solver = IRK;
        }
    }

    void setSolverOptions(const Handles &acados, int intervals)
    {
        const auto set = [&acados](const char *field, auto value)
        { ocp_nlp_solver_opts_set(acados.config.get(), acados.options.get(), field, &value); };
        set("exact_hess", 0);
        set("fixed_hess", 0);
        std::string hpipm_mode = "SPEED";
        ocp_nlp_solver_opts_set(acados.config.get(), acados.options.get(), "qp_hpipm_mode", hpipm_mode.data());
        set("qp_iter_max", 50);
        set("qp_warm_start", 0);
        set("qp_t0_init", 2);
        set("ext_qp_res", 0);
        set("as_rti_iter", 1);
        set("as_rti_level", 4);
        set("levenberg_marquardt", 0.0);
        set("num_threads", 1);
        set("globalization_fixed_step_length", 1.0);
        set("globalization_full_step_dual", 0);
        set("tol_stat", 1e-4);
        set("tol_eq", 1e-4);
        set("tol_ineq", 1e-4);
        set("tol_comp", 1e-4);
        set("print_level", 0);
        for (int stage = 0; stage < intervals; ++stage)
        {
            const auto set_integrator = [&](const char *field, auto value)
            { ocp_nlp_solver_opts_set_at_stage(acados.config.get(), acados.options.get(), stage, field, &value); };
            set_integrator("dynamics_num_stages", 4);
            set_integrator("dynamics_num_steps", 1);
            set_integrator("dynamics_collocation_type", GAUSS_LEGENDRE);
            set_integrator("dynamics_newton_iter", 2);
            set_integrator("dynamics_newton_tol", 0.0);
            set_integrator("dynamics_jac_reuse", false);
        }
    }
} // namespace acados_mpc
