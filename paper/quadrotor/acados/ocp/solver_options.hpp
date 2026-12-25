#pragma once

#include "handles.hpp"

namespace acados_mpc
{
    void planSolver(ocp_nlp_plan_t &plan, int intervals);

    void setSolverOptions(const Handles &acados, int intervals);
} // namespace acados_mpc
