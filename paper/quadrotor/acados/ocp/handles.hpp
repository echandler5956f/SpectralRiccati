#pragma once

#include <memory>
#include <stdexcept>
#include <string>

extern "C"
{
#include <acados/utils/types.h>
#include <acados_c/ocp_nlp_interface.h>
}

namespace acados_mpc
{
    template <auto Destroy>
    struct Destroyer
    {
        template <typename Handle>
        void operator()(Handle *handle) const noexcept
        {
            Destroy(handle);
        }
    };

    template <typename Handle, auto Destroy>
    using Owned = std::unique_ptr<Handle, Destroyer<Destroy>>;

    // Member declaration order ensures reverse destruction from solver back to plan as required by the Acados C API.
    struct Handles
    {
        Owned<ocp_nlp_plan_t, ocp_nlp_plan_destroy> plan;
        Owned<ocp_nlp_config, ocp_nlp_config_destroy> config;
        Owned<ocp_nlp_dims, ocp_nlp_dims_destroy> dimensions;
        Owned<ocp_nlp_in, ocp_nlp_in_destroy> input;
        Owned<void, ocp_nlp_solver_opts_destroy> options;
        Owned<ocp_nlp_out, ocp_nlp_out_destroy> output;
        Owned<ocp_nlp_out, ocp_nlp_out_destroy> sensitivity;
        Owned<ocp_nlp_solver, ocp_nlp_solver_destroy> solver;
    };

    inline void requireSuccess(int status, const std::string &operation)
    {
        if (status != ACADOS_SUCCESS)
            throw std::runtime_error("acados: " + operation + " failed with status " + std::to_string(status));
    }
} // namespace acados_mpc
