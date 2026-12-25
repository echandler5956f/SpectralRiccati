#pragma once

#include <Eigen/Core>

#include <cstddef>

extern "C"
{
#include <acados/utils/external_function_generic.h>
#include <blasfeo_d_aux.h>
}

namespace acados_mpc
{
    // Acados caches raw external_function_generic pointers internally, so owning callback objects must remain at
    // stable addresses for the lifetime of the solver.
    struct ExternalFunction
    {
        external_function_generic api{};
        void *owner = nullptr;

        ExternalFunction(void (*evaluate)(void *, ext_fun_arg_t *, void **, ext_fun_arg_t *, void **), void *owner)
            : owner(owner)
        {
            api.evaluate = evaluate;
            api.get_external_workspace_requirement = [](void *) -> std::size_t { return 0; };
            api.set_external_workspace = [](void *, void *) {};
        }
    };

    template <typename Owner>
    const Owner &ownerOf(void *function)
    {
        return *static_cast<const Owner *>(reinterpret_cast<ExternalFunction *>(function)->owner);
    }

    template <typename Vector>
    Vector readSlice(void *input, int size = Vector::RowsAtCompileTime)
    {
        Vector value = Vector::Zero();
        const auto *slice = static_cast<blasfeo_dvec_args *>(input);
        for (int index = 0; index < size; ++index) value(index) = BLASFEO_DVECEL(slice->x, slice->xi + index);
        return value;
    }
} // namespace acados_mpc
