#pragma once

#include "../grid/birkhoff_operator.hpp"
#include "../linalg/scaled_spaces.hpp"
#include "../transfer/linearization.hpp"
#include "device_linearization.hpp"
#include "device_memory.hpp"
#include "krylov_statistics.hpp"

#include <memory>

namespace birkhoff
{
    // Right-preconditioned GPU GMRES solves ROL's augmented KKT system on X* x C [19].
    // The SimOpt preconditioner pairs D_X^-1 on primal blocks with forward and adjoint FastLinSol state solves
    // inside J_s^-T D_s J_s^-1.
    class AugmentedSolver
    {
    public:
        AugmentedSolver(const BirkhoffOperator &op, const ScaledSpaces &spaces, const KrylovSettings &augmented = {},
                        const KrylovSettings &state = {});
        ~AugmentedSolver();

        DeviceLinearization makeLinearization() const;
        void upload(const Linearization &lin, DeviceLinearization &device_lin);

        KrylovResult solve(const DeviceLinearization &lin, const Vector &b1, const Vector &b2, Vector &v1, Vector &v2);

        double get_relative_tolerance() const;
        const KrylovStatistics &get_statistics() const;
        const KrylovStatistics &get_state_statistics() const;
        const DeviceMemory &get_memory() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
} // namespace birkhoff
