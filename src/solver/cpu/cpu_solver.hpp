#pragma once

#include "solver.hpp"

#include "sre/cpu/program/solver_interface.hpp"
#include "sre/legendre/host_legendre.hpp"
#include "sre/recording/solver_fields.hpp"
#include "sre/sqp/sqp_settings.hpp"

#include <memory>
#include <string>

namespace sre
{
    // CpuSolver opens the shared library compiled for a problem on the CPU, pairs it with HostLegendre quadrature
    // tables, and drives it through the plain C table CpuSolverInterface.
    class CpuSolver final : public Solver
    {
    public:
        CpuSolver(const std::string &library, const ProblemSizes &sizes, const SolverOptions &options,
                  const SqpSettings &settings, int threads);
        ~CpuSolver() override;
        CpuSolver(const CpuSolver &) = delete;
        CpuSolver &operator=(const CpuSolver &) = delete;

        void run() override;
        const SolverFields &get_fields() const override;
        bool onGpu() const override { return false; }
        void read(const SolverField &field, void *host) const override;
        void write(const SolverField &field, const void *values) override;

    private:
        struct CloseLibrary
        {
            void operator()(void *library) const;
        };

        std::unique_ptr<void, CloseLibrary> library_;
        const cpu::CpuSolverInterface *interface_ = nullptr;
        HostLegendre legendre_;
        void *solver_ = nullptr;
    };
} // namespace sre
