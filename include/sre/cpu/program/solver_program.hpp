#pragma once

#include "sre/cpu/program/solver_interface.hpp"
#include "sre/cpu/runtime/host_arrays.hpp"
#include "sre/cpu/sqp/cpu_newton_sqp.hpp"
#include "sre/problem/pointwise_problem.cuh"
#include "sre/recording/list_fields.hpp"

#include <cstddef>
#include <cstdio>
#include <exception>

namespace sre::cpu
{
    // CpuSolverProgram hides a problem's CpuNewtonSqp instance behind the plain C table CpuSolverInterface, so a
    // shared library compiled at runtime by the user's C++ compiler can load into Python even if their C++ standard
    // libraries differ.
    template <class P, int Rho, int Depth, class LatticeReal, class K>
    class CpuSolverProgram
    {
    public:
        static const CpuSolverInterface *exported()
        {
            static constexpr CpuSolverInterface kInterface{&create, &destroy, &run, &fields};
            return &kInterface;
        }

    private:
        struct Parameters
        {
            int stages;
            double *stage, *terminal;

            template <class Visit>
            void forEachArray(Visit &&visit)
            {
                visit(stage, long(P::Parameters) * stages);
                visit(terminal, long(P::Parameters));
            }
        };

        explicit CpuSolverProgram(const CpuSolverInputs &in)
            : parameters_(Parameters{in.geometry.stages}, in.batch),
              sqp_(in.geometry, in.tables, in.batch, in.settings, problemParameters(), in.threads)
        {
            listFields<P>(fields_, in.batch, in.geometry, problemParameters(), sqp_.get_control(), sqp_.get_storage(),
                          sqp_.get_chart());
        }

        ProblemParameters problemParameters() const
        {
            const Parameters &p = parameters_.get_arrays();
            return {p.stages, p.stage, p.terminal};
        }

        static void *create(const CpuSolverInputs &inputs, char *message, std::size_t message_bytes)
        {
            try
            {
                return new CpuSolverProgram(inputs);
            }
            catch (const std::exception &error)
            {
                std::snprintf(message, message_bytes, "%s", error.what());
                return nullptr;
            }
        }
        static void destroy(void *solver) { delete static_cast<CpuSolverProgram *>(solver); }
        static void run(void *solver) { static_cast<CpuSolverProgram *>(solver)->sqp_.run(); }
        static const SolverFields *fields(const void *solver)
        {
            return &static_cast<const CpuSolverProgram *>(solver)->fields_;
        }

        HostArrays<Parameters> parameters_;
        CpuNewtonSqp<P, Rho, Depth, LatticeReal, K> sqp_;
        SolverFields fields_{};
    };
} // namespace sre::cpu

#define SRE_EXPORT_CPU_SOLVER(...)                                                                                     \
    extern "C" [[gnu::visibility("default")]] const sre::cpu::CpuSolverInterface *sreCpuSolver()                       \
    {                                                                                                                  \
        return sre::cpu::CpuSolverProgram<__VA_ARGS__>::exported();                                                    \
    }
