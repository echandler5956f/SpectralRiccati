#include "cpu/cpu_solver.hpp"

#include <dlfcn.h>

#include <cstring>
#include <stdexcept>

namespace sre
{
    CpuSolver::CpuSolver(const std::string &library, const ProblemSizes &sizes, const SolverOptions &options,
                         const SqpSettings &settings, int threads)
        : library_(dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL)), legendre_(sizes.stages, options.view_modes)
    {
        if (!library_) throw std::runtime_error(dlerror());
        using Exported = const cpu::CpuSolverInterface *();
        auto *exported = reinterpret_cast<Exported *>(dlsym(library_.get(), cpu::kCpuSolverSymbol));
        if (!exported) throw std::runtime_error(library + " holds no solver");
        interface_ = exported();
        char message[512] = "";
        solver_ = interface_->create({legendre_.geometry(), legendre_.tables(), sizes.batch, threads, settings},
                                     message, sizeof(message));
        if (!solver_) throw std::invalid_argument(message);
    }

    CpuSolver::~CpuSolver() { interface_->destroy(solver_); }

    void CpuSolver::CloseLibrary::operator()(void *library) const { dlclose(library); }

    void CpuSolver::run() { interface_->run(solver_); }

    const SolverFields &CpuSolver::get_fields() const { return *interface_->fields(solver_); }

    void CpuSolver::read(const SolverField &field, void *host) const
    {
        std::memcpy(host, field.data, fieldBytes(field));
    }

    void CpuSolver::write(const SolverField &field, const void *values)
    {
        std::memcpy(field.data, values, fieldBytes(field));
    }
} // namespace sre
