#pragma once

#include "compiler/kernel_compiler.hpp"
#include "compiler/kernel_library.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace sre
{
    // ProblemSource separates dimension-only sre::Model declarations from problem-specific callback definitions.
    struct ProblemSource
    {
        std::string declaration, definition;
    };

    // Solver phases that never invoke sre::Model depend only on declaration, so problems sharing dimensions reuse
    // one cached KernelLibrary.
    class ProblemKernels
    {
    public:
        ProblemKernels(const ProblemSource &problem, const CompilerTarget &target,
                       const std::filesystem::path &cache_root, const CompilationNotice &notice = {});

        void require(const std::vector<std::string> &expressions);
        const void *get(const std::string &expression) const;

    private:
        KernelLibrary size_kernels_, model_kernels_;
    };
} // namespace sre
