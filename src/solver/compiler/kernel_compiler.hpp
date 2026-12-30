#pragma once

#include <string>
#include <vector>

namespace sre
{
    struct NamedKernel
    {
        std::string expression, symbol;
    };

    struct CompiledKernels
    {
        std::vector<NamedKernel> names;
        std::string image;
    };

    struct CompilerTarget
    {
        std::vector<std::string> include_directories;
        int compute_capability;
    };

    int runtimeCompilerVersion();
    int currentComputeCapability();

    // compileKernels hands generated C++20 device source to NVRTC, asks it to instantiate each kernel template in
    // expressions, and returns their mangled symbol names alongside the compiled binary image.
    CompiledKernels compileKernels(const std::string &source, const std::vector<std::string> &expressions,
                                   const CompilerTarget &target);
} // namespace sre
