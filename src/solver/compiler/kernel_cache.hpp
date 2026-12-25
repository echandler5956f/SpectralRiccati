#pragma once

#include "compiler/kernel_compiler.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace sre
{
    // Each cache directory hashes the model source, library headers, GPU compute capability, and NVRTC version so
    // edits or hardware changes never load stale binaries.
    class KernelCache
    {
    public:
        KernelCache(const std::filesystem::path &root, const std::string &source, const CompilerTarget &target);

        std::vector<CompiledKernels> load() const;
        void store(const CompiledKernels &kernels) const;

    private:
        std::filesystem::path folder_;
    };
} // namespace sre
