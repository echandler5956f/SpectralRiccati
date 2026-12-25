#pragma once

#include "compiler/kernel_cache.hpp"
#include "compiler/kernel_compiler.hpp"

#include <cuda_runtime.h>

#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace sre
{
    using CompilationNotice = std::function<void()>;

    class KernelLibrary
    {
    public:
        KernelLibrary(std::string source, const CompilerTarget &target, const std::filesystem::path &cache_root,
                      CompilationNotice notice);
        KernelLibrary(const KernelLibrary &) = delete;
        KernelLibrary &operator=(const KernelLibrary &) = delete;
        ~KernelLibrary();

        void require(const std::vector<std::string> &expressions);
        const void *get(const std::string &expression) const { return kernels_.at(expression); }

    private:
        void load(const CompiledKernels &kernels);

        std::string source_;
        CompilerTarget target_;
        KernelCache cache_;
        CompilationNotice notice_;
        std::vector<cudaLibrary_t> libraries_;
        std::map<std::string, const void *> kernels_;
    };
} // namespace sre
