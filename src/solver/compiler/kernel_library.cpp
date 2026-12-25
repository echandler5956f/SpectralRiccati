#include "compiler/kernel_library.hpp"

#include "sre/runtime/cuda_check.hpp"

#include <algorithm>
#include <future>
#include <thread>
#include <utility>

namespace sre
{
    namespace
    {
        // Grouping at least four kernel instantiations per NVRTC translation unit amortizes header parsing across
        // parallel compile threads.
        constexpr std::size_t kKernelsPerProgram = 4;

        std::vector<std::vector<std::string>> programs(const std::vector<std::string> &expressions)
        {
            const std::size_t threads = std::max(1u, std::thread::hardware_concurrency() / 2),
                              count =
                                  std::min(threads, (expressions.size() + kKernelsPerProgram - 1) / kKernelsPerProgram);
            std::vector<std::vector<std::string>> parts(count);
            for (std::size_t k = 0; k < expressions.size(); ++k) parts[k % count].push_back(expressions[k]);
            return parts;
        }
    } // namespace

    KernelLibrary::KernelLibrary(std::string source, const CompilerTarget &target,
                                 const std::filesystem::path &cache_root, CompilationNotice notice)
        : source_(std::move(source)), target_(target), cache_(cache_root, source_, target), notice_(std::move(notice))
    {
        for (const CompiledKernels &kernels : cache_.load()) load(kernels);
    }

    KernelLibrary::~KernelLibrary()
    {
        for (cudaLibrary_t library : libraries_) cudaLibraryUnload(library);
    }

    void KernelLibrary::require(const std::vector<std::string> &expressions)
    {
        std::vector<std::string> missing;
        for (const std::string &expression : expressions)
            if (!kernels_.contains(expression)) missing.push_back(expression);
        std::sort(missing.begin(), missing.end());
        missing.erase(std::unique(missing.begin(), missing.end()), missing.end());
        if (!missing.empty() && notice_) notice_();

        std::vector<std::future<CompiledKernels>> compilations;
        for (std::vector<std::string> &part : programs(missing))
            compilations.push_back(std::async(std::launch::async, [this, part = std::move(part)]
                                              { return compileKernels(source_, part, target_); }));
        for (std::future<CompiledKernels> &compilation : compilations)
        {
            const CompiledKernels kernels = compilation.get();
            cache_.store(kernels);
            load(kernels);
        }
    }

    void KernelLibrary::load(const CompiledKernels &kernels)
    {
        cudaLibrary_t library;
        SRE_CUDA(cudaLibraryLoadData(&library, kernels.image.data(), nullptr, nullptr, 0, nullptr, nullptr, 0));
        libraries_.push_back(library);
        for (const NamedKernel &kernel : kernels.names)
        {
            cudaKernel_t handle;
            SRE_CUDA(cudaLibraryGetKernel(&handle, library, kernel.symbol.c_str()));
            kernels_[kernel.expression] = handle;
        }
    }
} // namespace sre
