#include "compiler/kernel_compiler.hpp"

#include "sre/runtime/cuda_check.hpp"

#include <cuda_runtime.h>
#include <nvrtc.h>

#include <stdexcept>

namespace sre
{
    namespace
    {
        constexpr const char *kStandardHeaders[] = {"algorithm", "bit",         "cmath",   "concepts",
                                                    "cstddef",   "cstdint",     "cstring", "limits",
                                                    "numeric",   "type_traits", "utility", "cuda_runtime.h"};
        constexpr const char *kStandardHeader = "#include \"sre/rtc/standard_library.hpp\"\n";
        constexpr int kStandardHeaderCount = sizeof(kStandardHeaders) / sizeof(kStandardHeaders[0]);

        void check(nvrtcResult result, const char *call)
        {
            if (result != NVRTC_SUCCESS)
                throw std::runtime_error(std::string("NVRTC: ") + call + ": " + nvrtcGetErrorString(result));
        }

        class Program
        {
        public:
            explicit Program(const std::string &source)
            {
                std::vector<const char *> texts(kStandardHeaderCount, kStandardHeader);
                check(nvrtcCreateProgram(&program_, source.c_str(), "solver.cu", kStandardHeaderCount, texts.data(),
                                         kStandardHeaders),
                      "nvrtcCreateProgram");
            }
            Program(const Program &) = delete;
            Program &operator=(const Program &) = delete;
            ~Program() { nvrtcDestroyProgram(&program_); }

            nvrtcProgram get() const { return program_; }
            std::string log() const
            {
                std::size_t bytes = 0;
                nvrtcGetProgramLogSize(program_, &bytes);
                std::string text(bytes, '\0');
                if (bytes > 0) nvrtcGetProgramLog(program_, text.data());
                return text;
            }

        private:
            nvrtcProgram program_ = nullptr;
        };
    } // namespace

    int runtimeCompilerVersion()
    {
        int major, minor;
        check(nvrtcVersion(&major, &minor), "nvrtcVersion");
        return 100 * major + minor;
    }

    int currentComputeCapability()
    {
        int device, major, minor;
        SRE_CUDA(cudaGetDevice(&device));
        SRE_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        SRE_CUDA(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
        return 10 * major + minor;
    }

    CompiledKernels compileKernels(const std::string &source, const std::vector<std::string> &expressions,
                                   const CompilerTarget &target)
    {
        const Program program(source);
        for (const std::string &expression : expressions)
            check(nvrtcAddNameExpression(program.get(), expression.c_str()), "nvrtcAddNameExpression");
        std::vector<std::string> options{"-std=c++20", "-default-device", "-w",
                                         "-arch=sm_" + std::to_string(target.compute_capability)};
        for (const std::string &directory : target.include_directories) options.push_back("-I" + directory);
        std::vector<const char *> arguments;
        for (const std::string &option : options) arguments.push_back(option.c_str());
        if (nvrtcCompileProgram(program.get(), int(arguments.size()), arguments.data()) != NVRTC_SUCCESS)
            throw std::runtime_error("NVRTC could not compile the solver:\n" + program.log());

        CompiledKernels kernels;
        for (const std::string &expression : expressions)
        {
            const char *symbol;
            check(nvrtcGetLoweredName(program.get(), expression.c_str(), &symbol), "nvrtcGetLoweredName");
            kernels.names.push_back({expression, symbol});
        }
        std::size_t bytes;
        check(nvrtcGetCUBINSize(program.get(), &bytes), "nvrtcGetCUBINSize");
        kernels.image.resize(bytes);
        check(nvrtcGetCUBIN(program.get(), kernels.image.data()), "nvrtcGetCUBIN");
        return kernels;
    }
} // namespace sre
