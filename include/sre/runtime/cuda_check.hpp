#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace sre
{
    inline void checkCuda(cudaError_t status, const char *expression, const char *file, int line)
    {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + expression + ": " +
                                     cudaGetErrorString(status));
    }
} // namespace sre

#define SRE_CUDA(expression) ::sre::checkCuda((expression), #expression, __FILE__, __LINE__)
