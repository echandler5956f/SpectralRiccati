#pragma once

#include "sre/collocation/node_geometry.hpp"
#include "sre/lattice/view_stencil.cuh"
#include "sre/runtime/cuda_check.hpp"
#include "sre/runtime/device_buffer.hpp"
#include "sre/runtime/launch.hpp"

#include <cuda_runtime.h>

#include <cstddef>

namespace sre
{
    class ViewStencils
    {
    public:
        ViewStencils(const void *kernel, NodeGeometry geometry, int rho)
            : first_(geometry.stages + 1), weights_(std::size_t(rho) * stencilWidth(rho) * first_.size())
        {
            int views = geometry.stages + 1, *first = first_.data();
            double *weights = weights_.data();
            cudaLaunchConfig_t config = {};
            config.gridDim = dim3(blocksFor(views));
            config.blockDim = dim3(kThreadsPerBlock);
            void *arguments[] = {&geometry, &views, &first, &weights};
            SRE_CUDA(cudaLaunchKernelExC(&config, kernel, arguments));
            SRE_CUDA(cudaDeviceSynchronize());
        }

        const int *get_first() const { return first_.data(); }
        const double *get_weights() const { return weights_.data(); }

    private:
        DeviceBuffer<int> first_;
        DeviceBuffer<double> weights_;
    };
} // namespace sre
