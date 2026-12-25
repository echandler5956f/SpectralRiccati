#include "sampled_window.hpp"

#include "sre/legendre/gauss_legendre_rule.hpp"
#include "sre/runtime/cuda_check.hpp"

#include <cstddef>

namespace sre::quadrotor
{
    SampledWindow::SampledWindow(int stages) : stages_(stages), nodes_(stages)
    {
        const GaussLegendreRule rule(stages);
        SRE_CUDA(cudaMemcpy(nodes_.data(), rule.get_nodes(), stages * sizeof(double), cudaMemcpyDeviceToHost));
        SRE_CUDA(
            cudaMallocHost(&pinned_, (std::size_t(StateSize + ControlSize) * stages + StateSize) * sizeof(double)));
    }

    SampledWindow::~SampledWindow() { cudaFreeHost(pinned_); }

    void SampledWindow::set(int i, const double *x, const double *u)
    {
        const std::size_t s = stages_;
        double *controls = pinned_ + StateSize * s;
        for (int c = 0; c < StateSize; ++c) pinned_[c * s + i] = x[c];
        for (int c = 0; c < ControlSize; ++c) controls[c * s + i] = u[c];
    }

    void SampledWindow::setBoundary(const double *x)
    {
        double *boundary = pinned_ + (StateSize + ControlSize) * std::size_t(stages_);
        for (int c = 0; c < StateSize; ++c) boundary[c] = x[c];
    }

    void SampledWindow::record(const ReferenceTargets &t, cudaStream_t stream) const
    {
        const std::size_t s = stages_;
        SRE_CUDA(cudaMemcpyAsync(t.states, pinned_, StateSize * s * sizeof(double), cudaMemcpyHostToDevice, stream));
        SRE_CUDA(cudaMemcpyAsync(t.controls, pinned_ + StateSize * s, ControlSize * s * sizeof(double),
                                 cudaMemcpyHostToDevice, stream));
        SRE_CUDA(cudaMemcpyAsync(t.boundary, pinned_ + (StateSize + ControlSize) * s, StateSize * sizeof(double),
                                 cudaMemcpyHostToDevice, stream));
    }
} // namespace sre::quadrotor
