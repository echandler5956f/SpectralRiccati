#pragma once

#include "window_reference.hpp"

#include <vector>

namespace sre::quadrotor
{
    // SampledWindow stages host-generated reference trajectories in pinned memory for asynchronous transfer inside the
    // captured RTI graph.
    class SampledWindow final : public WindowReference
    {
    public:
        explicit SampledWindow(int stages);
        ~SampledWindow() override;
        SampledWindow(const SampledWindow &) = delete;
        SampledWindow &operator=(const SampledWindow &) = delete;

        const std::vector<double> &get_nodes() const { return nodes_; }
        void set(int i, const double *x, const double *u);
        void setBoundary(const double *x);
        void record(const ReferenceTargets &targets, cudaStream_t stream) const override;

    private:
        int stages_;
        std::vector<double> nodes_;
        double *pinned_ = nullptr;
    };
} // namespace sre::quadrotor
