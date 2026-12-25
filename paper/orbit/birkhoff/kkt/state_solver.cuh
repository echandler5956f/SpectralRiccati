#pragma once

#include "device_operator.cuh"
#include "gmres.cuh"
#include "node_block_kernels.cuh"
#include "substitution.cuh"

#include <chrono>

namespace birkhoff
{
    // Inner FastLinSol [19] iterations solve the linearized state system with GMRES right-preconditioned by
    // trapezoidal Birkhoff substitution.
    class StateSolver
    {
    public:
        StateSolver(DeviceOperator &op, Substitution &substitution, int num_nodes, const KrylovSettings &settings)
            : op_(op), substitution_(substitution), num_nodes_(num_nodes),
              gmres_(long(StateSize) * num_nodes, settings), work_(std::size_t(StateSize) * num_nodes)
        {
        }

        template <bool Transpose>
        void solve(const DeviceLinearization &lin, const double *b, double *x)
        {
            const auto start = std::chrono::steady_clock::now();
            const KrylovResult result = gmres_.solve(
                [&](const double *in, double *out) { applyJacobian<Transpose>(lin, in, out); },
                [&](const double *in, double *out) { substitution_.apply<Transpose>(lin, in, out); }, b, x);
            SRE_CUDA(cudaDeviceSynchronize());
            statistics_.record(result, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }

        const KrylovStatistics &get_statistics() const { return statistics_; }

    private:
        template <bool Transpose>
        void applyJacobian(const DeviceLinearization &lin, const double *in, double *out)
        {
            const double *g = lin.state_jacobian.data();
            if constexpr (Transpose)
            {
                op_.applyTranspose(in, work_.data(), nullptr);
                blockMultiplyTransposeKernel<<<gridFor(num_nodes_), BlockThreads>>>(g, work_.data(), in, out,
                                                                                    num_nodes_);
            }
            else
            {
                blockMultiplyKernel<<<gridFor(num_nodes_), BlockThreads>>>(g, nullptr, in, nullptr, work_.data(),
                                                                           num_nodes_);
                op_.apply(work_.data(), out, in, nullptr);
            }
        }

        DeviceOperator &op_;
        Substitution &substitution_;
        int num_nodes_;
        Gmres gmres_;
        sre::DeviceBuffer<double> work_;
        KrylovStatistics statistics_;
    };
} // namespace birkhoff
