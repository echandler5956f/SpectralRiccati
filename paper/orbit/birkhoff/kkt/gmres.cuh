#pragma once

#include "hessenberg_least_squares.hpp"
#include "krylov_statistics.hpp"
#include "reductions.cuh"
#include "sre/runtime/device_buffer.hpp"
#include "vector_kernels.cuh"

#include <vector>

namespace birkhoff
{
    // Retaining the preconditioned vectors z_k = M^-1 v_k lets right-preconditioned GMRES accommodate iterative
    // inner solves such as FastLinSol [19]. Modified Gram-Schmidt runs on the GPU while each scalar Hessenberg
    // column transfers to the host for Givens updates.
    class Gmres
    {
    public:
        Gmres(long size, const KrylovSettings &settings)
            : size_(size), settings_(settings), reduction_blocks_(reductionBlocksFor(size)),
              least_squares_(settings.max_iterations), column_(settings.max_iterations + 2),
              partials_{sre::DeviceBuffer<double>(ReductionBlocks), sre::DeviceBuffer<double>(ReductionBlocks)},
              device_column_(settings.max_iterations + 2)
        {
        }

        template <class Apply, class Precondition>
        KrylovResult solve(Apply &&apply, Precondition &&precondition, const double *b, double *x)
        {
            const int grid = gridFor(size_);
            SRE_CUDA(cudaMemsetAsync(x, 0, sizeof(double) * size_));
            dotPartials<<<reduction_blocks_, BlockThreads>>>(b, b, size_, partials_[0].data());
            const double b_norm = finishColumn(0, 0);
            if (b_norm == 0.0) return {0, true};
            const double target = settings_.relative_tolerance * b_norm;

            scaleInto<<<grid, BlockThreads>>>(b, 1.0 / b_norm, vectorAt(basis_, 0), size_);
            least_squares_.start(b_norm);
            int k = 0;
            double residual = b_norm;
            while (k < settings_.max_iterations && residual > target)
            {
                double *z = vectorAt(preconditioned_, k);
                precondition(static_cast<const double *>(basis_[k].data()), z);
                double *w = vectorAt(basis_, k + 1);
                apply(static_cast<const double *>(z), w);
                const double subdiagonal = orthogonalize(w, k);
                residual = least_squares_.append(column_.data());
                ++k;
                if (subdiagonal == 0.0) break;
                scaleInto<<<grid, BlockThreads>>>(w, 1.0 / subdiagonal, w, size_);
            }

            const std::vector<double> &coefficients = least_squares_.solve();
            for (int i = 0; i < k; ++i)
                axpyKernel<<<grid, BlockThreads>>>(coefficients[i], preconditioned_[i].data(), x, size_);
            SRE_CUDA(cudaGetLastError());
            return {k, residual <= target};
        }

    private:
        double *vectorAt(std::vector<sre::DeviceBuffer<double>> &vectors, int index)
        {
            while (int(vectors.size()) <= index) vectors.emplace_back(size_);
            return vectors[index].data();
        }

        double orthogonalize(double *w, int k)
        {
            dotPartials<<<reduction_blocks_, BlockThreads>>>(w, basis_[0].data(), size_, partials_[0].data());
            for (int i = 0; i <= k; ++i)
                orthogonalizeStep<<<reduction_blocks_, BlockThreads>>>(
                    w, basis_[i].data(), i < k ? basis_[i + 1].data() : nullptr, size_, partials_[i % 2].data(),
                    partials_[(i + 1) % 2].data(), device_column_.data() + i);
            return finishColumn((k + 1) % 2, k + 1);
        }

        double finishColumn(int source, int last)
        {
            finishNorm<<<1, BlockThreads>>>(partials_[source].data(), reduction_blocks_, device_column_.data() + last);
            SRE_CUDA(
                cudaMemcpy(column_.data(), device_column_.data(), sizeof(double) * (last + 1), cudaMemcpyDeviceToHost));
            return column_[last];
        }

        long size_;
        KrylovSettings settings_;
        int reduction_blocks_;
        HessenbergLeastSquares least_squares_;
        std::vector<sre::DeviceBuffer<double>> basis_, preconditioned_;
        std::vector<double> column_;
        sre::DeviceBuffer<double> partials_[2];
        sre::DeviceBuffer<double> device_column_;
    };
} // namespace birkhoff
