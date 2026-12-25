#pragma once

#include "device_linearization.hpp"
#include "substitution_kernels.cuh"

#include <stdexcept>
#include <vector>

namespace birkhoff
{
    // A multi-level prefix scan evaluates the inverse trapezoidal Birkhoff preconditioner P^-1 and its transpose
    // P^-T from [19] across the GPU.
    class Substitution
    {
    public:
        Substitution(int num_nodes, const double *weights) : num_nodes_(num_nodes), weights_(weights)
        {
            if (num_nodes <= ChunkLength)
                throw std::invalid_argument("The substitution needs more nodes than a chunk.");
            for (long count = num_nodes; count > ChunkLength;)
            {
                count = (count + ChunkLength - 1) / ChunkLength;
                counts_.push_back(count);
                offsets_.emplace_back(std::size_t(StateSize) * count);
                carries_.emplace_back(std::size_t(StateSize) * count);
            }
        }

        const std::vector<long> &get_chunk_counts() const { return counts_; }

        void compose(DeviceLinearization &lin) const
        {
            composeNodeChunks<<<gridFor(counts_[0]), BlockThreads>>>(lin.state_jacobian.data(),
                                                                     lin.substitution_blocks.data(), weights_,
                                                                     lin.chunk_maps[0].data(), num_nodes_);
            for (std::size_t l = 0; l + 1 < counts_.size(); ++l)
                composeGroups<<<gridFor(counts_[l + 1]), BlockThreads>>>(lin.chunk_maps[l].data(), counts_[l],
                                                                         lin.chunk_maps[l + 1].data());
        }

        template <bool Transpose>
        void apply(const DeviceLinearization &lin, const double *v, double *out)
        {
            const double *g = lin.state_jacobian.data(), *e = lin.substitution_blocks.data();
            const int top = int(counts_.size()) - 1;
            substituteChunks<Transpose><<<gridFor(counts_[0]), BlockThreads>>>(g, e, weights_, v, nullptr, nullptr,
                                                                               offsets_[0].data(), num_nodes_);
            for (int l = 0; l < top; ++l)
                foldGroups<Transpose><<<gridFor(counts_[l + 1]), BlockThreads>>>(
                    lin.chunk_maps[l].data(), offsets_[l].data(), counts_[l], offsets_[l + 1].data(), nullptr, nullptr);
            foldGroups<Transpose><<<1, 1>>>(lin.chunk_maps[top].data(), offsets_[top].data(), counts_[top], nullptr,
                                            nullptr, carries_[top].data());
            for (int l = top - 1; l >= 0; --l)
                foldGroups<Transpose><<<gridFor(counts_[l + 1]), BlockThreads>>>(
                    lin.chunk_maps[l].data(), offsets_[l].data(), counts_[l], nullptr, carries_[l + 1].data(),
                    carries_[l].data());
            substituteChunks<Transpose><<<gridFor(counts_[0]), BlockThreads>>>(g, e, weights_, v, carries_[0].data(),
                                                                               out, nullptr, num_nodes_);
        }

    private:
        long num_nodes_;
        const double *weights_;
        std::vector<long> counts_;
        std::vector<sre::DeviceBuffer<double>> offsets_, carries_;
    };
} // namespace birkhoff
