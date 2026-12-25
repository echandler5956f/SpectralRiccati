#pragma once

#include "sre/runtime/cuda_check.hpp"

namespace sre
{
    class SideStream
    {
    public:
        SideStream()
        {
            SRE_CUDA(cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking));
            SRE_CUDA(cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming));
            SRE_CUDA(cudaEventCreateWithFlags(&join_, cudaEventDisableTiming));
        }
        SideStream(const SideStream &) = delete;
        SideStream &operator=(const SideStream &) = delete;
        ~SideStream()
        {
            cudaEventDestroy(join_);
            cudaEventDestroy(fork_);
            cudaStreamDestroy(side_);
        }

        template <class Body>
        void branch(cudaStream_t stream, Body &&body)
        {
            SRE_CUDA(cudaEventRecord(fork_, stream));
            SRE_CUDA(cudaStreamWaitEvent(side_, fork_));
            body(side_);
            SRE_CUDA(cudaEventRecord(join_, side_));
        }
        void join(cudaStream_t stream) { SRE_CUDA(cudaStreamWaitEvent(stream, join_)); }

    private:
        cudaStream_t side_;
        cudaEvent_t fork_, join_;
    };
} // namespace sre
