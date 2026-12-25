#pragma once

#include "sre/runtime/cuda_check.hpp"

namespace sre
{
    class CapturedGraph
    {
    public:
        template <class Record>
        CapturedGraph(cudaStream_t stream, Record &&record)
        {
            cudaGraph_t graph;
            SRE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            record(stream);
            SRE_CUDA(cudaStreamEndCapture(stream, &graph));
            SRE_CUDA(cudaGraphInstantiate(&exec_, graph, 0));
            SRE_CUDA(cudaGraphDestroy(graph));
        }
        CapturedGraph(const CapturedGraph &) = delete;
        CapturedGraph &operator=(const CapturedGraph &) = delete;
        ~CapturedGraph() { cudaGraphExecDestroy(exec_); }

        void launch(cudaStream_t stream) const { SRE_CUDA(cudaGraphLaunch(exec_, stream)); }

    private:
        cudaGraphExec_t exec_;
    };
} // namespace sre
