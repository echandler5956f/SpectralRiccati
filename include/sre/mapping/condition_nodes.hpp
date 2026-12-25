#pragma once

#include "sre/mapping/control_kernels.cuh"
#include "sre/runtime/cuda_check.hpp"
#include "sre/runtime/device_buffer.hpp"

#include <algorithm>
#include <deque>
#include <stdexcept>
#include <vector>

namespace sre
{
    // Nested CUDA Graph conditional bodies must be captured on distinct streams. ConditionNodes keeps one capture
    // stream per nesting depth and uploads handle tables on an uncaptured setup stream.
    class ConditionNodes
    {
    public:
        ConditionNodes() { SRE_CUDA(cudaStreamCreateWithFlags(&setup_, cudaStreamNonBlocking)); }
        ConditionNodes(const ConditionNodes &) = delete;
        ConditionNodes &operator=(const ConditionNodes &) = delete;
        ~ConditionNodes()
        {
            for (cudaStream_t s : bodies_) cudaStreamDestroy(s);
            cudaStreamDestroy(setup_);
        }

        int add()
        {
            conditions_.emplace_back();
            return int(conditions_.size()) - 1;
        }
        const ConditionUses *usesOf(int condition) const { return conditions_[condition].device.data(); }

        template <class Body>
        void record(cudaStream_t stream, int condition, cudaGraphConditionalNodeType type, Body &&body)
        {
            cudaStreamCaptureStatus status;
            cudaGraph_t graph;
            const cudaGraphNode_t *dependencies;
            const cudaGraphEdgeData *edges;
            std::size_t count;
            SRE_CUDA(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &dependencies, &edges, &count));
            cudaGraphNodeParams params = {cudaGraphNodeTypeConditional};
            SRE_CUDA(
                cudaGraphConditionalHandleCreate(&params.conditional.handle, graph, 0, cudaGraphCondAssignDefault));
            params.conditional.type = type;
            params.conditional.size = 1;
            Uses &uses = conditions_[condition];
            if (uses.handles.size() == kMaxConditionUses) throw std::length_error("too many nodes test one condition");
            uses.handles.push_back(params.conditional.handle);
            uses.committed = false;
            cudaGraphNode_t node;
            SRE_CUDA(cudaGraphAddNode(&node, graph, dependencies, edges, count, &params));
            SRE_CUDA(cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, cudaStreamSetCaptureDependencies));

            if (depth_ == int(bodies_.size()))
            {
                bodies_.emplace_back();
                SRE_CUDA(cudaStreamCreateWithFlags(&bodies_.back(), cudaStreamNonBlocking));
            }
            const cudaStream_t inner = bodies_[depth_++];
            cudaGraph_t body_graph = params.conditional.phGraph_out[0];
            SRE_CUDA(
                cudaStreamBeginCaptureToGraph(inner, body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed));
            body(inner);
            SRE_CUDA(cudaStreamEndCapture(inner, &body_graph));
            --depth_;
        }

        void commit()
        {
            for (Uses &uses : conditions_)
            {
                if (uses.committed) continue;
                ConditionUses host{int(uses.handles.size()), {}};
                std::copy(uses.handles.begin(), uses.handles.end(), host.handles);
                SRE_CUDA(cudaMemcpyAsync(uses.device.data(), &host, sizeof(host), cudaMemcpyHostToDevice, setup_));
                SRE_CUDA(cudaStreamSynchronize(setup_));
                uses.committed = true;
            }
        }

    private:
        struct Uses
        {
            std::vector<cudaGraphConditionalHandle> handles;
            DeviceBuffer<ConditionUses> device{1};
            bool committed = false;
        };

        cudaStream_t setup_;
        std::vector<cudaStream_t> bodies_;
        int depth_ = 0;
        std::deque<Uses> conditions_;
    };
} // namespace sre
