#include "fourier_window.hpp"

#include "sre/runtime/launch.hpp"

namespace sre::quadrotor
{
    namespace
    {
        // Shepperd's method returns the w >= 0 quaternion branch at each node, and poseSignKernel unwraps hemisphere
        // flips afterward.
        __global__ void referenceKernel(const Constants *constants, const FourierReference *reference, int batch,
                                        int stages, const double *nodes, const double *horizons,
                                        const double *tick_times, double *states, double *controls, double *boundary)
        {
            const long t = long(blockIdx.x) * blockDim.x + threadIdx.x;
            if (t >= long(batch) * (stages + 1)) return;
            const int b = int(t / (stages + 1)), i = int(t % (stages + 1));
            const long s = stages;
            const double time = tick_times[b] + horizons[b] * (i < stages ? nodes[i] : 1.0);
            double x[StateSize], u[ControlSize];
            reference->reference(*constants, time, x, u);
            if (i == stages)
            {
                for (int c = 0; c < StateSize; ++c) boundary[long(b) * StateSize + c] = x[c];
                return;
            }
            for (int c = 0; c < StateSize; ++c) states[(long(b) * StateSize + c) * s + i] = x[c];
            for (int c = 0; c < ControlSize; ++c) controls[(long(b) * ControlSize + c) * s + i] = u[c];
        }
    } // namespace

    void FourierWindow::set(const FourierReference &reference)
    {
        SRE_CUDA(cudaMemcpy(reference_.data(), &reference, sizeof(FourierReference), cudaMemcpyHostToDevice));
    }

    void FourierWindow::record(const ReferenceTargets &t, cudaStream_t stream) const
    {
        referenceKernel<<<warpBlocksFor(t.stages + 1), kWarpThreads, 0, stream>>>(
            t.constants, reference_.data(), 1, t.stages, t.nodes, t.horizons, t.tick_times, t.states, t.controls,
            t.boundary);
    }
} // namespace sre::quadrotor
