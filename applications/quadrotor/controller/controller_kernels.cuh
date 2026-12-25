#pragma once

#include "../model/quadrotor_model.cuh"

#include "sre/collocation/legendre_recurrence.hpp"
#include "sre/runtime/launch.hpp"

namespace sre::quadrotor
{
    inline constexpr int kPoseSignThreads = 1024;
    inline constexpr int kPoseSignRun = 32;

    // Antipodal dual quaternions encode the same rigid-body pose, so a sign jump between Gauss nodes would corrupt
    // the global collocation polynomial. This single-block scan flips reference poses into one continuous hemisphere
    // branch from node 0 through the terminal boundary, then aligns x_0 and the prior plan.
    __global__ inline void poseSignKernel(int stages, const int *has_plan, const double *plan_pose, double *states,
                                          double *boundary, double *initial_states, int *plan_sign)
    {
        const long s = stages;
        auto load = [&](int i, double *qr)
        {
            for (int k = 0; k < 4; ++k) qr[k] = i < stages ? states[(Qr + k) * s + i] : boundary[Qr + k];
        };
        const int run = (stages + blockDim.x - 1) / blockDim.x, first = 1 + threadIdx.x * run,
                  last = min(stages, first + run - 1);
        unsigned changes = 0;
        int parity = 0;
        double previous[4];
        if (first <= last) load(first - 1, previous);
        for (int i = first; i <= last; ++i)
        {
            double qr[4];
            load(i, qr);
            const int change = oppositePoses(qr, previous);
            changes |= unsigned(change) << (i - first);
            parity ^= change;
            for (int k = 0; k < 4; ++k) previous[k] = qr[k];
        }
        __shared__ int warp_parity[kPoseSignThreads / kWarpThreads];
        const int lane = threadIdx.x % kWarpThreads, warp = threadIdx.x / kWarpThreads;
        int inclusive = parity;
        for (int offset = 1; offset < kWarpThreads; offset *= 2)
        {
            const int below = __shfl_up_sync(0xffffffffu, inclusive, offset);
            if (lane >= offset) inclusive ^= below;
        }
        if (lane == kWarpThreads - 1) warp_parity[warp] = inclusive;
        __syncthreads();
        int negate = inclusive ^ parity;
        for (int w = 0; w < warp; ++w) negate ^= warp_parity[w];
        for (int i = first; i <= last; ++i)
        {
            negate ^= (changes >> (i - first)) & 1u;
            if (!negate) continue;
            for (int c = 0; c < PoseSize; ++c)
                if (i < stages) states[c * s + i] = -states[c * s + i];
                else boundary[c] = -boundary[c];
        }
        if (threadIdx.x != 0) return;
        double node[4];
        load(0, node);
        if (oppositePoses(initial_states + Qr, node))
            for (int c = 0; c < PoseSize; ++c) initial_states[c] = -initial_states[c];
        *plan_sign = *has_plan && oppositePoses(plan_pose, node) ? -1 : 1;
    }

    SRE_HD double windowShift(const double *tick_times, const double *plan_time, const double *horizons)
    {
        return (tick_times[0] - plan_time[0]) / horizons[0];
    }

    __global__ inline void shiftedBasisKernel(int stages, const double *nodes, const double *horizons,
                                              const double *tick_times, const int *has_plan, const double *plan_time,
                                              const double *recurrence, double *__restrict__ basis)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= stages || !*has_plan) return;
        const double c = nodes[i] + windowShift(tick_times, plan_time, horizons);
        if (c > 1.0) return;
        tabulatedLegendreSeries(stages, c, recurrence, [&](int k, double p) { basis[long(k) * stages + i] = p; });
    }

    // Nodes that remain inside the previous horizon evaluate the time-shifted Legendre warm start, while newly
    // uncovered tail nodes fall back to the differentially flat reference dynamics and wrench.
    __global__ inline void warmStartKernel(const Constants *constants, int stages, const double *nodes,
                                           const double *horizons, const double *tick_times, const int *has_plan,
                                           const double *plan_time, const int *plan_sign, const double *shifted_basis,
                                           const double *plan_rate_modes, const double *plan_control_modes,
                                           const double *reference_states, const double *reference_controls,
                                           double *rates, double *controls)
    {
        const long t = long(blockIdx.x) * blockDim.x + threadIdx.x;
        if (t >= long(stages) * (StateSize + ControlSize)) return;
        const int f = int(t / stages), i = int(t % stages);
        const long s = stages;
        double value = 0;
        if (*has_plan && nodes[i] + windowShift(tick_times, plan_time, horizons) <= 1.0)
        {
            const double *m = f < StateSize ? plan_rate_modes + f * s : plan_control_modes + (f - StateSize) * s;
            for (int k = 0; k < stages; ++k) value += m[k] * shifted_basis[k * s + i];
            if (f < PoseSize) value *= *plan_sign;
        }
        else if (f < StateSize)
        {
            double x[StateSize], u[ControlSize], v[StateSize];
            for (int c = 0; c < StateSize; ++c) x[c] = reference_states[c * s + i];
            for (int c = 0; c < ControlSize; ++c) u[c] = reference_controls[c * s + i];
            dynamics(*constants, x, u, v);
            value = v[f];
        }
        else value = reference_controls[(f - StateSize) * s + i];
        if (f < StateSize) rates[f * s + i] = value;
        else controls[(f - StateSize) * s + i] = value;
    }

    __global__ inline void markPlannedKernel(const double *tick_times, const double *initial_states, int *has_plan,
                                             double *plan_time, double *plan_pose)
    {
        *has_plan = 1;
        *plan_time = *tick_times;
        for (int k = 0; k < 4; ++k) plan_pose[k] = initial_states[Qr + k];
    }
} // namespace sre::quadrotor
