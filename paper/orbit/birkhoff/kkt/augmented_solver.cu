#include "augmented_solver.hpp"

#include "augmented_kernels.cuh"
#include "state_solver.cuh"

#include <chrono>
#include <cmath>
#include <vector>

namespace birkhoff
{
    namespace
    {
        void copyToDevice(double *device, const double *host, std::size_t count)
        {
            SRE_CUDA(cudaMemcpy(device, host, sizeof(double) * count, cudaMemcpyHostToDevice));
        }

        void copyToHost(double *host, const double *device, std::size_t count)
        {
            SRE_CUDA(cudaMemcpy(host, device, sizeof(double) * count, cudaMemcpyDeviceToHost));
        }

        sre::DeviceBuffer<double> uploaded(const Vector &host)
        {
            sre::DeviceBuffer<double> device(host.size());
            copyToDevice(device.data(), host.data(), host.size());
            return device;
        }

        sre::DeviceBuffer<double> uploadedRoots(const Vector &host)
        {
            std::vector<double> roots(host.size());
            for (int i = 0; i < host.size(); ++i) roots[i] = std::sqrt(host[i]);
            sre::DeviceBuffer<double> device(roots.size());
            device.upload(roots);
            return device;
        }
    } // namespace

    struct AugmentedSolver::Impl
    {
        Impl(const BirkhoffOperator &grid_op, const ScaledSpaces &spaces, const KrylovSettings &augmented,
             const KrylovSettings &state)
            : settings(augmented), num_nodes(grid_op.get_num_nodes()), primal(spaces.get_primal_weights().size()),
              dual(spaces.get_constraint_weights().size()), weights(uploaded(grid_op.get_weights())),
              dx(uploaded(spaces.get_primal_weights())), sdx(uploadedRoots(spaces.get_primal_weights())),
              sdc(uploadedRoots(spaces.get_constraint_weights())), op(grid_op.get_degree(), weights.data()),
              substitution(num_nodes, weights.data()), state_solver(op, substitution, num_nodes, state),
              gmres(primal + dual, augmented), quadrature(StateSize * ReductionBlocks), boundary(StateSize),
              work(std::size_t(StateSize) * num_nodes), state_solution(std::size_t(StateSize) * num_nodes),
              dual_scratch(dual), rhs(primal + dual), solution(primal + dual)
        {
            memory.sample();
        }

        void closeBoundary(const double *base, double sign, const double *scale, double *out)
        {
            quadraturePartials<<<dim3(ReductionBlocks, StateSize), BlockThreads>>>(weights.data(), work.data(),
                                                                                   num_nodes, quadrature.data());
            finishBoundary<<<StateSize, BlockThreads>>>(quadrature.data(), base, sign, scale, out);
        }

        void applyOperator(const DeviceLinearization &lin, const double *z, double *out)
        {
            const long nn = num_nodes, state = StateSize * nn;
            const double *g = lin.state_jacobian.data(), *gu = lin.control_jacobian.data(), *l = z + primal;
            op.applyTranspose(l, work.data(), l + state);
            adjointRows<<<gridFor(nn), BlockThreads>>>(g, gu, work.data(), l, z, dx.data(), sdx.data(), out, nn);
            blockMultiplyKernel<<<gridFor(nn), BlockThreads>>>(g, gu, z, z + state, work.data(), nn);
            op.apply(work.data(), out + primal, z, sdc.data());
            closeBoundary(z + state + nn, -1.0, sdc.data() + state, out + primal + state);
        }

        void applyPreconditioner(const DeviceLinearization &lin, const double *u, double *z)
        {
            const long nn = num_nodes, state = StateSize * nn;
            const double *g = lin.state_jacobian.data();
            splitPreconditionerInput<<<gridFor(primal + dual), BlockThreads>>>(u, sdx.data(), sdc.data(), z,
                                                                               dual_scratch.data(), primal, dual);
            state_solver.solve<false>(lin, dual_scratch.data(), state_solution.data());
            blockMultiplyKernel<<<gridFor(nn), BlockThreads>>>(g, nullptr, state_solution.data(), nullptr, work.data(),
                                                               nn);
            closeBoundary(dual_scratch.data() + state, 1.0, nullptr, boundary.data());
            weightedStateRhs<<<gridFor(nn), BlockThreads>>>(g, weights.data(), boundary.data(), dx.data(),
                                                            state_solution.data(), nn);
            state_solver.solve<true>(lin, state_solution.data(), z + primal);
            SRE_CUDA(cudaMemcpyAsync(z + primal + state, boundary.data(), sizeof(double) * StateSize,
                                     cudaMemcpyDeviceToDevice));
        }

        // Sampling GPU memory in the first member initializer records baseline usage before solver buffers allocate.
        DeviceMemory memory;
        KrylovSettings settings;
        int num_nodes;
        long primal, dual;
        sre::DeviceBuffer<double> weights;
        sre::DeviceBuffer<double> dx, sdx, sdc;
        DeviceOperator op;
        Substitution substitution;
        StateSolver state_solver;
        Gmres gmres;
        sre::DeviceBuffer<double> quadrature, boundary, work, state_solution, dual_scratch, rhs, solution;
        KrylovStatistics statistics;
    };

    AugmentedSolver::AugmentedSolver(const BirkhoffOperator &op, const ScaledSpaces &spaces,
                                     const KrylovSettings &augmented, const KrylovSettings &state)
        : impl_(std::make_unique<Impl>(op, spaces, augmented, state))
    {
    }

    AugmentedSolver::~AugmentedSolver() = default;

    DeviceLinearization AugmentedSolver::makeLinearization() const
    {
        return DeviceLinearization(impl_->num_nodes, impl_->substitution.get_chunk_counts());
    }

    void AugmentedSolver::upload(const Linearization &lin, DeviceLinearization &device_lin)
    {
        copyToDevice(device_lin.state_jacobian.data(), lin.state_jacobian.get_dmat()->pA,
                     device_lin.state_jacobian.size());
        copyToDevice(device_lin.substitution_blocks.data(), lin.substitution_blocks.get_dmat()->pA,
                     device_lin.substitution_blocks.size());
        copyToDevice(device_lin.control_jacobian.data(), lin.control_jacobian.data(),
                     device_lin.control_jacobian.size());
        impl_->substitution.compose(device_lin);
        SRE_CUDA(cudaDeviceSynchronize());
        impl_->memory.sample();
    }

    KrylovResult AugmentedSolver::solve(const DeviceLinearization &lin, const Vector &b1, const Vector &b2, Vector &v1,
                                        Vector &v2)
    {
        const auto start = std::chrono::steady_clock::now();
        Impl &d = *impl_;
        copyToDevice(d.rhs.data(), b1.data(), d.primal);
        copyToDevice(d.rhs.data() + d.primal, b2.data(), d.dual);
        scaleRhs<<<gridFor(d.primal + d.dual), BlockThreads>>>(d.rhs.data(), d.sdx.data(), d.sdc.data(), d.primal,
                                                               d.dual);
        const KrylovResult result = d.gmres.solve([&](const double *z, double *out) { d.applyOperator(lin, z, out); },
                                                  [&](const double *u, double *z) { d.applyPreconditioner(lin, u, z); },
                                                  d.rhs.data(), d.solution.data());
        copyToHost(v1.data(), d.solution.data(), d.primal);
        copyToHost(v2.data(), d.solution.data() + d.primal, d.dual);
        d.memory.sample();
        d.statistics.record(result, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        return result;
    }

    double AugmentedSolver::get_relative_tolerance() const { return impl_->settings.relative_tolerance; }
    const KrylovStatistics &AugmentedSolver::get_statistics() const { return impl_->statistics; }
    const KrylovStatistics &AugmentedSolver::get_state_statistics() const
    {
        return impl_->state_solver.get_statistics();
    }
    const DeviceMemory &AugmentedSolver::get_memory() const { return impl_->memory; }
} // namespace birkhoff
