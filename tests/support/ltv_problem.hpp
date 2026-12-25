#pragma once

#include "sre/linalg/packed.hpp"
#include "sre/linalg/packed_hamiltonian.hpp"

#include <cmath>
#include <vector>

namespace sre::test
{
    template <int N>
    struct HamiltonianBlocks
    {
        Square<double, N> drift, authority, curvature;
    };

    template <int N>
    void storeHamiltonian(const HamiltonianBlocks<N> &h, double *field, long stride, long item)
    {
        storeSquare(h.drift, field, stride, item);
        storeSymmetric(h.authority, field + N * N * stride, stride, item);
        storeSymmetric(h.curvature, field + (N * N + TriangleSize<N>)*stride, stride, item);
    }

    template <int N>
    struct LtvProblem
    {
        double tau;
        double frequency;
        Square<double, N> a0, a1, n0, n1, q0, q1, terminal_hessian;
        Vector<double, 2 * N> forcing0, forcing1;
        Vector<double, N> initial_state, terminal_gradient;

        explicit LtvProblem(unsigned seed, double horizon, double variation) : tau(horizon), frequency(2.0)
        {
            unsigned state = seed * 2654435761u + 12345u;
            auto next = [&]
            {
                state = state * 1664525u + 1013904223u;
                return double(state) / 4294967296.0 - 0.5;
            };
            for (int e = 0; e < N * N; ++e)
            {
                a0.entries[e] = 0.6 * next();
                a1.entries[e] = variation * next();
                n0.entries[e] = next();
                n1.entries[e] = variation * next();
                q0.entries[e] = next();
                q1.entries[e] = variation * next();
                terminal_hessian.entries[e] = 0.5 * next();
            }
            terminal_hessian = terminal_hessian * transpose(terminal_hessian);
            for (int e = 0; e < 2 * N; ++e)
            {
                forcing0.entries[e] = next();
                forcing1.entries[e] = variation * next();
            }
            for (int e = 0; e < N; ++e)
            {
                initial_state.entries[e] = next();
                terminal_gradient.entries[e] = next();
            }
        }

        HamiltonianBlocks<N> at(double c) const
        {
            const double t = tau * c, sine = std::sin(frequency * t), cosine = std::cos(frequency * t);
            const Square<double, N> root = n0 + cosine * n1, curvature_root = q0 + sine * q1;
            return {a0 + sine * a1, root * transpose(root) + 0.1 * Square<double, N>::identity(),
                    curvature_root * transpose(curvature_root) + 0.1 * Square<double, N>::identity()};
        }

        Vector<double, 2 * N> forcingAt(double c) const { return forcing0 + std::cos(frequency * tau * c) * forcing1; }

        Vector<double, 2 * N> anchor() const
        {
            const Vector<double, N> costate = terminal_hessian * initial_state + terminal_gradient;
            Vector<double, 2 * N> z;
            for (int r = 0; r < N; ++r)
            {
                z(r, 0) = initial_state(r, 0);
                z(N + r, 0) = costate(r, 0);
            }
            return z;
        }
    };

    template <int N>
    struct BatchData
    {
        std::vector<double> hamiltonians, forcing, horizons, terminal_hessians, anchors;

        BatchData(const std::vector<LtvProblem<N>> &problems, const std::vector<long double> &nodes)
        {
            const int s = int(nodes.size()), batch = int(problems.size());
            constexpr int E = PackedHamiltonianSize<N>;
            hamiltonians.resize(std::size_t(batch) * E * s);
            forcing.resize(std::size_t(batch) * 2 * N * s);
            terminal_hessians.resize(std::size_t(batch) * TriangleSize<N>);
            anchors.resize(std::size_t(batch) * 2 * N);
            for (int b = 0; b < batch; ++b)
            {
                for (int i = 0; i < s; ++i)
                {
                    storeHamiltonian(problems[b].at(double(nodes[i])), hamiltonians.data() + std::size_t(b) * E * s, s,
                                     i);
                    storeVector(problems[b].forcingAt(double(nodes[i])), forcing.data() + std::size_t(b) * 2 * N * s, s,
                                i);
                }
                horizons.push_back(problems[b].tau);
                storeSymmetric(problems[b].terminal_hessian,
                               terminal_hessians.data() + std::size_t(b) * TriangleSize<N>, 1, 0);
                storeVector(problems[b].anchor(), anchors.data() + std::size_t(b) * 2 * N, 1, 0);
            }
        }
    };
} // namespace sre::test
