#pragma once

#include "ltv_problem.hpp"
#include "reference_legendre.hpp"

#include "sre/legendre/legendre_constants.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <functional>
#include <random>
#include <vector>

namespace sre::test
{
    template <int N>
    struct InertiaProblem
    {
        std::function<HamiltonianBlocks<N>(double)> at;
        double tau;
        Square<double, N> terminal_hessian;
    };

    template <int N>
    InertiaProblem<N> shiftedLtv(unsigned seed, double horizon, double shift)
    {
        const LtvProblem<N> p(seed, horizon, 0.5);
        return {[p, shift](double c)
                {
                    HamiltonianBlocks<N> h = p.at(c);
                    h.curvature = h.curvature - shift * Square<double, N>::identity();
                    return h;
                },
                horizon, p.terminal_hessian};
    }

    template <int N>
    InertiaProblem<N> serialIntegrators(double horizon, double shift)
    {
        return {[shift](double)
                {
                    HamiltonianBlocks<N> h{};
                    for (int i = 0; i + 1 < N; ++i) h.drift(i, i + 1) = 1.0;
                    h.authority(N - 1, N - 1) = 1.0;
                    h.curvature = (1.0 - shift) * Square<double, N>::identity();
                    return h;
                },
                horizon, Square<double, N>{}};
    }

    template <int N>
    std::vector<InertiaProblem<N>> mixedInertiaProblems()
    {
        std::vector<InertiaProblem<N>> out;
        for (double horizon : {2.0, 6.0})
            for (double shift : {0.0, 2.5, 6.0})
                out.push_back(shiftedLtv<N>(unsigned(10 * horizon + shift), horizon, shift));
        for (double shift : {0.5, 3.0, 30.0}) out.push_back(serialIntegrators<N>(4.0, shift));
        return out;
    }

    // Concave harmonic oscillators place focal points at odd multiples of pi / (2 w_i), giving an exact analytical
    // Morse index across the horizon.
    template <int N>
    InertiaProblem<N> oscillators(const std::vector<double> &frequencies, double horizon)
    {
        return {[frequencies](double)
                {
                    HamiltonianBlocks<N> h{};
                    for (int i = 0; i < N; ++i)
                    {
                        h.authority(i, i) = 1.0;
                        h.curvature(i, i) = -frequencies[i] * frequencies[i];
                    }
                    return h;
                },
                horizon, Square<double, N>{}};
    }

    template <int N>
    InertiaProblem<N> rotatedOscillators(const std::vector<double> &frequencies, double horizon, unsigned seed)
    {
        std::mt19937 generator(seed);
        std::normal_distribution<double> normal;
        Eigen::Matrix<double, N, N> g;
        for (int e = 0; e < N * N; ++e) g.data()[e] = normal(generator);
        const Eigen::Matrix<double, N, N> u = Eigen::HouseholderQR<Eigen::Matrix<double, N, N>>(g).householderQ();
        Square<double, N> curvature{};
        for (int r = 0; r < N; ++r)
            for (int c = 0; c < N; ++c)
                for (int k = 0; k < N; ++k) curvature(r, c) -= u(r, k) * frequencies[k] * frequencies[k] * u(c, k);
        return {[curvature](double)
                {
                    HamiltonianBlocks<N> h{};
                    h.authority = Square<double, N>::identity();
                    h.curvature = curvature;
                    return h;
                },
                horizon, Square<double, N>{}};
    }

    inline int oscillatorMorse(const std::vector<double> &frequencies, double horizon)
    {
        constexpr double kPi = 3.14159265358979323846;
        int count = 0;
        for (double w : frequencies) count += int(std::floor(w * horizon / kPi + 0.5));
        return count;
    }

    // This dense eigenvalue oracle counts the discrete Morse index of the s-stage collocation KKT system (4).
    // Eliminating nodal controls removes s m positive pivots and leaves a reduced saddle matrix K of size 2(s + 1)n.
    // Haynsworth's inertia formula then gives the Morse index as n_-(K) - (s + 1)n.
    template <int N>
    int collocatedMorse(const InertiaProblem<N> &p, const ReferenceRule &rule, double shift = 0.0)
    {
        const int s = int(rule.nodes.size()), states = s * N, rows = (s + 1) * N;
        Eigen::MatrixXd w(s, s), integration = Eigen::MatrixXd::Zero(s, s);
        Eigen::VectorXd b(s);
        for (int i = 0; i < s; ++i)
        {
            const std::vector<long double> values = legendreValues(s, rule.nodes[i]);
            for (int k = 0; k < s; ++k) w(i, k) = double(values[k]);
            b(i) = double(rule.weights[i]);
        }
        integration(0, 0) = 0.5;
        for (int k = 1; k < s; ++k)
        {
            integration(k, k - 1) = integrationWeight<double>(k);
            integration(k - 1, k) = -integrationWeight<double>(k);
        }
        const Eigen::MatrixXd butcher = w * integration * w.transpose() * b.asDiagonal();
        Eigen::MatrixXd k = Eigen::MatrixXd::Zero(2 * rows, 2 * rows);
        Eigen::MatrixXd g = Eigen::MatrixXd::Zero(states, rows), authority = Eigen::MatrixXd::Zero(states, states);
        for (int i = 0; i < s; ++i)
        {
            const HamiltonianBlocks<N> h = p.at(double(rule.nodes[i]));
            for (int r = 0; r < N; ++r)
            {
                for (int c = 0; c < N; ++c)
                {
                    k(i * N + r, i * N + c) = p.tau * b(i) * (h.curvature(r, c) - (r == c ? shift : 0.0));
                    for (int l = 0; l < s; ++l) k(rows + l * N + r, i * N + c) = p.tau * butcher(l, i) * h.drift(r, c);
                    k(rows + states + r, i * N + c) = p.tau * b(i) * h.drift(r, c);
                    authority(i * N + r, i * N + c) = h.authority(r, c) / b(i);
                }
                for (int l = 0; l < s; ++l) g(i * N + r, l * N + r) = butcher(l, i);
                g(i * N + r, states + r) = b(i);
            }
        }
        for (int r = 0; r < N; ++r)
            for (int c = 0; c < N; ++c) k(states + r, states + c) = p.terminal_hessian(r, c);
        for (int e = 0; e < states; ++e) k(rows + e, e) -= 1.0;
        for (int e = 0; e < N; ++e) k(rows + states + e, states + e) = -1.0;
        k.bottomRightCorner(rows, rows) = -p.tau * g.transpose() * authority * g;
        k.topRightCorner(rows, rows) = k.bottomLeftCorner(rows, rows).transpose();
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(k, Eigen::EigenvaluesOnly);
        return int((eigen.eigenvalues().array() < 0.0).count()) - rows;
    }

    template <int N>
    struct InertiaBatch
    {
        std::vector<double> hamiltonians, horizons, terminal_hessians;

        InertiaBatch(const std::vector<InertiaProblem<N>> &problems, const std::vector<long double> &nodes)
        {
            const int s = int(nodes.size()), batch = int(problems.size());
            constexpr int E = PackedHamiltonianSize<N>;
            hamiltonians.resize(std::size_t(batch) * E * s);
            terminal_hessians.resize(std::size_t(batch) * TriangleSize<N>);
            for (int b = 0; b < batch; ++b)
            {
                for (int i = 0; i < s; ++i)
                    storeHamiltonian(problems[b].at(double(nodes[i])), hamiltonians.data() + std::size_t(b) * E * s, s,
                                     i);
                horizons.push_back(problems[b].tau);
                storeSymmetric(problems[b].terminal_hessian,
                               terminal_hessians.data() + std::size_t(b) * TriangleSize<N>, 1, 0);
            }
        }
    };
} // namespace sre::test
