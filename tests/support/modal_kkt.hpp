#pragma once

#include "sre/legendre/legendre_constants.hpp"

#include <Eigen/Dense>

#include <vector>

namespace sre::test
{
    struct ConstantProblem
    {
        Eigen::MatrixXd a, b, q, r, terminal_hessian;
        double tau = 1.0;
        int s = 1;
        Eigen::MatrixXd defect, state_gradient, control_gradient;
        Eigen::VectorXd initial_state, terminal_gradient;
    };

    struct ModalSolution
    {
        Eigen::MatrixXd states;
        Eigen::MatrixXd controls;
        double cost = 0.0;
    };

    inline Eigen::MatrixXd integrationMatrix(int s)
    {
        Eigen::MatrixXd x = Eigen::MatrixXd::Zero(s, s);
        x(0, 0) = 0.5;
        for (int k = 1; k < s; ++k)
        {
            x(k, k - 1) = integrationWeight<double>(k);
            x(k - 1, k) = -integrationWeight<double>(k);
        }
        return x;
    }

    // This full-pivoting LU oracle solves the modal saddle-point KKT system of Theorem 1 directly in Legendre
    // coordinates without a Riccati sweep.
    inline ModalSolution solveModalKkt(const ConstantProblem &p)
    {
        const int n = int(p.a.rows()), m = int(p.b.cols()), s = p.s;
        const int primal = s * (n + m);
        const Eigen::MatrixXd x = integrationMatrix(s);
        Eigen::MatrixXd jacobian(n, n + m);
        jacobian << p.a, p.b;
        Eigen::MatrixXd kkt = Eigen::MatrixXd::Zero(primal + s * n, primal + s * n);
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(primal + s * n);
        auto stateIndex = [&](int k) { return k * n; };
        auto controlIndex = [&](int k) { return s * n + k * m; };
        for (int k = 0; k < s; ++k)
        {
            kkt.block(stateIndex(k), stateIndex(k), n, n) += p.tau * p.q;
            kkt.block(controlIndex(k), controlIndex(k), m, m) += p.tau * p.r;
            rhs.segment(stateIndex(k), n) -= p.tau * p.state_gradient.col(k);
            rhs.segment(controlIndex(k), m) -= p.tau * p.control_gradient.col(k);
        }
        // Gauss quadrature couples the terminal cost into the k = 0 mean mode through (13), while (10) supplies the
        // modal state constraints.
        const Eigen::MatrixXd terminal = p.tau * p.tau * jacobian.transpose() * p.terminal_hessian * jacobian;
        const Eigen::VectorXd terminal_gradient =
            p.tau * jacobian.transpose() *
            (p.terminal_hessian * (p.initial_state + p.tau * p.defect.col(0)) + p.terminal_gradient);
        const int mean[2] = {stateIndex(0), controlIndex(0)};
        const int width[2] = {n, m};
        for (int i = 0; i < 2; ++i)
        {
            for (int j = 0; j < 2; ++j)
                kkt.block(mean[i], mean[j], width[i], width[j]) +=
                    terminal.block(i == 0 ? 0 : n, j == 0 ? 0 : n, width[i], width[j]);
            rhs.segment(mean[i], width[i]) -= terminal_gradient.segment(i == 0 ? 0 : n, width[i]);
        }
        for (int k = 0; k < s; ++k)
        {
            const int row = primal + k * n;
            Eigen::MatrixXd g_x = Eigen::MatrixXd::Zero(n, s * n), g_u = Eigen::MatrixXd::Zero(n, s * m);
            g_x.block(0, stateIndex(k), n, n) = Eigen::MatrixXd::Identity(n, n);
            Eigen::VectorXd value = k == 0 ? p.initial_state : Eigen::VectorXd::Zero(n);
            for (int l = 0; l < s; ++l)
            {
                g_x.block(0, stateIndex(l), n, n) -= p.tau * x(k, l) * p.a;
                g_u.block(0, l * m, n, m) -= p.tau * x(k, l) * p.b;
                value += p.tau * x(k, l) * p.defect.col(l);
            }
            kkt.block(row, 0, n, s * n) = g_x;
            kkt.block(row, s * n, n, s * m) = g_u;
            kkt.block(0, row, s * n, n) = g_x.transpose();
            kkt.block(s * n, row, s * m, n) = g_u.transpose();
            rhs.segment(row, n) = value;
        }
        const Eigen::VectorXd w = kkt.fullPivLu().solve(rhs);

        ModalSolution out;
        out.states = Eigen::Map<const Eigen::MatrixXd>(w.data(), n, s);
        out.controls = Eigen::Map<const Eigen::MatrixXd>(w.data() + s * n, m, s);
        const Eigen::VectorXd final_state =
            p.initial_state + p.tau * (p.a * out.states.col(0) + p.b * out.controls.col(0) + p.defect.col(0));
        out.cost = 0.5 * final_state.dot(p.terminal_hessian * final_state) + p.terminal_gradient.dot(final_state);
        for (int k = 0; k < s; ++k)
            out.cost += p.tau * (0.5 * out.states.col(k).dot(p.q * out.states.col(k)) +
                                 0.5 * out.controls.col(k).dot(p.r * out.controls.col(k)) +
                                 p.state_gradient.col(k).dot(out.states.col(k)) +
                                 p.control_gradient.col(k).dot(out.controls.col(k)));
        return out;
    }
} // namespace sre::test
