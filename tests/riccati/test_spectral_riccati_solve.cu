#include "sre/riccati/spectral_riccati_solve.cuh"

#include "../support/modal_kkt.hpp"

#include <gtest/gtest.h>

#include <random>
#include <vector>

namespace sre
{
    namespace
    {
        constexpr int N = 4;
        constexpr int M = 2;
        constexpr double kSolutionTolerance = 1e-10;

        enum class Curvature
        {
            Definite,
            Indefinite,
            Singular
        };

        Eigen::MatrixXd randomMatrix(int rows, int cols, std::mt19937 &generator)
        {
            std::normal_distribution<double> normal;
            Eigen::MatrixXd m(rows, cols);
            for (int i = 0; i < m.size(); ++i) m.data()[i] = normal(generator);
            return m;
        }

        test::ConstantProblem randomProblem(int s, double tau, Curvature curvature, std::mt19937 &generator)
        {
            test::ConstantProblem p;
            p.s = s;
            p.tau = tau;
            p.a = 0.5 * randomMatrix(N, N, generator);
            p.b = randomMatrix(N, M, generator);
            const Eigen::MatrixXd g = randomMatrix(N, N, generator);
            p.q = g * g.transpose() / N + 0.1 * Eigen::MatrixXd::Identity(N, N);
            if (curvature != Curvature::Definite) p.q = 0.5 * (g + g.transpose()) / N;
            if (curvature == Curvature::Singular)
            {
                p.q.row(N - 1).setZero();
                p.q.col(N - 1).setZero();
            }
            const Eigen::MatrixXd h = randomMatrix(M, M, generator);
            p.r = h * h.transpose() + Eigen::MatrixXd::Identity(M, M);
            const Eigen::MatrixXd f = randomMatrix(N, N, generator);
            p.terminal_hessian = f * f.transpose() / N;
            p.defect = randomMatrix(N, s, generator);
            p.state_gradient = randomMatrix(N, s, generator);
            p.control_gradient = randomMatrix(M, s, generator);
            p.initial_state = randomMatrix(N, 1, generator);
            p.terminal_gradient = randomMatrix(N, 1, generator);
            return p;
        }

        struct SubproblemSolution
        {
            Eigen::MatrixXd states, controls;
            Eigen::MatrixXd value_hessian;
            Eigen::VectorXd value_gradient;
        };

        template <template <int, class, int> class Step>
        SubproblemSolution solveSubproblem(const test::ConstantProblem &p)
        {
            constexpr int P = 2 * N;
            using Dense = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
            const Eigen::MatrixXd r_inverse = p.r.inverse();
            Dense h(P, P);
            h << -p.b * r_inverse * p.b.transpose(), -p.a, -p.a.transpose(), p.q;
            const Dense q_f = p.terminal_hessian;
            const Team<1> team{0};
            TeamArena<1> arena{nullptr};
            Step<N, double, 1> step(arena);
            std::vector<double> effective(std::size_t(p.s) * P * P), return_paths(effective.size());
            Dense value_hessian(N, N);
            const SpectralRiccatiProblem<double> problem{p.s, p.tau, h.data(), q_f.data()};
            const SpectralRiccatiFactors<double, N> factors{effective.data(), return_paths.data(),
                                                            value_hessian.data()};
            factorSpectralRiccati<N>(team, problem, step, factors);
            valueHessian<N>(team, problem, factors);

            Dense forcing(p.s, P), scratch(p.s, P), rates(p.s, P), states(p.s, P);
            for (int k = 0; k < p.s; ++k)
            {
                forcing.row(k).head(N) = p.defect.col(k) - p.b * r_inverse * p.control_gradient.col(k);
                forcing.row(k).tail(N) = -p.state_gradient.col(k);
            }
            const Eigen::VectorXd initial_state = p.initial_state, terminal_gradient = p.terminal_gradient;
            Eigen::VectorXd gradient(N);
            const SpectralRiccatiRightHandSide<double, N> right_hand_side{initial_state.data(),
                                                                          terminal_gradient.data(), forcing.data()};
            const SpectralRiccatiSolution<double, N> solution{rates.data(), states.data(), gradient.data(),
                                                              scratch.data()};
            solveSpectralRiccati<N>(team, problem, factors, right_hand_side, solution);

            SubproblemSolution out;
            out.states = states.leftCols(N).transpose();
            out.controls.resize(M, p.s);
            for (int k = 0; k < p.s; ++k)
                out.controls.col(k) =
                    -r_inverse * (p.b.transpose() * states.row(k).tail(N).transpose() + p.control_gradient.col(k));
            out.value_hessian = value_hessian;
            out.value_gradient = gradient;
            return out;
        }

        // Probing the quadratic optimal value at unit basis vectors recovers the exact value Hessian P_0 in (27) and
        // gradient p_0 in (29).
        void valueDerivatives(test::ConstantProblem p, Eigen::MatrixXd &hessian, Eigen::VectorXd &gradient)
        {
            auto cost = [&](const Eigen::VectorXd &x0)
            {
                p.initial_state = x0;
                return test::solveModalKkt(p).cost;
            };
            const Eigen::VectorXd zero = Eigen::VectorXd::Zero(N);
            const double base = cost(zero);
            std::vector<double> single(N);
            for (int i = 0; i < N; ++i) single[i] = cost(Eigen::VectorXd::Unit(N, i));
            hessian.resize(N, N);
            gradient.resize(N);
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    hessian(i, j) =
                        cost(Eigen::VectorXd::Unit(N, i) + Eigen::VectorXd::Unit(N, j)) - single[i] - single[j] + base;
            for (int i = 0; i < N; ++i) gradient(i) = single[i] - base - 0.5 * hessian(i, i);
        }

        double relativeError(const Eigen::MatrixXd &a, const Eigen::MatrixXd &b)
        {
            return (a - b).norm() / std::max(1.0, b.norm());
        }

        template <template <int, class, int> class Step>
        void expectAgreesWithKkt(Curvature curvature)
        {
            std::mt19937 generator(11);
            for (int s : {1, 2, 3, 7, 12})
                for (double tau : {0.5, 2.0})
                {
                    const test::ConstantProblem p = randomProblem(s, tau, curvature, generator);
                    const test::ModalSolution reference = test::solveModalKkt(p);
                    const SubproblemSolution recursion = solveSubproblem<Step>(p);
                    EXPECT_LT(relativeError(recursion.states, reference.states), kSolutionTolerance) << "s " << s;
                    EXPECT_LT(relativeError(recursion.controls, reference.controls), kSolutionTolerance) << "s " << s;

                    Eigen::MatrixXd hessian;
                    Eigen::VectorXd gradient;
                    test::ConstantProblem centered = p;
                    valueDerivatives(centered, hessian, gradient);
                    EXPECT_LT(relativeError(recursion.value_hessian, hessian), kSolutionTolerance) << "s " << s;
                }
        }
    } // namespace

    TEST(SpectralRiccatiSolve, ResolventFormSolvesDefiniteSubproblems)
    {
        expectAgreesWithKkt<ResolventStep>(Curvature::Definite);
    }
    TEST(SpectralRiccatiSolve, ResolventFormSolvesIndefiniteSubproblems)
    {
        expectAgreesWithKkt<ResolventStep>(Curvature::Indefinite);
    }
    TEST(SpectralRiccatiSolve, ResolventFormSolvesSingularCurvature)
    {
        expectAgreesWithKkt<ResolventStep>(Curvature::Singular);
    }
    TEST(SpectralRiccatiSolve, RiccatiKalmanFormSolvesDefiniteSubproblems)
    {
        expectAgreesWithKkt<RiccatiKalmanStep>(Curvature::Definite);
    }
    TEST(SpectralRiccatiSolve, RiccatiKalmanFormSolvesIndefiniteSubproblems)
    {
        expectAgreesWithKkt<RiccatiKalmanStep>(Curvature::Indefinite);
    }
    TEST(SpectralRiccatiSolve, RiccatiKalmanFormSolvesSingularCurvature)
    {
        expectAgreesWithKkt<RiccatiKalmanStep>(Curvature::Singular);
    }
} // namespace sre
