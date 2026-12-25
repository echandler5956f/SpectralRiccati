#include "transfer_fixture.hpp"

#include <gtest/gtest.h>

#include <cmath>

namespace birkhoff
{
    namespace
    {
        constexpr double kStep = 1e-5;
        constexpr double kDifferenceTolerance = 1e-6;
        constexpr double kRoundingTolerance = 1e-12;

        Vector moved(const Vector &x, double alpha, const Vector &v)
        {
            Vector out(x.size());
            for (int i = 0; i < x.size(); ++i) out[i] = x[i] + alpha * v[i];
            return out;
        }

        Vector centralDifference(const Vector &plus, const Vector &minus)
        {
            Vector out(plus.size());
            for (int i = 0; i < plus.size(); ++i) out[i] = (plus[i] - minus[i]) / (2.0 * kStep);
            return out;
        }
    } // namespace

    TEST(OrbitTransfer, ConstraintDerivativesMatchFiniteDifferences)
    {
        test::TransferFixture f;
        OrbitConstraint &constraint = f.transfer.get_constraint();
        const int n = f.transfer.get_layout().primalSize(), m = f.transfer.get_layout().dualSize();
        const Vector v = f.randomVector(n), l = f.randomVector(m);
        const Vector x_plus = moved(f.x, kStep, v), x_minus = moved(f.x, -kStep, v);
        Linearization lin_plus(f.op.get_num_nodes()), lin_minus(f.op.get_num_nodes());
        constraint.linearize(x_plus, lin_plus);
        constraint.linearize(x_minus, lin_minus);

        Vector c_plus(m), c_minus(m), jv(m);
        constraint.evaluate(x_plus, lin_plus, c_plus);
        constraint.evaluate(x_minus, lin_minus, c_minus);
        constraint.applyJacobian(f.lin, v, jv);
        EXPECT_LT(test::relativeError(jv, centralDifference(c_plus, c_minus)), kDifferenceTolerance);

        Vector jtl_plus(n), jtl_minus(n), hv(n);
        constraint.applyAdjointJacobian(lin_plus, l, jtl_plus);
        constraint.applyAdjointJacobian(lin_minus, l, jtl_minus);
        constraint.applyAdjointHessian(f.x, l, v, hv);
        EXPECT_LT(test::relativeError(hv, centralDifference(jtl_plus, jtl_minus)), kDifferenceTolerance);

        Vector jtl(n);
        constraint.applyAdjointJacobian(f.lin, l, jtl);
        EXPECT_NEAR(dot(jv, l), dot(v, jtl), kRoundingTolerance * std::abs(dot(jv, l)));
    }

    TEST(OrbitTransfer, ObjectiveDerivativesMatchFiniteDifferences)
    {
        test::TransferFixture f;
        const OrbitObjective &objective = f.transfer.get_objective();
        const TransferLayout layout = f.transfer.get_layout();
        const int n = layout.primalSize();
        // Perturbing control and endpoint blocks separately prevents the larger cost term from masking derivative
        // errors in the smaller block.
        for (const bool controls : {true, false})
        {
            const int first = controls ? layout.controlOffset() : layout.finalStateOffset();
            const int count = controls ? layout.num_nodes : StateSize;
            const Vector entries = f.randomVector(count);
            Vector v(n);
            setZero(v);
            for (int i = 0; i < count; ++i) v[first + i] = entries[i];
            const Vector x_plus = moved(f.x, kStep, v), x_minus = moved(f.x, -kStep, v);

            Vector g(n), g_plus(n), g_minus(n), hv(n);
            objective.gradient(f.x, g);
            const double slope = (objective.value(x_plus) - objective.value(x_minus)) / (2.0 * kStep);
            EXPECT_NEAR(dot(g, v), slope, kDifferenceTolerance * std::abs(slope));

            objective.gradient(x_plus, g_plus);
            objective.gradient(x_minus, g_minus);
            objective.applyHessian(f.x, v, hv);
            EXPECT_LT(test::relativeError(hv, centralDifference(g_plus, g_minus)), kDifferenceTolerance);
        }
    }

    TEST(OrbitTransfer, SubstitutionBlocksInvertTheirDiagonal)
    {
        const test::TransferFixture f;
        double max_error = 0.0;
        for (int k = 0; k < f.op.get_num_nodes(); ++k)
            for (int i = 0; i < StateSize; ++i)
                for (int j = 0; j < StateSize; ++j)
                {
                    double entry = 0.0;
                    for (int e = 0; e < StateSize; ++e)
                    {
                        const double g = BLASFEO_DMATEL(f.lin.state_jacobian.get_dmat(), e, StateSize * k + j);
                        entry += BLASFEO_DMATEL(f.lin.substitution_blocks.get_dmat(), i, StateSize * k + e) *
                                 ((e == j ? 1.0 : 0.0) - 0.5 * f.op.get_weights()[k] * g);
                    }
                    max_error = std::max(max_error, std::abs(entry - (i == j ? 1.0 : 0.0)));
                }
        EXPECT_LT(max_error, kRoundingTolerance);
    }
} // namespace birkhoff
