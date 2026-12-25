#include "dense_birkhoff.hpp"
#include "kkt/state_solver.cuh"
#include "transfer_fixture.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace birkhoff
{
    namespace
    {
        constexpr double kRoundingTolerance = 1e-12;

        sre::DeviceBuffer<double> uploaded(const Vector &host)
        {
            sre::DeviceBuffer<double> device(host.size());
            device.upload({host.data(), host.data() + host.size()});
            return device;
        }

        Vector downloaded(const sre::DeviceBuffer<double> &device)
        {
            const std::vector<double> values = device.download();
            Vector host(int(values.size()));
            std::copy(values.begin(), values.end(), host.data());
            return host;
        }

        Vector applyPerComponent(const test::Dense &b, bool transpose, const Vector &v)
        {
            const int nn = int(b.size());
            Vector out(v.size());
            setZero(out);
            for (int c = 0; c < StateSize; ++c)
                for (int i = 0; i < nn; ++i)
                    for (int j = 0; j < nn; ++j) out[c * nn + i] += (transpose ? b[j][i] : b[i][j]) * v[c * nn + j];
            return out;
        }

        struct DeviceFixture : test::TransferFixture
        {
            int nn = op.get_num_nodes(), states = StateSize * nn;
            sre::DeviceBuffer<double> weights = uploaded(op.get_weights());
            AugmentedSolver solver{op, transfer.get_spaces(), {200, 1e-10}, {200, 1e-12}};
            DeviceLinearization device_lin = solver.makeLinearization();
            DeviceOperator device_op{op.get_degree(), weights.data()};
            Substitution substitution{nn, weights.data()};

            DeviceFixture() { solver.upload(lin, device_lin); }

            Vector stateProduct(const test::Dense &b, bool transpose, const Vector &v) const
            {
                Vector out(states);
                if (transpose)
                    blockMultiplyTranspose(lin.state_jacobian, applyPerComponent(b, true, v).data(), out.data(), nn);
                else
                {
                    Vector gv(states);
                    blockMultiply(lin.state_jacobian, v.data(), gv.data(), nn);
                    out = applyPerComponent(b, false, gv);
                }
                for (int i = 0; i < states; ++i) out[i] = v[i] - out[i];
                return out;
            }
        };
    } // namespace

    TEST(DeviceSolver, OperatorMatchesTheHosts)
    {
        DeviceFixture f;
        const Vector v = f.randomVector(f.states), minuend = f.randomVector(f.states);
        Vector expected(f.states), expected_transpose(f.states);
        for (int c = 0; c < StateSize; ++c)
        {
            f.op.applyB(v.data() + c * f.nn, expected.data() + c * f.nn);
            f.op.applyBTranspose(v.data() + c * f.nn, expected_transpose.data() + c * f.nn);
        }
        for (int i = 0; i < f.states; ++i) expected[i] = minuend[i] - expected[i];
        const sre::DeviceBuffer<double> in = uploaded(v), device_minuend = uploaded(minuend);
        sre::DeviceBuffer<double> out(f.states);
        f.device_op.apply(in.data(), out.data(), device_minuend.data(), nullptr);
        EXPECT_LT(test::relativeError(downloaded(out), expected), kRoundingTolerance);
        f.device_op.applyTranspose(in.data(), out.data(), nullptr);
        EXPECT_LT(test::relativeError(downloaded(out), expected_transpose), kRoundingTolerance);
    }

    TEST(DeviceSolver, SubstitutionInvertsThePreconditioner)
    {
        DeviceFixture f;
        const Vector &w = f.op.get_weights();
        const test::Dense tilde = test::denseBTilde({w.data(), w.data() + w.size()});
        const Vector x = f.randomVector(f.states);
        const sre::DeviceBuffer<double> px = uploaded(f.stateProduct(tilde, false, x)),
                                        ptx = uploaded(f.stateProduct(tilde, true, x));
        sre::DeviceBuffer<double> out(f.states);
        f.substitution.apply<false>(f.device_lin, px.data(), out.data());
        EXPECT_LT(test::relativeError(downloaded(out), x), kRoundingTolerance);
        f.substitution.apply<true>(f.device_lin, ptx.data(), out.data());
        EXPECT_LT(test::relativeError(downloaded(out), x), kRoundingTolerance);
    }

    TEST(DeviceSolver, StateSolvesReachTheirTolerance)
    {
        DeviceFixture f;
        const Vector &nodes = f.op.get_nodes();
        const test::Dense dense = test::denseB({nodes.data(), nodes.data() + nodes.size()});
        StateSolver solver(f.device_op, f.substitution, f.nn, {200, 1e-12});
        const Vector b = f.randomVector(f.states);
        const sre::DeviceBuffer<double> rhs = uploaded(b);
        sre::DeviceBuffer<double> x(f.states);
        solver.solve<false>(f.device_lin, rhs.data(), x.data());
        EXPECT_LT(test::relativeError(f.stateProduct(dense, false, downloaded(x)), b), 1e-10);
        solver.solve<true>(f.device_lin, rhs.data(), x.data());
        EXPECT_LT(test::relativeError(f.stateProduct(dense, true, downloaded(x)), b), 1e-10);
        EXPECT_EQ(solver.get_statistics().unconverged, 0);
    }

    TEST(DeviceSolver, KktSolveReachesItsToleranceOnTheTrueResidual)
    {
        DeviceFixture f;
        const int n = f.transfer.get_layout().primalSize(), m = f.transfer.get_layout().dualSize();
        const Vector b1 = f.randomVector(n), b2 = f.randomVector(m);
        Vector v1(n), v2(m), jt_v2(n), j_v1(m);
        EXPECT_TRUE(f.solver.solve(f.device_lin, b1, b2, v1, v2).converged);

        const ScaledSpaces &spaces = f.transfer.get_spaces();
        f.transfer.get_constraint().applyAdjointJacobian(f.lin, v2, jt_v2);
        f.transfer.get_constraint().applyJacobian(f.lin, v1, j_v1);
        Vector r1(n), r2(m);
        spaces.primalToDual(v1, r1);
        axpy(1.0, jt_v2, r1);
        axpy(-1.0, b1, r1);
        copy(j_v1, r2);
        axpy(-1.0, b2, r2);
        const double residual = std::hypot(spaces.normPrimalDual(r1), spaces.normConstraint(r2));
        EXPECT_LT(residual / std::hypot(spaces.normPrimalDual(b1), spaces.normConstraint(b2)), 1e-9);
    }
} // namespace birkhoff
