#include "sre/banded/depth_bound_table.hpp"
#include "sre/banded/depth_certificate.cuh"
#include "sre/banded/legendre_operator_table.hpp"
#include "sre/runtime/device_buffer.hpp"

#include "banded_view_oracle.hpp"

#include <gtest/gtest.h>

namespace sre
{
    namespace
    {
        using test::Dense;
        constexpr double kAgreement = 1e-8;
        constexpr double kResolved = 1e-14;
        constexpr double kRoundingSlack = 1e-3;

        double zeta(int k) { return 0.5 / std::sqrt(4.0 * k * k - 1.0); }

        double denseBound(const std::vector<double> &h, int S)
        {
            const int rho = int(h.size()), Nb = S + kMajorantTail, L = S - 1, head = Nb - 1;
            // Building |P_k(J)| from the long-double Jacobi band cancels shared entries of J_S and J_inf well below
            // the truncation bound.
            auto polynomials = [rho](int size)
            {
                const std::vector<long double> band = legendreJacobiBand(size, size, rho);
                std::vector<Dense> out(rho, Dense::Zero(size, size));
                for (int k = 0; k < rho; ++k)
                    for (int m = 0; m < size; ++m)
                        for (int l = std::max(0, m - k); l <= std::min(size - 1, m + k); ++l)
                            out[k](m, l) = double(band[(k * size + m) * (2 * rho - 1) + l - m + rho - 1]);
                return out;
            };
            const std::vector<Dense> ps = polynomials(S), pbig = polynomials(Nb + 1 + 2 * rho);
            auto beta = [&](const std::vector<Dense> &p, int size, bool shared_only)
            {
                Dense b = Dense::Zero(size, size);
                for (int k = 0; k < rho; ++k)
                    for (int m = 0; m < size; ++m)
                        for (int l = 0; l < size; ++l)
                            if (std::abs(m - l) <= k && (!shared_only || m + l + k <= 2 * S - 2))
                                b(m, l) += std::abs(p[k](m, l)) * h[k];
                return b;
            };
            auto kappa = [](int size)
            {
                Dense x = Dense::Zero(size, size);
                for (int m = 1; m < size; ++m) x(m, m - 1) = x(m - 1, m) = zeta(m);
                return Dense(x.bottomRightCorner(size - 1, size - 1));
            };
            const Dense bs = beta(ps, S, false), bsh = beta(ps, S, true), bbig = beta(pbig, Nb + 1, false);
            const Dense ns = bs.bottomRightCorner(L, L) * kappa(S), nsh = bsh.bottomRightCorner(L, L) * kappa(S);
            Dense ninf = (bbig.bottomRightCorner(Nb, Nb) * kappa(Nb + 1)).topLeftCorner(head, head);
            double row_beta = 0;
            for (int k = 0; k < rho; ++k) row_beta += h[k] * (2 * k + 1) * std::sqrt(2.0 * k + 1);
            const double theta = 2 * zeta(Nb - rho) * row_beta, tail = row_beta * 2 * zeta(Nb - rho);
            for (int m = Nb - rho - 1; m <= head; ++m)
                for (int l = Nb - rho - 1; l <= head; ++l) ninf(m - 1, l - 1) += tail * tail / (1 - theta);
            const Dense gsh = (Dense::Identity(L, L) - nsh).inverse(), gs = (Dense::Identity(L, L) - ns).inverse();
            const Dense neff =
                ninf.topLeftCorner(L, L) +
                ninf.topRightCorner(L, head - L) *
                    (Dense::Identity(head - L, head - L) - ninf.bottomRightCorner(head - L, head - L)).inverse() *
                    ninf.bottomLeftCorner(head - L, L);
            const Dense ge = (Dense::Identity(L, L) - neff).inverse();
            const Dense delta = gsh * (ns - nsh) * gs + gsh * (neff - nsh) * ge;
            Eigen::VectorXd q = Eigen::VectorXd::Zero(L), r = Eigen::VectorXd::Zero(L);
            for (int m = 1; m <= rho; ++m)
            {
                q(m - 1) = (m == 1 ? zeta(1) : 0.0) + (m >= 2 ? h[m - 1] * zeta(m) : 0.0) +
                           (m + 1 < rho ? h[m + 1] * zeta(m + 1) : 0.0);
                r(m - 1) = zeta(1) * bs(m, 1) + (m < rho ? h[m] + 1.0 : 0.0);
            }
            return q.dot(delta * r);
        }

        template <int Rho, int Depth>
        __global__ void boundsKernel(DepthBoundTables<Rho, Depth> tables, const float *h, float *eps)
        {
            extern __shared__ __align__(16) char arena_bytes[];
            float bounds[Rho];
            for (int k = 0; k < Rho; ++k) bounds[k] = h[k];
            const Team<kWarpLanes> team{int(threadIdx.x)};
            const MajorantWork<Rho, Depth> majorants{reinterpret_cast<float *>(arena_bytes)};
            const int pivots = teamFactorMajorant(team, tables, bounds, majorants.work);
            const float row_beta = majorantRowBound(tables, bounds);
            team.forRange(0, FixedCandidateDepths<Rho, Depth>::Bounded,
                          [&](int c) { eps[c] = candidateBound(tables, majorants, c, row_beta, pivots); });
        }

        template <int Rho, int Depth>
        void expectMatchesDense(const std::vector<std::vector<double>> &sizes)
        {
            using Tables = DepthBoundTables<Rho, Depth>;
            using Candidates = typename Tables::Candidates;
            const std::vector<float> table = depthBoundTable({{Rho, Depth}});
            DeviceBuffer<float> device_table(table.size()), h(Rho), eps(Candidates::Bounded);
            device_table.upload(table);
            int compared = 0;
            for (const std::vector<double> &size : sizes)
            {
                const std::vector<float> bounds(size.begin(), size.begin() + Rho);
                h.upload(bounds);
                boundsKernel<Rho, Depth><<<1, kWarpLanes, Tables::WorkSize * sizeof(float)>>>(
                    Tables{device_table.data()}, h.data(), eps.data());
                const std::vector<float> banded = eps.download();
                for (int c = 0; c < Candidates::Bounded && Candidates::depth(c) <= 41; ++c)
                {
                    const double dense =
                        denseBound(std::vector<double>(bounds.begin(), bounds.end()), Candidates::depth(c));
                    if (dense < kResolved) continue;
                    EXPECT_GE(banded[c], dense * (1 - kAgreement)) << "Rho " << Rho << " S " << Candidates::depth(c);
                    EXPECT_LE(banded[c], dense * (1 + kRoundingSlack))
                        << "Rho " << Rho << " S " << Candidates::depth(c);
                    ++compared;
                }
            }
            EXPECT_GT(compared, 0) << "Rho " << Rho;
        }

        TEST(DepthBound, BandedMatchesDenseBound)
        {
            const std::vector<std::vector<double>> sizes = {{4.897, 0.590, 0.139, 0.0317, 0.0026, 0.00045},
                                                            {1.42, 0.0101, 0.0021, 0.0004, 0.0001, 0.00002},
                                                            {2.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
            expectMatchesDense<6, 128>(sizes);
            expectMatchesDense<3, 32>(sizes);
            expectMatchesDense<2, 24>(sizes);
            expectMatchesDense<1, 16>(sizes);
            expectMatchesDense<2, 100>(sizes);
            expectMatchesDense<4, 128>(sizes);
            expectMatchesDense<6, 24>(sizes);
        }

        constexpr double kPowerSlack = 0.05;

        template <int N, int Rho, int Depth>
        __global__ void normBoundsKernel(const double *modes, double tau, float *h, float *frame)
        {
            using Certificate = DepthCertificate<N, Rho, Depth>;
            extern __shared__ __align__(16) char arena_bytes[];
            TeamArena<kWarpLanes> arena{arena_bytes};
            typename Certificate::template Work<kWarpLanes> work(arena);
            float bounds[Rho];
            const LocalModes<const double, N, Rho, kWarpLanes> local{{modes}};
            Certificate::normBounds(Team<kWarpLanes>{int(threadIdx.x)}, local, tau, work, bounds);
            if (threadIdx.x > 0) return;
            for (int k = 0; k < Rho; ++k) h[k] = bounds[k];
            for (int i = 0; i < N; ++i) frame[i] = work.balance.frame.tile()[i];
        }

        TEST(DepthBound, NormBoundsHoldInTheirFrame)
        {
            constexpr int N = 4, Rho = 3, Depth = 32, Pair = 2 * N;
            using Certificate = DepthCertificate<N, Rho, Depth>;
            TeamArena<kWarpLanes> measure{nullptr};
            Certificate::Work<kWarpLanes> sizing(measure);
            for (test::Curvature curvature : {test::Curvature::Definite, test::Curvature::Indefinite})
            {
                const test::BandedView v = test::makeBandedView(N, Rho, 3.0, curvature, 5);
                const std::vector<double> modes = test::modeBlocks(v);
                DeviceBuffer<double> device_modes(modes.size());
                device_modes.upload(modes);
                DeviceBuffer<float> h(Rho);
                DeviceBuffer<float> frame(N);
                normBoundsKernel<N, Rho, Depth>
                    <<<1, kWarpLanes, measure.used>>>(device_modes.data(), v.tau, h.data(), frame.data());
                const std::vector<float> bounds = h.download();
                const std::vector<float> scales = frame.download();
                Eigen::VectorXd t(Pair);
                for (int i = 0; i < N; ++i) t(i) = scales[i], t(N + i) = 1.0 / t(i);
                for (int k = 0; k < Rho; ++k)
                {
                    const Dense b = t.cwiseInverse().asDiagonal() * (v.tau * v.modes[k]) * t.asDiagonal();
                    const double norm = Eigen::JacobiSVD<Dense>(b).singularValues()(0);
                    const Dense majorant = b.cwiseAbs();
                    const double largest = Eigen::JacobiSVD<Dense>(majorant).singularValues()(0);
                    EXPECT_GE(bounds[k], norm) << "k " << k;
                    EXPECT_LE(bounds[k], largest * (1 + kPowerSlack)) << "k " << k;
                }
            }
        }

        TEST(DepthBound, BalancingLowersTheNorm)
        {
            constexpr int N = 4, Rho = 3, Depth = 32, Pair = 2 * N;
            constexpr double kSpread = 4.0, kBalanceReach = 1e-2;
            using Certificate = DepthCertificate<N, Rho, Depth>;
            TeamArena<kWarpLanes> measure{nullptr};
            Certificate::Work<kWarpLanes> sizing(measure);
            for (test::Curvature curvature : {test::Curvature::Definite, test::Curvature::Indefinite})
            {
                test::BandedView v = test::makeBandedView(N, Rho, 3.0, curvature, 7);
                const double own = (v.tau * v.modes[0]).norm();
                Eigen::VectorXd s(Pair);
                for (int i = 0; i < N; ++i)
                    s(i) = std::pow(10.0, kSpread * (double(i) / (N - 1) - 0.5)), s(N + i) = 1.0 / s(i);
                for (Dense &mode : v.modes) mode = s.cwiseInverse().asDiagonal() * mode * s.asDiagonal();
                const std::vector<double> modes = test::modeBlocks(v);
                DeviceBuffer<double> device_modes(modes.size());
                device_modes.upload(modes);
                DeviceBuffer<float> h(Rho), frame(N);
                normBoundsKernel<N, Rho, Depth>
                    <<<1, kWarpLanes, measure.used>>>(device_modes.data(), v.tau, h.data(), frame.data());
                const std::vector<float> bounds = h.download(), scales = frame.download();
                Eigen::VectorXd t(Pair);
                for (int i = 0; i < N; ++i) t(i) = scales[i], t(N + i) = 1.0 / t(i);
                const Dense scaled = v.tau * v.modes[0],
                            balanced = t.cwiseInverse().asDiagonal() * scaled * t.asDiagonal();
                EXPECT_LT(balanced.norm(), scaled.norm());
                EXPECT_LE(balanced.norm(), own * (1 + kBalanceReach));
                EXPECT_LT(bounds[0], Eigen::JacobiSVD<Dense>(scaled).singularValues()(0));
            }
        }
    } // namespace
} // namespace sre
