#include "sre/cpu/team/vector_fields.hpp"
#include "sre/cpu/team/vector_team.hpp"

#include "banded/banded_spectral_riccati_checks.hpp"

#include <gtest/gtest.h>

#include <vector>

namespace sre
{
    namespace
    {
        using test::Dense;
        constexpr Team<kVectorThread> kThread{0};
        template <class Real>
        constexpr double kTolerance = std::is_same_v<Real, double> ? 1e-12 : 1e-4;

        template <class Real, int R, int C>
        class Matrix
        {
        public:
            Matrix() : Matrix(Dense::Random(R, C)) {}
            explicit Matrix(const Dense &values)
            {
                for (int r = 0; r < R; ++r)
                    for (int c = 0; c < C; ++c) tile()(r, c) = Real(values(r, c));
            }
            TeamTile<Real, R, C, kVectorThread> tile() { return work_->tile(); }
            Dense dense() { return test::denseTile(tile()); }

        private:
            test::HostWork<TeamMatrix<Real, R, C, kVectorThread>, kVectorThread> work_;
        };

        template <class Real, int R, int K, int C>
        void expectProducts()
        {
            SCOPED_TRACE(testing::Message() << R << " x " << K << " x " << C);
            Matrix<Real, R, K> a, x;
            Matrix<Real, K, C> b;
            Matrix<Real, K, R> at(a.dense().transpose());
            Matrix<Real, C, K> bt(b.dense().transpose()), yt;
            Matrix<Real, R, C> out;
            const Dense before = out.dense(), product = a.dense() * b.dense();
            const auto expect = [&](const Dense &expected)
            { EXPECT_LT(test::relativeError(out.dense(), expected), kTolerance<Real>); };
            teamAssign(kThread, out.tile(), a.tile() * b.tile());
            expect(product);
            teamAssign(kThread, out.tile(), transpose(at.tile()) * b.tile());
            expect(product);
            teamAssign(kThread, out.tile(), -(a.tile() * transpose(bt.tile())));
            expect(-product);
            teamAssign(kThread, out.tile(), transpose(at.tile()) * transpose(bt.tile()));
            expect(product);
            teamCopy(kThread, out.tile(), Matrix<Real, R, C>(before).tile());
            teamSubtract(kThread, out.tile(), a.tile() * b.tile() - x.tile() * transpose(yt.tile()));
            expect(before - product + x.dense() * yt.dense().transpose());
        }

        template <class Real, int N, int K>
        void expectSymmetricProduct()
        {
            Matrix<Real, K, N> a, b;
            Matrix<Real, N, N> out;
            teamAssign(kThread, symmetric(out.tile()), transpose(a.tile()) * b.tile() + transpose(b.tile()) * a.tile());
            teamSymmetrize(kThread, out.tile());
            const Dense half = a.dense().transpose() * b.dense();
            EXPECT_LT(test::relativeError(out.dense(), half + half.transpose()), kTolerance<Real>) << N;
        }

        // Random dense matrices force off-diagonal column pivots across panel boundaries in RowInverse.
        template <class Real, int N>
        void expectInverse()
        {
            for (int trial = 0; trial < (N < 64 ? 20 : 2); ++trial)
            {
                Matrix<Real, N, N> a;
                const Dense exact = a.dense().inverse();
                const double condition = a.dense().norm() * exact.norm();
                teamInverse(kThread, a.tile());
                EXPECT_LT(test::relativeError(a.dense(), exact), condition * kTolerance<Real>) << N;
            }
        }

        template <class Real>
        void expectKernelsMatchDense()
        {
            expectProducts<Real, 1, 1, 1>();
            expectProducts<Real, 4, 4, 4>();
            expectProducts<Real, 13, 26, 5>();
            expectProducts<Real, 28, 28, 56>();
            expectProducts<Real, 14, 14, 1>();
            expectProducts<Real, 150, 144, 37>();
            expectSymmetricProduct<Real, 1, 2>();
            expectSymmetricProduct<Real, 14, 28>();
            expectSymmetricProduct<Real, 29, 7>();
            expectSymmetricProduct<Real, 130, 144>();
            expectInverse<Real, 1>();
            expectInverse<Real, 4>();
            expectInverse<Real, 13>();
            expectInverse<Real, 28>();
            expectInverse<Real, 65>();
            expectInverse<Real, 144>();
        }

        TEST(RowKernels, DoubleMatchesDense) { expectKernelsMatchDense<double>(); }
        TEST(RowKernels, FloatMatchesDense) { expectKernelsMatchDense<float>(); }

        TEST(RowKernels, EntriesOutsideABlockStay)
        {
            Matrix<float, 11, 13> a, b;
            Dense expected = a.dense();
            expected.block(2, 3, 5, 6) += 2 * b.dense().block(4, 1, 6, 5).transpose();
            teamAddScaledInPass(kThread, a.tile().block<5, 6>(2, 3), 2.0f, transpose(b.tile().block<6, 5>(4, 1)));
            EXPECT_LT(test::relativeError(a.dense(), expected), kTolerance<float>);
        }

        TEST(RowKernels, PackedTrianglesRoundTrip)
        {
            constexpr int N = 11, Entries = TriangleSize<N>;
            const Dense half = Dense::Random(N, N);
            Matrix<float, N, N> a(half + half.transpose()), loaded;
            Matrix<float, N, 1> x, product;
            std::vector<float> triangle(Entries);
            teamStore(kThread, a.tile(), adjacentItem<Entries>(triangle.data()));
            teamLoad(kThread, adjacentItem<Entries>(triangle.data()), loaded.tile());
            EXPECT_EQ(loaded.dense(), a.dense());
            teamAssign(kThread, product.tile(), fieldMatrix<N, N>(adjacentItem<Entries>(triangle.data())) * x.tile());
            EXPECT_LT(test::relativeError(product.dense(), a.dense() * x.dense()), kTolerance<float>);
        }
    } // namespace
} // namespace sre
