#pragma once

#include "banded_view_oracle.hpp"

#include "sre/banded/banded_view_chain.cuh"
#include "sre/banded/chain_coefficient_table.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <memory>
#include <new>
#include <vector>

namespace sre::test
{
    // HostWork pre-fills 64-byte-aligned team scratch and trailing overrun padding with NaNs so any read of unwritten
    // entries or unmasked padding lanes fails immediately.
    template <class Work, int W>
    class HostWork
    {
    public:
        HostWork() : memory_(new (kLine) char[bytes()]), arena_{memory_.get()}, work_(arena_)
        {
            constexpr int kNanBytes = 0xff;
            std::memset(memory_.get(), kNanBytes, bytes());
        }
        Work &operator*() { return work_; }
        Work *operator->() { return &work_; }

    private:
        static constexpr std::align_val_t kLine{64};
        struct Release
        {
            void operator()(char *memory) const { ::operator delete[](memory, kLine); }
        };
        static std::size_t bytes()
        {
            constexpr std::size_t kOverrun = 64;
            TeamArena<W> measure{nullptr};
            const auto sizing = std::make_unique<Work>(measure);
            return measure.used + kOverrun;
        }

        std::unique_ptr<char[], Release> memory_;
        TeamArena<W> arena_;
        Work work_;
    };

    template <class Modes>
    void loadModes(const BandedView &v, Modes modes)
    {
        const int n = int(v.modes[0].rows()) / 2;
        for (int k = 0; k < int(v.modes.size()); ++k)
            for (int r = 0; r < n; ++r)
                for (int c = 0; c < n; ++c)
                {
                    modes[k].drift()(r, c) = v.modes[k](r, c);
                    modes[k].authority()(r, c) = -v.modes[k](r, n + c);
                    modes[k].curvature()(r, c) = -v.modes[k](n + r, c);
                }
    }

    template <class Matrix>
    Dense denseTile(Matrix a)
    {
        Dense out(Matrix::Rows, Matrix::Cols);
        for (int r = 0; r < Matrix::Rows; ++r)
            for (int c = 0; c < Matrix::Cols; ++c) out(r, c) = a(r, c);
        return out;
    }

    template <class Step, class Real, int N, int Rho, int Depth, int Padding, int W>
    ViewClosure foldClosure(const BandedView &v, int top = SuperblockGeometry<N, Rho, Depth, Padding>::Count)
    {
        using Chain = BandedViewChain<Step, N, Rho, Depth, Padding>;
        struct Work
        {
            TeamMatrix<Real, Rho * 3 * N, N, W> modes;
            TeamMatrix<Real, 3 * N, N, W> effective;
            TeamMatrix<Real, 2 * N, 2 * N * Rho, W> maps;
            typename Chain::template Work<Real, W> chain;
            explicit Work(TeamArena<W> &arena) : modes(arena), effective(arena), maps(arena), chain(arena) {}
        };
        const auto work = std::make_unique<HostWork<Work, W>>();
        const std::vector<Real> coefficients = chainCoefficientTable<Real>({Rho, Depth}, Depth);
        const LocalModes<Real, N, Rho, W> modes{(*work)->modes.tile()};
        loadModes(v, modes);
        const LocalModes<const Real, N, Rho, W> local = modes;
        const HamiltonianView<N, Real, W> effective{(*work)->effective.tile()};
        Chain::condense(Team<W>{0}, ChainCoefficients<Real, Rho, Depth>{coefficients.data()}, local, Real(v.tau), top,
                        (*work)->chain, effective, (*work)->maps.tile());
        ViewClosure out{Dense(2 * N, 2 * N), denseTile((*work)->maps.tile())};
        const Dense drift = denseTile(effective.drift());
        out.effective << drift, -denseTile(effective.authority()), -denseTile(effective.curvature()),
            -drift.transpose();
        return out;
    }

    inline void expectClosure(const ViewClosure &chain, const ViewClosure &dense, double tau, double tolerance)
    {
        const Dense p = representativeHessian(int(dense.effective.rows()) / 2, 3);
        EXPECT_LT(relativeError(chain.effective, dense.effective), tolerance);
        EXPECT_LT(relativeError(chain.maps, dense.maps), tolerance);
        EXPECT_LT(relativeError(closedAt(chain, tau, p), closedAt(dense, tau, p)), tolerance);
    }

    template <class Step, class Real, int N, int Rho, int Depth, int Padding, int W>
    void expectFoldMatchesDense(double tolerance)
    {
        for (Curvature curvature : {Curvature::Definite, Curvature::Indefinite, Curvature::Singular})
            for (double stiffness : {1.0, 10.0})
            {
                SCOPED_TRACE(testing::Message() << "n " << N << " rho " << Rho << " s_j " << Depth << " W " << W
                                                << " stiffness " << stiffness);
                const BandedView v = makeBandedView(N, Rho, stiffness, curvature, 17 * Rho + Depth);
                expectClosure(foldClosure<Step, Real, N, Rho, Depth, Padding, W>(v), denseClosure(v, Depth), v.tau,
                              tolerance);
            }
    }
} // namespace sre::test
