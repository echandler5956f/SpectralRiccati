#pragma once

#include "sre/banded/depth_certificate.cuh"
#include "sre/lattice/view_fields.cuh"

namespace sre
{
    template <class Real, int N, int Rho, int Depth, class KrylovReal = double>
    struct CertifyDepths
    {
        static constexpr bool PerView = true;
        using Certificate = DepthCertificate<N, Rho, Depth>;
        using Fields = ViewFields<Real, N, Rho, KrylovReal>;
        Fields fields;
        DepthBoundTables<Rho, Depth> tables;
        int *candidates;

        template <int W>
        struct Work
        {
            TeamMatrix<Real, Rho * 3 * N, N, W> modes;
            typename Certificate::template Work<W> certificate;
            SRE_HD explicit Work(TeamArena<W> &arena) : modes(arena), certificate(arena) {}
        };

        template <int W>
        SRE_DEVICE void operator()(const Team<W> &team, int b, int j, Work<W> &work) const
        {
            const LocalModes<Real, N, Rho, W> modes{work.modes.tile()};
            const LocalModes<const Real, N, Rho, W> local = modes;
            fields.localModes(team, b, j, modes);
            const int c = teamRoundUpward(
                team, [&] { return Certificate::candidate(team, tables, local, fields.tau(b, j), work.certificate); });
            if (team.lane == 0) candidates[long(b) * fields.shape.views + j] = c;
        }
    };
} // namespace sre
