#pragma once

#include "sre/cpu/rows/lanes.hpp"
#include "sre/cpu/team/vector_team.hpp"
#include "sre/lattice/view_fields.cuh"
#include "sre/team/field_products.cuh"
#include "sre/team/team_fields.cuh"

#include <algorithm>
#include <type_traits>

namespace sre
{
    // Adjacent view-field items store one view's entries contiguously, allowing Team<kVectorThread> to load and unpack
    // tiles with direct SIMD copies.
    template <class T, int Entries, class Out>
    void teamLoadDense(const Team<kVectorThread> &team, FieldItem<T, Entries, Adjacent> item, Out out)
    {
        teamCopy(team, out, Tile<T, Out::Rows, Out::Count / Out::Rows>{item.first});
    }
    template <class In, class T, int Entries>
    void teamStoreDense(const Team<kVectorThread> &team, In in, FieldItem<T, Entries, Adjacent> item)
    {
        teamCopy(team, Tile<T, In::Rows, In::Count / In::Rows>{item.first}, in);
    }

    namespace cpu
    {
        template <int N, class T, class Visit>
        SRE_LANES void forTriangleLanes(T *triangle, Visit &&visit)
        {
            constexpr int Size = RegisterLanes<std::remove_const_t<T>>;
            for (int r = 0; r < N; triangle += N - r, ++r)
                for (int c = r; c < N; c += Size) visit(r, c, triangle + c - r, std::min(Size, N - c));
        }
    } // namespace cpu

    template <class T, int Entries, class Real, int N, int Stride>
    void teamLoadSymmetric(const Team<kVectorThread> &, FieldItem<T, Entries, Adjacent> item,
                           Tile<Real, N, N, Stride, false, true> out)
    {
        if constexpr (std::is_same_v<std::remove_const_t<T>, Real>)
            cpu::forTriangleLanes<N>(
                item.first, [&](int r, int c, const Real *from, int held)
                { cpu::storeFirstLanes<Real>(&out(r, c), cpu::loadFirstLanes<Real>(from, held), held); });
        else
            for (int r = 0; r < N; ++r)
                for (int c = r; c < N; ++c) out(r, c) = Real(item[packedIndex<N>(r, c)]);
        cpu::mirrorUpperRows<N>(out.entries, Stride);
    }
    template <class Real, int N, int Stride, int Entries>
    void teamStoreSymmetric(const Team<kVectorThread> &, Tile<Real, N, N, Stride, false, true> in,
                            FieldItem<Real, Entries, Adjacent> item)
    {
        cpu::forTriangleLanes<N>(item.first, [&](int r, int c, Real *to, int held)
                                 { cpu::storeFirstLanes<Real>(to, cpu::loadFirstLanes<Real>(&in(r, c), held), held); });
    }

    template <class Real, int N, class T, int Entries, class In, bool Negative>
    void teamAccumulateInPass(
        const Team<kVectorThread> &team, Tile<Real, N, 1> out,
        TileProduct<SymmetricFieldMatrix<FieldItem<T, Entries, Adjacent>, N>, Tile<In, N, 1>, Negative> product,
        std::type_identity_t<Real> keep)
    {
        using Matrix = TeamTile<Real, N, N, kVectorThread>;
        alignas(64) Real entries[N * rowStride<Real, N, kVectorThread>()];
        teamLoadSymmetric(team, product.left.item, Matrix{entries});
        teamAccumulateInPass(team, out, TileProduct<Matrix, Tile<In, N, 1>, Negative>{{entries}, product.right}, keep);
    }

    // One extra SIMD register at the end of packed[k] lets teamLoad unpack drift, authority, and curvature tiles with
    // unmasked vector loads.
    template <class Real, int N, int Rho, int Nodes, class KrylovReal>
    void teamLocalModes(const Team<kVectorThread> &team, const KrylovReal *nodal, long stages,
                        const Real (&weights)[Rho][Nodes], LocalModes<Real, N, Rho, kVectorThread> modes)
    {
        constexpr int Dense = N * N, Triangle = TriangleSize<N>, Entries = Dense + 2 * Triangle;
        constexpr int Size = cpu::RegisterLanes<Real>;
        Real packed[Rho][Entries + Size];
        for (int e = 0; e < Entries; ++e)
        {
            const KrylovReal *stencil = nodal + e * stages;
            for (int k = 0; k < Rho; ++k)
            {
                Real sum = 0;
                for (int i = 0; i < Nodes; ++i) sum += weights[k][i] * Real(stencil[i]);
                packed[k][e] = sum;
            }
        }
        for (int k = 0; k < Rho; ++k)
        {
            const auto item = adjacentItem<Entries>(static_cast<const Real *>(packed[k]));
            teamLoad(team, item.template part<Dense>(0), modes[k].drift());
            teamLoad(team, item.template part<Triangle>(Dense), modes[k].authority());
            teamLoad(team, item.template part<Triangle>(Dense + Triangle), modes[k].curvature());
        }
    }
} // namespace sre
