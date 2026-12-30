#pragma once

#include "sre/krylov/givens.cuh"
#include "sre/krylov/krylov_vectors.cuh"
#include "sre/mapping/mapping.hpp"
#include "sre/runtime/batch_arrays.hpp"

namespace sre
{
    SRE_MAPPED
    template <IsMapping Map, class K>
    SRE_HD void squaredNorms(Map &map, const FgmresArrays<K> &a, const K *x, K *square)
    {
        dotProducts(map, a.length, a.stride, 1, a.cycle_length + 1, 2, x, x, a.partials, square);
    }

    template <class K>
    struct ArnoldiStep
    {
        static constexpr int TeamLanes = kWarpLanes;
        FgmresArrays<K> a;
        int max_iterations;
        int j;

        SRE_HD ArnoldiStep from(long b) const { return {fromProblem(a, b), max_iterations, j}; }
        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void operator()(Map &map) const
        {
            K *w = a.basis + (j + 1) * a.stride;
            orthogonalize(map, a.first, w);
            orthogonalize(map, a.second, w);
            squaredNorms(map, a, w, a.squares);
            map.control(FgmresGivens<K>{a, max_iterations, j});
            map.threads(fieldRuns<K>(a.length), ScaleField<K>{a.length, a.inverse_norms, w});
        }

    private:
        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void orthogonalize(Map &map, K *coefficients, K *w) const
        {
            const int fields = j + 1, rows = a.cycle_length + 1;
            dotProducts(map, a.length, a.stride, fields, rows, rows, a.basis, w, a.partials, coefficients);
            map.threads(fieldRuns<K>(a.length),
                        SubtractCombination<K>{a.length, a.stride, fields, rows, a.basis, coefficients, w});
        }
    };

    template <class Operators, class Map, class K>
    concept IsPreconditionedOperator = requires(const Operators &operators, Map &map, const K *in, K *out) {
        operators.precondition(map, in, out);
        operators.apply(map, in, out);
    };

    // Fgmres solves batched collocation systems C x = r in (51)-(52) from the lattice warm start x_0 = T r.
    // By the W-transform isometry in (7), Euclidean modal inner products equal the continuous Gauss-Legendre L^2 norm.
    // Short horizons fuse each two-pass Gram-Schmidt and Givens update into a single warp kernel.
    // Gains beyond kTrustedGain are verified against the incremental update r -= C d rather than r - C x.
    // Incremental updates avoid roundoff cancellation against C x when the residual is small.
    template <class K>
    struct Fgmres
    {
        FgmresArrays<K> a;
        int max_iterations;

        SRE_HD Fgmres from(long b) const { return {fromProblem(a, b), max_iterations}; }

        SRE_MAPPED
        template <IsMapping Map, IsPreconditionedOperator<Map, K> Operators>
        SRE_HD void solve(Map &map, const Operators &operators, const K *rhs, K *solution) const
        {
            operators.precondition(map, rhs, solution);
            operators.apply(map, solution, a.residual);
            map.threads(fieldRuns<K>(a.length), ReverseDifference<K>{a.length, rhs, a.residual});
            squaredNorms(map, a, rhs, a.squares);
            squaredNorms(map, a, a.residual, a.squares + 1);
            const auto cycling = map.condition(a.cycling), stepping = map.condition(a.stepping),
                       checking = map.condition(a.checking);
            map.control(FgmresStart<K>{a, max_iterations}, cycling);
            map.loop(cycling, [&] { cycle(map, operators, solution, cycling, stepping, checking); });
        }

    private:
        SRE_MAPPED
        template <IsMapping Map, IsPreconditionedOperator<Map, K> Operators, class Condition>
        SRE_HD void cycle(Map &map, const Operators &operators, K *solution, const Condition &cycling,
                          const Condition &stepping, const Condition &checking) const
        {
            map.control(FgmresCycleStart<K>{a}, stepping);
            map.threads(fieldRuns<K>(a.length), ScaledField<K>{a.length, a.inverse_norms, a.residual, a.basis});
            map.repeat(a.cycle_length, stepping, [&](int j) { position(map, operators, j, stepping); });
            map.control(FgmresBackSolve<K>{a});
            map.threads(fieldRuns<K>(a.length), Correction<K>{a.length, a.stride, a.cycle_length + 1, a.steps,
                                                              a.directions, a.coefficients, a.correction, solution});
            map.control(FgmresCycleClaim<K>{a, max_iterations}, cycling, checking);
            map.branch(checking, [&] { followCorrection(map, operators, cycling, checking); });
        }

        SRE_MAPPED
        template <IsMapping Map, IsPreconditionedOperator<Map, K> Operators, class Condition>
        SRE_HD void followCorrection(Map &map, const Operators &operators, const Condition &cycling,
                                     const Condition &checking) const
        {
            // Arnoldi slot v_1 is unused between cycles and serves as scratch for C d.
            K *image = a.basis + a.stride;
            operators.apply(map, a.correction, image);
            map.threads(fieldRuns<K>(a.length), SubtractField<K>{a.length, image, a.residual});
            squaredNorms(map, a, a.residual, a.squares);
            map.control(FgmresCycleEnd<K>{a, max_iterations}, cycling, checking);
        }

        SRE_MAPPED
        template <IsMapping Map, IsPreconditionedOperator<Map, K> Operators, class Condition>
        SRE_HD void position(Map &map, const Operators &operators, int j, const Condition &stepping) const
        {
            const K *v = a.basis + j * a.stride;
            K *w = a.basis + (j + 1) * a.stride, *z = a.directions + j * a.stride;
            operators.precondition(map, v, z);
            operators.apply(map, z, w);
            const ArnoldiStep<K> step{a, max_iterations, j};
            if (dotChunks(a.length) == 1) map.fuse(step);
            else step(map);
            map.vote(stepping);
        }
    };

    template <class K, class Operators>
    struct FgmresSolve
    {
        Fgmres<K> fgmres;
        Operators operators;
        const K *rhs;
        K *solution;

        SRE_HD FgmresSolve from(long b) const
        {
            return {fgmres.from(b), operators.from(b), rhs + b * fgmres.a.length, solution + b * fgmres.a.length};
        }
        SRE_MAPPED
        template <IsMapping Map>
        SRE_HD void operator()(Map &map) const
        {
            fgmres.solve(map, operators, rhs, solution);
        }
    };
} // namespace sre
