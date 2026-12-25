#pragma once

#include "sre/krylov/krylov_vectors.cuh"
#include "sre/runtime/host_device.hpp"
#include "sre/runtime/load_batches.hpp"

#include <cmath>
#include <limits>
#include <type_traits>

namespace sre
{
    inline constexpr int MaxCycleLength = 64;

    template <class K>
    struct FgmresArrays
    {
        long length, stride;
        int cycle_length;

        K *basis, *directions;
        K *residual, *correction;
        K *partials;
        K *first, *second;
        K *squares;
        K *betas, *inverse_norms;
        K *residuals;
        K *hessenberg, *cosines, *sines, *rotated_rhs, *coefficients;
        K *tolerances, *targets;
        int *cycling, *stepping, *checking, *steps, *iterations, *converged;

        template <class Visit>
        SRE_HD void forEachArray(Visit &&visit)
        {
            const long m = cycle_length;
            visit(basis, length, m + 1);
            visit(directions, length, m);
            visit(residual, length);
            visit(correction, length);
            visit(partials, (m + 1) * dotCapacity(length));
            visit(first, m + 1);
            visit(second, m + 1);
            visit(squares, 2L);
            visit(betas, 1L);
            visit(inverse_norms, 1L);
            visit(residuals, 1L);
            visit(tolerances, 1L);
            visit(targets, 1L);
            visit(hessenberg, m * (m + 1));
            visit(cosines, m);
            visit(sines, m);
            visit(rotated_rhs, m + 1);
            visit(coefficients, m + 1);
            visit(cycling, 1L);
            visit(stepping, 1L);
            visit(checking, 1L);
            visit(steps, 1L);
            visit(iterations, 1L);
            visit(converged, 1L);
        }
    };

    template <class K>
    inline constexpr double kTightestTolerance = 8 * double(std::numeric_limits<K>::epsilon());

    // In single precision the Givens residual estimate can keep falling after the true residual stalls at roundoff.
    // Any cycle claiming more than four orders of magnitude of FP32 gain triggers an explicit residual check.
    template <class K>
    inline constexpr K kTrustedGain = std::is_same_v<K, float> ? K(1e-4) : K(0);
    template <class K>
    inline constexpr K kStalledCycle = K(0.5);

    template <class K>
    SRE_HD void testEstimate(const FgmresArrays<K> &a, int max_iterations, int b, K estimate)
    {
        a.residuals[b] = estimate;
        a.stepping[b] = estimate > a.targets[b] && a.iterations[b] < max_iterations;
    }
    template <class K>
    SRE_HD void testResidual(const FgmresArrays<K> &a, int max_iterations, int b, K residual, bool stalled)
    {
        a.betas[b] = residual;
        a.inverse_norms[b] = K(1) / residual;
        a.converged[b] = residual <= a.targets[b];
        a.cycling[b] = isfinite(residual) && !a.converged[b] && !stalled && a.iterations[b] < max_iterations;
        testEstimate(a, max_iterations, b, residual);
        a.stepping[b] = a.stepping[b] && a.cycling[b];
    }

    template <class K>
    struct FgmresStart
    {
        FgmresArrays<K> a;
        int max_iterations;

        SRE_HD void operator()(int b) const
        {
            a.targets[b] = a.tolerances[b] * sqrt(a.squares[2 * b]);
            a.iterations[b] = 0;
            testResidual(a, max_iterations, b, sqrt(a.squares[2 * b + 1]), false);
        }
    };

    template <class K>
    struct FgmresCycleStart
    {
        FgmresArrays<K> a;

        SRE_HD void operator()(int b) const
        {
            const int m = a.cycle_length;
            a.steps[b] = 0;
            a.rotated_rhs[b * (m + 1)] = a.betas[b];
            for (int i = 1; i <= m; ++i) a.rotated_rhs[b * (m + 1) + i] = 0;
        }
    };

    template <class K>
    struct FgmresGivens
    {
        FgmresArrays<K> a;
        int max_iterations;
        int j;

        SRE_HD void operator()(int b) const
        {
            const int m = a.cycle_length;
            K *column = a.hessenberg + (long(b) * m + j) * (m + 1), *g = a.rotated_rhs + long(b) * (m + 1);
            const K *first = a.first + long(b) * (m + 1), *second = a.second + long(b) * (m + 1);
            // Hoisting independent global loads ahead of stores avoids memory stalls across potentially aliased
            // pointers.
            const K rotated = g[j];
            const K norm = sqrt(a.squares[2 * b]);
            const K *cosines = a.cosines + long(b) * m, *sines = a.sines + long(b) * m;
            struct Rotation
            {
                K lower, cosine, sine;
            };
            K upper = first[0] + second[0];
            forStagedBatches(
                j, [&](int i) { return Rotation{first[i + 1] + second[i + 1], cosines[i], sines[i]}; },
                [&](int i, const Rotation &r)
                {
                    column[i] = r.cosine * upper + r.sine * r.lower;
                    upper = r.cosine * r.lower - r.sine * upper;
                });
            a.inverse_norms[b] = K(1) / norm;
            const K radius = hypot(upper, norm);
            const K c = upper / radius, s = norm / radius;
            a.cosines[long(b) * m + j] = c;
            a.sines[long(b) * m + j] = s;
            column[j] = radius;
            column[j + 1] = 0;
            g[j + 1] = -s * rotated;
            g[j] = c * rotated;
            a.steps[b] = j + 1;
            a.iterations[b] += 1;
            testEstimate(a, max_iterations, b, fabs(g[j + 1]));
        }
    };

    template <class K>
    struct FgmresBackSolve
    {
        FgmresArrays<K> a;

        SRE_HD void operator()(int b) const
        {
            const int m = a.cycle_length, k = a.steps[b];
            const K *g = a.rotated_rhs + long(b) * (m + 1);
            K *y = a.coefficients + long(b) * (m + 1);
            for (int i = k - 1; i >= 0; --i)
            {
                K sum = g[i];
                for (int l = i + 1; l < k; ++l) sum -= a.hessenberg[(long(b) * m + l) * (m + 1) + i] * y[l];
                y[i] = sum / a.hessenberg[(long(b) * m + i) * (m + 1) + i];
            }
        }
    };

    template <class K>
    struct FgmresCycleClaim
    {
        FgmresArrays<K> a;
        int max_iterations;

        SRE_HD void operator()(int b) const
        {
            const K estimate = a.residuals[b];
            const bool claims = estimate <= a.targets[b];
            a.checking[b] = claims ? estimate < kTrustedGain<K> * a.betas[b] : a.iterations[b] < max_iterations;
            if (a.checking[b]) return;
            a.converged[b] = claims;
            a.cycling[b] = 0;
        }
    };

    template <class K>
    struct FgmresCycleEnd
    {
        FgmresArrays<K> a;
        int max_iterations;

        SRE_HD void operator()(int b) const
        {
            const K residual = sqrt(a.squares[2 * b]);
            const bool claimed = a.residuals[b] <= a.targets[b];
            testResidual(a, max_iterations, b, residual, claimed && residual > kStalledCycle<K> * a.betas[b]);
            a.checking[b] = 0;
        }
    };
} // namespace sre
