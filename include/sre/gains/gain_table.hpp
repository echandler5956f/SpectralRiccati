#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace sre
{
    // GainTable stores uniformly sampled M x N feedback gains K(t) evaluated from the rational chart (49) for
    // constant-time lookup inside a real-time control loop.
    template <int N, int M>
    class GainTable
    {
    public:
        static constexpr int GainSize = M * N;

        GainTable(double start, double spacing, int samples, const double *gains)
            : start_(start), spacing_(spacing), gains_(gains, gains + std::size_t(samples) * GainSize)
        {
        }

        const double *at(double t) const
        {
            return gains_.data() + std::size_t(std::lround((t - start_) / spacing_)) * GainSize;
        }

    private:
        double start_, spacing_;
        std::vector<double> gains_;
    };
} // namespace sre
