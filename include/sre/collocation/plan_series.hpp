#pragma once

#include "sre/collocation/legendre_series.hpp"
#include "sre/legendre/legendre_constants.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace sre
{
    // PlanSeries integrates modal state rates and control modes by (8) into continuous-time trajectories as in (36).
    // Actuators can sample instantaneous states and exact interval-averaged controls asynchronously between solver
    // updates.
    template <int N, int M>
    class PlanSeries
    {
    public:
        static constexpr int Fields = N + M;

        PlanSeries(double start, double horizon, int stages, const double *initial_state, const double *rate_modes,
                   const double *control_modes)
            : start_(start), horizon_(horizon), terms_(stages + 1), antiderivatives_(std::size_t(Fields) * terms_)
        {
            for (int e = 0; e < N; ++e) initial_state_[e] = initial_state[e];
            for (int f = 0; f < Fields; ++f)
                integrate(f < N ? rate_modes + std::size_t(f) * stages : control_modes + std::size_t(f - N) * stages,
                          antiderivatives_.data() + std::size_t(f) * terms_);
        }

        double get_start() const { return start_; }

        std::array<double, N> state(double t) const
        {
            std::array<double, N> x;
            evaluate((t - start_) / horizon_, 0, N, x.data());
            for (int e = 0; e < N; ++e) x[e] = initial_state_[e] + horizon_ * x[e];
            return x;
        }

        std::array<double, M> controlAverage(double from, double to) const
        {
            std::array<double, M> upper, lower;
            evaluate((to - start_) / horizon_, N, M, upper.data());
            evaluate((from - start_) / horizon_, N, M, lower.data());
            const double scale = horizon_ / (to - from);
            for (int k = 0; k < M; ++k) upper[k] = scale * (upper[k] - lower[k]);
            return upper;
        }

    private:
        void integrate(const double *modes, double *out) const
        {
            const int s = terms_ - 1;
            for (int k = 0; k <= s; ++k) out[k] = integratedMode(modes, k, s);
        }

        void evaluate(double c, int first, int count, double *out) const
        {
            for (int f = 0; f < count; ++f) out[f] = 0.0;
            legendreSeries(terms_, c,
                           [&](int k, double p)
                           {
                               for (int f = 0; f < count; ++f)
                                   out[f] += antiderivatives_[std::size_t(first + f) * terms_ + k] * p;
                           });
        }

        double start_, horizon_;
        int terms_;
        std::array<double, N> initial_state_;
        std::vector<double> antiderivatives_;
    };
} // namespace sre
