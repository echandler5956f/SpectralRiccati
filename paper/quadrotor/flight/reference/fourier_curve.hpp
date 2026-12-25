#pragma once

#include "flatness.hpp"
#include "taylor_series.hpp"

#include <array>
#include <vector>

namespace flight
{
    struct Harmonic
    {
        double amplitude = 0.0;
        int harmonic = 0;
        double shift = 0.0;
    };

    struct CurveSettings
    {
        std::array<std::vector<Harmonic>, 3> axes;
        Eigen::Vector3d offset = Eigen::Vector3d::Zero();
        double period = 0.0;
        double ramp = 0.0;
    };

    class FourierCurve
    {
    public:
        explicit FourierCurve(const CurveSettings &settings);

        FlatOutput at(double time) const;

    private:
        using Series = TaylorSeries<5>;

        struct Term
        {
            int harmonic;
            double cosine, sine;
        };

        Series rampedTime(double time) const;
        Series evaluate(const std::vector<Term> &terms, const Series &time) const;

        std::array<std::vector<Term>, 3> axes_;
        Eigen::Vector3d offset_;
        double period_;
        double ramp_;
    };
} // namespace flight
