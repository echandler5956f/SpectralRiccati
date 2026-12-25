#pragma once

#include "../vehicle/vehicle.hpp"
#include "flatness.hpp"
#include "fourier_curve.hpp"

#include <vector>

namespace flight
{
    class Reference
    {
    public:
        Reference(const Vehicle &vehicle, const CurveSettings &curve, double start_time);

        ReferencePoint at(double time) const;
        std::vector<ReferencePoint> window(double from, double horizon, int intervals) const;

    private:
        Vehicle vehicle_;
        FourierCurve curve_;
        double start_time_;
    };
} // namespace flight
