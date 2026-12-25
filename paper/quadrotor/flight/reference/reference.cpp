#include "reference.hpp"

#include <algorithm>
#include <stdexcept>

namespace flight
{
    Reference::Reference(const Vehicle &vehicle, const CurveSettings &curve, double start_time)
        : vehicle_(vehicle), curve_(curve), start_time_(start_time)
    {
        if (!vehicle.drag_linear_body.isZero(0.0) || !vehicle.drag_quadratic_body.isZero(0.0) ||
            vehicle.thrust_axis_body != Eigen::Vector3d::UnitZ())
            throw std::invalid_argument("the reference needs a vehicle without drag that thrusts along body z");
    }

    ReferencePoint Reference::at(double time) const
    {
        return referencePoint(vehicle_, curve_.at(std::max(0.0, time - start_time_)));
    }

    std::vector<ReferencePoint> Reference::window(double from, double horizon, int intervals) const
    {
        const double begin = std::max(0.0, from - start_time_);
        const double interval = horizon / intervals;
        std::vector<ReferencePoint> points;
        points.reserve(intervals + 1);
        for (int i = 0; i <= intervals; ++i)
            points.push_back(referencePoint(vehicle_, curve_.at(begin + i * interval)));
        return points;
    }
} // namespace flight
