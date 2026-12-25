#include "tracking_error.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace flight
{
    namespace
    {
        // Table II rotates body linear and angular velocities into the common world frame before differencing so
        // attitude tracking errors do not alias into velocity errors.
        Eigen::Vector4d squaredErrors(const FlightSample &sample)
        {
            const State &x = sample.state;
            const Eigen::Quaterniond attitude(x(6), x(3), x(4), x(5));
            const Eigen::AngleAxisd rotation(sample.reference.attitude.conjugate() * attitude.normalized());
            return {(x.segment<3>(kPosition) - sample.reference.position).squaredNorm(),
                    (rotation.angle() * rotation.axis()).squaredNorm(),
                    (attitude * x.segment<3>(kVelocity) - sample.reference.velocity).squaredNorm(),
                    (attitude * x.segment<3>(kBodyRate) - sample.reference.attitude * sample.reference.body_rate)
                        .squaredNorm()};
        }
    } // namespace

    TrackingError trackingError(const std::vector<FlightSample> &flight, double scored_from)
    {
        Eigen::Vector4d sums = Eigen::Vector4d::Zero();
        double max_position = 0.0;
        std::size_t count = 0;
        for (const FlightSample &sample : flight)
        {
            if (sample.time <= scored_from) continue;
            const Eigen::Vector4d squares = squaredErrors(sample);
            sums += squares;
            max_position = std::max(max_position, std::sqrt(squares(0)));
            ++count;
        }
        if (count == 0) throw std::invalid_argument("the flight has no scored samples");
        const Eigen::Vector4d rms = (sums / static_cast<double>(count)).cwiseSqrt();
        return {rms(0), rms(1), rms(2), rms(3), max_position, count};
    }
} // namespace flight
