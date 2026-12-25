#include "flatness.hpp"

#include "../vehicle/skew.hpp"
#include "series_vector.hpp"

namespace flight
{
    namespace
    {
        // Feedforward body torque depends on angular acceleration, which differentiates the thrust-aligned attitude
        // frame twice and consumes position derivatives through crackle.
        constexpr int kOrder = 3;
        using Vector = SeriesVector<kOrder>;

        Vector specificForce(const Vehicle &vehicle, const FlatOutput &output)
        {
            const Eigen::Vector3d force = output.acceleration - vehicle.gravity_world;
            Vector series;
            for (int axis = 0; axis < 3; ++axis)
                series[axis] = TaylorSeries<kOrder>::fromDerivatives(
                    {force(axis), output.jerk(axis), output.snap(axis), output.crackle(axis)});
            return series;
        }

        struct BodyAxes
        {
            Vector x, y, z;

            Eigen::Matrix3d derivative(int order) const
            {
                Eigen::Matrix3d matrix;
                matrix << x.derivative(order), y.derivative(order), z.derivative(order);
                return matrix;
            }
        };

        BodyAxes bodyAxes(const Vector &specific_force)
        {
            Vector left_of_heading;
            left_of_heading[1] = 1.0;
            BodyAxes axes;
            axes.z = normalized(specific_force);
            axes.x = normalized(cross(left_of_heading, axes.z));
            axes.y = cross(axes.z, axes.x);
            return axes;
        }
    } // namespace

    State ReferencePoint::state() const
    {
        const Eigen::Quaterniond unit = attitude.normalized();
        State x;
        x.segment<3>(kPosition) = position;
        x.segment<4>(kAttitude) = unit.coeffs();
        x.segment<3>(kVelocity) = unit.toRotationMatrix().transpose() * velocity;
        x.segment<3>(kBodyRate) = body_rate;
        return x;
    }

    Control ReferencePoint::control() const { return {thrust, moment(0), moment(1), moment(2)}; }

    ReferencePoint referencePoint(const Vehicle &vehicle, const FlatOutput &output)
    {
        const Vector specific_force = specificForce(vehicle, output);
        const BodyAxes axes = bodyAxes(specific_force);
        const Eigen::Matrix3d rotation = axes.derivative(0);
        const Eigen::Matrix3d rotation_rate = axes.derivative(1);
        const Eigen::Matrix3d rotation_acceleration = axes.derivative(2);
        const Eigen::Matrix3d rate_matrix = rotation.transpose() * rotation_rate;
        const Eigen::Matrix3d acceleration_matrix =
            rotation_rate.transpose() * rotation_rate + rotation.transpose() * rotation_acceleration;

        ReferencePoint point;
        point.position = output.position;
        point.velocity = output.velocity;
        point.attitude = Eigen::Quaterniond(rotation).normalized();
        point.body_rate = axial(rate_matrix);
        point.thrust = vehicle.mass * squareRoot(dot(specific_force, specific_force)).value();
        point.moment =
            vehicle.inertia * axial(acceleration_matrix) + point.body_rate.cross(vehicle.inertia * point.body_rate);
        return point;
    }
} // namespace flight
