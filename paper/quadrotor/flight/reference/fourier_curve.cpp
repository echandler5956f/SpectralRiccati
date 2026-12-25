#include "fourier_curve.hpp"

#include <cmath>
#include <numbers>

namespace flight
{
    FourierCurve::FourierCurve(const CurveSettings &settings)
        : offset_(settings.offset), period_(settings.period), ramp_(settings.ramp)
    {
        for (int axis = 0; axis < 3; ++axis)
            for (const auto &[amplitude, harmonic, shift] : settings.axes[axis])
                axes_[axis].push_back({harmonic, amplitude * std::cos(shift), -amplitude * std::sin(shift)});
    }

    FlatOutput FourierCurve::at(double time) const
    {
        const Series ramped = rampedTime(time);
        FlatOutput output;
        for (int axis = 0; axis < 3; ++axis)
        {
            const Series value = evaluate(axes_[axis], ramped);
            output.position(axis) = value.derivative(0);
            output.velocity(axis) = value.derivative(1);
            output.acceleration(axis) = value.derivative(2);
            output.jerk(axis) = value.derivative(3);
            output.snap(axis) = value.derivative(4);
            output.crackle(axis) = value.derivative(5);
        }
        output.position += offset_;
        return output;
    }

    // Integrating a ninth-degree smoothstep phase speed brings velocity through crackle up continuously from hover
    // over the entry ramp. Reflecting the second half around the midpoint avoids catastrophic cancellation in the five
    // derivatives near the end of the ramp.
    FourierCurve::Series FourierCurve::rampedTime(double time) const
    {
        const Series t = Series::time(time);
        if (time >= ramp_) return t - Series(ramp_ / 2.0);
        const Series normalized = (1.0 / ramp_) * t;
        const bool second_half = time > ramp_ / 2.0;
        const Series u = second_half ? Series(1.0) - normalized : normalized;
        const Series u2 = u * u;
        const Series u6 = u2 * u2 * u2;
        const Series distance =
            ramp_ * u6 * (Series(21.0) + u * (Series(-60.0) + u * (Series(67.5) + u * (Series(-35.0) + 7.0 * u))));
        return second_half ? Series(ramp_ / 2.0) - (ramp_ * u - distance) : distance;
    }

    FourierCurve::Series FourierCurve::evaluate(const std::vector<Term> &terms, const Series &time) const
    {
        const double frequency = 2.0 * std::numbers::pi / period_;
        Series value;
        for (const auto &[harmonic, cosine_weight, sine_weight] : terms)
        {
            const auto [sine, cosine] = sineCosine((frequency * harmonic) * time);
            value += cosine_weight * cosine + sine_weight * sine;
        }
        return value;
    }
} // namespace flight
