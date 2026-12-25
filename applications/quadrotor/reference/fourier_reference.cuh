#pragma once

#include "flatness.cuh"

namespace sre::quadrotor
{
    struct FourierTerm
    {
        int harmonic;
        double cosine, sine;
    };

    inline constexpr int MaxFourierTerms = 3;

    struct FourierSeries
    {
        int count;
        FourierTerm terms[MaxFourierTerms];

        // Each time differentiation rotates the harmonic pair by pi / 2, needing only one sine-cosine evaluation per
        // mode.
        template <int Orders>
        SRE_HD void derivatives(double frequency, double t, double (&out)[Orders]) const
        {
            for (int k = 0; k < Orders; ++k) out[k] = 0;
            for (int i = 0; i < count; ++i)
            {
                const double rate = terms[i].harmonic * frequency;
                double c = ::cos(rate * t), s = ::sin(rate * t), scale = 1;
                for (int k = 0; k < Orders; ++k)
                {
                    out[k] += scale * (terms[i].cosine * c + terms[i].sine * s);
                    const double turned = -s;
                    s = c;
                    c = turned;
                    scale *= rate;
                }
            }
        }
    };

    struct FourierReference
    {
        double period;
        FourierSeries position_series[3], yaw_series;
        double offset[3];
        int yaw_windings;

        SRE_HD double frequency() const { return 2.0 * 3.14159265358979323846 / period; }

        SRE_HD void position(double t, double *p) const
        {
            for (int a = 0; a < 3; ++a)
            {
                double value[1];
                position_series[a].derivatives(frequency(), t, value);
                p[a] = offset[a] + value[0];
            }
        }

        SRE_HD FlatOutput flatOutput(double t) const
        {
            const double w = frequency(), winding_rate = w * yaw_windings;
            FlatOutput f;
            for (int a = 0; a < 3; ++a)
            {
                double orders[5];
                position_series[a].derivatives(w, t, orders);
                for (int k = 0; k < 5; ++k) f.position[k][a] = (k == 0 ? offset[a] : 0.0) + orders[k];
            }
            double yaw[3];
            yaw_series.derivatives(w, t, yaw);
            f.yaw = {winding_rate * t + yaw[0], winding_rate + yaw[1], yaw[2]};
            return f;
        }

        SRE_HD void reference(const Constants &c, double t, double *x, double *u) const
        {
            flatState(c, flatOutput(t), x, u);
        }
    };
} // namespace sre::quadrotor
