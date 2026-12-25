#pragma once

#include "../model/quadrotor_model.cuh"

namespace sre::quadrotor
{
    struct TimeJet
    {
        double v, d1, d2;
    };

    SRE_HD TimeJet operator+(TimeJet a, TimeJet b) { return {a.v + b.v, a.d1 + b.d1, a.d2 + b.d2}; }
    SRE_HD TimeJet operator-(TimeJet a, TimeJet b) { return {a.v - b.v, a.d1 - b.d1, a.d2 - b.d2}; }
    SRE_HD TimeJet operator*(TimeJet a, TimeJet b)
    {
        return {a.v * b.v, a.d1 * b.v + a.v * b.d1, a.d2 * b.v + 2.0 * a.d1 * b.d1 + a.v * b.d2};
    }
    SRE_HD TimeJet reciprocal(TimeJet a)
    {
        const double r = 1.0 / a.v;
        return {r, -a.d1 * r * r, (2.0 * a.d1 * a.d1 * r - a.d2) * r * r};
    }
    SRE_HD TimeJet squareRoot(TimeJet a)
    {
        const double r = ::sqrt(a.v);
        return {r, 0.5 * a.d1 / r, (0.5 * a.d2 - 0.25 * a.d1 * a.d1 / a.v) / r};
    }
    SRE_HD void normalize(TimeJet *v)
    {
        const TimeJet inverse = reciprocal(squareRoot(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
        for (int k = 0; k < 3; ++k) v[k] = v[k] * inverse;
    }
    SRE_HD void crossJets(const TimeJet *a, const TimeJet *b, TimeJet *out)
    {
        out[0] = a[1] * b[2] - a[2] * b[1];
        out[1] = a[2] * b[0] - a[0] * b[2];
        out[2] = a[0] * b[1] - a[1] * b[0];
    }

    struct FlatOutput
    {
        double position[5][3];
        TimeJet yaw;
    };

    // Second-order temporal jets propagate position derivatives through snap and yaw derivatives through angular
    // acceleration to recover the exact dual-quaternion reference state and feedforward wrench.
    SRE_HD void flatState(const Constants &c, const FlatOutput &f, double *x, double *u)
    {
        const double *p = f.position[0], *v = f.position[1], *a = f.position[2], *j = f.position[3], *s = f.position[4];
        TimeJet force[3], z[3], x_axis[3], y_axis[3];
        for (int k = 0; k < 3; ++k) force[k] = {a[k] - c.gravity_world[k], j[k], s[k]};
        for (int k = 0; k < 3; ++k) z[k] = force[k];
        normalize(z);
        const double sine = ::sin(f.yaw.v), cosine = ::cos(f.yaw.v), rate = f.yaw.d1, acceleration = f.yaw.d2;
        const TimeJet heading[3] = {{-sine, -cosine * rate, sine * rate * rate - cosine * acceleration},
                                    {cosine, -sine * rate, -cosine * rate * rate - sine * acceleration},
                                    {0, 0, 0}};
        crossJets(heading, z, x_axis);
        normalize(x_axis);
        crossJets(z, x_axis, y_axis);
        const TimeJet *columns[3] = {x_axis, y_axis, z};
        double r[9], r1[9], r2[9];
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col)
            {
                r[row * 3 + col] = columns[col][row].v;
                r1[row * 3 + col] = columns[col][row].d1;
                r2[row * 3 + col] = columns[col][row].d2;
            }
        auto product = [](const double *a, const double *b, int i, int k)
        { return a[i] * b[k] + a[3 + i] * b[3 + k] + a[6 + i] * b[6 + k]; };
        const double omega[3] = {product(r, r1, 2, 1), product(r, r1, 0, 2), product(r, r1, 1, 0)};
        const double omega_dot[3] = {product(r1, r1, 2, 1) + product(r, r2, 2, 1),
                                     product(r1, r1, 0, 2) + product(r, r2, 0, 2),
                                     product(r1, r1, 1, 0) + product(r, r2, 1, 0)};

        double qr[4];
        quaternionFromRotation(r, qr);
        const double p_pure[4] = {p[0], p[1], p[2], 0.0};
        double qd[4];
        multiply(p_pure, qr, qd);
        for (int k = 0; k < 4; ++k)
        {
            x[Qr + k] = qr[k];
            x[Qd + k] = 0.5 * qd[k];
        }
        for (int k = 0; k < 3; ++k)
        {
            x[V + k] = r[k] * v[0] + r[3 + k] * v[1] + r[6 + k] * v[2];
            x[Omega + k] = omega[k];
        }
        u[Thrust] = c.mass * squareRoot(force[0] * force[0] + force[1] * force[1] + force[2] * force[2]).v;
        double momentum[3], gyroscopic[3];
        for (int row = 0; row < 3; ++row)
            momentum[row] =
                c.inertia[3 * row] * omega[0] + c.inertia[3 * row + 1] * omega[1] + c.inertia[3 * row + 2] * omega[2];
        cross(omega, momentum, gyroscopic);
        for (int row = 0; row < 3; ++row)
            u[Moment + row] = c.inertia[3 * row] * omega_dot[0] + c.inertia[3 * row + 1] * omega_dot[1] +
                              c.inertia[3 * row + 2] * omega_dot[2] + gyroscopic[row];
    }
} // namespace sre::quadrotor
