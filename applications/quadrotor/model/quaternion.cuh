#pragma once

#include "jet.cuh"

namespace sre::quadrotor
{
    template <class A, class B, class C>
    SRE_HD void multiply(const A *a, const B *b, C *out)
    {
        out[0] = a[3] * b[0] + b[3] * a[0] + (a[1] * b[2] - a[2] * b[1]);
        out[1] = a[3] * b[1] + b[3] * a[1] + (a[2] * b[0] - a[0] * b[2]);
        out[2] = a[3] * b[2] + b[3] * a[2] + (a[0] * b[1] - a[1] * b[0]);
        out[3] = a[3] * b[3] - (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
    }

    template <class T>
    SRE_HD void conjugate(const T *q, T *out)
    {
        out[0] = -q[0];
        out[1] = -q[1];
        out[2] = -q[2];
        out[3] = q[3];
    }

    template <class T>
    SRE_HD T squaredNorm4(const T *q)
    {
        return q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    }

    template <class A, class B, class C>
    SRE_HD void cross(const A *a, const B *b, C *out)
    {
        out[0] = a[1] * b[2] - a[2] * b[1];
        out[1] = a[2] * b[0] - a[0] * b[2];
        out[2] = a[0] * b[1] - a[1] * b[0];
    }

    // Dividing by |q|^2 keeps off-manifold Jet perturbations exact without assuming unit quaternion norm.
    template <class T, class A>
    SRE_HD void rotateBodyToWorld(const T *q, const A *a, T *out)
    {
        const A pure[4] = {a[0], a[1], a[2], A(0.0)};
        T q_conjugate[4], product[4], rotated[4];
        conjugate(q, q_conjugate);
        multiply(pure, q_conjugate, product);
        multiply(q, product, rotated);
        const T norm = squaredNorm4(q);
        for (int k = 0; k < 3; ++k) out[k] = rotated[k] / norm;
    }

    template <class T>
    SRE_HD void rotateWorldToBody(const T *q, const double *a, T *out)
    {
        const double pure[4] = {a[0], a[1], a[2], 0.0};
        T q_conjugate[4], product[4], rotated[4];
        conjugate(q, q_conjugate);
        multiply(pure, q, product);
        multiply(q_conjugate, product, rotated);
        const T norm = squaredNorm4(q);
        for (int k = 0; k < 3; ++k) out[k] = rotated[k] / norm;
    }

    template <class T>
    SRE_HD void decodePosition(const T *qd, const T *qr, T *out)
    {
        T qr_conjugate[4], product[4];
        conjugate(qr, qr_conjugate);
        multiply(qd, qr_conjugate, product);
        const T norm = squaredNorm4(qr);
        for (int k = 0; k < 3; ++k) out[k] = 2.0 * product[k] / norm;
    }

    SRE_HD void rotationMatrix(const double *q, double *out)
    {
        const double x = q[0], y = q[1], z = q[2], w = q[3];
        const double norm = x * x + y * y + z * z + w * w;
        const double diagonal = w * w - (x * x + y * y + z * z);
        out[0] = (diagonal + 2.0 * x * x) / norm;
        out[1] = (2.0 * x * y - 2.0 * w * z) / norm;
        out[2] = (2.0 * x * z + 2.0 * w * y) / norm;
        out[3] = (2.0 * y * x + 2.0 * w * z) / norm;
        out[4] = (diagonal + 2.0 * y * y) / norm;
        out[5] = (2.0 * y * z - 2.0 * w * x) / norm;
        out[6] = (2.0 * z * x - 2.0 * w * y) / norm;
        out[7] = (2.0 * z * y + 2.0 * w * x) / norm;
        out[8] = (diagonal + 2.0 * z * z) / norm;
    }

    // Shepperd's largest-pivot branch recovers the canonical w >= 0 unit quaternion without small-divisor loss.
    SRE_HD void quaternionFromRotation(const double *m, double *q)
    {
        const double trace = m[0] + m[4] + m[8];
        if (trace > 0.0)
        {
            const double s = 0.5 / ::sqrt(trace + 1.0);
            q[3] = 0.25 / s;
            q[0] = (m[7] - m[5]) * s;
            q[1] = (m[2] - m[6]) * s;
            q[2] = (m[3] - m[1]) * s;
        }
        else if (m[0] > m[4] && m[0] > m[8])
        {
            const double s = 2.0 * ::sqrt(1.0 + m[0] - m[4] - m[8]);
            q[3] = (m[7] - m[5]) / s;
            q[0] = 0.25 * s;
            q[1] = (m[1] + m[3]) / s;
            q[2] = (m[2] + m[6]) / s;
        }
        else if (m[4] > m[8])
        {
            const double s = 2.0 * ::sqrt(1.0 + m[4] - m[0] - m[8]);
            q[3] = (m[2] - m[6]) / s;
            q[0] = (m[1] + m[3]) / s;
            q[1] = 0.25 * s;
            q[2] = (m[5] + m[7]) / s;
        }
        else
        {
            const double s = 2.0 * ::sqrt(1.0 + m[8] - m[0] - m[4]);
            q[3] = (m[3] - m[1]) / s;
            q[0] = (m[2] + m[6]) / s;
            q[1] = (m[5] + m[7]) / s;
            q[2] = 0.25 * s;
        }
        if (q[3] < 0.0)
            for (int k = 0; k < 4; ++k) q[k] = -q[k];
    }
} // namespace sre::quadrotor
