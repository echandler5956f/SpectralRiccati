#pragma once

#include "quadrotor_model.cuh"

#include "sre/team/team_linalg.cuh"

#include <limits>

namespace sre::quadrotor
{
    // Section VIII-B defines the 14-component right-trivialized tracking residual on the dual-quaternion state. Rows
    // 0..5 hold the pose logarithm, rows 6..11 hold reference-frame velocity errors, and rows 12..13 penalize
    // unit-norm and Study orthogonality defects.
    inline constexpr int PositionRow = 0;
    inline constexpr int RotationRow = 3;
    inline constexpr int VelocityRow = 6;
    inline constexpr int RateRow = 9;
    inline constexpr int NormRow = 12;
    inline constexpr int StudyRow = 13;
    // When the squared rotation angle drops below kSeriesThreshold, seventh-order Maclaurin series evaluate the
    // attitude logarithm and inverse left Jacobian without small-angle cancellation.
    inline constexpr double kSeriesThreshold = 1.2207031250000000e-04;
    static_assert(kSeriesThreshold * kSeriesThreshold * kSeriesThreshold * kSeriesThreshold ==
                  std::numeric_limits<double>::epsilon());

    template <class T>
    SRE_HD void stateResidual(const T *x, const double *reference, T *residual)
    {
        const T *qd = x + Qd, *qr = x + Qr;
        const double *qd_reference = reference + Qd, *qr_reference = reference + Qr;
        double reference_rotation[9];
        rotationMatrix(qr_reference, reference_rotation);

        const double reference_conjugate[4] = {-qr_reference[0], -qr_reference[1], -qr_reference[2], qr_reference[3]};
        T relative[4];
        multiply(reference_conjugate, qr, relative);
        if (value(relative[3]) < 0.0)
            for (int k = 0; k < 4; ++k) relative[k] = -relative[k];
        const T scalar = relative[3];
        const T vector_squared = relative[0] * relative[0] + relative[1] * relative[1] + relative[2] * relative[2];
        T scale;
        if (value(scalar) > 0.0 && value(vector_squared) <= kSeriesThreshold * value(scalar) * value(scalar))
        {
            const T ratio = vector_squared / (scalar * scalar), ratio_squared = ratio * ratio;
            scale = 2.0 / scalar * (1.0 - ratio / 3.0 + ratio_squared / 5.0 - ratio_squared * ratio / 7.0);
        }
        else
        {
            const T vector_norm = sqrt(vector_squared);
            scale = 2.0 * atan2(vector_norm, scalar) / vector_norm;
        }
        T rotation[3];
        for (int k = 0; k < 3; ++k) rotation[k] = scale * relative[k];

        T position[3], difference[3], translation[3];
        double reference_position[3];
        decodePosition(qd, qr, position);
        decodePosition(qd_reference, qr_reference, reference_position);
        for (int k = 0; k < 3; ++k) difference[k] = position[k] - reference_position[k];
        for (int r = 0; r < 3; ++r)
            translation[r] = reference_rotation[r] * difference[0] + reference_rotation[3 + r] * difference[1] +
                             reference_rotation[6 + r] * difference[2];

        const T angle_squared = rotation[0] * rotation[0] + rotation[1] * rotation[1] + rotation[2] * rotation[2];
        T coefficient;
        if (value(angle_squared) < kSeriesThreshold)
        {
            const T angle_fourth = angle_squared * angle_squared;
            coefficient =
                1.0 / 12.0 + angle_squared / 720.0 + angle_fourth / 30240.0 + angle_fourth * angle_squared / 1209600.0;
        }
        else
        {
            const T angle = sqrt(angle_squared), half = 0.5 * angle;
            coefficient = 1.0 / angle_squared - cos(half) / sin(half) / (2.0 * angle);
        }
        T first[3], second[3];
        cross(rotation, translation, first);
        cross(rotation, first, second);
        for (int k = 0; k < 3; ++k)
        {
            residual[RotationRow + k] = rotation[k];
            residual[PositionRow + k] = translation[k] - 0.5 * first[k] + coefficient * second[k];
        }

        T velocity_world[3], rate_world[3];
        rotateBodyToWorld(qr, x + V, velocity_world);
        rotateBodyToWorld(qr, x + Omega, rate_world);
        for (int r = 0; r < 3; ++r)
        {
            residual[VelocityRow + r] = reference_rotation[r] * velocity_world[0] +
                                        reference_rotation[3 + r] * velocity_world[1] +
                                        reference_rotation[6 + r] * velocity_world[2] - reference[V + r];
            residual[RateRow + r] = reference_rotation[r] * rate_world[0] + reference_rotation[3 + r] * rate_world[1] +
                                    reference_rotation[6 + r] * rate_world[2] - reference[Omega + r];
        }
        const T quaternion_squared = squaredNorm4(qr);
        residual[NormRow] = quaternion_squared - 1.0;
        residual[StudyRow] = (qr[0] * qd[0] + qr[1] * qd[1] + qr[2] * qd[2] + qr[3] * qd[3]) / quaternion_squared;
    }

    template <class T>
    SRE_HD T trackingCost(const T *x, const double *reference, const double *weight)
    {
        T residual[StateSize];
        stateResidual(x, reference, residual);
        T cost = T(0);
        for (int r = 0; r < StateSize; ++r)
            for (int k = 0; k < StateSize; ++k)
                cost += T(0.5) * residual[r] * T(weight[r * StateSize + k]) * residual[k];
        return cost;
    }

    template <int W>
    struct TrackingWork
    {
        TeamArray<double, StateSize * StateSize, W> jacobian, weighted_jacobian;
        TeamArray<double, StateSize, W> residual, weighted_residual;
        SRE_HD explicit TrackingWork(TeamArena<W> &arena)
            : jacobian(arena), weighted_jacobian(arena), residual(arena), weighted_residual(arena)
        {
        }
    };

    template <int W>
    SRE_HD void teamTrackingModel(const Team<W> &team, const double *x, const double *reference, const double *weight,
                                  double *hessian, double *gradient, TrackingWork<W> &w)
    {
        double *jacobian = w.jacobian.data(), *residual = w.residual.data();
        constexpr int Together = Team<W>::Width == 1 ? StateSize : 1;
        using Derivatives = Jet<Together>;
        team.forRange(0, StateSize / Together,
                      [&](int group)
                      {
                          const int first = group * Together;
                          Derivatives state[StateSize], error[StateSize];
                          for (int e = 0; e < StateSize; ++e) state[e] = Derivatives(x[e]);
                          for (int l = 0; l < Together; ++l) state[first + l].d[l] = 1.0;
                          stateResidual(state, reference, error);
                          for (int r = 0; r < StateSize; ++r)
                              for (int l = 0; l < Together; ++l) jacobian[r * StateSize + first + l] = error[r].d[l];
                          if (group == 0)
                              for (int r = 0; r < StateSize; ++r) residual[r] = error[r].a;
                      });
        team.sync();
        double *weighted_residual = w.weighted_residual.data();
        teamMultiply<StateSize, StateSize, StateSize>(team, weight, jacobian, w.weighted_jacobian.data());
        teamMultiply<StateSize, StateSize, StateSize, true>(team, jacobian, w.weighted_jacobian.data(), hessian);
        teamMultiply<StateSize, StateSize, 1>(team, weight, residual, weighted_residual);
        teamMultiply<StateSize, StateSize, 1, true>(team, jacobian, weighted_residual, gradient);
    }

    template <class T>
    SRE_HD T softplus(T x)
    {
        return x >= T(0) ? x + log1p(exp(-x)) : log1p(exp(x));
    }

    template <class T>
    SRE_HD T sigmoid(T x)
    {
        if (x >= T(0)) return T(1) / (T(1) + exp(-x));
        const T exponential = exp(x);
        return exponential / (T(1) + exponential);
    }

    template <class T>
    struct BoxBarrier
    {
        T upper_argument, lower_argument, inverse_width;
    };

    template <class T>
    SRE_HD BoxBarrier<T> boxBarrier(const Constants &c, int k, T u)
    {
        const T midpoint = T(0.5 * (c.control_lower_bounds[k] + c.control_upper_bounds[k]));
        const T inverse_width = T(2.0 / (c.control_upper_bounds[k] - c.control_lower_bounds[k]));
        const T normalized = (u - midpoint) * inverse_width, alpha = T(c.softplus_alpha);
        return {alpha * (normalized - T(1)), alpha * (T(-1) - normalized), inverse_width};
    }

    template <class T>
    SRE_HD T controlCost(const Constants &c, const T *u, const double *u_reference)
    {
        T command_residual[ControlSize];
        for (int k = 0; k < ControlSize; ++k) command_residual[k] = u[k] - T(u_reference[k]);
        T cost = T(0);
        for (int r = 0; r < ControlSize; ++r)
        {
            T sum = T(0);
            for (int k = 0; k < ControlSize; ++k) sum += T(c.command_weight[r * ControlSize + k]) * command_residual[k];
            cost += T(0.5) * command_residual[r] * sum;
        }
        for (int k = 0; k < ControlSize; ++k)
        {
            const BoxBarrier<T> barrier = boxBarrier(c, k, u[k]);
            const T upper = softplus(barrier.upper_argument), lower = softplus(barrier.lower_argument);
            cost += upper * upper + lower * lower;
        }
        return cost;
    }

    SRE_HD void controlModel(const Constants &c, const double *u, const double *u_reference, double *hessian,
                             double *gradient)
    {
        double command_residual[ControlSize];
        for (int k = 0; k < ControlSize; ++k) command_residual[k] = u[k] - u_reference[k];
        for (int r = 0; r < ControlSize; ++r)
        {
            double sum = 0.0;
            for (int k = 0; k < ControlSize; ++k)
            {
                sum += c.command_weight[r * ControlSize + k] * command_residual[k];
                hessian[r * ControlSize + k] = c.command_weight[r * ControlSize + k];
            }
            gradient[r] = sum;
        }
        const double alpha = c.softplus_alpha;
        for (int k = 0; k < ControlSize; ++k)
        {
            const BoxBarrier<double> barrier = boxBarrier(c, k, u[k]);
            const double upper = softplus(barrier.upper_argument), lower = softplus(barrier.lower_argument);
            const double upper_slope = sigmoid(barrier.upper_argument), lower_slope = sigmoid(barrier.lower_argument);
            const double inverse_width = barrier.inverse_width;
            gradient[k] += 2.0 * alpha * (upper * upper_slope - lower * lower_slope) * inverse_width;
            hessian[k * ControlSize + k] += 2.0 * alpha * alpha *
                                            (upper_slope * upper_slope + upper * upper_slope * (1.0 - upper_slope) +
                                             lower_slope * lower_slope + lower * lower_slope * (1.0 - lower_slope)) *
                                            inverse_width * inverse_width;
        }
    }
} // namespace sre::quadrotor
