// Upstream CGPOPS NLP sources include cgpops_gov.hpp directly by name.
// These callbacks encode the Section VIII-A orbital transfer of (57) across double, HyperDual, and Bicomplex scalars.
#ifndef CGPOPS_GOV_HPP
#define CGPOPS_GOV_HPP

#include "cgpopsAuxExt.hpp"
#include "cgpopsFuncDec.hpp"
#include "nlpGlobVarExt.hpp"

namespace orbit
{
    constexpr double kHorizon = 12000.0;
    constexpr double kThrust = 5e-5;
    constexpr double kSteeringWeight = 0.1;
    constexpr double kTargetSpeedScale = 2.449489742783178;

    template <class Equation, class Base>
    struct PhaseEquation : Base
    {
        void eval_eq(double &lhs, double *x, double *u, double &, double *, double *) override
        {
            Equation::evaluate(lhs, x, u);
        }
        void eval_eq(HyperDual &lhs, HyperDual *x, HyperDual *u, HyperDual &, HyperDual *, HyperDual *) override
        {
            Equation::evaluate(lhs, x, u);
        }
        void eval_eq(Bicomplex &lhs, Bicomplex *x, Bicomplex *u, Bicomplex &, Bicomplex *, Bicomplex *) override
        {
            Equation::evaluate(lhs, x, u);
        }
    };

    struct RadiusRate : PhaseEquation<RadiusRate, OrdinaryDifferentialEq>
    {
        template <class T>
        static void evaluate(T &lhs, T *x, T *)
        {
            lhs = 1.0 * x[1];
        }
    };
    struct RadialSpeedRate : PhaseEquation<RadialSpeedRate, OrdinaryDifferentialEq>
    {
        template <class T>
        static void evaluate(T &lhs, T *x, T *u)
        {
            lhs = x[2] * x[2] / x[0] - 1.0 / (x[0] * x[0]) + kThrust * sin(u[0]);
        }
    };
    struct TangentialSpeedRate : PhaseEquation<TangentialSpeedRate, OrdinaryDifferentialEq>
    {
        template <class T>
        static void evaluate(T &lhs, T *x, T *u)
        {
            lhs = -1.0 * x[1] * x[2] / x[0] + kThrust * cos(u[0]);
        }
    };
    struct AngleRate : PhaseEquation<AngleRate, OrdinaryDifferentialEq>
    {
        template <class T>
        static void evaluate(T &lhs, T *x, T *)
        {
            lhs = x[2] / x[0];
        }
    };

    struct SteeringCost : PhaseEquation<SteeringCost, IntegrandEq>
    {
        template <class T>
        static void evaluate(T &lhs, T *, T *u)
        {
            T half_sine = sin(0.5 * u[0]);
            lhs = (2.0 * kSteeringWeight / kHorizon) * half_sine * half_sine;
        }
    };

    struct Objective : ObjectiveEq
    {
        void eval_eq(double &lhs, double **, double **xf, double **q, double **, double **, double *, double *) override
        {
            evaluate(lhs, xf, q);
        }
        void eval_eq(HyperDual &lhs, HyperDual **, HyperDual **xf, HyperDual **q, HyperDual **, HyperDual **,
                     HyperDual *, HyperDual *) override
        {
            evaluate(lhs, xf, q);
        }
        void eval_eq(Bicomplex &lhs, Bicomplex **, Bicomplex **xf, Bicomplex **q, Bicomplex **, Bicomplex **,
                     Bicomplex *, Bicomplex *) override
        {
            evaluate(lhs, xf, q);
        }
        template <class T>
        static void evaluate(T &lhs, T **xf, T **q)
        {
            T *x = xf[0];
            T radius = x[0] / 6.0 - 1.0, radial_speed = 1.0 * x[1], speed = kTargetSpeedScale * x[2] - 1.0;
            lhs = 0.5 * (radius * radius + radial_speed * radial_speed + speed * speed) + q[0][0];
        }
    };
} // namespace orbit

#endif
