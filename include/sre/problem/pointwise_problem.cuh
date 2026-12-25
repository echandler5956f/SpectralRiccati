#pragma once

#include "sre/linalg/double_float.hpp"
#include "sre/linalg/elementary_functions.hpp"
#include "sre/linalg/matrix.hpp"
#include "sre/problem/stage_model.hpp"
#include "sre/team/team.cuh"

#include <concepts>

namespace sre
{
    // Reference trajectories, physical constants, and time enter through parameters p(t), sampled at the Gauss nodes
    // and at the horizon end.
    struct ProblemParameters
    {
        int stages;
        double *stage, *terminal;
    };

    template <class Model>
    using ModelStage = StageArrays<Model::State, Model::Control>;

    template <class Model, class Real>
    concept HasModelValues = requires(const Real *x, const Real *u, const Real *p, Real *dynamics, Real &cost) {
        Model::evaluate(x, u, p, dynamics, cost);
        Model::terminalCost(x, p, cost);
    };

    template <class Model>
    concept IsPointwiseModel = HasModelValues<Model, double> && HasModelValues<Model, DoubleFloat> &&
                               requires(const double *x, const double *u, const double *costate, const double *p,
                                        const ModelStage<Model> &stage, const TerminalArrays<Model::State> &terminal) {
                                   { Model::Parameters } -> std::convertible_to<int>;
                                   Model::linearize(x, u, costate, p, stage);
                                   Model::terminal(x, p, terminal);
                               };

    // PointwiseProblem lifts scalar functions of (x, u, p), such as those generated from symbolic dynamics and costs,
    // to the batched team callbacks of IsOptimalControlProblem.
    template <IsPointwiseModel Model>
    struct PointwiseProblem
    {
        static constexpr int State = Model::State, Control = Model::Control, Parameters = Model::Parameters;
        using Data = ProblemParameters;

        template <int W>
        struct Work
        {
            SRE_HD explicit Work(TeamArena<W> &) {}
        };

        template <int W>
        SRE_HD static void linearize(const Team<W> &team, const Data &data, int b, int i, int, const double *x,
                                     const double *u, const double *costate, const StageArrays<State, Control> &stage,
                                     Work<W> &)
        {
            if (team.lane == 0) Model::linearize(x, u, costate, stageParameters<double>(data, b, i).v, stage);
        }
        template <int W>
        SRE_HD static void terminal(const Team<W> &team, const Data &data, int b, int, const double *x,
                                    const TerminalArrays<State> &terminal, Work<W> &)
        {
            if (team.lane == 0) Model::terminal(x, terminalParameters<double>(data, b).v, terminal);
        }

        template <class Real>
        SRE_HD static StageValue<State, Real> evaluate(const Data &data, int b, int i, const Vector<Real, State> &x,
                                                       const Vector<Real, Control> &u)
        {
            StageValue<State, Real> value;
            Model::evaluate(x.entries, u.entries, stageParameters<Real>(data, b, i).v, value.dynamics.entries,
                            value.cost);
            return value;
        }
        template <class Real>
        SRE_HD static Real terminalCost(const Data &data, int b, const Vector<Real, State> &x)
        {
            Real cost;
            Model::terminalCost(x.entries, terminalParameters<Real>(data, b).v, cost);
            return cost;
        }

    private:
        // Adding one trailing slot avoids zero-length C++ arrays when Parameters == 0.
        template <class Real>
        struct ParameterEntries
        {
            Real v[Parameters + 1];
        };

        template <class Real>
        SRE_HD static ParameterEntries<Real> stageParameters(const Data &data, int b, int i)
        {
            ParameterEntries<Real> p;
            for (int e = 0; e < Parameters; ++e)
                p.v[e] = Real(data.stage[(long(b) * Parameters + e) * data.stages + i]);
            return p;
        }
        template <class Real>
        SRE_HD static ParameterEntries<Real> terminalParameters(const Data &data, int b)
        {
            ParameterEntries<Real> p;
            for (int e = 0; e < Parameters; ++e) p.v[e] = Real(data.terminal[long(b) * Parameters + e]);
            return p;
        }
    };
} // namespace sre
