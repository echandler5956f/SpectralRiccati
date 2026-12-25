#pragma once

#include "host_window.hpp"
#include "plan_warm_start.hpp"

#include "../controller/rti_settings.hpp"
#include "../model/quadrotor_problem.cuh"

#include "sre/cpu/gains/cpu_chart_queries.hpp"
#include "sre/cpu/runtime/floating_point_scopes.hpp"
#include "sre/cpu/sqp/cpu_newton_sqp.hpp"
#include "sre/legendre/host_legendre.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace sre::quadrotor
{
    // CpuRtiController executes the 1 kHz receding-horizon SQP-RTI tick of Section VIII-B on CPU worker threads,
    // pairing an FP32 lattice preconditioner with FP64 outer collocation arithmetic.
    template <int Rho, int Depth, class Step>
    class CpuRtiController final : public RtiControl
    {
    public:
        CpuRtiController(const Constants &constants, const ControllerSettings &settings, const HostWindow &reference,
                         int threads)
            : settings_(settings), constants_(constants), reference_(reference), legendre_(settings.stages, Rho),
              transform_(legendre_.tables()), reference_states_(std::size_t(StateSize) * settings.stages),
              reference_controls_(std::size_t(ControlSize) * settings.stages), warm_start_(settings.stages),
              queries_(legendre_.geometry(), transform_, gainTimes(settings)),
              sqp_(legendre_.geometry(), legendre_.tables(), 1, rtiSettings(settings),
                   {&constants_, reference_states_.data(), reference_controls_.data(), boundary_.data(),
                    settings.stages},
                   threads)
        {
            sqp_.get_storage().horizons[0] = settings.horizon;
        }

        void start() override { warm_start_.clear(); }

        RtiTick tick(double t0, const std::array<double, StateSize> &x0) override
        {
            const cpu::FlushSubnormals flush;
            const cpu::ThreadTeam::Session session = sqp_.openSession();
            const auto &a = sqp_.get_storage();
            double *initial_states = a.initial_states.data;
            std::copy(x0.begin(), x0.end(), initial_states);
            const ReferenceTargets targets{settings_.stages,
                                           &constants_,
                                           legendre_.geometry().nodes,
                                           a.horizons,
                                           &t0,
                                           reference_states_.data(),
                                           reference_controls_.data(),
                                           boundary_.data()};
            reference_.sample(targets);
            const std::array<double, 4> first_pose = alignPoses(targets, initial_states);
            warm_start_.sample(targets, first_pose, a.rates.data, a.controls.data);
            sqp_.run();
            transform_.product(Product::Analysis, a.rates.data, warm_start_.rateModes(), StateSize);
            transform_.product(Product::Analysis, a.controls.data, warm_start_.controlModes(), ControlSize);
            warm_start_.setPlan(t0, initial_states);
            queries_.evaluate(sqp_.get_chart());
            const double *row = sqp_.get_results().history;
            return {{{t0, settings_.horizon, settings_.stages, initial_states, warm_start_.rateModes(),
                      warm_start_.controlModes()},
                     {t0, settings_.gain_spacing, settings_.gain_samples, queries_.get_gains().data()}},
                    int(row[kHistoryKrylov]),
                    row[kHistoryKrylovConverged] != 0.0};
        }

    private:
        ControllerSettings settings_;
        Constants constants_;
        const HostWindow &reference_;
        HostLegendre legendre_;
        cpu::RowTransform transform_;
        std::vector<double> reference_states_, reference_controls_;
        std::array<double, StateSize> boundary_{};
        PlanWarmStart warm_start_;
        cpu::CpuChartQueries<StateSize, ControlSize> queries_;
        cpu::CpuNewtonSqp<QuadrotorTracking, Rho, Depth, Step, float> sqp_;
    };
} // namespace sre::quadrotor
