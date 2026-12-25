#include "tracking_ocp.hpp"

#include "../../flight/shooting/weight_diagonals.hpp"
#include "solver_options.hpp"

#include <Eigen/LU>

#include <algorithm>
#include <numeric>

namespace acados_mpc
{
    namespace
    {
        template <int Size>
        std::array<double, Size * Size> denseWeight(const Eigen::Matrix<double, Size, 1> &diagonal)
        {
            const Eigen::Matrix<double, Size, Size> matrix = diagonal.asDiagonal();
            std::array<double, Size * Size> dense{};
            std::copy_n(matrix.data(), dense.size(), dense.data());
            return dense;
        }

        Eigen::Matrix<double, kRunningRows, 1> runningDiagonal(const flight::TrackingWeights &weights)
        {
            Eigen::Matrix<double, kRunningRows, 1> diagonal;
            diagonal << flight::trackingDiagonal(weights), flight::effortDiagonal(weights);
            return diagonal;
        }
    } // namespace

    TrackingOcp::TrackingOcp(const flight::Vehicle &vehicle, const flight::TrackingWeights &weights, double horizon,
                             int intervals)
        : intervals_(intervals), interval_(horizon / static_cast<double>(intervals)), dynamics_(vehicle),
          running_weight_(denseWeight(runningDiagonal(weights))),
          terminal_weight_(denseWeight(flight::trackingDiagonal(weights)))
    {
        for (int stage = 0; stage < intervals_; ++stage)
            running_costs_.push_back(std::make_unique<StageCost<kRunningRows>>());

        acados_.plan.reset(ocp_nlp_plan_create(intervals_));
        planSolver(*acados_.plan, intervals_);
        acados_.config.reset(ocp_nlp_config_create(*acados_.plan));
        acados_.dimensions.reset(ocp_nlp_dims_create(acados_.config.get()));
        setDimensions();
        acados_.input.reset(ocp_nlp_in_create(acados_.config.get(), acados_.dimensions.get()));
        acados_.output.reset(ocp_nlp_out_create(acados_.config.get(), acados_.dimensions.get()));
        acados_.sensitivity.reset(ocp_nlp_out_create(acados_.config.get(), acados_.dimensions.get()));
        setModels();
        setConstraints(vehicle);
        acados_.options.reset(ocp_nlp_solver_opts_create(acados_.config.get(), acados_.dimensions.get()));
        setSolverOptions(acados_, intervals_);
        acados_.solver.reset(ocp_nlp_solver_create(acados_.config.get(), acados_.dimensions.get(),
                                                   acados_.options.get(), acados_.input.get()));
        requireSuccess(ocp_nlp_precompute(acados_.solver.get(), acados_.input.get(), acados_.output.get()),
                       "precomputation");
    }

    void TrackingOcp::setInitialState(const State &state)
    {
        State bound = state;
        setConstraint(0, "lbx", bound.data());
        setConstraint(0, "ubx", bound.data());
    }

    void TrackingOcp::setReference(const flight::ShootingReference &reference)
    {
        for (int stage = 0; stage < intervals_; ++stage)
        {
            running_costs_[stage]->reference_state = reference.states[stage];
            running_costs_[stage]->reference_control = reference.controls[stage];
        }
        terminal_cost_.reference_state = reference.states.back();
    }

    State TrackingOcp::state(int stage) const
    {
        State state;
        ocp_nlp_out_get(acados_.config.get(), acados_.dimensions.get(), acados_.output.get(), stage, "x", state.data());
        return state;
    }

    Control TrackingOcp::control(int stage) const
    {
        Control control;
        ocp_nlp_out_get(acados_.config.get(), acados_.dimensions.get(), acados_.output.get(), stage, "u",
                        control.data());
        return control;
    }

    void TrackingOcp::setState(int stage, State state)
    {
        ocp_nlp_out_set(acados_.config.get(), acados_.dimensions.get(), acados_.output.get(), acados_.input.get(),
                        stage, "x", state.data());
    }

    void TrackingOcp::setControl(int stage, Control control)
    {
        ocp_nlp_out_set(acados_.config.get(), acados_.dimensions.get(), acados_.output.get(), acados_.input.get(),
                        stage, "u", control.data());
    }

    bool TrackingOcp::step()
    {
        return ocp_nlp_solve(acados_.solver.get(), acados_.input.get(), acados_.output.get()) == ACADOS_SUCCESS;
    }

    // Parametric KKT differentiation gives the state and control sensitivities dx_i/dx_0 and du_i/dx_0 with respect
    // to the initial state x_0. Right-dividing recovers the local stage feedback gain K_i = (du_i/dx_0) (dx_i/dx_0)^-1.
    std::vector<Gain> TrackingOcp::gains()
    {
        std::vector<Eigen::Matrix<double, kStates, kStates>> state_sensitivities(intervals_);
        std::vector<Gain> gains(intervals_);
        char initial_state[] = "ex";
        const auto read = [this](int stage, const char *field, double *column)
        {
            ocp_nlp_out_get(acados_.config.get(), acados_.dimensions.get(), acados_.sensitivity.get(), stage, field,
                            column);
        };
        for (int index = 0; index < kStates; ++index)
        {
            ocp_nlp_eval_param_sens(acados_.solver.get(), initial_state, 0, index, acados_.sensitivity.get());
            for (int stage = 0; stage < intervals_; ++stage)
            {
                read(stage, "x", state_sensitivities[stage].col(index).data());
                read(stage, "u", gains[stage].col(index).data());
            }
        }
        for (int stage = 0; stage < intervals_; ++stage)
            gains[stage] =
                state_sensitivities[stage].transpose().partialPivLu().solve(gains[stage].transpose()).transpose();
        return gains;
    }

    void TrackingOcp::setDimensions()
    {
        const auto set = [this](const char *field, int running, int terminal)
        {
            std::vector<int> sizes(intervals_ + 1, running);
            sizes.back() = terminal;
            ocp_nlp_dims_set_opt_vars(acados_.config.get(), acados_.dimensions.get(), field, sizes.data());
        };
        set("nx", kStates, kStates);
        set("nu", kControls, 0);
        set("nz", 0, 0);
        set("ns", 0, 0);
        for (int stage = 0; stage <= intervals_; ++stage)
        {
            const bool terminal = stage == intervals_;
            int residual = terminal ? kTrackingRows : kRunningRows;
            ocp_nlp_dims_set_cost(acados_.config.get(), acados_.dimensions.get(), stage, "ny", &residual);
            const auto set_constraints = [&](const char *field, int count)
            { ocp_nlp_dims_set_constraints(acados_.config.get(), acados_.dimensions.get(), stage, field, &count); };
            // Pinning x_0 as an explicit equality constraint via nbxe makes HPIPM eliminate it directly. Two-sided
            // inequality bounds would otherwise corrupt parametric sensitivities with interior-point barrier slacks.
            const int fixed_states = stage == 0 ? kStates : 0;
            set_constraints("nbx", fixed_states);
            set_constraints("nbxe", fixed_states);
            set_constraints("nbu", terminal ? 0 : kControls);
            set_constraints("ng", 0);
            set_constraints("nh", 0);
        }
    }

    void TrackingOcp::setModels()
    {
        std::array<double, kRunningRows> zero{};
        for (int stage = 0; stage < intervals_; ++stage)
        {
            ocp_nlp_in_set(acados_.config.get(), acados_.dimensions.get(), acados_.input.get(), stage, "Ts",
                           &interval_);
            setCost(stage, "nls_y_fun", &running_costs_[stage]->value.api);
            setCost(stage, "nls_y_fun_jac", &running_costs_[stage]->value_jacobian.api);
            setCost(stage, "y_ref", zero.data());
            setCost(stage, "W", running_weight_.data());
            setCost(stage, "scaling", &interval_);
            setDynamics(stage, "impl_dae_fun", &dynamics_.value.api);
            setDynamics(stage, "impl_dae_fun_jac_x_xdot_z", &dynamics_.value_state_jacobian.api);
            setDynamics(stage, "impl_dae_jac_x_xdot_u", &dynamics_.jacobians.api);
        }
        double terminal_scaling = 1.0;
        setCost(intervals_, "nls_y_fun", &terminal_cost_.value.api);
        setCost(intervals_, "nls_y_fun_jac", &terminal_cost_.value_jacobian.api);
        setCost(intervals_, "y_ref", zero.data());
        setCost(intervals_, "W", terminal_weight_.data());
        setCost(intervals_, "scaling", &terminal_scaling);
    }

    void TrackingOcp::setConstraints(const flight::Vehicle &vehicle)
    {
        std::array<int, kStates> indices{};
        std::iota(indices.begin(), indices.end(), 0);
        State level = State::Zero();
        level(flight::kAttitude + 3) = 1.0;
        setConstraint(0, "idxbx", indices.data());
        setConstraint(0, "idxbxe", indices.data());
        setInitialState(level);
        Control lower = vehicle.lower_limits, upper = vehicle.upper_limits;
        for (int stage = 0; stage < intervals_; ++stage)
        {
            setConstraint(stage, "idxbu", indices.data());
            setConstraint(stage, "lbu", lower.data());
            setConstraint(stage, "ubu", upper.data());
        }
    }

    void TrackingOcp::setCost(int stage, const char *field, void *value)
    {
        requireSuccess(ocp_nlp_cost_model_set(acados_.config.get(), acados_.dimensions.get(), acados_.input.get(),
                                              stage, field, value),
                       std::string("setting the cost's ") + field);
    }

    void TrackingOcp::setDynamics(int stage, const char *field, void *value)
    {
        requireSuccess(ocp_nlp_dynamics_model_set(acados_.config.get(), acados_.dimensions.get(), acados_.input.get(),
                                                  stage, field, value),
                       std::string("setting the dynamics' ") + field);
    }

    void TrackingOcp::setConstraint(int stage, const char *field, void *value)
    {
        ocp_nlp_constraints_model_set(acados_.config.get(), acados_.dimensions.get(), acados_.input.get(),
                                      acados_.output.get(), stage, field, value);
    }
} // namespace acados_mpc
