#pragma once

#include "sre/gains/chart_phases.cuh"
#include "sre/runtime/batch_storage.hpp"

namespace sre
{
    // RationalChart owns the batched nodal dual-chart buffers of Section VI-F, storing X_i and the control-projected
    // numerator -R_i^{-1} (B_i^T Y_i + S_i^T X_i) formed from (X_i, Y_i) in (35) and (49). Calling phases() binds the
    // lattice's backward Riccati and forward Kalman scans into ChartPhases to update the chart after each SQP step.
    template <int N, int M>
    class RationalChart
    {
    public:
        static constexpr int Fields = ChartArrays<N, M>::Fields;

        RationalChart(int batch, int stages) : batch_(batch), arrays_(ChartArrays<N, M>{stages}, batch) {}

        template <class L>
        ChartPhases<N, M, L> phases(const L *value_hessians, const L *filter_covariances,
                                    const double *control_jacobians, const double *cross_hessians,
                                    const double *inverse_control_hessians) const
        {
            return {value_hessians, filter_covariances,       control_jacobians,
                    cross_hessians, inverse_control_hessians, arrays_.get_arrays()};
        }

        const ChartArrays<N, M> &get_arrays() const { return arrays_.get_arrays(); }
        int get_batch() const { return batch_; }
        int get_stages() const { return arrays_.get_arrays().stages; }
        const double *get_nodal() const { return arrays_.get_arrays().nodal; }

    private:
        int batch_;
        BatchStorage<ChartArrays<N, M>> arrays_;
    };
} // namespace sre
