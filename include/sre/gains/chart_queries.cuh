#pragma once

#include "sre/collocation/legendre_rows.hpp"
#include "sre/collocation/node_geometry.hpp"
#include "sre/gains/rational_chart.cuh"
#include "sre/legendre/legendre_transform.hpp"
#include "sre/runtime/batch_storage.hpp"
#include "sre/runtime/device_buffer.hpp"
#include "sre/team/team_launch.cuh"

#include <cuda_runtime.h>

#include <vector>

namespace sre
{
    template <int N, int M>
    struct ChartSeries
    {
        static constexpr int F = N * N + M * N;
        int stages, count;
        long rows;
        const double *fields, *basis;
        ItemField<double, F> values;

        template <int W>
        struct Work
        {
            SRE_HD explicit Work(TeamArena<W> &) {}
        };

        template <int W>
        SRE_HD void operator()(const Team<W> &team, int item, int, Work<W> &) const
        {
            const long t = item, row = t / F, s = stages;
            const int e = int(t % F), b = int(row / count);
            const double *field = fields + (long(b) * F + e) * s, *p = basis + row * s;
            double sum = 0;
            team.forRange(0, stages, [&](int k) { sum += field[k] * p[k]; });
            sum = team.sum(sum);
            if (team.lane == 0) values(0, e, rows, row) = sum;
        }
    };

    template <int N, int M>
    class ChartQueries
    {
    public:
        static constexpr int Fields = N * N + M * N;
        static constexpr int W = TeamWidthFor<N, double>;
        static constexpr int SeriesWidth = 32;

        // Cardinal Lagrange weights absorb quadrature analysis at setup so fixed-time queries evaluate gains directly
        // from nodal chart values without per-tick modal analysis.
        ChartQueries(const NodeGeometry &geometry, const LegendreTransform &transform, const std::vector<double> &times)
            : rows_(long(times.size())), stages_(geometry.stages), basis_(times.size() * geometry.stages),
              values_(times.size() * Fields), gains_(times.size() * M * N)
        {
            std::vector<double> rows;
            for (double c : times)
            {
                const std::vector<double> row = legendreRow(stages_, c);
                rows.insert(rows.end(), row.begin(), row.end());
            }
            DeviceBuffer<double> modes(rows.size()), values(rows.size());
            DeviceBuffer<char> workspace(transform.get_workspace_bytes());
            modes.upload(rows);
            transform.synthesize(modes.data(), values.data(), {rows_}, workspace.data(), nullptr);
            rows = values.download();
            const std::vector<double> weights = download(geometry.weights, stages_);
            for (long r = 0; r < rows_; ++r)
                for (int i = 0; i < stages_; ++i) rows[r * stages_ + i] *= weights[i];
            basis_.upload(rows);
        }

        void evaluate(const RationalChart<N, M> &chart, cudaStream_t stream)
        {
            const int count = int(rows_ / chart.get_batch());
            launchTeams<SeriesWidth>(
                rows_ * Fields,
                ChartSeries<N, M>{stages_, count, rows_, chart.get_nodal(), basis_.data(), {values_.data()}}, stream);
            launchTeams<W>(rows_, ChartGains<N, M>{rows_, {values_.data()}, gains_.data()}, stream);
        }

        const DeviceBuffer<double> &get_gains() const { return gains_; }

    private:
        long rows_;
        int stages_;
        DeviceBuffer<double> basis_;
        DeviceBuffer<double> values_;
        DeviceBuffer<double> gains_;
    };
} // namespace sre
