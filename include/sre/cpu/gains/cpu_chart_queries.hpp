#pragma once

#include "sre/collocation/legendre_rows.hpp"
#include "sre/collocation/node_geometry.hpp"
#include "sre/cpu/mapping/cpu_mapping.hpp"
#include "sre/cpu/mapping/row_transform.hpp"
#include "sre/cpu/rows/table_product.hpp"
#include "sre/gains/chart_phases.cuh"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace sre::cpu
{
    // CpuChartQueries evaluates the rational HJB gain chart (49) at fixed query times in host memory.
    template <int N, int M>
    class CpuChartQueries
    {
    public:
        CpuChartQueries(const NodeGeometry &geometry, const RowTransform &transform, const std::vector<double> &times)
            : stages_(geometry.stages), queries_(int(times.size())), basis_(times.size() * geometry.stages),
              nodal_(std::size_t(Together) * geometry.stages), values_(std::size_t(Fields + Together) * times.size()),
              gains_(times.size() * N * M)
        {
            std::vector<double> values(stages_);
            for (int q = 0; q < queries_; ++q)
            {
                transform.product(Product::Synthesis, legendreRow(stages_, times[q]).data(), values.data(), 1);
                for (int i = 0; i < stages_; ++i)
                    basis_[std::size_t(i) * queries_ + q] = values[i] * geometry.weights[i];
            }
        }

        void evaluate(const ChartArrays<N, M> &chart)
        {
            for (int f = 0; f < Fields; f += Together)
            {
                for (int t = 0; t < Together; ++t)
                {
                    const double *field = chart.nodal + long(std::min(f + t, Fields - 1)) * stages_;
                    for (int i = 0; i < stages_; ++i) nodal_[std::size_t(i) * Together + t] = field[i];
                }
                TableProduct::apply(nodal_.data(), stages_, basis_.data(), queries_, queries_,
                                    values_.data() + std::size_t(f) * queries_, queries_);
            }
            for (int q = 0; q < queries_; ++q)
                runItem(ChartGains<N, M>{queries_, {values_.data()}, gains_.data()}, q, 0);
        }

        const std::vector<double> &get_gains() const { return gains_; }

    private:
        static constexpr int Fields = ChartArrays<N, M>::Fields, Together = TableProduct::Fields;

        int stages_, queries_;
        std::vector<double> basis_, nodal_, values_, gains_;
    };
} // namespace sre::cpu
