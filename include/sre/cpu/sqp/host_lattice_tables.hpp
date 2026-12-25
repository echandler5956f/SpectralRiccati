#pragma once

#include "sre/banded/candidate_coefficients.hpp"
#include "sre/banded/depth_bound_table.hpp"
#include "sre/collocation/node_geometry.hpp"
#include "sre/lattice/lattice_phases.cuh"
#include "sre/lattice/view_stencil.cuh"

#include <vector>

namespace sre::cpu
{
    // HostLatticeTables precomputes the local view stencils (46), candidate folding coefficients, and certified depth
    // bounds in host memory, pairing them with a single-chunk scan plan so LatticePhases reduces to the serial
    // recursions (48).
    template <class Real, int Rho, int Depth>
    class HostLatticeTables
    {
    public:
        HostLatticeTables(const NodeGeometry &geometry, int batch)
            : shape_(batch, geometry.stages), plan_(batch, shape_.views, shape_.views),
              view_widths_(geometry.view_widths), stencil_first_(shape_.views),
              stencil_weights_(std::size_t(Rho) * Nodes * shape_.views),
              coefficients_(candidateCoefficients<Real>(Rho, Depth)), bounds_(depthBoundTable({{Rho, Depth}}))
        {
            for (int v = 0; v < shape_.views; ++v)
            {
                const ViewStencil<Rho> stencil = viewStencil<Rho>(geometry, v);
                stencil_first_[v] = stencil.first;
                for (int k = 0; k < Rho; ++k)
                    for (int i = 0; i < Nodes; ++i)
                        stencil_weights_[(std::size_t(k) * Nodes + i) * shape_.views + v] = stencil.weights[k][i];
            }
        }

        const ScanPlan &get_plan() const { return plan_; }
        LatticeTables<Real> tables() const
        {
            return {shape_,
                    {&plan_, &plan_},
                    view_widths_,
                    stencil_first_.data(),
                    stencil_weights_.data(),
                    coefficients_.data(),
                    bounds_.data()};
        }

    private:
        static constexpr int Nodes = StencilWidth<Rho>;
        LatticeShape shape_;
        ScanPlan plan_;
        const double *view_widths_;
        std::vector<int> stencil_first_;
        std::vector<double> stencil_weights_;
        std::vector<Real> coefficients_;
        std::vector<float> bounds_;
    };
} // namespace sre::cpu
