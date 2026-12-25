#pragma once

#include "sre/collocation/node_geometry.hpp"
#include "sre/lattice/condensation_tables.hpp"
#include "sre/lattice/lattice_phases.cuh"
#include "sre/lattice/lattice_storage.hpp"
#include "sre/lattice/view_stencils.cuh"
#include "sre/runtime/device_buffer.hpp"
#include "sre/scan/scan_plan.hpp"

#include <vector>

namespace sre
{
    template <class Real>
    class LatticeResources
    {
    public:
        LatticeResources(const void *stencils_kernel, const NodeGeometry &geometry, int batch, int rho, int depth)
            : shape_(batch, geometry.stages), plan_(batch, geometry.stages + 1, kScanChunk),
              device_plan_(std::vector<ScanPlan>{plan_}), view_widths_(geometry.view_widths),
              stencils_(stencils_kernel, geometry, rho), condensation_(rho, depth)
        {
        }

        const LatticeShape &get_shape() const { return shape_; }
        const ScanPlan &get_plan() const { return plan_; }
        LatticeTables<Real> tables() const
        {
            return {shape_,
                    {&plan_, device_plan_.data()},
                    view_widths_,
                    stencils_.get_first(),
                    stencils_.get_weights(),
                    condensation_.get_coefficients(),
                    condensation_.get_bounds()};
        }

    private:
        LatticeShape shape_;
        ScanPlan plan_;
        DeviceBuffer<ScanPlan> device_plan_;
        const double *view_widths_;
        ViewStencils stencils_;
        CondensationTables<Real> condensation_;
    };
} // namespace sre
