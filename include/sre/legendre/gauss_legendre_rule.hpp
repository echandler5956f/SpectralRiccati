#pragma once

#include "sre/runtime/device_buffer.hpp"

namespace sre
{
    // Endpoint complements 1 - c_i and view widths c_j - c_{j-1} are tabulated in extended precision to avoid
    // cancellation near 0 and 1. Each node's angular offset is stored separately from its uniform base angle for the
    // same reason.
    class GaussLegendreRule
    {
    public:
        explicit GaussLegendreRule(int stages);

        int get_stage_count() const { return stages_; }
        const double *get_nodes() const { return nodes_.data(); }
        const double *get_complements() const { return complements_.data(); }
        const double *get_weights() const { return weights_.data(); }
        const double *get_view_widths() const { return view_widths_.data(); }
        const double *get_angle_offsets() const { return angle_offsets_.data(); }

    private:
        int stages_;
        DeviceBuffer<double> nodes_;
        DeviceBuffer<double> complements_;
        DeviceBuffer<double> weights_;
        DeviceBuffer<double> view_widths_;
        DeviceBuffer<double> angle_offsets_;
    };
} // namespace sre
