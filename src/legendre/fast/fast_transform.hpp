#pragma once

#include "fast/connection.hpp"
#include "fast/cosine_grid.hpp"
#include "fast/node_sampler.hpp"
#include "fast/node_spreader.hpp"
#include "fast/view_projector.hpp"
#include "sre/legendre/legendre_transform.hpp"
#include "sre/runtime/device_buffer.hpp"

#include <cuda_runtime.h>

#include <cstddef>

namespace sre::legendre
{
    // FastTransform evaluates the O(s log s) modal-nodal transforms and local view projections of Section VI-E above
    // DenseMaxStages by chaining Connection, CosineGrid, and the Kaiser-Bessel NUFFT operators. Fields stream
    // ChunkFields at a time through the caller's workspace.
    class FastTransform final : public LegendreTransform
    {
    public:
        FastTransform(const GaussLegendreRule &rule, int view_modes);

        void synthesize(const double *modes, double *values, const BatchItems &fields, char *workspace,
                        cudaStream_t stream) const override;
        void analyze(const double *values, double *modes, const BatchItems &fields, char *workspace,
                     cudaStream_t stream) const override;
        void projectViews(const double *modes, double *local, const BatchItems &fields, char *workspace,
                          cudaStream_t stream) const override;

        std::size_t get_workspace_bytes() const override;
        std::size_t get_device_bytes() const;

    private:
        struct Workspace
        {
            double2 *work_area, *fine;
            double *expansions;
        };

        Workspace carve(char *workspace) const;
        StridedFields<double> coefficients(const Workspace &w) const;
        void toFineGrid(const double *modes, int count, const Workspace &w, cudaStream_t stream) const;

        int stages_;
        int view_modes_;
        Connection connection_;
        CosineGrid grid_;
        DeviceBuffer<double> window_;
        NodeSampler sampler_;
        NodeSpreader spreader_;
        ViewProjector projector_;
    };
} // namespace sre::legendre
