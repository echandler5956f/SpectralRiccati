#include "fast/fast_transform.hpp"

#include "fast/window.hpp"

#include <algorithm>
#include <cstddef>

namespace sre::legendre
{
    FastTransform::FastTransform(const GaussLegendreRule &rule, int view_modes)
        : stages_(rule.get_stage_count()), view_modes_(view_modes), connection_(stages_),
          grid_(stages_, cosineGridHalfSize(stages_)), window_(deviceWindowTable()),
          sampler_(stages_, grid_.get_half_size(), rule.get_angle_offsets(), window_.data()),
          spreader_(stages_, grid_.get_half_size(), rule.get_angle_offsets(), rule.get_weights(), window_.data()),
          projector_(stages_, grid_.get_half_size(), view_modes, rule.get_angle_offsets(), window_.data())
    {
    }

    std::size_t FastTransform::get_workspace_bytes() const
    {
        return sizeof(double2) * (grid_.get_work_area_size() + ChunkFields * grid_.get_half_size()) +
               sizeof(double) * connection_.get_expansion_count();
    }

    FastTransform::Workspace FastTransform::carve(char *workspace) const
    {
        double2 *work_area = reinterpret_cast<double2 *>(workspace), *fine = work_area + grid_.get_work_area_size();
        return {work_area, fine, reinterpret_cast<double *>(fine + ChunkFields * grid_.get_half_size())};
    }

    StridedFields<double> FastTransform::coefficients(const Workspace &w) const
    {
        return {&w.fine->x, 2 * grid_.get_half_size(), 2};
    }

    void FastTransform::toFineGrid(const double *modes, int count, const Workspace &w, cudaStream_t stream) const
    {
        connection_.toChebyshev({modes, stages_, 1}, coefficients(w), count, w.expansions, stream);
        grid_.toGrid(w.fine, count, w.work_area, stream);
    }

    void FastTransform::synthesize(const double *modes, double *values, const BatchItems &fields, char *workspace,
                                   cudaStream_t stream) const
    {
        requireSeparate(modes, values);
        const Workspace w = carve(workspace);
        const int total = int(fields.count);
        for (int first = 0; first < total; first += ChunkFields)
        {
            const int count = std::min(ChunkFields, total - first);
            const std::size_t at = static_cast<std::size_t>(first) * stages_;
            toFineGrid(modes + at, count, w, stream);
            sampler_.sample(w.fine, values + at, {fields, first, count}, stream);
        }
    }

    void FastTransform::analyze(const double *values, double *modes, const BatchItems &fields, char *workspace,
                                cudaStream_t stream) const
    {
        requireSeparate(values, modes);
        const Workspace w = carve(workspace);
        const int total = int(fields.count);
        for (int first = 0; first < total; first += ChunkFields)
        {
            const int count = std::min(ChunkFields, total - first);
            const std::size_t at = static_cast<std::size_t>(first) * stages_;
            spreader_.spread(values + at, w.fine, count, stream);
            grid_.fromGrid(w.fine, count, w.work_area, stream);
            const StridedFields<double> chebyshev = coefficients(w);
            connection_.fromChebyshev({chebyshev.data, chebyshev.pitch, chebyshev.stride}, {modes + at, stages_, 1},
                                      {fields, first, count}, w.expansions, stream);
        }
    }

    void FastTransform::projectViews(const double *modes, double *local, const BatchItems &fields, char *workspace,
                                     cudaStream_t stream) const
    {
        requireSeparate(modes, local);
        const Workspace w = carve(workspace);
        const int total = int(fields.count);
        for (int first = 0; first < total; first += ChunkFields)
        {
            const int count = std::min(ChunkFields, total - first);
            toFineGrid(modes + static_cast<std::size_t>(first) * stages_, count, w, stream);
            projector_.project(w.fine, local + static_cast<std::size_t>(first) * view_modes_ * (stages_ + 1),
                               {fields, first, count}, stream);
        }
    }

    std::size_t FastTransform::get_device_bytes() const
    {
        return connection_.get_device_bytes() + grid_.get_device_bytes() + projector_.get_device_bytes() +
               sizeof(double) * window_.size();
    }
} // namespace sre::legendre
