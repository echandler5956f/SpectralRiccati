#include "fast/view_projector.hpp"

#include "fast/field_chunk.hpp"
#include "fast/grid_position.cuh"
#include "fast/window.hpp"
#include "fast/window_taps.cuh"
#include "host/legendre_series.hpp"
#include "rule/host_rule.hpp"
#include "sre/legendre/view_quadrature.hpp"
#include "sre/runtime/cuda_check.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace sre::legendre
{
    namespace
    {
        constexpr int ThreadsPerBlock = 128;
        constexpr int NewtonSteps = 4;
        constexpr int MaxViewsPerBlock = 32;
        constexpr std::size_t kBlockSharedBytes = 32 * 1024;

        struct ViewLayout
        {
            GridLayout grid;
            int view_modes;
            int points;
            int view_slots;
            int views_per_block;
            int window_capacity;
        };

        struct BlockViews
        {
            double *window;
            double *weights;
            int *base;
        };

        __device__ BlockViews blockViews(double *shared, const ViewLayout &layout, int fields)
        {
            double *weights = shared + fields * layout.window_capacity;
            return {shared, weights,
                    reinterpret_cast<int *>(weights + layout.view_modes * layout.view_slots * layout.views_per_block)};
        }

        __host__ std::size_t blockViewsBytes(const ViewLayout &layout, int fields)
        {
            return sizeof(double) * (static_cast<std::size_t>(fields) * layout.window_capacity +
                                     layout.view_modes * layout.view_slots * layout.views_per_block) +
                   sizeof(int) * layout.views_per_block;
        }

        // Solving sin(u) sin(a + u) = t sin(gap / 2) sin(a + gap / 2) for the angular increment 2u above lower node
        // angle a preserves full endpoint precision in fine-grid sample units.
        __global__ void viewShifts(long stages, long half_size, int points, long count, const double *abscissae,
                                   const double *angle_offsets, double *shifts)
        {
            const long e = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x;
            if (e >= count) return;
            const long view = e / points;
            const double t = abscissae[e % points];
            const double samples_per_radian = 2.0 * half_size / kGridPi;
            if (view == 0)
            {
                const double first_angle = 3.0 * kGridPi / (4 * stages + 2) + angle_offsets[0];
                shifts[e] = 2.0 * asin(sqrt(t) * sin(0.5 * first_angle)) * samples_per_radian;
                return;
            }
            const long below = view - 1;
            const double a = (4 * below + 3) * kGridPi / (4 * stages + 2) + angle_offsets[below];
            const double gap = 2.0 * kGridPi / (2 * stages + 1) + angle_offsets[below + 1] - angle_offsets[below];
            const double product = t * sin(0.5 * gap) * sin(a + 0.5 * gap);
            const double small = t * (0.5 * gap) * (a + 0.5 * gap);
            double u = 2.0 * small / (a + sqrt(a * a + 4.0 * small));
#pragma unroll
            for (int step = 0; step < NewtonSteps; ++step) u -= (sin(u) * sin(a + u) - product) / sin(a + 2.0 * u);
            shifts[e] = 2.0 * u * samples_per_radian;
        }

        struct ViewBase
        {
            GridPosition lower;
            const double *shifts;
            bool mirrored;
        };

        __device__ ViewBase viewBase(long view, const ViewLayout &layout, const double *angle_offsets,
                                     const double *shifts)
        {
            const bool mirrored = view > layout.grid.stages - view;
            const long lower_view = mirrored ? layout.grid.stages - view : view;
            return {lower_view == 0 ? GridPosition{0, -0.5}
                                    : nodePosition(lower_view - 1, layout.grid, angle_offsets[lower_view - 1]),
                    shifts + lower_view * layout.points, mirrored};
        }

        __device__ GridPosition viewPointPosition(const ViewBase &base, int r, const ViewLayout &layout)
        {
            const double fraction = base.lower.offset + base.shifts[base.mirrored ? layout.points - 1 - r : r];
            return base.mirrored ? normalizePosition(2 * layout.grid.half_size - 1 - base.lower.anchor, -fraction)
                                 : normalizePosition(base.lower.anchor, fraction);
        }

        __device__ long windowBegin(long first_view, const GridLayout &grid)
        {
            return (first_view == 0 ? -1 : nodeAnchor(first_view - 1, grid) - 1) - WindowReach;
        }

        __global__ void projectViewModes(ViewLayout layout, const double *angle_offsets, const double *table,
                                         const double *shifts, const double *basis, const double2 *grid, double *local,
                                         FieldChunk chunk)
        {
            const int fields = chunk.count;
            extern __shared__ double shared[];
            const BlockViews block = blockViews(shared, layout, fields);
            const int stride = layout.views_per_block;
            const long first = blockIdx.x * static_cast<long>(stride);
            const int count = static_cast<int>(min(static_cast<long>(stride), layout.grid.stages + 1 - first));
            const long begin = windowBegin(first, layout.grid);
            for (int e = threadIdx.x; e < layout.window_capacity * fields; e += blockDim.x)
                block.window[e] = fineSample(
                    grid + static_cast<std::size_t>(e / layout.window_capacity) * layout.grid.half_size,
                    layout.grid.half_size, reflectFine(begin + e % layout.window_capacity, 2 * layout.grid.half_size));
            for (int e = threadIdx.x; e < layout.view_modes * layout.view_slots * stride; e += blockDim.x)
                block.weights[e] = 0.0;
            __syncthreads();
            if (static_cast<int>(threadIdx.x) < count)
            {
                const int v = threadIdx.x;
                const ViewBase base = viewBase(first + v, layout, angle_offsets, shifts);
                int first_anchor = 0;
                for (int r = 0; r < layout.points; ++r)
                {
                    const GridPosition position = viewPointPosition(base, r, layout);
                    const int anchor = static_cast<int>(position.anchor - begin);
                    if (r == 0) block.base[v] = first_anchor = anchor;
                    double taps[WindowWidth];
                    windowTaps(table, tapPoint(position.offset), taps);
                    for (int k = 0; k < layout.view_modes; ++k)
                    {
                        const double scale = basis[r * layout.view_modes + k];
                        double *weights = block.weights + (k * layout.view_slots + anchor - first_anchor) * stride + v;
#pragma unroll
                        for (int tap = 0; tap < WindowWidth; ++tap)
                            weights[tap * stride] = fma(scale, taps[tap], weights[tap * stride]);
                    }
                }
            }
            __syncthreads();
            for (int e = threadIdx.x; e < count * layout.view_modes * fields; e += blockDim.x)
            {
                const int v = e % count, k = e / count % layout.view_modes, c = e / count / layout.view_modes;
                if (!chunk.writes(c)) continue;
                const double *weights = block.weights + k * layout.view_slots * stride + v;
                const double *samples = block.window + c * layout.window_capacity + block.base[v] - WindowReach;
                double sum = 0.0;
                for (int slot = 0; slot < layout.view_slots; ++slot)
                    sum = fma(weights[slot * stride], samples[slot], sum);
                local[(static_cast<std::size_t>(c) * layout.view_modes + k) * (layout.grid.stages + 1) + first + v] =
                    sum;
            }
        }
    } // namespace

    ViewProjector::ViewProjector(int stages, long half_size, int view_modes, const double *angle_offsets,
                                 const double *window_table)
        : layout_(stages, half_size), view_modes_(view_modes), points_(viewQuadraturePoints(view_modes)),
          view_slots_(WindowWidth + static_cast<int>(layout_.nodeSpacing() + 2 * kNodeDrift) + 1),
          angle_offsets_(angle_offsets), window_table_(window_table),
          shifts_(static_cast<std::size_t>(stages / 2 + 1) * points_),
          basis_(static_cast<std::size_t>(points_) * view_modes)
    {
        constexpr int EndSlack = 3;
        const auto layoutOf = [&](int views) -> ViewLayout
        {
            return {layout_, view_modes_,
                    points_, view_slots_,
                    views,   static_cast<int>(std::ceil(views * layout_.nodeSpacing())) + view_slots_ + EndSlack};
        };
        views_per_block_ = MaxViewsPerBlock;
        while (views_per_block_ > 1 && blockViewsBytes(layoutOf(views_per_block_), ChunkFields) > kBlockSharedBytes)
            views_per_block_ /= 2;
        if (blockViewsBytes(layoutOf(views_per_block_), ChunkFields) > kBlockSharedBytes)
            throw std::invalid_argument("ViewProjector: too many local modes per view for a block's shared memory");
        window_capacity_ = layoutOf(views_per_block_).window_capacity;
        const HostRule quadrature = computeHostRule(points_);
        std::vector<double> abscissae(points_), basis(basis_.size());
        for (int r = 0; r < points_; ++r)
        {
            const long double sin_half = std::sin(0.5L * nodeAngle(quadrature, r));
            abscissae[r] = static_cast<double>(sin_half * sin_half);
            forEachMode(sin_half * sin_half, view_modes,
                        [&](int k, long double value)
                        {
                            basis[static_cast<std::size_t>(r) * view_modes + k] =
                                static_cast<double>(quadrature.weights[r] * value);
                        });
        }
        basis_.upload(basis);
        DeviceBuffer<double> device_abscissae(abscissae.size());
        device_abscissae.upload(abscissae);
        const long count = static_cast<long>(shifts_.size());
        viewShifts<<<static_cast<unsigned>((count + ThreadsPerBlock - 1) / ThreadsPerBlock), ThreadsPerBlock>>>(
            stages, half_size, points_, count, device_abscissae.data(), angle_offsets, shifts_.data());
        SRE_CUDA(cudaGetLastError());
        SRE_CUDA(cudaDeviceSynchronize());
    }

    void ViewProjector::project(const double2 *grid, double *local, const FieldChunk &chunk, cudaStream_t stream) const
    {
        const ViewLayout layout = {layout_, view_modes_, points_, view_slots_, views_per_block_, window_capacity_};
        const unsigned blocks = static_cast<unsigned>((layout_.stages + views_per_block_) / views_per_block_);
        projectViewModes<<<blocks, ThreadsPerBlock, blockViewsBytes(layout, chunk.count), stream>>>(
            layout, angle_offsets_, window_table_, shifts_.data(), basis_.data(), grid, local, chunk);
        SRE_CUDA(cudaGetLastError());
    }
} // namespace sre::legendre
